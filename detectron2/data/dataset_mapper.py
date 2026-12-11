# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import logging
import numpy as np
from typing import List, Optional, Union
import torch
import torch.nn.functional as F

from detectron2.config import CfgNode
from detectron2.config import configurable

from detectron2.utils.registry import Registry

from . import detection_utils as utils
from . import transforms as T

import os
import json

"""
This file contains the default mapping that's applied to "dataset dicts".
"""

__all__ = ["DatasetMapper"]

import uuid
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for dataloader workers
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Hardcoded output directory
# DEBUG_VIS_DIR = "${CDIP_WORKSPACE}/Data_Augmentation/results/temp_visualization/Rot120"
DEBUG_VIS_DIR_REL = "Data_Augmentation/results/temp_visualization/Rot120"   # relative to the CDIP results root


def _cdip_results_dir():
    """CDIP results root (cdip_core.paths.RESULTS) if cdip-core is installed and configured, else the current folder."""
    try:
        from cdip_core import paths
        return paths.RESULTS
    except (ImportError, KeyError):
        return os.getcwd()


def visualize_augmented_sample(dataset_dict, image_format="BGR", save_dir=None):
    """
    Plots the augmented image (dataset_dict["image"]) with the transformed
    bounding boxes (dataset_dict["instances"].gt_boxes) overlaid, and saves
    the figure to a hardcoded temp directory.

    Expected to be called AFTER dataset_dict["image"] and
    dataset_dict["instances"] have been populated (i.e. right before the
    `return dataset_dict` in DatasetMapper.__call__).
    """
    if save_dir is None:
        save_dir = os.path.join(_cdip_results_dir(), DEBUG_VIS_DIR_REL)
    os.makedirs(save_dir, exist_ok=True)

    # --- image: tensor is CHW, possibly BGR ---
    img_tensor = dataset_dict["image"]
    img = img_tensor.numpy().transpose(1, 2, 0)  # CHW -> HWC

    if image_format == "BGR":
        img = img[:, :, ::-1]  # BGR -> RGB for correct matplotlib display
    img = img.astype(np.uint8)

    fig, ax = plt.subplots(1, figsize=(img.shape[1] / 100, img.shape[0] / 100), dpi=100)
    ax.imshow(img)
    ax.axis("off")

    # --- boxes: from Instances, already in the transformed image space ---
    instances = dataset_dict.get("instances", None)
    if instances is not None and instances.has("gt_boxes"):
        boxes = instances.gt_boxes.tensor.numpy()
        classes = (
            instances.gt_classes.numpy()
            if instances.has("gt_classes")
            else [None] * len(boxes)
        )

        for box, cls in zip(boxes, classes):
            x0, y0, x1, y1 = box
            rect = patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=2, edgecolor="lime", facecolor="none"
            )
            ax.add_patch(rect)
            if cls is not None:
                ax.text(
                    x0, max(y0 - 2, 0), str(cls),
                    color="lime", fontsize=8,
                    bbox=dict(facecolor="black", alpha=0.5, pad=0, edgecolor="none"),
                )

    # --- filename: base it on original file, add a uuid to avoid clobbering ---
    base_name = os.path.splitext(os.path.basename(dataset_dict.get("file_name", "sample")))[0]
    out_path = os.path.join(save_dir, f"{base_name}_{uuid.uuid4().hex[:8]}.png")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    return out_path

DATASET_MAPPER_REGISTRY = Registry("DATASET_MAPPER")
DATASET_MAPPER_REGISTRY.__doc__ = """
CDIP: registry of dataset mappers selectable by name through ``cfg.mapper``.
Each registered mapper is called as ``mapper(cfg, is_train)``.
"""


class DatasetMapper:
    """
    A callable which takes a dataset dict in Detectron2 Dataset format,
    and map it into a format used by the model.

    This is the default callable to be used to map your dataset dict into training data.
    You may need to follow it to implement your own one for customized logic,
    such as a different way to read or transform images.
    See :doc:`/tutorials/data_loading` for details.

    The callable currently does the following:

    1. Read the image from "file_name"
    2. Applies cropping/geometric transforms to the image and annotations
    3. Prepare data and annotations to Tensor and :class:`Instances`
    """

    @configurable
    def __init__(
        self,
        is_train: bool,
        *,
        augmentations: List[Union[T.Augmentation, T.Transform]],
        image_format: str,
        use_instance_mask: bool = False,
        use_keypoint: bool = False,
        instance_mask_format: str = "polygon",
        keypoint_hflip_indices: Optional[np.ndarray] = None,
        precomputed_proposal_topk: Optional[int] = None,
        recompute_boxes: bool = False,
        formatting: CfgNode = None,
        config_dict: CfgNode = None,
    ):
        """
        NOTE: this interface is experimental.

        Args:
            is_train: whether it's used in training or inference
            augmentations: a list of augmentations or deterministic transforms to apply
            image_format: an image format supported by :func:`detection_utils.read_image`.
            use_instance_mask: whether to process instance segmentation annotations, if available
            use_keypoint: whether to process keypoint annotations if available
            instance_mask_format: one of "polygon" or "bitmask". Process instance segmentation
                masks into this format.
            keypoint_hflip_indices: see :func:`detection_utils.create_keypoint_hflip_indices`
            precomputed_proposal_topk: if given, will load pre-computed
                proposals from dataset_dict and keep the top k proposals for each image.
            recompute_boxes: whether to overwrite bounding box annotations
                by computing tight bounding boxes from instance mask annotations.
        """
        if recompute_boxes:
            assert use_instance_mask, "recompute_boxes requires instance masks"
        # fmt: off
        self.is_train               = is_train
        self.augmentations          = T.AugmentationList(augmentations)
        self.image_format           = image_format
        self.use_instance_mask      = use_instance_mask
        self.instance_mask_format   = instance_mask_format
        self.use_keypoint           = use_keypoint
        self.keypoint_hflip_indices = keypoint_hflip_indices
        self.proposal_topk          = precomputed_proposal_topk
        self.recompute_boxes        = recompute_boxes
        self.formatting             = formatting
        self.config_dict            = config_dict
        print(f"Formatting: {self.formatting}")
        # fmt: on
        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[DatasetMapper] Augmentations used in {mode}: {augmentations}")

    @classmethod
    def from_config(cls, cfg, is_train: bool = True):
        augs = utils.build_augmentation(cfg, is_train)
        if cfg.INPUT.CROP.ENABLED and is_train:
            augs.insert(0, T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE))
            recompute_boxes = cfg.MODEL.MASK_ON
        else:
            recompute_boxes = False
        if cfg.INPUT.get("fixed_size_crop", None) is not None and cfg.INPUT.fixed_size_crop.enabled:
            augs.append(T.FixedSizeCrop(crop_size=cfg.INPUT.fixed_size_crop.crop_size,
                                           pad=cfg.INPUT.fixed_size_crop.pad,
                                           pad_value=cfg.INPUT.fixed_size_crop.pad_value,
                                           seg_pad_value=cfg.INPUT.fixed_size_crop.seg_pad_value)) 
        if is_train and cfg.INPUT.get("split", None) is not None and cfg.INPUT.split.enabled:
            augs.append(T.SplitImage(cfg.INPUT.split.num_splits_h, cfg.INPUT.split.num_splits_v, cfg))
        if is_train and cfg.INPUT.get("rotation", None) is not None and cfg.INPUT.rotation.enabled:
            augs.append(T.RandomRotation(angle=cfg.INPUT.rotation.angles, expand=False, center=None, sample_style="choice", interp=None))

        ret = {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg.INPUT.FORMAT,
            "use_instance_mask": cfg.MODEL.MASK_ON,
            "instance_mask_format": cfg.INPUT.MASK_FORMAT,
            "use_keypoint": cfg.MODEL.KEYPOINT_ON,
            "recompute_boxes": recompute_boxes,
            "formatting": cfg.get("Formatting", None),
            "config_dict": cfg,
        }

        if cfg.MODEL.KEYPOINT_ON:
            ret["keypoint_hflip_indices"] = utils.create_keypoint_hflip_indices(cfg.DATASETS.TRAIN)

        if cfg.MODEL.LOAD_PROPOSALS:
            ret["precomputed_proposal_topk"] = (
                cfg.DATASETS.PRECOMPUTED_PROPOSAL_TOPK_TRAIN
                if is_train
                else cfg.DATASETS.PRECOMPUTED_PROPOSAL_TOPK_TEST
            )
        return ret

    def _transform_annotations(self, dataset_dict, transforms, image_shape):
        # USER: Modify this if you want to keep them for some reason.
        for anno in dataset_dict["annotations"]:
            if not self.use_instance_mask:
                anno.pop("segmentation", None)
            if not self.use_keypoint:
                anno.pop("keypoints", None)

        # USER: Implement additional transformations if you have other types of data
        annos = [
            utils.transform_instance_annotations(
                obj, transforms, image_shape, keypoint_hflip_indices=self.keypoint_hflip_indices
            )
            for obj in dataset_dict.pop("annotations")
            if obj.get("iscrowd", 0) == 0
        ]
        instances = utils.annotations_to_instances(
            annos, image_shape, mask_format=self.instance_mask_format
        )

        # After transforms such as cropping are applied, the bounding box may no longer
        # tightly bound the object. As an example, imagine a triangle object
        # [(0,0), (2,0), (0,2)] cropped by a box [(1,0),(2,2)] (XYXY format). The tight
        # bounding box of the cropped triangle should be [(1,0),(2,1)], which is not equal to
        # the intersection of original bounding box and the cropping box.
        if self.recompute_boxes:
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
        dataset_dict["instances"] = utils.filter_empty_instances(instances)

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        # USER: Write your own image loading if it's not from a file
        if self.formatting is not None:
            input_prefix = self.formatting.Input_Prefix
            input_suffix = self.formatting.Input_Suffix
            input_format = self.formatting.Input_Format
            input_bpp = self.formatting.Input_bpp
            input_extension = self.formatting.Input_Extension
            input_name = os.path.basename(dataset_dict["file_name"])
            if input_suffix == "standard":
                orig_suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}'
                if orig_suffix in input_name:
                    suffix = f'_{input_bpp}.{input_extension}'
                else:
                    suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}_{input_bpp}.{input_extension}'
            elif input_suffix == "bpp":
                suffix = f'_{input_bpp}.{input_extension}'
            elif input_suffix == "JPEG_AI":
                suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}.{input_extension}'
            else:
                suffix = input_suffix
            new_input_name = input_prefix + input_name.split('.')[0] + suffix
            input_dir = os.path.dirname(dataset_dict["file_name"])
            dataset_dict["file_name"] = os.path.join(input_dir, new_input_name)
        image = utils.read_image(dataset_dict["file_name"], format=self.image_format)
        utils.check_image_size(dataset_dict, image)

        # USER: Remove if you don't do semantic/panoptic segmentation.
        if "sem_seg_file_name" in dataset_dict:
            sem_seg_gt = utils.read_image(dataset_dict.pop("sem_seg_file_name"), "L").squeeze(2)
        else:
            sem_seg_gt = None

        aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        transforms = self.augmentations(aug_input)
        image, sem_seg_gt = aug_input.image, aug_input.sem_seg

        image_shape = image.shape[:2]  # h, w
        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = torch.as_tensor(sem_seg_gt.astype("long"))

        # USER: Remove if you don't use pre-computed proposals.
        # Most users would not need this feature.
        if self.proposal_topk is not None:
            utils.transform_proposals(
                dataset_dict, image_shape, transforms, proposal_topk=self.proposal_topk
            )

        # if not self.is_train:
        #     # USER: Modify this if you want to keep them for some reason.
        #     dataset_dict.pop("annotations", None)
        #     dataset_dict.pop("sem_seg_file_name", None)
        #     return dataset_dict

        if "annotations" in dataset_dict:
            self._transform_annotations(dataset_dict, transforms, image_shape)

        # visualize_augmented_sample(dataset_dict, image_format="BGR")

        return dataset_dict

def get_fomatted_name(dataset_dict, formatting):
    input_prefix = formatting.Input_Prefix
    input_suffix = formatting.Input_Suffix
    input_format = formatting.Input_Format
    input_bpp = formatting.Input_bpp
    input_extension = formatting.Input_Extension
    input_name = os.path.basename(dataset_dict["file_name"])
    if input_suffix == "standard":
        orig_suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}'
        if orig_suffix in input_name:
            suffix = f'_{input_bpp}.{input_extension}'
        else:
            suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}_{input_bpp}.{input_extension}'
    elif input_suffix == "bpp":
        suffix = f'_{input_bpp}.{input_extension}'
    elif input_suffix == "JPEG_AI":
        suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}.{input_extension}'
    else:
        suffix = input_suffix
    new_input_name = input_prefix + input_name.split('.')[0] + suffix
    input_dir = os.path.dirname(dataset_dict["file_name"])
    return os.path.join(input_dir, new_input_name)

class DatasetMapper_LatentRep(DatasetMapper):
    
    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        
        if self.config_dict.INPUT.get("load_PD_data", None) is not None and self.config_dict.INPUT.load_PD_data.enabled:
            # print("-------------- Loading PD data --------------")
            file_name = get_fomatted_name(dataset_dict, self.config_dict.INPUT.load_PD_data.Formatting)
            file_name = file_name.replace('/lat_rep/', '/rec_dec/')
            PD_image = utils.read_image(file_name, format=self.image_format)
            PD_image = torch.as_tensor(np.ascontiguousarray(PD_image.transpose(2, 0, 1)))
            PD_datadict = {
                "image": PD_image,
                "width": PD_image.shape[1],
                "height": PD_image.shape[0],
            }
            dataset_dict["PD_datadict"] = PD_datadict
        
        # USER: Write your own image loading if it's not from a file
        if self.formatting is not None:
            input_prefix = self.formatting.Input_Prefix
            input_suffix = self.formatting.Input_Suffix
            input_format = self.formatting.Input_Format
            input_bpp = self.formatting.Input_bpp
            input_extension = self.formatting.Input_Extension
            input_name = os.path.basename(dataset_dict["file_name"])
            if input_suffix == "standard":
                orig_suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{input_format}'
                if (self.config_dict.MODEL.LatentRepBridge.get("MultiScale", None) is not None and
                    self.config_dict.MODEL.LatentRepBridge.MultiScale.enabled and 
                    float(self.config_dict.MODEL.LatentRepBridge.MultiScale.scale) != 1.0):
                    orig_suffix = f'_{int(dataset_dict["width"]/2)}x{int(dataset_dict["height"]/2)}_{input_format}'
                if orig_suffix in input_name:
                    suffix = f'_{input_bpp}.{input_extension}'
                else:
                    suffix = f'{orig_suffix}_{input_bpp}.{input_extension}'
            elif input_suffix == "bpp":
                suffix = f'_{input_bpp}.{input_extension}'
            else:
                suffix = input_suffix
            new_input_name = input_prefix + input_name.split('.')[0] + suffix
            input_dir = os.path.dirname(dataset_dict["file_name"])
            dataset_dict["file_name"] = os.path.join(input_dir, new_input_name)
        image = torch.load(dataset_dict["file_name"]) # Load latent representation
        # utils.check_image_size(dataset_dict, image)

        # USER: Remove if you don't do semantic/panoptic segmentation.
        if "sem_seg_file_name" in dataset_dict:
            sem_seg_gt = utils.read_image(dataset_dict.pop("sem_seg_file_name"), "L").squeeze(2)
        else:
            sem_seg_gt = None

        # aug_input = T.AugInput(image, sem_seg=sem_seg_gt)
        aug_input = T.AugInput(np.zeros((3, 640, 640), dtype=np.int8), sem_seg=sem_seg_gt)
        image = image.squeeze(0)
        # image = image - image.min()
        # image = (image - image.min(dim=0, keepdim=True).values)/(image.max(dim=0, keepdim=True).values - image.min(dim=0, keepdim=True).values)
        aug_input.image = image
        # transforms = self.augmentations(aug_input) # Do not apply any augmentation
        image, sem_seg_gt = aug_input.image, aug_input.sem_seg

        # image_shape = image.shape[:2]  # h, w
        image_shape = [dataset_dict["height"], dataset_dict["width"]]  # h, w # Use the original image shape
        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        # dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        dataset_dict["image"] = image
        if sem_seg_gt is not None:
            dataset_dict["sem_seg"] = torch.as_tensor(sem_seg_gt.astype("long"))

        # # USER: Remove if you don't use pre-computed proposals.
        # # Most users would not need this feature.
        # if self.proposal_topk is not None:
        #     utils.transform_proposals(
        #         dataset_dict, image_shape, transforms, proposal_topk=self.proposal_topk
        #     )

        # if not self.is_train:
        #     # USER: Modify this if you want to keep them for some reason.
        #     dataset_dict.pop("annotations", None)
        #     dataset_dict.pop("sem_seg_file_name", None)
        #     return dataset_dict

        # # if self.is_train and (self.config_dict.MODEL.LatentRepBridge.MultiScale.enabled and 
        # if self.config_dict.MODEL.LatentRepBridge.MultiScale.enabled:
        #                     #   float(self.config_dict.MODEL.LatentRepBridge.MultiScale.scale) != 1.0):
        #     scale = float(self.config_dict.MODEL.LatentRepBridge.MultiScale.scale)
        #     scale_transform = T.ScaleTransform(h=image_shape[0], w=image_shape[1], new_h=int(image_shape[0]*scale), new_w=int(image_shape[1]*scale), interp="nearest")
        #     transforms = T.TransformList([scale_transform])
        #     image_shape = [int(image_shape[0]*scale), int(image_shape[1]*scale)]
        #     if self.is_train:
        #         dataset_dict["height"], dataset_dict["width"] = image_shape
        # else:
        #     transforms = T.TransformList([])
        transforms = T.TransformList([])
        if "annotations" in dataset_dict: # Do not apply any transformation to annotations
            self._transform_annotations(dataset_dict, transforms, image_shape)

        if self.config_dict.INPUT.get("load_PD_data", None) is not None and self.config_dict.INPUT.load_PD_data.replace:
            dataset_dict["image"] = dataset_dict["PD_datadict"]["image"]
        return dataset_dict

# CDIP: register the latent-representation mapper so it can be selected with cfg.mapper
DATASET_MAPPER_REGISTRY.register(DatasetMapper_LatentRep)
