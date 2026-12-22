"""
This code file provides functions for validating segmentation results by comparing predicted masks
with ground truth labels using standard evaluation metrics.

Main function:
    evaluate(file1, file2, label_value1, label_value2)

Functionality:
    - Loads segmentation masks from NIfTI files using specified label values.
    - Computes Dice coefficient, 95th percentile Hausdorff distance (HD95, scaled by VOXEL_SIZE),
      and percentage volume difference (PVD) between the two masks.
    - Returns the calculated metrics for further analysis or reporting.

Usage:
    Prepare your prediction and label files in NIfTI format and specify their paths and label values
    when calling the evaluate function.
"""

import nibabel as nib
import os
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import binary_dilation
import pandas as pd
import scipy.stats as stats
from medpy.metric import dc, hd95

FREESURFER_LABEL = {
    "left_lateral_ventricle": [4, 31],
    "left_cerebellum_wm": 7,
    "left_cerebellum_gm": 8,
    "left_thalamus": 10,
    "left_caudate":  11,
    "left_putamen": 12,
    "left_pallidum": 13,
    "3rd_ventricle": 14,
    "4th_ventricle": 15,
    "brainstem": 16,
    "left_hippocampus": 17,
    "left_amygdala": 18,
    "left_accumbens": 26,
    "right_lateral_ventricle": [43, 63],
    "right_cerebellum_wm": 46,
    "right_cerebellum_gm": 47,
    "right_thalamus": 49,
    "right_caudate": 50,
    "right_putamen": 51,
    "right_pallidum": 52,
    "right_hippocampus": 53,
    "right_amygdala": 54,
    "right_accumbens": 58,
}

DSEG_LABEL = {
    "left_lateral_ventricle": 1,
    "right_lateral_ventricle": 2,
    "3rd_ventricle": 4,
    "4th_ventricle": 5,
    "left_accumbens": 7,
    "right_accumbens": 8,
    "left_caudate": 9,
    "right_caudate": 10,
    "left_putamen": 11,
    "right_putamen": 12,
    "left_pallidum": 13,
    "right_pallidum": 14,
    "brainstem": 15,
    "left_thalamus": 16,
    "right_thalamus": 17,
    "left_hippocampus": 20,
    "right_hippocampus": 21,
    "left_amygdala": 22,
    "right_amygdala": 23,
    "left_cerebellum_gm": 29,
    "right_cerebellum_gm": 30,
    "left_cerebellum_wm": 31,
    "right_cerebellum_wm": 32,
}

VOXEL_SIZE = 1.25

def load_nifti(file_path, label_value):
    nii = nib.load(file_path)
    data = nii.get_fdata()
    if isinstance(label_value, list):
        mask = np.isin(data, label_value)
    else:
        mask = (data == label_value)
    return mask.astype(int)

def dice_coefficient(mask1, mask2):
    return dc(mask1, mask2)

def hausdorff_95(mask1, mask2):
    return hd95(mask1, mask2)

def volume_difference(mask1, mask2, affine1=None, affine2=None):
    if affine1 is not None and affine2 is not None:
        voxel_volume1 = np.abs(np.linalg.det(affine1[:3, :3]))
        voxel_volume2 = np.abs(np.linalg.det(affine2[:3, :3]))
        A = np.sum(mask1 == 1) * voxel_volume1
        B = np.sum(mask2 == 1) * voxel_volume2
    else:
        A = np.sum(mask1 == 1)
        B = np.sum(mask2 == 1)

    if A + B == 0:
        return 0

    PVD = (abs(A - B) / ((A + B) / 2)) * 100
    return PVD

def evaluate(file1, file2, label_value1, label_value2):
    mask1 = load_nifti(file1, label_value1)
    mask2 = load_nifti(file2, label_value2)

    dice = dice_coefficient(mask1, mask2)
    hd95 = hausdorff_95(mask1, mask2) * VOXEL_SIZE
    PVD = volume_difference(mask1, mask2)
    return dice, hd95, PVD