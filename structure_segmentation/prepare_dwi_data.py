"""
This script preprocesses feature data within regions of interest (ROIs) and generates input data
for the U-Net segmentation model by processing multiple anatomical structures.

Main function:
    prepare_subject_for_structures(diff_dir)

Functionality:
    - Iterates over predefined anatomical structures (FREESURFER_LABEL).
    - For each structure, extracts and concatenates relevant features.
    - Crops features based on raw segmentation masks to focus on the ROI.
    - Prepares processed data for U-Net segmentation, including training, validation, and test sets.

Usage:
    Call prepare_subject_for_structures(diff_dir) with the directory containing subject data.
"""

import argparse
from pathlib import Path
import nibabel as nib
import numpy as np

FREESURFER_LABEL = {
    "left_lateral_ventricle": 4,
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
    "right_lateral_ventricle": 43,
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

def adjust_roi(synth_shape, coords, roi_size=64, margin=5):
    """
    Adjusts the ROI range to meet boundary and minimum size requirements.

    Parameters:
        synth_shape (tuple): The shape of the original image (shape_x, shape_y, shape_z).
        coords (ndarray): Array of coordinate points within the target region, shape (N, 3).
        roi_size (int): Desired ROI size (default: 64).
        margin (int): Initial margin for ROI expansion (default: 5).

    Returns:
        tuple: ROI boundaries in the format (min_x, max_x, min_y, max_y, min_z, max_z).
    """
    shape_x, shape_y, shape_z = synth_shape
    min_x, min_y, min_z = np.min(coords, axis=0)
    max_x, max_y, max_z = np.max(coords, axis=0)

    def adjust_dimension(min_coord, max_coord, max_shape, roi_size, margin):
        min_coord = max(min_coord - margin, 0)
        max_coord = min(max_coord + margin, max_shape - 1)

        current_size = max_coord - min_coord + 1
        if current_size >= roi_size:
            return min_coord, max_coord

        difference = roi_size - current_size

        left_add = difference // 2
        min_coord = max(min_coord - left_add, 0)
        current_size = max_coord - min_coord + 1

        if current_size >= roi_size:
            return min_coord, max_coord

        if min_coord == 0:
            max_coord = min(max_coord + (roi_size - current_size), max_shape - 1)
            return min_coord, max_coord

        right_add = difference - left_add
        max_coord = min(max_coord + right_add, max_shape - 1)

        current_size = max_coord - min_coord + 1
        if current_size < roi_size:
            min_coord = max(min_coord - (roi_size - current_size), 0)

        return min_coord, max_coord

    min_x, max_x = adjust_dimension(min_x, max_x, shape_x, roi_size, margin)
    min_y, max_y = adjust_dimension(min_y, max_y, shape_y, roi_size, margin)
    min_z, max_z = adjust_dimension(min_z, max_z, shape_z, roi_size, margin)

    return min_x, max_x, min_y, max_y, min_z, max_z

def prepare_subject_for_one_structure(diff_dir, objective):
    synth_file = f"{diff_dir}/synth_regrid.nii.gz"
    synth = nib.load(synth_file).get_fdata()

    from scipy.ndimage import label

    binary = (synth == FREESURFER_LABEL[objective])
    labeled_array, num_features = label(binary)
    counts = np.bincount(labeled_array.flatten())
    max_label = np.argmax(counts[1:]) + 1
    clean = (labeled_array == max_label)
    coords = np.array(np.where(clean)).T
    min_x, max_x, min_y, max_y, min_z, max_z = adjust_roi(synth.shape, coords)

    dti_file = f"{diff_dir}/dt.nii.gz"
    if not Path(dti_file).is_file():
        dti_file = f"{diff_dir}/dt.nii"
    mrtrix_wm_file = f"{diff_dir}/wm.nii.gz"
    mrtrix_gm_file = f"{diff_dir}/gm.nii.gz"
    mrtrix_csf_file = f"{diff_dir}/csf.nii.gz"

    dti = nib.load(dti_file).get_fdata()
    dti = np.nan_to_num(dti, nan = 0)
    wm = nib.load(mrtrix_wm_file).get_fdata()
    gm = nib.load(mrtrix_gm_file).get_fdata()
    csf = nib.load(mrtrix_csf_file).get_fdata()

    feature = np.concatenate((dti, wm, gm, csf), axis=-1)
    feature_roi = feature[min_x:max_x+1, min_y:max_y+1, min_z:max_z+1]

    reference_image = nib.load(synth_file)
    reference_affine = reference_image.affine
    affine_roi = reference_affine.copy()
    affine_roi[:3, 3] += np.dot(reference_affine[:3, :3], [min_x, min_y, min_z])
    feature_roi_image = nib.Nifti1Image(feature_roi, affine_roi)

    (Path(diff_dir) / "features").mkdir(exist_ok=True)

    feature_roi_file = f"{diff_dir}/features/{objective}.nii.gz"
    nib.save(feature_roi_image, feature_roi_file)

def prepare_subject_for_structures(diff_dir):
    for objective in FREESURFER_LABEL.keys():
        prepare_subject_for_one_structure(diff_dir, objective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare 53-channel ROI features.")
    parser.add_argument("subject_dir", type=Path)
    parser.add_argument("--structure", choices=FREESURFER_LABEL)
    args = parser.parse_args()
    if args.structure:
        prepare_subject_for_one_structure(args.subject_dir, args.structure)
    else:
        prepare_subject_for_structures(args.subject_dir)
