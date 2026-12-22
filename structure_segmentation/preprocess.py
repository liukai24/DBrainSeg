"""
Preprocesses DWI (Diffusion Weighted Imaging) data, including FSL-based preprocessing steps
and extraction of DTI and fODF features. The workflow adapts to different sequence types,
applying customized processing pipelines for each dataset.

Main workflow:
    - Applies FSL preprocessing pipeline to raw DWI data (e.g., brain extraction, eddy correction).
    - Computes DTI metrics such as FA, MD, etc.
    - Extracts fODF (fiber Orientation Distribution Function) features.
    - Uses different processing workflows depending on the sequence type ('TianQiYuan', 'HCP', 'Chinese1000').

Usage:
    preproc_dwi(dwi_dir, series_type)

Parameters:
    dwi_dir (str): Directory containing the DWI data.
    series_type (str): Dataset type, chosen from 'TianQiYuan', 'HCP', or 'Chinese1000'.
"""

import numpy as np
import nibabel as nib
import multiprocessing as mp
import os
import argparse
import subprocess
################################################################
##########################DWI part##############################
################################################################
def merge_files(nifti1, nifti2, bvec1, bvec2, bval1, bval2, nifti_out, bvec_out, bval_out):
    command = f"fslmerge -t {nifti_out} {nifti1} {nifti2}"
    os.system(command)
    command = f"paste -d' ' {bvec1} {bvec2} > {bvec_out}"
    os.system(command)
    command = f"paste -d' ' {bval1} {bval2} > {bval_out}"
    os.system(command)

# Case1 TianQiYuan series
def preproc_TianQiYuan_dwi(diff_dir):
    if not os.path.exists(f"{diff_dir}/b1000.nii"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b1000.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b1000.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b2500.nii"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b2500.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b2500.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/b0_pa.nii"):
        print(f"Error {diff_dir} file not exist")
        return
    readout_time = "0.0500252"
    #1. merge b1000 and b2500 files
    merge_files(f"{diff_dir}/b1000.nii", f"{diff_dir}/b2500.nii", f"{diff_dir}/b1000.bvec", f"{diff_dir}/b2500.bvec", f"{diff_dir}/b1000.bval", f"{diff_dir}/b2500.bval", f"{diff_dir}/dwi.nii.gz", f"{diff_dir}/bvec", f"{diff_dir}/bval")
    #2. preproc using dwifslpreproc
    command = f"dwiextract -shell 0 {diff_dir}/dwi.nii.gz {diff_dir}/b0s.nii -fslgrad {diff_dir}/bvec {diff_dir}/bval"
    os.system(command)
    command = f"mrmath {diff_dir}/b0s.nii mean {diff_dir}/b0_ap.nii.gz -axis 3"
    os.system(command)
    command = f"mrcat {diff_dir}/b0_ap.nii.gz {diff_dir}/b0_pa.nii {diff_dir}/b0_pair.nii.gz -axis 3"
    os.system(command)
    command = f"/bin/bash -c 'dwifslpreproc {diff_dir}/dwi.nii.gz {diff_dir}/dwi_preproc.nii -rpe_pair -se_epi {diff_dir}/b0_pair.nii.gz -pe_dir ap -readout_time {readout_time} -align_seepi -eddy_options \" --data_is_shelled\" -nthreads 50 -fslgrad {diff_dir}/bvec {diff_dir}/bval'"
    os.system(f"/bin/bash -c '{command}'")
    #3 resample to 1.25,1.25,1.25
    command = f"mrgrid {diff_dir}/dwi_preproc.nii regrid {diff_dir}/dwi_preproc_regrid.nii -voxel 1.25,1.25,1.25"
    os.system(command)
    #4. synthseg
    command = f"dwiextract -shell 1000 {diff_dir}/dwi_preproc_regrid.nii {diff_dir}/b1000s.nii -fslgrad {diff_dir}/bvec {diff_dir}/bval"
    os.system(command)
    command = f"mrmath {diff_dir}/b1000s.nii mean {diff_dir}/b1000_mean.nii.gz -axis 3"
    os.system(command)
    command = f"mri_synthseg --i {diff_dir}/b1000_mean.nii.gz --o {diff_dir}/synth.nii.gz --robust --cpu --threads 50"
    os.system(command)
    command = f"mrgrid {diff_dir}/synth.nii.gz regrid {diff_dir}/synth_regrid.nii.gz -template {diff_dir}/b1000_mean.nii.gz -interp nearest"
    os.system(command)
    #5. dti feature
    command = f"dwi2tensor {diff_dir}/dwi_preproc_regrid.nii {diff_dir}/dt.nii -fslgrad {diff_dir}/bvec {diff_dir}/bval"
    os.system(command)
    #6 fod feature
    command = f"dwi2response dhollander {diff_dir}/dwi_preproc_regrid.nii {diff_dir}/wm.txt {diff_dir}/gm.txt {diff_dir}/csf.txt -fslgrad {diff_dir}/bvec {diff_dir}/bval"
    os.system(command)
    command = f"dwi2fod msmt_csd {diff_dir}/dwi_preproc_regrid.nii {diff_dir}/wm.txt {diff_dir}/wm.nii.gz {diff_dir}/gm.txt {diff_dir}/gm.nii.gz {diff_dir}/csf.txt {diff_dir}/csf.nii.gz -fslgrad {diff_dir}/bvec {diff_dir}/bval"
    os.system(command)
    #7 delete intermidium files
    command = f"rm {diff_dir}/dwi.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/b0_ap.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/b0s.nii"
    os.system(command)
    command = f"rm {diff_dir}/synth.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/wm.txt"
    os.system(command)
    command = f"rm {diff_dir}/gm.txt"
    os.system(command)
    command = f"rm {diff_dir}/csf.txt"
    os.system(command)
    command = f"rm {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"rm {diff_dir}/b1000_mean.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/b0_pair.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/dwi_preproc.nii"
    os.system(command)

# Case2 HCP series
def preproc_HCP_dwi(diff_dir):
    if not os.path.exists(f"{diff_dir}/ap.nii"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.nii"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/ap.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/ap.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    readout_time = "0.0931638"
    #1. preproc using dwifslpreproc
    command = f"mrconvert {diff_dir}/ap.nii {diff_dir}/ap.mif -fslgrad {diff_dir}/ap.bvec {diff_dir}/ap.bval"
    os.system(command)
    command = f"mrconvert {diff_dir}/pa.nii {diff_dir}/pa.mif -fslgrad {diff_dir}/pa.bvec {diff_dir}/pa.bval"
    os.system(command)
    command = f"mrcat {diff_dir}/ap.mif {diff_dir}/pa.mif {diff_dir}/dwi.mif -axis 3"
    os.system(command)
    command = f"dwifslpreproc {diff_dir}/dwi.mif {diff_dir}/dwi_preproc.mif -rpe_all -pe_dir ap -readout_time {readout_time}"
    os.system(command)
    command = f"mrgrid {diff_dir}/dwi_preproc.mif regrid {diff_dir}/dwi_preproc_regrid.mif -voxel 1.25,1.25,1.25"
    os.system(command)

    # 2. synthseg
    command = f"dwiextract -shell 1000 {diff_dir}/dwi_preproc_regrid.mif {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"mrmath {diff_dir}/b1000s.nii mean {diff_dir}/b1000_mean.nii.gz -axis 3"
    os.system(command)
    command = f"mri_synthseg --i {diff_dir}/b1000_mean.nii.gz --o {diff_dir}/synth.nii.gz --robust --cpu --threads 50"
    os.system(command)
    command = f"mrgrid {diff_dir}/synth.nii.gz regrid {diff_dir}/synth_regrid.nii.gz -template {diff_dir}/b1000_mean.nii.gz -interp nearest"
    os.system(command)
    #3. dti feature
    command = f"dwi2tensor {diff_dir}/dwi_preproc_regrid.mif {diff_dir}/dt.nii"
    os.system(command)
    #4 fod feature
    command = f"dwi2response dhollander {diff_dir}/dwi_preproc_regrid.mif {diff_dir}/wm.txt {diff_dir}/gm.txt {diff_dir}/csf.txt"
    os.system(command)
    command = f"dwi2fod msmt_csd {diff_dir}/dwi_preproc_regrid.mif {diff_dir}/wm.txt {diff_dir}/wm.nii.gz {diff_dir}/gm.txt {diff_dir}/gm.nii.gz {diff_dir}/csf.txt {diff_dir}/csf.nii.gz"
    os.system(command)
    #5 delete intermidium files
    command = f"rm {diff_dir}/ap.mif"
    os.system(command)
    command = f"rm {diff_dir}/pa.mif"
    os.system(command)
    command = f"rm {diff_dir}/dwi.mif"
    os.system(command)
    command = f"rm {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"rm {diff_dir}/b1000_mean.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/synth.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/wm.txt"
    os.system(command)
    command = f"rm {diff_dir}/gm.txt"
    os.system(command)
    command = f"rm {diff_dir}/csf.txt"
    os.system(command)

# Case3 Chinese1000 series
def preproc_Chinese1000_dwi(diff_dir):
    if not os.path.exists(f"{diff_dir}/ap.nii.gz"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.nii.gz"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/ap.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.bvec"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/ap.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/pa.bval"):
        print(f"Error {diff_dir} file not exist")
        return
    readout_time = "0.0500252"
    #1. preproc using dwifslpreproc
    command = f"mrconvert {diff_dir}/ap.nii.gz {diff_dir}/ap.mif -fslgrad {diff_dir}/ap.bvec {diff_dir}/ap.bval"
    os.system(command)
    command = f"mrconvert {diff_dir}/pa.nii.gz {diff_dir}/pa.mif -fslgrad {diff_dir}/pa.bvec {diff_dir}/pa.bval"
    os.system(command)
    command = f"mrcat {diff_dir}/ap.mif {diff_dir}/pa.mif {diff_dir}/dwi.mif -axis 3"
    os.system(command)
    # Mrtrix3 can't get the gradient table of topup result, provide gradient table
    merge_files(f"{diff_dir}/ap.nii", f"{diff_dir}/pa.nii", f"{diff_dir}/ap.bvec", f"{diff_dir}/pa.bvec", f"{diff_dir}/ap.bval", f"{diff_dir}/pa.bval", f"{diff_dir}/dwi.nii.gz", f"{diff_dir}/bvec", f"{diff_dir}/bval")
    command = f"dwifslpreproc {diff_dir}/dwi.nii.gz {diff_dir}/dwi_preproc.mif -rpe_all -pe_dir ap -readout_time {readout_time} -fslgrad {diff_dir}/bvec {diff_dir}/bval -debug"
    os.system(command)
    # 2. synthseg
    command = f"dwiextract -shell 1000 {diff_dir}/dwi_preproc.mif {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"mrmath {diff_dir}/b1000s.nii mean {diff_dir}/b1000_mean.nii.gz -axis 3"
    os.system(command)
    command = f"mri_synthseg --i {diff_dir}/b1000_mean.nii.gz --o {diff_dir}/synth.nii.gz --robust --cpu --threads 50"
    os.system(command)
    command = f"mrgrid {diff_dir}/synth.nii.gz regrid {diff_dir}/synth_regrid.nii.gz -template {diff_dir}/b1000_mean.nii.gz -interp nearest"
    os.system(command)
    #3. dti feature
    command = f"dwi2tensor {diff_dir}/dwi_preproc.mif {diff_dir}/dt.nii"
    os.system(command)
    #4 fod feature
    command = f"dwi2response dhollander {diff_dir}/dwi_preproc.mif {diff_dir}/wm.txt {diff_dir}/gm.txt {diff_dir}/csf.txt"
    os.system(command)
    command = f"dwi2fod msmt_csd {diff_dir}/dwi_preproc.mif {diff_dir}/wm.txt {diff_dir}/wm.nii.gz {diff_dir}/gm.txt {diff_dir}/gm.nii.gz {diff_dir}/csf.txt {diff_dir}/csf.nii.gz"
    os.system(command)
    #5 delete intermidium files
    command = f"rm {diff_dir}/ap.mif"
    os.system(command)
    command = f"rm {diff_dir}/pa.mif"
    os.system(command)
    command = f"rm {diff_dir}/dwi.mif"
    os.system(command)
    command = f"rm {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"rm {diff_dir}/b1000_mean.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/synth.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/wm.txt"
    os.system(command)
    command = f"rm {diff_dir}/gm.txt"
    os.system(command)
    command = f"rm {diff_dir}/csf.txt"
    os.system(command)

# Case 4 HCP downloaded processed data
def preproc_HCP_dwi_hcp_pipeline_processed(diff_dir):
    if not os.path.exists(f"{diff_dir}/data.nii.gz"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/bvecs"):
        print(f"Error {diff_dir} file not exist")
        return
    if not os.path.exists(f"{diff_dir}/bvals"):
        print(f"Error {diff_dir} file not exist")
        return
    #1 convert to dwi_preproc.mif
    command = f"mrconvert {diff_dir}/data.nii.gz {diff_dir}/dwi_preproc.mif -fslgrad {diff_dir}/bvecs {diff_dir}/bvals"
    os.system(command)
    # 2. synthseg
    command = f"dwiextract -shell 1000 {diff_dir}/dwi_preproc.mif {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"mrmath {diff_dir}/b1000s.nii mean {diff_dir}/b1000_mean.nii.gz -axis 3"
    os.system(command)
    command = f"mri_synthseg --i {diff_dir}/b1000_mean.nii.gz --o {diff_dir}/synth.nii.gz --robust --cpu --threads 50"
    os.system(command)
    command = f"mrgrid {diff_dir}/synth.nii.gz regrid {diff_dir}/synth_regrid.nii.gz -template {diff_dir}/b1000_mean.nii.gz -interp nearest"
    os.system(command)
    #3. dti feature
    command = f"dwi2tensor {diff_dir}/dwi_preproc.mif {diff_dir}/dt.nii"
    os.system(command)
    #4 fod feature
    command = f"dwi2response dhollander {diff_dir}/dwi_preproc.mif {diff_dir}/wm.txt {diff_dir}/gm.txt {diff_dir}/csf.txt"
    os.system(command)
    command = f"dwi2fod msmt_csd {diff_dir}/dwi_preproc.mif {diff_dir}/wm.txt {diff_dir}/wm.nii.gz {diff_dir}/gm.txt {diff_dir}/gm.nii.gz {diff_dir}/csf.txt {diff_dir}/csf.nii.gz"
    os.system(command)
    #5 delete intermidium files
    command = f"rm {diff_dir}/b1000s.nii"
    os.system(command)
    command = f"rm {diff_dir}/b1000_mean.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/synth.nii.gz"
    os.system(command)
    command = f"rm {diff_dir}/wm.txt"
    os.system(command)
    command = f"rm {diff_dir}/gm.txt"
    os.system(command)
    command = f"rm {diff_dir}/csf.txt"
    os.system(command)

def preproc_dwi(dwi_dir, series_type):
    if (series_type == "TianQiYuan"):
        preproc_TianQiYuan_dwi(dwi_dir)
    elif (series_type == "HCP"):
        preproc_HCP_dwi(dwi_dir)
    elif (series_type == "Chinese1000"):
        preproc_Chinese1000_dwi(dwi_dir)
    elif (series_type == "HCP_download"):
        preproc_HCP_dwi_hcp_pipeline_processed(dwi_dir)
