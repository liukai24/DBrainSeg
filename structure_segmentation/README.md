# DBrainSeg 23-Structure Segmentation

This module uses a separate 3D U-Net for each of 23 brain structures. Each prediction is a binary mask for one structure in its cropped region of interest.

## Installation

Run `python -m pip install -r requirements.txt` from this directory. To generate features from diffusion MRI, install MRtrix3, FSL, and FreeSurfer with SynthSeg and make their commands available on PATH.

## Inputs

Inference requires a directory of cropped 53-channel NIfTI feature images (`.nii.gz`) for a single structure and a directory containing that structure's model checkpoints.

Download the [pretrained models for all 23 brain structures](https://pan.quark.cn/s/34bb5c166fff?pwd=5WPj) from Quark Cloud Drive. The access code is `5WPj`. For each structure, organize its nine fold checkpoints in subdirectories `0` through `8`, each containing a `.pt` file. Pass that structure's checkpoint directory to `--models`.

To generate the feature crops, prepare aligned `synth_regrid.nii.gz`, `dt.nii.gz` (or `dt.nii`), `wm.nii.gz`, `gm.nii.gz`, and `csf.nii.gz` in the subject directory. The feature channels are concatenated in tensor, white matter, gray matter, and CSF order. The original acquisition-specific diffusion preprocessing functions are in `preprocess.py`.

```bash
python prepare_dwi_data.py /path/to/subject --structure left_caudate
```

This writes `/path/to/subject/features/left_caudate.nii.gz`. Omit `--structure` to generate all 23 crops. To run inference on multiple subjects for one structure, collect their crops in a single directory under distinct subject-specific filenames.

## Inference

```bash
python train.py infer --features /path/to/left_caudate/features \
  --models /path/to/left_caudate/models --output results/left_caudate
```

The output directory contains one binary NIfTI mask per input, fused by majority vote across the nine folds. The masks use the input crop grid. Repeat the command with the features and checkpoints for each structure.

## Training and evaluation

```bash
python train.py train --features /path/to/train_features \
  --labels /path/to/train_labels --models /path/to/models
python train.py evaluate --predictions results/left_caudate \
  --labels /path/to/test_labels --output results/left_caudate_metrics.csv
```

Use paired feature and binary label files in matching sorted filename order for training. For evaluation, provide one aligned binary reference image per prediction, also in matching sorted filename order. Evaluation reports Dice, HD95 on the original 1.25 mm grid, and percent volume difference. `draw.py` contains the original figure scripts, which expect the capsule's source CSV tables.
