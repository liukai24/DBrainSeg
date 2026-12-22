# DBrainSeg Tissue Segmentation

Use the pretrained nnU-Net model to generate a tissue label image. The optional partial volume estimation (PVE) workflow uses that label image and aligned diffusion features.

## Install nnU-Net and obtain the model

Download `TissueSeg_inference.zip` using access code `bZji`. [Quark Cloud Drive](https://pan.quark.cn/s/945ac922647a?pwd=bZji)

Install nnU-Net v2 in a Python environment with PyTorch and extract the archive:

```bash
python -m pip install nnunetv2
unzip TissueSeg_inference.zip -d TissueSeg_inference
```

Use the extracted directory containing `dataset.json`, `plans.json`, and the five fold directories as the model directory. The archive has the following layout:

```text
TissueSeg_inference/
├── dataset.json
├── plans.json
├── fold_0/
│   ├── checkpoint_best.pth
│   └── checkpoint_final.pth
├── fold_1/
├── fold_2/
├── fold_3/
└── fold_4/
```

If the checkpoint uses a custom trainer, install that trainer in the same Python environment.

## Prepare inference inputs

The tissue segmentation model takes all 288 diffusion MRI channels per subject. Supply one aligned 3D NIfTI per channel in the same order and with the same preprocessing used for training. Use the same case identifier for all files and number them from `case001_0000.nii.gz` through `case001_0287.nii.gz`. The model's `dataset.json` lists the channel names and file extension. [nnU-Net input format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/reference/dataset-format.md)

The PVE feature names `data`, `dt`, and `odf_merge` describe inputs to the downstream PVE workflow. Use the model metadata and training preprocessing to determine the tissue model's own inputs.

## Run inference

We used `checkpoint_best.pth` for inference. The example below runs fold 0.

```bash
nnUNetv2_predict_from_modelfolder -i /path/to/images -o /path/to/predictions \
  -m /path/to/TissueSeg_inference -f 0 -chk checkpoint_best.pth
```

To try the final checkpoint, use `-chk checkpoint_final.pth`. Point `-m` to the parent of `fold_0`. [nnU-Net model-folder inference options](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/inference/predict_from_raw_data.py)

The output contains one tissue label image per case, such as `predictions/case001.nii.gz`. Look up the class IDs in the model's `dataset.json` under `labels`.

## Run PVE after tissue segmentation

Use the predicted label image as the Slicer initialization input. The original benchmark expects it at `<subject>/dwi/predict.nii.gz`. To initialize PVE, supply the original `slicer_worker.py`. For the benchmark, also supply the reference labels and aligned diffusion features. The benchmark is implemented in `pve/pve.py`.
