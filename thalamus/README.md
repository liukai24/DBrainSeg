# DBrainSeg

DBrainSeg segments 10 bilateral thalamic subregions and produces a NIfTI label image.

## Installation

1. Install Python 3, MATLAB with Image Processing Toolbox, and FreeSurfer. The bundled GEMS MEX binary requires Linux x86-64 and a compatible MATLAB installation.
2. Open a terminal in this directory and install the Python dependencies.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

The pipeline loads the bundled MATLAB helpers, GEMS interface, and atlas files from `dependencies/`.

## Inputs

| Argument | File or setting |
| --- | --- |
| `--synth` | Required. A precomputed SynthSeg label image in MGZ format (typically `synth.mgz`). By default, we generate it by running SynthSeg on the mean image of the b = 1000 s/mm² diffusion volumes. |
| `--wm` | Required. A precomputed fODF volume with 15 spherical harmonic coefficient channels in MGZ format, typically named `wm.mgz`. |
| `--reference` | Optional. A reference image defining the output voxel grid. The default is the spatial grid of `--wm`. |

Prepare the SynthSeg and fODF volumes in the same subject space before running DBrainSeg.

## Usage

Run the pipeline for one subject from this directory.

```bash
python run_full.py \
  --synth /path/to/subject/synth.mgz \
  --wm /path/to/subject/wm.mgz \
  --matlab /path/to/MATLAB/bin/matlab \
  --freesurfer-home /path/to/freesurfer \
  --output results/thalamus_smooth.nii.gz
```

You can omit `--matlab` when `matlab` is on your PATH and omit `--freesurfer-home` when `FREESURFER_HOME` is set. Run `python run_full.py --help` to see all options.

## Output

`--output` specifies the final 3D NIfTI label image (`.nii` or `.nii.gz`). The pipeline merges the segmentation into 10 subregions, applies Gaussian smoothing with σ = 1.5 mm, and writes the final labels on the selected output grid.

| Label | Region |
| --- | --- |
| 0 | Background |
| 1, 2 | Left, right anterolateral |
| 3, 4 | Left, right lateral caudal |
| 5, 6 | Left, right intralaminar |
| 7, 8 | Left, right medial |
| 9, 10 | Left, right posterior |

## Age and subregion volume analysis

Run a separate linear regression of subregion volume on age for each region. The input is a long-format CSV with one row per subject and subregion and the columns `subject`, `age` (years), `region`, and `volume_mm3`. Each region requires at least three subjects with varying ages.

```bash
python analyze_age_volume.py --input volumes.csv --output results/age_volume.csv
```

The output contains one row per region with the sample size, intercept, slope in mm³ per year, 95% confidence interval for the slope, R², and an unadjusted p-value. The model uses age as its sole predictor.

## Test–retest analysis

Both scripts report Dice, HD95 (mm), and percent volume difference (PVD) for the same 10 thalamic subregions. Provide a CSV with one row per subject and columns `subject`, `test`, and `retest`. Paths may be absolute or relative to the CSV directory.

```bash
python cross_retest.py --input cross_pairs.csv --output results/cross_retest.csv
python freesurfer_retest.py --input freesurfer_pairs.csv --output results/freesurfer_retest.csv
```

- For `cross_retest.py`, point to the DBrainSeg outputs with labels 0–10.
- For `freesurfer_retest.py`, point to the FreeSurfer thalamic nuclei outputs, such as `ThalamicNuclei.v13.T1.FSvoxelSpace.mgz`. The script maps the original nucleus labels to the corresponding 10 regions.

Use an optional `reference` column to set the comparison grid. The default is the retest image grid. Register the two sessions to the same anatomical space before running the scripts. Label images are resampled to the comparison grid with nearest-neighbor interpolation as needed. HD95 uses the reference grid's voxel spacing. Metrics are blank if both masks are empty. HD95 is also blank if only one mask is empty.
