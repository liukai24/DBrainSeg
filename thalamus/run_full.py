"""Run the full DBrainSeg thalamic pipeline for one prepared subject."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
DEPENDENCIES = ROOT / "dependencies"
from compute_freesurfer_thalamic_10region_volumes import REGIONS
from prepare import sample


def smooth_labels(image, reference, sigma=1.5):
    labels = np.asarray(image.dataobj)
    width = sigma / nib.affines.voxel_sizes(image.affine)
    scores = []
    for region in REGIONS.values():
        mask = np.isin(labels, region)
        points = np.array(np.where(mask))
        if not points.size:
            scores.append(np.zeros(reference.shape[:3], dtype=np.float32))
            continue
        padding = np.ceil(4 * width).astype(int) + 2
        lo = np.maximum(0, points.min(1) - padding)
        hi = points.max(1) + padding + 1
        crop = mask[tuple(map(slice, lo, hi))].astype(np.float32)
        affine = image.affine.copy()
        affine[:3, 3] += affine[:3, :3] @ lo
        scores.append(sample(gaussian_filter(crop, width), affine,
                             reference.affine, reference.shape[:3], 1))
    scores = np.stack(scores)
    background = 1 - scores.sum(axis=0)
    result = np.concatenate([background[None], scores]).argmax(axis=0)
    return nib.Nifti1Image(result.astype(np.uint8), reference.affine)


def matlab_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth", type=Path, required=True)
    parser.add_argument("--wm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Final smoothed .nii or .nii.gz")
    parser.add_argument("--reference", type=Path, help="Output grid, defaults to --wm")
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--freesurfer-home", type=Path,
                        default=os.environ.get("FREESURFER_HOME"))
    args = parser.parse_args()

    reference_path = args.reference or args.wm
    for source in (args.synth, args.wm, reference_path):
        if not source.is_file():
            parser.error(f"Input file missing: {source}")
        if source.resolve() == args.output.resolve():
            parser.error("Output must use a separate path from the inputs")
    if not args.output.name.endswith((".nii", ".nii.gz")):
        parser.error("--output must end in .nii or .nii.gz")
    if args.freesurfer_home is None:
        parser.error("Set FREESURFER_HOME or pass --freesurfer-home")
    fs_bin = args.freesurfer_home.resolve() / "bin"
    for command in ("fs_run_from_mcr", "mri_robust_register", "mri_convert",
                    "mri_binarize", "mri_mask"):
        if not os.access(fs_bin / command, os.X_OK):
            parser.error(f"FreeSurfer executable missing: {fs_bin / command}")

    reference = nib.load(reference_path)
    atlas = DEPENDENCIES / "atlas"
    # The original MATLAB code embeds these paths in shell commands.
    shell_safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._-"
    for path in (atlas, fs_bin):
        if any(character not in shell_safe for character in str(path)):
            parser.error(f"Use an installation path without shell special characters: {path}")

    with TemporaryDirectory(prefix="dbrainseg-", dir="/tmp") as directory:
        work = Path(directory)
        case = work / "subject"
        case.mkdir()
        (case / "synth.mgz").symlink_to(args.synth.resolve())
        (case / "wm.mgz").symlink_to(args.wm.resolve())
        q = matlab_string
        call = (
            f"addpath({q(ROOT)});"
            f"dbrainseg_thalamus({q(work)},'subject',1,"
            f"{q(atlas / 'tractAtlasCorrected.txt.gz')},"
            f"{q(atlas / 'tractAtlasCorrectedCompressionLUT.txt')},1,'L-BFGS',"
            f"{q(atlas / 'AtlasDump.mgz')},{q(fs_bin)},'multi',1,20,30,true,true);"
        )
        env = dict(os.environ, FREESURFER_HOME=str(fs_bin.parent))
        subprocess.run([args.matlab, "-singleCompThread", "-nojvm", "-batch", call],
                       cwd=work, env=env, check=True)
        raw = case / "segmentation" / "discreteLabels_all.mgz"
        result = smooth_labels(nib.load(raw), reference)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        nib.save(result, args.output)


if __name__ == "__main__":
    main()
