"""Paired Dice, HD95 and PVD for the 10 thalamic subregions."""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_erosion, distance_transform_edt


def measures(test, retest, voxel_sizes):
    count = int(test.sum()) + int(retest.sum())
    if not count:
        return "", "", ""
    dice = 2 * np.count_nonzero(test & retest) / count
    hd95 = ""
    if test.any() and retest.any():
        test_surface = test ^ binary_erosion(test)
        retest_surface = retest ^ binary_erosion(retest)
        distances = np.concatenate([
            distance_transform_edt(~test_surface, sampling=voxel_sizes)[retest_surface],
            distance_transform_edt(~retest_surface, sampling=voxel_sizes)[test_surface],
        ])
        hd95 = np.percentile(distances, 95)
    pvd = 200 * abs(int(test.sum()) - int(retest.sum())) / count
    return dice, hd95, pvd


def run(description, regions, validate):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, required=True,
                        help="CSV with subject, test, retest, and optional reference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    rows = []
    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"subject", "test", "retest"}.issubset(reader.fieldnames or []):
            parser.error("Input CSV must contain subject, test, and retest")
        for row in reader:
            test, retest = [nib.load(args.input.parent / row[key]) for key in ("test", "retest")]
            for image in (test, retest):
                if len(image.shape) != 3:
                    parser.error(f"{row['subject']}: expected 3D segmentation images")
                validate(np.asarray(image.dataobj), parser)
            ref_path = row.get("reference")
            reference = nib.load(args.input.parent / ref_path) if ref_path else retest
            grid = (reference.shape[:3], reference.affine)
            voxel_sizes = nib.affines.voxel_sizes(reference.affine)
            arrays = [
                np.asarray((image if image.shape == grid[0] and
                            np.allclose(image.affine, grid[1], atol=1e-5, rtol=0)
                            else resample_from_to(image, grid, order=0)).dataobj)
                for image in (test, retest)
            ]
            for region, codes in regions.items():
                masks = [np.isin(data, codes) for data in arrays]
                rows.append([row["subject"], region, *measures(*masks, voxel_sizes)])
    if not rows:
        parser.error("Input CSV contains no scan pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "region", "dice", "hd95_mm", "PVD_percent"])
        writer.writerows(rows)
