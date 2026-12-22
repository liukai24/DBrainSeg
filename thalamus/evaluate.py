"""Evaluate 10-region hard segmentations on each subject's manual GT grid."""
import argparse
import csv
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from prepare import sample


def surface(mask, affine):
    return nib.affines.apply_affine(affine, np.argwhere(mask & ~binary_erosion(mask)))


def evaluate(case, prediction):
    gt = nib.load(case / 'gt.nii.gz')
    pred = nib.load(prediction)
    y = np.asarray(gt.dataobj)
    p = np.asarray(pred.dataobj)
    if not np.array_equal(np.unique(y), np.arange(11)) or not np.isin(p, np.arange(11)).all():
        raise ValueError(f'{case}: check 10-region label mapping')
    p = sample(p.astype('uint8'), pred.affine, gt.affine, y.shape)
    indices = np.where((y > 0) | (p > 0))
    box = tuple(slice(i.min(), i.max()+1) for i in indices)
    for label in range(1, 11):
        a, b = y[box] == label, p[box] == label
        dice = 2 * (a & b).sum() / (a.sum() + b.sum())
        hd = np.inf
        if b.any():
            u, v = surface(a, gt.affine), surface(b, gt.affine)
            hd = max(np.percentile(cKDTree(u).query(v)[0], 95),
                     np.percentile(cKDTree(v).query(u)[0], 95))
        yield [case.name, label, dice, hd, a.sum(), b.sum()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/data5/liukai/gt'))
    parser.add_argument('--predictions', type=Path, help='Folder with ID/prediction.nii.gz')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.glob('*/gt.nii.gz')):
        case = path.parent
        pred = (args.predictions / case.name / 'prediction.nii.gz' if args.predictions
                else case / 'discreteLabels_merged.nii.gz')
        rows.extend(evaluate(case, pred))
    if not rows:
        raise ValueError('No GT found')
    with args.out.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['subject', 'region', 'dice', 'surface_hd95_mm', 'gt_voxels', 'pred_voxels'])
        writer.writerows(rows)
    print(len(rows)//10, 'subjects, mean Dice and surface HD95 (mm):',
          np.mean([row[2:4] for row in rows], axis=0))
