"""Prepare aligned ThalSeg crops from already registered annos cases."""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

ROOT = Path(__file__).resolve().parent
CHANNELS = {"dti": 6, "fodf": 15, "b1000": 1}
SIZE = (128,) * 3


def sample(data, source, target, shape, order=0):
    matrix = np.linalg.solve(source, target)
    return affine_transform(data, matrix[:3, :3], offset=matrix[:3, 3],
                            output_shape=shape, order=order, prefilter=False)


def crop_grid(reference, aseg):
    # Same voxel-centre convention as ThalSeg resample_volume, in RAS order.
    ref = nib.as_closest_canonical(reference)
    factor = nib.affines.voxel_sizes(ref.affine) / .7
    shape = np.ceil(np.array(ref.shape[:3]) * factor).astype(int)
    affine = ref.affine.copy()
    affine[:3, :3] /= factor
    affine[:3, 3] -= affine[:3, :3] @ (.5 * (factor - 1))
    mask = np.isin(np.asarray(aseg.dataobj), [10, 49]).astype('uint8')
    points = np.argwhere(sample(mask, aseg.affine, affine, shape))
    if not len(points):
        raise ValueError('Missing thalamus in synth.mgz (10/49)')
    start = (points.mean(0) - 64).astype(int)
    if np.any(start < 0) or np.any(start + 128 > shape):
        raise ValueError('Thalamic ROI exceeds diffusion grid')
    affine[:3, 3] += affine[:3, :3] @ start
    return affine


def mean_image(case, free):
    for name in ('b1000_mean.nii.gz', 'mean_b1000.nii.gz'):
        if (case / name).exists():
            return nib.load(case / name)
    bvals = case / 'bvals'
    if not bvals.exists():
        bvals = free / case.name / 'bvals'
    b = np.loadtxt(bvals).ravel()
    img = nib.load(case / 'data.nii.gz', keep_file_open=True)
    keep = np.abs(b - 1000) <= 100
    if len(img.shape) != 4 or len(b) != img.shape[3] or not keep.any():
        raise ValueError('Invalid DWI/bvals or empty b1000 shell')
    # Read sequentially in blocks to bound RAM for compressed 4D HCP images.
    total = np.zeros(img.shape[:3], np.float64)
    for i in range(0, len(b), 12):
        selected = keep[i:i+12]
        if selected.any():
            block = np.asarray(img.dataobj[..., i:i+12], dtype=np.float32)
            total += block[..., selected].sum(-1, dtype=np.float64)
    return nib.Nifti1Image((total / keep.sum()).astype('float32'), img.affine)


def prepare(case, out, free, modes, evaluation=False):
    synth = nib.load(case / 'synth.mgz')
    affine = crop_grid(synth, synth)
    extra = ROOT / 'annos' / case.name
    out.mkdir(parents=True, exist_ok=True)
    gt = nib.load(case / 'gt.nii.gz')
    labels = np.asarray(gt.dataobj)
    if not np.array_equal(np.unique(labels), np.arange(11)):
        raise ValueError('Expected complete GT with labels 0..10')
    roi = sample(labels.astype('uint8'), gt.affine, affine, SIZE)
    coords = nib.affines.apply_affine(np.linalg.solve(affine, gt.affine), np.argwhere(labels))
    outside = ((coords < -.5) | (coords >= 127.5)).any(axis=1)
    if len(np.unique(roi)) != 11 or (outside.any() and not evaluation):
        raise ValueError('Incomplete GT coverage: check registration')
    if evaluation:
        if (out / 'labels.npy').exists():
            raise ValueError('Use separate evaluation and training caches')
        points = np.argwhere(labels)[outside]
        np.savetxt(out/'outside.csv', np.column_stack((points, labels[tuple(points.T)])),
                   delimiter=',', fmt='%d', header='i,j,k,label', comments='')
    else:
        np.save(out / 'labels.npy', roi)
    np.save(out / 'affine.npy', affine)
    for mode in modes:
        channels = CHANNELS[mode]
        if mode == 'dti':
            paths = [folder / name for folder in (case, extra) for name in ('dt.nii.gz', 'dt.nii')]
            path = next((p for p in paths if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f'{case}: need dt.nii.gz or dt.nii')
            img = nib.load(path)
        elif mode == 'fodf':
            img = nib.load(case / 'wm.mgz')
        else:
            files = ('b1000_mean.nii.gz', 'mean_b1000.nii.gz', 'data.nii.gz')
            img = mean_image(case if any((case / f).exists() for f in files) else extra, free)
        values = img.get_fdata(dtype=np.float32, caching='unchanged')
        if values.ndim == 3:
            values = values[..., None]
        if values.ndim != 4 or values.shape[-1] != channels:
            raise ValueError(f'{mode}: unexpected shape {values.shape}')
        np.nan_to_num(values, copy=False, nan=0., posinf=0., neginf=0.)
        x = np.empty(SIZE + (channels,), np.float32)
        for c in range(channels):
            x[..., c] = sample(values[..., c], img.affine, affine, SIZE, 1)
        # A common positive scale preserves relative tensor/SH coefficients.
        scale = np.percentile(np.linalg.norm(x, axis=-1), 99)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'Invalid {mode} signal')
        x /= scale
        np.save(out / (mode + '.npy'), x)
        print(case.name, mode, x.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subjects', nargs='+')
    parser.add_argument('--evaluation', action='store_true')
    parser.add_argument('--modes', nargs='+', choices=CHANNELS, default=list(CHANNELS))
    parser.add_argument('--root', type=Path, default=ROOT/'annos')
    parser.add_argument('--free', type=Path, default=ROOT/'free')
    parser.add_argument('--cache', type=Path, default=ROOT/'thalseg_inputs/cache')
    args = parser.parse_args()
    for subject in args.subjects:
        prepare(args.root / subject, args.cache / subject, args.free, args.modes, args.evaluation)
