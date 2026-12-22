#!/usr/bin/env python3
"""Merge FreeSurfer v13 thalamic nuclei into 10 bilateral regions.

The mapping is the five-region-per-hemisphere mapping supplied for this
project. Volumes are measured from the hard FSvoxelSpace segmentation.
"""

from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path("/home/liukai/software/data/t1w_freesurfer_1p25")
SUBJECTS_DIR = ROOT / "subjects"
OUT_DIR = ROOT / "volume_tables" / "thalamic_merged_10region"
SUBJECT_LIST = ROOT / "thalamic_nuclei_run" / "subjects.txt"
SOURCE_NAME = "ThalamicNuclei.v13.T1.FSvoxelSpace.mgz"
MERGED_NAME = "ThalamicNuclei.v13.T1.FSvoxelSpace.merged.mgz"

# Keep insertion order: it is also the output label order (1..10).
REGIONS = {
    "Left-Antero-Lateral": [8103, 8108, 8110, 8126, 8127, 8128, 8129, 8130],
    "Right-Antero-Lateral": [8203, 8208, 8210, 8226, 8227, 8228, 8229, 8230],
    "Left-Lateral-Caudal": [8133],
    "Right-Lateral-Caudal": [8233],
    "Left-Intralaminar": [8104, 8117, 8116, 8118, 8119, 8106],
    "Right-Intralaminar": [8204, 8217, 8216, 8218, 8219, 8206],
    "Left-Medial": [8105, 8112, 8113],
    "Right-Medial": [8205, 8212, 8213],
    "Left-Posterior": [8111, 8115, 8120, 8121, 8122, 8123, 8135, 8136, 8109],
    "Right-Posterior": [8211, 8215, 8220, 8221, 8222, 8223, 8235, 8236, 8209],
}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    region_ids = {name: i for i, name in enumerate(REGIONS, 1)}
    source_to_region = {
        source_id: (region_ids[name], name)
        for name, source_ids in REGIONS.items()
        for source_id in source_ids
    }

    mapping_rows = []
    for name, source_ids in REGIONS.items():
        mapping_rows.append({
            "merged_id": region_ids[name],
            "region": name,
            "source_label_ids": ";".join(map(str, source_ids)),
        })
    write_csv(OUT_DIR / "thalamic_10region_mapping.csv",
              ["merged_id", "region", "source_label_ids"], mapping_rows)

    wide_rows: list[dict] = []
    long_rows: list[dict] = []
    qc_rows: list[dict] = []
    missing_subjects: list[str] = []

    subject_names = [line.strip() for line in SUBJECT_LIST.read_text().splitlines() if line.strip()]
    for subject_name in subject_names:
        subject_dir = SUBJECTS_DIR / subject_name
        source = subject_dir / "mri" / SOURCE_NAME
        if not source.exists():
            missing_subjects.append(subject_dir.name)
            continue

        image = nib.load(source)
        data = np.asanyarray(image.dataobj).astype(np.int32)
        voxel_volume = float(abs(np.linalg.det(image.affine[:3, :3])))
        merged = np.zeros(data.shape, dtype=np.uint8)
        wide = {"subject": subject_dir.name}

        for name, source_ids in REGIONS.items():
            mask = np.isin(data, source_ids)
            merged[mask] = region_ids[name]
            nvoxels = int(mask.sum())
            volume = nvoxels * voxel_volume
            wide[name] = f"{volume:.6f}"
            long_rows.append({
                "subject": subject_dir.name,
                "merged_id": region_ids[name],
                "region": name,
                "nvoxels": nvoxels,
                "volume_mm3": f"{volume:.6f}",
            })

        # Preserve geometry/header while changing the data type and label values.
        header = image.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(nib.MGHImage(merged, image.affine, header), subject_dir / "mri" / MERGED_NAME)

        thalamic_mask = ((data >= 8100) & (data < 8140)) | ((data >= 8200) & (data < 8240))
        mapped_mask = np.isin(data, list(source_to_region))
        excluded_ids, excluded_counts = np.unique(data[thalamic_mask & ~mapped_mask], return_counts=True)
        excluded = {int(k): int(v) for k, v in zip(excluded_ids, excluded_counts)}
        qc_rows.append({
            "subject": subject_dir.name,
            "source_thalamic_volume_mm3": f"{thalamic_mask.sum() * voxel_volume:.6f}",
            "merged_10region_volume_mm3": f"{mapped_mask.sum() * voxel_volume:.6f}",
            "excluded_volume_mm3": f"{sum(excluded.values()) * voxel_volume:.6f}",
            "excluded_label_counts": ";".join(f"{k}:{v}" for k, v in sorted(excluded.items())),
            "voxel_volume_mm3": f"{voxel_volume:.9f}",
        })
        wide_rows.append(wide)

    wide_fields = ["subject", *REGIONS.keys()]
    write_csv(OUT_DIR / "thalamic_10region_volumes_wide_mm3.csv", wide_fields, wide_rows)
    write_csv(OUT_DIR / "thalamic_10region_volumes_long_mm3.csv",
              ["subject", "merged_id", "region", "nvoxels", "volume_mm3"], long_rows)
    write_csv(OUT_DIR / "thalamic_10region_qc.csv",
              ["subject", "source_thalamic_volume_mm3", "merged_10region_volume_mm3",
               "excluded_volume_mm3", "excluded_label_counts", "voxel_volume_mm3"], qc_rows)
    (OUT_DIR / "missing_subjects.txt").write_text(
        "".join(f"{subject}\n" for subject in missing_subjects), encoding="utf-8"
    )
    print(f"processed={len(wide_rows)} missing={len(missing_subjects)} output={OUT_DIR}")


if __name__ == "__main__":
    main()
