"""Evaluate paired DBrainSeg thalamic subregion segmentations."""

import numpy as np

from compute_freesurfer_thalamic_10region_volumes import REGIONS
from retest_metrics import run


def validate(data, parser):
    if not np.isin(data, np.arange(11)).all():
        parser.error("Expected DBrainSeg segmentation labels 0–10")


if __name__ == "__main__":
    run(__doc__, {name: i for i, name in enumerate(REGIONS, start=1)}, validate)
