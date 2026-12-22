"""Evaluate paired FreeSurfer thalamic nuclei segmentations after merging to 10 regions."""

import numpy as np

from compute_freesurfer_thalamic_10region_volumes import REGIONS
from retest_metrics import run


def validate(data, parser):
    nucleus_codes = [code for codes in REGIONS.values() for code in codes]
    if np.any(data) and not np.isin(data, nucleus_codes).any():
        parser.error("Expected FreeSurfer thalamic nuclei labels (8100/8200 series)")


if __name__ == "__main__":
    run(__doc__, REGIONS, validate)
