"""Fit a separate linear age–volume regression for each thalamic subregion."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import linregress, t


def regress(input_path):
    groups = defaultdict(list)
    seen = set()
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject", "age", "region", "volume_mm3"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Input must contain subject, age, region, and volume_mm3")
        for line, row in enumerate(reader, start=2):
            subject, region = (row[key].strip() for key in ("subject", "region"))
            age, volume = (float(row[key]) for key in ("age", "volume_mm3"))
            if not subject or not region or not np.isfinite([age, volume]).all():
                raise ValueError(f"Invalid input on line {line}")
            if (subject, region) in seen:
                raise ValueError(f"Duplicate subject and region on line {line}")
            seen.add((subject, region))
            groups[region].append((age, volume))
    if not groups:
        raise ValueError("Input contains no observations")
    for region, observations in sorted(groups.items()):
        age, volume = np.asarray(observations).T
        if len(age) < 3 or np.ptp(age) == 0:
            raise ValueError(f"{region}: need at least three subjects and varying ages")
        fit = linregress(age, volume)
        margin = t.ppf(0.975, len(age) - 2) * fit.stderr
        yield [region, len(age), fit.intercept, fit.slope,
               fit.slope - margin, fit.slope + margin, fit.rvalue**2, fit.pvalue]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Long-format volume CSV")
    parser.add_argument("--output", type=Path, required=True, help="Regression results CSV")
    args = parser.parse_args()
    try:
        rows = list(regress(args.input))
    except (ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "n_subjects", "intercept_mm3", "slope_mm3_per_year",
                         "ci95_low", "ci95_high", "r_squared", "p_value_unadjusted"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
