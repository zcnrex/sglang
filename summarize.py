"""Summarize paired launch times with equal weight per case and run."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from cases import CASES

NAMES = ("ptxas", "list", "net", "local", "control")
MODES = (32, 131072)


def read(folder):
    times = np.full((len(MODES), len(CASES), 31, len(NAMES)), np.nan)
    with (folder / "timings.csv").open() as f:
        for row in csv.DictReader(f):
            index = (
                MODES.index(int(row["lanes"])),
                list(CASES).index(row["case"]),
                int(row["round"]),
                int(row["variant"]),
            )
            if not np.isnan(times[index]):
                raise ValueError(f"Duplicate sample {index}")
            times[index] = float(row["us"])
    if not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError(f"Incomplete timing in {folder}")
    with (folder / "schedules.csv").open() as f:
        records = list(csv.DictReader(f))
    if {r["case"] for r in records} != set(CASES):
        raise ValueError("Incomplete schedules")
    return times, records


def geomean(values, axis):
    return np.exp(np.log(values).mean(axis=axis))


def summarize(folders, fresh_only=False):
    runs, records = zip(*(read(folder) for folder in folders))
    cases = [name for name in CASES if not (fresh_only and name.startswith("balanced"))]
    indices = [list(CASES).index(name) for name in cases]
    blocks = [r for run in records for r in run if r["case"] in cases]
    print(
        len(blocks),
        "blocks including repeats,",
        sum(int(r["n"]) for r in blocks),
        "instructions,",
        sum(int(r["moved"]) for r in blocks),
        "positions differ between net and list",
    )
    for name in (*NAMES[1:], "same"):
        if name + "_slots" in blocks[0]:
            print(name, "slots", sum(int(r[name + "_slots"]) for r in blocks))
        if name + "_us" in blocks[0]:
            print(
                name,
                "median scheduler us/block",
                median(float(r[name + "_us"]) for r in blocks),
            )
    for i, lanes in enumerate(MODES):
        times = np.stack([run[i, indices] for run in runs])
        print(f"\n{lanes} threads, launch time divided by list time (lower is better)")
        print("case            " + " ".join(f"{name:>9}" for name in NAMES))
        relative = times / times[:, :, :, [1]]
        ratios = np.median(relative, axis=2)
        for name, row in zip(cases, geomean(ratios, axis=0)):
            print(f"{name:14}  " + " ".join(f"{v:9.5f}" for v in row))
        print(
            "geomean         "
            + " ".join(f"{v:9.5f}" for v in geomean(ratios, axis=(0, 1)))
        )
        for j in (2, 3):
            print(
                NAMES[j],
                "per-run ratios",
                *[round(float(x), 6) for x in geomean(ratios[:, :, j], axis=1)],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--fresh-only",
        action="store_true",
        help="Exclude the two seed-invariant balanced kernels",
    )
    args = parser.parse_args()
    summarize(args.folders or [Path(".")], args.fresh_only)
