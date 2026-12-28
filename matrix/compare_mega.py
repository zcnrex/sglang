"""Calibrate once per shape, then report held-out paired kernel times."""

import argparse
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from policy import conventional, select
from report import read_results


def load(path):
    # Public replay files are dimensionless ratios in units of 1e-8.
    if path.suffix != ".tsv":
        return read_results(path)
    groups = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            shape = row.pop("tokens")
            trial = int(row.pop("trial"))
            if trial in groups[shape]:
                raise ValueError("Duplicate trial")
            groups[shape][trial] = {
                "ptxas": 1.0,
                **{k: int(v) / 1e8 for k, v in row.items()},
            }
    return groups


def choose(rows, prefix, model):
    names = sorted(k for k in rows[0] if k.startswith(prefix + "-"))
    if not names or any(row.keys() != rows[0].keys() for row in rows.values()):
        raise ValueError("Incomplete calibration data")
    samples = [[row[name] for row in rows.values()] for name in names]
    i = select(samples) if model else conventional(samples)
    if i != conventional(samples):
        raise ValueError("Selector mismatch")
    return names[i]


def plan(train, count):
    nearest = min(train, key=lambda t: abs(int(t) - count))
    rows = train[nearest]
    return choose(rows, "list", False), choose(rows, "net", True)


def evaluate(train, tests, selected_only=False):
    if not train or not tests[0] or any(d.keys() != tests[0].keys() for d in tests):
        raise ValueError("Inconsistent shapes")
    for n in tests[0]:
        left, right = plan(train, int(n))
        runs = [d[n] for d in tests]
        expected = (
            {"ptxas", "reload", left, right}
            if selected_only
            else set(next(iter(train.values()))[0]) - {"alu-only"}
        )
        optional = set() if selected_only else {"alu-only"}
        if any(set(row) - optional != expected for run in runs for row in run.values()):
            raise ValueError("Different sweep candidates")

        def stats(a, b):
            ratios = np.array(
                [[row[a] / row[b] for row in run.values()] for run in runs]
            )
            return f"{100 * (1 - np.median(np.median(ratios, axis=1))):+.3f}% ({(ratios < 1).sum()}/{ratios.size})"

        print(
            n,
            left,
            right,
            "list/ptxas",
            stats(left, "ptxas"),
            "net/ptxas",
            stats(right, "ptxas"),
            "net/list",
            stats(right, left),
            "net/reload",
            stats(right, "reload"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("calibration", type=Path)
    p.add_argument("test", type=Path, nargs="+")
    p.add_argument(
        "--selected-only",
        action="store_true",
        help="Require evaluation runs to contain just the two calibrated schedules and both controls",
    )
    args = p.parse_args()
    files = [args.calibration, *args.test]
    if len({p.resolve() for p in files}) != len(files):
        raise ValueError("Use distinct calibration and evaluation files")
    train = load(args.calibration)
    evaluate(train, [load(path) for path in args.test], args.selected_only)
    for fn in (select, conventional):
        times = []
        for rows in train.values():
            samples = [
                [row[name] for row in rows.values()]
                for name in sorted(rows[0])
                if name.startswith("net-")
            ]
            for _ in range(9):
                start = time.perf_counter_ns()
                fn(samples)
                times.append((time.perf_counter_ns() - start) / 1e3)
        print(fn.__name__, "median decision us", round(statistics.median(times), 1))
