"""Reduce randomized blocks into paired comparisons for each seed and shape."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_results(path):
    grouped = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        for row in csv.DictReader(f):
            shape = row.get("tokens") or "x".join(row[x] for x in ("m", "n", "k"))
            key = Path(row["variant"]).stem
            if key == "gemm":
                key = "ptxas"
            sample = grouped[shape][int(row["trial"])]
            if key in sample:
                raise ValueError(f"Duplicate measurement for {shape}, {key}")
            sample[key] = float(row["ratio"])
    return grouped


def compare(runs, num, den):
    medians = []
    wins = total = 0
    for trials in runs:
        values = [row[num] / row[den] for row in trials.values()]
        medians.append(median(values))
        wins += sum(x < 1 for x in values)
        total += len(values)
    return f"{100 * (1 - median(medians)):+.2f}% ({wins}/{total})"


def main():
    grouped = defaultdict(list)
    for file in sys.argv[1:]:
        for shape, trials in read_results(file).items():
            grouped[shape].append(trials)
    for shape, runs in grouped.items():
        names = runs[0][0].keys()
        if any(row.keys() != names for run in runs for row in run.values()):
            raise ValueError(f"Incomplete or inconsistent variants for {shape}")
        print(shape, len(runs), "runs, time saved (wins/rounds)")
        for name in sorted(names):
            if name == "ptxas":
                continue
            controls = ["ptxas"]
            if name == "net-colored" and "net" in names:
                controls.append("net")
            if "reload" in names and name != "reload":
                controls.append("reload")
            if name.startswith("net") and name.replace("net", "list", 1) in names:
                controls.append(name.replace("net", "list", 1))
            elif name.startswith("net-"):
                lists = [key for key in names if key.startswith("list-")]
                if len(lists) == 1:
                    controls.append(lists[0])
            print(name, *(f"vs {ref} {compare(runs, name, ref)}" for ref in controls))


if __name__ == "__main__":
    main()
