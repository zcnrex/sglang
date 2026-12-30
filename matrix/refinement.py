"""Compare further attention search to the three frozen MegaMoE baselines."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median

from choices import median_head
from joint_policy import best, runs

ROOT = Path(__file__).parent
REFERENCE = json.loads((ROOT / "transfer.json").read_text())
CONTROLS = ("ptxas", "reload", "tuned", "list")


def cohort(folder, seeds, trials, menu=None):
    if len(set(seeds)) != len(seeds) or len(seeds) % 2 == 0:
        raise ValueError("Expected an odd number of distinct seeds")
    paths = [folder / f"{s}.json" for s in seeds]
    if not paths[0].exists():
        paths = [folder / f"mega-{s}.csv" for s in seeds]
    data = runs(paths)
    if data[0].keys() != (REFERENCE if menu is None else menu).keys():
        raise ValueError("Incomplete shape set")
    for n in data[0]:
        keys = {"net", *CONTROLS}
        if menu is not None:
            keys.update(
                "net-" + tag.replace("/", "-source")
                if "/" in tag
                else "net-" + tag + "-source"
                for tag in menu[n]
            )
        for run in data:
            if len(run[n]) != trials or run[n][0].keys() != keys:
                raise ValueError(f"Unbalanced cohort at {n}")
    return data


def refine(plan, data):
    for count in data[0]:
        names = ["net"] + sorted(data[0][count][0].keys() - {"net", *CONTROLS})
        samples = {k: [] for k in names}
        for run in data:
            rows = run[count].values()
            ratios = [[row[k] / row["list"] for row in rows] for k in names]
            costs = median_head(ratios)
            for k, values, cost in zip(names, ratios, costs):
                if cost != median(round(x * 1e6) for x in values):
                    raise ValueError("Within-seed median mismatch")
                samples[k].append(cost / 1e6)
        winner = best(names, samples, True)
        if winner != "net":
            plan[count]["net"] = winner


def evaluate(data):
    if len(data) < 5:
        raise ValueError("Expected at least five evaluation seeds")
    totals = {k: [] for k in CONTROLS}
    for n in REFERENCE:
        line = [n]
        for base in CONTROLS:
            medians = [
                median(r["net"] / r[base] for r in run[n].values()) for run in data
            ]
            ratios = [r["net"] / r[base] for run in data for r in run[n].values()]
            value = median(medians)
            totals[base].append(value)
            line.append(
                f"{base} {100 * (1 - value):+.3f}% ({sum(x < 1 for x in medians)}/{len(data)} seeds, {sum(x < 1 for x in ratios)}/{len(ratios)} rounds)"
            )
        print(*line)
    for base, values in totals.items():
        print(
            base,
            f"{sum(x < 1 for x in values)}/{len(values)}",
            f"{100 * (1 - geometric_mean(values)):+.3f}%",
        )
    return all(max(totals[k]) < 1 for k in ("ptxas", "tuned", "list"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--through", choices=("finals", "routes"))
    args = parser.parse_args()
    plan = json.loads((ROOT / "transfer.json").read_text())
    used = set()
    for phase, label, seeds, trials in json.loads(args.manifest.read_text()):
        for seed in seeds:
            streams = set(range(seed, seed + 4))
            if seed < 1000 or used & streams:
                raise ValueError("Overlapping random streams")
            used.update(streams)
        if phase == "previous":
            if plan != json.loads((ROOT / f"{label}.json").read_text()) or trials != 41:
                raise ValueError("Historical plan or trial count mismatch")
            data = cohort(args.folder, seeds, trials)
            if args.evaluate:
                print(f"Earlier evaluation of {label}")
                evaluate(data)
            continue
        if phase == "validate":
            if args.through:
                raise ValueError("Selection phase missing from manifest")
            if args.evaluate:
                if plan != json.loads(args.evaluate.read_text()) or trials != 41:
                    raise ValueError("Frozen plan or trial count mismatch")
                print(f"Evaluation of {label}")
                if not evaluate(cohort(args.folder, seeds, trials)):
                    raise SystemExit("At least one target missed")
            break
        menu = json.loads((ROOT / f"search_{label}.json").read_text())
        data = cohort(args.folder, seeds, trials, menu)
        if phase == "select":
            refine(plan, data)
            if args.through == label:
                break
        elif phase != "screen":
            raise ValueError("Unknown phase")
    else:
        if args.evaluate or args.through:
            raise ValueError("Incomplete experiment manifest")
    if not args.evaluate:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
