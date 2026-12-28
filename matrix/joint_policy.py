"""Select complete kernel configurations using independent paired trials."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from policy import conventional, select
from report import read_results

HINTS = ("base", "alu", "role", "near", "mid", "far")


def read(path):
    if path.suffix == ".json":
        archive = json.loads(path.read_text())
        data = {}
        for n, group in archive.items():
            if not group or len({len(col) for col in group.values()}) != 1:
                raise ValueError("Unequal trial counts")
            data[n] = {
                i: {k: col[i] / 1e8 for k, col in group.items()}
                for i in range(len(group["ptxas"]))
            }
    else:
        data = read_results(path)
    if not data:
        raise ValueError("Empty run")
    for rows in data.values():
        if not rows or set(rows) != set(range(len(rows))):
            raise ValueError("Missing trial")
        for r in rows.values():
            if (
                r.keys() != rows[0].keys()
                or r["ptxas"] != 1
                or "reload" not in r
                or not all(math.isfinite(x) and x > 0 for x in r.values())
            ):
                raise ValueError("Invalid paired trial")
    return data


def runs(files):
    if len({p.resolve() for p in files}) != len(files):
        raise ValueError("Repeated input file")
    data = [read(path) for path in files]
    if any(d.keys() != data[0].keys() for d in data):
        raise ValueError("Inconsistent shapes")
    return data


def best(names, observations, model):
    samples = [observations[name] for name in names]
    if not samples or len({len(x) for x in samples}) != 1 or len(samples[0]) % 2 == 0:
        raise ValueError("Expected balanced candidates and an odd number of trials")
    i = select(samples) if model else conventional(samples)
    if i != conventional(samples):
        raise ValueError("Selector disagreement")
    return names[i]


def shortlist(files, limit):
    data = runs(files)
    result = {}
    for n in data[0]:
        samples = {}
        for run in data:
            rows = run[n]
            for key in rows[0]:
                if key in ("ptxas", "reload"):
                    continue
                if key in samples:
                    raise ValueError("Duplicate configuration")
                samples[key] = [row[key] / row["reload"] for row in rows.values()]
        names = sorted(samples)
        choices = (
            [] if all(k in ("a", "af", "al", "f", "l") for k in names) else ["stock"]
        )
        for _ in range(limit):
            pick = best(names, samples, True)
            if pick != best(names, samples, False):
                raise ValueError("Different template choices")
            names.remove(pick)
            choices.append(pick)
        result[n] = choices
    return result


def lock(files):
    data = runs(files)
    result = {}
    for n in data[0]:
        samples = {}
        for d in data:
            for row in d[n].values():
                for name, ratio in row.items():
                    if name not in ("ptxas", "reload"):
                        samples.setdefault(name, []).append(ratio)
            columns = d[n][0].keys() - {"ptxas", "reload"}
            for k in columns:
                side, rest = k.split("-", 1)
                if (
                    side not in ("net", "list")
                    or {"net-" + rest, "list-" + rest} - columns
                ):
                    raise ValueError(
                        "Both schedulers need matching candidates in every run"
                    )
        result[n] = {}
        for label, prefix, model in (
            ("tuned", "list-stock-", False),
            ("list", "list-", False),
            ("net", "net-", True),
        ):
            names = sorted(k for k in samples if k.startswith(prefix))
            if label == "tuned":
                names = [k for k in names if k.split("-")[-1] in HINTS]
                if len(names) != len(HINTS):
                    raise ValueError("Incomplete original list menu")
            result[n][label] = best(names, samples, model)
    return result


def refine(files, plan):
    result = json.loads(plan.read_text())
    data = runs(files)
    if result.keys() != data[0].keys():
        raise ValueError("Missing refinement count")
    for n, original in result.items():
        rows = [r for d in data for r in d[n].values()]
        if any(r.keys() != rows[0].keys() for r in rows):
            raise ValueError("Inconsistent refinement candidates")
        samples = {k: [r[k] for r in rows] for k in rows[0]}
        finalists = {original[k].split("-", 1)[1] for k in ("list", "net")}
        for side in ("list", "net"):
            names = sorted(k for k in samples if k.startswith(side + "-"))
            if {k.split("-", 1)[1].split("_")[0] for k in names} != finalists:
                raise ValueError("Finalist mismatch")
            result[n][side] = best(names, samples, side == "net")
    return result


def compose(files, plan):
    result = json.loads(plan.read_text())
    data = runs(files)
    for n in data[0]:
        rows = [r for d in data for r in d[n].values()]
        if any(r.keys() != rows[0].keys() for r in rows):
            raise ValueError("Inconsistent composition candidates")
        alternatives = {k for k in rows[0] if (k.endswith("-source") or "-post" in k)}
        if not alternatives or {
            k.split("-", 1)[1] for k in alternatives if k.startswith("net-")
        } != {k.split("-", 1)[1] for k in alternatives if k.startswith("list-")}:
            raise ValueError("Expected matching source variants")
        for side in ("list", "net"):
            names = [side] + sorted(k for k in alternatives if k.startswith(side + "-"))
            # Prefer the incumbent on ties. Compare each alternative
            # directly with its own scheduler's previous winner.
            samples = {k: [r[k] / r[side] for r in rows] for k in names}
            chosen = best(names, samples, side == "net")
            if chosen != side:
                result[n][side] = chosen
    return result


def report(files):
    data = runs(files)
    for n in data[0]:
        if any(
            set(d[n][0]) != {"ptxas", "reload", "list", "tuned", "net"} for d in data
        ):
            raise ValueError("Expected both list schedules and the two controls")
        line = [n]
        for base in ("ptxas", "reload", "tuned", "list"):
            ratios = [[r["net"] / r[base] for r in d[n].values()] for d in data]
            med = [100 * (1 - median(x)) for x in ratios]
            wins = sum(x < 1 for row in ratios for x in row)
            line.append(f"{base} {median(med):+.3f}% ({wins}/{sum(map(len, ratios))})")
        print(*line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["shortlist", "lock", "report", "refine", "compose"]
    )
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        report(args.files)
    elif args.action == "compose":
        print(json.dumps(compose(args.files, args.plan), indent=2))
    elif args.action == "refine":
        print(json.dumps(refine(args.files, args.plan), indent=2))
    else:
        obj = (
            shortlist(args.files, args.limit)
            if args.action == "shortlist"
            else lock(args.files)
        )
        print(json.dumps(obj, indent=2))
