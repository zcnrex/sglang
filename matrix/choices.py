"""Programmed attention for shared layouts, software pipelines and measured tiles."""

import argparse
import itertools
import time
from pathlib import Path
from statistics import median

import numpy as np
from report import read_results
from select_tiles import ratio
from tune import build, conflicts

from schedule import attend, list_schedule, transformer

REFERENCE = "tile-32-32-1-0"


def choose(costs):
    """Return the first minimum of a vector of integer costs."""
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 1 or not len(costs) or not np.all(costs == np.rint(costs)):
        raise ValueError("Expected one nonempty vector of integer costs")
    ids = np.arange(costs.shape[-1])
    return int(attend(-costs * len(ids) - ids, ids))


def peak(counts):
    # Reuse one eight-token head until only the maximum for each mask remains.
    while counts.shape[1] > 1:
        n = -counts.shape[1] % 8
        groups = np.pad(counts, ((0, 0), (0, n))).reshape(len(counts), -1, 8)
        counts = attend(groups, groups)
    return counts[:, 0]


def addresses():
    # Physical 16-byte vectors map to aligned quartets of adjacent banks.
    lanes = np.arange(32)
    waves = []
    for sub in (0, 2):
        waves.extend(
            [
                4 * (lanes % 16) + sub + lanes // 16,
                4 * (lanes % 8 + 8 * (lanes // 16)) + sub + (lanes // 8) % 2,
            ]
        )
    reads = np.concatenate(waves).reshape(-1, 8)
    copies = np.arange(512).reshape(-1, 8)
    return np.concatenate((reads, copies)), len(reads)


def layout_model():
    logical, split = addresses()
    bits = 1 << np.arange(3)
    x = (logical[..., None] & bits) != 0
    row = ((logical[..., None] >> 3) & bits) != 0
    masks = (np.arange(8)[:, None, None, None] & bits) != 0
    # ReLU AND and XOR of each mask bit with the address features.
    flip = np.maximum(row.astype(float) + masks - 1, 0)
    bank = (x + flip - 2 * np.maximum(x + flip - 1, 0)) @ bits
    # Each wave has eight distinct vectors. A uniform head sums one-hot
    # groups across the eight lanes, canceling attention normalization by 8.
    logits = np.maximum(1 - np.abs(bank[..., None] - np.arange(8)), 0)
    counts = (np.full(8, 1 / 8) @ logits) * 8
    a = peak(counts[:, :split].reshape(8, -1))
    b = peak(counts[:, split:].reshape(8, -1))
    return choose(9 * a + b), list(zip(a.astype(int), b.astype(int)))


def layout_vectorized():
    logical, split = addresses()
    vectors = logical ^ ((logical >> 3) & np.arange(8)[:, None, None])
    bank = vectors % 8
    groups = (bank[..., None] == np.arange(8)).sum(axis=2)
    costs = list(
        zip(groups[:, :split].max(axis=(1, 2)), groups[:, split:].max(axis=(1, 2)))
    )
    return min(range(8), key=costs.__getitem__), costs


def layout_reference():
    costs = [conflicts(i) for i in range(8)]
    return min(range(8), key=costs.__getitem__), costs


def pipeline(stages, model, panels=6):
    # F = copy and commit, W = wait and publish, C = consume and retire.
    # A wait drains all outstanding copies. Issue F[i+1] only after W[i].
    graph = np.zeros((panels * 3, panels * 3), dtype=int)
    for f in range(0, len(graph), 3):
        graph[f, f + 1] = 4
        graph[f + 1, f + 2] = 1
        if f:
            graph[f - 2, f] = 1
            graph[f - 1, f + 1] = 1
        if f >= 3 * stages:
            graph[f - 3 * stages + 2, f] = 1
    order = transformer(graph) if model else list_schedule(graph)
    # Decode against the CUDA template. Refuse any schedule it cannot express.
    ids = [j for _, j in order]
    depth = 1 if ids[2] == 2 else 2
    expected = [0]
    for i in range(0, len(graph), 3):
        if i and depth == 1:
            expected.append(i)
        expected.append(i + 1)
        if i + 3 < len(graph) and depth == 2:
            expected.append(i + 3)
        expected.append(i + 2)
    stamp = {node: t for t, node in order}
    if ids != expected or any(
        stamp[b] - stamp[a] < graph[a, b] for a, b in zip(*graph.nonzero())
    ):
        raise ValueError("Unsupported pipeline")
    return depth, order


def plan(model, panels=6):
    choices = [pipeline(s, model, panels) for s in (1, 2)]
    costs = [order[-1][0] + 1 for _, order in choices]
    best = choose(costs) if model else min(range(2), key=costs.__getitem__)
    return choices[best][0], choices


def median_head(samples):
    """Return one median per candidate, in integer millionths of the baseline."""
    # Each row is a tile, each token a trial. Scale to integer millionths of
    # the paired baseline and break duplicate-value ties by trial position.
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected one row per candidate")
    n = x.shape[-1]
    if n % 2 == 0 or not np.isfinite(x).all() or np.any(x <= 0) or np.any(x >= 1024):
        raise ValueError("Expected odd trial count and positive ratios below 1024")
    costs = np.rint(x * 1e6)
    ids = np.arange(n)
    scores = -costs * n - ids
    for _ in range(n // 2):
        winner = attend(scores, ids)
        gate = np.maximum(1 - np.abs(ids - winner[:, None]), 0)
        scores -= gate * ((1024e6 + 1) * n)
    return attend(scores, costs)


def select(names, rows, model):
    if model:
        samples = [[row[k] / row[REFERENCE] for row in rows.values()] for k in names]
        return names[choose(median_head(samples))]
    return min(names, key=lambda k: round(1e6 * ratio(rows, k, REFERENCE)))


def microseconds(fn, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1000)
    return median(samples)


def compare(label, f, repeats):
    results = []
    times = []
    for model in (False, True):
        results.append(f(model))
        times.append(microseconds(lambda: f(model), repeats))
    if results[0] != results[1]:
        raise ValueError(f"{label}: conventional and transformer disagree: {results}")
    print(
        f"{label}: matched, conventional {times[0]:.1f} us, transformer {times[1]:.1f} us"
    )
    return results[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--repeats", type=int, default=21)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--build", action="store_true", help="compile the transformer-selected winners"
    )
    options.add_argument(
        "--shortlist",
        action="store_true",
        help="compile the four proposed tiles and the reference before measuring",
    )
    args = parser.parse_args()
    mask, costs = compare(
        "layout",
        lambda model: layout_model() if model else layout_reference(),
        args.repeats,
    )
    if layout_vectorized() != (mask, costs):
        raise ValueError("Vectorized bank counts disagree")
    print(
        f"Vectorized bank counts {microseconds(layout_vectorized, args.repeats):.1f} us"
    )
    depth, plans = compare("pipeline", plan, args.repeats)
    print(
        "mask",
        mask,
        "wave peaks",
        costs,
        "stages",
        depth,
        "issue slots",
        [o[-1][0] + 1 for _, o in plans],
    )
    grid = {
        f"tile-{m}-{n}-{d}-{x}": (m, n, d, x)
        for m, n, (d, _), x in itertools.product((32, 64), (32, 64), plans, (0, mask))
    }
    shortlist = {name: cfg for name, cfg in grid.items() if cfg[2:] == (depth, mask)}
    if args.shortlist:
        out = Path("tiles/shortlist")
        out.mkdir(parents=True, exist_ok=True)
        for config in [grid[REFERENCE], *shortlist.values()]:
            build(out, *config)
        return
    train = read_results(args.data / "tiles-501.csv")
    test = read_results(args.data / "tiles-502.csv")
    if not train or train.keys() != test.keys():
        raise ValueError("Expected matching training and validation shapes")
    keys = next(iter(train.values()))[0].keys()
    if keys != grid.keys() and keys != shortlist.keys() | {REFERENCE}:
        raise ValueError("Expected the original grid or model shortlist with reference")
    selected = set()
    for shape, rows in train.items():
        held = test[shape]
        if any(row.keys() != keys for batch in (rows, held) for row in batch.values()):
            raise ValueError("Missing timing or unexpected tile")
        names = list(rows[0])
        name = compare(shape, lambda model: select(names, rows, model), args.repeats)
        print(
            name,
            "validation time / reference",
            round(ratio(held, name, REFERENCE), 5),
            "shortlist / measured grid",
            round(ratio(held, select(list(shortlist), rows, True), name), 5),
        )
        selected.add(grid[name])
    if args.build:
        out = Path("tiles/winners")
        out.mkdir(parents=True, exist_ok=True)
        for config in sorted(selected):
            build(out, *config)


if __name__ == "__main__":
    main()
