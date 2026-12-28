"""Programmed attention on operand tokens and live fragment groups."""

import argparse
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np

import schedule
from schedule import attend


def dependencies(ops):
    """Produce a schedule.dependencies-compatible matrix for single-destination ops."""
    n = len(ops)
    if not n:
        return np.zeros((0, 0), dtype=int)
    # Embed integer register labels densely. The extra token never matches.
    flat = np.fromiter((r for op in ops for r in op), dtype=np.int64)
    _, labels = np.unique(flat, return_inverse=True)
    length = np.array([len(op) for op in ops])
    fields = np.full((n, length.max()), -1)
    fields[np.arange(fields.shape[1]) < length[:, None]] = labels
    dst = fields[:, 0]
    pos = np.arange(1, n + 1)
    graph = np.zeros((n, n))
    past = pos[:, None] > pos
    future = pos[:, None] < pos
    for field, query in enumerate(fields.T):
        # -(q-k)^2 is a dot product of quadratic register embeddings.
        # A zero-score sentinel beats every nonmatch.
        affinity = -(n + 1) * (query[:, None] - dst) ** 2
        prev = np.where(past, affinity + pos, -1)
        writer = attend(np.pad(prev, ((0, 0), (0, 1))))[:, :n]
        lag = schedule.LATENCY if field else 1
        graph += np.maximum(0, lag * writer.T - graph)
        if field:
            following = np.where(future, affinity + n + 1 - pos, -1)
            overwrite = attend(np.pad(following, ((0, 0), (0, 1))))[:, :n]
            graph += np.maximum(0, overwrite - graph)
    return graph.astype(int)


def positive(x):
    return np.maximum(0, x) - np.maximum(0, x - 1)


def color(events):
    """Read (fragment, position, is_mma) tokens and emit a first-fit coloring."""
    keys, pos, mma = np.asarray(events).T
    groups = np.unique(keys)
    same = groups[:, None] == keys
    first = attend(np.where(same, -pos, -np.inf)) @ pos
    last = attend(np.where(same, pos, -np.inf)) @ pos
    use = attend(np.where(same & (mma == 1), -pos, -np.inf)) @ pos

    disjoint = positive(first[:, None] - last)
    n = len(groups)
    overlap = 1 - disjoint - disjoint.T - np.eye(n)
    degree = overlap.sum(axis=1)
    pinned = (groups >= 120) & (groups < 132)
    assigned = np.diag(pinned.astype(float))
    # These disjoint palettes consist of aligned four- and two-register
    # blocks respectively. The three epilogue address groups are fixed.
    pool = (groups[:, None] < 132) == (groups < 132)
    allowed = pool & ~pinned
    rank = (degree * (pos.max() + 1) - use) * (n + 1) - np.arange(n)
    for _ in range(n - pinned.sum()):
        vertex = attend(np.where(assigned.sum(axis=1) == 0, rank, -np.inf))
        # Read the selected overlap row, then sum occupied colors using
        # binary linear attention over the neighbor assignment vectors.
        hood = vertex @ overlap
        occupied = hood @ assigned
        free = (vertex @ allowed) - positive(occupied)
        if not np.any(free == 1):
            raise ValueError("Fragment palette exhausted")
        selected = attend(np.where(free == 1, -groups, -np.inf))
        assigned += np.maximum(0, vertex[:, None] + selected - 1)

    return groups, (assigned @ groups).astype(int), int(degree.sum() // 2)


def micros(function, *args):
    return median(repeat(lambda: function(*args), number=5, repeat=7)) * 1e6 / 5


def compare(ops):
    graph = dependencies(ops)
    if not np.array_equal(graph, schedule.dependencies(ops)):
        raise ValueError("Incorrect dependency graph")
    order = schedule.transformer(graph, bonus=False)
    if order != schedule.list_schedule(graph):
        raise ValueError("Different issue schedule for the same policy")
    schedule.validate(ops, order)


def listing(path):
    from binary import ROW

    rows = ROW.findall(path.read_text())
    ops = [op.strip().replace(".reuse", "") for _, op, *_ in rows]
    words = [int(hi + lo, 16) for _, _, lo, hi in rows]
    return ops, words


def main():
    from allocate import color as assign
    from allocate import recolor_words
    from plan_gemm import plan, region_operands, variant

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listing", type=Path)
    parser.add_argument(
        "--colors",
        type=Path,
        help="check previous colored.sass and net-colored.sass images",
    )
    cli = parser.parse_args()
    ops, words = listing(cli.listing)
    _, _, regs = plan(ops, words)

    rng = np.random.default_rng(107)
    for size in (16, 64, 128, 256):
        for _ in range(16):
            block = rng.integers(0, 32, (size, 4)).tolist()
            compare(block)
        print(
            f"FFMA {size}: conventional {micros(schedule.dependencies, block):.1f} us, transformer {micros(dependencies, block):.1f} us"
        )
    operands = region_operands(regs)
    print(
        f"GEMM dependencies: conventional {micros(schedule.dependencies, operands):.1f} us, transformer {micros(dependencies, operands):.1f} us"
    )
    for mode in ("list", "net"):
        args = (ops, words, mode, 6, 2, 1)
        baseline = variant(*args)[0]
        result = variant(*args, graph_builder=dependencies)[0]
        if result != baseline:
            raise ValueError("Different scheduled image")
        print(mode, "GEMM schedule matches")
    mask = (1 << 105) - 1
    decode = {w & mask: op for w, op in zip(words, ops)}
    for name, image in (("colored", words), ("net-colored", result)):
        block = [decode[w & mask] for w in image]
        mapping = assign(block, True, False)
        if assign(block, False, False) != mapping:
            raise ValueError("Different physical register assignments")
        if cli.colors:
            expected = listing(cli.colors / (name + ".sass"))[1]
            if expected != recolor_words(block, image, mapping)[0]:
                raise ValueError(
                    f"{name} disagrees with the recorded instruction words"
                )
            print(name, "all", len(expected), "instruction words match")
        print(
            f"{name} allocation: conventional {micros(assign, block, False, False):.1f} us, transformer {micros(assign, block, True, False):.1f} us"
        )


if __name__ == "__main__":
    main()
