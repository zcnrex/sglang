"""Schedule a closed region in the register-tiled 64x64 FP16 GEMM."""

import re
from hashlib import sha256
from pathlib import Path

import numpy as np
from binary import emit, field, pack, read

from schedule import list_schedule, transformer


def registers(op):
    return tuple(int(x) for x in re.findall(r"\bR(\d+)", op))


def plan(ops, words):
    if (
        sha256(pack(words)).hexdigest()
        != "e3773b552e4c54724eeb6b8ca579180ff361075155bd90d7ab9580f8929a6b25"
    ):
        raise ValueError(
            "Re-audit the loop before targeting a different compiler output"
        )
    loads = [i for i, x in enumerate(ops) if x.startswith("LDG.E ")]
    mma = [i for i, x in enumerate(ops) if x.startswith("HMMA.16816.F32 ")]
    if len(mma) != 32 or len(loads) != 32 or mma != list(range(mma[0], mma[0] + 32)):
        raise ValueError("Unsupported GEMM loop")
    tail = loads[-10:]
    if tail != list(range(tail[0], tail[0] + 10)) or [
        registers(ops[i]) for i in tail
    ] != [
        (204, 162),
        (205, 162),
        (206, 164),
        (207, 164),
        (208, 160),
        (209, 160),
        (158, 156),
        (159, 156),
        (154, 152),
        (155, 152),
    ]:
        raise ValueError("Unknown register allocation")
    if any((words[i] >> 110) & 4095 != 61 for i in tail):
        raise ValueError("Expected scoreboard 5 with no extra dependencies")
    if not all(
        x.startswith(("IADD ", "UIADD3 ", "UISETP."))
        for x in ops[tail[-1] + 1 : mma[0]]
    ):
        raise ValueError("Unsupported loop control")
    regs = [registers(ops[i]) for i in mma]
    if (
        any(d != c for d, a, b, c in regs)
        or len({r for d, *_ in regs for r in range(d, d + 4)}) != 128
    ):
        raise ValueError("Dependent accumulators")
    if {r for d, *_ in regs for r in range(d, d + 4)} & {
        r for _, a, b, _ in regs for r in (*range(a, a + 4), b, b + 1)
    }:
        raise ValueError("Input/output aliasing")
    if [(words[i] >> 116) & 63 for i in mma] != [4, 8, 16, 32] + [0] * 28:
        raise ValueError("Unexpected scoreboard waits")
    return tail, mma, regs


def region_operands(regs):
    # Include both registers of each B fragment. Accumulators are tied
    # but disjoint and A is read-only in this region.
    ops = [(r,) for r in range(204, 210)]
    ops.extend((d, a, b, b + 1, c) for d, a, b, c in regs[4:28])
    return ops


def schedule_region(regs, mode, graph_builder=None):
    # Each load produces half of one B fragment. The two phases have a fixed
    # boundary with loop bookkeeping, so retain their relative order on emission.
    nodes = list(range(4, 28))
    g = np.zeros((30, 30), dtype=int)
    for j in nodes:
        b = regs[j][2]
        if 204 <= b < 210:
            g[b - 204 : b - 202, 6 + j - 4] = 4
    if graph_builder is not None:
        predicted = graph_builder(region_operands(regs))
        if not np.array_equal(predicted, g):
            raise ValueError("Different GEMM operand dependencies")
        g = predicted
    if mode == "list":
        result = list_schedule(g)
    else:
        slots = np.array(
            [[-1 - i, -1 - i] for i in range(6)] + [list(regs[j][1:3]) for j in nodes]
        )
        peers = [v[:, None] == v[None, :] for v in slots.T]
        prior = [(i % 2) * 5 for i in range(6)]
        prior += [12 - j // 4 for j in nodes]
        result = transformer(g, reuse=peers, priority=prior)
    ids = [i for _, i in result]
    return [i for i in ids if i < 6], list(range(4)) + [
        nodes[i - 6] for i in ids if i >= 6
    ] + list(range(28, 32))


def variant(ops, words, mode, split, issue, spacing, *, graph_builder=None):
    tail, mma, regs = plan(ops, words)
    ld_order, order = schedule_region(regs, mode, graph_builder)
    if sorted(order) != list(range(32)) or sorted(ld_order) != list(range(6)):
        raise ValueError("Not a permutation")
    out = words.copy()
    # Only the first six loads move. Their address pairs are complete before
    # this run, and distinct from every destination register.
    boards = {}
    for pos, src in enumerate(ld_order + list(range(6, 10))):
        w = words[tail[src]]
        sb = 5 if not split else (0 if pos < split else 1)
        boards[registers(ops[tail[src]])[0]] = sb
        w = field(w, 110, 3, sb)
        out[tail[pos]] = field(w, 105, 5, 17 if pos == 9 else 16 + issue)
    waited = set()
    for pos, j in enumerate(order):
        w = words[mma[j]]
        _, a, b, _ = regs[j]
        needed = {boards[r] for r in (b, b + 1) if r in boards} - waited
        waits = ((w >> 116) & 63) | sum(1 << sb for sb in needed)
        waited.update(needed)
        if waits & 32:
            waited.add(5)
        w = field(w, 116, 6, waits)
        if 4 <= pos < 28:
            _, aa, bb, _ = regs[order[pos + 1]]
            w = field(w, 122, 4, int(a == aa) + 2 * int(b == bb))
        out[mma[pos]] = w
    for i in mma[:28]:
        out[i] = field(out[i], 105, 5, 16 + spacing)
    return (
        out,
        sum(i != v for i, v in enumerate(ld_order)),
        sum(i != v for i, v in enumerate(order)),
    )


if __name__ == "__main__":
    source = Path("gemm.cubin")
    ops, words = read(source)
    folder = Path("candidates")
    folder.mkdir(exist_ok=True)
    for name, mode, split, issue, spacing in [
        ("scoreboards", "list", 6, 4, 8),
        ("order", "net", 0, 4, 8),
        ("list", "list", 6, 2, 1),
        ("net", "net", 6, 2, 1),
    ]:
        new, loads, tensor = variant(ops, words, mode, split, issue, spacing)
        dest = folder / (name + ".cubin")
        emit(source, dest, words, new)
        print(dest, "loads moved", loads, "MMA moved", tensor)
