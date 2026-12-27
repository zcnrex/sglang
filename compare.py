"""Only rewrites plain FFMA runs in the generated single-entry test kernels."""

import csv
import os
import re
from functools import partial
from itertools import groupby
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from cases import CASES, disassemble
from schedule import (
    LATENCY,
    dependencies,
    list_schedule,
    reusable,
    transformer,
    validate,
)

ROW = re.compile(
    r"/\*([0-9a-f]+)\*/\s+([^;\n]+);\s*/\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/"
)
PLAIN = re.compile(r"FFMA R\d+, R\d+, R\d+, R\d+")


def parse(text):
    if not re.search(r"\.target\s+sm_107a\b", text):
        raise ValueError("Expected an sm_107a cubin")
    rows = []
    for address, op, lo, hi in ROW.findall(text):
        if int(address, 16) != 16 * len(rows):
            raise ValueError("Expected a contiguous, single-function listing")
        rows.append((op.strip().replace(".reuse", ""), int(hi + lo, 16)))
    if not rows or sum(op.startswith("FFMA ") for op, _ in rows) != 128:
        raise ValueError("Unexpected compiler output")
    return rows


def eligible(row):
    op, word = row
    return (
        bool(PLAIN.fullmatch(op))
        and (word >> 110) & 0xFFF == 63
        and 1 <= ((word >> 105) & 15) <= LATENCY
    )


def regions(rows):
    for valid, group in groupby(range(len(rows)), key=lambda i: eligible(rows[i])):
        run = list(group)
        if valid and len(run) >= 24:
            # Retain both ends. A four-slot gap at each cut isolates outside users.
            yield run[4], run[-4]


def controlled(word, wait, op, following):
    if not 1 <= wait <= LATENCY:
        raise ValueError("Unexpected issue distance")
    regs = op[5:].split(", ")
    after = following[5:].split(", ")
    hints = 0
    if os.environ.get("NO_REUSE") != "1":
        for slot in range(1, 4):
            if regs[slot] == after[slot] and regs[slot] != regs[0]:
                hints |= 1 << (121 + slot)
    return (word & ~((15 << 122) | (31 << 105))) | ((wait + 16) << 105) | hints


def rewrite(dest, rows, a, b, order):
    # All variants retain four-slot gaps at both cuts and identical yield rules.
    op, word = rows[a - 1]
    dest[a - 1] = (op, controlled(word, LATENCY, op, rows[a + order[0][1]][0]))
    for j, (cycle, i) in enumerate(order):
        gap = order[j + 1][0] - cycle if j + 1 < len(order) else LATENCY
        following = a + order[j + 1][1] if j + 1 < len(order) else b
        op, word = rows[a + i]
        dest[a + j] = (op, controlled(word, gap, op, rows[following][0]))


def original_order(g):
    slots = []
    for i in range(len(g)):
        t = slots[-1][0] + 1 if slots else 0
        for j in g[:, i].nonzero()[0]:
            t = max(t, slots[j][0] + int(g[j, i]))
        slots.append((t, i))
    return slots


def pack(rows):
    return b"".join(word.to_bytes(16, "little") for _, word in rows)


def write_variant(name, tag, original, rows, patched):
    block = pack(rows)
    if original.count(block) != 1:
        raise ValueError("Listing does not identify one exact code image")
    path = Path(f"{name}-{tag}.cubin")
    path.write_bytes(original.replace(block, pack(patched), 1))
    if parse(disassemble(path)) != patched:
        raise ValueError(f"Disassembly mismatch for {path}")


def timed(fn, g):
    samples = []
    for _ in range(6):
        start = perf_counter_ns()
        order = fn(g)
        samples.append((perf_counter_ns() - start) / 1000)
    return order, median(samples[1:])


def compare(name):
    rows = parse(Path(name + ".sass").read_text())
    original = Path(name + ".cubin").read_bytes()
    variants = {tag: rows.copy() for tag in ("list", "net", "local", "control")}
    results = []
    for a, b in regions(rows):
        ops = [tuple(map(int, re.findall(r"R(\d+)", op))) for op, _ in rows[a:b]]
        g = dependencies(ops)
        base, base_us = timed(list_schedule, g)
        net, net_us = timed(transformer, g)
        masks = reusable(ops)
        local, local_us = timed(partial(transformer, reuse=masks), g)
        same, same_us = timed(partial(list_schedule, bonus=True, reuse=masks), g)
        if (
            transformer(g, False) != base
            or list_schedule(g, True) != net
            or same != local
        ):
            raise ValueError("Policy ablation mismatch")
        result = dict(
            case=name,
            start=a,
            n=b - a,
            list_us=base_us,
            net_us=net_us,
            local_us=local_us,
            same_us=same_us,
            moved=sum(i != j for (_, i), (_, j) in zip(base, net)),
        )
        for tag, order in (
            ("list", base),
            ("net", net),
            ("local", local),
            ("control", original_order(g)),
        ):
            validate(ops, order)
            rewrite(variants[tag], rows, a, b, order)
            result[tag + "_slots"] = order[-1][0] + 1
        results.append(result)
    if not results:
        raise ValueError(f"No eligible FFMA region in {name}")
    for tag, patched in variants.items():
        write_variant(name, tag, original, rows, patched)
    print(name, len(results), sum(r["n"] for r in results), "scheduled", flush=True)
    return results


if __name__ == "__main__":
    with open("manifest.txt", "w") as f:
        for name, (width, _, _) in CASES.items():
            print(name, width, file=f)
    results = [r for name in CASES for r in compare(name)]
    with open("schedules.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
