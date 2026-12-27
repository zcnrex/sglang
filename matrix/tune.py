"""Search for a conflict-free shared layout and compile the resource-feasible tiles."""

import itertools
import subprocess
import re
from pathlib import Path

from binary import read


def vector(r, col, mask):
    return (4 * r + col // 8) ^ ((r >> 1) & mask)


def conflicts(mask):
    # For each 128-byte wave, count distinct 32-bit addresses per bank.
    # ldmatrix.x4 has four groups of eight row addresses. cp.async writes
    # 16 bytes per lane, also grouped eight lanes at a time.
    def wave(group):
        banks = [set() for _ in range(32)]
        for v in group:
            for addr in range(4 * v, 4 * v + 4):
                banks[addr % 32].add(addr)
        return max(map(len, banks))

    if {vector(i // 4, 8 * (i % 4), mask) for i in range(512)} != set(range(512)):
        raise ValueError("Not a permutation")
    peak = 0
    for sub in (0, 16):
        for start in range(0, 32, 8):
            lanes = range(start, start + 8)
            a = [vector(lane % 16, sub + 8 * (lane // 16), mask) for lane in lanes]
            b = [
                vector(lane % 8 + 8 * (lane // 16), sub + 8 * ((lane // 8) % 2), mask)
                for lane in lanes
            ]
            peak = max(peak, wave(a), wave(b))
    copy = max(
        wave(vector(v // 4, 8 * (v % 4), mask) for v in range(i, i + 8))
        for i in range(0, 512, 8)
    )
    return peak, copy


def build(folder, wm, wn, stages, mask):
    shared = stages * 2 * (wm + wn) * 64
    if shared > 48 * 1024 or wm * wn // 32 > 255:
        raise ValueError("Outside static shared or accumulator budget")
    path = folder / f"tile-{wm}-{wn}-{stages}-{mask}.cubin"
    log = subprocess.run(
        [
            "nvcc",
            "-arch=sm_107a",
            "-O3",
            "-Xptxas=-v",
            "-cubin",
            f"-DWM={wm}",
            f"-DWN={wn}",
            f"-DSTAGES={stages}",
            f"-DXOR_MASK={mask}",
            "matrix/tiled.cu",
            "-o",
            str(path),
        ],
        check=True,
        stderr=subprocess.PIPE,
        text=True,
    ).stderr
    if "0 bytes spill stores, 0 bytes spill loads" not in log:
        raise ValueError(log)
    regs = int(re.search(r"Used (\d+) registers", log)[1])
    ops, _ = read(path)
    counts = {
        op: sum(op in x for x in ops) for op in ("LDGSTS", "LDSM", "HMMA.", "BAR.")
    }
    if not all(counts.values()):
        raise ValueError(f"Missing instruction {counts}")
    print(path, "regs", regs, "static smem", shared, counts, flush=True)


if __name__ == "__main__":
    layouts = {m: conflicts(m) for m in range(8)}
    best = min(layouts, key=lambda m: (layouts[m], m))
    if layouts[best] != (1, 1):
        raise ValueError("Expected a conflict-free layout")
    print("Predicted read/write multiplicities", layouts, "selected", best)
    folder = Path("tiles")
    folder.mkdir(exist_ok=True)
    for args in itertools.product((32, 64), (32, 64), (1, 2), (0, best)):
        build(folder, *args)
