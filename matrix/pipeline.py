"""Schedule the second K=16 half of the selected shared-memory pipeline."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from binary import emit, field, read, pack
from plan_gemm import registers
from schedule import list_schedule, transformer


def schedule_tail(ops, words, model, spacing):
    if (
        sha256(pack(words)).hexdigest()
        != "266573f570a3c927936b3cce03dcfef9b60869f3a054ca1dd1cd7ff1e101f0ef"
    ):
        raise ValueError("Unknown two-stage GEMM image")
    # Two final LDSM producers are fixed. R28 is overwritten by the
    # eighth reduction, so all earlier reads of the A fragment must finish.
    loads = [0x9E, 0x9F]
    start = 0xA0
    mma = [registers(x) for x in ops[start : start + 8]]
    if [registers(ops[i])[0] for i in loads] != [28, 20] or mma[-1] != (28, 28, 50, 16):
        raise ValueError("Unexpected fragment allocation")
    graph = np.zeros((10, 10), dtype=int)
    for j, (_, a, _, _) in enumerate(mma):
        graph[[28, 20].index(a), 2 + j] = 4
        if j != 7:
            graph[2 + j, 9] = 1
    # Keep the earliest two reductions in place to retain the distance
    # from the preceding substep and its unscoreboarded LDSM instructions.
    graph[2, 3] = 1
    graph[3, 4:9] = 1
    if model:
        slots = np.array([[-1, -1], [-2, -2]] + [[a, b] for _, a, b, _ in mma])
        b = slots[:, 1]
        order = transformer(
            graph,
            reuse=[b[:, None] == b[None, :]],
            priority=[0, 0, 0, 0, 0, 0, 4, 0, 0, 0],
        )
    else:
        order = list_schedule(graph)
    ids = [j - 2 for _, j in order if j >= 2]
    if ids[:2] != [0, 1] or ids[-1] != 7 or sorted(ids) != list(range(8)):
        raise ValueError("Invalid reduction order")
    out = words.copy()
    seen = set()
    for pos, j in enumerate(ids):
        w = words[start + j]
        _, a, b, _ = mma[j]
        wait = 0 if a in seen else (2 if a == 28 else 4)
        seen.add(a)
        w = field(w, 116, 6, wait)
        if pos < 7:
            _, aa, bb, _ = mma[ids[pos + 1]]
            w = field(w, 122, 4, int(a == aa) + 2 * int(b == bb))
            if pos >= 2:
                w = field(w, 105, 5, 16 + spacing)
        out[start + pos] = w
    print("net" if model else "list", ids, spacing)
    return out


def warp_policy(ops, words, policy):
    # Retain encoded delays, reuse flags and synchronization operations.
    new = words.copy()
    for i in range(0x69, 0xA8):
        w = words[i]
        op = ops[i]
        if (w >> 122) & 15 or (w >> 105) & 15 not in range(1, 12):
            continue
        address = op.startswith(("U", "IMAD.", "LEA ", "IADD ", "MOV "))
        shared = op.startswith("LDSM.")
        copy = op.startswith("LDGSTS.")
        if address and policy in ("address", "lead", "spread"):
            new[i] = field(w, 109, 1, 1)
        if (
            (shared and policy in ("load", "spread"))
            or (copy and policy in ("copy", "lead", "spread"))
            or (op.startswith("HMMA.") and policy == "tensor")
        ):
            new[i] = field(w, 109, 1, 0)
    return new


if __name__ == "__main__":
    src = Path("tiles/tile-32-32-2-3.cubin")
    ops, words = read(src)
    folder = Path("pipeline")
    folder.mkdir(exist_ok=True)
    for model, name in [(False, "list"), (True, "net")]:
        for spacing in (8, 4, 1):
            dest = folder / f"tile-32-32-{name}-{spacing}.cubin"
            emit(src, dest, words, schedule_tail(ops, words, model, spacing))

        for policy in ("address", "copy", "lead", "load", "spread", "tensor"):
            scheduled = schedule_tail(ops, words, model, 8)
            dest = folder / f"tile-32-32-{name}-{policy}.cubin"
            emit(src, dest, words, warp_policy(ops, scheduled, policy))
