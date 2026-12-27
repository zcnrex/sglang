"""Schedule closed copy/compute groups in JIT-compiled DeepGEMM."""

import re
from hashlib import sha256
from pathlib import Path

import numpy as np
from binary import emit, field, read, pack

from schedule import list_schedule, transformer


# Audited sm_107a EP4 instruction images. Different JIT configurations need
# their own checks of branch targets, descriptor lifetimes and TMEM layout.
IMAGES = {
    "a6ac675a05e44189d723b02ebe22247f668fbdc350e1dd12e7af7db5f490d46e",
    "e5ba1ab10570b1703a9b1b7d0ea07644bd2e5e0f5c0ec1a6c194a5634fb531c2",
    "e8cc577ed17bde90d3cd1122c242f5315793b297a6ceb0e590505c12daca6965",
    "750ca5f387575d8107fcb72e14a5313bc5fd94ae798ea543adccfde313d39b4b",
    "05f6171248f291fd7974886c3e25f29488ba193275e692f606a13cfce0c72c21",
}


def groups(ops, words):
    # Two transfers feed a common consumer. Retain the ordered pair of
    # reductions and the following NOP and commit instructions.
    for i, op in enumerate(ops[:-4]):
        if words[i] >> 110 != words[i + 1] >> 110 or words[i] >> 110 & 4095 != 15:
            continue
        triple = ops[i + 2].startswith("UTCCP.")
        mma = i + 2 + int(triple)
        if (
            op.startswith("UTCCP.")
            and ops[i + 1].startswith("UTCCP.")
            and all(x.startswith("UTCQMMA.2CTA ") for x in ops[mma : mma + 2])
        ):
            parts = [
                re.fullmatch(
                    r"UTCCP\.T\.S\.2CTA\.4x32dp128bit tmem\[(UR\d+)\+(0x[0-9a-f]+)\], gdesc\[UR\d+\]",
                    x,
                )
                for x in ops[i : i + 2]
            ]
            if (
                not all(parts)
                or parts[0][1] != parts[1][1]
                or int(parts[1][2], 16) - int(parts[0][2], 16) != 4
            ):
                continue
            if triple and (
                not ops[i - 1].startswith("ULOP3.LUT UR48,")
                or not ops[i + 1].endswith("gdesc[UR46]")
            ):
                continue
            if (words[i - 1] >> 105) & 15 < (4 if triple else 8) or not ops[
                i - 1
            ].startswith("ULOP3."):
                continue
            yield i, "tc3" if triple else "tc"
        if (
            op.startswith("UTMALDG.4D.2CTA ")
            and ops[i + 1].startswith("UTMALDG.2D.2CTA ")
            and op.split("desc")[-1] == ops[i + 1].split("desc")[-1]
        ):
            if (
                "USYNCS.ARRIVE." in ops[i + 2]
                and ((words[i - 1] >> 105) & 15) + ((words[i] >> 105) & 15) <= 11
            ):
                yield i, "tma"


def order(kind, model):
    n = {"tc": 4, "tc3": 5, "tma": 3}[kind]
    g = np.zeros((n, n), dtype=int)
    g[:2, 2] = 1
    for i in range(2, n - 1):
        g[i, i + 1] = 1
    slots = (
        transformer(g, priority=[0, 4] + [0] * (n - 2)) if model else list_schedule(g)
    )
    ids = [x for _, x in slots]
    if sorted(ids[:2]) != [0, 1] or ids[2:] != list(range(2, n)):
        raise ValueError("Invalid consumer order")
    return ids[:2]


def rewrite(ops, words, windows, model, hint):
    out = words.copy()
    for i, kind in windows:
        a, b = order(kind, model)
        if a and kind == "tma":
            prev = (words[i - 1] >> 105) & 15
            out[i - 1] = field(words[i - 1], 105, 4, prev + ((words[i] >> 105) & 15))
        for j, k in enumerate((a, b)):
            out[i + j] = field(words[i + k], 105, 5, (words[i + j] >> 105) & 31)
        # Give the issuing warp a chance to yield while copies are in flight.
        out[i + 1] = field(out[i + 1], 109, 1, 0)
    for i, op in enumerate(ops):
        if (out[i] >> 122) & 15:
            continue
        if ((out[i] >> 105) & 15) not in range(1, 12):
            continue
        if hint in ("alu", "role") and op.startswith(
            ("FFMA ", "FMUL ", "FADD ", "FSEL ", "MUFU.")
        ):
            out[i] = field(out[i], 109, 1, 0)
        if hint == "role" and (
            op.startswith("U") or " USYNCS." in op or " UTMALDG." in op
        ):
            out[i] = field(out[i], 109, 1, 1)
    return out


def variants(src, count):
    ops, words = read(src)
    digest = sha256(pack(words)).hexdigest()
    if digest not in IMAGES:
        raise ValueError(f"Unknown MegaMoE instruction image {digest}")
    windows = list(groups(ops, words))
    print(count, "windows", windows)
    if len(windows) != 9 or sum(k == "tma" for _, k in windows) != 7:
        raise ValueError("Unexpected copy groups")
    folder = Path(f"variants/{count}")
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for hint in ("base", "alu", "role"):
        for name in ("list", "net"):
            new = rewrite(ops, words, windows, name == "net", hint)
            key = f"{name}-{hint}"
            dest = folder / (key + ".cubin")
            emit(src, dest, words, new)
            paths[key] = dest
    dest = folder / "alu-only.cubin"
    emit(src, dest, words, rewrite(ops, words, [], False, "alu"))
    paths["alu-only"] = dest
    return paths
