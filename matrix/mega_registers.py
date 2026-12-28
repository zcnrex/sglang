"""Recolor short scalar FFMA lifetimes in the MegaMoE activation."""

import itertools
import re

import numpy as np
from binary import field
from graph_heads import listing, positive

from schedule import attend

# Only plain scalar instructions. The temporary and the borrowed register
# may never be touched by an intervening instruction, even as a source.
FLOAT = {"FFMA", "FMUL", "FADD", "FSEL"}
SCALAR = FLOAT | {
    "FSETP.GE.AND",
    "SHF.L.U32",
    "PRMT",
    "MOV",
    "F2FP.BF16.F32.PACK_AB",
    "MUFU.EX2",
    "MUFU.RCP",
    "MUFU.TANH",
    "LOP3.LUT",
}
REG = re.compile(r"\bR(\d+)")


def links(events, model):
    """Connect each register access to the next access in this block."""
    if model:
        regs, pos = np.array(events).T
        match = (regs[:, None] == regs) & (pos[:, None] < pos)
        scores = np.where(match, pos.max() + 1 - pos, -1)
        target = attend(np.pad(scores, ((0, 0), (0, 1))), np.r_[pos, -1])
        return [int(t) for t in target]
    last = {}
    result = []
    for reg, index in reversed(events):
        result.append(last.get(reg, -1))
        last[reg] = index
    return result[::-1]


def assign(lives, holes, model):
    """First fit with a restricted palette and inclusive live intervals."""
    if not model:
        taken = {}
        for begin, end in lives:
            for reg, read, kill in holes:
                if read < begin and end < kill and taken.get(reg, -1) < begin:
                    taken[reg] = end
                    yield reg, read, kill
                    break
            else:
                yield None
        return
    regs, read, kill = np.array(holes).T
    last = np.full(len(holes), -1.0)
    ids = np.arange(len(holes))
    for begin, end in lives:
        free = positive(begin - read) * positive(kill - end) * positive(begin - last)
        index = int(
            attend(np.r_[np.where(free, len(ids) - ids, -1), 0], np.r_[ids, -1])
        )
        if index == -1:
            yield None
            continue
        last += np.maximum(0, 1 - abs(regs - regs[index])) * (end - last)
        yield holes[index]


def edits(ops, words, model):
    kinds = [op.split()[0] for op in ops]
    for ok, rows in itertools.groupby(range(len(ops)), lambda i: kinds[i] in SCALAR):
        if not ok:
            continue
        block = list(rows)
        if sum(words[i] & 0xFFFF == 0x7423 for i in block) < 2:
            continue
        fields = {i: [int(r) for r in REG.findall(ops[i])] for i in block}
        events = [(r, i) for i in block for r in sorted(set(fields[i]))]
        lives, holes = [], []
        for (r, i), j in zip(events, links(events, model)):
            if j < 0 or kinds[i] not in FLOAT or kinds[j] not in FLOAT:
                continue
            dest = fields[i][0]
            out, *args = fields[j]
            if dest != r and out == r and r not in args and not (words[i] >> 122 & 15):
                holes.append((r, i, j))
            # FFMA Rd, Ra, Rb, imm then FFMA Rd, Rd, Rc, imm. The
            # latter overwrites Rd, so the old name cannot escape.
            if (
                words[i] & 0xFFFF == words[j] & 0xFFFF == 0x7423
                and len(fields[j]) == 3
                and dest == out == r
                and args[0] == r
                and r not in args[1:]
                and not (words[j] >> 122 & 1)
            ):
                lives.append((i, j))
        if not lives or not holes:
            continue
        holes.sort()
        for (i, j), choice in zip(lives, assign(lives, holes, model)):
            if choice is not None:
                reg, read, kill = choice
                yield i, j, fields[i][0], reg, read, kill


def recolor(ops, words, model):
    plan = list(edits(ops, words, model))
    if model and plan != list(edits(ops, words, False)):
        raise ValueError("MegaMoE register assignment mismatch")
    if not plan:
        raise ValueError("No closed FFMA lifetimes")
    new = words.copy()
    for i, j, old, reg, _, _ in plan:
        for k, shift in ((i, 16), (j, 24)):
            if (words[k] >> shift) & 255 != old:
                raise ValueError("Unexpected FFMA field")
            new[k] = field(new[k], shift, 8, reg)
    return new


def verify(ops, old, new, dst):
    """Check the emitted listing, including control-flow entry points."""
    path = dst.with_suffix(".sass")
    actual, words = listing(path)
    if words != new:
        raise ValueError("Recolored image mismatch")
    labels = {
        int(loc, 16) // 16
        for loc in re.findall(r"(?m)^\S+:\s*/\*([0-9a-f]+)\*/", path.read_text())
    }
    if not labels:
        raise ValueError("Missing control-flow labels")
    expected = {}
    for i, j, r, color, read, kill in edits(ops, old, False):
        if any(read < target <= kill for target in labels):
            raise ValueError("Branch into a borrowed register lifetime")
        for k, slot in ((i, 0), (j, 1)):
            fields = expected.setdefault(k, ops[k].split(", "))
            if fields[slot].split()[-1] != f"R{r}":
                raise ValueError("Unexpected FFMA register")
            fields[slot] = fields[slot].replace(f"R{r}", f"R{color}")
    for index, operands in expected.items():
        if actual[index] != ", ".join(operands):
            raise ValueError(f"Wrong recolored operand at {index}")
    if {i for i, (a, b) in enumerate(zip(old, new)) if a != b} != expected.keys():
        raise ValueError("Changed instructions outside register assignment")
