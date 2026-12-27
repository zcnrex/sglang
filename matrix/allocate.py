"""Color aligned physical fragment groups in the audited register GEMM."""

from collections import defaultdict
from pathlib import Path

from binary import emit, field, read
from plan_gemm import plan, registers, variant


def color(ops):
    # Live ranges begin at the loop header for D=C (a loop-carried value),
    # and at the defining loads for B. All C registers start at zero. R120+
    # become epilogue addresses, so those accumulators are precolored.
    ranges, uses = {}, defaultdict(list)
    for i, op in enumerate(ops):
        if op.startswith("LDG.E "):
            dst, _ = registers(op)
            if 198 <= dst < 210:
                ranges.setdefault(dst & ~1, [i, i])
        elif op.startswith("HMMA."):
            dst, _, b, c = registers(op)
            if c != dst:
                raise ValueError("Expected a tied accumulator")
            ranges[dst] = [0x80, i]
            uses[dst].append(i)
            if 198 <= b < 210:
                uses[b].append(i)
                ranges[b][1] = i
        elif op.startswith("STG.E "):
            _, r = registers(op)
            ranges[r & ~3][1] = i
    neighbors = {
        r: {s for s, (c, d) in ranges.items() if s != r and a <= d and c <= b}
        for r, (a, b) in ranges.items()
    }
    if set(ranges) != set(range(4, 132, 4)) | set(range(198, 210, 2)):
        raise ValueError("Unexpected set of live ranges")
    width = {r: 4 if r < 132 else 2 for r in ranges}
    assigned = {r: r for r in ranges if 120 <= r < 132}
    for r in sorted(ranges, key=lambda x: (-len(neighbors[x]), uses[x][0])):
        if r in assigned:
            continue
        taken = {
            k
            for s in neighbors[r]
            if s in assigned
            for k in range(assigned[s], assigned[s] + width[s])
        }
        palette = range(4, 120, 4) if width[r] == 4 else range(198, 210, 2)
        assigned[r] = next(
            base for base in palette if taken.isdisjoint(range(base, base + width[r]))
        )
    mapping = {r + j: assigned[r] + j for r in ranges for j in range(width[r])}
    if set(mapping) != set(mapping.values()) or not any(
        r != s for r, s in mapping.items()
    ):
        raise ValueError("Expected a nonidentity physical register permutation")
    print(
        len(ranges),
        "groups",
        sum(map(len, neighbors.values())) // 2,
        "edges",
        sum(k != v for k, v in mapping.items()),
        "registers renamed",
    )
    return mapping


def recolor(src, dst):
    ops, words = read(src)
    mapping = color(ops)
    new = words.copy()
    expected = ops.copy()
    for i, op in enumerate(ops):
        if op.startswith("HMMA."):
            fields = [(16, 0), (32, 2), (64, 3)]
        elif op.startswith("LDG.E "):
            fields = [(16, 0)]
        elif op.startswith("STG.E "):
            fields = [(32, 1)]
        else:
            continue
        regs = list(registers(op))
        for shift, index in fields:
            r = regs[index]
            if (words[i] >> shift) & 255 != r:
                raise ValueError(f"Unexpected register field at {i}")
            regs[index] = mapping.get(r, r)
            new[i] = field(new[i], shift, 8, regs[index])
        expected[i] = tuple(regs)
    emit(src, dst, words, new)
    decoded, _ = read(dst)
    for i, (actual, want) in enumerate(zip(decoded, expected)):
        if isinstance(want, tuple) and registers(actual) != want:
            raise ValueError(f"Wrong register operand at {i}")


if __name__ == "__main__":
    src = Path("gemm.cubin")
    ops, words = read(src)
    plan(ops, words)
    out = Path("colors")
    out.mkdir(exist_ok=True)
    net = out / "net.cubin"
    emit(src, net, words, variant(ops, words, "net", 6, 2, 1)[0])
    recolor(src, out / "colored.cubin")
    recolor(net, out / "net-colored.cubin")
