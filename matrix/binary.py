"""Match full instruction words to the generated kernel's nvdisasm listing."""

import re
from pathlib import Path

from cases import disassemble

ROW = re.compile(
    r"/\*([0-9a-f]+)\*/\s+([^;\n]+);\s*/\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/"
)


def read(path):
    text = disassemble(path)
    if not re.search(r"\.target\s+sm_107[af]?\b", text):
        raise ValueError("Expected SM107")
    ops, words = [], []
    for loc, op, low, high in ROW.findall(text):
        if int(loc, 16) != 16 * len(words):
            raise ValueError(f"Missing instruction or multiple kernels at {loc}")
        words.append(int(high + low, 16))
        ops.append(op.strip().replace(".reuse", ""))
    if not words:
        raise ValueError("Empty listing")
    return ops, words


def pack(words):
    return b"".join(w.to_bytes(16, "little") for w in words)


def emit(src, dst, old, new):
    original = Path(src).read_bytes()
    target = pack(old)
    if len(old) != len(new) or original.count(target) != 1:
        raise ValueError("Code image mismatch")
    path = Path(dst)
    if path.resolve() == Path(src).resolve():
        raise ValueError("Refusing to modify the original")
    path.write_bytes(original.replace(target, pack(new), 1))
    if read(path)[1] != new:
        raise ValueError("Disassembly mismatch")


def field(word, shift, bits, value):
    if not 0 <= value < 1 << bits:
        raise ValueError("Control overflow")
    return (word & ~(((1 << bits) - 1) << shift)) | (int(value) << shift)
