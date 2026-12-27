"""Generate repeatable FP32 register recurrences, including cross-chain reads."""

import os
import random
import subprocess
from pathlib import Path

CASES = {
    "balanced4": (4, 0, 0),
    "balanced8": (8, 0, 0),
    "skew5": (5, 0, 1),
    "skew8": (8, 0, 1),
    "cross4": (4, 0.25, 0),
    "cross6": (6, 0.25, 0),
    "cross8": (8, 0.25, 0),
    "cross12": (12, 0.25, 0),
    "dense4": (4, 0.8, 0),
    "dense6": (6, 0.8, 0),
    "dense8": (8, 0.8, 0),
    "dense12": (12, 0.8, 0),
}


def source(name):
    width, probability, skew = CASES[name]
    rng = random.Random(int(os.environ.get("GRAPH_SEED", "179")) + width)
    body = []
    for i in range(128):
        dst = rng.randrange(width) if skew and i % 2 else i % width
        src = (
            f"a{(dst + rng.randrange(1, width)) % width}"
            if rng.random() < probability
            else f"b{(i // width + dst) % 2}"
        )
        body.append(f"a{dst} = __fmaf_rn({src}, x, a{dst});")
    init = [
        f"float {var} = in[i + {j} * stride];"
        for j, var in enumerate(["x", "b0", "b1"] + [f"a{k}" for k in range(width)])
    ]
    stores = [f"out[i + {j} * stride] = a{j};" for j in range(width)]
    return "\n".join(
        [
            'extern "C" __global__ void work(float* __restrict__ out, const float* __restrict__ in, int loops) {',
            "const int i = threadIdx.x + blockIdx.x * blockDim.x;",
            "const int stride = gridDim.x * blockDim.x;",
            *init,
            "#pragma unroll 1",
            "for (int step=0; step<loops; ++step) {",
            *body,
            "}",
            *stores,
            "}",
            "",
        ]
    )


def disassemble(path):
    text = subprocess.check_output(["nvdisasm", "-hex", "-c", str(path)], text=True)
    path.with_suffix(".sass").write_text(text)
    return text


if __name__ == "__main__":
    for name in CASES:
        path = Path(name + ".cu")
        path.write_text(source(name))
        subprocess.run(
            [
                "nvcc",
                "-arch=sm_107a",
                "-O3",
                "-cubin",
                str(path),
                "-o",
                name + ".cubin",
            ],
            check=True,
        )
        disassemble(Path(name + ".cubin"))
