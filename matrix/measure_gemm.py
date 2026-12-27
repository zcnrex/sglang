"""Compare compiled sm_107a GEMMs. Supply the original cubin first."""

import csv
import ctypes as ct
import hashlib
import os
import random
import sys
from pathlib import Path
from statistics import median

import torch

cuda = ct.CDLL("libcuda.so.1")


def check(status):
    if status:
        message = ct.c_char_p()
        cuda.cuGetErrorString(status, ct.byref(message))
        raise RuntimeError(f"CUDA driver error {status}: {message.value}")


def load(path):
    module, fn = ct.c_void_p(), ct.c_void_p()
    check(cuda.cuModuleLoad(ct.byref(module), os.fsencode(path)))
    check(cuda.cuModuleGetFunction(ct.byref(fn), module, b"gemm"))
    print(path, hashlib.sha256(Path(path).read_bytes()).hexdigest(), flush=True)
    tile = Path(path).stem.split("-")
    if tile[0] == "tile":
        _, wm, wn, _, _ = tile
        return module, fn, 2 * int(wm), 2 * int(wn), 32
    return module, fn, 256, 64, 16


def eviction_buffer():
    device, size = ct.c_int(), ct.c_int()
    check(cuda.cuCtxGetDevice(ct.byref(device)))
    check(cuda.cuDeviceGetAttribute(ct.byref(size), 38, device))  # L2 cache bytes
    if size.value <= 0:
        raise RuntimeError("Expected nonzero L2 size")
    print(f"Eviction buffer: {3 * size.value} bytes", flush=True)
    return torch.empty(3 * size.value // 4, dtype=torch.int32, device="cuda").random_()


def benchmark(shape, kernels, flush, trials, rng, writer):
    m, n, k = map(int, shape.split("x"))
    if (
        min(m, n, k) <= 0
        or any(m % tm or n % tn or k % tk for _, _, tm, tn, tk in kernels)
        or max(m * n, m * k, n * k) >= 2**31
    ):
        raise ValueError(
            f"Expected positive multiples of the tile dimensions with 32-bit indexing: {shape}"
        )

    a = torch.empty((m, k), device="cuda", dtype=torch.float16)
    b = torch.empty((n, k), device="cuda", dtype=torch.float16)
    out = torch.empty((m, n), device="cuda", dtype=torch.float32)
    args = (
        ct.c_void_p(a.data_ptr()),
        ct.c_void_p(b.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_int(n),
        ct.c_int(k),
    )
    params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)

    def launch(index):
        _, fn, tm, tn, _ = kernels[index]
        check(
            cuda.cuLaunchKernel(
                fn, n // tn, m // tm, 1, 128, 1, 1, 0, stream, params, None
            )
        )

    # Integer products and partial sums are exactly representable at the tested K.
    a.random_(-7, 8)
    b.random_(-7, 8)
    reference = a.float() @ b.float().T
    for i, path in enumerate(sys.argv[1:]):
        out.fill_(float("nan"))
        launch(i)
        if not torch.equal(out, reference):
            raise ValueError(f"{shape} {path}: exact GEMM reference mismatch")
    a.normal_()
    b.normal_()
    out.fill_(float("nan"))
    launch(0)
    if not out.isfinite().all():
        raise ValueError(f"{shape}: nonfinite baseline output")
    reference.copy_(out)
    for i, path in enumerate(sys.argv[1:]):
        out.fill_(float("nan"))
        launch(i)
        if not torch.equal(out.view(torch.int32), reference.view(torch.int32)):
            raise ValueError(f"{shape} {path}: bitwise mismatch against baseline")
    print(f"{shape}: all variants passed exact and bitwise checks", flush=True)

    order = list(range(len(kernels)))
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in order
    ]
    ratios = [[] for _ in order]
    for trial in range(-5, trials):
        rng.shuffle(order)
        for i in order:
            start, end = events[i]
            flush.add_(1)
            start.record()
            launch(i)
            end.record()
        torch.cuda.current_stream().synchronize()
        if trial < 0:
            continue
        times = [1000 * start.elapsed_time(end) for start, end in events]
        for i, path in enumerate(sys.argv[1:]):
            ratio = times[i] / times[0]
            ratios[i].append(ratio)
            writer.writerow((m, n, k, trial, path, times[i], ratio))

    for path, values in zip(sys.argv[1:], ratios):
        values.sort()
        print(
            f"{shape} {path} time/baseline median={median(values):.5f} p10={values[int(0.1 * trials)]:.5f} p90={values[int(0.9 * trials)]:.5f}",
            flush=True,
        )


def main():
    seed = int(os.environ.get("SEED", 107))
    trials = int(os.environ.get("TRIALS", 31))
    shapes = os.environ.get("SHAPES", "1024x4096x4096,2048x2048x2048,4096x4096x4096")
    if len(sys.argv) < 3 or trials < 1:
        raise SystemExit(
            "Supply baseline.cubin and at least one candidate, with TRIALS >= 1"
        )
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (10, 7):
        raise RuntimeError("Expected SM107")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    rng = random.Random(seed)
    flush = eviction_buffer()
    kernels = [load(path) for path in sys.argv[1:]]
    with open(os.environ.get("GEMM_CSV", "gemm.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("m", "n", "k", "trial", "variant", "us", "ratio"))
        for shape in shapes.split(","):
            benchmark(shape, kernels, flush, trials, rng, writer)
            f.flush()
    for module, *_ in kernels:
        check(cuda.cuModuleUnload(module))


if __name__ == "__main__":
    main()
