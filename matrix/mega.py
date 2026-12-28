import csv
import ctypes as ct
import os
import random
import statistics
from pathlib import Path

import deep_gemm as dg
import torch
import torch.distributed as dist
from plan_mega import variants

HIDDEN, INTERMEDIATE, EXPERTS, TOP = 7168, 3072, 36, 8


def weight(rows, cols):
    packed = torch.randint(
        -128, 128, (EXPERTS, rows, cols // 2), dtype=torch.int8, device="cuda"
    )
    scales = torch.full((EXPERTS, rows, cols // 32), 2.0**-7, device="cuda")
    return packed, dg.transform_sf_into_required_layout(
        scales, rows, cols, (1, 32), EXPERTS
    )


def setup():
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_capability() != (10, 7):
        raise RuntimeError("Expected SM107")
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.manual_seed(int(os.getenv("SEED", "107")) + 900 + rank)
    dg.set_num_sms(dg.get_num_sms() - 2)
    torch.cuda.set_stream(torch.cuda.Stream())
    buffer = dg.get_symm_buffer_for_mega_moe(
        dist.group.WORLD,
        EXPERTS * dist.get_world_size(),
        8192,
        TOP,
        HIDDEN,
        INTERMEDIATE,
        mma_type="fp8xfp4",
        activation="swiglu_soft_clamp",
    )
    weights = dg.transform_weights_for_mega_moe(
        weight(2 * INTERMEDIATE, HIDDEN),
        weight(HIDDEN, INTERMEDIATE),
        activation="swiglu_soft_clamp",
    )
    return buffer, weights


def workload(buf, weights, count):
    x = torch.randn(count, HIDDEN, dtype=torch.bfloat16, device="cuda")
    scores, ids = torch.randn(count, buf.num_experts, device="cuda").topk(TOP)
    dg.mega_moe_pre_dispatch(
        x,
        ids.int(),
        scores.softmax(-1),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        count,
    )
    out = torch.empty_like(x)

    def step():
        dg.fp8_fp4_mega_moe(
            out,
            *weights,
            buf,
            activation="swiglu_soft_clamp",
            activation_clamp=10.0,
            fast_math=True,
        )

    return step, out


graphs = ct.CDLL("./graphs.so")
ptr = ct.c_void_p
for name, result, args in [
    ("begin_capture", None, [ptr]),
    ("end_capture", ptr, [ptr]),
    ("symbol", ct.c_char_p, [ptr]),
    ("make_replay", ptr, [ptr, ct.c_char_p]),
    ("replay", None, [ptr, ptr]),
    ("release_capture", None, [ptr]),
    ("release_replay", None, [ptr]),
]:
    fn = graphs[name]
    fn.restype, fn.argtypes = result, args
    graphs.__dict__[name] = fn


def capture(step, stream):
    graphs.begin_capture(stream)
    step()
    c = graphs.end_capture(stream)
    sym = graphs.symbol(c)
    cache = Path(os.environ["DG_JIT_CACHE_DIR"])
    dist.barrier()
    (src,) = [p for p in cache.rglob("kernel.cubin") if sym + b"\x00" in p.read_bytes()]
    return c, src


def original_runs(c, src, count):
    if not dist.get_rank():
        print(count, "captured", src)
        paths = variants(src, count)
    else:
        paths = None
    data = [paths]
    dist.broadcast_object_list(data)
    paths = {"ptxas": None, "reload": src, **data[0]}
    return {
        name: graphs.make_replay(c, os.fsencode(path) if path else None)
        for name, path in paths.items()
    }


def measure(buf, weights, count, writer, seed):
    step, out = workload(buf, weights, count)
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    ref = out.clone()
    if not ref.isfinite().all() or not ref.count_nonzero():
        raise ValueError("Expected finite, nonzero output")
    captures = []

    def add_capture():
        c, src = capture(step, stream)
        captures.append(c)
        return c, src

    if os.environ.get("MEGA_STUDY") == "joint":
        from mega_search import joint_runs

        runs = joint_runs(graphs, step, add_capture, count)
    else:
        runs = original_runs(*add_capture(), count)
    for name, r in runs.items():
        out.fill_(float("nan"))
        graphs.replay(r, stream)
        if not out.isfinite().all() or not torch.equal(
            ref.view(torch.int16), out.view(torch.int16)
        ):
            raise ValueError(
                f"{name} {count} mismatch {(ref.float() - out.float()).abs().max()}"
            )
    if not dist.get_rank():
        print(count, "all correct")
    trials = int(os.getenv("TRIALS", "41"))
    repeat = int(os.getenv("REPEAT", "8"))
    rng = random.Random(seed)
    order = list(runs)
    times = []
    events = {
        name: (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for name in order
    }
    for trial in range(-5, trials):
        rng.shuffle(order)
        dist.barrier()
        for name in order:
            start, end = events[name]
            graphs.replay(runs[name], stream)
            start.record()
            for _ in range(repeat):
                graphs.replay(runs[name], stream)
            end.record()
        torch.cuda.synchronize()
        if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
            raise ValueError(f"{name} changed output in timed loop")
        if trial >= 0:
            times.append(
                [1000 * s.elapsed_time(e) / repeat for s, e in events.values()]
            )
    t = torch.tensor(times, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    if not dist.get_rank():
        for name, col in zip(runs, t.T):
            ratios = (col / t[:, 0]).tolist()
            print(
                count,
                name,
                round(statistics.median(col.tolist()), 3),
                "ratio",
                round(statistics.median(ratios), 5),
                "wins",
                sum(x < 1 for x in ratios),
            )
            for i, (duration, ratio) in enumerate(zip(col.tolist(), ratios)):
                writer.writerow((count, i, name, duration, ratio))
    for r in runs.values():
        graphs.release_replay(r)
    for c in captures:
        graphs.release_capture(c)


if __name__ == "__main__":
    buf, weights = setup()
    seed = int(os.environ.get("SEED", "107"))
    with open(
        f"mega-{seed}.csv" if not dist.get_rank() else os.devnull, "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(("tokens", "trial", "variant", "us", "ratio"))
        for count in map(int, os.getenv("TOKENS", "8,64,256,1024,4096").split(",")):
            measure(buf, weights, count, writer, seed)
            f.flush()
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
