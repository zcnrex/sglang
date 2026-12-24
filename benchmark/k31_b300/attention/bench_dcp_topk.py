"""A/B the default DCP merge vs opt-in fused selection on one B300 node.

torchrun --standalone --nproc-per-node 8 benchmark/k31_b300/attention/bench_dcp_topk.py
Synthetic, unique scores make the exact positions on each rank unambiguous.
Use the registered multi-GPU suite separately for ties, NaNs and fallback.
"""

import argparse
import json
import os
import statistics
from unittest.mock import patch

import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.srt.layers.attention.dsa import dsa_dcp_sharded as dsa
from sglang.srt.runtime_context import get_parallel

WORLD, K, PAGE = 8, 2048, 64


def fixture(rows, length, rank, seed, device, capacity):
    gen = torch.Generator(device=device).manual_seed(seed)
    # The scale is a power of two so distinct logits remain distinct in FP32.
    score = torch.stack(
        [torch.randperm(length, generator=gen, device=device) for _ in range(rows)]
    )
    chosen = score.topk(K).indices
    expected = torch.where(chosen % WORLD == rank, chosen // WORLD, -1)
    local = (score[:, rank::WORLD].float() - length // 2) / 32768
    n = local.shape[1]
    local = torch.nn.functional.pad(local, (0, -n % 4), value=-torch.inf)
    lens = torch.full((rows,), length, device=device, dtype=torch.int32)
    pages = (capacity + WORLD * PAGE - 1) // (WORLD * PAGE)
    table = torch.arange(pages, device=device, dtype=torch.int32).repeat(rows, 1)
    return (local, torch.full_like(lens, n), lens, table), expected.int().sort().values


def capture(inputs, fused):
    counts = torch.empty_like(inputs[1])

    def call():
        # Both kernels consume the same scores. The paged fallback needs a
        # plan, so require that both fast paths are usable before capture.
        return dsa.dcp_local_topk(*inputs, K, PAGE, None, counts)

    with patch.object(dsa, "_FUSED_TOPK", fused):
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            slots = call()
    return graph, slots, counts


def validate(graphs, expected):
    for graph, slots, counts in graphs:
        graph.replay()
        want = (expected >= 0).sum(1)
        padding = torch.arange(K, device=expected.device)[None, :] >= want[:, None]
        ok = (
            torch.equal(slots.sort().values, expected)
            and torch.equal(counts, want)
            and torch.equal(slots == -1, padding)
        )
        flag = torch.tensor(int(ok))
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if not flag.item():
            raise AssertionError("incorrect top-k keys, counts or padding")


def measure(graph, iters):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(3):
        graph.replay()
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    us = torch.tensor(start.elapsed_time(end) * 1000 / iters)
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return us.item()


@torch.inference_mode()
def run(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group(backend="gloo")
    if dist.get_world_size() != WORLD or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("requires eight SM103 GPUs on one node")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(WORLD)), local_rank=rank, backend="nccl"
    )
    get_parallel().override_permanently(
        world_group=ps._WORLD,
        dcp_group=ps._WORLD,
        dcp_enabled=True,
        dcp_size=WORLD,
        dcp_rank=rank,
        attn_dcp_rank=rank,
        attn_dcp_size=WORLD,
    )
    maximum = max(args.rows)
    if not dsa.init_dcp_topk_merge(maximum, K) or not dsa.init_dcp_fused_topk(
        maximum, K, PAGE, args.capacity
    ):
        raise RuntimeError("both multicast kernels required")
    fused = dsa._FUSED_TOPK
    if not (fused.usable(maximum) and dsa._TOPK_MERGE.usable(maximum)):
        raise ValueError("rows exceed the one-CTA-per-SM limit")
    for rows in args.rows:
        for length in args.lengths:
            inputs, expected = fixture(rows, length, rank, 31, "cuda", args.capacity)
            graphs = [capture(inputs, kernel) for kernel in (None, fused)]
            validate(graphs, expected)
            changed, expected = fixture(rows, length, rank, 32, "cuda", args.capacity)
            inputs[0].copy_(changed[0])
            validate(graphs, expected)
            times = [[], []]
            for i in range(args.rounds):
                for j in (i % 2, 1 - i % 2):
                    times[j].append(measure(graphs[j][0], args.iters))
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            rows=rows,
                            length=length,
                            capacity=args.capacity,
                            parity="exact_sets",
                            order=["merge", "fused"],
                            slowest_rank_us=times,
                            median_us=list(map(statistics.median, times)),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    # SM103 has 148 SMs. Larger batches dispatch to the general fallback.
    p.add_argument("--rows", nargs="+", type=int, default=[8, 42, 48, 96, 144])
    p.add_argument("--lengths", nargs="+", type=int, default=[84480, 264013])
    # C16 DFlash width 7, plus the widened page's tail allocation.
    p.add_argument("--capacity", type=int, default=1048576 + 2 * 7 + WORLD * PAGE - 1)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--iters", type=int, default=40)
    args = p.parse_args()
    if (
        not K
        <= min(args.lengths)
        <= max(args.lengths)
        <= args.capacity
        <= dsa.DCP_FUSED_TOPK_MAX_CONTEXT
    ):
        p.error("length must be at least 2048 and fit the supported table capacity")
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
