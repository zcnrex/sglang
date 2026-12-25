"""Kimi DFlash2 merged head tuning, optionally including the production TP8 selector."""

import argparse
import json
import os
import statistics
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

H, SHARD, R, K, TP = 7168, 20480, 256, 32, 8
W = SHARD + R
CASES = [(1, 8), (2, 8), (4, 8), (8, 8), (8, 7), (8, 6), (16, 6), (24, 6)]


def setup_tp(device, max_rows):
    import sglang.srt.distributed.parallel_state as ps
    from sglang.kernels.ops.speculative.dflash_select import (
        get_dflash_select_workspace_request,
    )
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        request_symm_workspace,
    )
    from sglang.srt.runtime_context import get_parallel

    dist.init_process_group("gloo")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(TP)), local_rank=device.index, backend="nccl"
    )
    get_parallel().override_permanently(world_group=ps._WORLD)
    lease = request_symm_workspace(
        ps._WORLD.cpu_group, device, get_dflash_select_workspace_request(max_rows, K)
    )
    if lease is None or not lease.has_multicast:
        raise RuntimeError(
            "The production selector needs a multicast symmetric workspace"
        )
    return lease


def variants(head, rows, wide):
    stock = head.lmhead_gemm
    result = {"stock": stock}
    if rows <= 16:
        stages = head._get_mma_num_stages(rows, W, H)
        base = dict(kernel="mma", stages=stages, block_n=head._get_mma_block_n(rows))
        for s in range(max(2, stages - (2 if wide else 1)), stages):
            result[f"mma_s{s}"] = partial(head.lmhead_mma, num_stages=s)
    else:
        bm = head._get_umma_block_m(rows)
        bn = head._get_umma_block_n(W, bm)
        stages = head._get_umma_num_stages(bm, bn)
        base = dict(kernel="umma", stages=stages, block_m=bm, block_n=bn)
        result[f"umma_n{bn}_s{stages - 1}"] = partial(
            head.lmhead_umma, num_stages=stages - 1
        )
        for n in [128, 144, 160, 176] if wide else [160 if bn != 160 else 144]:
            if n != bn:
                result[f"umma_n{n}_s{head._get_umma_num_stages(bm, n)}"] = partial(
                    head.lmhead_umma, block_n=n
                )
    return base, result


def parity(ok, desc, tp):
    if tp:
        passed = torch.tensor(int(ok), device="cpu")
        dist.all_reduce(passed, op=dist.ReduceOp.MIN)
        ok = passed.item()
    if not ok:
        raise AssertionError(desc)


def run_case(args, head, w, selector, batch, width):
    gamma = width - 1
    rows = batch * gamma
    base, kernels = variants(head, rows, args.wide)
    if selector is not None:
        from sglang.srt.speculative import dflash_fused_select as fs

        kernels["k1_cta2"] = head.lmhead_gemm
    # As in _SelectorDraftSampler: skip the anchor, keep strided batched inputs.
    gen = torch.Generator(device="cuda").manual_seed(4441)
    hidden = torch.empty((batch, width, H), device="cuda", dtype=torch.bfloat16)
    pred = hidden[:, 1:]
    anchors = torch.zeros((batch, width), device="cuda", dtype=torch.int64)
    uniforms = torch.empty((batch, gamma), device="cuda")
    temperatures = torch.ones(batch, device="cuda")
    greedy = torch.zeros(batch, device="cuda", dtype=torch.bool)

    def update(index):
        hidden.normal_(generator=gen)
        if index == 1:
            hidden[:, 1].zero_()  # tied row on every rank
        anchors.random_(0, SHARD * TP, generator=gen)
        uniforms.uniform_(generator=gen)
        temperatures.uniform_(0.65, 1.1, generator=gen)
        greedy.zero_()
        if index == 2:
            greedy[::2] = True

    def inputs():
        return pred.reshape(rows, H).contiguous()

    update(0)
    graphs, outputs = {}, {}
    for name, fn in kernels.items():
        if selector is None:

            def call():
                return (fn(inputs(), w),)

            context = nullcontext()
        else:
            out = (
                torch.empty((batch, gamma), device="cuda", dtype=torch.long),
                torch.empty((batch, gamma, K), device="cuda", dtype=torch.long),
                torch.empty((batch, gamma, K), device="cuda", dtype=torch.float32),
            )

            def call():
                return selector(
                    pred_hidden=pred,
                    anchor_ids=anchors[:, 0],
                    uniforms=uniforms,
                    temperatures=temperatures,
                    greedy_mask=greedy,
                    out=out,
                )

            # Substitute only the launch tuning while capturing, never change global source.
            context = (
                patch.object(
                    fs,
                    "dflash_local_topk",
                    partial(fs.dflash_local_topk, _min_blocks=2),
                )
                if name == "k1_cta2"
                else patch.object(fs, "lmhead_gemm", fn)
            )
        with context:
            for _ in range(4):
                call()
            torch.cuda.synchronize()
            if args.tp8:
                dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                outputs[name] = call()
            graphs[name] = graph

    for i in (1, 2, 3):
        update(i)
        x = inputs()
        ref = head.lmhead_gemm(x, w)
        for name, graph in graphs.items():
            graph.replay()
            if args.tp8:
                # Require exact merged logits and selector projection, even if a
                # numerical difference would not affect the token drawn here.
                ok = torch.equal(kernels[name](x, w), ref)
                ok &= all(
                    torch.equal(a, b)
                    for a, b in zip(outputs["stock"], outputs[name], strict=True)
                )
                ids, cands, q = outputs[name]
                ok &= bool(
                    torch.isfinite(q).all()
                    & (q.sum(-1) - 1).abs().lt(1e-4).all()
                    & (ids[..., None] == cands).any(-1).all()
                )
            else:
                ok = torch.equal(outputs[name][0], ref)
            parity(ok, (name, batch, width, i), args.tp8)

    times = torch.empty((args.rounds, len(graphs)), device="cpu", dtype=torch.float64)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for graph in graphs.values():
        for _ in range(10):
            graph.replay()
    for rnd in range(args.rounds):
        for j in range(len(graphs)):
            col = (rnd + j) % len(graphs)
            replay = list(graphs.values())[col].replay
            replay()
            start.record()
            for _ in range(args.iters):
                replay()
            stop.record()
            stop.synchronize()
            times[rnd, col] = start.elapsed_time(stop) * 1000 / args.iters
    if args.tp8:
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
    if not args.tp8 or dist.get_rank() == 0:
        samples = {name: times[:, i].tolist() for i, name in enumerate(graphs)}
        print(
            json.dumps(
                dict(
                    scope="fused_tp8" if args.tp8 else "local_head",
                    batch=batch,
                    width=width,
                    rows=rows,
                    base=base,
                    median_us={k: statistics.median(v) for k, v in samples.items()},
                    max_rank_round_us=samples,
                    parity=True,
                )
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp8", action="store_true")
    p.add_argument(
        "--wide", action="store_true", help="more GEMM variants, more JIT compilation"
    )
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument(
        "--multiplier", type=float, default=1.0, help="synthetic unary scale"
    )
    p.add_argument("--cases", nargs="+", default=[f"{b}x{w}" for b, w in CASES])
    args = p.parse_args()
    cases = [tuple(map(int, c.split("x"))) for c in args.cases]
    assert (
        args.rounds > 0
        and args.iters > 0
        and all(b >= 1 and 4 <= w <= 8 and b * (w - 1) <= 128 for b, w in cases)
    )
    if args.tp8:
        assert (
            int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]) == TP
        )
    else:
        assert int(os.environ.get("WORLD_SIZE", 1)) == 1
    rank = int(os.environ["LOCAL_RANK"]) if args.tp8 else 0
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) == (10, 3)
    torch.set_num_threads(1)
    from sglang.kernels.ops.gemm import lmhead as head

    max_rows = max(b * (w - 1) for b, w in cases)
    lease = setup_tp(device, max_rows) if args.tp8 else None
    if rank == 0:
        print(
            json.dumps(
                dict(
                    args=vars(args),
                    hidden=H,
                    merged=W,
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                    sms=torch.cuda.get_device_properties(device).multi_processor_count,
                )
            ),
            flush=True,
        )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(903 + rank)
        w = torch.empty((W, H), device="cuda", dtype=torch.bfloat16).normal_(
            std=H**-0.5, generator=gen
        )
        # Last 256 rows and the lattice tables are replicated, logits shards differ.
        gen.manual_seed(902)
        w[SHARD:].normal_(std=H**-0.5, generator=gen)
        selector = None
        if args.tp8:
            from sglang.srt.speculative.dflash_fused_select import FusedSelect

            def table():
                return torch.empty(
                    (SHARD * TP, R), dtype=torch.bfloat16, device="cuda"
                ).normal_(std=0.2, generator=gen)

            selector = FusedSelect(
                merged_weight=w,
                shard_width=SHARD,
                plane=lease.get_communicator().push,
                selector=SimpleNamespace(
                    top_k=K, predecessor_codebook=table(), successor_codebook=table()
                ),
                output_multiplier=args.multiplier,
                max_rows=max_rows,
            )
        for b, width in cases:
            run_case(args, head, w, selector, b, width)
    torch.cuda.synchronize()
    if args.tp8:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            close_symm_workspaces,
        )

        dist.barrier()
        close_symm_workspaces()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
