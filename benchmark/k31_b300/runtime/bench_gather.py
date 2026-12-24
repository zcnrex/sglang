"""Compare the DSA prefill entry with its original gather.

Run with torchrun --standalone --nproc-per-node 8 on an allocated node.
--cpu tests all ranks with a reference collective and times only a CPU proxy.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import dcp_gather_request_rows
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dcp import comm


def original(rows, lens):
    return comm.all_gather_kv_cache_for_dcp(rows, rows[:, :0], lens)


def paths(rows):
    if rows.shape[1] == 132:
        return original, dcp_gather_request_rows
    ids = torch.arange(len(rows), device=rows.device)
    backend = SimpleNamespace(kv_cache_dim=rows.shape[1], physical_page_size=64)
    metadata = SimpleNamespace(dcp_local_kv_rows=ids)

    def baseline(cache, lens):
        gathered = original(cache[ids], lens)
        pad = -len(gathered) % 64
        if pad:
            gathered = torch.cat([gathered, gathered.new_zeros(pad, cache.shape[1])])
        return gathered

    def candidate(cache, lens):
        return DeepseekSparseAttnBackend.dcp_gather_kv_cache(
            backend, cache, SimpleNamespace(seq_lens_cpu=lens), metadata
        )

    return baseline, candidate


def check(lengths, width, rank, world, device):
    lens = torch.tensor(lengths, dtype=torch.int64)
    ref = torch.randint(
        0,
        256,
        (sum(lengths), width),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(17),
    ).to(device)
    chunks = ref.split(lengths)
    rows = torch.cat([x[rank::world] for x in chunks]).contiguous()
    if device == "cpu" and not dist.is_initialized():
        # Every rank pads each request to ceil(n/world). Check each actual
        # send buffer against the corresponding slice, excluding padding.
        wire = torch.zeros(
            world,
            sum((n + world - 1) // world for n in lengths),
            width,
            dtype=torch.uint8,
        )
        offset = 0
        valid = []
        for x in chunks:
            for r in range(world):
                local = x[r::world]
                wire[r, offset : offset + len(local)].copy_(local)
            valid.extend(range(offset, offset + len(x[rank::world])))
            offset += (len(x) + world - 1) // world

        def gather(out, src):
            assert src.is_contiguous() and len(src) >= wire.size(1)
            assert torch.equal(src[valid], rows)
            out = out.view(world, len(src), width).zero_()
            out[:, : wire.size(1)].copy_(wire)
            out[rank].copy_(src)
    else:
        gather = dist.all_gather_into_tensor
    parallel = SimpleNamespace(
        dcp_enabled=True,
        dcp_group=SimpleNamespace(all_gather_into_tensor=gather),
        dcp_size=world,
        dcp_rank=rank,
    )
    with patch.object(comm, "get_parallel", lambda: parallel):
        if width != 132:
            ref = torch.nn.functional.pad(ref, (0, 0, 0, -len(ref) % 64))
        for fn in paths(rows):
            got = fn(rows, lens)
            assert torch.equal(got, ref), (lengths, rank, fn.__name__)
    return rows, lens


def measure(fn, rows, lens, count):
    if rows.is_cuda:
        dist.barrier()
        torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    for _ in range(count):
        fn(rows, lens)
    if rows.is_cuda:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / (1000 * count)
    if rows.is_cuda:
        slowest = torch.tensor(elapsed, device=rows.device)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        return slowest.item()
    return elapsed


def check_gloo(rank, args, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=8
    )
    try:
        run(args)
    finally:
        dist.destroy_process_group()


def run(args):
    if args.gloo_check:
        device, rank, world = "cpu", dist.get_rank(), dist.get_world_size()
    elif args.cpu:
        torch.set_num_threads(1)
        device, rank, world = "cpu", 0, 8
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend="nccl")
        device, rank, world = "cuda", dist.get_rank(), dist.get_world_size()
    for w in [2, 4, 8] if args.cpu else [world]:
        for r in range(w) if args.cpu else [rank]:
            for lengths in (
                [1],
                [0],
                [0, 1],
                [8, 23],
                [13, 7, 2],
                [64, 128, 0],
                *([64 + k] for k in range(w)),
            ):
                for width in args.width:
                    check(lengths, width, r, w, device)
    if args.gloo_check:
        for width in args.width:
            for length in args.lengths:
                check([length], width, rank, world, device)
        dist.barrier()
    if rank == 0:
        backend = "mock" if args.cpu else dist.get_backend()
        print(
            json.dumps(
                dict(parity="pass", device=device, world=world, backend=backend)
            ),
            flush=True,
        )
    if args.gloo_check:
        return
    for width in args.width:
        for n in args.lengths:
            rows, lens = check([n], width, rank, world, device)

            # Repeated CPU input on all ranks isolates the copy and packing
            # overhead. Correctness above used distinct rank inputs.
            def repeat(out, src):
                out.view(world, *src.shape).copy_(src)

            group = SimpleNamespace(
                all_gather_into_tensor=repeat
                if args.cpu
                else dist.all_gather_into_tensor
            )
            parallel = SimpleNamespace(
                dcp_enabled=True, dcp_size=world, dcp_rank=rank, dcp_group=group
            )
            fns = paths(rows)
            timings = [[], []]
            with patch.object(comm, "get_parallel", lambda: parallel):
                for fn in fns:
                    measure(fn, rows, lens, 3)
                for i in range(args.rounds):
                    for j in (i % 2, 1 - i % 2):
                        timings[j].append(
                            round(measure(fns[j], rows, lens, args.iters), 2)
                        )
            if rank == 0:
                base, candidate = map(statistics.median, timings)
                print(
                    json.dumps(
                        dict(
                            device=device,
                            rows=n,
                            width=width,
                            median_base_us=base,
                            median_new_us=candidate,
                            samples_us=timings,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument(
        "--gloo-check",
        action="store_true",
        help="Check real collectives on eight local CPU processes without timing",
    )
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[16384, 84480, 264013]
    )
    parser.add_argument("--width", nargs="+", type=int, default=[132, 656])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if args.gloo_check:
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(
                check_gloo, args=(args, tmp + "/store"), nprocs=8
            )
    else:
        try:
            run(args)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
