"""Eager paged MQA metadata before target graph replay. No model or NCCL."""

import argparse
import json
import statistics
import time
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dcp.layout import get_dcp_lens


def original(x, world, rank):
    cycles = x // world
    tail = torch.clamp(x % world - rank, min=0, max=1)
    return (cycles * 1 + tail).to(x.dtype)


def verify(device):
    for dtype in (torch.int32, torch.int64):
        lens = torch.tensor(
            [*range(33), 511, 512, 513, 264013, 1048576, torch.iinfo(dtype).max],
            dtype=dtype,
            device=device,
        )
        for world in (1, 2, 3, 4, 8, 16):
            shares = []
            for rank in range(world):
                local = get_dcp_lens(lens, world, rank)
                torch.testing.assert_close(local, original(lens, world, rank))
                shares.append(local)
            assert torch.equal(torch.stack(shares).sum(0), lens)


def run(device, iters):
    verify(device)
    for bs, width in [(1, 8), (8, 6), (16, 6), (36, 5)]:
        lens = torch.arange(
            84480, 84480 + bs * width, dtype=torch.int32, device=device
        ).view(bs, width)
        backend = SimpleNamespace(
            dsa_shards_index_k=True, attn_dcp_size=8, attn_dcp_rank=3
        )

        def current():
            return DeepseekSparseAttnBackend._dcp_local_ctx_lens(backend, lens)

        def before():
            return original(lens, 8, 3)

        torch.testing.assert_close(before(), current())
        results = [[], []]
        for rep in range(8):
            for idx in (rep % 2, 1 - rep % 2):
                fn = (before, current)[idx]
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter_ns()
                for _ in range(iters):
                    fn()
                if device == "cuda":
                    torch.cuda.synchronize()
                if rep >= 2:
                    results[idx].append(
                        round((time.perf_counter_ns() - start) / 1000 / iters, 3)
                    )
        print(
            json.dumps(
                dict(
                    device=device,
                    bs=bs,
                    width=width,
                    median_us=list(map(statistics.median, results)),
                    samples_us=results,
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--iters", type=int, default=1000)
    args = p.parse_args()
    run("cpu" if args.cpu else "cuda", args.iters)
