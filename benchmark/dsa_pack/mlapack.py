"""Compare V32 packing and sparse attention on synthetic, bounded KV slots."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

HEADER = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/kernels/jit/csrc/dsa/flashmla_token_pack.cuh"
)


def variant_source(name, code):
    a = code.index("__global__")
    b = code.index("/// Switches")
    body = (
        code[a:b]
        .replace("params.group", "5")
        .replace("params.topk", "2048")
        .replace("params.heads", "12")
        .replace("params.out_stride", "10240")
    )
    if name not in ("smem4", "direct16"):
        raise ValueError(name)
    if name == "smem4":
        # Reuse the dead hash table after the count scan, coalesce
        # the ragged stores, write only one copy of the padding.
        body = body.replace(
            "  for (int32_t i = threadIdx.x; i < 10240; i += kThreads)\n    dst[i] = -1;",
            "",
        )
        body = body.replace("dst[offset++]", "table[offset++]").replace(
            "  if (threadIdx.x == 0)",
            """  __syncthreads();
  for (int32_t i = threadIdx.x; i < 10240; i += kThreads)
    dst[i] = i < total ? table[i] : -1;
  if (threadIdx.x == 0)""",
        )
        body = body.replace("  Scan(scan_tmp)", "  __syncthreads();\n  Scan(scan_tmp)")
        body = body.replace(
            "  for (int32_t e =", "#pragma unroll 4\n  for (int32_t e ="
        )
    if name == "direct16":
        helpers = Path(__file__).with_name("direct16.cuh").read_text()
        kernel = Path(__file__).with_name("direct16_body.cuh").read_text()
        body = body[: body.index("  for (int32_t i = threadIdx.x; i < kTable;")]
        body = body.replace(
            "  for (int32_t i = threadIdx.x; i < 10240; i += kThreads)\n    dst[i] = -1;",
            "",
        )
        assert "dst[i] = -1;" not in body
        body = helpers + body + kernel
        assert "kSmemBytes = kTable *" in code
        code = code.replace("kSmemBytes = kTable *", "kSmemBytes = 10240 *")
    code = code[:a] + body + code[b:]
    code = code.replace(
        "  CHECK_HOST(R.unwrap()",
        "  CHECK_HOST(heads == 12 && topk == 2048 && group == 5 && width == 10240);\n  CHECK_HOST(R.unwrap()",
    )
    code = code.replace("prepare_kernel", "prepare_kernel_" + name)
    return code


def variant(name, directory):
    from sglang.kernels.ops.attention.dsa import flashmla_token_pack as pack

    code = variant_source(name, HEADER.read_text())
    file = Path(directory) / f"dsa_pack_{name}.cuh"
    file.write_text(code)
    return pack.load_jit(
        "dsa_pack_" + name,
        cuda_files=[str(file)],
        cuda_wrappers=[("prepare", "flashmla_token_pack_prepare")],
        extra_cuda_cflags=["-O3"],
    )


def inputs(m, slots, stride, split, *, causal_prefix=None, device="cuda"):
    import torch

    # Permute one fixed set of logical slots to physical positions.
    # Tile neighboring queries within the same five-token packing group.
    i = torch.arange(m, device=device)[:, None]
    j = torch.arange(2048, device=device)[None, :]
    if causal_prefix is None:
        table = torch.randperm(slots, device=device, dtype=torch.int32)
        idx = table[(i * stride + j) % slots]
        idx[:7, 129:] = -1
        idx[7, :] = -1
    else:
        # Synthetic DCP gather, contiguous slots in request order.
        # Each query can see only its own prefix. No padded slot is used.
        if causal_prefix < 0 or not 0 < causal_prefix + m <= slots:
            raise ValueError("Invalid causal prefix")
        length = causal_prefix + i + 1
        idx = ((i * stride + j) % length).int().masked_fill(j >= length, -1)
    q = torch.randn(m, 12, 576, device=device, dtype=torch.bfloat16)
    return (q[:, :, :512], q[:, :, 512:], idx) if split else (q, None, idx)


def measure(graphs, layers, replays, rounds):
    import torch

    order = list(graphs)
    rng = random.Random(47)
    samples = {name: [] for name in order}
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for i in range(rounds + 3):
        rng.shuffle(order)
        for name in order:
            graph = graphs[name]
            graph.replay()
            start.record()
            for _ in range(replays):
                graph.replay()
            stop.record()
            stop.synchronize()
            if i >= 3:
                samples[name].append(
                    start.elapsed_time(stop) * 1000 / (layers * replays)
                )
    return samples


def emit(**data):
    print(json.dumps(data), flush=True)


def benchmark(modules, m, slots, stride, split, *, causal_prefix=None):
    if "direct16" in modules and slots > 16384:
        raise ValueError("direct16 needs a bounded gathered cache")
    import torch
    from sglang.kernels.ops.attention.dsa import flashmla_token_pack as pack
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache

    q, r, idx = inputs(m, slots, stride, split, causal_prefix=causal_prefix)
    cache = quantize_k_cache(
        torch.randn(slots // 64, 64, 1, 576, device="cuda", dtype=torch.bfloat16),
        scale_ue8m0=True,
    )
    case = f"{'split' if split else 'joined'}-{slots}-{stride}"
    if causal_prefix is not None:
        case += f"-causal-{causal_prefix}"
    graphs = {"prepare": {}, "attention": {}}
    keep = []
    for name, mod in [
        ("stock", modules["stock"]),
        ("repeat", modules["stock"]),
        *list(modules.items())[1:],
    ]:
        with patch.object(pack, "_jit_module", lambda: mod):

            def prep():
                return pack.flashmla_token_pack_prepare(q, r, idx)

            def attention():
                return pack.flashmla_kv_token_packed(q, r, cache, idx, 576**-0.5)

            qp, ip, lp = prep()
            out = attention()
            assert out is not None and torch.isfinite(out).all()
            if name == "stock":
                ref = (qp, ip, lp, out)
            a, b, c, d = ref
            assert torch.equal(qp, a) and torch.equal(c, lp)
            diff = (ip != b).any(1).sum().item()
            mismatches = (out != d).sum().item()
            if diff:
                assert torch.equal(ip.sort(dim=1).values, b.sort(dim=1).values)
            if slots <= 16384:
                assert not diff and not mismatches
                assert torch.equal(out.view(torch.uint8), d.view(torch.uint8))
                assert torch.equal(qp.view(torch.uint8), a.view(torch.uint8))
            emit(
                case=case,
                m=m,
                plan=name,
                index_order_rows=diff,
                output_mismatches=mismatches,
                max_abs=(out - d).abs().max().item(),
                union=True,
                mean_len=lp.float().mean().item(),
            )
            if name == "repeat" or diff or mismatches or slots > 16384:
                continue
            for kind, fn in [("prepare", prep), ("attention", attention)]:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                    data = fn()
                keep.append(data)
                g.replay()
                expected = ref[:3] if kind == "prepare" else ref[3:]
                assert all(
                    torch.equal(u.view(torch.uint8), v.view(torch.uint8))
                    for u, v in zip(data if kind == "prepare" else (data,), expected)
                )
                graphs[kind][name] = g
    for kind, grid in graphs.items():
        if len(grid) < 2:
            continue
        times = measure(grid, 1, 9, 13)
        for name, us in times.items():
            emit(
                rows=m,
                kind="mla-" + kind + "-" + case,
                exact=True,
                base="stock",
                name=name,
                us=us,
                median_us=median(us),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=138)
    opts = parser.parse_args()
    import torch
    from sglang.kernels.ops.attention.dsa import flashmla_token_pack as pack

    if not __debug__:
        raise RuntimeError("Enable assertions for the parity checks")
    if not pack.flashmla_token_pack_available():
        raise RuntimeError("FlashMLA native heads support is required")
    torch.manual_seed(opts.seed)
    with (
        TemporaryDirectory() as directory,
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        modules = {"stock": pack._jit_module()}
        for name in ("smem4", "direct16"):
            modules[name] = variant(name, directory)
        for m, stride, split, prefix in [
            (16384, 311, True, None),
            (16384, 311, True, 0),
            (16384, 1491, True, 0),
            (16384, 877, False, 0),
            (8192, 257, True, 8192),
            (4096, 1491, True, 12288),
        ]:
            benchmark(modules, m, 16384, stride, split, causal_prefix=prefix)
