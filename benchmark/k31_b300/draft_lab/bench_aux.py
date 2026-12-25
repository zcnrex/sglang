"""Kimi DFlash2 BF16 context projection, with optional real TP8 transport."""

import argparse
import json
import os
import statistics
import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

H, TP = 7168, 8
DT = torch.bfloat16


def difference(x, ref):
    delta = x.float() - ref.float()
    return dict(
        changed=(delta != 0).float().mean().item(),
        max_abs=delta.abs().max().item(),
        rel_l2=(delta.norm() / ref.float().norm().clamp_min(1e-20)).item(),
    )


def split_reference(x, w):
    return torch.cat([F.linear(x, s) for s in w.chunk(TP, dim=0)], dim=-1)


def cpu_smoke():
    torch.manual_seed(71)
    # Reduced dimensions only. CPU checks the shape, partition and error metrics.
    w = torch.randn((128, 768)).bfloat16()
    for rows in (8, 48, 513):
        x = torch.randn((rows, 768)).bfloat16()
        ref = F.linear(x, w)
        split = split_reference(x, w)
        assert split.shape == ref.shape and difference(split, ref)["rel_l2"] < 0.01
        print(json.dumps(dict(cpu_smoke=True, rows=rows, **difference(split, ref))))


def setup(device, nccl_only):
    import sglang.srt.distributed.parallel_state as ps
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceRequest,
        request_symm_workspace,
    )
    from sglang.srt.runtime_context import get_parallel

    dist.init_process_group("gloo")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(TP)), local_rank=device.index, backend="nccl"
    )
    get_parallel().override_permanently(world_group=ps._WORLD)
    group = dist.new_group(backend="nccl", device_id=device)
    lease = None
    if not nccl_only:
        lease = request_symm_workspace(
            ps._WORLD.cpu_group,
            device,
            WorkspaceRequest(owner="dflash_aux_bench", push_slot_bytes=512 * H * 2),
        )
        if lease is None or not lease.has_multicast:
            raise RuntimeError(
                "Multicast unavailable. Use --nccl-only for the fallback."
            )
        lease.get_communicator()
    return group, lease


def fc(weight):
    # Reuse the synthetic matrix across full and sharded models.
    layer = torch.nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=DT
    )
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return layer


def bind(dflash, weight, norm, lease, split):
    cls = dflash.DFlashDraftModel
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=H),
        supports_fc_tp_split=dflash.DFlash2DraftModel.supports_fc_tp_split,
        _fc_is_quantized=False,
        _fc_ag_comm=lease,
        hidden_norm=norm,
        target_hidden_width=6 * H,
        shards_context_fc=True,
    )
    with dflash.envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(split):
        model.fc_tp_columns = cls._resolve_fc_tp_columns(model)
    if split:
        rank = dist.get_rank()
        assert model.fc_tp_columns == (rank * (H // TP), (rank + 1) * (H // TP))
        weight = weight[slice(*model.fc_tp_columns)]
    else:
        assert model.fc_tp_columns is None
    model.fc = fc(weight)
    model._gather_fc_columns = partial(cls._gather_fc_columns, model)
    model.run = partial(cls.project_target_hidden, model)
    return model


def capture(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()

    def run():
        graph.replay()
        return output

    return run


def time_calls(calls, args):
    # Each call rotates across several weights. One 73.5 MiB shard can fit in L2.
    times = torch.empty((args.rounds, len(calls), 2), dtype=torch.float64, device="cpu")
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for r in range(args.rounds):
        for j in range(len(calls)):
            col = (j + r) % len(calls)
            run = list(calls.values())[col]
            for fn in run:
                fn()
            torch.cuda.synchronize()
            if args.tp8:
                dist.barrier()
            start = time.perf_counter()
            begin.record()
            for _ in range(args.iters):
                for fn in run:
                    fn()
            end.record()
            end.synchronize()
            count = args.iters * len(run)
            times[r, col, 1] = (time.perf_counter() - start) * 1e6 / count
            times[r, col, 0] = begin.elapsed_time(end) * 1000 / count
    if args.tp8:
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return {
        k: dict(
            event_us=statistics.median(times[:, i, 0].tolist()),
            wall_us=statistics.median(times[:, i, 1].tolist()),
            round_us=times[:, i, 0].tolist(),
        )
        for i, k in enumerate(calls)
    }


def local_case(x, weights, gen, args):
    calls = {"full_fc": [], "one_shard": []}
    for w in weights:
        calls["full_fc"].append(capture(partial(F.linear, x, w)))
        calls["one_shard"].append(capture(partial(F.linear, x, w[: H // TP])))
    x.normal_(generator=gen)
    ref = calls["full_fc"][0]()
    split = split_reference(x, weights[0])
    assert torch.equal(calls["one_shard"][0](), split[:, : H // TP])
    return dict(
        scope="gemm_only_no_transport",
        raw=difference(split, ref),
        times=time_calls(calls, args),
    )


def tp_case(x, weights, gen, args, group, lease, prefill=False):
    from sglang.kernels.ops.communication.muse_spark_all_gather import (
        all_gather_supported,
    )
    from sglang.srt.models import dflash

    def reduce(t):
        dist.all_reduce(t, group=group)
        return t

    parallel = SimpleNamespace(
        tp_size=TP,
        tp_rank=dist.get_rank(),
        attn_dp_enabled=False,
        attn_cp_size=1,
        attn_dcp_size=8,
        tp_group=SimpleNamespace(all_reduce=reduce),
    )
    norm = dflash.RMSNorm(H, eps=args.eps, weight_dtype=DT).to(x.device)
    multicast = all_gather_supported(lease, x.shape[0], H)
    comms = {"split_nccl": None}
    if multicast:
        comms["split_multicast"] = lease
    full_name = "full_eager" if prefill else "full_graph"
    calls = {k: [] for k in [full_name, *comms]}
    errors = {}
    with patch.object(dflash, "get_parallel", lambda: parallel):
        for w in weights:
            full = bind(dflash, w, norm, None, False)
            if prefill:
                # The EXTEND worker projects eagerly, without aux graph staging.
                calls[full_name].append(partial(full.run, x))
                for name, comm in comms.items():
                    model = bind(dflash, w, norm, comm, True)
                    calls[name].append(partial(model.run, x))
                continue
            # Full projection runs in the aux graph after staging the wide input.
            staged = torch.empty_like(x)
            staged.copy_(x)
            graph = capture(partial(full.run, staged))

            def full_run(staged=staged, graph=graph):
                staged.copy_(x)
                return graph()

            calls[full_name].append(full_run)
            for name, comm in comms.items():
                model = bind(dflash, w, norm, comm, True)
                # Split projection runs eagerly before the smaller graph-input copy.
                narrow = x.new_empty(x.shape[0], H)

                def split_run(model=model, narrow=narrow):
                    narrow.copy_(model.run(x))
                    return narrow

                calls[name].append(split_run)
        for series in calls.values():
            for fn in series:
                fn()
        # Compare every transport against an independent NCCL concatenation.
        for i in range(2):
            x.normal_(generator=gen)
            if i == 0:
                x[0].zero_()
            w = weights[0]
            local = F.linear(x, w.chunk(TP, dim=0)[dist.get_rank()])
            shards = x.new_empty(TP * x.shape[0], H // TP)
            dist.all_gather_into_tensor(shards, local, group=group)
            raw = (
                shards.view(TP, x.shape[0], H // TP)
                .transpose(0, 1)
                .reshape(x.shape[0], H)
            )
            ref = calls[full_name][0]()
            normalized = norm(raw)
            for name, comm in comms.items():
                model = bind(dflash, w, norm, comm, True)
                ok = torch.equal(model._gather_fc_columns(local), raw)
                ok &= torch.equal(calls[name][0](), normalized)
                flag = torch.tensor(int(ok), device="cpu")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                if not flag.item():
                    raise AssertionError(
                        (name, "transport or normalized split mismatch", i)
                    )
            errors = dict(
                raw=difference(raw, F.linear(x, w)),
                normalized=difference(normalized, ref),
            )
        timing = time_calls(calls, args)
    return dict(
        scope="tp8_prefill_eager" if prefill else "tp8_fc_rmsnorm_staging",
        multicast=multicast,
        transport_exact=True,
        times=timing,
        **errors,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--tp8", action="store_true")
    mode.add_argument("--cpu", action="store_true")
    p.add_argument("--nccl-only", action="store_true")
    p.add_argument(
        "--rows", type=int, nargs="+", default=[8, 32, 48, 56, 96, 144, 512, 1024]
    )
    p.add_argument("--prefill-rows", type=int, nargs="+", default=[])
    p.add_argument("--ring", type=int, default=3)
    p.add_argument("--iters", type=int, default=16)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--eps", type=float, default=1e-6)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.cpu:
        cpu_smoke()
        return
    assert (
        min(args.rows + args.prefill_rows) > 0
        and min(args.ring, args.iters, args.rounds) > 0
    )
    assert not args.prefill_rows or args.tp8, "prefill transport requires --tp8"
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
    group, lease = setup(device, args.nccl_only) if args.tp8 else (None, None)
    torch.cuda.synchronize()
    if rank == 0:
        print(
            json.dumps(
                dict(
                    args=vars(args),
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                    weight=[H, H * 6],
                    dtype=str(DT),
                )
            ),
            flush=True,
        )
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(3224)
        weights = [
            torch.empty((H, H * 6), device="cuda", dtype=DT).normal_(
                std=(H * 6) ** -0.5, generator=gen
            )
            for _ in range(args.ring)
        ]
        cases = [(rows, False) for rows in args.rows] + [
            (rows, True) for rows in args.prefill_rows
        ]
        for rows, prefill in cases:
            x = torch.empty((rows, H * 6), device="cuda", dtype=DT).normal_(
                generator=gen
            )
            result = (
                tp_case(x, weights, gen, args, group, lease, prefill)
                if args.tp8
                else local_case(x, weights, gen, args)
            )
            if rank == 0:
                print(json.dumps(dict(rows=rows, **result)), flush=True)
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
