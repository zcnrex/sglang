"""Check exact MoE finalize + push all-reduce + RMSNorm on eight GPUs."""

import atexit
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=90, stage="extra-b", runner_config="8-gpu-h200")

HIDDEN = 3584
TOP_K = 16
SLOT_BYTES = 2 * 1024 * 1024
MAX_ROWS = SLOT_BYTES // (HIDDEN * 2)


@pytest.fixture(scope="module")
def comm():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    atexit.register(dist.destroy_process_group)
    assert dist.get_world_size() == 8
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(8)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    ar = CustomAllReduceV2(
        coord.cpu_group,
        torch.device(f"cuda:{local_rank}"),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=SLOT_BYTES,
    )
    assert not ar.disabled
    register_comm_cleanup(ar)
    return ar.obj


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_moe_finalize_two_shot_exact(comm, weight_dtype):
    rank = dist.get_rank()
    gen = torch.Generator(device="cuda").manual_seed(123)
    idx = torch.randperm(
        MAX_ROWS * TOP_K, device="cuda", dtype=torch.int32, generator=gen
    )
    idx[2 * TOP_K - 1 :: 2 * TOP_K] = -1  # Alternate full and masked routes.
    weights = torch.rand(MAX_ROWS, TOP_K, device="cuda", generator=gen).to(weight_dtype)
    weights[:, 0] = 1
    gamma = (torch.rand(HIDDEN, device="cuda", generator=gen) + 0.5).bfloat16()
    gen.manual_seed(321 + rank)
    gemm2 = torch.randn(
        MAX_ROWS * TOP_K, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen
    )
    partials = (gemm2, -gemm2)
    for offset, x in zip((0, 2), partials):
        # Two adjacent packed BF16 words. Opposite rank contributions cancel
        # to (+0,+0). The all-zero local word travels as (-0,+0) from every
        # rank and retains that sign in the sum. Swap their positions on reuse.
        x[:, :4] = 0
        x[idx[::TOP_K].long(), offset : offset + 2] = 1 if rank % 2 else -1

    # Cross the owner boundary and the slot limit's last whole row. Switch
    # launch order to reuse both epoch buffers in each mode, without waiting
    # for a result between calls.
    launch = fused_all_reduce.push.moe_finalize_all_reduce_norm
    results = []
    for step, rows in enumerate((8, MAX_ROWS, 7, 9, 1, 73, MAX_ROWS, 8)):
        expected = torch.empty(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
        actual = torch.full_like(expected, float("nan"))
        args = (
            partials[step % 2],
            idx[: rows * TOP_K],
            weights[:rows],
            gamma,
            1e-6,
        )
        if step % 4 < 2:
            launch(comm, expected, *args, cluster_size=7)
            launch(comm, actual, *args, cluster_size=7, two_shot=True)
        else:
            launch(comm, actual, *args, cluster_size=7, two_shot=True)
            launch(comm, expected, *args, cluster_size=7)
        results.append((expected, actual))

    torch.cuda.synchronize()
    for step, (expected, actual) in enumerate(results):
        bits = expected.view(torch.int16)
        zeros = torch.tensor([0, 0, -32768, 0], device="cuda", dtype=torch.int16)
        torch.testing.assert_close(
            bits[:, :4],
            zeros.roll(2 * (step % 2)).expand(len(bits), -1),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(actual.view(torch.int16), bits, rtol=0, atol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
