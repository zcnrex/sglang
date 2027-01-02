"""Check the transport encoding independently of the selector's tie order."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.compact_topk import gather_ragged_topk
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class Gather:
    """Capture each producer's bytes and replay an uneven concatenation."""

    def __init__(self):
        self.parts = []
        self.replay = False
        self.rank_in_group = 0

    def all_gatherv(self, local, sizes, output):
        if not self.replay:
            self.parts.append(local.clone())
            output.zero_()
            return
        assert [t.shape[0] for t in self.parts] == sizes
        torch.cat(self.parts, dim=0, out=output)


@pytest.mark.parametrize(
    "keys,topk,bits",
    [
        (8192, 2048, 16),
        (65535, 2048, 16),
        (65536, 2048, 18),
        (262143, 2048, 18),
        (262144, 2048, 32),
        (8192, 1024, 32),
    ],
)
def test_gather_ragged_topk(keys, topk, bits):
    # Include every valid key and the -1 sentinel at each byte-packing phase.
    n = (keys + topk) // topk
    seq = torch.arange(n * topk, device="cuda", dtype=torch.int32) % (keys + 1) - 1
    positions = torch.cat([seq.roll(i) for i in range(4)]).view(-1, topk)
    sizes = [1, 0, n + 1, 3 * n - 2]
    output = torch.full_like(positions, -2)
    group = Gather()
    for rank, local in enumerate(positions.split(sizes)):
        group.rank_in_group = rank
        gather_ragged_topk(group, local, sizes, output, keys)

    assert sum(x.nbytes for x in group.parts) == positions.numel() * bits // 8
    group.replay = True
    group.rank_in_group = 0
    gather_ragged_topk(group, positions[:1], sizes, output, keys)
    assert torch.equal(positions, output)


def test_reject_invalid_gather_before_launch():
    group = Gather()
    rows = torch.zeros((4, 2048), dtype=torch.int32, device="cuda")
    for local, output in (
        (rows[:1].expand(4, -1), rows),
        (rows, rows[:1].expand(4, -1)),
        (rows.short(), rows),
        (rows, rows.float()),
        (rows[:, :1024].contiguous(), rows),
        (rows[:1], rows),
        (rows, rows[:1]),
    ):
        with pytest.raises(ValueError, match="TP split"):
            gather_ragged_topk(group, local, [4], output, 8192)
    assert not group.parts


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
