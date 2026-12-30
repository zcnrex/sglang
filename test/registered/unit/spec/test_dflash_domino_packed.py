"""CPU collective tests for Domino's tensor-parallel candidate pool."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.domino_utils import _domino_packed_candidate_ids
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "origins",
    [
        (0, 32768, 65536),
        (17, 33100, 77000),
        (1 << 33, (1 << 33) + 33000, (1 << 39) + 7),
    ],
)
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_packed_candidates_preserve_rank_then_local_order(origins, k):
    # Each rank supplies unsorted local top-k results. The last shard has
    # just two real positions. Its other scores have already been masked.
    pad = float("-inf")
    scores = torch.tensor(
        [
            [[1, 5, 3, 5], [-2, -1, -5, -3], [-0.0, 0.0, -1, -0.0]],
            [[1e30, 3, 5, 0], [-1, -3, -1, -4], [0.0, -0.0, -3, -1]],
            [[2e30, 5, pad, pad], [-1, -1, pad, pad], [0.0, -0.0, pad, pad]],
        ],
        dtype=torch.bfloat16,
    )
    positions = torch.tensor(
        [
            [[4, 32767, 5, 13], [12, 15, 2, 1], [6, 2, 8, 4]],
            [[3, 2, 4, 6], [2, 6, 1, 4], [5, 9, 7, 3]],
            [[1, 0, 3, 2], [0, 1, 3, 2], [0, 1, 3, 2]],
        ],
        dtype=torch.int64,
    )
    # Three rows and k=1..4 cover every payload length modulo four words.
    # Stable sorting the original BF16 values preserves the two high scores
    # beyond FP16 range, negative ties and the local order of signed zeros.
    scores = scores[:, :, :k].contiguous()
    positions = positions[:, :, :k].contiguous()
    ids = positions + torch.tensor(origins)[:, None, None]
    expected = []
    for row in range(scores.shape[1]):
        candidates = zip(
            scores[:, row].flatten().tolist(), ids[:, row].flatten().tolist()
        )
        ranked = sorted(candidates, key=lambda pair: pair[0], reverse=True)
        expected.append([token for _, token in ranked[:k]])
    expected = torch.tensor(expected, dtype=torch.int64)

    size = len(origins)
    barrier = Barrier(size)
    parts = [None] * size

    def run(rank):
        def gather(output, local):
            parts[rank] = local
            barrier.wait(timeout=30)
            output.copy_(torch.cat(parts))

        return _domino_packed_candidate_ids(
            scores[rank],
            positions[rank],
            org_vocab_start=origins[rank],
            tp_group=SimpleNamespace(world_size=size, all_gather_into_tensor=gather),
        )

    with ThreadPoolExecutor(max_workers=size) as pool:
        for actual in pool.map(run, range(size)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
