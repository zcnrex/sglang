"""Check rank-major MoE output ownership and padding across collective modes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import dsv4
from sglang.srt.layers.moe import ergo_mega_moe as moe
from sglang.srt.models.ergo import _SeqShard
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMegaMoEOutputShard(CustomTestCase):
    def test_owner_and_gathered_output_agree_with_padded_token_order(self):
        world, total, hidden = 8, 29, 8192
        x = torch.arange(1, total + 1, dtype=torch.bfloat16)[:, None].expand(-1, hidden)
        # Only a broadcast writes this buffer. Check it remains untouched for
        # owner output, and survives reusing the returned shard separately.
        group = SimpleNamespace(world_size=world, rank_in_group=0)
        ep = SimpleNamespace(size=lambda: world, rank=lambda: group.rank_in_group)
        module = SimpleNamespace(
            experts=SimpleNamespace(_mega_moe_weights_built=True, top_k=1),
            compute_router_logits=lambda rows: rows[:, :1],
            topk_router=lambda rows, logits, **kw: SimpleNamespace(
                topk_ids=logits.int(), topk_weights=torch.ones_like(logits)
            ),
        )
        buf = SimpleNamespace(
            num_max_tokens_per_rank=4,
            mma_type="fp8xfp4",
            gathered_y=torch.empty((32, hidden), dtype=x.dtype),
            x=None,
            x_sf=None,
            topk_idx=torch.empty((4, 1), dtype=torch.int32),
            topk_weights=None,
        )

        def dispatch(rows, ids, weights, x, sf, indices, probs, **kw):
            indices.fill_(-1)
            indices[: len(ids)].copy_(ids)

        def launch(module, buf, y, *, broadcast_y=True):
            # Emulate the external kernel only on the rank that consumes
            # each output. Poison both the other ranks and all padding.
            y.fill_(float("nan"))
            target = y.chunk(world)[ep.rank()] if broadcast_y else y
            valid = buf.topk_idx[: len(target), 0] > 0
            target[valid] = buf.topk_idx[: len(target)][valid].to(target.dtype)

        with (
            patch.object(moe, "_ep_group", return_value=ep),
            patch.object(moe, "_get_ergo_mega_moe_buffer", return_value=(buf, (1, 1))),
            patch.object(moe, "mega_moe_uses_fp8_combine", return_value=False),
            patch.object(moe, "_is_cuda_graph_capturing", return_value=False) as graph,
            patch.object(dsv4, "mega_moe_pre_dispatch", dispatch),
            patch.object(moe, "_launch", launch),
        ):
            for enabled, capturing, capacity in (
                (True, False, 4),
                (False, False, 4),
                (True, True, 4),
                (True, False, 3),
            ):
                with self.subTest(
                    enabled=enabled, capturing=capturing, capacity=capacity
                ):
                    graph.return_value = capturing
                    buf.num_max_tokens_per_rank = capacity
                    outputs = []
                    for rank in range(world):
                        group.rank_in_group = rank
                        buf.gathered_y.zero_()
                        result = moe.forward_ergo_mega_moe(
                            module,
                            x,
                            output_shard=_SeqShard(total, group),
                            owner_only=enabled,
                        )
                        owner = enabled and not capturing and capacity == 4
                        self.assertEqual(buf.gathered_y[0, 0].item() != 0, not owner)
                        outputs.append(result.clone())
                        if owner:
                            buf.gathered_y.fill_(float("nan"))
                            self.assertTrue(torch.equal(result, outputs[-1]))
                    actual = torch.cat(outputs)
                    self.assertTrue(torch.equal(actual[:total], x))
                    self.assertEqual(actual[total:].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
