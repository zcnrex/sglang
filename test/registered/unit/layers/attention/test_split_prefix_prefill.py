"""Check causal alignment and per-head normalization across split KV ranges."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import ErgoPrefillPlan
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestSplitPrefixPrefill(CustomTestCase):
    def test_single_span_boundary_and_graph_exclusion(self):
        def plan(prefixes, queries):
            total = sum(prefixes) + sum(queries)
            batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=len(prefixes),
                input_ids=None,
                req_pool_indices=None,
                seq_lens=None,
                out_cache_loc=None,
                seq_lens_sum=total,
                extend_prefix_lens_cpu=prefixes,
                extend_seq_lens_cpu=queries,
            )
            return ErgoPrefillPlan.prepare(
                batch,
                torch.empty(sum(prefixes), device="meta", dtype=torch.int32),
                torch.empty((2, total, 1, 128), device="meta", dtype=torch.bfloat16),
                torch.tensor([0, *queries]).cumsum(0, dtype=torch.int32),
                torch.tensor([0, *prefixes]).cumsum(0, dtype=torch.int32),
            )

        # A packed batch must never be flattened into one noncausal prefix,
        # even when both its total prefix and its longest query qualify.
        utils = SimpleNamespace(_get_disable_2cta_default=lambda is_fwd: False)
        with (
            patch.dict(
                "sys.modules",
                {
                    "sglang.kernels.ops.attention.flash_attn.cute": SimpleNamespace(
                        utils=utils
                    )
                },
            ),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ) as capture,
            envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(True),
        ):
            self.assertTrue(plan([98304], [6108]).split_prefix)
            self.assertFalse(plan([98303], [8192]).split_prefix)
            self.assertFalse(plan([98304], [6107]).split_prefix)
            packed = plan([131072, 65536], [7168, 1024])
            self.assertFalse(packed.split_prefix)
            self.assertEqual(packed.cu_kv.tolist(), [0, 138240, 204800])
            with envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(False):
                self.assertFalse(plan([98304], [8192]).split_prefix)
            with prefill_graph_scope(full_graph=True):
                self.assertFalse(plan([98304], [8192]).split_prefix)
            capture.return_value = True
            self.assertFalse(plan([98304], [8192]).split_prefix)
            capture.return_value = False
            utils._get_disable_2cta_default = lambda is_fwd: is_fwd
            self.assertFalse(plan([98304], [8192]).split_prefix)

    def test_split_matches_dense_causal_attention(self):
        # The suffix is a strided BF16 projection. Its keys and values must
        # never round through the prefix cache. Poison the unused scratch tail.
        gen = torch.Generator().manual_seed(123)
        q = torch.randn(5, 8, 128, generator=gen, dtype=torch.bfloat16)
        k, v = torch.randn(5, 2, 128, generator=gen, dtype=q.dtype).split(1, dim=1)
        cache = torch.randn(2, 7, 1, 128, generator=gen).to(torch.float8_e4m3fn)
        slots = torch.tensor([4, 1, 6], dtype=torch.int32)
        plan = ErgoPrefillPlan(
            slots=slots,
            spans=((3, 5),),
            scratch=torch.full((2, 8, 1, 128), torch.nan, dtype=q.dtype),
            cu_q=torch.tensor([0, 5]),
            cu_kv=torch.tensor([0, 8]),
            query_rows=5,
            max_q=5,
            max_kv=8,
            split_prefix=True,
        )

        def gather(kc, vc, rows, ko, vo):
            ko[: len(rows)].copy_(kc.float()[rows])
            vo[: len(rows)].copy_(vc.float()[rows])

        def attend(q, k, v, *, causal, softmax_scale, **kwargs):
            scores = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(
                -1, -2
            )
            scores *= softmax_scale
            if causal:
                scores.masked_fill_(
                    torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -torch.inf
                )
            out = (scores.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
            return out.to(q.dtype), scores.logsumexp(-1)

        def merge(a, sa, b, sb):
            # The GPU kernel assumes contiguous [tokens, heads] natural logs.
            self.assertTrue(sa.is_contiguous() and sb.is_contiguous())
            weights = torch.stack([sa, sb], dim=-1).softmax(-1).unsqueeze(-2)
            merged = (torch.stack([a, b], dim=-1) * weights).sum(-1)
            return merged.to(a.dtype), None

        kernels = {
            "sglang.kernels.ops.kvcache.gather_fp8_prefix": SimpleNamespace(
                gather_fp8_prefix=gather
            ),
            "sglang.kernels.ops.attention.flash_attn.cute": SimpleNamespace(
                flash_attn_func=attend
            ),
            "sglang.kernels.ops.attention.merge_state": SimpleNamespace(
                merge_state_triton=merge
            ),
        }
        with (
            patch.dict("sys.modules", kernels),
            patch.object(ErgoPrefillPlan, "_logged_split", False),
        ):
            out = plan.forward(q, k, v, cache.unbind(), 128**-0.5)
        dense = torch.cat([cache.float()[:, slots], torch.stack([k, v]).float()], dim=1)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1),
            *dense.transpose(1, 2).unbind(),
            attn_mask=torch.ones(5, 8, dtype=torch.bool).tril(diagonal=3),
        ).transpose(0, 1)
        self.assertEqual(out.dtype, q.dtype)
        torch.testing.assert_close(out.float(), expected, atol=0.005, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
