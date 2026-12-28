"""Check disjoint prefix slots, query rows and scratch partitions in a ragged pair."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kvcache import gather_fp8_prefix
from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_backend as backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMixedPrefill(CustomTestCase):
    def test_single_fixed_prefill_dispatch(self):
        def plan(p, n):
            batch = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens_cpu=[p],
                extend_seq_lens_cpu=[n],
                seq_lens_sum=p + n,
                cross_attention_custom_mask=None,
                tbo_children=None,
                tbo_parent_token_range=None,
            )
            return backend.ErgoPrefillPlan.prepare(
                batch,
                torch.empty(p + 256, dtype=torch.int32, device="meta"),
                torch.empty(2, p + n, 1, 128, dtype=torch.bfloat16, device="meta"),
                torch.tensor([0, n], dtype=torch.int32),
                torch.tensor([0, p], dtype=torch.int32),
            )

        with (
            envs.SGLANG_OPT_ERGO_FA4_SHORT_PREFILL.override(True),
            envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(True),
            patch.object(
                backend.ErgoPrefillPlan, "_supports_mixed_device", return_value=True
            ),
            patch.object(
                backend.ErgoPrefillPlan, "_supports_two_cta", return_value=True
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for p, n in ((303104, 115), (101312, 191), (303104, 255)):
                selected = plan(p, n)
                self.assertTrue(selected.fixed_prefill)
                self.assertFalse(selected.mixed_prefill)
                self.assertEqual(selected.slots.numel(), p)
                self.assertEqual(selected.cu_kv.tolist(), [0, p + n])
            for p, n in (
                (303104, 64),
                (303104, 114),
                (303040, 115),
                (101312, 115),
                (101312, 190),
                (99968, 255),
            ):
                self.assertIsNone(plan(p, n))
            self.assertFalse(plan(303104, 256).fixed_prefill)
            with envs.SGLANG_OPT_ERGO_FA4_FIXED_PREFILL.override(False):
                self.assertFalse(plan(147456, 2119).fixed_prefill)
            with envs.SGLANG_OPT_ERGO_FA4_FIXED_PREFILL.override(True):
                for n, splits in ((2048, 0), (2304, 0), (2305, 8), (3200, 8)):
                    fixed = plan(81920, n)
                    self.assertTrue(fixed.fixed_prefill)
                    self.assertEqual(fixed.num_splits, splits)
                    self.assertFalse(fixed.split_prefix)
                    self.assertFalse(fixed.mixed_prefill)
                for p, n in ((81856, 2119), (147456, 2047), (147456, 3201)):
                    fallback = plan(p, n)
                    self.assertFalse(fallback.fixed_prefill)
                    self.assertEqual(fallback.num_splits, 0)
                with patch.object(
                    backend, "is_in_prefill_graph_scope", return_value=True
                ):
                    self.assertFalse(plan(147456, 2119).fixed_prefill)
            with envs.SGLANG_OPT_ERGO_FA4_SHORT_PREFILL.override(False):
                self.assertIsNone(plan(303104, 255))
            with patch.object(backend, "is_in_prefill_graph_scope", return_value=True):
                self.assertIsNone(plan(303104, 255))

    def test_minimum_suffix_exception(self):
        """Only a supported eager pair may admit a one-token suffix."""

        def prepare(
            long=6108, short=1, prefix=98304, peer=90000, reverse=False, extra=0
        ):
            spans = [(prefix, long), (peer, short)]
            if reverse:
                spans.reverse()
            prefixes, queries = map(list, zip(*spans, strict=True))
            total = sum(prefixes) + sum(queries)
            batch = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens_cpu=prefixes,
                extend_seq_lens_cpu=queries,
                seq_lens_sum=total,
                cross_attention_custom_mask=None,
                tbo_children=None,
                tbo_parent_token_range=None,
            )
            slots = torch.empty(sum(prefixes) + 256, dtype=torch.int32, device="meta")
            scratch = torch.empty(
                2, total + extra, 1, 128, dtype=torch.bfloat16, device="meta"
            )
            return backend.ErgoPrefillPlan.prepare(
                batch,
                slots,
                scratch,
                torch.tensor([0, queries[0], sum(queries)], dtype=torch.int32),
                torch.tensor([0, prefixes[0], sum(prefixes)], dtype=torch.int32),
            )

        with (
            envs.SGLANG_OPT_ERGO_MIXED_PREFILL.override(True),
            envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(True),
            patch.object(
                backend.ErgoPrefillPlan, "_supports_mixed_device", return_value=True
            ),
            patch.object(
                backend.ErgoPrefillPlan, "_supports_two_cta", return_value=True
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for reverse in (True, False):
                plan = prepare(reverse=reverse, extra=32)
                self.assertTrue(plan.mixed_prefill)
                self.assertFalse(plan.split_prefix)
                self.assertEqual(
                    plan.cu_kv.tolist(), [0, 90001 if reverse else 104412, 194413]
                )
                self.assertEqual(plan.slots.numel(), 188304)
                self.assertEqual(plan.scratch.size(1), 194413)
            self.assertTrue(prepare(long=7168, short=1024).mixed_prefill)
            self.assertFalse(prepare(short=1025).mixed_prefill)
            for kwargs in (
                dict(long=6107),
                dict(short=0),
                dict(prefix=98303),
                dict(peer=89999),
                dict(long=8192),
                dict(extra=-1),
            ):
                with self.subTest(**kwargs):
                    self.assertIsNone(prepare(**kwargs))
            for disabled in (
                envs.SGLANG_OPT_ERGO_MIXED_PREFILL.override(False),
                envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(False),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
                patch.object(backend, "is_in_prefill_graph_scope", return_value=True),
                patch.object(
                    backend.ErgoPrefillPlan,
                    "_supports_mixed_device",
                    return_value=False,
                ),
                patch.object(
                    backend.ErgoPrefillPlan, "_supports_two_cta", return_value=False
                ),
            ):
                with disabled:
                    self.assertIsNone(prepare())
                    self.assertFalse(prepare(short=115).mixed_prefill)

    def test_prefix_chunk_and_suffix_order(self):
        """With zero scores each result is the mean of just its own causal values."""

        def gather(k, v, slots, ko, vo):
            for src, dst in ((k, ko), (v, vo)):
                dst[: len(slots)].copy_(src.float()[slots])

        def attend(
            q, k, v, *, causal, softmax_scale, num_splits, pack_gqa, return_lse=False
        ):
            self.assertEqual(num_splits, 8 if fixed else int(return_lse))
            n, m = q.shape[1], v.shape[1]
            # Uniform attention in a single sequence. A short suffix starts at
            # the lower-right causal offset. A split prefix is wholly visible.
            count = torch.arange(m - n + 1, m + 1) if causal else torch.full((n,), m)
            out = v.float().cumsum(1)[:, count - 1] / count[None, :, None, None]
            lse = count.float().log()[None, None, :].expand(1, 8, n)
            return out.expand_as(q).bfloat16(), lse if return_lse else None

        def merge(a, la, b, lb):
            wa, wb = la.exp().unsqueeze(-1), lb.exp().unsqueeze(-1)
            return ((a * wa + b * wb) / (wa + wb)).bfloat16(), None

        cache = (
            torch.tensor([6.0, 2.0, 10.0, 4.0, 8.0])
            .view(-1, 1, 1)
            .expand(-1, 1, 128)
            .to(torch.float8_e4m3fn)
        )
        long = ([1, 3], [6.0, 8.0, 10.0], [4.0, 5.0, 6.0])
        short = ([0, 4, 2], [12.0], [9.0])
        single = ([1, 3, 0, 4, 2], [12.0, 14.0, 16.0, 18.0], [7.0, 8.0, 9.0, 10.0])
        for pair in ((long, short), (short, long), (single,)):
            fixed = len(pair) == 1
            slots, values, expected = (
                single if fixed else (a + b for a, b in zip(*pair, strict=True))
            )
            spans = tuple((len(p), len(v)) for p, v, _ in pair)
            q = torch.zeros(4, 8, 128, dtype=torch.bfloat16)
            v = torch.zeros(4, 10, 128, dtype=torch.bfloat16)[:, -1:]
            v.copy_(torch.tensor(values).view(-1, 1, 1))
            scratch = torch.full((2, 9, 1, 128), torch.nan, dtype=torch.bfloat16)
            plan = backend.ErgoPrefillPlan(
                torch.tensor(slots, dtype=torch.int32),
                spans,
                scratch,
                torch.tensor([0, 4] if fixed else [0, spans[0][1], 4]),
                torch.tensor([0, 9] if fixed else [0, sum(spans[0]), 9]),
                4,
                4 if fixed else 3,
                9 if fixed else 5,
                num_splits=8 if fixed else 0,
                mixed_prefill=not fixed,
                fixed_prefill=fixed,
            )
            with (
                patch.dict(
                    "sys.modules",
                    {
                        "sglang.kernels.ops.attention.flash_attn.cute": SimpleNamespace(
                            flash_attn_func=attend
                        ),
                        "sglang.kernels.ops.attention.merge_state": SimpleNamespace(
                            merge_state_triton=merge
                        ),
                    },
                ),
                patch.object(gather_fp8_prefix, "gather_fp8_prefix", gather),
                patch.object(backend.ErgoPrefillPlan, "_logged_split", True),
                patch.object(backend.ErgoPrefillPlan, "_logged_mixed", True),
                patch.object(backend.ErgoPrefillPlan, "_logged_fixed", True),
            ):
                result = plan.forward(
                    q,
                    torch.zeros_like(v),
                    v,
                    (torch.zeros_like(cache), cache),
                    128**-0.5,
                )
            reference = torch.tensor(expected, dtype=torch.bfloat16)[
                :, None, None
            ].expand_as(q)
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
            if fixed:
                self.assertTrue(scratch.isfinite().all())
                continue
            gap = 2 if pair[0] is long else 6
            self.assertTrue(scratch[:, gap : gap + 3].isnan().all())
            self.assertEqual(int(scratch[1, :, 0, 0].isnan().sum()), 3)


if __name__ == "__main__":
    unittest.main()
