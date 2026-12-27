"""Check request boundaries and precision gates in Ergo's eager global prefill."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import flash_attention_v4
from sglang.kernels.ops.kvcache import gather_fp8_prefix
from sglang.srt.layers.attention.flashinfer_backend import ErgoPrefillPlan
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestErgoPrefill(CustomTestCase):
    def test_packed_prefix_and_query_boundaries(self):
        # Two uneven chunks. The final 256 slot IDs and unused indptr entries
        # belong to FlashInfer's headroom and must never enter the dense read.
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=None,
            req_pool_indices=None,
            seq_lens=None,
            out_cache_loc=None,
            seq_lens_sum=391316,
            extend_prefix_lens_cpu=[90003, 300031],
            extend_seq_lens_cpu=[257, 1025],
        )
        scratch = torch.empty((2, 391316, 1, 128), device="meta", dtype=torch.bfloat16)
        slots = torch.empty(390034 + 256, dtype=torch.int32)
        qo = torch.tensor([0, 257, 1282, -1], dtype=torch.int32)
        kv = torch.tensor([0, 90003, 390034, -1], dtype=torch.int32)

        def prepare(current=batch, buf=scratch):
            return ErgoPrefillPlan.prepare(current, slots, buf, qo, kv)

        plan = prepare()
        self.assertEqual(plan.slots.numel(), 390034)
        self.assertEqual(plan.slots.data_ptr(), slots.data_ptr())
        self.assertEqual(plan.cu_q.tolist(), [0, 257, 1282])
        self.assertEqual(plan.cu_kv.tolist(), [0, 90260, 391316])
        self.assertEqual((plan.max_q, plan.max_kv), (1025, 301056))

        self.assertIsNone(prepare(buf=scratch[:, :-1]))
        for override in (
            dict(forward_mode=ForwardMode.TARGET_VERIFY),
            dict(extend_prefix_lens_cpu=None),
            dict(extend_seq_lens_cpu=[1282]),
            dict(extend_prefix_lens_cpu=[0, 390034]),
            dict(extend_seq_lens_cpu=[1, 1281]),
            dict(cross_attention_custom_mask=torch.ones(1)),
            dict(seq_lens_sum=391315),
        ):
            with self.subTest(override=override):
                self.assertIsNone(prepare(replace(batch, **override)))

    def test_prefill_crossover_is_checked_per_request(self):
        for p, n, selected in (
            (8191, 8192, False),
            (8192, 8192, True),
            (8192, 1024, True),
            (8192, 1023, False),
            (32767, 256, False),
            (32768, 256, True),
            (65536, 255, False),
            (90000, 63, False),
            (89999, 128, False),
            (90000, 128, True),
        ):
            with self.subTest(prefix=p, query=n):
                # Check the lower bound even when a long peer is present.
                prefix, query = ([p], [n]) if n == 8192 else ([p, 131072], [n, 512])
                total = sum(prefix) + sum(query)
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=len(prefix),
                    input_ids=None,
                    req_pool_indices=None,
                    seq_lens=None,
                    out_cache_loc=None,
                    seq_lens_sum=total,
                    extend_prefix_lens_cpu=prefix,
                    extend_seq_lens_cpu=query,
                )
                plan = ErgoPrefillPlan.prepare(
                    batch,
                    torch.empty(sum(prefix), device="meta", dtype=torch.int32),
                    torch.empty(
                        (2, total, 1, 128), device="meta", dtype=torch.bfloat16
                    ),
                    torch.tensor([0, *query]).cumsum(0, dtype=torch.int32),
                    torch.tensor([0, *prefix]).cumsum(0, dtype=torch.int32),
                )
                self.assertEqual(plan is not None, selected)

    def test_mixed_prefix_dispatch(self):
        for prefixes, queries, selected in (
            ([131072], [128], False),
            ([131072, 131072], [64, 64], False),
            ([131072, 131072], [128, 64], True),
            ([131072, 262144, 131072], [1024, 1024, 128], True),
            ([131072, 262144, 131072], [64, 1024, 64], False),
            ([131072, 262144, 131072], [1024, 1024, 127], False),
            ([131072, 262144, 131072], [512, 1024, 128], False),
            ([131072, 262144, 4096], [1024, 1024, 6144], True),
            ([131072, 4095], [1024, 6144], False),
            ([131072, 4096], [1024, 4095], False),
            ([131072, 0], [1024, 6144], False),
            ([131072] * 4, [128] * 4, False),
        ):
            with self.subTest(prefixes=prefixes, queries=queries):
                total = sum(prefixes) + sum(queries)
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=len(prefixes),
                    extend_prefix_lens_cpu=prefixes,
                    extend_seq_lens_cpu=queries,
                    seq_lens_sum=total,
                    cross_attention_custom_mask=None,
                    tbo_children=None,
                    tbo_parent_token_range=None,
                )
                plan = ErgoPrefillPlan.prepare(
                    batch,
                    torch.empty(sum(prefixes), device="meta", dtype=torch.int32),
                    torch.empty(
                        (2, total, 1, 128), device="meta", dtype=torch.bfloat16
                    ),
                    torch.tensor([0, *queries]).cumsum(0, dtype=torch.int32),
                    torch.tensor([0, *prefixes]).cumsum(0, dtype=torch.int32),
                )
                self.assertEqual(plan is not None, selected)
                if selected:
                    self.assertEqual(plan.num_splits, 0)
                    self.assertEqual(plan.cu_kv[-1], total)

    def test_current_chunk_keeps_bf16_and_causal_alignment(self):
        # Exercise the same plan on tiny spans with CPU implementations only
        # for the external GPU calls. Each request uses nonsequential slots.
        scratch = torch.empty((2, 10, 1, 128), dtype=torch.bfloat16)
        plan = ErgoPrefillPlan(
            slots=torch.tensor([4, 0, 3, 6, 2], dtype=torch.int32),
            spans=((3, 2), (2, 3)),
            scratch=scratch,
            cu_q=torch.tensor([0, 2, 5]),
            cu_kv=torch.tensor([0, 5, 10]),
            query_rows=5,
            max_q=3,
            max_kv=5,
            num_splits=6,
        )
        layer = SimpleNamespace(
            attn_type=AttentionType.DECODER,
            is_cross_attention=False,
            logit_cap=0.0,
            sliding_window_size=-1,
            k_scale_float=None,
            v_scale_float=1.0,
            tp_q_head_num=8,
            head_dim=128,
        )
        q = torch.zeros(5, 8, 128, dtype=torch.bfloat16)
        k = torch.zeros(5, 1, 128, dtype=torch.bfloat16)
        v = torch.tensor([1.03125, 4, 10, 12, 15], dtype=torch.bfloat16)[
            :, None, None
        ].expand_as(k)
        cache = (
            torch.zeros(7, 1, 128, dtype=torch.float8_e4m3fn),
            torch.arange(7.0)
            .view(7, 1, 1)
            .expand(7, 1, 128)
            .contiguous()
            .to(torch.float8_e4m3fn),
        )
        self.assertTrue(plan.supports(layer, q, k, v, cache))
        arena = torch.empty(7, 1, 4096, dtype=cache[0].dtype)
        pitched = arena[:, :, :128], arena[:, :, 128:256]
        self.assertTrue(plan.supports(layer, q, k, v, pitched))
        self.assertFalse(
            plan.supports(layer, q, k, v, (pitched[0], arena[:, :, :256:2]))
        )
        self.assertFalse(
            plan.supports(layer, q, k, v, (cache[0], cache[1][:1].expand_as(cache[1])))
        )
        for kwargs in (
            dict(sliding_window_size=511),
            dict(k_scale_float=0.75),
            dict(logit_cap=1.0),
        ):
            with self.subTest(kwargs=kwargs):
                other = SimpleNamespace(**(vars(layer) | kwargs))
                self.assertFalse(plan.supports(other, q, k, v, cache))
        self.assertFalse(plan.supports(layer, q[:-1], k, v, cache))
        self.assertFalse(plan.supports(layer, q, k, v, (k, v)))

        def gather(kc, vc, slots, ko, vo):
            ko[: len(slots)].copy_(kc.float()[slots])
            vo[: len(slots)].copy_(vc.float()[slots])

        def attention(
            q, k, v, cu_seqlens_q, cu_seqlens_k, causal, num_splits, **kwargs
        ):
            self.assertTrue(causal)
            self.assertEqual(num_splits, 6)
            parts = []
            for (start, end), (first, last) in zip(
                zip(cu_seqlens_q, cu_seqlens_q[1:]),
                zip(cu_seqlens_k, cu_seqlens_k[1:]),
                strict=True,
            ):
                mask = torch.ones(end - start, last - first, dtype=torch.bool).tril(
                    diagonal=int(last - first - end + start)
                )
                parts.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q[start:end].transpose(0, 1).float(),
                        k[first:last].transpose(0, 1).float(),
                        v[first:last].transpose(0, 1).float(),
                        attn_mask=mask,
                    ).transpose(0, 1)
                )
            return torch.cat(parts).bfloat16()

        with (
            patch.object(gather_fp8_prefix, "gather_fp8_prefix", gather),
            patch.object(flash_attention_v4, "flash_attn_varlen_func", attention),
        ):
            result = plan.forward(q, k, v, cache, 128**-0.5)
        self.assertEqual(
            scratch[1, :, 0, 0].tolist(), [4, 0, 3, 1.03125, 4, 6, 2, 10, 12, 15]
        )
        # Uniform scores: per-row means include each request's own prefix and
        # current token, excluding its future tokens and the other request.
        expected = torch.tensor(
            [8.03125 / 4, 12.03125 / 5, 18 / 3, 30 / 4, 45 / 5], dtype=torch.bfloat16
        )
        torch.testing.assert_close(
            result, expected[:, None, None].expand_as(result), atol=0, rtol=0
        )

    def test_split_selection_and_partial_storage(self):
        # Preserve auto-selection for small, balanced or large queries. The
        # split budget applies to *all* query rows, not the longest request.
        skew = [300000, 100000, 150000]
        for prefixes, queries, expected in (
            (skew, [1100, 1024, 1000], 6),
            (skew, [256] * 3, 0),
            ([100000] * 3, [1024] * 3, 0),
            ([500000], [8192], 0),
            ([100000, 200000], [1024, 1024], 6),
            ([200000, 100000], [2048, 2048], 6),
            ([100000, 200000], [1024, 1023], 0),
            ([100000, 200000], [2048, 2049], 0),
            ([100000, 199999], [1024, 1024], 0),
        ):
            with self.subTest(prefixes=prefixes, queries=queries):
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
                plan = ErgoPrefillPlan.prepare(
                    batch,
                    torch.empty(sum(prefixes), device="meta", dtype=torch.int32),
                    torch.empty(
                        (2, total, 1, 128), device="meta", dtype=torch.bfloat16
                    ),
                    torch.tensor([0, *queries]).cumsum(0, dtype=torch.int32),
                    torch.tensor([0, *prefixes]).cumsum(0, dtype=torch.int32),
                )
                self.assertEqual(plan.num_splits, expected)
                partial_bytes = plan.num_splits * plan.query_rows * 8 * (128 + 1) * 4
                self.assertLess(partial_bytes, 97 << 20)


if __name__ == "__main__":
    unittest.main()
