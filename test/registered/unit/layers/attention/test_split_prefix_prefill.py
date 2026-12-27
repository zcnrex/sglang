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
            with (
                envs.SGLANG_OPT_ERGO_FA4_STRIPED_PREFIX.override(True),
                patch.object(
                    ErgoPrefillPlan, "_supports_mixed_device", return_value=True
                ),
            ):
                self.assertTrue(plan([98304], [8192]).striped_prefix)
                for remainder in range(64, 512, 64):
                    self.assertTrue(plan([98304 + remainder], [8192]).striped_prefix)
                self.assertFalse(plan([98367], [8192]).striped_prefix)
                self.assertFalse(plan([98304], [8184]).striped_prefix)
                with (
                    envs.SGLANG_OPT_ERGO_FA4_PREFIX_TAIL.override(True),
                    patch.object(
                        ErgoPrefillPlan, "_prefix_tail_config", return_value=object()
                    ) as tail,
                ):
                    for p, n in ((98304, 6108), (147456, 7021), (393664, 7104)):
                        self.assertIs(plan([p], [n]).prefix_tail, tail.return_value)
                    for p, n in (
                        (98304, 6107),
                        (98304, 7105),
                        (98304, 8192),
                        (98305, 7021),
                        (393728, 7104),
                    ):
                        self.assertIsNone(plan([p], [n]).prefix_tail)
                    self.assertIsNone(plan([98304, 98304], [3072, 3072]).prefix_tail)
                    with prefill_graph_scope(full_graph=True):
                        self.assertIsNone(plan([98304], [6108]).prefix_tail)
                    with envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(False):
                        self.assertIsNone(plan([98304], [6108]).prefix_tail)
                    self.assertEqual(tail.call_count, 3)
                with envs.SGLANG_OPT_ERGO_FA4_PREFIX_TAIL.override(False):
                    self.assertIsNone(plan([98304], [6108]).prefix_tail)
                self.assertFalse(plan([98304, 98304], [4096, 4096]).striped_prefix)
                with prefill_graph_scope(full_graph=True):
                    self.assertFalse(plan([98304], [8192]).striped_prefix)
                with envs.SGLANG_OPT_ERGO_FA4_SPLIT_PREFIX.override(False):
                    self.assertFalse(plan([98304], [8192]).striped_prefix)
            with envs.SGLANG_OPT_ERGO_FA4_STRIPED_PREFIX.override(False):
                self.assertFalse(plan([98304], [8192]).striped_prefix)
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

    def test_tail_respects_selector_overrides(self):
        from unittest.mock import Mock

        inputs = SimpleNamespace(
            disable_2cta=False, disable_s_ping_pong=False, requested_use_swapab=None
        )
        config = Mock()
        config.select_fwd_config.return_value = SimpleNamespace(
            use_2cta_instrs=True,
            is_static_persistent=True,
            tile_m=128,
            tile_n=128,
            q_stage=2,
            ex2_emu_freq=0,
            use_swapab=False,
        )
        interface = Mock()
        interface._get_device_arch.return_value = 103
        interface.get_num_sms_for_selection.return_value = 148
        interface._get_fwd_inputs.return_value = inputs
        cute = SimpleNamespace(config=config, interface=interface)
        props = SimpleNamespace(multi_processor_count=148)
        scratch = SimpleNamespace(device=torch.device("cuda", 0))

        def select():
            return ErgoPrefillPlan._prefix_tail_config(scratch, 147456, 7104)

        with (
            patch.dict(
                "sys.modules", {"sglang.kernels.ops.attention.flash_attn.cute": cute}
            ),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            self.assertIs(select(), config.derive_fwd_config.return_value)
            facts = interface._get_fwd_inputs.call_args.kwargs
            self.assertEqual(facts["total_q"], 2368)
            self.assertEqual(facts["total_k"], 147456)
            self.assertEqual(facts["num_splits"], 1)
            config.derive_fwd_config.assert_called_once_with(
                config.select_fwd_config.return_value,
                inputs,
                q_stage=1,
                use_s_ping_pong=True,
            )
            for option, value in (
                ("disable_2cta", True),
                ("disable_s_ping_pong", True),
                ("requested_use_swapab", False),
                ("requested_use_swapab", True),
            ):
                with (
                    self.subTest(option=option, value=value),
                    patch.object(inputs, option, value),
                ):
                    self.assertIsNone(select())
            with patch.object(props, "multi_processor_count", 132):
                self.assertIsNone(select())
            interface.get_num_sms_for_selection.return_value = 132
            self.assertIsNone(select())
            self.assertEqual(config.derive_fwd_config.call_count, 1)

    def test_split_matches_dense_causal_attention(self):
        self._check_against_dense(striped=False)

    def test_striped_matches_dense_causal_attention(self):
        self._check_against_dense(striped=True)

    def test_tail_keeps_the_whole_prefix_and_causal_chunk(self):
        with patch.object(ErgoPrefillPlan, "_PREFIX_WAVE", 3):
            self._check_against_dense(striped=False, tail=object())

    def _check_against_dense(self, striped, tail=None):
        # The suffix is a strided BF16 projection. Its keys and values must
        # never round through the prefix cache. Poison the unused scratch tail.
        gen = torch.Generator().manual_seed(123)
        q = torch.randn(5, 8, 128, generator=gen, dtype=torch.bfloat16)
        k, v = torch.randn(5, 2, 128, generator=gen, dtype=q.dtype).split(1, dim=1)
        cache = torch.randn(2, 7, 1, 128, generator=gen).to(torch.float8_e4m3fn)
        slots = torch.tensor([4, 1, 6, 0], dtype=torch.int32)
        plan = ErgoPrefillPlan(
            slots=slots,
            spans=((4, 5),),
            scratch=torch.full((2, 9, 1, 128), torch.nan, dtype=q.dtype),
            cu_q=torch.tensor([0, 5]),
            cu_kv=torch.tensor([0, 9]),
            query_rows=5,
            max_q=5,
            max_kv=9,
            split_prefix=True,
            striped_prefix=striped,
            prefix_tail=tail,
        )

        def gather(kc, vc, rows, ko, vo):
            ko[: len(rows)].copy_(kc.float()[rows])
            vo[: len(rows)].copy_(vc.float()[rows])

        query = q
        calls = []

        def attend(q, k, v, *, causal, softmax_scale, **kwargs):
            calls.append((q.size(1), k.size(1), causal, kwargs.get("config")))
            if striped and not causal:
                self.assertEqual(q.shape[0], 4)
                self.assertEqual(q.stride(0), 0)
                self.assertEqual(q.data_ptr(), query.data_ptr())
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

        def merge_stripes(old, lse, new, new_lse):
            self.assertEqual(old.shape, (4, 5, 8, 128))
            self.assertEqual(lse.shape, (4, 8, 5))
            weights = torch.cat([lse, new_lse]).softmax(0).transpose(1, 2)
            values = torch.cat([old, new]).float()
            return (values * weights.unsqueeze(-1)).sum(0).to(q.dtype)

        kernels = {
            "sglang.kernels.ops.kvcache.gather_fp8_prefix": SimpleNamespace(
                gather_fp8_prefix=gather
            ),
            "sglang.kernels.ops.attention.flash_attn.cute": SimpleNamespace(
                flash_attn_func=attend
            ),
            "sglang.kernels.ops.attention.merge_state": SimpleNamespace(
                merge_state_triton=merge, merge_prefix_stripes=merge_stripes
            ),
        }
        with (
            patch.dict("sys.modules", kernels),
            patch.object(ErgoPrefillPlan, "_logged_split", False),
            patch.object(ErgoPrefillPlan, "_logged_striped", False),
            patch.object(ErgoPrefillPlan, "_logged_tail", False),
        ):
            out = plan.forward(q, k, v, cache.unbind(), 128**-0.5)
        if tail is not None:
            self.assertEqual(
                calls,
                [(3, 4, False, None), (2, 4, False, tail), (5, 5, True, None)],
            )
        dense = torch.cat([cache.float()[:, slots], torch.stack([k, v]).float()], dim=1)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1),
            *dense.transpose(1, 2).unbind(),
            attn_mask=torch.ones(5, 9, dtype=torch.bool).tril(diagonal=4),
        ).transpose(0, 1)
        self.assertEqual(out.dtype, q.dtype)
        torch.testing.assert_close(out.float(), expected, atol=0.005, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
