"""CPU tests for FlashInfer's all-window DSpark draft planning."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_backend as fi
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _backend(*, enabled=True, windows=(7, 7), draft=True, ring=False):
    runner = Mock(
        device="cpu",
        is_draft_worker=draft,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        sliding_window_size=7,
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="flashinfer",
    )
    runner.req_to_token_pool.row_width = 1024
    runner.runner_ids.is_translating = False
    runner.model_config.is_encoder_decoder = False
    runner.model_config.attention_arch = fi.AttentionArch.MHA
    runner.model_config.num_attention_heads = 64
    runner.model_config.get_max_num_attention_heads.return_value = 64
    runner.model_config.get_num_kv_heads.return_value = 1
    runner.model_config.head_dim = 128
    runner.model_config.num_hidden_layers = len(windows)
    runner.model_config.hf_config.architectures = ["DSparkDraftModel"]
    runner.model.layers = [Mock() for _ in windows]
    for layer, window in zip(runner.model.layers, windows):
        layer.self_attn.attn.sliding_window_size = window
    parallel = SimpleNamespace(
        attn_dp_enabled=False, attn_cp_size=1, attn_dcp_size=1, attn_tp_size=8
    )
    execution = Mock()
    execution.deterministic.enable_deterministic_inference = False
    with (
        envs.SGLANG_OPT_DSPARK_WINDOW_ONLY.override(enabled),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        patch.object(fi.DllmConfig, "from_server_args", return_value=None),
        patch.multiple(
            fi,
            create=True,
            get_parallel=lambda: parallel,
            get_exec=lambda: execution,
            get_platform=lambda: SimpleNamespace(is_sm100=False),
            get_spec=lambda: SimpleNamespace(speculative_dflash_draft_kv_ring=ring),
            get_cuda_graph_max_batch_size=lambda _: 2,
            get_buffer=Mock(),
            resolve_window_kv_pool=lambda _: None,
            should_use_tensor_core=Mock(),
            BatchPrefillWithPagedKVCacheWrapper=Mock(),
            BatchPrefillWithRaggedKVCacheWrapper=Mock(),
            BatchDecodeWithPagedKVCacheWrapper=Mock(),
        ),
    ):
        backend = fi.FlashInferAttnBackend(runner)
    # Keep the actual graph sizing and allocation logic, redirecting only the device.
    zeros = torch.zeros
    with patch.object(torch, "zeros", lambda n, dtype, device: zeros(n, dtype=dtype)):
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=16)
    return backend


def _batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=2,
        positions=torch.arange(16),
        seq_lens=torch.tensor([300000, 1]),
        seq_lens_cpu=torch.tensor([300008, 1]),
        seq_lens_sum=300009,
        req_pool_indices=torch.tensor([1, 0]),
        iteration_ids=None,
        encoder_lens=None,
        ragged_verify_layout=None,
        spec_info=DFlashVerifyInput(
            draft_token=None, positions=None, draft_token_num=8
        ),
    )


class TestDSparkWindowOnly(CustomTestCase):
    def test_graph_buffers_and_fallback(self):
        backend = _backend()
        self.assertEqual(backend.num_wrappers, 1)
        self.assertEqual(backend.cuda_graph_kv_indices[0].numel(), 2 * (7 + 8))
        self.assertIsNone(backend.cuda_graph_custom_mask)
        for kwargs in (
            dict(enabled=False),
            dict(draft=False),
            dict(windows=(7, -1)),
            dict(windows=(7, 6)),
            dict(ring=True),
        ):
            with self.subTest(kwargs=kwargs):
                baseline = _backend(**kwargs)
                self.assertEqual(baseline.num_wrappers, 2)
                self.assertEqual(len(baseline.cuda_graph_kv_indices), 2)
                self.assertEqual(baseline.cuda_graph_custom_mask.numel(), 16 * 1024)

    def test_window_plan_unchanged_on_eager_capture_and_replay(self):
        for enabled in (False, True):
            backend = _backend(enabled=enabled)
            batch = _batch()
            updater = backend.indices_updater_prefill
            with (
                patch.object(updater, "call_begin_forward") as plan,
                patch.object(fi, "BatchPrefillWithPagedKVCacheWrapper", create=True),
            ):
                for stage in ("eager", "capture", "replay"):
                    plan.reset_mock()
                    if stage == "eager":
                        backend.init_forward_metadata(batch)
                    else:
                        backend.init_forward_metadata_out_graph(
                            batch, in_capture=stage == "capture"
                        )
                    self.assertEqual(plan.call_count, 1 if enabled else 2)
                    window = plan.call_args_list[0].kwargs["window"]
                    self.assertEqual(window.start.tolist(), [299993, 0])
                    self.assertEqual(window.lens.tolist(), [7, 1])
                    self.assertEqual(window.window_left, 7)
                    if not enabled:
                        self.assertIsNone(plan.call_args_list[1].kwargs["window"])

    def test_decode_plans_only_the_existing_wrappers(self):
        for enabled in (False, True):
            backend = _backend(enabled=enabled)
            batch = _batch()
            batch.forward_mode = ForwardMode.DECODE
            batch.seq_lens_cpu = batch.seq_lens
            batch.spec_info = None
            with patch.object(
                backend.indices_updater_decode, "call_begin_forward"
            ) as plan:
                backend.init_forward_metadata(batch)
            self.assertIsInstance(backend.forward_metadata, fi.DecodeMetadata)
            self.assertIs(
                backend.forward_metadata.decode_wrappers, backend.decode_wrappers
            )
            self.assertEqual(plan.call_count, 1 if enabled else 2)
            self.assertEqual(plan.call_args_list[0].args[1].tolist(), [8, 1])

    def test_reject_incompatible_graph_before_planning(self):
        backend = _backend()
        batch = _batch()
        for obj, field, value in (
            (batch, "forward_mode", ForwardMode.DECODE),
            (batch.spec_info, "custom_mask", torch.ones(1)),
            (batch.spec_info, "ragged_verify_layout", object()),
            (batch, "positions", torch.arange(15)),
            (backend, "cuda_graph_kv_indices", [torch.empty(29)]),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                with self.assertRaisesRegex(ValueError, "DSpark draft graph"):
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)


if __name__ == "__main__":
    unittest.main()
