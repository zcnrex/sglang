"""Kimi-K3 CPU checks: expert layout metadata, the prefill MoE autotune gate,
and the MoE top-k format."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import TopKConfig, TopKOutputFormat
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models import kimi_k3
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK3LinearForCausalLM,
)
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestKimiK3ExpertPlacement(CustomTestCase):
    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args(
            enable_eplb=False, ep_num_redundant_experts=0
        )
        scope.install()
        self.addCleanup(scope.restore)

    def test_text_and_multimodal_metadata(self):
        config = KimiLinearConfig(
            num_hidden_layers=93, num_experts=896, num_expert_group=1
        )
        with get_exec().moe.override(enable_eplb=False, ep_num_redundant_experts=0):
            text = KimiK3LinearForCausalLM.get_model_config_for_expert_location(config)
            multimodal = (
                KimiK3ForConditionalGeneration.get_model_config_for_expert_location(
                    SimpleNamespace(text_config=config)
                )
            )
        self.assertEqual(text, multimodal)
        self.assertEqual(
            (text.num_layers, text.num_logical_experts, text.num_groups), (93, 896, 1)
        )


Model = KimiK3ForConditionalGeneration


def _situ_moe_layer(*, use_mega_moe: bool) -> FusedMoE:
    method = object.__new__(Mxfp4MoEMethod)
    method.uses_trtllm_situ_routed = lambda: True
    method.use_mega_moe = use_mega_moe
    layer = object.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method
    layer.num_local_experts = 4
    return layer


class _StandIn:
    def __init__(self, *layers: FusedMoE):
        self._layers = layers
        self._situ_routed_moe_layers = Model._find_situ_routed_moe_layers(self)

    def modules(self):
        return iter(self._layers)


class TestKimiK3PrefillMoeAutotune(CustomTestCase):
    """SiTU warmup requires compatible weights and plain TP routing."""

    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args()
        scope.install()
        self.addCleanup(scope.restore)

    def test_megamoe_layer_is_never_tuned(self):
        trtllm = _situ_moe_layer(use_mega_moe=False)
        mega = _situ_moe_layer(use_mega_moe=True)
        self.assertEqual(_StandIn(trtllm, mega)._situ_routed_moe_layers, [trtllm])
        with get_disagg().override(disaggregation_mode="prefill"):
            self.assertFalse(Model.wants_prefill_autotune(_StandIn(mega)))

    def test_aggregate_prefill_opt_in(self):
        model = _StandIn(_situ_moe_layer(use_mega_moe=False))
        for mode, dp, full, expected in (
            ("null", False, False, True),
            ("null", False, True, False),
            ("null", True, False, False),
            ("decode", False, False, False),
            ("prefill", False, True, True),
        ):
            with (
                self.subTest(mode=mode, dp=dp, full=full),
                envs.SGLANG_OPT_K3_PREFILL_MOE_AUTOTUNE.override(True),
                envs.SGLANG_FLASHINFER_AUTOTUNE_EXTEND.override(full),
                get_disagg().override(disaggregation_mode=mode),
                get_flags().dp.override(enabled=dp),
                get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
                get_exec().kernel.override(flashinfer_autotune_skip_ops=None),
            ):
                self.assertEqual(Model.wants_prefill_autotune(model), expected)
                self.assertFalse(Model.wants_prefill_autotune(_StandIn()))

    def test_default_tunes_only_on_plain_pd_prefill(self):
        model = _StandIn(_situ_moe_layer(use_mega_moe=False))
        skip = ["flashinfer::trtllm_fp4_block_scale_moe"]
        cases = (
            ("pd_prefill", "prefill", False, MoeA2ABackend.NONE, None, True),
            ("decode", "decode", False, MoeA2ABackend.NONE, None, False),
            ("not_disaggregated", "null", False, MoeA2ABackend.NONE, None, False),
            ("dp_attention", "prefill", True, MoeA2ABackend.NONE, None, False),
            ("deepep_a2a", "prefill", False, MoeA2ABackend.DEEPEP, None, False),
            ("op_skipped", "prefill", False, MoeA2ABackend.NONE, skip, False),
        )
        for name, mode, dp_attention, a2a, skip_ops, expected in cases:
            with (
                self.subTest(name),
                envs.SGLANG_OPT_K3_PREFILL_MOE_AUTOTUNE.override(False),
                get_disagg().override(disaggregation_mode=mode),
                get_flags().dp.override(enabled=dp_attention),
                get_flags().moe.override(a2a_backend=a2a),
                get_exec().kernel.override(flashinfer_autotune_skip_ops=skip_ops),
            ):
                self.assertEqual(Model.wants_prefill_autotune(model), expected)


class TestKimiK3PrefillTpFront(CustomTestCase):
    def test_static_tp8_front_eligibility(self):
        group = Mock()
        parallel = SimpleNamespace(
            nnodes=1,
            tp_size=8,
            tp_group=group,
            pp_size=1,
            dp_size=1,
            moe_dp_size=1,
            moe_ep_size=2,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=8,
            enable_layernorm_sp=False,
        )
        experts = _situ_moe_layer(use_mega_moe=False)
        experts.use_cuda_mxfp4_prefill_moe = False
        experts.dispatcher = Mock(
            spec=StandardDispatcher, skip_local_expert_mapping=True, fp4_allgather=False
        )
        cfg = TopKConfig(
            top_k=16,
            output_format=TopKOutputFormat.STANDARD,
            scoring_func="sigmoid",
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            correction_bias=torch.zeros(896, dtype=torch.float32),
        )
        model = SimpleNamespace(
            _is_k31=True,
            _front_fp32=True,
            _front_sizes=(1536, 896, 3584),
            _front_w=SimpleNamespace(shape=(6016, 7168)),
            _moe_front_needs_dense_bf16=False,
            _route_quant_fuse_eligible=True,
            experts=experts,
            topk=SimpleNamespace(
                is_draft=False,
                topk_config=cfg,
                enable_waterfill=False,
                waterfill_balancer=None,
            ),
        )
        # Evaluate the cached property afresh for each simulated deployment.
        eligible = kimi_k3.KimiK3MoE._prefill_tp_front_supported.func
        with (
            get_context().override_server_args(),
            patch.object(kimi_k3, "get_parallel", return_value=parallel),
            patch.object(kimi_k3, "_k3_sm103_node", return_value=True),
            patch.object(
                kimi_k3, "can_postprocess_precomputed_topk", return_value=True
            ),
        ):
            for ep in (1, 2):
                with self.subTest(ep=ep), patch.object(parallel, "moe_ep_size", ep):
                    self.assertTrue(eligible(model))
            for obj, name, value in (
                (parallel, "attn_cp_size", 8),
                (parallel, "moe_ep_size", 4),
                (model.topk, "is_draft", True),
                (experts.dispatcher, "skip_local_expert_mapping", False),
                (experts, "use_cuda_mxfp4_prefill_moe", True),
                (cfg, "correction_bias", cfg.correction_bias.bfloat16()),
            ):
                with self.subTest(name), patch.object(obj, name, value):
                    self.assertFalse(eligible(model))
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertFalse(eligible(model))
            group.get_available_pynccl_comm.return_value = None
            self.assertFalse(eligible(model))

    def test_size_dtype_and_capture_guards(self):
        model = SimpleNamespace(_prefill_tp_front_supported=True)
        x = SimpleNamespace(shape=(8192, 7168), dtype=torch.bfloat16, is_cuda=True)
        eligible = kimi_k3.KimiK3MoE._can_use_prefill_tp_front
        with (
            envs.SGLANG_OPT_K3_PREFILL_TP_FRONT.override(True),
            patch.object(
                kimi_k3, "get_forward", return_value=SimpleNamespace(sp_active=False)
            ),
            patch.object(kimi_k3, "get_is_capture_mode", return_value=False),
            patch.object(kimi_k3, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(kimi_k3, "is_in_prefill_graph_scope", return_value=False),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for rows in (4096, 8191, 8192, 8193, 16383, 16384, 16385):
                x.shape = (rows, 7168)
                self.assertEqual(eligible(model, x), 8192 <= rows <= 16384)
            x.shape = (16384, 7168)
            with envs.SGLANG_OPT_K3_PREFILL_TP_FRONT.override(False):
                self.assertFalse(eligible(model, x))
            for flag in (
                "get_is_capture_mode",
                "is_in_tc_piecewise_cuda_graph",
                "is_in_prefill_graph_scope",
            ):
                with patch.object(kimi_k3, flag, return_value=True):
                    self.assertFalse(eligible(model, x))
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertFalse(eligible(model, x))
            with patch.object(
                kimi_k3, "get_forward", return_value=SimpleNamespace(sp_active=True)
            ):
                self.assertFalse(eligible(model, x))
            for key, value in (
                ("dtype", torch.float16),
                ("shape", (8192, 3584)),
                ("is_cuda", False),
            ):
                with patch.object(x, key, value):
                    self.assertFalse(eligible(model, x))
            model._prefill_tp_front_supported = False
            self.assertFalse(eligible(model, x))


class TestKimiK3PrefillTpTail(CustomTestCase):
    def test_shard_order_rounding_and_output_ownership(self):
        # One column distinguishes BF16(BF16(256 + 1) - 256) from a
        # reassociated sum. The other distinguishes every token and shard.
        ids = torch.arange(16, dtype=torch.float32).bfloat16()
        latent = torch.stack((torch.full_like(ids, 128), ids), dim=1)
        shared = torch.stack((torch.ones_like(ids), 4 * ids), dim=1)
        prefix = torch.stack((torch.full_like(ids, -256), 8 * ids), dim=1)
        expected = (2 * latent + shared) + prefix
        saved_shared, saved_prefix = shared.clone(), prefix.clone()
        model = SimpleNamespace(
            tp_size=8, layer_idx=1, routed_expert_up_proj=lambda x: (2 * x, None)
        )

        def gather(local, *, output):
            # Simulate peers sending the same shard as this rank. Running
            # every rank below recovers the actual rank-major concatenation.
            output.copy_(local.repeat(8, 1))
            return [output]

        group = SimpleNamespace(rank_in_group=0, all_gatherv=gather)
        outputs = []
        with (
            envs.SGLANG_OPT_K3_PREFILL_TP_TAIL.override(True),
            patch.object(
                kimi_k3, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(kimi_k3, "_PREFILL_TP_TAIL_LOGGED", False),
        ):
            for rank in range(8):
                group.rank_in_group = rank
                outputs.append(
                    kimi_k3.KimiK3MoE._prefill_tp_tail(model, latent, shared, prefix)
                )
        self.assertTrue(torch.equal(shared, saved_shared))
        self.assertTrue(torch.equal(prefix, saved_prefix))
        shared.zero_()
        prefix.zero_()
        for output, shard in zip(outputs, expected.chunk(8)):
            self.assertTrue(torch.equal(output, shard.repeat(8, 1)))

    def test_tail_falls_back_before_collective(self):
        model = SimpleNamespace(tp_size=8)
        tail = kimi_k3.KimiK3MoE._prefill_tp_tail
        latent = torch.empty((16, 2), dtype=torch.bfloat16)
        shared = torch.empty((16, 4), dtype=torch.bfloat16)
        prefix = torch.empty_like(shared)
        with envs.SGLANG_OPT_K3_PREFILL_TP_TAIL.override(False):
            self.assertIsNone(tail(model, latent, shared, prefix))
        with envs.SGLANG_OPT_K3_PREFILL_TP_TAIL.override(True):
            self.assertIsNone(tail(model, latent[:-1], shared[:-1], prefix[:-1]))
            self.assertIsNone(tail(model, latent, shared, None))
            self.assertIsNone(tail(model, latent, shared, prefix[:1]))
            self.assertIsNone(tail(model, latent, shared, prefix.float()))
            self.assertIsNone(tail(model, latent, shared, prefix.T.contiguous().T))


class _TrtllmRoutedExperts(torch.nn.Module):
    """Routed experts whose NVFP4 method resolved ``auto`` to TRT-LLM at load."""

    runner_backend = MoeRunnerBackend.FLASHINFER_TRTLLM
    routing_method_type = RoutingMethodType.DeepSeekV3
    should_fuse_routed_scaling_factor_in_topk = True

    def __init__(self, **kwargs):
        super().__init__()


class _Gate(torch.nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.e_score_correction_bias = torch.zeros(config.num_experts)


class TestKimiK3MoeTopKFormat(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(ep_num_redundant_experts=0)
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        self.enterContext(get_model().override(shared_experts=SharedExpertsConfig()))

    def test_auto_resolved_to_trtllm_keeps_precomputed_topk(self):
        """Under auto, a SiTU layer whose experts resolve to TRT-LLM passes precomputed
        top-k: TRT-LLM cannot route from the fused front's row-strided logits."""
        config = SimpleNamespace(
            hidden_size=16,
            moe_intermediate_size=32,
            moe_renormalize=True,
            routed_scaling_factor=2.5,
            num_shared_experts=0,
            routed_expert_hidden_size=None,
            num_experts=8,
            num_experts_per_token=2,
            hidden_act="situ",
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            num_expert_group=1,
            topk_group=1,
            moe_router_activation_func="sigmoid",
        )
        with (
            get_parallel().override(tp_size=1, shared_experts_tp_size=None),
            patch.object(kimi_k3, "MoEGate", _Gate),
            patch.object(
                kimi_k3, "get_moe_impl_class", return_value=_TrtllmRoutedExperts
            ),
        ):
            moe = kimi_k3.KimiK3MoE(
                config,
                quant_config=ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True,
                    group_size=16,
                    exclude_modules=[],
                ),
            )
        self.assertIs(moe.topk.topk_config.output_format, TopKOutputFormat.STANDARD)


if __name__ == "__main__":
    unittest.main()
