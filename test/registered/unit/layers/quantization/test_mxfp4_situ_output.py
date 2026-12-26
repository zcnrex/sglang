import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.layers import zero_copy_context
from sglang.srt.layers.moe.token_dispatcher.standard import (
    GatheredMxfp8Scale,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)


@pytest.fixture
def situ_runner():
    # Initialize quantization first to avoid the compressed_tensors import cycle.
    # isort: off
    from sglang.srt.layers.quantization import mxfp4  # noqa: F401
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
    # isort: on

    return flashinfer_trtllm


def test_situ_tactics_are_local_to_one_forward(situ_runner):
    tactics = situ_runner._situ_tactics
    assert tactics.get() is None
    with situ_runner.reuse_situ_tactics():
        outer = tactics.get()
        outer["shape"] = (128, 3)
        with pytest.raises(RuntimeError, match="nested forward"):
            with situ_runner.reuse_situ_tactics():
                assert tactics.get() == {}
                tactics.get()["shape"] = (64, 2)
                raise RuntimeError("nested forward")
        assert tactics.get() is outer
        assert outer["shape"] == (128, 3)
    assert tactics.get() is None
    with situ_runner.reuse_situ_tactics():
        assert tactics.get() == {}
        assert tactics.get() is not outer


def _situ_inputs(rows):
    info = SimpleNamespace(
        hidden_size=3584,
        global_num_experts=896,
        local_num_experts=448,
        local_expert_offset=448,
        intermediate_size_per_partition=768,
    )
    x = torch.empty(rows, 3584, device="meta", dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, 112, device="meta", dtype=x.dtype)
    output = torch.empty_like(x, dtype=torch.bfloat16)
    ids = torch.empty(rows, 16, device="meta", dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    workspace = torch.empty(1, device="meta", dtype=torch.uint8)
    return info, (ids, weights), x, scale, output, workspace


def test_situ_tactics_reject_unsupported_inputs_before_flashinfer(situ_runner):
    info, (ids, weights), x, scale, output, workspace = _situ_inputs(3073)
    with (
        situ_runner.reuse_situ_tactics(),
        patch.dict(sys.modules, {"flashinfer": None}),
    ):
        cache = situ_runner._situ_tactics.get()
        for n, routing, scales, scratch in (
            (292, (ids[:292], weights[:292]), scale[:292], workspace),
            (3073, (ids, weights), scale, workspace),
            (293, (ids[:293], weights[:293]), scale[:293], None),
            (293, (ids[:293], weights[:293]), None, workspace),
            (293, ids[:293], scale[:293], workspace),
            (293, (ids[:293],), scale[:293], workspace),
            (293, (ids[:293], weights[:292]), scale[:293], workspace),
            (293, (ids[:293].long(), weights[:293]), scale[:293], workspace),
            (293, (ids[:293], weights[:293].bfloat16()), scale[:293], workspace),
        ):
            assert (
                situ_runner._try_run_situ_with_tactic(
                    cache, info, routing, x[:n], scales, output[:n], scratch
                )
                is False
            )
            assert cache == {}


@pytest.mark.parametrize(
    "choice, accepted", [([64, 2], True), (-1, True), (17, False), ([64], False)]
)
def test_situ_tactics_rebind_live_layer_inputs(
    situ_runner, monkeypatch, choice, accepted
):
    # Stub the wheel, keeping both SGLang's runner construction and dispatch.
    fi = Mock(__version__="0.7.8")
    for name in (
        "flashinfer",
        "flashinfer.autotuner",
        "flashinfer.fused_moe",
        "flashinfer.fused_moe.backends.trtllm",
        "flashinfer.fused_moe.shared.inputs",
        "flashinfer.tllm_enums",
    ):
        monkeypatch.setitem(sys.modules, name, fi)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", fi.core)
    monkeypatch.setattr(situ_runner, "trtllm_moe_enable_pdl", lambda n: False)
    fi.core._enabled_trtllm_da_config.return_value = None
    fi.MoeRunnerInputs.side_effect = lambda **kw: SimpleNamespace(to_list=lambda: kw)
    tuner = fi.AutoTuner.get.return_value
    tuner.is_tuning_mode = False
    tuner.choose_one.return_value = (fi.MoERunner.return_value, choice)

    def launch(inputs, *, tactic, **params):
        assert type(tactic) is type(choice) and tactic == choice
        assert inputs["hidden_states"] is x and inputs["hidden_states_scale"] is scale
        assert inputs["topk_ids"] is routes[0] and inputs["expert_weights"] is routes[1]
        assert params["workspace_buffer"] is workspace
        assert params["gemm1_weights_scale"] is info.w13_weight_scale
        assert params["gemm2_weights_scale"] is info.w2_weight_scale
        inputs["output"][0, 0] = params["gemm1_weights"] + params["gemm2_weights"]

    fi.MoERunner.return_value.forward.side_effect = launch
    with situ_runner.reuse_situ_tactics():
        cache = situ_runner._situ_tactics.get()
        for layer in (1, 2):
            info, routes, x, scale, out, workspace = _situ_inputs(293)
            info.w13_weight = torch.tensor(layer)
            info.w2_weight = torch.tensor(2 * layer)
            info.w13_weight_scale = torch.empty_like(workspace)
            info.w2_weight_scale = torch.empty_like(workspace)
            info.gemm1_alpha = info.gemm1_clamp_limit = None
            output = torch.empty_like(out, device="cpu")
            output[0, 0] = -1
            ran = situ_runner._try_run_situ_with_tactic(
                cache, info, routes, x, scale, output, workspace
            )
            assert ran is accepted
            assert output[0, 0].item() == (3 * layer if accepted else -1)
        if accepted:
            assert tuner.choose_one.call_count == 1


def _make_gathered_experts(quant_info, run):
    """Use the real eager expert layer and EP2 dispatcher without loading weights."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import standard
    from sglang.srt.layers.moe.utils import MoeRunnerBackend

    backend = MoeRunnerBackend.FLASHINFER_MXFP4
    config = MoeRunnerConfig(
        activation="situ",
        top_k=16,
        num_experts=896,
        num_local_experts=448,
        num_fused_shared_experts=0,
        runner_backend=backend,
    )
    with (
        get_parallel().override(tp_group=None, moe_ep_size=2, moe_ep_rank=1),
        patch.object(standard, "get_moe_runner_backend", return_value=backend),
        patch.object(
            standard,
            "should_use_flashinfer_cutlass_moe_fp4_allgather",
            return_value=False,
        ),
        patch.object(FusedMoE, "__init__", torch.nn.Module.__init__),
    ):
        experts = FusedMoE()
        experts._use_ascend_fuseep = False
        experts._dwdp_bound = False
        experts.reduce_results = False
        experts.dispatcher = standard.StandardDispatcher(config)
        experts.quant_method = SimpleNamespace(
            apply=lambda layer, dispatch_output: run(
                dispatch_output, quant_info, config
            )
        )
        return experts


@requires_gpu
@pytest.mark.parametrize("gathered", [False, True], ids=["local", "gathered"])
def test_situ_routed_moe_returns_published_output_buffer(gathered):
    # Import mxfp4 before flashinfer_trtllm to avoid the pre-existing
    # compressed_tensors circular import.
    # isort: off
    from sglang.srt.layers.quantization import mxfp4 as mxfp4_module
    from sglang.srt.layers.moe.moe_runner import (
        flashinfer_trtllm as flashinfer_trtllm_module,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmGenMxfp4MoeQuantInfo,
        _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen,
    )
    # isort: on

    tokens, hidden, top_k = (257, 3584, 16) if gathered else (3, 128, 2)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    x_quant = torch.randint(256, (tokens, hidden), dtype=torch.uint8, device="cuda")
    x_scale = torch.randint(
        256, (tokens, hidden // 32), dtype=torch.uint8, device="cuda"
    )
    if gathered:
        x_quant = x_quant.view(torch.float8_e4m3fn)
        x_scale = x_scale.view(torch.float8_e4m3fn)
    packed_topk = torch.zeros(tokens, top_k, dtype=torch.int32, device="cuda")
    topk_output = StandardTopKOutput(
        topk_weights=torch.rand(tokens, top_k, dtype=torch.float32, device="cuda"),
        topk_ids=torch.randint(
            896 if gathered else 1, (tokens, top_k), dtype=torch.int32, device="cuda"
        ),
        router_logits=None,
    )

    dummy = torch.empty(1, dtype=torch.uint8, device="cuda")
    quant_info = FlashInferTrtllmGenMxfp4MoeQuantInfo(
        w13_weight=dummy,
        w2_weight=dummy,
        w13_weight_scale=dummy,
        w2_weight_scale=dummy,
        w13_weight_bias=dummy,
        w2_weight_bias=dummy,
        gemm1_alpha=dummy,
        gemm1_beta=dummy,
        gemm1_clamp_limit=dummy,
        global_num_experts=896 if gathered else 1,
        local_expert_offset=448 if gathered else 0,
        local_num_experts=448 if gathered else 1,
        intermediate_size_per_partition=128,
        hidden_size=hidden,
        flashinfer_mxfp4_moe_precision="default",
    )
    expected = (
        torch.arange(tokens * hidden, dtype=torch.float32, device="cuda")
        .reshape(tokens, hidden)
        .to(torch.bfloat16)
    )
    returned_ptr = None

    def fake_routed_moe(**kwargs):
        nonlocal returned_ptr
        assert kwargs["hidden_states"] is x_quant
        assert kwargs["hidden_states_scale"] is x_scale
        if gathered:
            ids, weights = kwargs["topk_ids"]
            assert ids is topk_output.topk_ids
            assert weights is topk_output.topk_weights
            assert kwargs["local_expert_offset"] == 448
        else:
            assert kwargs["topk_ids"] is packed_topk
        kwargs["output"].copy_(expected)
        ffi_result = kwargs["output"].clone()
        returned_ptr = ffi_result.data_ptr()
        return ffi_result

    flashinfer = ModuleType("flashinfer")
    flashinfer.__path__ = []
    flashinfer.trtllm_fp4_block_scale_moe = None
    fused_moe = ModuleType("flashinfer.fused_moe")
    fused_moe.trtllm_fp4_block_scale_routed_moe = fake_routed_moe
    tllm_enums = ModuleType("flashinfer.tllm_enums")
    tllm_enums.RoutingMethodType = SimpleNamespace(TopK=SimpleNamespace(value=0))
    tllm_enums.ActivationType = SimpleNamespace(Situ=SimpleNamespace(value=0))

    latent = torch.empty_like(x)
    if gathered:
        experts = _make_gathered_experts(
            quant_info, _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen
        )
    with (
        patch.object(
            mxfp4_module,
            "_prepare_flashinfer_mxfp8_activations",
            return_value=(x, packed_topk, x_quant, x_scale),
        ) as prepare,
        patch.dict(
            "sys.modules",
            {
                "flashinfer": flashinfer,
                "flashinfer.fused_moe": fused_moe,
                "flashinfer.tllm_enums": tllm_enums,
            },
        ),
        patch.object(
            flashinfer_trtllm_module, "trtllm_moe_enable_pdl", return_value=False
        ),
        zero_copy_context.set_moe_output(latent),
    ):
        if gathered:
            with get_parallel().override(tp_group=None, moe_ep_size=2, moe_ep_rank=1):
                output = experts(
                    x_quant, topk_output, pre_quant_input=GatheredMxfp8Scale(x_scale)
                )
            prepare.assert_not_called()
        else:
            output = _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen(
                StandardDispatchOutput(x, None, topk_output),
                quant_info,
                MoeRunnerConfig(activation="situ"),
            ).hidden_states
            prepare.assert_called_once_with(x, hidden)

    assert returned_ptr is not None
    assert returned_ptr != latent.data_ptr()
    assert output.data_ptr() == latent.data_ptr()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@requires_gpu
def test_gathered_situ_rejects_invalid_payloads_before_quantization():
    # isort: off
    from sglang.srt.layers.quantization import mxfp4
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _fused_experts_flashinfer_mxfp4_sm100_trtllm_gen as run,
    )
    # isort: on

    opts = dict(device="cuda", dtype=torch.float8_e4m3fn)
    x = torch.empty(9, 3584, **opts)
    scales = torch.empty(9, 112, **opts)
    ids = torch.zeros(9, 16, device="cuda", dtype=torch.int32)
    weights = torch.ones(9, 16, device="cuda", dtype=torch.float32)
    routes = StandardTopKOutput(weights, ids, None)
    valid = StandardDispatchOutput(x, scales, routes)
    info = SimpleNamespace(
        hidden_size=3584,
        flashinfer_mxfp4_moe_precision="default",
        w13_weight=x,
    )
    config = MoeRunnerConfig(activation="situ", top_k=16)
    with patch.object(
        mxfp4, "_prepare_flashinfer_mxfp8_activations", side_effect=AssertionError
    ):
        for bad in (
            valid._replace(hidden_states_scale=None),
            valid._replace(hidden_states_scale=scales.view(torch.uint8)),
            valid._replace(hidden_states_scale=scales[:-1]),
            valid._replace(hidden_states_scale=torch.empty(112, 9, **opts).t()),
            valid._replace(hidden_states_scale=torch.empty_like(scales, device="cpu")),
            valid._replace(hidden_states=torch.empty(3584, 9, **opts).t()),
            valid._replace(hidden_states=x.view(torch.uint8)),
            valid._replace(hidden_states_pre_quant=(x, scales)),
            valid._replace(topk_output=routes._replace(topk_ids=ids.long())),
            valid._replace(
                topk_output=routes._replace(topk_weights=weights.bfloat16())
            ),
            valid._replace(topk_output=routes._replace(topk_ids=ids[:-1])),
            valid._replace(
                topk_output=StandardTopKOutput(weights[:, :8], ids[:, :8], None)
            ),
        ):
            with pytest.raises(ValueError, match="Gathered MXFP8"):
                run(bad, info, config)
        info.flashinfer_mxfp4_moe_precision = "bf16"
        with pytest.raises(ValueError, match="Gathered MXFP8"):
            run(valid, info, config)

    # A scale on other activations must not opt them into the SiTU path.
    info.flashinfer_mxfp4_moe_precision = "default"
    local = valid._replace(hidden_states=torch.empty_like(x, dtype=torch.bfloat16))
    with (
        patch.object(
            mxfp4,
            "_prepare_flashinfer_mxfp8_activations",
            side_effect=RuntimeError("local quant"),
        ) as prepare,
        pytest.raises(RuntimeError, match="local quant"),
    ):
        run(local, info, MoeRunnerConfig(activation="relu2"))
    prepare.assert_called_once_with(local.hidden_states, info.hidden_size)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
