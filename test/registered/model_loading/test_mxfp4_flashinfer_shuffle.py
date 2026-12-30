"""FlashInfer MXFP4 packing must preserve each expert's gate/up pairs and scales."""

import unittest

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import mxfp4
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _checkpoint(intermediate):
    layer = torch.nn.Module()
    layer.num_local_experts = 3
    gen = torch.Generator(device="cuda").manual_seed(67)
    hidden = 512
    for name, rows, cols in (
        ("w13_weight", 2 * intermediate, hidden),
        ("w2_weight", hidden, intermediate),
    ):
        for suffix, divisor in (("", 2), ("_scale", 32)):
            packed = torch.randint(
                256,
                (layer.num_local_experts, rows, cols // divisor),
                device="cuda",
                dtype=torch.uint8,
                generator=gen,
            )
            layer.register_parameter(name + suffix, torch.nn.Parameter(packed, False))
        bias = torch.randn(
            layer.num_local_experts,
            rows,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        layer.register_parameter(name + "_bias", torch.nn.Parameter(bias, False))
    return layer


def _per_expert(name, tensor):
    """Apply the two transformations separately, with a fresh tile origin per expert."""
    scale = name.endswith("_scale")
    bias = name.endswith("_bias")
    result = []
    for expert in tensor:
        if bias:
            expert = expert.float().unsqueeze(1)
        if name.startswith("w13"):
            gate, up = expert.chunk(2)
            expert = torch.stack((up, gate), dim=1).flatten(0, 1)
        indices = mxfp4._get_flashinfer_mxfp4_device_permute_indices(
            expert, 128, num_elts_per_sf=16 if scale else None
        )
        rows = expert.index_select(0, indices)
        if scale:
            rows = mxfp4.nvfp4_block_scale_interleave(rows).view_as(expert)
            rows = rows.view(torch.float8_e4m3fn)
        result.append(rows.squeeze(1) if bias else rows)
    return torch.stack(result)


class TestMxfp4FlashinferShuffle(CustomTestCase):
    def test_expert_boundaries(self):
        config = MoeRunnerConfig(activation="situ", gate_up_interleaved=False)
        for intermediate in (384, 768):
            with self.subTest(intermediate=intermediate):
                layer = _checkpoint(intermediate)
                self.assertTrue(
                    mxfp4._can_batch_flashinfer_mxfp4_shuffle(layer, config)
                )
                expected = {
                    name: _per_expert(name, param)
                    for name, param in layer.named_parameters()
                }
                mxfp4._batch_shuffle_flashinfer_mxfp4_weights(layer)
                for name, ref in expected.items():
                    actual = layer.get_parameter(name)
                    self.assertEqual(actual.dtype, ref.dtype, name)
                    self.assertEqual(actual.stride(), ref.stride(), name)
                    self.assertTrue(
                        torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)),
                        name,
                    )

    def test_incompatible_layouts(self):
        config = MoeRunnerConfig(activation="situ", gate_up_interleaved=False)
        # Six scale columns per W2 row require padding to a whole four-column tile.
        self.assertFalse(
            mxfp4._can_batch_flashinfer_mxfp4_shuffle(_checkpoint(192), config)
        )
        interleaved = MoeRunnerConfig(activation="situ", gate_up_interleaved=True)
        self.assertFalse(
            mxfp4._can_batch_flashinfer_mxfp4_shuffle(_checkpoint(384), interleaved)
        )


if __name__ == "__main__":
    unittest.main()
