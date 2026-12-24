"""Exercise the Ergo prefill GEMM-RS dispatch without allocating model weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.communication import sp_collective_gemm
from sglang.srt.environ import envs
from sglang.srt.layers import linear
from sglang.srt.models import ergo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestErgoGemmRS(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(
            world_size=8, rank_in_group=7, device_group=object()
        )
        with (
            torch.device("meta"),
            patch.object(linear, "_resolve_linear_group", return_value=self.group),
        ):
            self.linear = linear.RowParallelLinear(
                8192,
                8192,
                bias=False,
                params_dtype=torch.bfloat16,
                parallel_group="attn_tp",
                use_dp_attention_reduce=True,
            )

    def shard(self, n=8192, *, enabled=True, deterministic=False, sm103=True):
        with (
            envs.SGLANG_OPT_ERGO_GEMM_RS.override(enabled),
            patch.object(
                ergo,
                "current_arch",
                return_value=Mock(is_sm=lambda m, s: sm103 and (m, s) == (10, 3)),
            ),
            patch.object(
                ergo, "is_deterministic_inference_enabled", return_value=deterministic
            ),
        ):
            return ergo._SeqShard(n, self.group)

    def test_shape_and_policy(self):
        for n in (6144, 8192, 8189):
            self.assertTrue(self.shard(n)._fuse_gemm_rs)
        for n in (2048, 3072, 4096, 6000, 6145):
            self.assertFalse(self.shard(n)._fuse_gemm_rs)
        self.assertFalse(self.shard(enabled=False)._fuse_gemm_rs)
        self.assertFalse(self.shard(sm103=False)._fuse_gemm_rs)
        self.assertFalse(self.shard(deterministic=True)._fuse_gemm_rs)
        self.group.world_size = 4
        self.assertFalse(self.shard()._fuse_gemm_rs)

    def test_padded_rows_and_group(self):
        x = self.linear.weight.new_empty((8189, 1024))
        with patch.object(sp_collective_gemm, "matmul_reduce_scatter") as fused:
            result = self.shard(8189).row_parallel(self.linear, x)
            self.assertIs(result, fused.return_value)
            padded, weight, group = fused.call_args.args
            self.assertEqual(padded.shape, (8192, 1024))
            self.assertIs(weight, self.linear.weight)
            self.assertIs(group, self.group.device_group)

    def test_projection_fallbacks(self):
        shard = self.shard()
        x = self.linear.weight.new_empty((8192, 1024))
        with (
            patch.object(sp_collective_gemm, "matmul_reduce_scatter") as fused,
            patch.object(self.linear, "forward", return_value=(x, None)) as original,
            patch.object(shard, "reduce_scatter") as rs,
        ):
            for key, replacement in (
                ("bias", torch.nn.Parameter(x[0])),
                ("quant_method", object()),
                ("input_is_parallel", False),
                ("tp_group", None),
            ):
                with self.subTest(key=key), patch.object(self.linear, key, replacement):
                    self.assertIs(shard.row_parallel(self.linear, x), rs.return_value)
                    original.assert_called_with(x, skip_all_reduce=True)
            self.assertIs(shard.row_parallel(self.linear, x.float()), rs.return_value)
            self.assertIs(shard.row_parallel(self.linear, x[:, :512]), rs.return_value)
            fused.assert_not_called()


if __name__ == "__main__":
    unittest.main()
