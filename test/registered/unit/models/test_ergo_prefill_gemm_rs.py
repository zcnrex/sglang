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
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestErgoGemmRS(CustomTestCase):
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

    def shard(
        self, n=8192, *, enabled=True, pull=False, deterministic=False, sm103=True
    ):
        with (
            envs.SGLANG_OPT_ERGO_GEMM_RS.override(enabled),
            envs.SGLANG_OPT_ERGO_PULL_RS.override(pull),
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

    def test_cached_dispatch(self):
        with envs.SGLANG_OPT_ERGO_CACHE_RS_DESCRIPTORS.override(True):
            for n in (4096, 4091, 6144, 8192):
                shard = self.shard(n, pull=True)
                self.assertTrue(shard._fuse_gemm_rs)
                x = self.linear.weight.new_empty((n, 1024))
                with patch.object(sp_collective_gemm, "matmul_reduce_scatter") as fused:
                    self.assertIs(
                        shard.row_parallel(self.linear, x), fused.return_value
                    )
                    self.assertTrue(
                        fused.call_args.kwargs["cache_workspace_descriptors"]
                    )
            for n in (3139, 4088, 4097, 5120):
                self.assertFalse(self.shard(n)._fuse_gemm_rs)
            self.assertFalse(self.shard(4096, enabled=False)._fuse_gemm_rs)

    def test_padded_dispatch(self):
        with envs.SGLANG_OPT_ERGO_PADDED_GEMM_RS.override(True):
            with envs.SGLANG_OPT_ERGO_CACHE_RS_DESCRIPTORS.override(False):
                self.assertFalse(self.shard(7901)._fuse_gemm_rs)
            with envs.SGLANG_OPT_ERGO_CACHE_RS_DESCRIPTORS.override(True):
                for n in (4097, 4150, 5120, 6075, 7180, 8117, 8192):
                    shard = self.shard(n, pull=True)
                    self.assertTrue(shard._fuse_gemm_rs)
                    x = self.linear.weight.new_empty((n, 1024))
                    with patch.object(
                        sp_collective_gemm, "matmul_reduce_scatter"
                    ) as fused:
                        shard.row_parallel(self.linear, x)
                        # Only TP padding at this boundary. Tile padding is
                        # internal to the collective, after partitioning.
                        self.assertEqual(
                            fused.call_args.args[0].shape, (shard.rows * 8, 1024)
                        )
                        self.assertTrue(
                            fused.call_args.kwargs["cache_workspace_descriptors"]
                        )
                for n in (4088, 8193):
                    self.assertFalse(self.shard(n)._fuse_gemm_rs)
                for kwargs in (
                    dict(enabled=False),
                    dict(sm103=False),
                    dict(deterministic=True),
                ):
                    self.assertFalse(self.shard(7180, **kwargs)._fuse_gemm_rs)
                self.group.world_size = 4
                self.assertFalse(self.shard(7180)._fuse_gemm_rs)

    def test_pull_policy(self):
        for n in (2048, 3139, 4096):
            shard = self.shard(n, pull=True)
            self.assertTrue(shard._pull_rs)
            self.assertFalse(shard._fuse_gemm_rs)
        for n in (2047, 4097, 6144, 8192):
            self.assertFalse(self.shard(n, pull=True)._pull_rs)
        self.assertTrue(self.shard(6144, pull=True)._fuse_gemm_rs)
        self.assertTrue(self.shard(3139, enabled=False, pull=True)._pull_rs)
        self.assertFalse(self.shard(3139)._pull_rs)
        self.assertFalse(self.shard(3139, pull=True, sm103=False)._pull_rs)
        self.assertFalse(self.shard(3139, pull=True, deterministic=True)._pull_rs)
        self.group.world_size = 4
        self.assertFalse(self.shard(3139, pull=True)._pull_rs)

    def test_pull_non_cuda_fallback(self):
        shard = self.shard(3139, pull=True)
        x = torch.ones((3139, 1024), dtype=torch.bfloat16)

        # A local identity projection lets us inspect each padding row at
        # the ordinary collective boundary, including a pre-padded input.
        def identity(padded, *, skip_all_reduce):
            self.assertTrue(skip_all_reduce)
            return padded, None

        def scatter(out, full):
            out.copy_(full.chunk(8)[7])

        self.group.reduce_scatter_tensor = scatter
        with patch.object(self.linear, "forward", identity):
            for batch in (x, shard.pad(x)):
                actual = shard.row_parallel(self.linear, batch)
                self.assertEqual(actual.shape, (393, 1024))
                self.assertTrue(torch.equal(actual[:388], x[-388:]))
                self.assertEqual(actual[388:].count_nonzero().item(), 0)

    def test_shard_padding_and_output_ownership(self):
        # Simulate a rank-major gather. The final rank has five padded rows.
        # Hidden and auxiliary output must survive subsequent gathers intact.
        def gather(out, local):
            for rank, block in enumerate(out.chunk(self.group.world_size)):
                block.copy_(local + rank)

        self.group.all_gather_into_tensor = gather
        with envs.SGLANG_OPT_ERGO_MULTICAST_GATHER.override(True):
            shard = self.shard(3139)
        x = torch.arange(shard.rows, dtype=torch.bfloat16).view(-1, 1)
        hidden, aux = shard.gather_outputs(x, [x + 1, x + 2])
        borrowed = shard.borrow_layer_input(x)
        expected = torch.cat([x + rank for rank in range(8)])
        torch.testing.assert_close(borrowed, expected, atol=0, rtol=0)
        borrowed.zero_()
        torch.testing.assert_close(hidden, expected[:3139], atol=0, rtol=0)
        expected_aux = torch.cat([x + 1, x + 2], dim=1)
        expected_aux = torch.cat([expected_aux + rank for rank in range(8)])
        torch.testing.assert_close(aux, expected_aux[:3139], atol=0, rtol=0)
        last = shard.shard(hidden)
        torch.testing.assert_close(last[:-5], hidden[-388:], atol=0, rtol=0)
        self.assertEqual(last[-5:].count_nonzero().item(), 0)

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
