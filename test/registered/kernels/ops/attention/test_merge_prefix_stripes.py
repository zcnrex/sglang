"""Check per-head normalization across four prefix ranges and a causal chunk."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-large")


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class TestMergePrefixStripes(CustomTestCase):
    def test_normalization(self):
        from sglang.kernels.ops.attention.merge_state import merge_prefix_stripes

        gen = torch.Generator(device="cuda").manual_seed(59)
        for n in (1, 37, 8192):
            with self.subTest(tokens=n):
                # Strided inputs exercise FA4 layout conversion. Include ties
                # and a different dominant prefix or chunk for each head.
                values = torch.randn(
                    5, 8, n, 128, device="cuda", dtype=torch.bfloat16, generator=gen
                ).transpose(1, 2)
                logs = torch.randn(5, n, 8, device="cuda", generator=gen)
                logs[:, 0] = 0
                if n > 1:
                    for h in range(8):
                        logs[h % 5, 1, h] = 1000
                lse = logs.transpose(1, 2)
                result = merge_prefix_stripes(values[:4], lse[:4], values[4:], lse[4:])
                expected = (values.float() * logs.softmax(0).unsqueeze(-1)).sum(0)
                self.assertEqual(result.dtype, torch.bfloat16)
                self.assertTrue(result.is_contiguous())
                torch.testing.assert_close(
                    result.float(), expected, atol=2e-6, rtol=0.004
                )


if __name__ == "__main__":
    unittest.main()
