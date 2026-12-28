"""DSpark softmax eligibility after splitting requests across verifier ranks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDSparkOrderedSoftmax(CustomTestCase):
    def test_split_layout(self):
        # Splitting on requests preserves complete vocab rows, even when
        # a later rank gets a short or empty suffix. Simulate device metadata
        # only so this test needs neither a GPU nor a full logits allocation.
        mode = FakeTensorMode()
        device = torch.device("cuda:0")
        with torch.device("meta"):
            logits = torch.empty(64, 8, 262144, dtype=torch.bfloat16)
            temperatures = torch.ones(64, dtype=torch.float32)

        def eligible(x, t, gamma=8):
            return dspark_accept._can_use_ordered_softmax(
                FakeTensor(mode, x.flatten(0, 1), device),
                FakeTensor(mode, t, device),
                gamma,
            )

        arch = CudaArch()
        arch.props = SimpleNamespace(major=10, minor=3)
        with (
            patch.object(dspark_accept, "current_arch", return_value=arch),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            for bs in (1, 3, 6, 8, 15, 16, 17, 32, 48, 64):
                chunk = bs if bs < 16 else (bs + 7) // 8
                for start in range(0, bs, chunk):
                    part = slice(start, min(start + chunk, bs))
                    self.assertTrue(eligible(logits[part], temperatures[part]), part)
            self.assertFalse(eligible(logits[:0], temperatures[:0]))
            self.assertFalse(eligible(logits[:17], temperatures[:17]))
            self.assertFalse(eligible(logits[:5], temperatures[:5]))
            # A cropped shard can have exactly the right shape but a different
            # row pitch. A strided temperature vector can index the wrong request.
            t = temperatures[:2]
            padded = torch.empty(2, 8, 262160, device="meta", dtype=torch.bfloat16)
            self.assertFalse(eligible(padded[..., :262144], t))
            self.assertFalse(eligible(logits[:2, :, :131072].contiguous(), t))
            self.assertFalse(eligible(logits[:2], temperatures[:4:2]))
            self.assertFalse(eligible(logits[:2], t.bfloat16()))
            self.assertFalse(eligible(logits[:2].float(), t))
            self.assertFalse(eligible(logits[:2, :4].contiguous(), t, gamma=4))
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertFalse(eligible(logits[:2], t))
            other = CudaArch()
            other.props = SimpleNamespace(major=10, minor=0)
            with patch.object(dspark_accept, "current_arch", return_value=other):
                self.assertFalse(eligible(logits[:2], t))

    def test_cpu_fallback_preserves_temperature_groups(self):
        logits = torch.arange(16 * 37, dtype=torch.bfloat16).reshape(16, 37)[:, ::2]
        temperatures = torch.tensor([0.6, 1.4])
        actual = dspark_accept.SoftmaxTemp.execute(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=8,
            ordered_draft=True,
        )
        expected = torch.cat(
            [
                torch.softmax(block.float() / t, dim=-1)
                for block, t in zip(logits.chunk(2), temperatures, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
