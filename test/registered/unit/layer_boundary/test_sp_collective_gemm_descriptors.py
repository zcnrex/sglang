"""Check descriptor ownership without CUDA or collective initialization."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import sp_collective_gemm as gemm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _workspace(rows):
    flags = torch.zeros((2, 4), dtype=torch.int32)
    return SimpleNamespace(
        storage=torch.empty((rows, 8)),
        multicast=torch.empty((rows, 8)),
        flags=flags[0],
        flag_multicast=flags[1],
        peer_flags=tuple(flags.unbind()),
        rs_descriptors={},
    )


class TestWorkspaceDescriptors(CustomTestCase):
    def test_binding_lifetime_and_isolation(self):
        """Borrowed views survive reuse but cannot outlive their generation."""
        first = _workspace(16)
        stream = SimpleNamespace(device=torch.device("cpu"), cuda_stream=1)
        side = SimpleNamespace(device=stream.device, cuda_stream=2)
        # Model a foreign descriptor that borrows its source tensor. Holding
        # the cache entry must suffice even if the descriptor owns no memory.
        with patch.object(gemm, "_tensor", weakref.ref):
            old = gemm._rs_workspace_args(first, 8, stream)
            wide = gemm._rs_workspace_args(first, 16, stream)
            self.assertIsNot(old, gemm._rs_workspace_args(first, 8))
            self.assertIsNot(old, gemm._rs_workspace_args(first, 8, side))
            self.assertIs(old, gemm._rs_workspace_args(first, 8, stream))
            self.assertEqual(old["c"]().shape, (8, 8, 1))
            self.assertEqual(wide["c"]().shape, (16, 8, 1))
            self.assertEqual(old["c"]().data_ptr(), first.storage.data_ptr())
            self.assertEqual(
                old["comm_in_multicast_tensor"]().data_ptr(), first.multicast.data_ptr()
            )
            for desc, peer in zip(
                old["barrier_flag_unicast_per_peer"], first.peer_flags, strict=True
            ):
                self.assertIs(desc(), peer)

            grown = _workspace(32)
            current = gemm._rs_workspace_args(grown, 8, stream)
            self.assertEqual(current["c"]().data_ptr(), grown.storage.data_ptr())
            self.assertIs(current["barrier_flag_unicast"](), grown.flags)
            self.assertIsNot(current["c"](), old["c"]())
            wrong_device = SimpleNamespace(device=torch.device("meta"))
            with self.assertRaisesRegex(ValueError, "device"):
                gemm._rs_workspace_args(grown, 8, wrong_device)

            del first
            gc.collect()
            self.assertIsNone(old["c"]())
            self.assertIsNone(old["comm_in_multicast_tensor"]())
            self.assertIsNotNone(current["c"]())


if __name__ == "__main__":
    unittest.main()
