"""The breakable prefill replay vote must fit KDA's captured request tables."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
from sglang.srt.layers.attention.linear import kda_backend as kda
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestKDAPrefillCapacity(CustomTestCase):
    def test_replay_limit_matches_checkpoint_tables(self):
        # State slots include checkpoint copies and scratch. One live sequence
        # consumes one request row regardless of that larger state capacity.
        pool = SimpleNamespace(size=7)
        cache = SimpleNamespace(
            conv=[torch.empty(1, 32, 3, 48)], temporal=torch.empty(1, 32, 1, 16, 16)
        )

        def init_pool(backend, runner):
            backend.device = runner.device
            backend.req_to_token_pool = pool
            backend.state_pool = SimpleNamespace(mamba_cache=cache)

        full = SimpleNamespace(
            req_to_token_pool=pool,
            token_to_kv_pool=None,
            runner_ids=None,
            needs_cpu_seq_lens=True,
            use_captured_forward_metadata_for_breakable_cuda_graph=False,
        )
        triton = LinearAttnKernelBackend.TRITON
        backends = LinearAttnBackends(
            triton, triton, LinearAttnKernelBackend.NV_CUTEDSL
        )
        for configured, limit in ((128, 7), (4, 4)):
            with (
                self.subTest(configured=configured),
                envs.SGLANG_KDA_PREFILL_GRAPH_MAX_SEQS.override(configured),
                patch.object(hybrid.MambaAttnBackendBase, "__init__", init_pool),
                patch.object(hybrid, "check_cuda_graph_backend", return_value=True),
                patch.object(kda, "bound_linear_attn_backends", return_value=backends),
                patch.object(kda, "build_verify_intermediate_state_indices"),
                patch.object(
                    kda,
                    "get_spec",
                    return_value=SimpleNamespace(
                        speculative_eagle_topk=1, speculative_algorithm=None
                    ),
                ),
                patch.object(
                    kda,
                    "get_exec",
                    return_value=SimpleNamespace(
                        mamba=SimpleNamespace(enable_mamba_extra_buffer=True)
                    ),
                ),
            ):
                backend = kda.KDAAttnBackend(
                    SimpleNamespace(device=torch.device("cpu"))
                )
                wrapper = hybrid.HybridLinearAttnBackend(full, backend, [0])
                # Keep the actual allocation and admission checks on CPU. No
                # request lookup or pinned host-to-device upload is needed.
                with (
                    patch.object(
                        backend,
                        "_prefill_graph_cache_indices",
                        return_value=torch.zeros(1, dtype=torch.int32),
                    ),
                    patch.object(backend, "_fill_prefill_graph_metadata"),
                ):
                    meta = backend.init_prefill_graph_metadata(
                        SimpleNamespace(extend_num_tokens=128)
                    )
                self.assertEqual(wrapper.prefill_cuda_graph_max_batch_size, limit)
                self.assertEqual(meta.track_dst.numel(), limit)
                self.assertTrue(meta.can_fit([2] * limit))
                self.assertFalse(meta.can_fit([2] * (limit + 1)))


if __name__ == "__main__":
    unittest.main()
