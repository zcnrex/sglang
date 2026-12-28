"""Verify graph selection must tolerate a pending, uncommitted result."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.trtllm_mha_backend import SortedVerifyGraphVariants
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dspark_components.dspark_verify import (
    _verify_kv_longest_first,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestVerifyKVOrder(CustomTestCase):
    def test_order_survives_pending_commits(self):
        # Compare with every possible pending acceptance, including no pending
        # result for a newly admitted request. Never permute the supplied rows.
        for width in (1, 3, 5):
            commits = list(itertools.product(range(width + 1), repeat=3))
            for delta, gap in itertools.product(range(-1, width + 2), repeat=2):
                lengths = (32 + delta, 32, 32 - gap)
                rows = [SimpleNamespace(seqlen=n) for n in lengths]
                safe = all(
                    lengths[0] + a >= lengths[1] + b >= lengths[2] + c
                    for a, b, c in commits
                )
                self.assertEqual(_verify_kv_longest_first(rows, 3, width), safe)
                self.assertEqual(tuple(r.seqlen for r in rows), lengths)

    def test_unreliable_lengths_fall_back(self):
        rows = [SimpleNamespace(seqlen=64), SimpleNamespace(seqlen=32)]
        self.assertFalse(_verify_kv_longest_first(rows, 3, 4))
        for field in (
            "input_embeds",
            "multimodal_inputs",
            "to_finish",
            "eviction_request",
        ):
            with self.subTest(field=field):
                rows[1] = SimpleNamespace(seqlen=32, **{field: object()})
                self.assertFalse(_verify_kv_longest_first(rows, 2, 4))

    def test_padded_or_compact_batch_keeps_default_graph(self):
        variants = SortedVerifyGraphVariants()
        n, width = variants.batch_size, variants.width
        tokens = torch.zeros(n * width, dtype=torch.long)
        spec = DFlashVerifyInput(
            draft_token=tokens, positions=tokens, draft_token_num=width
        )
        frame = SimpleNamespace(
            batch_size=n, forward_mode=ForwardMode.TARGET_VERIFY, spec_info=spec
        )
        default = variants.select(frame)
        rows = [SimpleNamespace(seqlen=i * width) for i in range(n, 0, -1)]
        spec.kv_longest_first = _verify_kv_longest_first(rows, n, width)
        selected = variants.select(frame)
        self.assertNotEqual(default, selected)
        self.assertEqual({default, selected}, set(variants.capture_labels))
        frame.batch_size -= 1
        self.assertEqual(variants.select(frame), default)
        frame.batch_size = n
        spec.ragged_verify_layout = object()
        self.assertEqual(variants.select(frame), default)
        spec.ragged_verify_layout = None
        spec.draft_token_num -= 1
        self.assertEqual(variants.select(frame), default)


if __name__ == "__main__":
    unittest.main()
