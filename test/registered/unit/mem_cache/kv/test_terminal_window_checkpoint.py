"""Ownership of private prefill rows when rebuilding a two-window branch."""

import unittest
from array import array

import torch
from test_declared_parts import _build, _radix_cache, _window_draft

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestTerminalWindowCheckpoint(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.storage, _, _ = _build(window=4, fused_draft=_window_draft(16))
        self.cache = _radix_cache(self.storage, window=4)
        self.alloc = self.storage.allocator

    def match(self, tokens):
        return self.cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))

    def start(self, tokens):
        req = Req("test", "", tokens, SamplingParams())
        req.refresh_fill_ids()
        (row,) = self.storage.requests.alloc([req])
        req.kv.req_pool_idx = row
        hit = self.match(tokens)
        self.assertEqual(hit.device_prefix_len, 0)
        req.lock = self.cache.lock(hit.last_device_node)
        req.last_node = hit.last_device_node
        req.swa_branching_seqlen = hit.swa_branching_seqlen
        return req

    def advance(self, req, end):
        row = req.kv.req_pool_idx
        start = req.prefix_len
        self.storage.requests.write(
            (row, slice(start, end)), self.alloc.alloc(end - start)
        )
        req.extend_end = end
        req.kv.set_row_len(end)
        if self.cache.can_defer_window_checkpoint(req, terminal_chunk_size=8):
            self.cache.advance_unpublished_req(req)
            req.prefix_len = end
        else:
            checkpoint_kv_cache(req, self.cache)
        self.assertEqual(req.prefix_len, end)
        ids = self.storage.requests.req_to_token[row, :end]
        for name, window in self.cache.window_lengths():
            live = self.alloc.window_allocators[name].ids.translate(ids[-window:])
            self.assertTrue(torch.all(live > 0))

    def abort(self, req):
        req.finish_outside_step(FINISH_ABORT())
        release_kv_cache(req, self.cache, checkpoint=False)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(self.cache.full_protected_size(), 0)
        self.assertEqual(self.alloc.verify_byte_accounting(), [])
        self.assertEqual(
            self.alloc.full_attn_allocator.allocated_count(),
            self.cache.full_evictable_size(),
        )
        for name, _ in self.cache.window_lengths():
            self.assertEqual(
                self.alloc.window_allocators[name].allocated_count(),
                self.cache.window_evictable_size(name),
            )

    def test_abort_before_and_after_branch_crossing(self):
        # With no earlier forks, the checkpoint before the terminal chunk
        # should cover a shallow rollback without pinning every chunk.
        prompt = array("q", range(64))
        req = self.start(prompt)
        for end in range(8, 57, 8):
            self.advance(req, end)
            self.assertEqual(req.kv.cache_protected_len, 56 if end == 56 else 0)
        self.advance(req, 64)
        release_kv_cache(req, self.cache, checkpoint=False)
        self.assertEqual(self.match(prompt[:56]).device_prefix_len, 56)

        # An unseen fork needs an earlier history. Abort during its rebuild.
        fork = prompt[:28] + array("q", range(100, 136))
        req = self.start(fork)
        self.assertEqual(req.swa_branching_seqlen, 28)
        for end in (8, 16, 24):
            self.advance(req, end)
            self.assertEqual(req.kv.cache_protected_len, 0)
        self.abort(req)
        self.assertEqual(self.cache.full_evictable_size(), 64)

        # The next chunk overshoots the fork by one page. Only the tree's
        # 28 rows survive an abort, including both windows behind the fork.
        req = self.start(fork)
        for end in (8, 16, 24, 32, 40):
            self.advance(req, end)
        self.assertIsNone(req.swa_branching_seqlen)
        self.assertEqual(req.kv.cache_protected_len, 28)
        self.abort(req)
        self.assertEqual(self.cache.full_evictable_size(), 64)
        self.assertEqual(self.match(prompt).device_prefix_len, 64)
        hit = self.match(fork)
        self.assertEqual(hit.full_kv_hit_length, 28)
        self.assertEqual(hit.device_prefix_len, 28)
        ids = self.cache.path_device_indices(hit.last_device_node)
        for name, window in self.cache.window_lengths():
            live = self.alloc.window_allocators[name].ids.translate(ids[-window:])
            self.assertTrue(torch.all(live > 0))


if __name__ == "__main__":
    unittest.main()
