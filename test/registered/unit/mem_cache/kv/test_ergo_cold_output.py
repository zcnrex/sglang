"""Static SWA eviction order on the real checkpoint and release paths."""

import unittest
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.token_demand import token_demand
from sglang.test.tree_slots import tree_slots_of
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PAGE = 64
WINDOW = 511
SIZE = 4096


class TestErgoColdOutput(CustomTestCase):
    def build(self, enabled=True, *, backend="python", capacity=SIZE):
        self.capacity = capacity
        setup_allocator_context()
        self.requests = ReqToTokenPool(
            size=1, row_width=capacity, device="cpu", enable_memory_saver=False
        )
        kw = dict(
            size=capacity,
            size_swa=capacity,
            page_size=PAGE,
            dtype=torch.float8_e4m3fn,
            device="cpu",
        )
        pool = SWAKVPool(
            **kw,
            head_num=1,
            head_dim=8,
            swa_dtype=torch.bfloat16,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
        )
        self.alloc = SWATokenToKVPoolAllocator(
            **kw, kvcache=pool, need_sort=False, req_to_token_pool=self.requests
        )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                req_to_token_pool=self.requests,
                token_to_kv_pool_allocator=self.alloc,
                page_size=PAGE,
                sliding_window_size=WINDOW,
                disable=False,
                tree_core_backend=backend,
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=WINDOW
                ),
            )
        )
        self.cache.kv_storage().bind_window_retention(WINDOW, None)
        if enabled:
            self.cache.enable_cold_output_eviction()
        self.assertEqual(self.cache._cold_output_eviction, enabled)
        self.older = array("q", [1] * 512)
        self.prompt = array("q", [2] * 512)
        self.output = array("q", [3] * 256)
        self.finish(self.older, [])

    def finish(self, prompt, output, *, abort=False, priority=None):
        req = Req("test", "", prompt, SamplingParams(), priority=priority)
        req.refresh_fill_ids()
        (row,) = self.requests.alloc([req])
        req.kv.req_pool_idx = row
        req.lock = self.cache.lock(self.cache.root_node_handle())
        length = len(prompt) + len(output)
        ids = self.alloc.full_attn_allocator.alloc(length)
        local = self.alloc.swa_attn_allocator.alloc(length)
        self.alloc.set_full_to_swa_mapping(ids, local)
        self.requests.write((row, slice(0, length)), ids)
        req.extend_end = len(prompt)
        req.kv.set_row_len(len(prompt))
        checkpoint_kv_cache(req, self.cache)
        req.output_ids.extend(output)
        req.kv.set_row_len(length)
        req.finish_outside_step(FINISH_ABORT() if abort else FINISH_LENGTH(len(output)))
        release_kv_cache(req, self.cache, checkpoint=True)
        self.check_accounting()

    def check_accounting(self):
        self.assertEqual(self.cache.full_protected_size(), 0)
        self.assertEqual(self.cache.window_protected_size("swa"), 0)
        self.assertEqual(
            self.alloc.full_available_size() + self.cache.full_evictable_size(),
            self.capacity,
        )
        self.assertEqual(
            self.alloc.swa_available_size() + self.cache.window_evictable_size("swa"),
            self.capacity,
        )

    def evict(self):
        self.cache.evict(EvictParams(window_num_tokens={"swa": PAGE}))
        self.check_accounting()

    def hit(self, tokens):
        result = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))
        ids = self.cache.path_device_indices(result.last_device_node)
        self.assertEqual(len(ids), result.device_prefix_len)
        local = self.alloc.translate_loc_from_full_to_swa(ids[-WINDOW:])
        self.assertTrue(torch.all(local > 0))
        return result.device_prefix_len

    def test_second_chance_only_for_window_shortage(self):
        # Exercise the installed backend when available and the stock fallback
        # otherwise. Never compile the optional extension in a CPU unit test.
        with envs.SGLANG_RUST_BUILD_MODE.override("never"):
            for full_short in (False, True):
                with self.subTest(full_short=full_short):
                    self.build(False, backend="rust", capacity=32768)
                    self.evict()
                    self.assertEqual(self.cache._window_checkpoint_spacing, 0)
                    self.cache.enable_window_second_chance()
                    native = all(
                        callable(getattr(self.cache.tree_core, method, None))
                        for method in ("mark_window_checkpoint", "rank_window_victims")
                    )
                    self.assertEqual(
                        self.cache._window_checkpoint_spacing, 16384 if native else 0
                    )
                    long_prompt = self.older * 32
                    self.finish(long_prompt, [])
                    self.finish(self.prompt, [])
                    demand = token_demand(
                        self.alloc,
                        self.alloc.full_available_size() + PAGE if full_short else PAGE,
                        self.alloc.swa_available_size() + 512,
                    )
                    self.cache.evict_for_alloc(demand)
                    self.check_accounting()
                    kept = native and not full_short
                    self.assertEqual(self.hit(long_prompt), 16384 if kept else 0)
                    self.assertEqual(self.hit(self.prompt), 0 if kept else 512)

    def test_pressure_preserves_prompt(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.build(enabled)
                self.finish(self.prompt, self.output)
                self.evict()
                self.assertEqual(self.hit(self.older), 512 if enabled else 0)
                self.assertEqual(self.hit(self.prompt), 512)
                self.assertEqual(
                    self.hit(self.prompt + self.output), 512 if enabled else 768
                )

    def test_reuse_promotes_output(self):
        self.build()
        self.finish(self.prompt, self.output)
        self.assertEqual(self.hit(self.prompt + self.output), 768)
        self.evict()
        self.assertEqual(self.hit(self.older), 0)
        self.assertEqual(self.hit(self.prompt + self.output), 768)

    def test_skips_existing_output_abort_priority_and_mixed_page(self):
        for case in ("duplicate", "abort", "priority", "mixed"):
            with self.subTest(case=case):
                self.build()
                split = 513 if case == "mixed" else 512
                tokens = self.prompt + self.output
                if case == "duplicate":
                    self.finish(self.prompt, self.output)
                self.finish(
                    tokens[:split],
                    tokens[split:],
                    abort=case == "abort",
                    priority=2 if case == "priority" else None,
                )
                self.evict()
                self.assertEqual(self.hit(self.older), 0)
                self.assertEqual(self.hit(tokens), 768)


if __name__ == "__main__":
    unittest.main()
