"""CPU checks for token and byte pressure on the chat segment LRU."""

import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai import serving_ergo as ergo
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class SegmentTokenizer:
    def __init__(self, length):
        self.length = length

    def encode(self, text):
        return [ord(text[0])] * self.length


class TestSegmentCache(CustomTestCase):
    def check_lru(self, *, length, capacity):
        tokenizer = SegmentTokenizer(length)

        def encode(index):
            value = ord("a") + index
            ids = ergo._encode_text(tokenizer, chr(value) * 256)
            self.assertEqual(len(ids), length)
            self.assertEqual(ids.count(value), length)
            # Mutating a miss or hit result must not poison subsequent hits.
            ids[0] = -1

        for index in range(capacity):
            encode(index)
        encode(0)
        encode(capacity)
        # The hit on segment zero should protect it and evict segment one.
        cache = ergo._TOKEN_CACHES[tokenizer]
        self.assertEqual(
            [entry[0] - ord("a") for entry in cache.entries.values()],
            [*range(2, capacity), 0, capacity],
        )
        self.assertEqual(cache.tokens, capacity * length)
        encode(0)
        encode(1)
        self.assertEqual(len(cache.entries), capacity)

    def test_token_pressure(self):
        for large, capacity in ((False, 4), (True, 16)):
            with (
                self.subTest(large=large),
                envs.SGLANG_OPT_ERGO_LARGE_TOKEN_CACHE.override(large),
            ):
                self.check_lru(length=1 << 20, capacity=capacity)

    def test_byte_pressure(self):
        # Charge exactly 32 MiB per entry without creating thousands of keys.
        with patch.object(ergo, "_TOKEN_CACHE_ENTRY_OVERHEAD", (32 << 20) - 4):
            for large, capacity in ((False, 2), (True, 3)):
                with (
                    self.subTest(large=large),
                    envs.SGLANG_OPT_ERGO_LARGE_TOKEN_CACHE.override(large),
                ):
                    self.check_lru(length=1, capacity=capacity)


if __name__ == "__main__":
    unittest.main()
