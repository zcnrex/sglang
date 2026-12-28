import sys
from types import SimpleNamespace

import pytest

from sglang.srt.entrypoints.openai.kimi_piece_cache import KimiChatTokenizers
from sglang.srt.entrypoints.openai.kimi_token_provenance import KimiTokenProvenance
from sglang.srt.function_call.kimik3_format import RESPONSE_OPEN, THINK_CLOSE
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def ledger(pieces):
    tokenizer = SimpleNamespace(
        model=SimpleNamespace(decode_single_token_bytes=pieces.__getitem__)
    )
    result = KimiTokenProvenance(tokenizer)
    result.append(range(len(pieces)))
    return result


def ids(value):
    return value[0]["token_ids"]


def test_one_batch_thinking_and_answer_have_distinct_tokens():
    source = ledger([b"same", THINK_CLOSE.encode(), RESPONSE_OPEN.encode(), b"same"])
    assert ids(source.take("same", text=True, reasoning=True)) == [0]
    assert ids(source.take("same", text=True)) == [3]


def test_utf8_split_and_repeated_token_positions():
    source = ledger([b"\xe4\xb8", b"\xad", b"!", b"!"])
    assert ids(source.take("中", text=True)) == [0, 1]
    assert ids(source.take("!!", text=True)) == [2, 3]


def test_markers_in_argument_value_are_not_stripped():
    source = ledger([RESPONSE_OPEN.encode()])
    assert ids(source.take(RESPONSE_OPEN)) == [0]


def test_replayed_reasoning_uses_its_original_tokens():
    source = ledger([b"first", b" second", b" tail"])
    assert ids(source.take("first", text=True, reasoning=True)) == [0]
    assert ids(source.take(" second", text=True, reasoning=True)) == [1]
    assert ids(source.take("first second tail", text=True, replay_chars=12)) == [
        0,
        1,
        2,
    ]


def test_text_spanning_removed_wrappers():
    source = ledger([b"a", RESPONSE_OPEN.encode(), b"b"])
    assert ids(source.take("ab", text=True)) == [0, 2]


class SegmentTokenizer:
    def __init__(self):
        self.calls = []

    def _encode_text_piece(self, text, allow_special_tokens=True):
        self.calls.append((text, allow_special_tokens))
        return [1 if allow_special_tokens else 2]


def test_chat_cache_separates_control_tokens_and_ordinary_text():
    base = SegmentTokenizer()
    cache = KimiChatTokenizers(base, 4096)
    encode = cache.for_request(SimpleNamespace())._encode_text_piece
    marker = "<|media_pad|>" * 16
    encode(marker, True).clear()
    assert encode(marker, False) == [2]
    assert encode(marker, True) == [1]
    assert base.calls == [(marker, True), (marker, False)]
    for key in ("cache_salt", "user", "extra_key", "session_params", "lora_path"):
        assert cache.for_request(SimpleNamespace(**{key: ""})) is base
    assert base._encode_text_piece(marker) == [1]
    assert len(base.calls) == 3


def test_chat_cache_does_not_install_on_shared_tokenizer_state():
    class SharedCopy(SegmentTokenizer):
        def __copy__(self):
            other = type(self)()
            other.__dict__ = self.__dict__
            return other

    base = SharedCopy()
    cache = KimiChatTokenizers(base, 4096)
    salted = cache.for_request(SimpleNamespace(cache_salt="private"))
    for _ in range(2):
        salted._encode_text_piece("x" * 128)
    assert len(base.calls) == 2


def test_chat_cache_accounts_for_unicode_and_evicts_least_recent():
    base = SegmentTokenizer()
    encode = (
        KimiChatTokenizers(base, 1500).for_request(SimpleNamespace())._encode_text_piece
    )
    a, b, c = (x * 128 for x in "abc")
    large = "𐐷" * 512
    for text in (a, b, a, large, large, c, a, b):
        encode(text)
    assert [x for x, _ in base.calls] == [a, b, large, large, c, b]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
