"""Per-adapter CPU cache for isolated, single-tenant chat serving only.

Retains prompt text and encodings in memory. Never share across tokenizer
instances, use for salted traffic, or place on a shared tokenizer.
"""

import copy
import inspect
import sys
from collections import OrderedDict
from threading import Lock


class _PieceCache:
    """Memoize only entire text pieces after the tokenizer has rendered them.

    Distinguish user data from structural tokens even for identical strings.
    The budget counts Python text and token storage plus an allowance for
    mapping entries, not allocator overhead or in-flight results.
    """

    def __init__(self, encode, max_bytes: int):
        self.encode = encode
        self.max_bytes = max_bytes
        self.used = 0
        self.entries = OrderedDict()
        self.lock = Lock()

    def __call__(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        if (
            type(text) is not str
            or type(allow_special_tokens) is not bool
            or len(text) < 128
        ):
            return self.encode(text, allow_special_tokens=allow_special_tokens)
        key = (text, allow_special_tokens)
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
        if entry is not None:
            return list(entry[0])

        ids = self.encode(text, allow_special_tokens=allow_special_tokens)
        size = (
            256 + sys.getsizeof(text) + sys.getsizeof(ids) + len(ids) * sys.getsizeof(0)
        )
        if size <= self.max_bytes:
            with self.lock:
                if key not in self.entries:
                    while self.used + size > self.max_bytes:
                        _, (_, old) = self.entries.popitem(last=False)
                        self.used -= old
                    self.entries[key] = tuple(ids), size
                    self.used += size
        return ids


class KimiChatTokenizers:
    """Keep the original tokenizer untouched for other callers and namespaces."""

    def __init__(self, tokenizer, max_bytes: int):
        self.base = self.cached = tokenizer
        if max_bytes <= 0:
            return
        encode = getattr(tokenizer, "_encode_text_piece", None)
        if not callable(encode):
            return
        try:
            # Only opt in to the segment API with explicit control-token mode.
            inspect.signature(encode).bind("", allow_special_tokens=False)
            local = copy.copy(tokenizer)
            # Some wrappers share their state on copy or forward setattr to
            # the original. Never install the cache through such a wrapper.
            state = vars(local)
            if type(state) is not dict or state is vars(tokenizer):
                return
            cache = _PieceCache(encode, max_bytes)
            state["_encode_text_piece"] = cache
            if local._encode_text_piece is not cache:
                return
        except (AttributeError, TypeError, ValueError):
            return
        self.cached = local

    def for_request(self, request):
        if self.base is not self.cached and any(
            getattr(request, key, None) is not None
            for key in (
                "user",
                "cache_salt",
                "extra_key",
                "session_params",
                "lora_path",
            )
        ):
            return self.base
        return self.cached
