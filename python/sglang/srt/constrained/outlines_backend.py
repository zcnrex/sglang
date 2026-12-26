# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Constrained decoding with outlines backend."""

import json
import logging
from collections import OrderedDict
from typing import Dict, Optional, Tuple, Union

import interegular
import torch
from outlines.fsm.guide import RegexGuide
from outlines.models.transformers import TransformerTokenizer
from pydantic import BaseModel

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)
from sglang.srt.constrained.json_schema_validation import (
    validate_outlines_json_schema,
)

try:
    from outlines.fsm.json_schema import build_regex_from_schema
except ImportError:
    from outlines_core.fsm.json_schema import build_regex_from_schema


logger = logging.getLogger(__name__)


_DEFAULT_BITMAP_CACHE_BYTES = 64 * 1024 * 1024


class _GuideKey:
    """Unique identity token shared across copies of one compiled guide."""


class _DeviceBitmapCache:
    """Globally byte-bounded LRU cache of per-state boolean vocab masks on device."""

    def __init__(self, max_bytes: int = _DEFAULT_BITMAP_CACHE_BYTES) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self._entries: OrderedDict[Tuple[object, torch.device, int], torch.Tensor] = (
            OrderedDict()
        )

    def get(
        self, guide_key: object, device: torch.device, state: int
    ) -> Optional[torch.Tensor]:
        key = (guide_key, device, state)
        row = self._entries.get(key)
        if row is not None:
            self._entries.move_to_end(key)
        return row

    def put(
        self, guide_key: object, device: torch.device, state: int, row: torch.Tensor
    ) -> None:
        nbytes = row.nbytes
        if nbytes > self.max_bytes:
            return
        key = (guide_key, device, state)
        old = self._entries.pop(key, None)
        if old is not None:
            self.used_bytes -= old.nbytes
        while self._entries and self.used_bytes + nbytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self.used_bytes -= evicted.nbytes
        self._entries[key] = row
        self.used_bytes += nbytes


_SHARED_BITMAP_CACHE = _DeviceBitmapCache()


class OutlinesGrammar(BaseGrammarObject):
    copy_is_independent = True

    def __init__(
        self,
        guide: RegexGuide,
        bitmap_cache: Optional[_DeviceBitmapCache] = None,
        guide_key: Optional[object] = None,
    ) -> None:
        super().__init__()
        self.guide = guide
        self.state = 0
        self._bitmap_cache = (
            bitmap_cache if bitmap_cache is not None else _SHARED_BITMAP_CACHE
        )
        self._guide_key = guide_key if guide_key is not None else _GuideKey()

    def accept_token(self, token: int):
        self.state = self.guide.get_next_state(self.state, token)

    def try_accept_tokens(self, tokens: list[int]) -> bool:
        state = self.state
        for token in tokens:
            # RegexGuide reports a rejected token as the dead state -1, not an error.
            state = self.guide.get_next_state(state, token)
            if state == -1:
                return False
        self.state = state
        return True

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return torch.zeros(batch_size, vocab_size, dtype=torch.bool, device=device)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        device = vocab_mask.device
        cached = self._bitmap_cache.get(self._guide_key, device, self.state)
        row = vocab_mask[idx]
        if cached is not None and cached.shape == row.shape:
            row.copy_(cached)
            return
        tokens = torch.tensor(
            self.guide.get_next_instruction(self.state).tokens, dtype=torch.int64
        ).to(device, non_blocking=True)
        row.fill_(True)
        row.scatter_(0, tokens, False)
        if row.nbytes <= self._bitmap_cache.max_bytes:
            self._bitmap_cache.put(self._guide_key, device, self.state, row.clone())

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor):
        logits.masked_fill_(vocab_mask, float("-inf"))

    def copy(self):
        return OutlinesGrammar(
            self.guide,
            bitmap_cache=self._bitmap_cache,
            guide_key=self._guide_key,
        )


class OutlinesGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        tokenizer,
        whitespace_pattern: str | None,
        cache_limit_bytes: int | None = None,
    ):
        super().__init__(cache_limit_bytes=cache_limit_bytes)

        try:
            self.outlines_tokenizer = TransformerTokenizer(tokenizer)
        except AttributeError:
            # FIXME: tmp fix for chatglm2 & chatglm3 (pad_token_id=0)
            origin_pad_token_id = tokenizer.pad_token_id

            def fset(self, value):
                self._value = value

            type(tokenizer).pad_token_id = property(
                fget=type(tokenizer).pad_token_id.fget, fset=fset
            )
            self.outlines_tokenizer = TransformerTokenizer(tokenizer)
            self.outlines_tokenizer.tokenizer.pad_token_id = origin_pad_token_id
            self.outlines_tokenizer.pad_token_id = origin_pad_token_id
            self.outlines_tokenizer.pad_token = (
                self.outlines_tokenizer.tokenizer.pad_token
            )
            self.outlines_tokenizer.vocabulary = (
                self.outlines_tokenizer.tokenizer.get_vocab()
            )
        self.whitespace_pattern = whitespace_pattern

    @staticmethod
    def set_token_filter(
        vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        # True masks a token out in this backend's boolean mask.
        row = vocab_mask[batch_idx]
        if reset_vocab_mask:
            row.fill_(is_allowed)
        row[token_ids] = not is_allowed

    def _compile_regex(self, regex: str) -> BaseGrammarObject:
        try:
            if hasattr(RegexGuide, "from_regex"):
                # outlines >= 0.1.1
                guide = RegexGuide.from_regex(regex, self.outlines_tokenizer)
            else:
                # outlines <= 0.0.46
                guide = RegexGuide(regex, self.outlines_tokenizer)
        except interegular.patterns.InvalidSyntax as e:
            logger.error(f"Hit invalid regex schema: {regex=}, {e=}")
            return InvalidGrammarObject(str(e))

        return OutlinesGrammar(guide)

    def dispatch_ebnf(self, key_string: str):
        return super().dispatch_ebnf(key_string)

    def dispatch_structural_tag(self, key_string: str):
        return super().dispatch_structural_tag(key_string)

    def dispatch_json(self, key_string: str):
        try:
            validate_outlines_json_schema(json.loads(key_string))
            regex = build_regex_from_object(
                key_string,
                whitespace_pattern=self.whitespace_pattern,
            )
        except (
            NotImplementedError,
            json.decoder.JSONDecodeError,
            ValueError,
        ) as e:
            logger.error(f"Hit invalid json_schema: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._compile_regex(regex)

    def dispatch_regex(self, key_string: str):
        return self._compile_regex(key_string)


def build_regex_from_object(
    object: Union[str, BaseModel, Dict], whitespace_pattern: Optional[str] = None
):
    if isinstance(object, type(BaseModel)):
        schema = json.dumps(object.model_json_schema())
    elif isinstance(object, Dict):
        schema = json.dumps(object)
    else:
        schema = object
    return build_regex_from_schema(schema, whitespace_pattern)
