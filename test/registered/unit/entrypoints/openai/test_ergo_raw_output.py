"""The raw chat output path must still render native Ergo CONTROL prompts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.entrypoints.openai.serving_ergo import ErgoChatEncodingAdapter
from sglang.srt.environ import envs
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestErgoRawOutput(unittest.TestCase):
    def test_control_only_and_mixed_responses(self):
        pieces = {7 + i: f"<ctrl{i}>" for i in range(5)}
        pieces[12] = "<ctrl100>"
        sp = SimpleNamespace(
            id_to_piece=lambda i: pieces.get(i, str(i)),
            piece_to_id={s: i for i, s in pieces.items()}.__getitem__,
            is_control=pieces.__contains__,
            vocab_size=lambda: 256,
            bos_id=lambda: 2,
            eos_id=lambda: 12,
            pad_id=lambda: 0,
            unk_id=lambda: 1,
            decode=lambda ids: bytes(t for t in ids if t not in (8, 9)).decode(),
        )
        with (
            patch("sentencepiece.SentencePieceProcessor", return_value=sp),
            envs.SGLANG_ERGO_DISABLE_OUTPUT_PARSERS.override(True),
        ):
            tokenizer = ErgoTokenizer("dummy.model")
        mixed = [8, *"é".encode(), 9, 8, 65]
        self.assertEqual(
            tokenizer.batch_decode([[8], mixed, []]),
            ["<ctrl1>", "<ctrl1>é<ctrl2><ctrl1>A", ""],
        )
        self.assertEqual(tokenizer.decode(mixed, skip_special_tokens=True), "éA")
        tokenizer._raw_output = False
        self.assertEqual(tokenizer.decode(mixed), "éA")

    def test_output_selection_preserves_prompt(self):
        protocol = SimpleNamespace(
            open_id=1000, close_id=1001, reasoning_open_id=1002, reasoning_close_id=1003
        )
        tokenizer = SimpleNamespace(
            control_protocol=protocol, encode=lambda s: list(s.encode())
        )
        request = SimpleNamespace(
            continue_final_message=False, _joined_assistant_indices=()
        )
        kwargs = dict(
            messages=[{"role": "user", "content": "hi"}],
            tools=None,
            request=request,
            image_data=[],
        )
        with envs.SGLANG_ERGO_DISABLE_OUTPUT_PARSERS.override(False):
            normal = ErgoChatEncodingAdapter(
                tokenizer=tokenizer,
                reasoning_parser="ergo",
                tool_call_parser="ergo",
                chat_hooks=None,
            )
            self.assertIs(normal.output, normal)
            with self.assertRaisesRegex(ValueError, "requires ergo parsers"):
                ErgoChatEncodingAdapter(
                    tokenizer=tokenizer,
                    reasoning_parser=None,
                    tool_call_parser=None,
                    chat_hooks=None,
                )
        with envs.SGLANG_ERGO_DISABLE_OUTPUT_PARSERS.override(True):
            raw = ErgoChatEncodingAdapter(
                tokenizer=tokenizer,
                reasoning_parser=None,
                tool_call_parser=None,
                chat_hooks=None,
            )
            self.assertIsNone(raw.output)
            for thinking in (True, False):
                ids = raw.encode_messages(thinking=thinking, **kwargs)
                self.assertEqual(
                    ids, normal.encode_messages(thinking=thinking, **kwargs)
                )
                self.assertEqual(ids[-1], 1002 if thinking else 1003)
                self.assertFalse(request.skip_special_tokens)
            request.model_fields_set = {"skip_special_tokens"}
            request.skip_special_tokens = True
            raw.encode_messages(thinking=True, **kwargs)
            self.assertTrue(request.skip_special_tokens)
            with self.assertRaisesRegex(ValueError, "requires ergo parsers"):
                ErgoChatEncodingAdapter(
                    tokenizer=tokenizer,
                    reasoning_parser="ergo",
                    tool_call_parser=None,
                    chat_hooks=None,
                )


if __name__ == "__main__":
    unittest.main()
