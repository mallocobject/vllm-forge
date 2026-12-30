import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel

from src.router.text import Detokenizer


class DetokenizerTest(unittest.TestCase):
    @staticmethod
    def tokenizer(vocab, decoder=None):
        backend = Tokenizer(WordLevel(vocab=vocab))
        if decoder is not None:
            backend.decoder = decoder
        return SimpleNamespace(backend_tokenizer=backend, decode=backend.decode)

    def test_preserves_token_boundaries_and_spaces_across_streams(self):
        tokenizer = self.tokenizer({"hello": 0, "there": 1})
        a = Detokenizer(tokenizer)
        b = Detokenizer(tokenizer)
        self.assertEqual(a.push(0, final=False), "hello")
        self.assertEqual(b.push(1, final=True), "there")
        self.assertEqual(a.push(1, final=True), " there")

    def test_split_unicode_bytes_and_incomplete_last_character(self):
        # Qwen's byte-level alphabet maps the three UTF-8 bytes of 你
        # (E4 BD A0) to these three vocabulary symbols.
        tokenizer = self.tokenizer({"ä": 0, "½": 1, "ł": 2}, decoders.ByteLevel())
        for native in (True, False):
            with self.subTest(native=native):
                if native:
                    decoder = Detokenizer(tokenizer)
                else:
                    with patch("src.router.text.DecodeStream", None):
                        decoder = Detokenizer(tokenizer)
                ids = [0, 1, 2, 0]
                pieces = [
                    decoder.push(i, final=n == len(ids) - 1) for n, i in enumerate(ids)
                ]
                self.assertEqual(pieces[:3], ["", "", "你"])
                self.assertEqual(pieces[-1], "\ufffd")
                self.assertEqual("".join(pieces), tokenizer.decode(ids))

    def test_complete_fallback_byte_sequence_is_emitted_once(self):
        tokenizer = self.tokenizer(
            {"<0xE4>": 0, "<0xBD>": 1, "<0xA0>": 2}, decoders.ByteFallback()
        )
        decoder = Detokenizer(tokenizer)
        self.assertEqual(
            [decoder.push(i, final=i == 2) for i in range(3)], ["", "", "你"]
        )
