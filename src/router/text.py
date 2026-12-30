"""Text processing shared by the standalone engine and the CPU router."""

from __future__ import annotations

try:
    from tokenizers.decoders import DecodeStream
except ImportError:  # Older tokenizers and Python-only models use decode().
    DecodeStream = None


def load_tokenizer(model: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class Detokenizer:
    """Per-stream state. Delay incomplete byte sequences until they form text."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.backend = getattr(tokenizer, "backend_tokenizer", None)
        self.stream = (
            DecodeStream(skip_special_tokens=False)
            if DecodeStream is not None and self.backend is not None
            else None
        )
        self.ids: list[int] = []
        self.emitted = 0

    def push(self, token: int, *, final: bool) -> str:
        self.ids.append(token)
        if self.stream is not None:
            piece = self.stream.step(self.backend, token) or ""
            if piece or not final:
                self.emitted += len(piece)
                return piece
        # Flush incomplete bytes on the last token, matching a batch decode.
        text = self.tokenizer.decode(self.ids)
        if not final:
            text = text.rstrip("\ufffd")
        piece = text[self.emitted :]
        self.emitted = len(text)
        return piece
