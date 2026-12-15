from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from .prefix.hash_util import compute_block_hash


@dataclass
class Sequence:
    token_ids: list[int]
    block_size: int
    seq_id: int = 0
    block_table: list[int] = field(default_factory=list)

    num_cached_tokens: int = 0
    num_computed_tokens: int = 0
    _block_hashes: list[int] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_blocks(self) -> int:
        n = self.num_tokens
        if n == 0:
            return 0
        return (n + self.block_size - 1) // self.block_size

    @property
    def num_full_blocks(self) -> int:
        return self.num_tokens // self.block_size

    def block_token_ids(self, block_id: int) -> list[int]:
        begin = block_id * self.block_size
        return self.token_ids[begin : begin + self.block_size]

    def hashed_blocks(self, count: int) -> Iterator[tuple[int, list[int]]]:
        """Yield each full block's chained hash and tokens, reusing hashes on append."""
        if not 0 <= count <= self.num_full_blocks:
            raise ValueError("Can only hash complete blocks")

        hashes = self._block_hashes
        for i in range(count):
            tokens = self.block_token_ids(i)
            if i == len(hashes):
                prefix = hashes[-1] if hashes else -1
                hashes.append(compute_block_hash(tokens, prefix))
            yield hashes[i], tokens

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
