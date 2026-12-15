from __future__ import annotations

from dataclasses import dataclass, field

from .prefix.hash_util import compute_block_hash


@dataclass
class Sequence:
    token_ids: list[int]
    block_size: int
    seq_id: int = 0
    chained_hashes: bool = field(default=False, kw_only=True)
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

    def get_block_hashes(self, count: int | None = None) -> list[int]:
        """Return cached keys for complete blocks. Treat the returned list as read-only.

        Radix paths encode the prefix. Flat index keys include it in the hash.
        """
        if count is None:
            count = self.num_full_blocks
        if not 0 <= count <= self.num_full_blocks:
            raise ValueError("Can only hash complete blocks")

        hashes = self._block_hashes
        for i in range(len(hashes), count):
            prefix = hashes[-1] if self.chained_hashes and hashes else -1
            hashes.append(compute_block_hash(self.block_token_ids(i), prefix))
        return hashes if count == len(hashes) else hashes[:count]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
