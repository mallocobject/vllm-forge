from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Sequence:
    token_ids: list[int]
    block_size: int
    seq_id: int = 0
    block_table: list[int] = field(default_factory=list)

    num_cached_tokens: int = 0
    num_computed_tokens: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_blocks(self) -> int:
        n = self.num_tokens
        if n == 0:
            return 0
        return (n + self.block_size - 1) // self.block_size

    # num_full_blockd <= num_blocks
    @property
    def num_full_blocks(self) -> int:
        return self.num_tokens // self.block_size

    def block_token_ids(self, block_id: int) -> list[int]:
        begin = block_id * self.block_size
        return self.token_ids[begin : begin + self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
