from __future__ import annotations

from typing import TYPE_CHECKING

from .noop_index import NoopPrefixIndex
from .radix_tree import RadixTree

if TYPE_CHECKING:
    from ..block_pool import BlockPool
    from ..sequence import Sequence


class RadixPrefixIndex(NoopPrefixIndex):
    def __init__(self):
        self._tree = RadixTree()

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        if seq.num_full_blocks == 0:
            return []
        # Build keys lazily. A cold miss needs only the first complete page.
        return self._tree.match_prefix(
            seq.block_token_ids(i) for i in range(seq.num_full_blocks)
        )

    def publish(
        self, seq: Sequence, num_full_blocks: int, pool: BlockPool, *, start: int = 0
    ) -> list[int]:
        keys = [seq.block_token_ids(i) for i in range(start, num_full_blocks)]
        pages = seq.block_table[start:num_full_blocks]
        after = seq.block_table[start - 1] if start else None
        shared = self._tree.insert(keys, pages, after=after)
        # Keep a single immutable copy of each page's token IDs.
        for i in range(len(shared), len(pages)):
            pool.blocks[pages[i]].token_ids = keys[i]
        return shared

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        return block_id in self._tree

    def invalidate(self, block_id: int, pool: BlockPool) -> bool:
        return self._tree.remove_leaf(block_id)
