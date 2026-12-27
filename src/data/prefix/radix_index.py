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
        key = seq.get_block_hashes()
        blocks = self._tree.match_prefix(key)
        for i, bid in enumerate(blocks):
            block = pool.blocks[bid]
            if block.hash != key[i] or block.token_ids != seq.block_token_ids(i):
                return blocks[:i]
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                return blocks[:i]
        return blocks

    def publish(
        self, seq: Sequence, num_full_blocks: int, pool: BlockPool, *, start: int = 0
    ) -> None:
        parent = self._tree.continuation(seq.block_table[start - 1]) if start else None
        # A duplicate page or a hit inside a compressed edge needs a root walk.
        offset = start if parent is not None else 0
        key = seq.get_block_hashes(num_full_blocks, start=offset)
        for i in range(start, num_full_blocks):
            block = pool.blocks[seq.block_table[i]]
            if block.hash == -1:
                block.update(key[i - offset], seq.block_token_ids(i))
        self._tree.insert(
            key, seq.block_table[offset:num_full_blocks], pool=pool, parent=parent
        )

    def prepare_release(
        self, seq: Sequence, num_full_blocks: int, pool: BlockPool
    ) -> None:
        # Evicting a concurrent copy can detach this path even while its
        # pages are live. Reattach it if no new publication did so at finish.
        if seq.block_table[num_full_blocks - 1] not in self._tree:
            self._tree.insert(
                seq.get_block_hashes(num_full_blocks),
                seq.block_table[:num_full_blocks],
                pool=pool,
            )

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        # Concurrent prefills can compute duplicate pages. Only the indexed
        # copy can be matched again after its last physical reference is gone.
        return block_id in self._tree

    def invalidate(self, block_id: int, pool: BlockPool) -> None:
        for bid in self._tree.remove_block(block_id):
            if bid != block_id and bid in pool.cached_ids:
                pool.discard_cached(bid)
