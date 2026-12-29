from __future__ import annotations

from typing import TYPE_CHECKING

from .noop_index import NoopPrefixIndex

if TYPE_CHECKING:
    from ..block_pool import BlockPool
    from ..sequence import Sequence


class HashPrefixIndex(NoopPrefixIndex):
    def __init__(self):
        self._hash_to_block_id: dict[int, int] = {}

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        hashes = seq.get_block_hashes()
        hit = []
        for i, h in enumerate(hashes):
            bid = self._hash_to_block_id.get(h)
            if bid is None:
                break
            block = pool.blocks[bid]
            if block.token_ids != seq.block_token_ids(i):
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                break
            hit.append(bid)

        return hit

    def publish(
        self, seq: Sequence, num_full_blocks: int, pool: BlockPool, *, start: int = 0
    ) -> None:
        # A collision in an earlier chunk also excludes all its descendants.
        if start and pool.blocks[seq.block_table[start - 1]].hash == -1:
            return
        hashes = seq.get_block_hashes(num_full_blocks, start=start)
        for i, h in enumerate(hashes, start):
            bid = seq.block_table[i]
            block = pool.blocks[bid]
            # A complete block is immutable until freed. Re-publishing it must
            # not take the mapping back from a newer copy.
            if block.hash == h:
                continue

            tokens = seq.block_token_ids(i)
            old_bid = self._hash_to_block_id.get(h)
            if old_bid is not None and pool.blocks[old_bid].token_ids != tokens:
                break

            block.update(h, tokens)
            self._hash_to_block_id[h] = bid
            if old_bid is not None and old_bid in pool.cached_ids:
                pool.discard_cached(old_bid)

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        return self._hash_to_block_id.get(pool.blocks[block_id].hash) == block_id

    def invalidate(self, block_id: int, pool: BlockPool) -> bool:
        block = pool.blocks[block_id]
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_id:
            del self._hash_to_block_id[block.hash]
        return True
