from __future__ import annotations

from typing import TYPE_CHECKING

from .noop_index import NoopPrefixIndex

from .hash_util import compute_block_hash

if TYPE_CHECKING:
    from ..pool import BlockPool
    from ..sequence import Sequence


class HashPrefixIndex(NoopPrefixIndex):
    def __init__(self):
        self._hash_to_block_id: dict[int, int] = {}

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        h = -1
        hit = []
        for i in range(seq.num_full_blocks):
            toks = seq.block_token_ids(i)
            h = compute_block_hash(toks, h)
            bid = self._hash_to_block_id.get(h)
            if bid is None:
                break
            block = pool.blocks[bid]
            if block.token_ids != toks:
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                break
            hit.append(bid)

        return hit

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        h = -1
        for i in range(num_full_blocks):
            bid = seq.block_table[i]
            toks = seq.block_token_ids(i)
            h = compute_block_hash(toks, h)
            pool.blocks[bid].update(h, toks)

            old_bid = self._hash_to_block_id.get(h)
            if old_bid is None or pool.blocks[old_bid].token_ids == toks:
                self._hash_to_block_id[h] = bid

    def invalidate(self, block_id: int, pool: BlockPool):
        block = pool.blocks[block_id]
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_id:
            del self._hash_to_block_id[block.hash]
