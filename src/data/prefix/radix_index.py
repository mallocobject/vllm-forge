from __future__ import annotations

from typing import TYPE_CHECKING

from .radix_tree import RadixTree, RadixNode
from .noop_index import NoopPrefixIndex

if TYPE_CHECKING:
    from ..block_pool import BlockPool
    from ..sequence import Sequence


class RadixPrefixIndex(NoopPrefixIndex):
    def __init__(self):
        self._tree = RadixTree()
        self._seq_node: dict[int, RadixNode] = {}

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        n_full = seq.num_full_blocks
        if n_full <= 0:
            return []
        key = seq.get_block_hashes()
        cached_ids, _ = self._tree.match_prefix(key)
        hit = []
        for i, bid in enumerate(cached_ids):
            if bid < 0 or i >= n_full:
                break
            toks = seq.block_token_ids(i)
            block = pool.blocks[bid]
            if block.hash != key[i] or block.token_ids != toks:
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids:
                break
            hit.append(bid)
        return hit

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        key = seq.get_block_hashes(num_full_blocks)
        for i, h in enumerate(key):
            bid = seq.block_table[i]
            pool.blocks[bid].update(h, seq.block_token_ids(i))

        value = seq.block_table[:num_full_blocks]
        last = self._tree.insert(key, value)
        old = self._seq_node.pop(seq.seq_id, None)
        if old is not None:
            self._tree.dec_ref(old)

        self._tree.inc_ref(last)
        self._seq_node[seq.seq_id] = last

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        return pool.blocks[block_id].hash != -1

    def invalidate(self, block_id: int, pool: BlockPool):
        for bid in self._tree.remove_block(block_id):
            if bid != block_id and bid in pool.cached_ids:
                pool.discard_cached(bid)

    def pin_match(self, seq: Sequence, num_blocks: int):
        if num_blocks <= 0:
            return
        key = seq.get_block_hashes(num_blocks)
        _, node = self._tree.match_prefix(key)
        self._tree.inc_ref(node)
        self._seq_node[seq.seq_id] = node

    def release_seq(self, seq_id: int):
        node = self._seq_node.pop(seq_id, None)
        if node is not None:
            self._tree.dec_ref(node)
