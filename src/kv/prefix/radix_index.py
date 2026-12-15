from __future__ import annotations

from typing import TYPE_CHECKING

from .hash_util import compute_block_hash
from .radix_tree import RadixTree, RadixNode
from .noop_index import NoopPrefixIndex

if TYPE_CHECKING:
    from ..pool import BlockPool
    from ..sequence import Sequence


class RadixPrefixIndex(NoopPrefixIndex):
    def __init__(self):
        self._tree = RadixTree()
        self._seq_node: dict[int, RadixNode] = {}

    def _block_hashes(self, seq: Sequence, n: int) -> list[int]:
        h = -1
        out = []
        for i in range(n):
            h = compute_block_hash(seq.block_token_ids(i), h)
            out.append(h)
        return out

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        n_full = seq.num_full_blocks
        if n_full <= 0:
            return []
        key = self._block_hashes(seq, n_full)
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
        h = -1
        for i in range(num_full_blocks):
            bid = seq.block_table[i]
            toks = seq.block_token_ids(i)
            h = compute_block_hash(toks, h)
            pool.blocks[bid].update(h, toks)

        key = self._block_hashes(seq, num_full_blocks)
        value = list(seq.block_table[:num_full_blocks])
        last = self._tree.insert(key, value)
        old = self._seq_node.pop(seq.seq_id, None)
        if old is not None:
            self._tree.dec_ref(old)

        self._tree.inc_ref(last)
        self._seq_node[seq.seq_id] = last

    def invalidate(self, block_id: int, pool: BlockPool):
        pass

    def pin_match(self, seq: Sequence, num_blocks: int):
        if num_blocks <= 0:
            return
        key = self._block_hashes(seq, num_blocks)
        _, node = self._tree.match_prefix(key)
        self._tree.inc_ref(node)
        self._seq_node[seq.seq_id] = node

    def release_seq(self, seq_id: int):
        node = self._seq_node.pop(seq_id, None)
        if node is not None:
            self._tree.dec_ref(node)
