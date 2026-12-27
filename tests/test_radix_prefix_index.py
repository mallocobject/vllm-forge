import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.data import KVManager, Sequence


class RadixPrefixIndexTest(unittest.TestCase):
    def setUp(self):
        attn = SimpleNamespace(num_key_value_heads=1, head_dim=4)
        layer = SimpleNamespace(self_attn=attn)
        self.kv = KVManager(
            SimpleNamespace(model=SimpleNamespace(layers=[layer])),
            num_blocks=8,
            block_size=2,
            prefix_backend="radix",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.pool = self.kv.pool

    def allocate(self, tokens):
        seq = Sequence.from_prompt(tokens, block_size=2, chained_hashes=False)
        self.kv.allocate(seq)
        return seq

    def finish(self, seq):
        seq.num_cached_tokens = seq.num_tokens
        self.kv.finish(seq)

    def test_short_prompt_skips_hashes_and_tree_lookup(self):
        seq = Sequence.from_prompt([1], block_size=2, chained_hashes=False)
        index = self.kv.index
        with patch.object(seq, "get_block_hashes") as hashes, patch.object(
            index._tree, "match_prefix"
        ) as lookup:
            self.assertEqual(index.match(seq, self.pool), [])
            hashes.assert_not_called()
            lookup.assert_not_called()

    def test_concurrent_prefills_cache_only_reachable_pages(self):
        first = self.allocate([1, 2, 3, 4])
        second = self.allocate(first.token_ids)
        indexed, duplicate = first.block_table.copy(), second.block_table.copy()
        self.finish(first)
        self.finish(second)
        self.assertEqual(self.pool.cached_ids, set(indexed))
        self.assertTrue(set(duplicate).issubset(self.pool.free_ids))
        self.assertEqual(self.allocate(first.token_ids).block_table, indexed)

    def test_branch_eviction_preserves_shared_prefix(self):
        left = self.allocate([1, 2, 3, 4, 5, 6])
        a, b, c = left.block_table
        self.finish(left)
        right = self.allocate([1, 2, 7, 8])
        self.assertEqual(right.num_cached_tokens, 2)
        d = right.block_table[1]
        self.finish(right)
        self.pool._evict_cached(b)
        self.assertEqual(self.pool.cached_ids, {a, d})
        self.assertTrue({b, c}.issubset(self.pool.free_ids))
        self.assertEqual(self.kv.index.match(left, self.pool), [a])
        self.assertEqual(self.kv.index.match(right, self.pool), [a, d])

    def test_extension_uses_only_suffix_even_after_edge_split(self):
        seq = self.allocate([1, 2, 3, 4, 5, 6])
        seq.num_cached_tokens = 4
        self.kv.sync_prefix(seq)
        branch = self.allocate([1, 2, 7, 8])
        self.finish(branch)
        pages = seq.block_table.copy()
        tree = self.kv.index._tree
        with patch.object(tree, "insert", wraps=tree.insert) as insert:
            self.finish(seq)
            self.assertEqual(insert.call_args.args[1], pages[2:])
        self.assertEqual(self.kv.index.match(seq, self.pool), pages)
        self.assertEqual(len(self.kv.index.match(branch, self.pool)), 2)

    def test_duplicate_prefix_can_extend_after_indexed_copy_is_evicted(self):
        first = self.allocate([1, 2])
        second = self.allocate([1, 2, 3, 4])
        original = first.block_table[0]
        self.finish(first)
        second.num_cached_tokens = 2
        self.kv.sync_prefix(second)
        self.pool._evict_cached(original)
        pages = second.block_table.copy()
        self.finish(second)
        self.assertEqual(self.kv.index.match(second, self.pool), pages)

    def test_finish_restores_detached_prefix_without_new_full_block(self):
        first = self.allocate([1, 2])
        second = self.allocate([1, 2, 3, 4, 5])
        original = first.block_table[0]
        self.finish(first)
        second.num_cached_tokens = 4
        self.kv.sync_prefix(second)
        self.pool._evict_cached(original)
        pages = second.block_table[:2]
        self.finish(second)
        self.assertEqual(self.kv.index.match(second, self.pool), pages)
        self.assertEqual(self.pool.cached_ids, set(pages))

    def test_cancel_one_reader_keeps_other_readers_pages_live(self):
        seq = self.allocate([1, 2, 3, 4, 5, 6])
        pages = seq.block_table.copy()
        self.finish(seq)
        reader = self.allocate(seq.token_ids)
        short = self.allocate(seq.token_ids[:2])
        self.kv.deallocate(short, publish=False)
        self.assertEqual(self.pool.used_ids, set(pages))
        self.assertEqual(self.pool.blocks[pages[0]].ref_count, 1)
        self.finish(reader)
        self.assertEqual(self.kv.index.match(seq, self.pool), pages)
