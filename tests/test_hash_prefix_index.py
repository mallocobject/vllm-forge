import unittest
from unittest.mock import patch

import torch

from src.data import KVLayout, KVManager, Sequence


class HashPrefixIndexTest(unittest.TestCase):
    def setUp(self):
        self.kv = KVManager(
            KVLayout(num_layers=1, num_key_value_heads=1, head_dim=4),
            num_blocks=8,
            block_size=2,
            prefix_backend="hash",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.pool = self.kv.pool

    def allocate(self, tokens):
        seq = Sequence.from_prompt(tokens, block_size=2)
        self.kv.allocate(seq)
        return seq

    def test_suffix_becomes_reusable_when_missing_prefix_is_restored(self):
        tokens = list(range(8))
        first = self.allocate(tokens)
        a, b, c, d = first.block_table
        first.num_cached_tokens = len(tokens)
        self.kv.deallocate(first)
        self.pool._evict_cached(b)
        self.assertEqual(self.kv.index.match(first, self.pool), [a])

        prefix = self.allocate(tokens[:4])
        replacement = prefix.block_table[1]
        prefix.num_cached_tokens = 4
        self.kv.deallocate(prefix)
        self.assertEqual(self.kv.index.match(first, self.pool), [a, replacement, c, d])

    def test_recomputed_suffix_replaces_cached_copies(self):
        tokens = list(range(8))
        first = self.allocate(tokens)
        a, b, c, d = first.block_table
        first.num_cached_tokens = len(tokens)
        self.kv.deallocate(first)
        self.pool._evict_cached(b)
        self.assertEqual(self.pool.cached_ids, {a, c, d})

        second = self.allocate(tokens)
        self.assertEqual(second.num_cached_tokens, 2)
        second.num_cached_tokens = len(tokens)
        self.kv.sync_prefix(second)
        self.assertTrue({c, d}.issubset(self.pool.free_ids))
        self.assertFalse(self.pool.cached_ids)
        replacement = second.block_table.copy()
        self.kv.deallocate(second)
        self.assertEqual(self.pool.cached_ids, set(replacement))
        self.assertEqual(self.kv.index.match(second, self.pool), replacement)

    def test_replaced_live_block_is_freed_only_after_last_reference(self):
        # Two requests can allocate separate copies before either publishes.
        changes = self.kv.track_prefix_changes()
        first = self.allocate([1, 2])
        second = self.allocate([1, 2])
        old, new = first.block_table[0], second.block_table[0]
        first.num_cached_tokens = second.num_cached_tokens = 2
        self.kv.sync_prefix(first)
        reader = self.allocate([1, 2])
        self.assertEqual(reader.block_table, [old])

        self.kv.sync_prefix(second)
        key = second.storage_keys()[0]
        self.assertEqual(changes, {key: True})
        changes.clear()
        self.assertEqual(self.pool.blocks[old].ref_count, 2)
        self.assertIn(old, self.pool.used_ids)
        self.assertEqual(self.kv.index.match(reader, self.pool), [new])
        self.kv.deallocate(first)
        self.assertEqual(self.pool.blocks[old].ref_count, 1)
        self.assertIn(old, self.pool.used_ids)
        self.assertEqual(self.kv.index.match(reader, self.pool), [new])
        self.kv.deallocate(second)
        self.kv.deallocate(reader)
        self.assertIn(old, self.pool.free_ids)
        self.assertEqual(self.pool.cached_ids, {new})
        self.assertEqual(self.kv.index.match(reader, self.pool), [new])
        self.assertFalse(changes)
        self.assertTrue(self.pool._evict_cached(new))
        self.assertEqual(changes, {key: False})

    def test_hash_collision_does_not_replace_or_cache_conflicting_block(self):
        with patch("src.data.sequence.compute_block_hash", return_value=123):
            first = self.allocate([1, 2])
            original = first.block_table[0]
            first.num_cached_tokens = 2
            self.kv.deallocate(first)
            other = self.allocate([3, 4])
            self.assertEqual(other.num_cached_tokens, 0)
            other.num_cached_tokens = 2
            self.kv.deallocate(other)
            self.assertEqual(self.pool.cached_ids, {original})
            self.assertEqual(self.kv.index.match(first, self.pool), [original])
            self.assertEqual(self.kv.index.match(other, self.pool), [])
