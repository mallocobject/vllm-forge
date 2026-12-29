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
        with (
            patch.object(seq, "get_block_hashes") as hashes,
            patch.object(index._tree, "match_prefix") as lookup,
        ):
            self.assertEqual(index.match(seq, self.pool), [])
            hashes.assert_not_called()
            lookup.assert_not_called()

    def test_exact_page_keys_and_lazy_miss(self):
        with patch("src.data.sequence.compute_block_hash", side_effect=AssertionError):
            first = self.allocate([1, 2, 3, 4])
            a, b = first.block_table
            self.finish(first)
            branch = self.allocate([1, 2, 3, 5])
            self.assertEqual(branch.block_table[0], a)
            self.assertNotEqual(branch.block_table[1], b)
            self.finish(branch)
            root = self.kv.index._tree.root
            self.assertIs(root.children[(1, 2)].key[0], self.pool.blocks[a].token_ids)
            self.assertEqual(set(root.children[(1, 2)].children), {(3, 4), (3, 5)})
            # Same last page, different history: stop at the first miss.
            miss = Sequence([1, 7, 3, 4], block_size=2)
            with patch.object(
                miss, "block_token_ids", wraps=miss.block_token_ids
            ) as ids:
                self.assertEqual(self.kv.index.match(miss, self.pool), [])
                ids.assert_called_once_with(0)

    def test_live_duplicate_pages_remap_once_and_keep_private_suffix(self):
        first = self.allocate([1, 2, 3, 4, 5, 6])
        other = self.allocate([1, 2, 3, 4, 5, 7, 8])
        a, b, c = first.block_table
        x, y, d, partial = other.block_table
        first.num_cached_tokens = 6
        other.num_cached_tokens = 7
        self.kv.sync_prefix(first)
        self.kv.sync_prefix(other)
        self.kv.sync_prefix(other)
        self.assertEqual(other.block_table, [a, b, d, partial])
        self.assertEqual(other.num_prefix_tokens, 0)
        self.assertEqual(self.pool.used_ids, {a, b, c, d, partial})
        self.assertTrue({x, y}.issubset(self.pool.free_ids))
        self.assertEqual([self.pool.blocks[i].ref_count for i in (a, b)], [2, 2])
        self.assertEqual(self.kv.index.match(other, self.pool), [a, b, d])
        self.finish(first)
        self.assertEqual(self.pool.used_ids, {a, b, d, partial})
        self.finish(other)
        self.assertEqual(self.pool.cached_ids, {a, b, c, d})
        self.assertIn(partial, self.pool.free_ids)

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
        # Put both the fork and an interior page of a compressed edge
        # ahead of the oldest leaf. Neither can be evicted yet.
        self.pool._cached.move_to_end(b, last=False)
        self.pool._cached.move_to_end(a, last=False)
        self.assertFalse(self.pool._evict_cached(b))
        self.assertFalse(self.pool._evict_cached(a))
        self.assertEqual(list(self.pool.cached_ids), [a, b, c, d])
        # Four free pages, then exactly one eviction. B becomes a leaf.
        fresh = self.allocate([9] * 10)
        self.assertEqual(fresh.block_table[-1], c)
        self.assertEqual(list(self.pool.cached_ids), [a, b, d])
        self.assertEqual(self.kv.index.match(left, self.pool), [a, b])
        self.assertEqual(self.allocate([10, 11]).block_table, [b])
        self.assertEqual(self.pool.cached_ids, {a, d})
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

    def test_duplicate_acquires_cached_copy_before_incremental_extension(self):
        first = self.allocate([1, 2])
        second = self.allocate([1, 2, 3, 4])
        original = first.block_table[0]
        self.finish(first)
        second.num_cached_tokens = 2
        self.kv.sync_prefix(second)
        self.assertEqual(second.block_table[0], original)
        self.assertFalse(self.pool._evict_cached(original))
        self.assertEqual(self.pool.blocks[original].ref_count, 1)
        pages = second.block_table.copy()
        self.finish(second)
        self.assertEqual(self.kv.index.match(second, self.pool), pages)

    def test_cancel_short_reader_does_not_invalidate_cached_descendants(self):
        first = self.allocate([1, 2, 3, 4, 5, 6])
        pages = first.block_table.copy()
        self.finish(first)
        short = self.allocate([1, 2, 3, 4, 7])
        self.kv.deallocate(short, publish=False)
        self.assertEqual(self.kv.index.match(first, self.pool), pages)
        self.assertEqual(self.pool.cached_ids, set(pages))

    def test_extend_from_inside_compressed_edge_without_rebuilding_prefix(self):
        first = self.allocate([1, 2, 3, 4, 5, 6])
        left = first.block_table.copy()
        self.finish(first)
        branch = self.allocate([1, 2, 3, 4, 7, 8])
        right = branch.block_table.copy()
        self.assertEqual(right[:2], left[:2])
        with patch.object(
            branch, "block_token_ids", wraps=branch.block_token_ids
        ) as ids:
            self.finish(branch)
            ids.assert_called_once_with(2)
        self.assertEqual(self.kv.index.match(first, self.pool), left)
        self.assertEqual(self.kv.index.match(branch, self.pool), right)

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
