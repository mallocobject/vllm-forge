import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.data import KVManager, Sequence
from src.data.prefix.hash_util import compute_block_hash


class PrefixCacheTest(unittest.TestCase):
    def setUp(self):
        attn = SimpleNamespace(num_key_value_heads=1, head_dim=4)
        layer = SimpleNamespace(self_attn=attn)
        self.kv = KVManager(
            SimpleNamespace(model=SimpleNamespace(layers=[layer])),
            num_blocks=4,
            block_size=2,
            prefix_backend="radix",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.pool = self.kv.pool

    def allocate(self, tokens):
        seq = Sequence.from_prompt(
            tokens, block_size=2, chained_hashes=self.kv.prefix_backend == "hash"
        )
        self.kv.allocate(seq)
        return seq

    def finish(self, seq):
        seq.num_cached_tokens = seq.num_tokens
        self.kv.finish(seq)

    def test_evict_tail_then_reuse_shared_prefix(self):
        for backend in ("radix", "hash"):
            with self.subTest(backend=backend):
                self.kv.reset(backend)
                first = self.allocate(list(range(8)))
                pages = first.block_table.copy()
                self.finish(first)
                self.assertEqual(list(self.pool.cached_ids), pages[::-1])
                other = self.allocate([10, 11])
                self.assertEqual(other.block_table, pages[-1:])
                self.assertEqual(self.kv.index.match(first, self.pool), pages[:3])
                self.finish(other)
                hit = self.allocate(list(range(6)))
                self.assertEqual(hit.num_cached_tokens, 6)
                self.assertEqual(list(self.pool.cached_ids), pages[-1:])
                self.finish(hit)
                self.assertEqual(list(self.pool.cached_ids), pages[::-1])

    def test_last_reader_refreshes_recency(self):
        for backend in ("radix", "hash"):
            with self.subTest(backend=backend):
                self.kv.reset(backend)
                for i in range(4):
                    self.finish(self.allocate([i, i]))
                first = self.allocate([0, 0])
                second = self.allocate([0, 0])
                self.finish(first)
                self.assertEqual(list(self.pool.cached_ids), [1, 2, 3])
                self.assertEqual(self.pool.blocks[0].ref_count, 1)
                self.finish(second)
                self.assertEqual(list(self.pool.cached_ids), [1, 2, 3, 0])
                self.assertEqual(self.allocate([9, 9]).block_table, [1])

    def test_conflicting_prefix_cannot_publish_a_suffix(self):
        def key(tokens, prefix=-1):
            return 123 if tokens[0] in (1, 2) else 456

        with patch("src.data.sequence.compute_block_hash", side_effect=key):
            for backend in ("radix", "hash"):
                with self.subTest(backend=backend):
                    self.kv.reset(backend)
                    self.finish(self.allocate([1, 1]))
                    other = self.allocate([2, 2, 3, 3])
                    self.assertEqual(other.num_cached_tokens, 0)
                    other.num_cached_tokens = 2
                    self.kv.sync_prefix(other)
                    self.finish(other)
                    self.assertEqual(self.allocate([1, 1, 3, 3]).num_cached_tokens, 2)

    def test_incremental_block_keys(self):
        first = compute_block_hash([12, 34])
        self.assertLess(first, 1 << 64)
        self.assertNotEqual(first, compute_block_hash([12, 34], 0))
        for chained in (False, True):
            seq = Sequence([12, 34, 12], block_size=2, chained_hashes=chained)
            with patch(
                "src.data.sequence.compute_block_hash", wraps=compute_block_hash
            ) as compute:
                self.assertEqual(seq.get_block_hashes(), [first])
                seq.append_token(34)
                second = compute_block_hash([12, 34], first) if chained else first
                self.assertEqual(seq.get_block_hashes(start=1), [second])
                self.assertEqual(seq.get_block_hashes(), [first, second])
                self.assertEqual(compute.call_count, 2)
