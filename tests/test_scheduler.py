import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.control import Scheduler
from src.data import BatchBuilder, KVManager, SamplingParams, Sequence


class SchedulerTest(unittest.TestCase):
    def make_scheduler(self, *, budget=8, slots=4, blocks=16, backend="hash"):
        attn = SimpleNamespace(num_key_value_heads=1, head_dim=4)
        layer = SimpleNamespace(self_attn=attn)
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        kv = KVManager(
            model,
            num_blocks=blocks,
            block_size=4,
            prefix_backend=backend,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.scheduler = Scheduler(
            kv, max_num_seqs=slots, max_num_batched_tokens=budget, eos_token_id=99
        )

    def add(self, size, *, token=1, limit=4):
        seq = Sequence.from_prompt(
            [token] * size,
            block_size=self.scheduler.kv.block_size,
            chained_hashes=self.scheduler.kv.prefix_backend == "hash",
            sampling=SamplingParams(max_tokens=limit),
        )
        self.scheduler.add(seq)
        return seq

    def step(self):
        batch = self.scheduler.schedule()
        prefills = batch.sequences[batch.num_decodes :]
        chunks = [s.num_scheduled_tokens for s in prefills]
        self.scheduler.postprocess(batch, [42] * len(batch.sequences))
        return batch.num_decodes, chunks

    def test_prefill_fills_budget_then_decode_admits_only_one(self):
        self.make_scheduler()
        self.add(3)
        self.add(2)
        partial = self.add(5)
        last = self.add(1)
        self.assertEqual(self.step(), (0, [3, 2, 3]))
        self.assertEqual(partial.num_completion_tokens, 0)
        self.assertEqual(self.step(), (2, [2]))
        self.assertEqual(last.block_table, [])
        self.assertEqual(self.step(), (3, [1]))

    def test_decode_exhausts_tokens_or_slots(self):
        for budget, slots in [(2, 4), (8, 2)]:
            with self.subTest(budget=budget, slots=slots):
                self.make_scheduler(budget=budget, slots=slots)
                self.add(1)
                self.add(1)
                self.add(1)
                self.assertEqual(self.step(), (0, [1, 1]))
                self.assertEqual(self.step(), (2, []))

    def test_blocked_decode_allows_pending_chunk_to_finish(self):
        self.make_scheduler(budget=5, blocks=2)
        self.add(4)
        self.add(3, limit=1)
        self.assertEqual(self.step(), (0, [4, 1]))
        self.assertEqual(self.step(), (0, [2]))
        self.assertEqual(self.step(), (1, []))

    def test_preempted_sequence_replays_generated_tokens(self):
        self.make_scheduler(blocks=2)
        self.add(4, limit=2)
        second = self.add(4, token=2, limit=2)
        self.assertEqual(self.step(), (0, [4, 4]))
        self.assertEqual(self.step(), (1, []))
        self.assertEqual(self.step(), (0, [5]))
        self.assertEqual(second.num_completion_tokens, 2)
        self.assertTrue(self.scheduler.is_finished)
        self.assertFalse(self.scheduler.kv.pool.used_ids)

    def test_full_cache_hit_still_computes_logits(self):
        self.make_scheduler()
        self.add(4, limit=1)
        self.assertEqual(self.step(), (0, [4]))
        self.add(4, limit=1)
        self.assertEqual(self.step(), (0, [1]))
        self.assertTrue(self.scheduler.is_finished)

    def test_match_and_publish_once_for_single_step_request(self):
        self.make_scheduler()
        self.add(4, limit=1)
        index = self.scheduler.kv.index
        with (
            patch.object(index, "match", wraps=index.match) as match,
            patch.object(index, "publish", wraps=index.publish) as publish,
        ):
            self.assertEqual(self.step(), (0, [4]))
        self.assertEqual(match.call_count, 1)
        self.assertEqual(publish.call_count, 1)

    def test_publish_only_newly_written_blocks(self):
        for backend in ("hash", "radix"):
            with self.subTest(backend=backend):
                self.make_scheduler(budget=8, backend=backend)
                seq = self.add(11, limit=3)
                kv = self.scheduler.kv
                with patch.object(
                    kv.index, "publish", wraps=kv.index.publish
                ) as publish:
                    self.assertEqual(self.step(), (0, [8]))
                    publish.assert_called_once_with(seq, 2, kv.pool, start=0)
                    publish.reset_mock()
                    self.assertEqual(self.step(), (0, [3]))
                    # Token 12 was sampled but its KV has not been written.
                    self.assertEqual(seq.num_tokens, 12)
                    self.assertEqual(seq.num_published_blocks, 2)
                    publish.assert_not_called()
                    self.step()
                    self.step()
                    publish.assert_called_once_with(seq, 3, kv.pool, start=2)
                self.assertTrue(seq.is_finished)
                self.assertEqual(seq.num_published_blocks, 0)
                self.assertEqual(len(kv.index.match(seq, kv.pool)), 3)

    def test_full_hit_skips_republication_and_extends_on_finish(self):
        for backend in ("hash", "radix"):
            with self.subTest(backend=backend):
                self.make_scheduler(backend=backend)
                self.add(8, limit=1)
                self.step()
                seq = self.add(8, limit=5)
                kv = self.scheduler.kv
                with patch.object(
                    kv.index, "publish", wraps=kv.index.publish
                ) as publish:
                    self.assertEqual(self.step(), (0, [1]))
                    self.assertEqual(seq.num_published_blocks, 2)
                    publish.assert_not_called()
                    for _ in range(4):
                        self.step()
                    publish.assert_called_once_with(seq, 3, kv.pool, start=2)
                self.assertEqual(len(kv.index.match(seq, kv.pool)), 3)

    def test_noop_skips_publication(self):
        self.make_scheduler(backend="noop")
        seq = self.add(8, limit=2)
        with patch.object(self.scheduler.kv.index, "publish") as publish:
            self.step()
            self.step()
            publish.assert_not_called()
        self.assertFalse(seq._block_hashes)

    def test_shared_prefix_is_reused_when_pool_is_full(self):
        self.make_scheduler(blocks=2)
        first = self.add(5, limit=2)
        self.assertEqual(self.step(), (0, [5]))
        shared = self.add(4, limit=1)
        batch = self.scheduler.schedule()
        self.assertEqual(batch.sequences, [first, shared])
        self.assertEqual(batch.num_decodes, 1)
        self.assertEqual(shared.block_table, first.block_table[:1])
        self.scheduler.postprocess(batch, [42, 42])
        self.assertFalse(self.scheduler.kv.pool.used_ids)

    def test_concurrent_ab_abc_evicts_only_c(self):
        self.make_scheduler(budget=20, blocks=4, backend="radix")
        scheduler = self.scheduler
        pool = scheduler.kv.pool

        def add(pages):
            seq = Sequence.from_prompt(
                [ord(page) for page in pages for _ in range(4)],
                block_size=4,
                chained_hashes=False,
                sampling=SamplingParams(max_tokens=1),
            )
            scheduler.add(seq)
            return seq

        add("A")
        self.step()
        short, long = add("AB"), add("ABC")
        batch = scheduler.schedule()
        a, b = short.block_table
        _, duplicate, c = long.block_table
        self.assertNotEqual(duplicate, b)
        scheduler.postprocess(batch, [42, 42])
        self.assertEqual(list(pool.cached_ids), [c, b, a])
        self.assertEqual(list(pool.free_ids), [duplicate])
        add("XY")
        self.step()
        self.assertEqual(scheduler.kv.index.match(long, pool), [a, b])
        add("ABC")
        self.assertEqual(self.step(), (0, [4]))
        self.assertEqual(scheduler.kv.last_num_cached_tokens, 8)

    def test_chunk_reserves_only_through_scheduled_end(self):
        self.make_scheduler(budget=3, blocks=3)
        seq = self.add(11, limit=1)
        for progress, pages in [(3, 1), (6, 2), (9, 3)]:
            self.assertEqual(self.step(), (0, [3]))
            self.assertEqual(len(seq.block_table), pages)
            self.assertEqual(seq.num_cached_tokens, progress)
            self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(self.step(), (0, [2]))
        self.assertTrue(seq.is_finished)
        self.assertFalse(self.scheduler.kv.pool.used_ids)

    def test_prefix_match_counts_toward_end_but_not_token_budget(self):
        self.make_scheduler(budget=4, blocks=4)
        self.add(4, limit=1)
        self.step()
        seq = self.add(14, limit=1)
        self.assertEqual(self.step(), (0, [4]))
        self.assertEqual(seq.num_cached_tokens, 8)
        self.assertEqual(len(seq.block_table), 2)

    def test_failed_reserve_does_not_partially_grow_tables(self):
        self.make_scheduler(blocks=3)
        first = self.add(4)
        second = self.add(4, token=2)
        self.step()
        kv = self.scheduler.kv
        before = [first.block_table.copy(), second.block_table.copy()]
        self.assertFalse(kv.reserve([first, second], [5, 5]))
        self.assertEqual([first.block_table, second.block_table], before)
        self.assertEqual(kv.available_blocks, 1)
        self.assertTrue(kv.reserve([first, second], [4, 5]))
        self.assertEqual(kv.available_blocks, 0)

    def test_blocked_partial_releases_last_page_for_decode(self):
        self.make_scheduler(budget=6, blocks=2)
        first = self.add(4, limit=2)
        second = self.add(8, token=2, limit=1)
        self.assertEqual(self.step(), (0, [4, 2]))
        self.assertEqual(self.step(), (1, []))
        self.assertTrue(first.is_finished)
        self.assertEqual(second.num_cached_tokens, 0)
        self.assertEqual(second.block_table, [])
        self.assertEqual(self.step(), (0, [6]))
        self.assertEqual(self.step(), (0, [2]))
        self.assertTrue(self.scheduler.is_finished)

    def test_mixed_results_follow_decode_first_order(self):
        self.make_scheduler(budget=3)
        first = self.add(2, limit=2)
        self.step()
        second = self.add(5, limit=1)
        batch = self.scheduler.schedule()
        self.assertEqual(batch.sequences, [first, second])
        self.assertEqual([s.need_sample for s in batch.sequences], [True, False])
        with self.assertRaises(ValueError):
            self.scheduler.postprocess(batch, [33])
        self.scheduler.postprocess(batch, [33, 99])
        self.assertEqual(batch.num_tokens, 3)
        self.assertEqual(first.last_token, 33)
        self.assertEqual(second.num_completion_tokens, 0)
        self.assertEqual(self.step(), (0, [3]))
        self.assertTrue(self.scheduler.is_finished)

    def test_failed_first_chunk_leaves_shared_prefix_untouched(self):
        self.make_scheduler(blocks=2)
        live = self.add(5)
        self.step()
        other = self.add(6)
        kv = self.scheduler.kv
        prefix = kv.pool.blocks[live.block_table[0]]
        self.assertFalse(kv.try_allocate(other, token_budget=1))
        self.assertEqual(prefix.ref_count, 1)
        self.assertFalse(other.block_table)
        self.assertEqual(other.num_cached_tokens, 0)

    def test_replay_at_prompt_boundary_does_not_sample_twice(self):
        self.make_scheduler(budget=4, blocks=2)
        seq = self.add(4, limit=2)
        self.step()
        self.assertEqual(seq.num_published_blocks, 1)
        self.scheduler.preempt(self.scheduler.decode_batch.pop())
        self.assertEqual(seq.num_published_blocks, 0)
        self.assertEqual(self.step(), (0, [4]))
        self.assertEqual(seq.num_published_blocks, 1)
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertEqual(self.step(), (0, [1]))
        self.assertEqual(seq.num_completion_tokens, 2)
        self.assertTrue(self.scheduler.is_finished)

    def test_replayed_full_prefix_is_read_only(self):
        self.make_scheduler(blocks=2)
        self.add(4, limit=1)
        self.step()
        a = self.add(4, limit=2)
        b = self.add(4, limit=1)
        plan = self.scheduler.schedule()
        self.assertEqual(a.block_table, b.block_table)
        builder = BatchBuilder(
            max_seqs=2, max_tokens=4, max_pages=2, device=torch.device("cpu")
        )
        self.assertEqual(builder.build(plan).slot_mapping.tolist(), [-1, -1])
        self.scheduler.postprocess(plan, [11, 12])
        decode = self.scheduler.schedule()
        self.assertEqual(
            builder.build(decode).slot_mapping.item(), a.block_table[1] * 4
        )
        self.scheduler.postprocess(decode, [13])
        self.assertFalse(self.scheduler.kv.pool.used_ids)
