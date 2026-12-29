import unittest
from unittest.mock import patch

import torch

from src.control import Scheduler
from src.data import (
    BatchBuilder,
    KVLayout,
    KVManager,
    SamplingParams,
    Sequence,
    SequenceStatus,
)


class SchedulerTest(unittest.TestCase):
    def make_scheduler(
        self, *, budget=8, slots=4, blocks=16, backend="hash", decode=None
    ):
        kv = KVManager(
            KVLayout(num_layers=1, num_key_value_heads=1, head_dim=4),
            num_blocks=blocks,
            block_size=4,
            prefix_backend=backend,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.scheduler = Scheduler(
            kv,
            max_num_seqs=slots,
            max_num_batched_tokens=budget,
            eos_token_id=99,
            max_decode_seqs=decode,
        )

    def add(self, size, *, token=1, limit=4):
        seq = Sequence.from_prompt(
            [token] * size,
            block_size=self.scheduler.kv.block_size,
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

    def test_four_phases_across_chunks_and_first_sample(self):
        self.assertEqual(
            [phase.name for phase in SequenceStatus],
            ["WAITING", "PREFILL", "DECODE", "FINISHED"],
        )
        self.make_scheduler(budget=3)
        s = self.scheduler
        a = self.add(7, limit=2)
        b = self.add(1, limit=1)
        self.assertIs(a.status, SequenceStatus.WAITING)
        for cached in (3, 6):
            chunk = s.schedule()
            self.assertIs(a.status, SequenceStatus.PREFILL)
            self.assertIs(b.status, SequenceStatus.WAITING)
            self.assertEqual(chunk.num_samples, 0)
            s.postprocess(chunk, [-1])
            self.assertEqual(a.num_cached_tokens, cached)
            self.assertIs(a.status, SequenceStatus.PREFILL)
            self.assertIsNone(s.decode_slots.slot_of(a))
        last = s.schedule()
        self.assertEqual(last.num_decodes, 0)
        self.assertIs(b.status, SequenceStatus.PREFILL)
        self.assertEqual(s.postprocess(last, [11, 12]), [b])
        self.assertIs(b.status, SequenceStatus.FINISHED)
        self.assertIsNone(s.decode_slots.slot_of(b))
        self.assertIs(a.status, SequenceStatus.DECODE)
        self.assertEqual(s.decode_slots.slot_of(a), 0)
        self.assertEqual((a.num_tokens, a.num_cached_tokens), (8, 7))
        self.assertEqual(s.postprocess(s.schedule(), [13]), [a])
        self.assertIs(a.status, SequenceStatus.FINISHED)
        self.assertIsNone(s.decode_slots.slot_of(a))
        self.assertTrue(s.is_finished)

    def test_worker_reports_only_confirmed_prefill_and_preemption(self):
        self.make_scheduler(budget=4, backend="radix")
        s = self.scheduler
        remaining = {}
        s.on_prefill_progress = remaining.__setitem__
        pages = s.kv.track_prefix_changes()
        a = self.add(9)
        keys = a.storage_keys()
        first = s.schedule()
        self.assertEqual((remaining, pages), ({}, {}))
        s.postprocess(first, [-1])
        self.assertEqual(remaining, {a.seq_id: 5})
        self.assertEqual(pages, {keys[0]: True})
        pages.clear()
        self.step()
        self.assertEqual(remaining, {a.seq_id: 1})
        self.assertEqual(pages, {keys[1]: True})
        pages.clear()
        self.step()
        self.assertEqual(remaining, {a.seq_id: 0})
        remaining.clear()
        self.step()
        self.assertEqual((remaining, pages), ({}, {}))
        s.preempt(a)
        self.assertEqual(remaining, {a.seq_id: 11})
        self.assertEqual(pages, {k: False for k in keys})

    def test_prefix_notifications_follow_actual_residency_across_reset(self):
        self.make_scheduler(budget=8, blocks=2, backend="radix")
        s = self.scheduler
        changes = s.kv.track_prefix_changes()
        ab = self.add(8, limit=1)
        a, b = ab.storage_keys()
        self.step()
        self.assertEqual(changes, {a: True, b: True})
        changes.clear()
        c = self.add(4, token=2, limit=1).storage_keys()[0]
        self.step()
        self.assertEqual(changes, {b: False, c: True})
        s.kv.reset("noop")
        self.add(4, token=2, limit=1)
        self.step()
        self.assertEqual(changes, {})
        s.kv.reset("radix")
        self.add(4, token=2, limit=1)
        self.step()
        self.assertEqual(changes, {c: True})

    def test_failed_admission_and_cancel_before_or_between_chunks(self):
        self.make_scheduler(budget=3, blocks=2)
        s = self.scheduler
        partial = self.add(6)
        waiting = self.add(2, token=2)
        self.step()
        self.assertIs(partial.status, SequenceStatus.PREFILL)
        self.assertIs(waiting.status, SequenceStatus.WAITING)
        s.cancel(waiting)
        s.cancel(partial)
        s.cancel(partial)
        self.assertTrue(s.is_finished)
        self.assertFalse(s.kv.pool.used_ids)
        for seq in (partial, waiting):
            self.assertIs(seq.status, SequenceStatus.FINISHED)
            self.assertEqual(seq.num_scheduled_tokens, 0)

        active = self.add(4)
        self.step()
        self.step()
        blocked = self.add(2, token=3)
        only_decode = s.schedule()
        self.assertEqual(only_decode.sequences, [active])
        self.assertIs(blocked.status, SequenceStatus.WAITING)
        self.assertEqual(blocked.block_table, [])
        s.clear()
        self.assertTrue(all(seq.is_finished for seq in (active, blocked)))

    def test_eos_on_full_prefix_hit_never_occupies_decode_slot(self):
        self.make_scheduler(backend="radix")
        self.add(4, limit=1)
        self.step()
        seq = self.add(4)
        s = self.scheduler
        plan = s.schedule()
        self.assertIs(seq.status, SequenceStatus.PREFILL)
        self.assertEqual((plan.num_tokens, plan.num_decodes), (1, 0))
        self.assertEqual(s.postprocess(plan, [99]), [seq])
        self.assertIs(seq.status, SequenceStatus.FINISHED)
        self.assertFalse(s.decode_slots)
        self.assertFalse(s.kv.pool.used_ids)

    def test_preemption_removes_active_or_ready_and_replays_once(self):
        for victim in (0, 1):
            with self.subTest(victim=victim):
                self.make_scheduler(decode=1)
                s = self.scheduler
                seqs = [self.add(3, token=i) for i in (1, 2)]
                self.step()
                seq, other = seqs[victim], seqs[1 - victim]
                self.assertIs(seq.status, SequenceStatus.DECODE)
                s.preempt(seq)
                s.preempt(seq)
                self.assertIs(seq.status, SequenceStatus.WAITING)
                self.assertIsNone(s.decode_slots.slot_of(seq))
                self.assertNotIn(seq, s.decode_ready_queue)
                self.assertEqual(list(s.prefill_queue), [seq])
                self.assertEqual(seq.block_table, [])
                replay = s.schedule()
                self.assertEqual(replay.sequences, [other, seq])
                self.assertIs(seq.status, SequenceStatus.PREFILL)
                self.assertEqual(seq.num_scheduled_tokens, 4)
                s.postprocess(replay, [13, 22])
                self.assertEqual(seq.token_ids[-2:], [42, 22])
                self.assertIs(seq.status, SequenceStatus.DECODE)
                self.assertEqual(s.decode_ready_queue, (seq,))
                s.clear()
                self.assertFalse(s.kv.pool.used_ids)

    def test_preempted_decode_does_not_block_a_partial_prefill_holding_pages(self):
        self.make_scheduler(budget=6, blocks=2)
        s = self.scheduler
        remaining = {}
        s.on_prefill_progress = remaining.__setitem__
        replay = self.add(4, limit=2)
        partial = self.add(8, token=2, limit=1)
        self.assertEqual(self.step(), (0, [4, 2]))
        s.preempt(replay)
        self.assertEqual(list(s.prefill_queue), [partial, replay])
        self.assertEqual(remaining, {replay.seq_id: 5, partial.seq_id: 6})
        self.assertEqual(self.step(), (0, [6]))
        self.assertTrue(partial.is_finished)
        self.assertEqual(self.step(), (0, [5]))
        self.assertEqual(remaining, {replay.seq_id: 0, partial.seq_id: 0})
        self.assertTrue(s.is_finished)

    def test_nonadaptive_prefill_fills_budget_then_decode_admits_only_one(self):
        self.make_scheduler()
        self.scheduler.adaptive_prefill = False
        self.add(3)
        self.add(2)
        partial = self.add(5)
        last = self.add(1)
        self.assertEqual(self.step(), (0, [3, 2, 3]))
        self.assertEqual(partial.num_completion_tokens, 0)
        self.assertEqual(self.step(), (2, [2]))
        self.assertEqual(last.block_table, [])
        self.assertEqual(self.step(), (3, [1]))

    def test_only_switching_modes_resets_the_coalescing_window(self):
        self.make_scheduler()
        self.add(1)
        self.step()
        self.add(1)
        self.scheduler.adaptive_prefill = True
        self.assertEqual(self.step(), (1, []))
        self.scheduler.adaptive_prefill = False
        self.scheduler.adaptive_prefill = True
        self.assertEqual(self.step(), (1, [1]))

    def test_adaptive_coalesces_bursts_and_preserves_fifo(self):
        self.make_scheduler(budget=4096, slots=32, blocks=160)
        for i in range(8):
            self.add(1, token=i, limit=8)
        self.assertEqual(self.step(), (0, [1] * 8))
        burst = [self.add(32, token=i + 10) for i in range(16)]
        self.assertEqual(self.step(), (8, [32] * 8))
        self.assertEqual(list(self.scheduler.prefill_queue), burst[8:])
        self.assertEqual(self.step(), (16, [32] * 8))
        self.assertEqual(self.step(), (24, []))
        self.assertTrue(all(q.num_completion_tokens >= 2 for q in burst))

    def test_adaptive_window_is_measured_from_last_prefill(self):
        self.make_scheduler(budget=64, slots=8, blocks=32)
        s = self.scheduler
        self.add(1, limit=20)
        self.step()
        cancelled = self.add(2)
        self.assertEqual(self.step(), (1, []))
        self.assertFalse(cancelled.block_table)
        s.cancel(cancelled)
        self.add(2, limit=1)
        self.assertEqual(self.step(), (1, []))
        self.assertEqual(self.step(), (1, [2]))
        for _ in range(2):
            for i in range(3):
                self.add(2, token=i + 10, limit=1)
                self.assertEqual(self.step(), (1, [2] * 3 if i == 2 else []))
        self.assertEqual([self.step() for _ in range(2)], [(1, [])] * 2)
        single = self.add(2)
        self.assertIs(single.status, SequenceStatus.WAITING)
        self.assertEqual(self.step(), (1, [2]))

    def test_adaptive_tiers_and_unrestricted_pure_prefill(self):
        for rows, cap in (
            (1, 1024),
            (8, 1024),
            (16, 1024),
            (17, 512),
            (24, 512),
            (31, 512),
        ):
            with self.subTest(rows=rows):
                self.make_scheduler(budget=4096, slots=32, blocks=640)
                for i in range(rows):
                    self.add(1, token=i, limit=6)
                self.assertEqual(self.step(), (0, [1] * rows))
                long = self.add(cap + 7, token=70)
                self.assertEqual(self.step(), (rows, [cap]))
                self.assertIs(long.status, SequenceStatus.PREFILL)
                self.assertEqual(self.step(), (rows, [7]))
                self.assertEqual(long.num_completion_tokens, 1)
        self.make_scheduler(budget=4096, slots=32, blocks=640)
        self.add(2048)
        self.assertEqual(self.step(), (0, [2048]))

    def test_adaptive_mixed_budget_includes_all_prefills_and_ready_slots(self):
        self.make_scheduler(budget=8, slots=4, decode=1)
        self.add(1, limit=6)
        ready = self.add(1)
        self.step()
        small = self.add(2)
        partial = self.add(6)
        waiting = self.add(1)
        self.assertEqual(self.step(), (1, [2, 5]))
        self.assertEqual(self.scheduler.decode_ready_queue, (ready, small))
        self.assertEqual(partial.num_completion_tokens, 0)
        self.assertEqual(self.step(), (1, [1]))
        self.assertEqual(self.step(), (1, []))
        self.assertIs(waiting.status, SequenceStatus.WAITING)
        self.assertFalse(waiting.block_table)

    def test_adaptive_no_delay_when_decode_finishes_or_budget_is_full(self):
        self.make_scheduler(budget=4)
        self.add(1, limit=2)
        self.step()
        self.add(1)
        self.assertEqual(self.step(), (1, []))
        self.assertEqual(self.step(), (0, [1]))
        self.add(1)
        self.add(2)
        self.assertEqual(self.step(), (1, [1, 2]))

    def test_adaptive_does_not_delay_remainder_of_a_burst(self):
        self.make_scheduler(budget=128, slots=16, blocks=32)
        self.add(1)
        self.step()
        for i in range(9):
            self.add(2, token=i + 1)
        self.assertEqual(self.step(), (1, [2] * 8))
        self.assertEqual(self.step(), (9, [2]))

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
        self.make_scheduler(blocks=2, slots=2)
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
        self.assertIs(second.status, SequenceStatus.PREFILL)
        self.assertEqual(self.step(), (1, []))
        self.assertIs(second.status, SequenceStatus.WAITING)
        self.assertTrue(first.is_finished)
        self.assertEqual(second.num_cached_tokens, 0)
        self.assertEqual(second.block_table, [])
        self.assertEqual(self.step(), (0, [6]))
        self.assertIs(second.status, SequenceStatus.PREFILL)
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
        self.scheduler.preempt(seq)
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
