import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from src import Engine, SamplingParams
from src.compute import DecodeInputs, Qwen3ForCausalLM, Sampler
from src.compute.kv_transfer import KVTransfer
from src.control import Scheduler
from src.data import (
    KVLayout,
    KVManager,
    PendingBatch,
    ScheduledBatch,
    Sequence,
    SequenceStatus,
)
from src.data.cache.host_cache import HostCache


def pending(plan, ready):
    return PendingBatch(plan, inputs=Mock(), samples=Mock(), host=Mock(), ready=ready)


class LookaheadTest(unittest.TestCase):
    def scheduler(self, blocks=8, block_size=4):
        kv = KVManager(
            KVLayout(num_layers=1, num_key_value_heads=1, head_dim=4),
            num_blocks=blocks,
            block_size=block_size,
            prefix_backend="radix",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        return Scheduler(kv, max_num_seqs=4, max_num_batched_tokens=16, eos_token_id=99)

    def add(self, scheduler, prompt, limit=5):
        seq = Sequence.from_prompt(
            prompt,
            block_size=scheduler.kv.block_size,
            sampling=SamplingParams(max_tokens=limit),
        )
        scheduler.add(seq)
        return seq

    def first_decode(self, scheduler):
        prefill = scheduler.schedule()
        self.assertIsNone(scheduler.lookahead(prefill))
        scheduler.postprocess(prefill, [11] * len(prefill.sequences))
        decode = scheduler.schedule()
        self.assertTrue(decode.decode_only)
        return decode

    def test_reorder_shrink_and_cross_page(self):
        scheduler = self.scheduler()
        a = self.add(scheduler, [1, 2, 3])
        self.add(scheduler, [5], limit=2)
        b = self.add(scheduler, [6])
        first = self.first_decode(scheduler)
        scheduler.decode_slots.commit(reversed(scheduler.decode_batch))
        ahead = scheduler.lookahead(first)
        self.assertEqual(ahead.source_rows, [2, 0])
        self.assertEqual(ahead.context_lens, [3, 5])
        self.assertEqual(len(a.block_table), 2)
        self.assertEqual(a.token_ids, [1, 2, 3, 11])
        self.assertEqual(a.num_cached_tokens, 3)
        self.assertEqual(a.num_published_blocks, 0)
        inputs = DecodeInputs(max_seqs=4, max_pages=8, device=torch.device("cpu"))
        previous = inputs.build(first, decode_bucket=4)
        batch = inputs.build(
            ahead,
            decode_bucket=4,
            previous_tokens=torch.tensor([21, 22, 23]),
            previous_batch=previous,
        )
        self.assertEqual(batch.input_ids.tolist(), [23, 21, 0, 0])
        self.assertEqual(batch.positions.tolist(), [2, 4, 0, 0])
        self.assertEqual(
            batch.slot_mapping.tolist(),
            [4 * b.block_table[0] + 2, 4 * a.block_table[1], -1, -1],
        )
        scheduler.postprocess(first, [21, 22, 23])
        self.assertEqual(a.num_published_blocks, 1)
        scheduler.postprocess(ahead, [31, 32])
        self.assertEqual(a.token_ids[-2:], [21, 32])
        self.assertEqual(b.token_ids[-2:], [23, 31])

    def test_tail_fills_middle_without_moving_other_rows(self):
        for retiring, ready, expected in (
            ((1, 3), 0, [0, 5, 2, 4]),
            ((1, 3), 1, [0, -1, 2, 5, 4]),
            ((1, 2, 5), 0, [0, 4, 3]),
        ):
            with self.subTest(retiring=retiring, ready=ready):
                s = self.scheduler(blocks=12)
                s.max_num_seqs = 8
                s.max_decode_seqs = 6
                seqs = [
                    self.add(s, [i], limit=2 if i in retiring else 5)
                    for i in range(6 + ready)
                ]
                first = self.first_decode(s)
                ahead = s.lookahead(first)
                self.assertEqual(ahead.source_rows, expected)
                self.assertEqual(ahead.sequences, [seqs[i] for i in expected])
                s.pending = pending(plan=ahead, ready=Mock())
                s.postprocess(first, [21] * 6)
                self.assertEqual(list(s.decode_batch), ahead.sequences)
                s.clear()

    def test_prefill_handoff_and_fifo_replacement(self):
        s = self.scheduler()
        s.max_decode_seqs = 2
        a, b, c, d = [self.add(s, [i]) for i in range(1, 5)]
        prefill = s.schedule()
        self.assertEqual(list(s.prefill_queue), [a, b, c, d])
        self.assertFalse(s.decode_ready_queue or s.decode_batch)
        s.postprocess(prefill, [11, 12, 13, 14])
        self.assertFalse(s.prefill_queue)
        self.assertEqual(list(s.decode_batch), [a, b])
        self.assertEqual(list(s.decode_ready_queue), [c, d])
        self.assertTrue(
            all(seq.status is SequenceStatus.DECODE for seq in (a, b, c, d))
        )
        self.assertEqual(
            [s.decode_slots.slot_of(q) for q in (a, b, c, d)], [0, 1, None, None]
        )
        c_page = c.block_table.copy()
        s.postprocess(s.schedule(), [99, 23])
        self.assertEqual(list(s.decode_batch), [c, b])
        self.assertEqual(c.block_table, c_page)
        self.assertEqual(c.num_completion_tokens, 1)
        self.assertEqual(c.status, SequenceStatus.DECODE)
        self.assertEqual(
            [s.decode_slots.slot_of(q) for q in (a, b, c, d)], [None, 1, 0, None]
        )
        s.cancel(b)
        self.assertEqual(list(s.decode_batch), [c, d])
        s.cancel(c)
        self.assertEqual(list(s.decode_batch), [d])
        s.clear()
        self.assertTrue(s.is_finished)
        self.assertFalse(s.kv.pool.used_ids)

    def test_ready_row_has_own_token_and_page_even_with_partial_shrink(self):
        s = self.scheduler()
        s.max_decode_seqs = 3
        a, b, c, d = [
            self.add(s, [i] * n, limit=m)
            for i, n, m in [(1, 1, 2), (2, 1, 2), (3, 1, 4), (4, 4, 3)]
        ]
        s.postprocess(s.schedule(), [11, 12, 13, 0])
        first = s.schedule()
        ahead = s.lookahead(first)
        self.assertEqual(ahead.sequences, [d, c])
        self.assertEqual(ahead.source_rows, [-1, 2])
        self.assertEqual(ahead.context_lens, [5, 3])
        self.assertEqual(list(s.decode_ready_queue), [d])
        inputs = DecodeInputs(max_seqs=4, max_pages=8, device=torch.device("cpu"))
        batch = inputs.build(
            ahead, previous_tokens=torch.tensor([41, 42, 43]), decode_bucket=4
        )
        self.assertEqual(batch.input_ids.tolist(), [0, 43, 0, 0])
        self.assertEqual(
            batch.slot_mapping.tolist(),
            [4 * d.block_table[1], 4 * c.block_table[0] + 2, -1, -1],
        )
        s.pending = pending(plan=ahead, ready=Mock())
        self.assertEqual(s.postprocess(first, [41, 42, 43]), [a, b])
        self.assertFalse(s.decode_ready_queue)
        self.assertEqual(list(s.decode_batch), [d, c])
        self.assertEqual(d.num_completion_tokens, 1)
        s.pending = None
        s.postprocess(ahead, [51, 52])
        self.assertEqual(d.token_ids[-2:], [0, 51])
        self.assertEqual(c.token_ids[-2:], [43, 52])
        s.clear()

    def test_failed_lookahead_does_not_lose_candidate(self):
        s = self.scheduler(blocks=2)
        s.max_decode_seqs = 1
        first = self.add(s, [1], limit=2)
        ready = self.add(s, [2] * 4)
        decode = self.first_decode(s)
        self.assertIsNone(s.lookahead(decode))
        self.assertEqual(list(s.decode_ready_queue), [ready])
        self.assertEqual(len(ready.block_table), 1)
        self.assertEqual(s.postprocess(decode, [33]), [first])
        self.assertEqual(s.schedule().sequences, [ready])
        self.assertEqual(len(ready.block_table), 2)
        s.clear()

    def test_cancel_ready_and_reset(self):
        s = self.scheduler()
        s.max_decode_seqs = 1
        a, b, c = [self.add(s, [i]) for i in range(3)]
        s.postprocess(s.schedule(), [21, 22, 23])
        s.cancel(b)
        self.assertFalse(b.block_table)
        self.assertEqual(list(s.decode_ready_queue), [c])
        self.assertEqual(list(s.decode_batch), [a])
        self.add(s, [4])
        s.clear()
        self.assertTrue(s.is_finished)
        self.assertFalse(s.kv.pool.used_ids)

    def test_ready_rows_do_not_consume_mixed_token_budget(self):
        s = self.scheduler(block_size=16)
        s.max_decode_seqs = 1
        s.max_num_batched_tokens = 2
        active = self.add(s, [1], limit=8)
        ready = self.add(s, [2])
        first = self.first_decode(s)
        ahead = s.lookahead(first)
        s.pending = pending(plan=ahead, ready=Mock())
        s.postprocess(first, [21])
        arrival = self.add(s, [3])
        self.assertIsNone(s.lookahead(ahead))
        s.pending = None
        s.postprocess(ahead, [22])
        mixed = s.schedule()
        self.assertEqual(mixed.sequences, [active, arrival])
        s.postprocess(mixed, [23, 24])
        self.assertEqual(list(s.decode_ready_queue), [ready, arrival])
        s.clear()

    def test_kv_pressure_preempts_ready_before_active_decode(self):
        s = self.scheduler(blocks=2)
        s.max_decode_seqs = 1
        active = self.add(s, [1] * 4, limit=2)
        waiting = self.add(s, [2], limit=2)
        s.postprocess(s.schedule(), [11, 12])
        step = s.schedule()
        self.assertEqual(step.sequences, [active])
        self.assertEqual(list(s.prefill_queue), [waiting])
        self.assertFalse(s.decode_ready_queue)
        s.postprocess(step, [21])
        replay = s.schedule()
        self.assertEqual(replay.num_tokens, 2)
        s.postprocess(replay, [22])
        self.assertEqual(waiting.token_ids, [2, 12, 22])
        self.assertTrue(s.is_finished)
        self.assertFalse(s.kv.pool.used_ids)

    def test_shortage_is_atomic_and_waiting_has_priority(self):
        scheduler = self.scheduler(3)
        a = self.add(scheduler, [1] * 3)
        b = self.add(scheduler, [2] * 3)
        first = self.first_decode(scheduler)
        self.assertIsNone(scheduler.lookahead(first))
        self.assertEqual([len(s.block_table) for s in [a, b]], [1, 1])
        self.assertEqual(scheduler.kv.available_blocks, 1)
        scheduler.postprocess(first, [21, 22])
        second = scheduler.schedule()
        self.assertEqual(second.sequences, [a])
        self.assertIsNone(scheduler.lookahead(second))
        scheduler = self.scheduler()
        scheduler.max_num_seqs = 2
        self.add(scheduler, [1])
        first = self.first_decode(scheduler)
        self.add(scheduler, [2])
        self.assertIsNone(scheduler.lookahead(first))

    def test_eos_defers_release_and_discards_extra_sample(self):
        scheduler = self.scheduler()
        a = self.add(scheduler, [1, 2])
        b = self.add(scheduler, [5, 6])
        first = self.first_decode(scheduler)
        ahead = scheduler.lookahead(first)
        fence = Mock()
        scheduler.pending = pending(plan=ahead, ready=fence)
        self.assertEqual(scheduler.postprocess(first, [99, 28]), [a])
        fence.synchronize.assert_not_called()
        self.assertTrue(a.is_finished)
        self.assertEqual(list(scheduler.decode_batch), [b])
        self.assertIn(a.block_table[0], scheduler.kv.pool.used_ids)
        self.assertEqual(scheduler.deferred_free_queue, [(a, True)])
        self.assertFalse(scheduler.kv.pool.cached_ids)
        self.assertEqual(scheduler.lookahead(ahead).source_rows, [1])
        fence.synchronize.assert_not_called()
        # Simulate the normal readback of the extra forward. Its write
        # completed a page, but only three tokens actually belong in KV.
        scheduler.complete_pending()
        self.assertFalse(a.block_table)
        self.assertFalse(scheduler.kv.pool.cached_ids)
        scheduler.postprocess(ahead, [31, 32])
        self.assertEqual(a.token_ids, [1, 2, 11, 99])
        self.assertEqual(b.token_ids[-2:], [28, 32])
        scheduler.clear()
        self.assertFalse(scheduler.kv.pool.used_ids)

    def test_pressure_reclaims_before_reusing_page_for_replacement(self):
        s = self.scheduler(blocks=3)
        s.max_decode_seqs = 2
        a = self.add(s, [1])
        b = self.add(s, [2])
        d = self.add(s, [3] * 4)
        first = self.first_decode(s)
        ahead = s.lookahead(first)
        fence = Mock()
        s.pending = pending(plan=ahead, ready=fence)
        old_page = b.block_table[0]
        s.postprocess(first, [21, 99])
        fence.synchronize.assert_not_called()
        self.assertEqual(s.kv.available_blocks, 0)
        self.assertEqual(list(s.decode_ready_queue), [d])
        fence.synchronize.side_effect = lambda: self.assertIn(
            old_page, s.kv.pool.used_ids
        )
        replacement = s.lookahead(ahead)
        fence.synchronize.assert_called_once()
        self.assertEqual(replacement.sequences, [a, d])
        self.assertEqual(d.block_table[1], old_page)
        self.assertFalse(b.block_table)
        self.assertFalse(s.deferred_free_queue)
        s.clear()
        self.assertFalse(s.kv.pool.used_ids)

    def test_cancel_and_eos_share_fence_and_preserve_only_confirmed_prefix(self):
        s = self.scheduler()
        a, b, c = [self.add(s, [i] * 3) for i in (1, 2, 3)]
        first = self.first_decode(s)
        fence = Mock()
        s.pending = pending(plan=s.lookahead(first), ready=fence)
        page = a.block_table[0]
        s.postprocess(first, [99, 22, 23])
        s.cancel(b)
        self.assertEqual(s.deferred_free_queue, [(a, True), (b, False)])
        fence.synchronize.assert_not_called()
        s.cancel(c)
        fence.synchronize.assert_called_once()
        self.assertFalse(s.deferred_free_queue)
        self.assertFalse(s.kv.pool.used_ids)
        self.assertEqual(s.kv.pool.cached_ids, {page})
        self.assertEqual(s.kv.pool.blocks[page].token_ids, (1, 1, 1, 11))
        self.assertIsNone(s.pending)

    def test_waiting_prefill_drains_only_when_there_is_room(self):
        scheduler = self.scheduler()
        scheduler.max_num_seqs = 2
        self.add(scheduler, [1], limit=3)
        self.add(scheduler, [2])
        queued = self.add(scheduler, [3])
        first = self.first_decode(scheduler)
        ahead = scheduler.lookahead(first)
        self.assertEqual(ahead.source_rows, [0, 1])
        scheduler.postprocess(first, [21, 22])
        self.assertIsNone(scheduler.lookahead(ahead))
        scheduler.postprocess(ahead, [31, 32])
        self.assertIs(scheduler.schedule().sequences[-1], queued)

    def test_duplicate_page_stays_pinned_until_lookahead_finishes(self):
        s = self.scheduler(blocks=4)
        a, b = [self.add(s, [1, 2, 3]) for _ in range(2)]
        first = self.first_decode(s)
        shared, old = a.block_table[0], b.block_table[0]
        ahead = s.lookahead(first)
        fence = Mock()
        s.pending = pending(plan=ahead, ready=fence)
        s.postprocess(first, [21, 22])
        self.assertEqual(b.block_table[0], shared)
        self.assertEqual(s.kv.pool.blocks[shared].ref_count, 2)
        self.assertEqual(s.deferred_blocks, [old])
        self.assertEqual(s.kv.available_blocks, 0)
        self.assertIsNone(s.pending.inputs)
        self.assertEqual(s.lookahead(ahead).context_lens, [6, 6])
        fence.synchronize.assert_not_called()
        s.cancel(b)
        self.assertIn(old, s.kv.pool.used_ids)
        fence.synchronize.side_effect = lambda: self.assertIn(old, s.kv.pool.used_ids)
        s.clear()
        fence.synchronize.assert_called_once()
        self.assertFalse(s.deferred_blocks)
        self.assertEqual(len(s.kv.pool.free_ids), 4)
        self.assertFalse(s.kv.pool.used_ids)

    def test_pressure_waits_before_reusing_duplicate_page(self):
        s = self.scheduler(blocks=5)
        a, b = [self.add(s, [1, 2, 3]) for _ in range(2)]
        c = self.add(s, [4, 5])
        first = self.first_decode(s)
        old = b.block_table[0]
        ahead = s.lookahead(first)
        fence = Mock()
        s.pending = pending(plan=ahead, ready=fence)
        s.postprocess(first, [21, 22, 23])
        self.assertEqual(a.block_table[0], b.block_table[0])
        self.assertEqual(s.kv.available_blocks, 0)
        # C crosses one step later. Its new page must wait for B's old mapping.
        fence.synchronize.side_effect = lambda: self.assertIn(old, s.kv.pool.used_ids)
        plan = s.lookahead(ahead)
        fence.synchronize.assert_called_once()
        self.assertEqual(plan.context_lens, [6, 6, 5])
        self.assertEqual(c.block_table[1], old)
        self.assertFalse(s.deferred_blocks)
        self.assertIsNone(s.pending.inputs)
        s.clear()
        self.assertFalse(s.kv.pool.used_ids)

    def test_reuse_until_page_then_refresh_and_handle_reorder(self):
        scheduler = self.scheduler()
        a = self.add(scheduler, [1], limit=10)
        b = self.add(scheduler, [2], limit=10)
        first = self.first_decode(scheduler)

        def advance(batch):
            plan = scheduler.lookahead(batch)
            scheduler.pending = pending(plan=plan, ready=Mock())
            scheduler.postprocess(batch, [31, 32])
            return plan

        with patch.object(
            scheduler.kv, "reserve", wraps=scheduler.kv.reserve
        ) as reserve:
            ahead = advance(first)
            self.assertTrue(ahead.advance_inputs)
            self.assertIs(advance(ahead), ahead)
            self.assertEqual(ahead.context_lens, [4, 4])
            self.assertEqual(a.num_cached_tokens, 3)
            reserve.assert_not_called()
            refreshed = advance(ahead)
            self.assertIsNot(refreshed, ahead)
            self.assertFalse(refreshed.advance_inputs)
            self.assertEqual(refreshed.page_rows, [0, 1])
            reserve.assert_called_once()
            self.assertEqual([len(s.block_table) for s in (a, b)], [2, 2])
            self.assertIs(advance(refreshed), refreshed)
            self.assertTrue(refreshed.advance_inputs)
            self.assertIsNone(refreshed.page_rows)
            scheduler.decode_slots.commit(reversed(scheduler.decode_batch))
            moved = advance(refreshed)
            self.assertEqual(moved.source_rows, [1, 0])
            self.assertFalse(moved.advance_inputs)

    def test_resident_plan_expires_before_known_finish(self):
        scheduler = self.scheduler(block_size=16)
        a = self.add(scheduler, [1], limit=4)
        b = self.add(scheduler, [2], limit=6)
        first = self.first_decode(scheduler)
        plan = scheduler.lookahead(first)
        scheduler.pending = pending(plan=plan, ready=Mock())
        scheduler.postprocess(first, [21, 22])
        self.assertIs(scheduler.lookahead(plan), plan)
        scheduler.postprocess(plan, [31, 32])
        next_plan = scheduler.lookahead(plan)
        self.assertEqual(next_plan.sequences, [b])
        self.assertEqual(next_plan.source_rows, [1])
        scheduler.pending = pending(plan=next_plan, ready=Mock())
        self.assertEqual(scheduler.postprocess(plan, [41, 42]), [a])
        self.assertEqual(a.num_completion_tokens, 4)
        scheduler.pending.ready.synchronize.assert_not_called()

    def test_prefill_and_mixed_never_start_lookahead(self):
        scheduler = self.scheduler()
        scheduler.max_num_seqs = 2
        self.add(scheduler, [1])
        prefill = scheduler.schedule()
        self.assertIsNone(scheduler.lookahead(prefill))
        scheduler.postprocess(prefill, [11])
        self.add(scheduler, [2])
        mixed = scheduler.schedule()
        self.assertEqual((mixed.num_decodes, mixed.num_samples), (1, 2))
        self.assertIsNone(scheduler.lookahead(mixed))

    def test_adaptive_wait_includes_resident_step_once(self):
        s = self.scheduler(block_size=32)
        self.assertTrue(s.adaptive_prefill)
        active = self.add(s, [1], limit=12)
        s.postprocess(s.schedule(), [11])
        arrival = self.add(s, [2, 3])
        first = s.schedule()
        self.assertTrue(first.decode_only)
        ahead = s.lookahead(first)
        self.assertIsNotNone(ahead)
        s.complete_pending(pending(ahead, Mock()))
        s.postprocess(first, [12])
        self.assertIsNone(s.lookahead(ahead))
        s.complete_pending()
        s.postprocess(ahead, [13])
        self.assertEqual(s.schedule().sequences, [active, arrival])

    def test_adaptive_mixed_step_can_fill_ready_and_admit_prefill(self):
        s = self.scheduler(block_size=32)
        s.max_decode_seqs = 1
        active = self.add(s, [1], limit=2)
        ready = self.add(s, [2])
        current = self.first_decode(s)
        waiting = [self.add(s, [i]) for i in (3, 4, 5)]
        self.assertIsNone(s.lookahead(current))
        self.assertEqual(s.postprocess(current, [12]), [active])
        self.assertEqual(s.schedule().sequences, [ready, *waiting])

    def test_wait_expires_at_ready_replacement_without_reserving_ahead(self):
        for adaptive in (True, False):
            with self.subTest(adaptive=adaptive):
                s = self.scheduler()
                s.adaptive_prefill = adaptive
                s.max_decode_seqs = 1
                exiting = self.add(s, [1], limit=3 if adaptive else 2)
                ready = self.add(s, [2] * 4)
                current = self.first_decode(s)
                waiting = self.add(s, [3])
                if adaptive:
                    ahead = s.lookahead(current)
                    self.assertIsNotNone(ahead)
                    s.complete_pending(pending(ahead, Mock()))
                    s.postprocess(current, [12])
                    current = ahead
                with patch.object(s.kv, "reserve", side_effect=AssertionError):
                    self.assertIsNone(s.lookahead(current))
                self.assertEqual(s.decode_ready_queue, (ready,))
                self.assertEqual(len(ready.block_table), 1)
                self.assertFalse(waiting.block_table)
                s.complete_pending()
                self.assertEqual(s.postprocess(current, [13]), [exiting])
                self.assertEqual(s.schedule().sequences, [ready, waiting])
                self.assertEqual(len(ready.block_table), 2)

    def test_preview_tier_counts_survivors_and_ready_replacements(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                s = self.scheduler(blocks=32, block_size=256)
                s.max_num_seqs = 32
                s.max_decode_seqs = 17
                s.max_num_batched_tokens = 4096
                self.add(s, [1], limit=2)
                for i in range(16 + int(replace)):
                    self.add(s, [2 + i], limit=8)
                first = self.first_decode(s)
                waiting = self.add(s, [100] * 768)
                # After the exit, 16 rows can defer this prompt (1024 budget).
                # A replacement keeps 17 rows, so a 512-token chunk is due.
                ahead = s.lookahead(first)
                self.assertEqual(ahead is None, replace)
                self.assertFalse(waiting.block_table)
                if ahead:
                    s.complete_pending(pending(ahead, Mock()))
                s.postprocess(first, [11] * 17)
                if ahead:
                    self.assertEqual(ahead.num_decodes, 16)
                    self.assertIsNone(s.lookahead(ahead))
                    s.complete_pending()
                    s.postprocess(ahead, [12] * 16)
                mixed = s.schedule()
                self.assertIs(mixed.sequences[-1], waiting)
                self.assertEqual(waiting.num_scheduled_tokens, 512 if replace else 768)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ZOSTest(unittest.TestCase):
    def setUp(self):
        engine = self.engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(
            num_kv_blocks=10,
            block_size=256,
            prefix_backend="radix",
            max_num_seqs=4,
            max_decode_seqs=None,
            max_num_batched_tokens=512,
            adaptive_prefill=True,
            enforce_eager=False,
            zos=True,
        )
        engine.device = torch.device("cuda:0")
        engine.dtype = torch.float16
        engine._closed = False
        engine.context_len = 256
        engine.block_size = 256
        engine.eos_token_id = -1
        engine.tokenizer = SimpleNamespace(decode=str)
        config = SimpleNamespace(
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            vocab_size=128,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            engine.model = Qwen3ForCausalLM(config).cuda().half().eval()
        engine.sampler = Sampler()
        engine._init_kv()
        self.addCleanup(engine.close)

    def test_shared_page_at_decode_boundary_survives_cancel_and_gpu_reset(self):
        engine = self.engine
        engine.host_cache = engine.kv.host = HostCache(
            KVTransfer(engine.model.kv_layout, 256, engine.dtype, engine.device),
            namespace="zos",
            slots=2,
        )
        seq = engine.add_request([3] * 255, SamplingParams(max_tokens=8))
        engine.step()
        self.assertEqual(engine.flush_cache()["host_writes"], 0)
        engine.step()
        self.assertIsNotNone(engine.scheduler.pending)
        self.assertEqual(seq.num_cached_tokens, 256)
        engine.scheduler.cancel(seq)
        engine.reset_kv()
        self.assertEqual(engine.cache_stats["host_writes"], 1)
        replay = engine.add_request(seq.token_ids[:256], SamplingParams(max_tokens=1))
        _, work = engine.step()
        self.assertEqual((work, replay.num_host_tokens), (1, 256))
        self.assertEqual(replay.token_ids, seq.token_ids)
        self.assertEqual(engine.flush_cache()["host_reads"], 1)

    def test_lookahead_stops_at_model_position_limit(self):
        engine = self.engine
        engine.context_len = 1024
        params = SamplingParams(max_tokens=16, ignore_eos=True)
        seq = engine.add_request([1] * 509, params)
        self.assertEqual(seq.max_tokens, 4)
        self.assertEqual(params.max_tokens, 16)
        while not engine.scheduler.is_finished:
            engine.step()
        self.assertEqual(seq.num_completion_tokens, 4)
        self.assertIsNone(engine.scheduler.pending)
        seq = engine.add_request([2] + [3] * 512, params)
        self.assertEqual(seq.token_ids, [3] * 512)
        engine.step()
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertTrue(engine.scheduler.is_finished)

    def test_adaptive_arrivals_and_chunks_match_sync(self):
        engine = self.engine
        s = engine.scheduler
        self.assertTrue(s.adaptive_prefill)

        def run(zos):
            engine.reset_kv()
            engine.zos = zos
            s.max_num_batched_tokens = 512
            main = engine.add_request(
                [1] * 253, SamplingParams(max_tokens=12, ignore_eos=True)
            )
            engine.step()
            s.max_num_batched_tokens = 10
            engine.step()
            self.assertEqual(s.pending is not None, zos)
            once = SamplingParams(max_tokens=1)
            arrivals = [engine.add_request([i] * i, once) for i in (2, 3)]
            self.assertEqual([engine.step()[1] for _ in range(2)], [1, 6])
            self.assertTrue(all(q.is_finished for q in arrivals))
            long = engine.add_request([4] * 25, once)
            self.assertEqual([engine.step()[1] for _ in range(3)], [10, 10, 8])
            self.assertTrue(long.is_finished)
            while not s.is_finished:
                engine.step()
            self.assertFalse(s.pending or engine.kv.pool.used_ids)
            return [q.token_ids[q.num_prompt_tokens :] for q in (main, *arrivals, long)]

        self.assertEqual(run(True), run(False))

    def test_graph_matches_sync_across_page_and_bucket_changes(self):
        engine = self.engine

        def run(enabled):
            engine.reset_kv()
            engine.zos = enabled
            seqs = [
                engine.add_request(prompt, SamplingParams(max_tokens=limit))
                for prompt, limit in [([1] * 254, 7), ([5, 6], 2), ([7] * 7, 6)]
            ]
            outputs, work = [], []
            while not engine.scheduler.is_finished:
                finished, count = engine.step()
                work.append(count)
                outputs.extend(tokens for _, tokens in finished)
                for s in seqs:
                    if not s.is_finished:
                        self.assertEqual(s.num_cached_tokens, s.num_tokens - 1)
            self.assertIsNone(engine.scheduler.pending)
            self.assertFalse(engine.kv.pool.used_ids)
            self.assertEqual(len(engine.kv.pool.cached_ids), 1)
            block = engine.kv.pool.blocks[next(iter(engine.kv.pool.cached_ids))]
            self.assertEqual(block.token_ids, tuple(seqs[0].token_ids[:256]))
            return work, outputs

        expected = run(False)
        with patch.object(
            engine.model_runner, "submit", wraps=engine.model_runner.submit
        ) as submit:
            self.assertEqual(run(True), expected)
            self.assertTrue(
                any(c.args[0].source_rows == [0, 2] for c in submit.call_args_list)
            )
        self.assertIn((4, 1, False), engine.model_runner.decode_graphs.graphs)
        self.assertIn((2, 2, False), engine.model_runner.decode_graphs.graphs)
        self.assertIn((2, 2, True), engine.model_runner.decode_graphs.graphs)

    def test_graph_appends_page_without_rebuilding_inputs(self):
        e = self.engine
        inputs = e.model_runner.decode_inputs
        inputs.context_pages = 2
        seqs = [
            e.add_request([i] * n, SamplingParams(max_tokens=7, ignore_eos=True))
            for i, n in enumerate([3, 255, 252], 1)
        ]
        e.step()
        with (
            patch.object(inputs, "build", wraps=inputs.build) as build,
            patch.object(inputs, "_upload", wraps=inputs._upload) as upload,
        ):
            e.step()
            pending = e.scheduler.pending
            self.assertEqual(pending.plan.page_rows, [1])
            self.assertEqual(upload.call_args.args[2:], (1, 2))
            self.assertIs(upload.call_args.args[1], inputs.updates)
            batch = pending.inputs
            page = seqs[1].block_table[1]
            self.assertEqual(batch.slot_mapping.tolist()[1], page * 256)
            self.assertEqual(batch.block_tables[1].tolist(), seqs[1].block_table)
            self.assertEqual(batch.cache_seqlens.tolist(), [5, 257, 254, 1])
            while not e.scheduler.is_finished:
                e.step()
            self.assertEqual(build.call_count, 1)
            # One full input followed by two one-word page updates.
            self.assertEqual(upload.call_count, 3)
        self.assertIn((4, 2, True), e.model_runner.decode_graphs.graphs)

    def test_graph_rebuilds_remapped_prefix_after_duplicate_decode(self):
        e = self.engine
        e.model_runner.decode_inputs.context_pages = 2
        params = SamplingParams(max_tokens=7, ignore_eos=True)
        prompt = [7] * 255

        def run(backend):
            e.reset_kv(backend)
            a, b = [e.add_request(prompt, params) for _ in range(2)]
            e.step()
            shared, old = a.block_table[0], b.block_table[0]
            self.assertNotEqual(shared, old)
            e.step()
            if backend == "radix":
                self.assertEqual(e.scheduler.deferred_blocks, [old])
                self.assertEqual(b.block_table[0], shared)
                self.assertIn(old, e.kv.pool.used_ids)
            e.step()
            if backend == "radix":
                self.assertIn(old, e.kv.pool.free_ids)
                pending = e.scheduler.pending
                self.assertEqual(pending.inputs.cache_seqlens.tolist(), [258, 258])
                self.assertEqual(
                    pending.inputs.block_tables.tolist(), [a.block_table, b.block_table]
                )
            while not e.scheduler.is_finished:
                e.step()
            self.assertFalse(e.kv.pool.used_ids)
            return a.token_ids, b.token_ids

        self.assertEqual(run("noop"), run("radix"))

    def test_patch_mixed_sampling_replacement_tail_and_page_boundary(self):
        def row(token, size, pages, **opts):
            return Sequence(
                [token] * size,
                block_size=256,
                block_table=pages,
                num_cached_tokens=size - 1,
                num_scheduled_tokens=1,
                **opts,
            )

        a = row(1, 256, [3], temperature=0.75, top_k=4)
        b = row(2, 7, [4])
        c = row(3, 6, [5])
        d = row(4, 257, [6, 7], temperature=0.8, top_k=2, top_p=0.8)
        fresh = row(0, 5, [9], temperature=0.5, min_p=0.2)
        inputs = self.engine.model_runner.decode_inputs
        inputs.context_pages = 2
        batch = inputs.build(ScheduledBatch([a, b, c, d], 4), decode_bucket=4)
        a.block_table.append(8)
        samples = torch.tensor([11, 12, 13, 14], device=self.engine.device)
        # Row zero crosses a page, row one gets a new request and row three
        # moves into row two. All samples still refer to the preceding batch.
        plan = ScheduledBatch([a, fresh, d], 3, source_rows=[0, -1, 3])
        with patch.object(inputs, "_layout", side_effect=AssertionError):
            patched = inputs.build(
                plan, decode_bucket=4, previous_batch=batch, previous_tokens=samples
            )
        expected = DecodeInputs(
            max_seqs=4, max_pages=2, device=self.engine.device
        ).build(plan, decode_bucket=4, previous_tokens=samples)
        self.assertEqual(patched.block_tables.data_ptr(), batch.block_tables.data_ptr())
        for attr in ("input_ids", "positions", "cache_seqlens", "slot_mapping"):
            torch.testing.assert_close(getattr(patched, attr), getattr(expected, attr))
        for attr in ("temperatures", "min_ps", "top_ps", "top_ks"):
            torch.testing.assert_close(
                getattr(patched, attr)[:3], getattr(expected, attr)[:3]
            )
        for i, seq in enumerate(plan.sequences):
            self.assertEqual(
                patched.block_tables[i, : len(seq.block_table)].tolist(),
                seq.block_table,
            )
        self.assertEqual(patched.sampling.groups, expected.sampling.groups)
        self.assertEqual(patched.sampling.order[:3].tolist(), [0, 2, 1])

    def test_middle_slot_replacement_matches_sync(self):
        engine = self.engine
        s = engine.scheduler
        s.max_decode_seqs = 3

        def run(zos, eos=None):
            engine.reset_kv()
            engine.zos = zos
            s.eos = -1
            a, b, c, d = seqs = [
                engine.add_request(
                    [1, 2], SamplingParams(max_tokens=7, ignore_eos=True)
                ),
                engine.add_request(
                    [3, 4], SamplingParams(max_tokens=3 if eos is None else 7)
                ),
                engine.add_request(
                    [5, 6], SamplingParams(max_tokens=7, ignore_eos=True)
                ),
                engine.add_request(
                    [7] * 256,
                    SamplingParams(
                        max_tokens=3, ignore_eos=True, temperature=0.8, top_k=1
                    ),
                ),
            ]
            engine.step()
            self.assertEqual(list(s.decode_ready_queue), [d])
            engine.step()
            if eos is not None:
                s.eos = eos
            self.assertEqual(engine.step(), ([(b.seq_id, b.token_ids[2:])], 3))
            if zos:
                if eos is not None:
                    # An unexpected EOS invalidates an already submitted row.
                    self.assertTrue(b.block_table)
                    self.assertEqual(s.deferred_free_queue, [(b, True)])
                    self.assertEqual(list(s.decode_batch), [a, c])
                    self.assertEqual(engine.step(), ([], 2))
                    self.assertFalse(b.block_table)
                    self.assertFalse(s.deferred_free_queue)
                self.assertEqual(s.pending.plan.source_rows, [0, -1, 2])
                self.assertEqual(list(s.decode_batch), [a, d, c])
                self.assertFalse(s.decode_ready_queue)
                self.assertEqual(d.num_completion_tokens, 1)
                self.assertEqual(len(d.block_table), 2)
            while not s.is_finished:
                engine.step()
            self.assertIsNone(s.pending)
            self.assertFalse(engine.kv.pool.used_ids)
            return [seq.token_ids[seq.num_prompt_tokens :] for seq in seqs]

        expected = run(False)
        self.assertEqual(run(True), expected)
        self.assertEqual(run(True, expected[1][-1]), expected)

    def test_cancel_reset_and_new_arrival(self):
        engine = self.engine
        a = engine.add_request([1, 2])
        b = engine.add_request([3, 4], SamplingParams(max_tokens=6))
        engine.step()
        self.assertIsNone(engine.scheduler.pending)
        engine.step()
        self.assertIsNotNone(engine.scheduler.pending)
        engine.scheduler.cancel(a)
        c = engine.add_request([5], SamplingParams(max_tokens=1))
        self.assertEqual(engine.step(), ([], 1))
        self.assertIsNone(engine.scheduler.pending)
        with patch.object(engine.model_runner, "submit", side_effect=AssertionError):
            out, work = engine.step()
        self.assertEqual((out[0][0], work), (c.seq_id, 2))
        self.assertEqual(a.num_completion_tokens, 2)
        self.assertEqual(b.num_completion_tokens, 4)
        self.assertIsNone(engine.scheduler.pending)
        engine.step()
        self.assertIsNotNone(engine.scheduler.pending)
        engine.reset_kv()
        self.assertIsNone(engine.scheduler.pending)
        self.assertFalse(engine.kv.pool.used_ids)
        self.assertEqual(engine.step(), ([], 0))

    def test_entire_pending_batch_cancelled_with_ready_replacements(self):
        engine = self.engine
        s = engine.scheduler
        s.max_decode_seqs = 2
        a, b, c, d = [
            engine.add_request([i], SamplingParams(max_tokens=5)) for i in range(4)
        ]
        engine.step()
        engine.step()
        s.cancel(a)
        s.cancel(b)
        self.assertEqual(s.deferred_free_queue, [(a, False), (b, False)])
        self.assertEqual(engine.step(), ([], 0))
        self.assertEqual(s.pending.plan.source_rows, [-1, -1])
        self.assertFalse(a.block_table or b.block_table)
        self.assertEqual(list(s.decode_batch), [c, d])
        while not s.is_finished:
            engine.step()
        self.assertEqual([q.num_completion_tokens for q in (a, b, c, d)], [2, 2, 5, 5])
        self.assertFalse(engine.kv.pool.used_ids)

    def test_reset_and_submission_error_reclaim_pending_pages(self):
        engine = self.engine
        s = engine.scheduler
        for fail in (False, True):
            a = engine.add_request([1, 2])
            b = engine.add_request([3, 4])
            engine.step()
            engine.step()
            s.cancel(a)
            self.assertTrue(s.deferred_free_queue)
            if fail:
                with (
                    patch.object(
                        engine.model_runner,
                        "submit",
                        side_effect=RuntimeError("submit failed"),
                    ),
                    self.assertRaisesRegex(RuntimeError, "submit failed"),
                ):
                    engine.step()
                self.assertFalse(a.block_table)
                self.assertTrue(b.block_table)
                self.assertFalse(s.deferred_free_queue)
            engine.reset_kv()
            self.assertFalse(a.block_table or b.block_table)
            self.assertFalse(s.deferred_free_queue)
            self.assertIsNone(s.pending)
            self.assertFalse(engine.kv.pool.used_ids)

    def test_eos_after_submission_keeps_only_surviving_rows(self):
        engine = self.engine
        # Resolve the actual greedy EOS ID with the same input shape.
        engine.zos = False
        ref = engine.add_request([3, 5])
        engine.add_request([4, 6])
        for _ in range(3):
            engine.step()
        engine.reset_kv()
        engine.zos = True
        a = engine.add_request([3, 5])
        b = engine.add_request([4, 6], SamplingParams(ignore_eos=True, max_tokens=5))
        engine.step()
        engine.step()
        plan = engine.scheduler.pending.plan
        engine.scheduler.eos = ref.last_token
        out, work = engine.step()
        self.assertEqual((out, work), ([(a.seq_id, ref.token_ids[2:])], 2))
        self.assertIs(engine.scheduler.pending.plan, plan)
        self.assertTrue(a.block_table)
        self.assertEqual(engine.step(), ([], 1))
        self.assertFalse(a.block_table)
        self.assertEqual(engine.scheduler.pending.plan.source_rows, [1])
        self.assertEqual(a.num_completion_tokens, 3)
        while not b.is_finished:
            engine.step()
        self.assertEqual(b.num_completion_tokens, 5)
        self.assertFalse(engine.kv.pool.used_ids)

    def test_chunked_top_k_and_full_prefix_replay(self):
        engine = self.engine
        engine.scheduler.max_num_batched_tokens = 128
        prompt = [1] * 256
        sp = SamplingParams(max_tokens=4, temperature=0.8, top_k=1)
        first = engine.add_request(prompt, sp)
        self.assertEqual(engine.step(), ([], 128))
        self.assertEqual(first.num_completion_tokens, 0)
        self.assertIsNone(engine.scheduler.pending)
        while not first.is_finished:
            engine.step()
        other = engine.add_request(prompt, sp)
        self.assertEqual(engine.step(), ([], 1))
        self.assertIsNone(engine.scheduler.pending)
        self.assertEqual(engine.last_num_cached_tokens, 256)
        while not other.is_finished:
            engine.step()
        self.assertEqual(other.token_ids, first.token_ids)

    def test_eager_stable_sampling_reuses_inputs(self):
        engine = self.engine
        engine.model_runner.optimized = False

        def run(enabled):
            engine.zos = enabled
            engine.reset_kv()
            requests = [
                engine.add_request([5, 2], SamplingParams(max_tokens=7)),
                engine.add_request(
                    [4, 6, 8], SamplingParams(max_tokens=7, temperature=0.8, top_k=1)
                ),
            ]
            while not engine.scheduler.is_finished:
                engine.step()
            return [s.token_ids for s in requests]

        expected = run(False)
        inputs = engine.model_runner.decode_inputs
        with patch.object(inputs, "build", wraps=inputs.build) as build:
            self.assertEqual(run(True), expected)
            self.assertEqual(build.call_count, 1)
