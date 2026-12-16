import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.engine.scheduler import Scheduler
from src.kv import KVManager, Sequence
from src.sampler import SamplingParams


class SchedulerTest(unittest.TestCase):
    def make_scheduler(self, *, budget=8, slots=4, blocks=16):
        attn = SimpleNamespace(num_key_value_heads=1, head_dim=4)
        layer = SimpleNamespace(self_attn=attn)
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        kv = KVManager(
            model,
            num_blocks=blocks,
            block_size=4,
            prefix_backend="hash",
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
            chained_hashes=True,
            sampling=SamplingParams(max_tokens=limit),
        )
        self.scheduler.add(seq)
        return seq

    def step(self):
        prefills, decodes = self.scheduler.schedule()
        chunks = [s.num_scheduled_tokens for s in prefills]
        self.scheduler.postprocess(decodes, [42] * len(decodes), is_prefill=False)
        self.scheduler.postprocess(prefills, [42] * len(prefills), is_prefill=True)
        return len(decodes), chunks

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

    def test_shared_prefix_is_reused_when_pool_is_full(self):
        self.make_scheduler(blocks=2)
        first = self.add(5, limit=2)
        self.assertEqual(self.step(), (0, [5]))
        shared = self.add(4, limit=1)
        prefills, decodes = self.scheduler.schedule()
        self.assertEqual((prefills, decodes), ([shared], [first]))
        self.assertEqual(shared.block_table, first.block_table[:1])
        self.scheduler.postprocess(decodes, [42], is_prefill=False)
        self.scheduler.postprocess(prefills, [42], is_prefill=True)
        self.assertFalse(self.scheduler.kv.pool.used_ids)
