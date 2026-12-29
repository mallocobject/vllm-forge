import unittest
from collections import deque

from src.control import SchedulingPolicy
from src.data import Sequence, SequenceStatus


class SchedulingPolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = SchedulingPolicy()
        self.queue = deque([Sequence.from_prompt([1], block_size=256)])

    def plan(self, decodes=8, slots=24, tokens=4096, *, ahead=False):
        return self.policy.plan_prefill(
            self.queue,
            decodes=decodes,
            max_tokens=tokens,
            free_slots=slots,
            ahead=ahead,
        )

    def test_capacity_and_mixed_limits(self):
        for decodes, slots, tokens, budget, limit in (
            (0, 32, 4096, 4096, 32),
            (16, 16, 4096, 1024, 8),
            (17, 15, 4096, 512, 8),
            (17, 2, 20, 3, 2),
        ):
            with self.subTest(decodes=decodes, slots=slots):
                plan = self.plan(decodes, slots, tokens)
                self.assertEqual((plan.budget, plan.limit), (budget, limit))
        self.assertIsNone(self.plan(slots=0))
        self.assertIsNone(self.plan(tokens=8))
        self.queue.clear()
        self.assertIsNone(self.plan())

    def test_preview_projects_exactly_one_commit_and_never_consumes_it(self):
        self.policy.commit(decode_only=False, backlog=False)
        for _ in range(3):
            self.assertIsNone(self.plan())
            self.assertIsNone(self.plan(ahead=True))
        self.policy.commit(decode_only=True, backlog=True)
        predicted = self.plan(ahead=True)
        self.assertIsNotNone(predicted)
        self.assertEqual(self.plan(ahead=True), predicted)
        self.assertIsNone(self.plan())
        self.policy.commit(decode_only=True, backlog=True)
        self.assertEqual(self.plan(), predicted)

    def test_no_coalescing_for_backlog_replay_partial_or_idle_decode(self):
        self.policy.commit(decode_only=False, backlog=True)
        self.assertIsNotNone(self.plan())
        self.policy.commit(decode_only=False, backlog=False)
        self.assertIsNotNone(self.plan(decodes=0))
        self.assertIsNone(self.plan())
        seq = self.queue[0]
        seq.status = SequenceStatus.PREFILL
        self.assertIsNotNone(self.plan())
        seq.status = SequenceStatus.WAITING
        seq.append_token(7)
        self.assertIsNotNone(self.plan())

    def test_small_requests_can_fill_token_or_slot_budget(self):
        self.policy.commit(decode_only=False, backlog=False)
        self.queue.append(Sequence.from_prompt([2, 3], block_size=256))
        self.assertIsNone(self.plan())
        self.assertIsNotNone(self.plan(slots=2))
        self.assertIsNotNone(self.plan(tokens=11))
        self.queue.extend(Sequence.from_prompt([i], block_size=256) for i in (4, 5))
        self.assertIsNotNone(self.plan())

    def test_reset_and_nonadaptive_mode(self):
        self.policy.commit(decode_only=False, backlog=False)
        self.assertIsNone(self.plan())
        self.policy.reset()
        self.assertIsNotNone(self.plan())
        self.policy = SchedulingPolicy(adaptive_prefill=False)
        self.policy.commit(decode_only=False, backlog=False)
        plan = self.plan()
        self.assertEqual((plan.budget, plan.limit), (4096 - 8, 1))
        self.assertEqual(self.plan(ahead=True), plan)
        self.assertEqual(self.plan(decodes=0).limit, 24)
