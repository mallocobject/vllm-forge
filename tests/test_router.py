import random
import unittest
from unittest.mock import patch

from src.data import RoutePlan
from src.router import PrefixDirectory, PrefixRouter


class DirectoryTest(unittest.TestCase):
    def test_deduplicate_pages_and_remove_only_the_evicted_gpu(self):
        directory = PrefixDirectory(3)
        keys = [b"a", b"b", b"c"]
        for rank in (0, 2, 2):
            directory.update(rank, dict.fromkeys(keys, True))
        directory.update(1, {b"b": True})
        self.assertEqual(directory.resident, {b"a": 5, b"b": 7, b"c": 5})
        self.assertEqual(directory.match(keys), [3, 0, 3])
        for _ in range(2):
            directory.update(2, {b"b": False})
        self.assertEqual(directory.match(keys), [3, 0, 1])
        self.assertEqual(directory.counts, [3, 1, 2])
        directory.update(0, {b"a": False})
        directory.update(2, {b"a": False})
        self.assertNotIn(b"a", directory.resident)
        self.assertEqual(directory.match(keys), [0, 0, 0])
        directory.reset()
        self.assertEqual(directory.resident, {})
        self.assertEqual(directory.counts, [0, 0, 0])

    def test_randomized_membership_matches_independent_sets_across_word_boundary(self):
        rng = random.Random(101)
        keys = [bytes([i]) for i in range(10)]
        ranks = 67
        directory = PrefixDirectory(ranks)
        reference = [set() for _ in range(ranks)]
        for _ in range(300):
            rank = rng.randrange(ranks)
            changes = {key: rng.random() < 0.8 for key in rng.sample(keys, 5)}
            for key, present in changes.items():
                if present:
                    reference[rank].add(key)
                else:
                    reference[rank].discard(key)
            directory.update(rank, changes)
            query = rng.sample(keys, rng.randrange(11))
            expected = [
                next(
                    (i for i, key in enumerate(query) if key not in cached), len(query)
                )
                for cached in reference
            ]
            self.assertEqual(directory.match(query), expected)
            self.assertEqual(directory.counts, list(map(len, reference)))


class RoutingTest(unittest.TestCase):
    def test_restore_budget_does_not_discount_prefill_at_dispatch(self):
        router = PrefixRouter([8, 8], 4, host_slots=3)
        keys = [b"a", b"b", b"c"]
        for value in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "max_restore_pages"):
                router.assign(0, keys, 13, 1, max_restore_pages=value)
        zero = router.assign(0, keys, 13, 1, max_restore_pages=0)
        self.assertEqual(zero.plan, RoutePlan(0, 0, 0))
        partial = router.assign(1, keys, 13, 1, max_restore_pages=1)
        self.assertEqual(partial.plan, RoutePlan(1, 0, 1))
        self.assertEqual((zero.prefill_tokens, partial.prefill_tokens), (13, 13))
        self.assertEqual(router.queued_prefill, [13, 13])
        router.update(1, {1: 0}, {b"a": True}, active_decodes=1)
        local = router.assign(2, keys, 13, 1, rank=1, max_restore_pages=10)
        self.assertEqual(local.plan, RoutePlan(1, 1, 2))
        self.assertEqual((local.active_decodes, local.prefill_tokens), (1, 9))
        self.assertEqual(router.queued_prefill, [13, 9])

    def test_changing_host_capacity_cannot_change_rank_or_score(self):
        keys = [b"a", b"b", b"c"]
        for slots in (0, 1, 2, 32):
            router = PrefixRouter([8, 8], 4, host_slots=slots)
            router.update(1, {}, {b"a": True, b"b": True})
            router.assign(0, [], 1, 20, rank=1)
            router.update(1, {0: 0}, {}, active_decodes=1)
            pick = router.assign(1, keys, 13, 1)
            self.assertEqual((pick.rank, pick.local_tokens, pick.score), (1, 8, 10))
            self.assertEqual(pick.restore_pages, int(slots >= 3))

    def test_projection_tracks_partial_prefill_decode_and_replay(self):
        router = PrefixRouter([16, 16], 4)
        first = router.assign(0, [], 9, 50, rank=1)
        self.assertEqual((first.rank, first.score), (1, 9))
        # The output limit is only an admission bound, not 50 queued tokens.
        self.assertEqual(router.queued_prefill, [0, 9])
        self.assertEqual(router.batch_size, [0, 1])
        router.update(1, {0: 5}, {})
        second = router.assign(1, [], 3, 1, rank=1)
        self.assertEqual(second.queued_prefill_tokens, 5)
        self.assertEqual(second.score, (5 + 3) * 2)
        router.update(1, {0: 0, 1: 0}, {})
        self.assertEqual(router.queued_prefill, [0, 0])
        self.assertEqual(router.batch_size, [0, 2])
        # Replay can put a decoding request back into the Prefill queue.
        router.update(1, {0: 12}, {})
        router.finish(1, 0)
        router.finish(1, 1)
        self.assertEqual(router.queued_prefill, [0, 0])
        self.assertEqual(router.batch_size, [0, 0])

    def test_projected_product_can_override_either_load_indicator(self):
        router = PrefixRouter([16, 16], 4)
        router.assign(0, [], 6, 1, rank=0)
        for ident in range(1, 4):
            router.assign(ident, [], 1, 16, rank=1)
            router.update(1, {ident: 0}, {})
        # GPU 0 has fewer requests but (6+4)*2 > (0+4)*4.
        short = router.assign(4, [], 4, 1)
        self.assertEqual((short.rank, short.score), (1, 16))
        router.finish(1, 4)
        # GPU 1 has less queued Prefill but (6+12)*2 < (0+12)*4.
        long = router.assign(5, [], 12, 1)
        self.assertEqual((long.rank, long.score), (0, 36))

    def test_capacity_rank_zero_output_and_burst_reservations(self):
        router = PrefixRouter([1, 2], 4)
        for rank in (True, -1, 2, 0):
            with self.assertRaises(ValueError):
                router.assign(1, [], 4, 2, rank)
        with self.assertRaises(ValueError):
            router.assign(1, [], 8, 2)
        self.assertEqual(router.assign(1, [], 11, 0).prefill_tokens, 0)
        router.finish(0, 1)
        self.assertEqual(router.batch_size, [0, 0])
        self.assertEqual(router.queued_prefill, [0, 0])
        self.assertEqual(router.assign(2, [], 4, 2).rank, 1)
        self.assertEqual(router.assign(3, [], 3, 1).rank, 0)
        self.assertEqual(router.assign(4, [], 4, 1, rank=0).rank, 0)

    def test_local_match_stops_at_first_gap_and_handles_eviction_and_reset(self):
        router = PrefixRouter([8, 8], 4)
        keys = [b"a", b"b", b"c"]
        router.update(1, {}, {b"a": True, b"c": True})
        first = router.assign(1, keys, 12, 1)
        self.assertEqual((first.rank, first.local_tokens, first.score), (1, 4, 8))
        router.finish(1, 1)
        router.update(1, {}, {b"b": True})
        hit = router.assign(2, keys, 12, 1)
        self.assertEqual((hit.rank, hit.local_tokens, hit.prefill_tokens), (1, 12, 1))
        router.finish(1, 2)
        router.update(1, {}, {b"a": False})
        self.assertEqual(router.assign(3, keys, 12, 1).local_tokens, 0)
        router.finish(0, 3)
        router.reset()
        self.assertEqual(router.directory.resident, {})

    def test_hotspot_requires_excess_popularity_and_consecutive_wins(self):
        router = PrefixRouter([8, 8], 4)
        keys = [b"a", b"b"]
        router.update(1, {}, dict.fromkeys(keys, True))
        # Two cold arrivals keep the initial popularity at or below coverage.
        for ident in (0, 1):
            rank = router.assign(ident, [], 1, 1).rank
            router.finish(rank, ident)
        for ident in (2, 3, 4):
            # Force sustained Decode load, with no queued Prefill.
            self.assertEqual(router.assign(ident, keys, 9, 1).rank, 1)
            router.update(1, {ident: 0}, {})
        # The second win after the alarm diverts one request to a lighter peer.
        pick = router.assign(5, keys, 9, 1)
        self.assertTrue(pick.hotspot)
        self.assertEqual(pick.rank, 0)
        stats = router.stats()
        self.assertEqual(stats[0]["hotspot_redirects"], 1)
        self.assertEqual(stats[1]["hotspot_redirects"], 0)
        self.assertEqual(stats[1]["l1_pages"], 2)
        self.assertEqual(router.assign(6, keys, 9, 1, rank=1).rank, 1)

    def test_hot_burst_balances_without_assuming_an_unconfirmed_l1_or_l2_hit(self):
        keys = [b"a", b"b", b"c", b"d"]
        for slots in (0, 2, 8):
            router = PrefixRouter([20, 20], 256, host_slots=slots)
            router.update(1, {}, dict.fromkeys(keys, True))
            jobs = [router.assign(i, keys, 1056, 8) for i in range(8)]
            self.assertEqual([j.rank for j in jobs], [1, 1, 0, 0, 1, 0, 1, 0])
            self.assertEqual(router.directory.match(keys), [0, 4])
            self.assertEqual(router.queued_prefill, [4 * 1056, 4 * 32])
            self.assertEqual(router.batch_size, [4, 4])
            self.assertEqual(router.stats()[0]["hotspot_redirects"], 4)
            for i, job in enumerate(jobs):
                if job.rank == 0:
                    self.assertTrue(job.hotspot)
                    self.assertEqual(job.local_pages, 0)
                router.finish(job.rank, i)
            self.assertFalse(router.policy._bursts)

    def test_hot_burst_does_not_ignore_progress_unrelated_work_or_long_suffixes(self):
        keys = [b"a", b"b", b"c", b"d"]
        for event in ("partial", "unrelated", "longer", "expired"):
            with (
                self.subTest(event=event),
                patch("src.router.policy.time.monotonic", return_value=1) as now,
            ):
                router = PrefixRouter([20, 20], 256)
                router.update(1, {}, dict.fromkeys(keys, True))
                for i in range(3):
                    job = router.assign(i, keys, 1056, 8)
                self.assertTrue(job.hotspot)
                self.assertEqual(job.rank, 0)
                if event == "partial":
                    router.update(0, {2: 512}, {})
                elif event == "unrelated":
                    router.assign(3, [], 10, 8, rank=0)
                    router.assign(4, keys, 1056, 8, rank=1)
                elif event == "expired":
                    now.return_value = 62
                tokens = 1025 if event == "longer" else 1056
                self.assertEqual(router.assign(5, keys, tokens, 8).rank, 1)

    def test_hotspot_does_not_move_idle_sessions_or_outlive_window(self):
        router = PrefixRouter([8, 8], 4)
        router.update(1, {}, {b"a": True})
        with patch("src.router.policy.time.monotonic", return_value=1):
            for ident in range(20):
                picked = router.assign(ident, [b"a"], 5, 1)
                self.assertEqual(picked.rank, 1)
                router.finish(1, ident)
            self.assertLessEqual(len(router.policy.recent), 16)
        router.assign(21, [], 1, 1, rank=1)
        with patch("src.router.policy.time.monotonic", return_value=62):
            self.assertEqual(router.assign(22, [b"a"], 5, 1).rank, 1)

    def test_hotspot_does_not_force_a_peer_with_a_long_prefill_queue(self):
        router = PrefixRouter([16, 16], 4)
        router.update(1, {}, {b"a": True})
        router.assign(0, [], 60, 1, rank=0)
        for ident in (1, 2, 3):
            picked = router.assign(ident, [b"a"], 5, 1)
            self.assertEqual(picked.rank, 1)
            router.update(1, {ident: 0}, {})
        router.update(0, {0: 0}, {})
        self.assertTrue(router.assign(4, [b"a"], 5, 1).hotspot)
