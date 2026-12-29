import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from src.control import Scheduler
from src.control.dp.router import PrefixRouter
from src.data import RoutePlan
from src.data.cache.page_store import PageIndex, PageStore
from tests.cache_fixture import CacheTestCase, prompt


class RoutingTest(unittest.TestCase):
    def test_restore_budget_caps_prediction_and_is_reserved_before_dispatch(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        host = PageStore(directory, 3, 64, host=True)
        self.addCleanup(host.close)
        router = PrefixRouter([8, 8], 4, host)
        keys = [b"a", b"b", b"c"]
        for i, key in enumerate(keys):
            page = host.reserve(key, i + 1, 1, keys[i - 1] if i else None)
            host.publish(page)
            page.close()
        for value in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "max_restore_pages"):
                router.assign(0, keys, 13, 1, max_restore_pages=value)
        with patch.object(host, "contains", wraps=host.contains) as probe:
            zero = router.assign(0, keys, 13, 1, max_restore_pages=0)
            self.assertEqual(zero.plan, RoutePlan(0, 0, 0))
            self.assertEqual((zero.host_tokens, zero.prefill_tokens), (0, 13))
            probe.assert_not_called()
            partial = router.assign(1, keys, 13, 1, max_restore_pages=1)
            self.assertEqual(partial.plan, RoutePlan(1, 0, 1))
            self.assertEqual((partial.host_tokens, partial.prefill_tokens), (4, 9))
            probe.assert_called_once_with(b"a")  # Both candidates share the probe.
        self.assertEqual(router.queued_prefill, [13, 9])
        router.update(1, {1: 0}, {b"a": True}, active_decodes=1)
        local = router.assign(2, keys, 13, 1, rank=1, max_restore_pages=10)
        self.assertEqual(local.plan, RoutePlan(1, 1, 2))
        self.assertEqual((local.active_decodes, local.host_tokens), (1, 8))

    def test_plan_never_charges_unready_host_or_disk_pages_as_hits(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        host = PageStore(directory, 1, 64, host=True)
        self.addCleanup(host.close)
        router = PrefixRouter([8], 4, host, disk_slots=1)
        lease = host.reserve(b"a", 1, 1)
        self.addCleanup(lease.close)
        route = router.assign(0, [b"a", b"b", b"c"], 12, 1)
        self.assertEqual(route.plan, RoutePlan(0, 0, 2))
        self.assertEqual((route.host_tokens, route.prefill_tokens), (0, 12))
        host.publish(lease)
        route = router.assign(1, [b"a", b"b", b"c"], 12, 1)
        self.assertEqual((route.host_tokens, route.prefill_tokens), (4, 8))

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
        self.assertEqual(router.directory.cached, [set(), set()])

    def test_prefer_local_when_idle_and_restore_ready_l2_on_idle_peer(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        host = PageStore(directory, 2, 64, host=True)
        self.addCleanup(host.close)
        reader = PageIndex(directory)
        self.addCleanup(reader.close)
        router = PrefixRouter([8, 8], 4, reader)
        keys = [b"a", b"b"]
        router.update(1, {}, {k: True for k in keys})
        first = host.reserve(b"a", 1, 1)
        host.publish(first)
        first.close()
        second = host.reserve(b"b", 2, 1, b"a")
        self.addCleanup(second.close)
        busy = router.assign(0, [], 1, 20, rank=1)
        router.update(1, {0: 0}, {})
        # An unfinished upload is a miss. (0+1)*2 beats (0+5)*1.
        partial = router.assign(1, keys, 9, 1)
        self.assertEqual((partial.rank, partial.score), (1, 2))
        router.finish(1, 1)
        host.publish(second)
        second.close()
        # Once L2 is ready the same peer now needs one query: (0+1)*1.
        shared = router.assign(2, keys, 9, 1)
        self.assertEqual(
            (shared.rank, shared.local_tokens, shared.host_tokens), (0, 0, 8)
        )
        self.assertFalse(shared.hotspot)
        router.finish(0, 2)
        router.finish(busy.rank, 0)
        local = router.assign(3, keys, 9, 1)
        self.assertEqual((local.rank, local.local_tokens, local.host_tokens), (1, 8, 0))
        # A routing probe must not pin, write or refresh the L2 slots.
        self.assertEqual(list(host._records["touched"]), [1, 1])
        self.assertFalse(reader._records.flags.writeable)
        replaced = host.reserve(b"other", 1, 2)
        host.publish(replaced)
        replaced.close()
        self.assertFalse(reader.contains(b"b"))

    def test_bridge_missing_l2_parent_with_local_page(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        host = PageStore(directory, 3, 64, host=True)
        self.addCleanup(host.close)
        page = host.reserve(b"b", 2, 1, b"a")
        host.publish(page)
        page.close()
        router = PrefixRouter([8, 8], 4, host)
        router.update(1, {}, {b"a": True})
        pick = router.assign(0, [b"a", b"b", b"c"], 13, 1)
        self.assertEqual(
            (pick.rank, pick.local_tokens, pick.host_tokens, pick.score), (1, 4, 4, 5)
        )

    def test_hotspot_requires_excess_popularity_and_consecutive_wins(self):
        router = PrefixRouter([8, 8], 4)
        keys = [b"a", b"b"]
        router.update(1, {}, {k: True for k in keys})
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
        self.assertEqual(router.assign(6, keys, 9, 1, rank=1).rank, 1)

    def test_hotspot_does_not_move_idle_sessions_or_outlive_window(self):
        router = PrefixRouter([8, 8], 4)
        router.update(1, {}, {b"a": True})
        with patch("src.control.dp.policy.time.monotonic", return_value=1):
            for ident in range(20):
                picked = router.assign(ident, [b"a"], 5, 1)
                self.assertEqual(picked.rank, 1)
                router.finish(1, ident)
            self.assertLessEqual(len(router.policy.recent), 16)
        router.assign(21, [], 1, 1, rank=1)
        with patch("src.control.dp.policy.time.monotonic", return_value=62):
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


class RoutingAdmissionTest(CacheTestCase):
    def test_live_request_can_share_a_page_as_soon_as_its_backup_completes(self):
        src, peer = self.manager(), self.manager()
        scheduler = Scheduler(
            src, max_num_seqs=2, max_num_batched_tokens=8, eos_token_id=-1
        )
        reader = PageIndex(src.host.store.directory)
        self.addCleanup(reader.close)
        router = PrefixRouter([8, 8], 4, reader)
        pages = src.track_prefix_changes()
        progress = {}
        scheduler.on_prefill_progress = progress.__setitem__
        seq = prompt(5)
        keys = seq.storage_keys()
        router.assign(seq.seq_id, keys, 5, 2, rank=1)
        scheduler.add(seq)
        started, resume, ready = threading.Event(), threading.Event(), threading.Event()
        publish = src.host.store.publish

        def delayed_publish(lease):
            started.set()
            if not resume.wait(5):
                raise TimeoutError("Prefill blocked on the backup thread")
            publish(lease)
            ready.set()

        with patch.object(src.host.store, "publish", delayed_publish):
            try:
                scheduler.postprocess(scheduler.schedule(), [42])
                self.assertTrue(started.wait(5))
                router.update(1, progress, pages)
                self.assertFalse(reader.contains(keys[0]))
                self.assertEqual(router.directory.cached[1], set(keys))
                self.assertEqual(router.queued_prefill, [0, 0])
            finally:
                resume.set()
            self.assertTrue(ready.wait(5))
        self.assertFalse(seq.is_finished)
        incoming = prompt(5)
        route = router.assign(incoming.seq_id, keys, 5, 2)
        self.assertEqual((route.rank, route.host_tokens), (0, 4))
        peer.allocate(incoming)
        self.assertEqual(incoming.num_host_tokens, 4)
        peer.deallocate(incoming)
        scheduler.cancel(seq)

    def test_l2_eviction_after_routing_falls_back_to_prefill(self):
        src, dest = self.manager(slots=1), self.manager(slots=1)
        self.populate(src, prompt(4))
        directory = PageIndex(src.host.store.directory)
        self.addCleanup(directory.close)
        router = PrefixRouter([8, 8], 4, directory)
        seq = prompt(5)
        route = router.assign(seq.seq_id, seq.storage_keys(), seq.num_tokens, 1)
        seq.route_plan = route.plan
        self.assertEqual((route.host_tokens, route.prefill_tokens), (4, 1))
        # The prediction neither locks the slot nor binds the worker to it.
        self.populate(src, prompt([9] * 4), base=99)
        scheduler = Scheduler(
            dest, max_num_seqs=1, max_num_batched_tokens=8, eos_token_id=-1
        )
        scheduler.add(seq)
        batch = scheduler.schedule()
        self.assertEqual((seq.num_host_tokens, seq.num_prefix_tokens), (0, 0))
        self.assertEqual(batch.num_tokens, 5)
        self.assertEqual(dest.host.reads, 0)
        scheduler.cancel(seq)

    def test_worker_can_restore_a_page_published_while_queued(self):
        src, dest = self.manager(), self.manager()
        reader = PageIndex(src.host.store.directory)
        self.addCleanup(reader.close)
        router = PrefixRouter([8, 8], 4, reader)
        seq = prompt(9)
        route = router.assign(
            seq.seq_id,
            seq.storage_keys(),
            seq.num_tokens,
            1,
            rank=1,
            max_restore_pages=1,
        )
        seq.route_plan = route.plan
        self.assertEqual((route.host_tokens, route.prefill_tokens), (0, 9))
        self.populate(src, prompt(9))
        dest.allocate(seq)
        self.assertEqual((seq.num_host_tokens, seq.num_restored_pages), (4, 1))
