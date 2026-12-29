import multiprocessing as mp
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from src.data.cache.page_store import PageStore


def abandon_write(directory, started, resume):
    store = PageStore(directory, 2, 64, host=True)
    lease = store.reserve(b"incomplete", 1, 10)
    os.pwrite(store.fd, b"partial data", lease.slot * 64)
    started.set()
    if not resume.wait(timeout=15):
        os._exit(1)
    os._exit(0)  # Simulate an abrupt worker exit without releasing its lease.


class PageStoreTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def store(self, slots=2):
        store = PageStore(self.directory, slots, 64, host=True)
        self.addCleanup(store.close)
        return store

    def put(self, store, key, touched, parent=None):
        lease = store.reserve(key, 1 if parent is None else 2, touched, parent)
        self.assertIsNotNone(lease)
        store.publish(lease)
        lease.close()

    def test_one_writer_multiple_readers_and_no_partial_hits(self):
        first, second = self.store(1), self.store(1)
        writer = first.reserve(b"a", 1, 1)
        self.addCleanup(writer.close)
        self.assertIsNone(second.reserve(b"a", 1, 2))
        self.assertIsNone(second.reserve(b"b", 1, 2))
        self.assertEqual(second.acquire([b"a"]), [])
        first.publish(writer)
        reader = second.acquire([b"a"])[0]
        self.addCleanup(reader.close)
        self.assertIsNone(second.reserve(b"a", 1, 3))
        self.assertIsNone(second.reserve(b"b", 1, 3))
        writer.close()
        self.assertIsNone(first.reserve(b"b", 1, 4))
        reader.close()
        self.put(first, b"b", 5)
        self.assertFalse(second.contains(b"a"))
        self.assertTrue(second.contains(b"b"))
        self.assertEqual(second.acquire([b"missing", b"b"]), [])

    def test_lookup_is_independent_of_allocation_and_an_unrelated_writer(self):
        writer, reader = self.store(), self.store()
        key = b"\0" * 32
        self.put(writer, key, 1)
        pending = writer.reserve(b"other", 1, 2)
        self.addCleanup(pending.close)
        with ThreadPoolExecutor(1) as pool, writer._allocator():
            leases = pool.submit(reader.acquire, [key, b"other"]).result(timeout=2)
        self.assertEqual([lease.key for lease in leases], [key])
        leases[0].close()
        self.assertFalse(reader.contains(b"\0" * 31))

    def test_different_writers_can_finish_in_reverse_order(self):
        first, second = self.store(), self.store()
        a = first.reserve(b"a", 1, 1)
        b = second.reserve(b"b", 1, 2)
        self.assertNotEqual(a.slot, b.slot)
        second.publish(b)
        b.close()
        self.assertTrue(first.contains(b"b"))
        self.assertFalse(second.contains(b"a"))
        first.publish(a)
        a.close()
        self.assertTrue(second.contains(b"a"))

    def test_reclaim_interrupted_write_before_evicting_ready_data(self):
        store = self.store()
        self.put(store, b"valid", 1)
        ctx = mp.get_context("spawn")
        started, resume = ctx.Event(), ctx.Event()
        worker = ctx.Process(
            target=abandon_write, args=(self.directory, started, resume)
        )
        worker.start()
        try:
            self.assertTrue(started.wait(timeout=60))
            # The worker holds an unfinished slot. Other processes can
            # still read and replace a different slot before it exits.
            self.assertEqual(store.acquire([b"incomplete"]), [])
            self.assertTrue(store.contains(b"valid"))
            self.put(store, b"concurrent", 11)
        finally:
            resume.set()
            worker.join(timeout=10)
            if worker.is_alive():
                worker.kill()
                worker.join()
            code = worker.exitcode
            worker.close()
        self.assertEqual(code, 0)
        self.assertEqual(store.acquire([b"incomplete"]), [])
        self.put(store, b"next", 12)
        self.assertTrue(store.contains(b"concurrent"))
        self.assertTrue(store.contains(b"next"))

    def test_evict_oldest_leaf_even_when_parent_is_older(self):
        store = self.store()
        self.put(store, b"root", 1)
        self.put(store, b"first", 2, b"root")
        self.put(store, b"second", 3, b"root")
        self.assertTrue(store.contains(b"root"))
        self.assertFalse(store.contains(b"first"))
        self.put(store, b"other", 4)
        self.assertTrue(store.contains(b"root"))
        self.assertFalse(store.contains(b"second"))
        self.put(store, b"other-child", 5, b"other")
        self.assertFalse(store.contains(b"root"))
        self.assertTrue(store.contains(b"other"))

    def test_no_room_for_child_never_drops_its_parent(self):
        store = self.store(1)
        self.put(store, b"root", 1)
        self.assertIsNone(store.reserve(b"child", 2, 2, b"root"))
        self.assertTrue(store.contains(b"root"))

    def test_shared_reclaim_excludes_peers_and_rechecks_new_children(self):
        first, peer = self.store(), self.store()
        self.put(first, b"parent", 1)
        with first.reclaimer() as owner, peer.reclaimer() as other:
            self.assertTrue(owner)
            self.assertFalse(other)
            victim = first.cold_leaf()
            self.addCleanup(victim.close)
            self.assertEqual(peer.acquire([b"parent"]), [])
            self.put(peer, b"child", 2, b"parent")
            self.assertFalse(first.evict_leaf(victim, 0))
            victim.close()
        with peer.reclaimer() as other:
            self.assertTrue(other)
            victim = peer.cold_leaf()
            self.addCleanup(victim.close)
            self.assertEqual(victim.key, b"child")
            self.assertFalse(peer.evict_leaf(victim, 2))
            self.assertTrue(peer.evict_leaf(victim, 1))
            victim.close()
        self.assertTrue(first.contains(b"parent"))
        self.assertFalse(first.contains(b"child"))

    def test_oldest_leaf_tie_prefers_depth_and_skips_a_busy_reader(self):
        store = self.store(3)
        self.put(store, b"other", 1)
        self.put(store, b"root", 1)
        self.put(store, b"child", 1, b"root")
        self.put(store, b"first", 2)
        self.assertFalse(store.contains(b"child"))
        self.assertTrue(store.contains(b"root"))
        # Published writers keep a shared lock until they close the lease.
        locked = store.reserve(b"locked", 1, 0)
        self.addCleanup(locked.close)
        store.publish(locked)
        self.put(store, b"second", 3)
        self.assertTrue(store.contains(b"locked"))
        self.assertTrue(store.contains(b"first"))
        self.assertTrue(store.contains(b"second"))

    def test_layout_mismatch_does_not_resize_a_live_mapping(self):
        store = self.store()
        self.put(store, b"ready", 1)
        for slots, size in ((3, 64), (1, 128)):
            with self.assertRaisesRegex(ValueError, "capacity or page size"):
                PageStore(self.directory, slots, size, host=True)
        self.assertEqual(store.path.stat().st_size, 128)
        self.assertTrue(store.contains(b"ready"))

    def test_index_allocation_failure_can_be_retried(self):
        with (
            patch(
                "src.data.cache.page_store.os.posix_fallocate",
                side_effect=OSError("full"),
            ),
            self.assertRaisesRegex(OSError, "full"),
        ):
            PageStore(self.directory, 2, 64, host=False)
        store = PageStore(self.directory, 2, 64, host=False)
        self.addCleanup(store.close)
        self.put(store, b"ready", 1)
        self.assertTrue(store.contains(b"ready"))

    def test_verified_hint_is_shared_but_does_not_survive_reuse_or_restart(self):
        def open_disk():
            store = PageStore(self.directory, 1, 64, host=False)
            self.addCleanup(store.close)
            return store

        first = open_disk()
        self.put(first, b"a", 1)
        a = first.acquire([b"a"])[0]
        first.mark_verified(a)
        a.close()
        second = open_disk()
        hit = second.acquire([b"a"], verified_only=True)[0]
        hit.close()
        self.assertEqual(first.acquire([b"a"], verified_only=True), [])
        a = first.acquire([b"a"])[0]
        first.mark_verified(a)
        a.close()
        self.put(first, b"b", 2)
        self.assertEqual(second.acquire([b"b"], verified_only=True), [])
        b = second.acquire([b"b"])[0]
        second.mark_verified(b)
        b.close()
        first.close()
        second.close()
        fresh = open_disk()
        self.assertTrue(fresh.contains(b"b"))
        self.assertEqual(fresh.acquire([b"b"], verified_only=True), [])
