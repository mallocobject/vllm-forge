import multiprocessing as mp
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src.data.cache.page_index import PageIndex
from src.data.cache.page_store import PageStore


def abandon_write(directory, started, resume):
    store = PageStore(directory, 2, 64)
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
        store = PageStore(self.directory, slots, 64)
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

    def test_cross_worker_wraparound_collisions_survive_repeated_evictions(self):
        slots = 5
        writer = self.store(slots)
        # All keys probe the final bucket first and extend across the boundary.
        prefix = (4 * slots - 1).to_bytes(8, "little")
        keys = [prefix + i.to_bytes(24, "little") for i in range(40)]
        index = self.directory / "prefix.bin"
        size = index.stat().st_size
        with patch.object(PageIndex, "rebuild", side_effect=AssertionError("rescan")):
            reader = self.store(slots)
            for i, key in enumerate(keys):
                self.put(writer, key, i)
                for j, previous in enumerate(keys[: i + 1]):
                    self.assertEqual(reader.contains(previous), i - j < slots)
                self.assertEqual(reader.ready_count, min(i + 1, slots))
        self.assertEqual(index.stat().st_size, size)

    def test_reader_rechecks_the_key_if_a_slot_changes_after_lookup(self):
        writer, reader = self.store(1), self.store(1)
        self.put(writer, b"old", 1)
        lock = reader._lock

        def replace_before_lock(slot, mode):
            self.put(writer, b"new", 2)
            return lock(slot, mode)

        with patch.object(reader, "_lock", replace_before_lock):
            self.assertEqual(reader.acquire([b"old"]), [])
        self.assertTrue(reader.contains(b"new"))

    def test_pending_child_protects_parent_until_invalidated(self):
        first, second = self.store(), self.store()
        self.put(first, b"root", 1)
        with closing(second.reserve(b"child", 2, 2, b"root")) as child:
            self.assertIsNone(first.reserve(b"other", 1, 3))
            self.assertTrue(first.contains(b"child", include_pending=True))
            second.invalidate(child)
        self.put(first, b"other", 3)
        self.put(first, b"next", 4)
        self.assertFalse(second.contains(b"root"))
        self.assertEqual(second.ready_count, 2)

    def test_parent_becomes_evictable_only_after_its_last_child_leaves(self):
        writer, peer = self.store(3), self.store(3)
        self.put(writer, b"root", 1)
        self.put(writer, b"left", 2, b"root")
        self.put(peer, b"right", 3, b"root")
        self.put(writer, b"first", 4)
        self.put(peer, b"second", 5)
        self.assertTrue(writer.contains(b"root"))
        self.assertFalse(writer.contains(b"left"))
        self.assertFalse(writer.contains(b"right"))
        self.put(peer, b"third", 6)
        self.assertFalse(writer.contains(b"root"))

    def test_repaired_parent_inherits_live_children_after_failed_transfer(self):
        first, second = self.store(3), self.store(3)
        with closing(first.reserve(b"root", 1, 1)) as root:
            self.put(second, b"child", 4, b"root")
            self.put(second, b"other", 3)
            first.invalidate(root)
        self.put(first, b"root", 2)
        self.put(second, b"next", 5)
        self.assertTrue(first.contains(b"root"))
        self.assertTrue(first.contains(b"child"))
        self.assertFalse(first.contains(b"other"))

    def test_peer_reads_and_duplicate_backups_refresh_leaf_order(self):
        writer, reader = self.store(3), self.store(3)
        for i, key in enumerate((b"a", b"b", b"c")):
            self.put(writer, key, i)
        # A contended read leaves just a timestamp for the next allocator.
        with (
            writer._allocator(),
            patch("src.data.cache.page_store.time.time_ns", return_value=5),
        ):
            reader.acquire([b"a"])[0].close()
        self.assertIsNone(reader.reserve(b"b", 1, 4))
        self.put(writer, b"d", 6)
        self.assertFalse(reader.contains(b"c"))
        self.put(writer, b"e", 7)
        self.assertFalse(reader.contains(b"b"))
        self.assertTrue(reader.contains(b"a"))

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
                PageStore(self.directory, slots, size)
        self.assertEqual(store.path.stat().st_size, 128)
        self.assertTrue(store.contains(b"ready"))

    def test_rebuild_from_legacy_slot_records_keeps_payload_and_leaf_order(self):
        store = self.store()
        self.put(store, b"root", 1)
        with closing(store.reserve(b"child", 2, 2, b"root")) as lease:
            os.pwrite(store.fd, b"payload", lease.slot * 64)
            store.publish(lease)
        store.close()
        (self.directory / "prefix.bin").unlink()
        peer = self.store()
        self.assertEqual(peer.ready_count, 2)
        with closing(peer.acquire([b"child"])[0]) as lease:
            self.assertEqual(os.pread(peer.fd, 7, lease.slot * 64), b"payload")
        self.put(peer, b"other", 3)
        self.assertTrue(peer.contains(b"root"))
        self.assertFalse(peer.contains(b"child"))

    def test_next_allocator_repairs_an_interrupted_index_change(self):
        first, second = self.store(), self.store()
        self.put(first, b"root", 1)
        # Simulate failure after changing the canonical record but before
        # the derived table has been updated.
        with (
            patch.object(first._lookup.prefixes, "update", side_effect=OSError("stop")),
            self.assertRaisesRegex(OSError, "stop"),
        ):
            first.reserve(b"partial", 2, 2, b"root")
        self.put(second, b"next", 3)
        self.assertTrue(first.contains(b"root"))
        self.assertFalse(first.contains(b"partial", include_pending=True))
        self.assertEqual(first.ready_count, 2)
        self.put(first, b"last", 4)
        self.assertFalse(second.contains(b"root"))

    def test_readers_repair_an_interrupted_rebuild_without_a_new_write(self):
        writer, peer = self.store(), self.store()
        self.put(writer, b"complete", 1)

        def interrupt():
            with self.assertRaisesRegex(OSError, "stop"), writer._allocator():
                writer._lookup.prefixes.clear()
                writer._lookup.data["ready"] = 0
                raise OSError("stop")

        interrupt()
        self.assertEqual(peer.ready_count, 1)
        interrupt()
        self.assertTrue(peer.contains(b"complete"))
        interrupt()
        with closing(peer.acquire([b"complete"])[0]) as lease:
            self.assertEqual(lease.key, b"complete")

    def test_prefix_allocation_failure_keeps_existing_host_pages(self):
        store = self.store()
        self.put(store, b"ready", 1)
        store.close()
        with (
            patch(
                "src.data.cache.page_store.os.posix_fallocate",
                side_effect=OSError("full"),
            ),
            self.assertRaisesRegex(OSError, "full"),
        ):
            PageStore(self.directory, 2, 64)
        self.assertTrue(self.store().contains(b"ready"))

    def test_index_allocation_failure_can_be_retried(self):
        with (
            patch(
                "src.data.cache.page_store.os.posix_fallocate",
                side_effect=[None, OSError("full")],
            ),
            self.assertRaisesRegex(OSError, "full"),
        ):
            PageStore(self.directory, 2, 64)
        store = PageStore(self.directory, 2, 64)
        self.addCleanup(store.close)
        self.put(store, b"ready", 1)
        self.assertTrue(store.contains(b"ready"))
