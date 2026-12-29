import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from tests.cache_fixture import CacheTestCase, prompt


class CacheIOTest(CacheTestCase):
    def test_reuse_cancels_only_unstarted_reads_and_bounds_the_retry_queue(self):
        self.check_slow_spill_reuse("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gpu_slot_can_be_reused_during_a_stalled_spill(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(dir="/dev/shm"))
        self.check_slow_spill_reuse("cuda:0")

    def check_slow_spill_reuse(self, device):
        kv = self.manager(blocks=1, slots=1, disk=True, device=device)
        host = kv.host
        first, second, third = (prompt([x] * 4) for x in (1, 2, 3))
        self.populate(kv, first)
        started, resume = threading.Event(), threading.Event()
        spill = host.disk.spill

        def stalled(lease):
            started.set()
            if not resume.wait(5):
                raise TimeoutError("slot reuse waited for disk")
            return spill(lease)

        with (
            patch.object(host.disk, "spill", stalled),
            patch.object(
                host.transfer, "backup", wraps=host.transfer.backup
            ) as capture,
        ):
            try:
                self.populate(kv, second, base=1, flush=False)
                self.assertTrue(started.wait(5))
                self.populate(kv, third, base=2, flush=False)
                self.assertEqual(host.dropped, 1)  # One queued source per L1 slot.
                capture.assert_called_once()
            finally:
                resume.set()
                host.flush()
        self.assertEqual((host.dropped, host.writes, host.disk.writes), (2, 1, 1))
        self.assertTrue(host.disk.store.contains(first.storage_keys()[0]))
        self.assertFalse(host.store.contains(second.storage_keys()[0]))
        peer = self.manager(slots=1)
        peer.allocate(first)
        self.assertEqual(first.num_host_tokens, 4)
        self.assertTrue((peer.pool.k[:, first.block_table[0]] == 1).all())
        peer.deallocate(first)
        # A later L1 hit repairs the skipped third backup from its own bytes.
        kv.allocate(third)
        kv.deallocate(third)
        host.flush()
        peer.allocate(third)
        self.assertEqual(third.num_host_tokens, 4)
        self.assertTrue((peer.pool.v[:, third.block_table[0]] == -3).all())
        self.assertFalse(host.store.contains(second.storage_keys()[0]))

    def test_cancelled_direct_disk_download_keeps_the_previous_slot_and_checksum(self):
        kv = self.manager(blocks=2, slots=1, disk=True, disk_slots=1)
        old = prompt(8)
        self.populate(kv, old)
        incoming = prompt([0, 1, 2, 3] + [55] * 4)
        other = prompt([0, 1, 2, 3] + [99] * 4)
        started, resume = threading.Event(), threading.Event()
        disk = kv.host.disk
        view = disk._view

        def stalled(slot):
            started.set()
            if not resume.wait(5):
                raise TimeoutError("reused GPU page waited for a disk mapping")
            return view(slot)

        with patch.object(disk, "_view", stalled):
            try:
                self.populate(kv, incoming, flush=False)
                self.assertTrue(started.wait(5))
                kv.allocate(other)
                kv.pool.k[:, other.block_table[1]].fill_(99)
            finally:
                resume.set()
                kv.host.flush()
        self.assertEqual((kv.host.dropped, disk.writes), (1, 1))
        self.assertFalse(disk.store.contains(incoming.storage_keys()[1]))
        peer = self.manager(slots=1, disk=True, disk_slots=1)
        peer.prefetch(old)
        peer.host.flush()
        peer.allocate(old)
        self.assertEqual((old.num_host_tokens, old.num_disk_tokens), (4, 4))
        self.assertTrue((peer.pool.k[:, old.block_table[1]] == 2).all())
        self.assertEqual(peer.host.disk.errors, 0)

    def test_reuse_does_not_wait_for_publication_of_an_already_read_page(self):
        kv = self.manager(blocks=1, slots=2)
        first, second = prompt(4), prompt([9] * 4)
        started, resume = threading.Event(), threading.Event()
        publish = kv.host.store.publish

        def stalled(lease):
            started.set()
            if not resume.wait(5):
                raise TimeoutError("slot reuse waited for publication")
            publish(lease)

        with patch.object(kv.host.store, "publish", stalled):
            try:
                self.populate(kv, first, flush=False)
                self.assertTrue(started.wait(5))
                self.populate(kv, second, base=3, flush=False)
                self.assertFalse(kv.host.store.contains(first.storage_keys()[0]))
            finally:
                resume.set()
                kv.host.flush()
        self.assertEqual((kv.host.writes, kv.host.dropped), (2, 0))
        peer = self.manager(slots=2)
        for seq, expected in ((first, 1), (second, 4)):
            peer.allocate(seq)
            self.assertEqual(seq.num_host_tokens, 4)
            self.assertTrue((peer.pool.k[:, seq.block_table[0]] == expected).all())

    def test_watermarks_reclaim_only_unpinned_leaves_to_the_low_mark(self):
        kv = self.manager(blocks=12, slots=10, disk=True)
        host = kv.host
        prefix = prompt(32)
        self.populate(kv, prefix)
        self.assertEqual((host.store.ready_count, host.disk.writes), (8, 0))
        pinned = host.store.acquire(prefix.storage_keys(start=7))[0]
        self.addCleanup(pinned.close)
        other = prompt([77] * 4)
        self.populate(kv, other)
        self.assertEqual((host.store.ready_count, host.io.evicted), (8, 1))
        self.assertTrue(all(host.store.contains(k) for k in prefix.storage_keys()))
        self.assertTrue(host.disk.store.contains(other.storage_keys()[0]))
        pinned.close()
        self.populate(kv, prompt([88] * 4))
        self.assertEqual((host.store.ready_count, host.io.evicted), (8, 2))
        self.assertTrue(host.disk.store.contains(pinned.key))
        self.assertTrue(host.store.contains(prefix.storage_keys()[0]))

    def test_failed_background_spill_keeps_the_host_leaf_readable(self):
        kv = self.manager(blocks=10, slots=10, disk=True)
        seq = prompt(36)
        with (
            patch("src.data.cache.disk_cache.os.pwrite", return_value=1),
            self.assertLogs("src.data.cache.disk_cache", level="WARNING"),
        ):
            self.populate(kv, seq)
        self.assertEqual((kv.host.store.ready_count, kv.host.io.evicted), (9, 0))
        self.assertEqual(kv.host.disk.errors, 1)
        peer = self.manager(blocks=10, slots=10)
        peer.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 36)
        self.assertTrue((peer.pool.k[:, seq.block_table[-1]] == 9).all())
