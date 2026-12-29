import errno
import os
import threading
from unittest.mock import patch

from src.data import RoutePlan
from tests.cache_fixture import CacheTestCase, prompt


class DiskCacheTest(CacheTestCase):
    def test_zero_and_partial_plans_bound_prefetch_and_verified_disk_tail(self):
        self.populate(self.manager(slots=1, disk=True), prompt(13))
        kv = self.manager(slots=1, disk=True)
        seq = prompt(13)
        seq.route_plan = RoutePlan(0, 0, 0)
        with (
            patch.object(kv.host, "prefetch") as prefetch,
            patch.object(kv.host, "acquire") as acquire,
        ):
            kv.prefetch(seq)
            kv.allocate(seq)
            prefetch.assert_not_called()
            acquire.assert_not_called()
        self.assertEqual(seq.num_prefix_tokens, 0)
        kv.deallocate(seq)
        seq.route_plan = RoutePlan(0, 0, 2)
        kv.prefetch(seq)
        kv.host.flush()
        self.assertEqual(kv.host.disk.reads, 1)
        kv.allocate(seq)
        self.assertEqual((seq.num_host_tokens, seq.num_disk_tokens), (4, 4))
        kv.deallocate(seq)
        kv.reset("radix")
        # Replay after preemption must not spend the same budget twice.
        kv.prefetch(seq)
        kv.allocate(seq)
        self.assertEqual((seq.num_prefix_tokens, seq.num_restored_pages), (0, 2))
        self.assertEqual(kv.host.reads, 1)

    def test_smaller_disk_tier_cannot_replace_a_prefix_with_an_orphan(self):
        src = self.manager(disk=True, disk_slots=2)
        seq = prompt(16)
        self.populate(src, seq)
        self.assertEqual(src.host.writes, 4)
        self.assertEqual(src.host.disk.writes, 0)
        self.populate(src, prompt([71] * 16))
        src.host.close()
        peer = self.manager(disk=True, disk_slots=2, fresh=True)
        peer.prefetch(seq)
        peer.host.flush()
        peer.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 8)

    def test_disk_roundtrip_after_a_cold_host_restart(self):
        src = self.manager(slots=2, disk=True)
        self.populate(src, prompt())
        self.assertEqual(src.host.disk.writes, 0)
        self.populate(src, prompt([89] * 8))
        self.assertEqual(src.host.disk.writes, 2)
        src.host.close()
        dest = self.manager(disk=True, fresh=True)
        seq = prompt()
        dest.prefetch(seq)
        dest.host.flush()
        self.assertEqual(dest.host.disk.reads, 2)
        dest.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 8)
        self.assertTrue((dest.pool.k[:, seq.block_table[0]] == 1).all())
        self.assertTrue((dest.pool.v[:, seq.block_table[1]] == -2).all())

    def test_under_capacity_and_clean_shutdown_do_not_force_writes(self):
        kv = self.manager(disk=True)
        self.populate(kv, prompt())
        self.populate(kv, prompt([87] * 8))
        kv.reset("radix")
        self.assertEqual(kv.host.writes, 4)
        self.assertEqual(kv.host.disk.writes, 0)
        kv.host.close()
        cold = self.manager(fresh=True, disk=True)
        cold.prefetch(prompt())
        cold.host.flush()
        self.assertEqual(cold.host.disk.reads, 0)

    def test_only_excess_pages_of_a_long_prefix_use_disk(self):
        src = self.manager(slots=2, disk=True)
        seq = prompt(17)
        self.populate(src, seq)
        self.assertEqual((src.host.writes, src.host.disk.writes), (2, 2))
        for i, key in enumerate(seq.storage_keys()):
            self.assertEqual(src.host.store.contains(key), i < 2)
            self.assertEqual(src.host.disk.store.contains(key), i >= 2)
        dest = self.manager(slots=2, disk=True)
        src.prefetch(seq, include_local=True)
        src.host.flush()
        dest.prefetch(seq)
        dest.allocate(seq)
        dest.host.flush()
        self.assertEqual(seq.num_prefix_tokens, 16)
        self.assertEqual((seq.num_host_tokens, seq.num_disk_tokens), (8, 8))
        self.assertEqual(dest.host.reads, 2)
        self.assertEqual(src.host.disk.reads, 2)
        self.assertEqual(dest.host.disk.reads, 0)
        for i, bid in enumerate(seq.block_table[:4]):
            self.assertTrue((dest.pool.k[:, bid] == i + 1).all())
            self.assertTrue((dest.pool.v[:, bid] == -i - 1).all())

    def test_slow_disk_verification_does_not_block_prefill_admission(self):
        self.populate(self.manager(slots=2, disk=True), prompt(17))
        dest = self.manager(slots=2, disk=True)
        seq = prompt(17)
        started = threading.Event()
        resume = threading.Event()
        disk = dest.host.disk
        verify = disk._warm_tail

        def slow_read(lease):
            started.set()
            if not resume.wait(timeout=5):
                raise TimeoutError("admission waited for the disk reader")
            verify(lease)

        with patch.object(disk, "_warm_tail", side_effect=slow_read):
            dest.prefetch(seq)
            try:
                self.assertTrue(started.wait(timeout=5))
                dest.allocate(seq)
                self.assertEqual((seq.num_host_tokens, seq.num_disk_tokens), (8, 0))
            finally:
                resume.set()
                dest.host.flush()
        self.assertEqual((disk.reads, disk.errors), (2, 0))

    def test_corrupt_suffix_stops_at_the_first_bad_page(self):
        src = self.manager(slots=1, disk=True)
        seq = prompt(17)
        self.populate(src, seq)
        disk = src.host.disk.store
        damaged = disk.acquire([seq.storage_keys()[2]])[0]
        os.pwrite(disk.fd, b"\xff", damaged.slot * disk.page_bytes)
        damaged.close()
        peer = self.manager(slots=1, disk=True)
        with self.assertLogs("src.data.cache.disk_cache", level="WARNING"):
            peer.prefetch(seq)
            peer.host.flush()
        self.assertEqual(peer.host.disk.errors, 1)
        peer.allocate(seq)
        self.assertEqual((seq.num_host_tokens, seq.num_disk_tokens), (4, 4))
        self.assertEqual(seq.num_prefix_tokens, 8)
        self.assertFalse(disk.contains(seq.storage_keys()[2]))

    def test_full_busy_host_pool_spills_without_overwriting_a_reader(self):
        kv = self.manager(slots=1, disk=True)
        hot, incoming = prompt(4), prompt([7] * 4)
        self.populate(kv, hot)
        pinned = kv.host.store.acquire(hot.storage_keys())[0]
        self.addCleanup(pinned.close)
        self.populate(kv, incoming)
        self.assertTrue(kv.host.store.contains(pinned.key))
        self.assertTrue(kv.host.disk.store.contains(incoming.storage_keys()[0]))
        self.assertEqual(kv.host.disk.writes, 1)
        pinned.close()
        kv.prefetch(incoming, include_local=True)
        kv.host.flush()
        self.assertTrue(kv.host.store.contains(incoming.storage_keys()[0]))
        self.assertTrue(kv.host.disk.store.contains(pinned.key))

    def test_explicit_prefetch_warms_even_a_locally_cached_prefix_for_a_peer(self):
        source = self.manager(slots=2, disk=True)
        self.populate(source, prompt())
        self.populate(source, prompt([73] * 8))
        seq = prompt()
        self.assertEqual(len(source.index.match(seq, source.pool)), 2)
        self.assertFalse(source.host.store.contains(seq.storage_keys()[0]))
        source.prefetch(seq, include_local=True)
        source.host.flush()
        self.assertEqual(source.host.disk.reads, 2)
        peer = self.manager(slots=2)
        peer.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 8)

    def test_full_tiers_can_swap_prefixes_without_losing_the_next_page(self):
        src = self.manager(slots=2, disk=True, disk_slots=2)
        first, second = prompt(8), prompt([55] * 8)
        self.populate(src, first)
        self.populate(src, second, base=20)
        for hot, cold in ((first, second), (second, first), (first, second)):
            src.prefetch(hot, include_local=True)
            src.host.flush()
            self.assertTrue(all(src.host.store.contains(k) for k in hot.storage_keys()))
            self.assertTrue(
                all(src.host.disk.store.contains(k) for k in cold.storage_keys())
            )
            peer = self.manager(slots=2)
            seq = prompt(hot.token_ids)
            peer.allocate(seq)
            self.assertEqual(seq.num_host_tokens, 8)
            for i, bid in enumerate(seq.block_table):
                value = (0 if hot is first else 20) + i + 1
                self.assertTrue((peer.pool.k[:, bid] == value).all())
                self.assertTrue((peer.pool.v[:, bid] == -value).all())

    def test_corrupt_disk_page_is_a_miss_and_can_be_recomputed(self):
        src = self.manager(slots=2, disk=True)
        seq = prompt()
        self.populate(src, seq)
        self.populate(src, prompt([91] * 8))
        disk = src.host.disk.store
        damaged = disk.acquire(seq.storage_keys(start=1))[0]
        os.pwrite(disk.fd, b"\xff", damaged.slot * disk.page_bytes)
        damaged.close()
        src.host.close()
        dest = self.manager(slots=2, disk=True, fresh=True)
        with self.assertLogs("src.data.cache.disk_cache", level="WARNING"):
            dest.prefetch(seq)
            dest.host.flush()
        self.assertEqual(dest.host.disk.errors, 1)
        self.assertFalse(dest.host.disk.store.contains(seq.storage_keys()[1]))
        self.populate(dest, seq)
        self.assertEqual(dest.host.reads, 1)
        self.assertEqual(dest.host.disk.writes, 0)
        self.populate(dest, prompt([92] * 8))
        self.assertEqual(dest.host.disk.writes, 1)
        self.assertTrue(dest.host.disk.store.contains(seq.storage_keys()[1]))

    def test_disk_write_failure_does_not_poison_the_shared_copy(self):
        src = self.manager(slots=1, disk=True)
        self.populate(src, prompt(4))
        with (
            patch("src.data.cache.disk_cache.os.pwrite", return_value=1),
            self.assertLogs("src.data.cache.disk_cache", level="WARNING"),
        ):
            self.populate(src, prompt([8] * 4))
        self.assertEqual(src.host.disk.errors, 1)
        self.assertEqual(src.host.disk.writes, 0)
        seq = prompt(4)
        self.manager(slots=1).allocate(seq)
        self.assertEqual(seq.num_host_tokens, 4)

    def test_no_disk_space_never_maps_an_unallocated_overflow_page(self):
        src = self.manager(slots=1, disk=True, disk_slots=1)
        seq = prompt(8)
        with (
            patch(
                "src.data.cache.disk_cache.os.posix_fallocate",
                side_effect=OSError(errno.ENOSPC, "disk full"),
            ),
            patch.object(src.host.disk, "_view") as mapped,
            self.assertLogs("src.data.cache.disk_cache", level="WARNING"),
        ):
            self.populate(src, seq)
        mapped.assert_not_called()
        self.assertEqual(src.host.disk.errors, 1)
        self.assertFalse(src.host.disk.store.contains(seq.storage_keys()[1]))
        dest = self.manager(slots=1, disk=True, disk_slots=1)
        self.populate(dest, seq)
        self.assertEqual(dest.host.reads, 1)
        self.assertEqual(dest.host.disk.writes, 1)
        self.assertTrue(src.host.disk.store.contains(seq.storage_keys()[1]))
