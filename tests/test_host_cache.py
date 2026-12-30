import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from src.control import Scheduler
from src.data import RoutePlan
from src.data.cache import cache_stats
from tests.cache_fixture import CacheTestCase, prompt


class HostCacheTest(CacheTestCase):
    def test_shared_hot_suffix_survives_one_off_siblings(self):
        self._check_hot_suffix("cpu", "cpu")

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two GPUs")
    def test_cross_gpu_hot_suffix_survives_one_off_siblings(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(dir="/dev/shm"))
        self._check_hot_suffix("cuda:0", "cuda:1")

    def _check_hot_suffix(self, source_device, peer_device):
        owner = self.manager(blocks=2, slots=4, device=source_device)
        peer = self.manager(blocks=2, slots=4, device=peer_device)

        def branch(suffix):
            return prompt([1] * 4 + [suffix] * 4)

        self.populate(owner, branch(2), base=10)
        self.populate(peer, branch(2))
        self.assertEqual(peer.host.reads, 2)
        # Both L1s lose the suffix. The shared root and three cold siblings
        # would fill L2 and displace the reused suffix under plain leaf LRU.
        self.populate(owner, branch(3))
        self.populate(peer, branch(4))
        self.populate(owner, branch(5))
        restored = branch(2)
        peer.allocate(restored)
        self.assertEqual((restored.num_prefix_tokens, restored.num_host_tokens), (8, 4))
        self.assertTrue((peer.pool.k[:, restored.block_table[1]] == 12).all())
        peer.deallocate(restored)

    def test_full_pool_skips_a_locked_leaf_and_repairs_the_copy_on_next_hit(self):
        owner = self.manager(slots=1)
        peer = self.manager(slots=1)
        old, new = prompt(4), prompt([99] * 4)
        self.populate(owner, old)
        size = owner.host.store.path.stat().st_size
        lease = peer.host.store.acquire(old.storage_keys())[0]
        try:
            self.populate(owner, new, base=20)
            self.assertEqual(owner.host.dropped, 1)
            self.assertEqual(owner.host.evictions, 0)
            self.assertTrue(peer.host.store.contains(old.storage_keys()[0]))
            self.assertFalse(peer.host.store.contains(new.storage_keys()[0]))
        finally:
            lease.close()

        owner.allocate(new)
        owner.deallocate(new)
        owner.host.flush()
        self.assertEqual(
            cache_stats(owner.host),
            {
                "host_ready": 1,
                "host_reads": 0,
                "host_writes": 2,
                "host_evictions": 1,
                "backup_dropped": 1,
            },
        )
        self.assertEqual(owner.host.store.path.stat().st_size, size)
        self.assertFalse(peer.host.store.contains(old.storage_keys()[0]))
        peer.allocate(new)
        self.assertEqual(new.num_host_tokens, 4)
        self.assertTrue((peer.pool.k[:, new.block_table[0]] == 21).all())

    def test_failed_backup_cannot_publish_partial_bytes_or_leak_a_lease(self):
        kv = self.manager(slots=1)
        seq = prompt(4)
        kv.allocate(seq)
        seq.num_cached_tokens = 4
        with (
            patch.object(
                kv.host.transfer, "backup", side_effect=RuntimeError("DMA failed")
            ),
            self.assertRaisesRegex(RuntimeError, "DMA failed"),
        ):
            kv.sync_prefix(seq)
        self.assertFalse(
            kv.host.store.contains(seq.storage_keys()[0], include_pending=True)
        )
        kv.deallocate(seq)
        self.populate(kv, prompt([42] * 4))
        self.assertEqual(
            (kv.host.writes, kv.host.evictions, kv.host.dropped), (1, 0, 0)
        )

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

    def test_storage_key_is_chained_and_only_includes_full_pages(self):
        seq = prompt(7)
        keys = seq.storage_keys()
        self.assertEqual(len(keys), 1)
        with self.assertRaises(ValueError):
            seq.storage_keys(2)
        seq.append_token(7)
        self.assertEqual(seq.storage_keys(), prompt(8).storage_keys())
        self.assertEqual(seq.storage_keys(1), keys)
        other = prompt([42, *range(1, 8)])
        self.assertNotEqual(seq.storage_keys()[1], other.storage_keys()[1])
        self.assertEqual(seq._block_hashes, [])

    def test_cross_worker_different_physical_ids_and_same_batch_deduplication(self):
        source = self.manager()
        self.populate(source, prompt())
        self.assertEqual(source.host.writes, 2)
        for backend in ("radix", "hash"):
            with self.subTest(backend=backend):
                dest = self.manager(backend=backend)
                changes = dest.track_prefix_changes()
                dest.allocate(prompt([99]))  # Move the target to different slot IDs.
                first, second = prompt(), prompt()
                dest.allocate(first)
                self.assertEqual(changes, dict.fromkeys(first.storage_keys(), True))
                self.assertEqual(first.num_host_tokens, 8)
                self.assertEqual(first.num_cached_tokens, 8)
                self.assertEqual(first.block_table, [1, 2, 3])
                for i, bid in enumerate(first.block_table[:2]):
                    self.assertTrue((dest.pool.k[:, bid] == i + 1).all())
                    self.assertTrue((dest.pool.v[:, bid] == -i - 1).all())
                dest.allocate(second)
                self.assertEqual(second.num_host_tokens, 0)
                self.assertEqual(second.num_prefix_tokens, 8)
                self.assertEqual(second.block_table[:2], first.block_table[:2])
                self.assertNotEqual(second.block_table[2], first.block_table[2])
                dest.deallocate(first)
                dest.deallocate(second)
                self.assertEqual(dest.host.reads, 2)
                self.assertEqual(dest.host.writes, 0)

    def test_local_hit_replenishes_evicted_host_pages_for_a_peer(self):
        owner, peer = self.manager(slots=2), self.manager(slots=2)
        self.populate(owner, prompt(8))
        self.populate(peer, prompt([9] * 4))
        first, second = prompt(8).storage_keys()
        self.assertTrue(owner.host.store.contains(first))
        self.assertFalse(owner.host.store.contains(second))

        with patch.object(
            owner.host.transfer, "backup", wraps=owner.host.transfer.backup
        ) as backup:
            for _ in range(2):
                local = prompt(8)
                owner.allocate(local)
                self.assertEqual(
                    (local.num_prefix_tokens, local.num_host_tokens), (8, 0)
                )
                owner.deallocate(local)
                owner.host.flush()
            backup.assert_called_once()
        self.assertTrue(peer.host.store.contains(second))
        restored = prompt(8)
        peer.allocate(restored)
        self.assertEqual(restored.num_host_tokens, 8)
        for i, bid in enumerate(restored.block_table):
            self.assertTrue((peer.pool.k[:, bid] == i + 1).all())
            self.assertTrue((peer.pool.v[:, bid] == -i - 1).all())

    def test_combine_local_and_host_then_replay_one_query(self):
        self.populate(self.manager(), prompt())
        kv = self.manager()
        local = prompt(4)
        kv.allocate(local)
        kv.deallocate(local)
        scheduler = Scheduler(
            kv, max_num_seqs=2, max_num_batched_tokens=2, eos_token_id=-1
        )
        seq = prompt(8)
        scheduler.add(seq)
        batch = scheduler.schedule()
        self.assertEqual((seq.num_prefix_tokens, seq.num_host_tokens), (8, 4))
        self.assertEqual((batch.num_tokens, seq.num_cached_tokens), (1, 7))
        self.assertEqual(batch.context_lens, [8])
        scheduler.cancel(seq)
        self.assertFalse(kv.pool.used_ids)
        self.assertEqual(kv.host.writes, 0)

    def test_only_confirmed_pages_are_published_and_noop_bypasses_all_tiers(self):
        kv = self.manager()
        self.populate(kv, prompt(12), confirmed=7)
        self.assertEqual(kv.host.writes, 1)
        kv.reset("noop")
        seq = prompt(12)
        self.populate(kv, seq)
        self.assertEqual(seq.num_host_tokens, 0)
        self.assertEqual(kv.host.writes, 1)
        kv.reset("radix")
        kv.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 4)
        other = self.manager(namespace="unrelated")
        isolated = prompt(12)
        other.allocate(isolated)
        self.assertEqual(isolated.num_cached_tokens, 0)

    def test_partial_admission_retains_room_for_the_prefill_chunk(self):
        self.populate(self.manager(), prompt(12))
        dest = self.manager(blocks=4)
        dest.allocate(prompt([90] * 8))
        seq = prompt(13)
        seq.route_plan = RoutePlan(0, 0, 3)
        self.assertTrue(dest.try_allocate(seq, token_budget=2))
        self.assertEqual(seq.num_host_tokens, 4)
        self.assertEqual(len(seq.block_table), 2)
        self.assertEqual(dest.available_blocks, 0)

    def test_worker_revalidates_local_hits_and_stops_at_the_planned_end(self):
        self.populate(self.manager(), prompt(12))
        for planned, actual, budget, restored in (
            (0, 1, 2, 1),  # One extra L1 hit shrinks the upload.
            (1, 0, 1, 1),  # Stale L1 cannot increase the upload budget.
            (0, 2, 1, 0),  # All available L1 hits remain usable.
            (1, 1, 0, 0),
        ):
            with self.subTest(planned=planned, actual=actual, budget=budget):
                kv = self.manager()
                if actual:
                    local = prompt(actual * 4)
                    kv.allocate(local)
                    kv.deallocate(local)
                seq = prompt(13)
                seq.route_plan = RoutePlan(0, planned, budget)
                kv.allocate(seq)
                self.assertEqual(seq.num_prefix_tokens, (actual + restored) * 4)
                self.assertEqual(seq.num_host_tokens, restored * 4)
                self.assertEqual(seq.num_restored_pages, restored)
                self.assertEqual(kv.host.reads, actual + restored)

    def test_budget_only_counts_actual_uploads_after_a_same_batch_hit(self):
        self.populate(self.manager(), prompt(12))
        kv = self.manager()
        first, second = prompt(13), prompt(13)
        first.route_plan = RoutePlan(1, 0, 2)
        second.route_plan = RoutePlan(1, 0, 3)
        kv.allocate(first)
        kv.allocate(second)
        self.assertEqual(second.block_table[:2], first.block_table[:2])
        self.assertEqual((first.num_restored_pages, second.num_restored_pages), (2, 1))
        self.assertEqual(second.num_prefix_tokens, 12)
        self.assertEqual(kv.host.reads, 3)

    def test_more_pages_than_host_slots_keep_first_complete_pages(self):
        src = self.manager(slots=2)
        self.populate(src, prompt(13))
        seq = prompt(13)
        self.manager(slots=2).allocate(seq)
        self.assertEqual(seq.num_host_tokens, 8)

    def test_failing_restore_releases_local_and_remote_leases(self):
        self.populate(self.manager(), prompt())
        dest = self.manager()
        seq = prompt()
        with (
            patch.object(
                dest.host.transfer, "restore", side_effect=RuntimeError("DMA failed")
            ),
            self.assertRaisesRegex(RuntimeError, "DMA failed"),
        ):
            dest.allocate(seq)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(dest.available_blocks, 8)
        self.assertEqual(dest.index.match(seq, dest.pool), [])
        self.populate(dest, prompt([9] * 16))
        self.assertEqual(dest.host.writes, 4)

    def test_partial_submission_keeps_already_submitted_read_locked(self):
        source = self.manager(slots=2)
        self.populate(source, prompt())
        dest = self.manager(slots=2)
        callbacks = []

        def submit(_pool, _bid, _page, release):
            if callbacks:
                raise RuntimeError("second page failed")
            callbacks.append(release)

        seq = prompt()
        seq.route_plan = RoutePlan(1, 0, 2)
        with (
            patch.object(dest.host.transfer, "restore", side_effect=submit),
            self.assertRaisesRegex(RuntimeError, "second page failed"),
        ):
            dest.allocate(seq)
        self.assertEqual(dest.available_blocks, 8)
        self.assertEqual(seq.num_restored_pages, 1)
        self.assertEqual(seq.restore_limit(0, 8), 1)
        self.populate(source, prompt([10] * 4))
        self.populate(source, prompt([11] * 4))
        first_key = seq.storage_keys()[0]
        self.assertTrue(source.host.store.contains(first_key))
        callbacks.pop()(True)
        self.populate(source, prompt([12] * 4))
        self.assertFalse(source.host.store.contains(first_key))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two GPUs")
    def test_cross_gpu_restore_is_byte_exact_for_every_layer(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(dir="/dev/shm"))
        src = self.manager(device="cuda:0", slots=2)
        peer = self.manager(device="cuda:1", slots=2)
        seq = prompt(8)
        src.allocate(seq)
        rng = torch.Generator().manual_seed(109)
        for tensor in (src.pool.k, src.pool.v):
            tensor.copy_(torch.randn(tensor.shape, generator=rng, dtype=tensor.dtype))
        original = seq.block_table.copy()
        seq.num_cached_tokens = 8
        src.deallocate(seq)
        src.host.flush()
        peer.allocate(prompt([80]))
        peer.allocate(seq)
        self.assertEqual(seq.num_host_tokens, 8)
        self.assertNotEqual(original, seq.block_table)
        for src_id, peer_id in zip(original, seq.block_table, strict=True):
            for before, after in ((src.pool.k, peer.pool.k), (src.pool.v, peer.pool.v)):
                self.assertTrue(
                    torch.equal(
                        before[:, src_id].view(torch.uint8).cpu(),
                        after[:, peer_id].view(torch.uint8).cpu(),
                    )
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_in_flight_backup_survives_immediate_gpu_slot_reuse(self):
        kv = self.manager(device="cuda:0", blocks=1, slots=2, fresh=True)
        for value in (7, 11):
            seq = prompt([value] * 4)
            kv.allocate(seq)
            kv.pool.k.fill_(value)
            kv.pool.v.fill_(-value)
            seq.num_cached_tokens = 4
            kv.deallocate(seq)
        kv.reset("radix")
        self.assertEqual(kv.host.writes, 2)
        for value in (7, 11):
            seq = prompt([value] * 4)
            kv.allocate(seq)
            self.assertEqual(seq.num_host_tokens, 4)
            self.assertTrue((kv.pool.k == value).all())
            self.assertTrue((kv.pool.v == -value).all())
            kv.deallocate(seq)
