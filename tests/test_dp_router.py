"""Integration between dispatch, GPU admission and the shared host pool."""

import threading
from unittest.mock import patch

from src.control import Scheduler
from src.router import PrefixRouter
from tests.cache_fixture import CacheTestCase, prompt


class RoutingAdmissionTest(CacheTestCase):
    def test_live_request_can_share_a_page_as_soon_as_its_backup_completes(self):
        src, peer = self.manager(), self.manager()
        scheduler = Scheduler(
            src, max_num_seqs=2, max_num_batched_tokens=8, eos_token_id=-1
        )
        router = PrefixRouter([8, 8], 4, host_slots=4)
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
                self.assertFalse(peer.host.store.contains(keys[0]))
                self.assertEqual(router.directory.match(keys), [0, 1])
                self.assertEqual(router.queued_prefill, [0, 0])
            finally:
                resume.set()
            self.assertTrue(ready.wait(5))
        self.assertFalse(seq.is_finished)
        incoming = prompt(5)
        route = router.assign(incoming.seq_id, keys, 5, 2, rank=0)
        self.assertEqual((route.rank, route.prefill_tokens), (0, 5))
        incoming.route_plan = route.plan
        peer.allocate(incoming)
        self.assertEqual(incoming.num_host_tokens, 4)
        peer.deallocate(incoming)
        scheduler.cancel(seq)

    def test_l2_eviction_after_routing_falls_back_to_prefill(self):
        src, dest = self.manager(slots=1), self.manager(slots=1)
        self.populate(src, prompt(4))
        router = PrefixRouter([8, 8], 4, host_slots=1)
        seq = prompt(5)
        route = router.assign(seq.seq_id, seq.storage_keys(), seq.num_tokens, 1)
        seq.route_plan = route.plan
        self.assertEqual((route.restore_pages, route.prefill_tokens), (1, 5))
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
        router = PrefixRouter([8, 8], 4, host_slots=4)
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
        self.assertEqual((route.restore_pages, route.prefill_tokens), (1, 9))
        self.populate(src, prompt(9))
        dest.allocate(seq)
        self.assertEqual((seq.num_host_tokens, seq.num_restored_pages), (4, 1))
