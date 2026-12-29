from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .block_pool import BlockPool, KVLayout
from .prefix import HashPrefixIndex, NoopPrefixIndex, PrefixBackend, RadixPrefixIndex
from .sequence import Sequence

if TYPE_CHECKING:
    from .cache.host_cache import HostCache


def _make_index(backend: PrefixBackend):
    if backend == "hash":
        return HashPrefixIndex()
    if backend == "radix":
        return RadixPrefixIndex()
    return NoopPrefixIndex()


class KVManager:
    def __init__(
        self,
        layout: KVLayout,
        *,
        num_blocks: int,
        block_size: int,
        prefix_backend: PrefixBackend,
        device: torch.device,
        dtype: torch.dtype,
        host: HostCache | None = None,
    ):
        self.block_size = block_size
        self.host = host
        self._changes: dict[bytes, bool] | None = None
        self._published_keys: dict[int, bytes] = {}
        self.pool = BlockPool(
            layout,
            num_blocks=num_blocks,
            block_size=self.block_size,
            device=device,
            dtype=dtype,
        )
        self._init_index(prefix_backend)

    def _init_index(self, prefix_backend: PrefixBackend) -> None:
        self.prefix_backend = prefix_backend
        self.index = _make_index(prefix_backend)
        self.pool.on_evict = (
            self._evict if self._changes is not None else self.index.invalidate
        )
        self.last_num_cached_tokens = 0

    def track_prefix_changes(self) -> dict[bytes, bool]:
        """Start on an empty pool. The consumer drains deltas after each step."""
        self._changes = {}
        self.pool.on_evict = self._evict
        return self._changes

    def _evict(self, bid: int, pool: BlockPool) -> bool:
        # A hash index can replace an older copy while it still has live readers.
        # Releasing that old copy must not erase the new owner's routing hint.
        owned = self.index.can_cache(bid, pool)
        if not self.index.invalidate(bid, pool):
            return False
        key = self._published_keys.pop(bid, None)
        if owned and key is not None:
            self._changes[key] = False
        return True

    def _record_pages(self, seq: Sequence, start: int, end: int) -> None:
        if self._changes is None:
            return
        for i, key in enumerate(seq.storage_keys(end, start=start), start):
            bid = seq.block_table[i]
            if self.index.can_cache(bid, self.pool):
                self._published_keys[bid] = key
                self._changes[key] = True

    def reset(self, prefix_backend: PrefixBackend) -> None:
        if self.host is not None:
            self.host.flush()
        self.pool.reset()
        self._published_keys.clear()
        if self._changes is not None:
            self._changes.clear()
        self._init_index(prefix_backend)

    def prefetch(self, seq: Sequence, *, include_local: bool = False) -> None:
        if (
            self.host is not None
            and self.host.disk is not None
            and self.prefix_backend != "noop"
        ):
            # A manual warm-up may be for a different GPU in the same group.
            start = 0 if include_local else len(self.index.match(seq, self.pool))
            room = seq.num_full_blocks - start
            limit = room if include_local else seq.restore_limit(start, room)
            if limit:
                self.host.prefetch(seq, start, limit)

    @property
    def available_blocks(self) -> int:
        return len(self.pool.free_ids) + len(self.pool.cached_ids)

    def _pages(self, end: int) -> int:
        return (end + self.block_size - 1) // self.block_size

    def _fit_prefix(
        self, seq: Sequence, token_budget: int | None
    ) -> tuple[list[int], int, int] | None:
        if token_budget is None:
            token_budget = seq.num_tokens
        if seq.block_table:
            raise ValueError("use reserve for an existing block table")
        if (
            token_budget <= 0
            or not seq.num_tokens
            or seq.num_blocks > self.pool.num_blocks
        ):
            return None

        hit = self.index.match(seq, self.pool)
        end = min(seq.num_tokens, len(hit) * self.block_size + token_budget)
        pages = self._pages(end)
        # Cached hits consume available pages. Only live hits are already paid for.
        room = self.available_blocks + sum(bid in self.pool.used_ids for bid in hit)
        if pages > room:
            return None
        return hit, pages, room

    def allocate(self, seq: Sequence, token_budget: int | None = None) -> None:
        if not self.try_allocate(seq, token_budget):
            raise RuntimeError("not enough KV blocks for sequence")

    def try_allocate(self, seq: Sequence, token_budget: int | None = None) -> bool:
        """Match once and claim only the prefix and the first scheduled chunk."""
        plan = self._fit_prefix(seq, token_budget)
        if plan is None:
            return False
        hit, pages, room = plan
        local = len(hit)
        leases = ()
        if (
            self.host is not None
            and self.prefix_backend != "noop"
            and local < seq.num_full_blocks
        ):
            # Each extra hit advances the first chunk by a page. Never let a host
            # hit make an otherwise feasible partial Prefill fail admission.
            spare = (
                seq.num_full_blocks - local if seq.num_blocks <= room else room - pages
            )
            limit = seq.restore_limit(local, spare)
            if limit:
                leases = self.host.acquire(seq, local, limit)
                pages = min(seq.num_blocks, pages + len(leases))
        # Reclaim every hit before fresh allocations can evict cached blocks.
        for bid in hit:
            self.pool.acquire(bid)
        seq.block_table[:] = hit
        restored = 0
        try:
            if local and self.host is not None:
                self.host.replenish(self.pool, seq, local)
            self._grow(seq, pages - local)
            for lease in leases:
                self.host.restore(self.pool, seq.block_table[local + restored], lease)
                restored += 1
                # A later failed submission can roll back the page table, but
                # cannot undo traffic already enqueued on the upload stream.
                seq.num_restored_pages += 1
        except BaseException:
            # Submitted copies release their own leases once DMA completes.
            for lease in leases[restored:]:
                lease.close()
            for i, bid in enumerate(seq.block_table):
                self.pool.release(bid, keep_cached=i < local)
            seq.block_table.clear()
            raise
        total = local + restored
        if restored:
            # The compute stream is now fenced on the transfers. This worker
            # can share the restored pages with later rows of this same batch.
            self.index.publish(seq, total, self.pool, start=local)
            self._record_pages(seq, local, total)
        seq.num_cached_tokens = total * self.block_size
        seq.num_prefix_tokens = seq.num_cached_tokens
        seq.num_published_blocks = total
        disk = sum(page.from_disk for page in leases) if restored else 0
        seq.num_host_tokens = (restored - disk) * self.block_size
        seq.num_disk_tokens = disk * self.block_size
        self.last_num_cached_tokens = seq.num_cached_tokens
        return True

    def _grow(self, seq: Sequence, count: int) -> None:
        for _ in range(count):
            bid = self.pool.allocate_fresh()
            seq.block_table.append(bid)
            if self.host is not None:
                self.host.transfer.before_reuse(bid)

    def reserve(self, seqs: list[Sequence], ends: list[int]) -> bool:
        """Reserve through exclusive token ends, or leave all tables unchanged."""
        needed = [
            max(0, self._pages(end) - len(seq.block_table))
            for seq, end in zip(seqs, ends, strict=True)
        ]
        if sum(needed) > self.available_blocks:
            return False
        for seq, count in zip(seqs, needed, strict=True):
            self._grow(seq, count)
        return True

    def sync_prefix(self, seq: Sequence, *, deferred: list[int] | None = None) -> int:
        """Publish confirmed full pages, retaining old IDs for any in-flight reader."""
        if self.prefix_backend == "noop":
            return 0
        start = seq.num_published_blocks
        # Sampled tokens have no KV yet. A full hit may replay its last token.
        end = seq.num_cached_tokens // self.block_size
        if end <= start:
            return start
        end = min(end, seq.num_full_blocks, len(seq.block_table))
        if end > start:
            shared = self.index.publish(seq, end, self.pool, start=start)
            if shared:
                self._deduplicate(seq, shared, deferred)
            self._record_pages(seq, start, end)
            seq.num_published_blocks = end
            if self.host is not None:
                self.host.backup(self.pool, seq, start, end)
        return end

    def _deduplicate(
        self, seq: Sequence, shared: list[int], deferred: list[int] | None
    ) -> None:
        # A concurrent writer published these pages after allocation. Pin each
        # indexed copy before returning the corresponding private storage.
        for i, bid in enumerate(shared, seq.num_published_blocks):
            old = seq.block_table[i]
            if old == bid:
                continue
            self.pool.acquire(bid)
            seq.block_table[i] = bid
            if deferred is None:
                self.pool.release(old, keep_cached=False)
            else:
                deferred.append(old)

    def release_replaced(self, blocks: list[int]) -> None:
        """Release private copies once the last reader of the old page table is done."""
        for bid in blocks:
            self.pool.release(bid, keep_cached=False)

    def deallocate(self, seq: Sequence, *, publish: bool = True) -> None:
        n_full = self.sync_prefix(seq) if publish else 0
        # Break recency ties in favor of shared prefixes: the tail goes
        # into the eviction queue first, the root last.
        for i in reversed(range(len(seq.block_table))):
            bid = seq.block_table[i]
            keep = i < n_full and self.index.can_cache(bid, self.pool)
            self.pool.release(bid, keep_cached=keep)
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        # Finished requests retain their admission counters for callers.
        if not seq.is_finished:
            seq.num_prefix_tokens = 0
            seq.num_host_tokens = 0
            seq.num_disk_tokens = 0
        seq.num_published_blocks = 0
