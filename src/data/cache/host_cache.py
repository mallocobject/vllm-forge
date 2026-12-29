"""A shared, page-major host tier. No worker-local physical IDs leave this process."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol

import torch

from ..block_pool import BlockPool
from ..sequence import Sequence
from .cache_io import CacheIO, Download
from .disk_cache import DiskCache
from .page_store import Page, PageLease, PageStore


class PageTransfer(Protocol):
    shape: tuple[int, ...]
    dtype: torch.dtype

    def register(self, pages: torch.Tensor) -> None: ...
    def poll(self) -> None: ...
    def before_reuse(self, bid: int) -> None: ...
    def backup(self, pool: BlockPool, bid: int) -> Download: ...
    def restore(
        self,
        pool: BlockPool,
        bid: int,
        page: torch.Tensor,
        release: Callable[[bool], None],
    ) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


@dataclass(slots=True)
class ReadPage:
    lease: PageLease
    tensor: torch.Tensor
    from_disk: bool = False

    def close(self) -> None:
        self.lease.close()


class HostCache:
    def __init__(
        self,
        transfer: PageTransfer,
        *,
        namespace: str,
        slots: int,
        directory: str | None = None,
        disk_directory: str | None = None,
        disk_slots: int = 0,
    ):
        self.transfer = transfer
        self.disk: DiskCache | None = None
        self.io: CacheIO | None = None
        self._closed = False
        self._temp = None
        self.reads = self._writes = self._dropped = 0
        try:
            if (
                not namespace
                or namespace in (".", "..")
                or Path(namespace).name != namespace
            ):
                raise ValueError("expected a single cache namespace")
            if bool(disk_directory) != bool(disk_slots):
                raise ValueError("set disk_directory and disk_slots together")
            if directory is None:
                self._temp = tempfile.TemporaryDirectory(
                    prefix="forge-", dir="/dev/shm"
                )
                directory = self._temp.name
            elements = math.prod(transfer.shape)
            self.store = PageStore(
                Path(directory) / namespace / "host",
                slots,
                elements * transfer.dtype.itemsize,
                host=True,
            )
            self.pages = torch.from_file(
                str(self.store.path),
                shared=True,
                size=slots * elements,
                dtype=transfer.dtype,
            ).view(slots, *transfer.shape)
            transfer.register(self.pages)
            if disk_directory:
                self.disk = DiskCache(
                    Path(disk_directory) / namespace / "disk",
                    disk_slots,
                    self.store,
                    self.pages,
                )
                self.io = CacheIO(self.disk)
        except BaseException:
            self.close()
            raise

    def prefetch(self, seq: Sequence, start: int, limit: int) -> None:
        end = min(seq.num_full_blocks, start + limit, self.capacity)
        if self.disk is not None and start < end:
            self.disk.prefetch(seq.storage_keys(end, start=start), start)

    @property
    def capacity(self) -> int:
        return self.store.slots + (self.disk.store.slots if self.disk else 0)

    @property
    def writes(self) -> int:
        return self._writes + (self.io.writes if self.io else 0)

    @property
    def dropped(self) -> int:
        return self._dropped + (self.io.dropped if self.io else 0)

    def acquire(self, seq: Sequence, start: int, limit: int) -> list[ReadPage]:
        end = min(seq.num_full_blocks, start + limit, self.capacity)
        if end <= start:
            return []
        self.transfer.poll()
        middle = max(start, min(end, self.store.slots))
        hits = self.store.acquire(seq.storage_keys(middle, start=start))
        pages = [ReadPage(lease, self.pages[lease.slot]) for lease in hits]
        if self.disk and middle < end and start + len(hits) == middle:
            try:
                for key in seq.storage_keys(end, start=middle):
                    hit = self.disk.acquire_tail(key)
                    if hit is None:
                        break
                    pages.append(ReadPage(*hit, from_disk=True))
            except BaseException:
                for page in pages:
                    page.close()
                raise
        return pages

    def restore(self, pool: BlockPool, bid: int, page: ReadPage) -> None:
        self.transfer.restore(pool, bid, page.tensor, lambda _ok: page.close())
        if not page.from_disk:
            self.reads += 1

    def replenish(self, pool: BlockPool, seq: Sequence, local: int) -> None:
        """Repair an evicted L2 copy on an L1 hit, without waiting for a transfer."""
        end = min(local, self.store.slots)
        for i, key in enumerate(seq.storage_keys(end)):
            if not self.store.contains(key):
                # The background writer rechecks for duplicates and pending copies.
                self.backup(pool, seq, i, end)
                break

    def backup(self, pool: BlockPool, seq: Sequence, start: int, end: int) -> None:
        self.transfer.poll()
        if self.io:
            self.io.poll()
        touched = time.time_ns()
        end = min(end, self.capacity)
        if start >= end:
            return
        parent = seq.storage_keys(start, start=start - 1)[0] if start else None
        for i, key in enumerate(seq.storage_keys(end, start=start), start):
            page = Page(key, i + 1, parent)
            parent = key
            if self.io and self.io.pending(key):
                continue
            self._backup_page(pool, seq.block_table[i], page, touched)

    def _backup_page(self, pool: BlockPool, bid: int, page: Page, touched: int) -> None:
        # Only the background writer can reclaim a slot requiring a disk copy.
        if page.depth <= self.store.slots:
            lease = self.store.reserve(
                page.key, page.depth, touched, page.parent, evict=self.io is None
            )
            if lease is not None:
                self._download(pool, bid, lease)
                return
            if self.store.contains(page.key, include_pending=True):
                return
        if self.io is None:
            self._dropped += 1
            return
        self.io.submit(
            page, touched, partial(self.transfer.backup, pool, bid), pool.num_blocks
        )

    def _download(self, pool: BlockPool, bid: int, lease: PageLease) -> None:
        # A successful submission transfers the lease to the completion callback.
        submitted = False
        try:
            download = self.transfer.backup(pool, bid)
            submitted = download(self.pages[lease.slot], partial(self._publish, lease))
            if not submitted:
                self.store.keep_victim(lease)
                self._dropped += 1
        finally:
            if not submitted:
                lease.close()

    def _publish(self, lease: PageLease, ok: bool) -> None:
        with closing(lease):
            if not ok:
                self.store.invalidate(lease)
                return
            self.store.publish(lease)
            self._writes += 1
        if self.io:
            self.io.maintain()

    def flush(self) -> None:
        self.transfer.flush()
        if self.io:
            self.io.flush()
        if self.disk:
            self.disk.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Drain publication callbacks, then the writer, before unregistering
        # the mapping. Run all cleanups even on a failed DMA or partial init.
        with ExitStack() as cleanup:
            if self._temp:
                cleanup.callback(self._temp.cleanup)
            if hasattr(self, "store"):
                cleanup.callback(self.store.close)
            if self.disk:
                cleanup.callback(self.disk.close)
            cleanup.callback(self.transfer.close)
            if self.io:
                cleanup.callback(self.io.close)
            self.pages = None
            self.transfer.flush()
