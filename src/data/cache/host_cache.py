"""A shared, page-major host tier. No worker-local physical IDs leave this process."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from typing import Protocol

import torch

from ..block_pool import BlockPool
from ..sequence import Sequence
from .page_store import PageLease, PageStore


class PageTransfer(Protocol):
    shape: tuple[int, ...]
    dtype: torch.dtype

    def register(self, pages: torch.Tensor) -> None: ...
    def poll(self) -> None: ...
    def before_reuse(self, bid: int) -> None: ...
    def backup(
        self,
        pool: BlockPool,
        bid: int,
        page: torch.Tensor,
        release: Callable[[bool], None],
    ) -> None: ...
    def restore(
        self,
        pool: BlockPool,
        bid: int,
        page: torch.Tensor,
        release: Callable[[bool], None],
    ) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class HostCache:
    def __init__(
        self,
        transfer: PageTransfer,
        *,
        namespace: str,
        slots: int,
        directory: str | None = None,
    ):
        self.transfer = transfer
        self._closed = False
        self._temp = None
        self.reads = self.writes = self.evictions = self.dropped = 0
        try:
            if (
                not namespace
                or namespace in (".", "..")
                or Path(namespace).name != namespace
            ):
                raise ValueError("expected a single cache namespace")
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
            )
            self.pages = torch.from_file(
                str(self.store.path),
                shared=True,
                size=slots * elements,
                dtype=transfer.dtype,
            ).view(slots, *transfer.shape)
            transfer.register(self.pages)
        except BaseException:
            self.close()
            raise

    def acquire(self, seq: Sequence, start: int, limit: int) -> list[PageLease]:
        end = min(seq.num_full_blocks, start + limit, self.store.slots)
        if end <= start:
            return []
        self.transfer.poll()
        return self.store.acquire(seq.storage_keys(end, start=start))

    def restore(self, pool: BlockPool, bid: int, lease: PageLease) -> None:
        self.transfer.restore(
            pool, bid, self.pages[lease.slot], lambda _ok: lease.close()
        )
        self.reads += 1

    def replenish(self, pool: BlockPool, seq: Sequence, local: int) -> None:
        """Repair an evicted L2 copy on an L1 hit, without waiting for a transfer."""
        end = min(local, self.store.slots)
        for i, key in enumerate(seq.storage_keys(end)):
            if not self.store.contains(key):
                # reserve() rechecks duplicates and handles abandoned writes.
                self.backup(pool, seq, i, end)
                break

    def backup(self, pool: BlockPool, seq: Sequence, start: int, end: int) -> None:
        self.transfer.poll()
        # A prefix longer than the entire pool cannot be retained. Prefer its head.
        end = min(end, self.store.slots)
        if start >= end:
            return
        touched = time.time_ns()
        parent = seq.storage_keys(start, start=start - 1)[0] if start else None
        for i, key in enumerate(seq.storage_keys(end, start=start), start):
            lease = self.store.reserve(key, i + 1, touched, parent)
            parent = key
            if lease is None:
                if self.store.contains(key, include_pending=True):
                    continue
                # All candidate slots are pinned. Do not wait or create a gap.
                self.dropped += end - i
                return
            if lease.evicted:
                self.evictions += 1
            try:
                self.transfer.backup(
                    pool,
                    seq.block_table[i],
                    self.pages[lease.slot],
                    partial(self._publish, lease),
                )
            except BaseException:
                self._publish(lease, False)
                raise

    def _publish(self, lease: PageLease, ok: bool) -> None:
        with closing(lease):
            if ok:
                self.store.publish(lease)
                self.writes += 1
            else:
                self.store.invalidate(lease)

    def flush(self) -> None:
        self.transfer.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Unregister the mapping only after all DMA callbacks release their slots.
        with ExitStack() as cleanup:
            if self._temp:
                cleanup.callback(self._temp.cleanup)
            if hasattr(self, "store"):
                cleanup.callback(self.store.close)
            self.transfer.close()
            self.pages = None
