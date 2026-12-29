"""Bounded background L2 eviction and L3 writes, independent of CUDA completion."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from typing import Protocol

import torch

from .disk_cache import DiskCache
from .page_store import Page


class Download(Protocol):
    cancelled: bool

    def __call__(
        self, target: torch.Tensor, release: Callable[[bool], None] | None = None
    ) -> bool: ...


class CacheIO:
    """One writer per worker, with a single elected reclaimer per shared pool."""

    def __init__(self, disk: DiskCache):
        self.disk = disk
        self.host = disk.host
        # Never carve a permanent reserve out of tiny host pools.
        margin = self.host.slots // 10
        self.high = self.host.slots - margin
        self.low = self.high - margin
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="kv-writeback")
        self._lock = threading.Lock()
        self._pending: dict[bytes, Future[bool]] = {}
        self._drain: Future[None] | None = None
        self.writes = self.dropped = self.evicted = 0

    def poll(self, *, wait: bool = False) -> None:
        # The writer runs FIFO. Only the engine thread changes this directory.
        while self._pending:
            key = next(iter(self._pending))
            if not wait and not self._pending[key].done():
                break
            if not self._pending.pop(key).result():
                self.dropped += 1

    def pending(self, key: bytes) -> bool:
        return key in self._pending

    def submit(
        self, page: Page, touched: int, capture: Callable[[], Download], limit: int
    ) -> None:
        # Only descriptors queue here. The deferred source can be cancelled at
        # any time before packing, even while a disk write is in progress.
        if len(self._pending) >= limit:
            self.dropped += 1
            return
        # Record the producer event on the calling stream, only after admission.
        self._pending[page.key] = self._writer.submit(
            self._write, page, touched, capture()
        )

    def _write(self, page: Page, touched: int, download: Download) -> bool:
        if download.cancelled:
            return False
        if page.depth > self.host.slots:
            return self.disk.overflow(page, download)
        dest = self.host.reserve(page.key, page.depth, touched, page.parent)
        if dest is None:
            if self.host.contains(page.key, include_pending=True):
                return True
            # All eligible leaves may be pinned by readers on other GPUs.
            return self.disk.overflow(page, download)
        with closing(dest):
            if not self.disk.spill(dest) or not download(self.disk.pages[dest.slot]):
                self.host.keep_victim(dest)
                return False
            self.host.publish(dest)
            self.writes += 1
        if self._under_pressure():
            self._reclaim()
        return True

    def _under_pressure(self) -> bool:
        return self.high != self.low and self.host.ready_count >= self.high

    def maintain(self) -> None:
        """Run from a publication callback. Coalesce pressure notifications."""
        if not self._under_pressure():
            return
        with self._lock:
            if self._drain is not None:
                if not self._drain.done():
                    return
                self._drain.result()
            self._drain = self._writer.submit(self._reclaim)

    def _reclaim(self) -> None:
        with self.host.reclaimer() as elected:
            if not elected or not self._under_pressure():
                return
            # Bound a single pass even if other workers keep producing pages.
            for _ in range(self.host.slots - self.low):
                if self.host.ready_count <= self.low:
                    break
                victim = self.host.cold_leaf()
                if victim is None:
                    break
                with closing(victim):
                    if not self.disk.spill(victim):
                        break
                    if self.host.evict_leaf(victim, self.low):
                        self.evicted += 1

    def flush(self) -> None:
        self.poll(wait=True)
        with self._lock:
            if self._drain is not None:
                self._drain.result()
                self._drain = None

    def close(self) -> None:
        self._writer.shutdown()
        self.flush()
