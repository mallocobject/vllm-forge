"""Bounded local overflow storage. Only evicted or excess KV pages reach disk."""

from __future__ import annotations

import logging
import mmap
import os
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import torch

from .page_store import Page, PageLease, PageStore

logger = logging.getLogger(__name__)


def _bytes(tensor: torch.Tensor) -> memoryview:
    return memoryview(tensor.view(torch.uint8).numpy()).cast("B")


def _checksum(key: bytes, data: memoryview) -> int:
    return zlib.crc32(data, zlib.crc32(key))


class DiskCache:
    def __init__(
        self, directory: Path, slots: int, host: PageStore, pages: torch.Tensor
    ):
        self.store = PageStore(directory, slots, host.page_bytes, host=False)
        self.host = host
        self.pages = pages
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="kv-prefetch")
        self._lock = threading.Lock()
        self._prefetching: set[bytes] = set()
        self.reads = self.writes = self.errors = 0

    def _view(self, slot: int) -> torch.Tensor:
        """Map just one on-disk slot. The tensor owns the view through DMA."""
        offset = slot * self.store.page_bytes
        skip = offset % mmap.ALLOCATIONGRANULARITY
        window = mmap.mmap(
            self.store.fd, skip + self.store.page_bytes, offset=offset - skip
        )
        return torch.frombuffer(window, dtype=self.pages.dtype, offset=skip).view_as(
            self.pages[0]
        )

    def _error(self, exc: BaseException) -> None:
        with self._lock:
            self.errors += 1
        logger.warning("KV disk operation skipped: %s", exc)

    def _write(
        self,
        page: Page,
        source: torch.Tensor | Callable[[torch.Tensor], bool],
    ) -> bool:
        dest = self.store.reserve(page.key, page.depth, time.time_ns(), page.parent)
        if dest is None:
            return self.store.contains(page.key)
        with closing(dest):
            offset = dest.slot * self.store.page_bytes
            if isinstance(source, torch.Tensor):
                data = _bytes(source)
                if os.pwrite(self.store.fd, data, offset) != len(data):
                    raise OSError("short write to KV cache")
            else:
                # Reserve backing space before touching the mapping. Disk full
                # must be a recoverable cache miss, not a SIGBUS during DMA.
                os.posix_fallocate(self.store.fd, offset, self.store.page_bytes)
                target = self._view(dest.slot)
                if not source(target):
                    # The L1 page was recycled before the download started.
                    self.store.keep_victim(dest)
                    return False
                data = _bytes(target)
            self.store.publish(dest, _checksum(page.key, data))
            with self._lock:
                self.writes += 1
        return True

    def spill(self, dest: PageLease) -> bool:
        """Save a host victim before reusing its exclusively locked slot."""
        if dest.victim is None:
            return True
        return self.overflow(dest.victim, self.pages[dest.slot])

    def overflow(
        self, page: Page, source: torch.Tensor | Callable[[torch.Tensor], bool]
    ) -> bool:
        try:
            return self._write(page, source)
        except OSError as exc:
            self._error(exc)
            return False

    def _complete(self, future: Future) -> None:
        if exc := future.exception():
            self._error(exc)

    def prefetch(self, keys: list[bytes], start: int) -> None:
        # Skip a tail warmed by another rank *before* queuing work. Admission
        # can consume those hints before the background reader even starts.
        end = len(keys)
        while end > 0 and start + end > self.host.slots:
            if not self.store.is_verified(keys[end - 1]):
                break
            end -= 1
        if end < len(keys):
            keys = keys[:end]
        if not keys:
            return
        with self._lock:
            if (
                keys[-1] in self._prefetching
                or len(self._prefetching) >= self.host.slots
            ):
                return
            self._prefetching.add(keys[-1])
        task = self._reader.submit(self._prefetch, keys, start)
        task.add_done_callback(self._complete)

    def _promote(self, source: PageLease, dest: PageLease) -> bool:
        data = _bytes(self.pages[dest.slot])
        if dest.victim is None:
            offset = source.slot * self.store.page_bytes
            if (
                os.preadv(self.store.fd, [data], offset) != len(data)
                or _checksum(source.key, data) != source.checksum
            ):
                self.store.invalidate(source)
                raise OSError("corrupt KV page, ignoring stored prefix")
        else:
            # Both tiers may be full. Swap into the very slot we are reading
            # so eviction cannot destroy the next page of the same prefix.
            disk = _bytes(self._view(source.slot))
            if _checksum(source.key, disk) != source.checksum:
                self.host.keep_victim(dest)
                self.store.invalidate(source)
                raise OSError("corrupt KV page, ignoring stored prefix")
            if self.store.contains(dest.victim.key):
                data[:] = disk
            elif self.store.replace(source, dest.victim):
                chunk = 256 << 10
                for start in range(0, len(data), chunk):
                    part = slice(start, start + chunk)
                    old = bytes(data[part])
                    data[part] = disk[part]
                    disk[part] = old
                self.store.publish(source, _checksum(source.key, disk))
                with self._lock:
                    self.writes += 1
            else:
                self.host.keep_victim(dest)
                return False
        self.host.publish(dest)
        with self._lock:
            self.reads += 1
        return True

    def _prefetch(self, keys: list[bytes], start: int) -> None:
        try:
            now = time.time_ns()
            for depth, key in enumerate(keys, start + 1):
                if self.host.contains(key):
                    continue
                hits = self.store.acquire([key])
                if not hits:
                    break
                with closing(hits[0]) as source:
                    if depth > self.host.slots:
                        self._warm_tail(source)
                        continue
                    dest = self.host.reserve(key, depth, now, source.page.parent)
                    if dest is None:
                        continue
                    with closing(dest):
                        if not self._promote(source, dest):
                            break
        finally:
            with self._lock:
                self._prefetching.remove(keys[-1])

    def _warm_tail(self, source: PageLease) -> None:
        if self.store.is_verified(source.key):
            return
        data = _bytes(self._view(source.slot))
        if _checksum(source.key, data) != source.checksum:
            self.store.invalidate(source)
            raise OSError("corrupt KV suffix, ignoring stored prefix")
        self.store.mark_verified(source)
        with self._lock:
            self.reads += 1

    def acquire_tail(self, key: bytes) -> tuple[PageLease, torch.Tensor] | None:
        """Consume an already warmed page without waiting for disk validation."""
        hits = self.store.acquire([key], verified_only=True)
        if not hits:
            return None
        lease = hits[0]
        try:
            data = self._view(lease.slot)
        except OSError as exc:
            lease.close()
            self._error(exc)
            return None
        return lease, data

    def flush(self) -> None:
        self._reader.submit(lambda: None).result()

    def close(self) -> None:
        self._reader.shutdown()
        self.pages = None
        self.store.close()
