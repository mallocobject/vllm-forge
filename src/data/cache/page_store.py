"""A fixed-capacity, process-shared directory for host KV pages."""

from __future__ import annotations

import fcntl
import mmap
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from typing import BinaryIO

import numpy as np

_HEADER = Struct("<8sQQ")
_MAGIC = b"FORGEKV2"
_EMPTY, _WRITING, _READY = range(3)
# Keys are at most 32 bytes. A nonzero terminator preserves trailing zeroes
# when reading a fixed-width NumPy byte string, including all-zero digests.
_RECORD = np.dtype(
    [
        ("touched", "<u8"),
        ("depth", "<u4"),
        ("", "V4"),  # Keep the offsets of the existing FORGEKV2 host layout.
        ("key", "S33"),
        ("parent", "S33"),
        ("state", "u1"),
    ],
    align=True,
)


def _encode(key: bytes) -> bytes:
    if not 1 <= len(key) <= 32:
        raise ValueError("KV keys must have between 1 and 32 bytes")
    return key + b"\x01"


@dataclass(slots=True)
class PageLease:
    """Hold a slot lock until the last DMA accessing its bytes completes."""

    slot: int
    key: bytes
    lock: BinaryIO
    writable: bool = False
    evicted: bool = False

    def close(self) -> None:
        self.lock.close()


class PageStore:
    """Readers and payload transfers need only the locks of their own slots."""

    def __init__(self, directory: Path, slots: int, page_bytes: int):
        if slots <= 0 or page_bytes <= 0:
            raise ValueError("slot count and page size must be positive")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.directory = directory
        self.path = directory / "pages.bin"
        self.slots = slots
        self.page_bytes = page_bytes
        self._mutex = threading.Lock()
        self.fd = -1
        self._mapping = None
        self._index = (directory / "index.bin").open("a+b", buffering=0)
        try:
            with self._allocator():
                self._init()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _allocator(self):
        # flock coordinates independent opens, the mutex coordinates threads
        # sharing this file description. Never hold either across a transfer.
        with self._mutex:
            fcntl.flock(self._index, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(self._index, fcntl.LOCK_UN)

    def _init(self) -> None:
        index_bytes = _HEADER.size + self.slots * _RECORD.itemsize
        payload_bytes = self.slots * self.page_bytes
        index_fd = self._index.fileno()
        header = _HEADER.pack(_MAGIC, self.slots, self.page_bytes)
        if os.fstat(index_fd).st_size == 0:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            # Reserve tmpfs space before any process registers the mapping.
            os.posix_fallocate(self.fd, 0, payload_bytes)
            # Reserve the entire mapped directory. A sparse index can fault
            # with SIGBUS on an unrelated future hit when the volume fills.
            try:
                self._index.write(header)
                os.posix_fallocate(index_fd, 0, index_bytes)
            except OSError:
                os.ftruncate(index_fd, 0)
                raise
        else:
            if (
                os.pread(index_fd, len(header), 0) != header
                or os.fstat(index_fd).st_size != index_bytes
            ):
                raise ValueError(
                    "cache already exists with a different capacity or page size"
                )
            self.fd = os.open(self.path, os.O_RDWR)
        if os.fstat(self.fd).st_size != payload_bytes:
            raise ValueError("incorrect KV cache segment size")
        self._locations: dict[bytes, int] = {}
        self._mapping = mmap.mmap(index_fd, index_bytes, access=mmap.ACCESS_WRITE)
        self._records = np.ndarray(
            self.slots, dtype=_RECORD, buffer=self._mapping, offset=_HEADER.size
        )

    def _find(self, encoded: bytes) -> int | None:
        # Common hits avoid scanning. A peer may have moved the page since
        # this process last used it, so a cached location is only a hint.
        slot = self._locations.get(encoded)
        if slot is not None and self._records[slot]["key"] == encoded:
            return slot
        matches = np.flatnonzero(self._records["key"] == encoded)
        if not matches.size:
            return None
        slot = int(matches[0])
        if len(self._locations) >= self.slots:
            self._locations.clear()
        self._locations[encoded] = slot
        return slot

    def contains(self, key: bytes, *, include_pending: bool = False) -> bool:
        """An advisory check. Acquire and revalidate before using the bytes."""
        encoded = _encode(key)
        slot = self._find(encoded)
        if slot is None:
            return False
        record = self._records[slot]
        state = record["state"]
        if state != _READY and not (include_pending and state == _WRITING):
            return False
        return record["key"] == encoded

    def _lock(self, slot: int, mode: int) -> BinaryIO | None:
        path = f"{self.directory}/{slot}.lock"
        handle = open(path, "a+b", buffering=0)  # noqa: SIM115 - PageLease owns the lock
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    def acquire(self, keys: list[bytes]) -> list[PageLease]:
        """Pin the contiguous ready prefix without taking an allocator lock."""
        leases = []
        now = time.time_ns()
        try:
            for key in keys:
                encoded = _encode(key)
                slot = self._find(encoded)
                if slot is None:
                    break
                lock = self._lock(slot, fcntl.LOCK_SH)
                if lock is None:
                    break
                record = self._records[slot]
                # A replacement could finish between the scan and the lock.
                if record["state"] != _READY or record["key"] != encoded:
                    lock.close()
                    break
                leases.append(PageLease(slot, key, lock))
                # Approximate LRU only. Concurrent readers may refresh this hint.
                record["touched"] = now
        except BaseException:
            for lease in leases:
                lease.close()
            raise
        return leases

    def _leaves(self, parent: bytes):
        records = self._records
        # In the common case the oldest page is already an unlocked leaf.
        # Avoid sorting the whole index while holding the allocator lock.
        ready = records["state"] == _READY
        if not ready.any():
            return
        # Readers can refresh timestamps concurrently, use a single snapshot.
        touched = records["touched"].copy()
        oldest = touched[ready].min()
        ties = np.flatnonzero(ready & (touched == oldest))
        slot = int(ties[records["depth"][ties].argmax()])
        key = records[slot]["key"]
        if key != parent and not (records["parent"] == key).any():
            yield slot
            ready[slot] = False
        parents = set(records["parent"][records["state"] != _EMPTY])
        parents.add(parent)
        # Older leaves go first. Prefer deeper leaves when timestamps tie.
        order = np.lexsort((~records["depth"], touched))
        for slot in order:
            record = records[slot]
            if ready[slot] and record["key"] not in parents:
                yield int(slot)

    @property
    def ready_count(self) -> int:
        return int(np.count_nonzero(self._records["state"] == _READY))

    def _candidates(self, parent: bytes):
        # An abandoned writer's exclusive lock is released by the OS.
        for state in (_EMPTY, _WRITING):
            for slot in np.flatnonzero(self._records["state"] == state):
                yield int(slot), state
        for slot in self._leaves(parent):
            yield slot, _READY

    def reserve(
        self,
        key: bytes,
        depth: int,
        touched: int,
        parent: bytes | None = None,
    ) -> PageLease | None:
        """Claim one slot, replacing an unlocked leaf if the pool is full."""
        encoded = _encode(key)
        previous = _encode(parent) if parent is not None else b""
        with self._allocator():
            existing = self._find(encoded)
            if existing is not None:
                state = self._records[existing]["state"]
                if state == _READY:
                    self._records[existing]["touched"] = touched
                    return None
                candidates = ((existing, state),)
            else:
                candidates = self._candidates(previous)
            for slot, state in candidates:
                lock = self._lock(slot, fcntl.LOCK_EX)
                if lock is None:
                    continue
                record = self._records[slot]
                if record["state"] != state:
                    # A writer published while we were checking for a dead writer.
                    lock.close()
                    continue
                # No write-back. A failed or interrupted copy stays unreadable.
                record["state"] = _WRITING
                record["key"] = encoded
                record["parent"] = previous
                record["depth"] = depth
                record["touched"] = touched
                return PageLease(
                    slot, key, lock, writable=True, evicted=state == _READY
                )
        return None

    def publish(self, lease: PageLease) -> None:
        if lease.lock.closed or not lease.writable:
            raise RuntimeError("publication requires an exclusive page lease")
        # flock conversions can briefly release the old lock. Keep allocators
        # out until the downgrade has completed and readers can see READY.
        with self._allocator():
            fcntl.flock(lease.lock, fcntl.LOCK_SH)
            self._records[lease.slot]["state"] = _READY
            lease.writable = False

    def invalidate(self, lease: PageLease) -> None:
        if lease.lock.closed or not lease.writable:
            raise RuntimeError("invalidation requires an exclusive page lease")
        with self._allocator():
            record = self._records[lease.slot]
            record["state"] = _EMPTY
            record["key"] = b""
            record["parent"] = b""
            lease.writable = False

    def close(self) -> None:
        if self._mapping is not None:
            self._records = None
            self._mapping.close()
            self._mapping = None
        self._index.close()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
