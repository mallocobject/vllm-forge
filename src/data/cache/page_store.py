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

import numpy as np

from .page_index import READY, WRITING, PageIndex

_HEADER = Struct("<8sQQ")
_MAGIC = b"FORGEKV2"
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
        ("reused", "u1"),  # One byte of FORGEKV2 tail padding, zero in older pools.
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
    lock_fd: int
    writable: bool = False
    evicted: bool = False

    def close(self) -> None:
        if self.lock_fd >= 0:
            fd, self.lock_fd = self.lock_fd, -1
            os.close(fd)

    def __del__(self):
        self.close()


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
        self._mapping = self._lookup_map = None
        self._lookup = None
        self._index = (directory / "index.bin").open("a+b", buffering=0)
        try:
            with self._directory_lock():
                self._init()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _directory_lock(self, *, blocking: bool = True):
        # flock coordinates independent opens, the mutex coordinates threads
        # sharing this file description. Never hold either across a transfer.
        if not self._mutex.acquire(blocking=blocking):
            yield False
            return
        try:
            mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            try:
                fcntl.flock(self._index, mode)
            except BlockingIOError:
                if blocking:
                    raise
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(self._index, fcntl.LOCK_UN)
        finally:
            self._mutex.release()

    @contextmanager
    def _allocator(self, *, blocking: bool = True):
        with self._directory_lock(blocking=blocking) as locked:
            if locked:
                self._lookup.begin()
            yield locked
            if locked:
                self._lookup.commit()

    def _read_index(self) -> PageIndex:
        # A dirty index can mean a live edit or a dead writer. Only repair
        # the latter. Readers can race a live edit and revalidate by slot.
        lookup = self._lookup
        if lookup.dirty:
            with self._directory_lock(blocking=False) as locked:
                if locked and lookup.dirty:
                    lookup.rebuild()
        return lookup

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
        self._mapping = mmap.mmap(index_fd, index_bytes, access=mmap.ACCESS_WRITE)
        self._records = np.ndarray(
            self.slots, dtype=_RECORD, buffer=self._mapping, offset=_HEADER.size
        )
        self._keys = self._records["key"]
        self._states = self._records["state"]
        self._open_lookup()

    def _open_lookup(self) -> None:
        # A shared lock on the payload file lasts for the mapping's lifetime.
        # The first opener can rebuild from FORGEKV2, including older pools
        # without a prefix table. Other workers attach without a slot scan.
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            first = True
        except BlockingIOError:
            first = False
        size = PageIndex.size(self.slots)
        with (self.directory / "prefix.bin").open("a+b", buffering=0) as file:
            if first:
                os.posix_fallocate(file.fileno(), 0, size)
                os.ftruncate(file.fileno(), size)
            elif os.fstat(file.fileno()).st_size != size:
                raise ValueError("incompatible live KV prefix index")
            self._lookup_map = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
        self._lookup = PageIndex(self._records, self._lookup_map)
        if first or self._lookup.dirty:
            self._lookup.rebuild()
        fcntl.flock(self.fd, fcntl.LOCK_SH)

    def contains(self, key: bytes, *, include_pending: bool = False) -> bool:
        """An advisory check. Acquire and revalidate before using the bytes."""
        encoded = _encode(key)
        slot = self._read_index().prefixes.find(encoded)
        if slot is None:
            return False
        state = int(self._states[slot])
        return (state == READY or (include_pending and state == WRITING)) and (
            self._keys[slot] == encoded
        )

    def _lock(self, slot: int, mode: int) -> int | None:
        fd = os.open(f"{self.directory}/{slot}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        return fd

    def acquire(self, keys: list[bytes]) -> list[PageLease]:
        """Pin the contiguous ready prefix without waiting for the allocator."""
        leases = []
        now = time.time_ns()
        index = self._read_index()
        order = index.candidates
        try:
            for key in keys:
                encoded = _encode(key)
                slot = index.prefixes.find(encoded)
                if slot is None or int(self._states[slot]) != READY:
                    break
                fd = self._lock(slot, fcntl.LOCK_SH)
                if fd is None:
                    break
                # A replacement could finish between the probe and the lock.
                if int(self._states[slot]) != READY or self._keys[slot] != encoded:
                    os.close(fd)
                    break
                leases.append(PageLease(slot, key, fd))
                order.touched[slot] = now
            if not leases:
                return leases
            # Only the last page of a contiguous prefix can be a leaf. Its
            # lease pins the key while we record reuse, even if the allocator
            # is busy and must finish the promotion during victim selection.
            last = leases[-1].slot
            if order.mark_reused(last):
                with self._allocator(blocking=False) as acquired:
                    if acquired:
                        order.refresh(last)
        except BaseException:
            for lease in leases:
                lease.close()
            raise
        return leases

    @property
    def ready_count(self) -> int:
        return self._read_index().ready_count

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
            existing = self._lookup.prefixes.find(encoded)
            if existing is not None:
                if int(self._states[existing]) == READY:
                    self._lookup.candidates.refresh(existing, touched)
                    return None
                candidates = (existing,)
            else:
                candidates = self._lookup.candidates
            for slot in candidates:
                evicted = int(self._states[slot]) == READY
                if evicted and self._keys[slot] == previous:
                    continue
                # A dead writer releases its exclusive lock automatically.
                fd = self._lock(slot, fcntl.LOCK_EX)
                if fd is None:
                    continue
                try:
                    self._lookup.reserve(slot, encoded, previous, depth, touched)
                    return PageLease(slot, key, fd, writable=True, evicted=evicted)
                except BaseException:
                    os.close(fd)
                    raise
        return None

    def publish(self, lease: PageLease) -> None:
        if lease.lock_fd < 0 or not lease.writable:
            raise RuntimeError("publication requires an exclusive page lease")
        # flock conversions can briefly release the old lock. Keep allocators
        # out until the downgrade has completed and readers can see READY.
        with self._allocator():
            fcntl.flock(lease.lock_fd, fcntl.LOCK_SH)
            self._lookup.publish(lease.slot)
            lease.writable = False

    def invalidate(self, lease: PageLease) -> None:
        if lease.lock_fd < 0 or not lease.writable:
            raise RuntimeError("invalidation requires an exclusive page lease")
        with self._allocator():
            self._lookup.invalidate(lease.slot)
            lease.writable = False

    def close(self) -> None:
        self._lookup = None
        if self._lookup_map is not None:
            self._lookup_map.close()
            self._lookup_map = None
        if self._mapping is not None:
            self._keys = self._states = self._records = None
            self._mapping.close()
            self._mapping = None
        self._index.close()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
