"""Fixed-offset KV storage and a shared, memory-mapped slot directory."""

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
        ("checksum", "<u4"),
        ("key", "S33"),
        ("parent", "S33"),
        ("state", "u1"),
        ("verified", "u1"),
    ],
    align=True,
)


def _encode(key: bytes) -> bytes:
    if not 1 <= len(key) <= 32:
        raise ValueError("KV keys must have between 1 and 32 bytes")
    return key + b"\x01"


@dataclass(frozen=True, slots=True)
class Page:
    key: bytes
    depth: int
    parent: bytes | None


@dataclass(slots=True)
class PageLease:
    """The slot lock protects the bytes through the last DMA or disk operation."""

    slot: int
    page: Page
    checksum: int | None
    lock: BinaryIO
    victim: Page | None = None

    @property
    def key(self) -> bytes:
        return self.page.key

    def close(self) -> None:
        self.lock.close()


class PageIndex:
    """Read-only directory for routing hints. Does not map or pin any KV data."""

    def __init__(self, directory: Path):
        with (directory / "index.bin").open("rb") as index:
            magic, self.slots, _ = _HEADER.unpack(index.read(_HEADER.size))
            if magic != _MAGIC:
                raise ValueError("incompatible KV cache index")
            self._map_index(index.fileno(), mmap.ACCESS_READ)

    def _map_index(self, fd: int, access: int) -> None:
        self._locations: dict[bytes, int] = {}
        size = _HEADER.size + self.slots * _RECORD.itemsize
        self._mapping = mmap.mmap(fd, size, access=access)
        self._records = np.ndarray(
            self.slots, dtype=_RECORD, buffer=self._mapping, offset=_HEADER.size
        )

    def close(self) -> None:
        if self._mapping is not None:
            self._records = None
            self._mapping.close()
            self._mapping = None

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


class PageStore(PageIndex):
    """Readers and payload transfers need only the locks of their own slots."""

    def __init__(self, directory: Path, slots: int, page_bytes: int, *, host: bool):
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
                self._init(host)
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

    def _init(self, host: bool) -> None:
        index_bytes = _HEADER.size + self.slots * _RECORD.itemsize
        payload_bytes = self.slots * self.page_bytes
        index_fd = self._index.fileno()
        header = _HEADER.pack(_MAGIC, self.slots, self.page_bytes)
        if os.fstat(index_fd).st_size == 0:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            if host:
                # Reserve tmpfs space before any process registers the mapping.
                os.posix_fallocate(self.fd, 0, payload_bytes)
            else:
                os.ftruncate(self.fd, payload_bytes)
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
        self._map_index(index_fd, mmap.ACCESS_WRITE)
        if not host:
            # A shared lock lives for the duration of each disk user's open.
            # The first user after a restart must recheck all cold payloads.
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                self._records["verified"].fill(0)
            fcntl.flock(self.fd, fcntl.LOCK_SH)

    def _lock(self, slot: int, mode: int) -> BinaryIO | None:
        path = f"{self.directory}/{slot}.lock"
        handle = open(path, "a+b", buffering=0)  # noqa: SIM115 - PageLease owns the lock
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
        return handle

    @staticmethod
    def _page(record) -> Page:
        parent = bytes(record["parent"])
        return Page(
            bytes(record["key"])[:-1], int(record["depth"]), parent[:-1] or None
        )

    def acquire(
        self, keys: list[bytes], *, verified_only: bool = False
    ) -> list[PageLease]:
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
                if (
                    record["state"] != _READY
                    or record["key"] != encoded
                    or (verified_only and not record["verified"])
                ):
                    lock.close()
                    break
                if verified_only:
                    record["verified"] = 0
                leases.append(
                    PageLease(slot, self._page(record), int(record["checksum"]), lock)
                )
                # Approximate LRU only. Concurrent readers may refresh this hint.
                record["touched"] = now
        except BaseException:
            for lease in leases:
                lease.close()
            raise
        return leases

    def is_verified(self, key: bytes) -> bool:
        slot = self._find(_encode(key))
        return slot is not None and bool(self._records[slot]["verified"])

    def mark_verified(self, lease: PageLease) -> None:
        # A read lock pins this specific slot generation through verification.
        if lease.lock.closed or lease.checksum is None:
            raise RuntimeError("verification requires a live read lease")
        self._records[lease.slot]["verified"] = 1

    def _leaves(self, parent: bytes | None = None):
        records = self._records
        # In the common case the oldest page is already an unlocked leaf.
        # Avoid sorting a large disk index while holding the allocator lock.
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

    @contextmanager
    def reclaimer(self):
        """Elect at most one water-mark writer across the shared host pool."""
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def cold_leaf(self) -> PageLease | None:
        """Keep the original entry intact until the background spill succeeds."""
        with self._allocator():
            for slot in self._leaves():
                lock = self._lock(slot, fcntl.LOCK_EX)
                if lock is not None:
                    page = self._page(self._records[slot])
                    return PageLease(slot, page, None, lock, page)
        return None

    def evict_leaf(self, lease: PageLease, low: int) -> bool:
        """A new child may have appeared while the device was writing to disk."""
        if (
            lease.lock.closed
            or lease.checksum is not None
            or lease.page != lease.victim
        ):
            raise RuntimeError("eviction requires a live cold leaf lease")
        with self._allocator():
            if (
                self.ready_count <= low
                or (self._records["parent"] == _encode(lease.key)).any()
            ):
                return False
            self._clear(lease.slot)
            return True

    def _candidates(self, parent: bytes, evict: bool):
        # The foreground free-slot probe should not open every writer's
        # lock file. The background allocator can reclaim abandoned leases.
        for state in (_EMPTY, _WRITING) if evict else (_EMPTY,):
            for slot in np.flatnonzero(self._records["state"] == state):
                yield int(slot), state
        if evict:
            for slot in self._leaves(parent):
                yield slot, _READY

    def _claim(self, slot: int, page: Page, touched: int) -> None:
        # A crash during overwrite leaves an unreadable, reclaimable slot.
        record = self._records[slot]
        record["state"] = _WRITING
        record["verified"] = 0
        record["key"] = _encode(page.key)
        record["parent"] = _encode(page.parent) if page.parent else b""
        record["depth"] = page.depth
        record["touched"] = touched

    def reserve(
        self,
        key: bytes,
        depth: int,
        touched: int,
        parent: bytes | None = None,
        *,
        evict: bool = True,
    ) -> PageLease | None:
        """Claim one slot. Its previous bytes remain intact under the exclusive lock."""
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
                candidates = self._candidates(previous, evict)
            for slot, state in candidates:
                lock = self._lock(slot, fcntl.LOCK_EX)
                if lock is None:
                    continue
                record = self._records[slot]
                if record["state"] != state:
                    # A writer published while we were checking for a dead writer.
                    lock.close()
                    continue
                victim = self._page(record) if record["state"] == _READY else None
                page = Page(key, depth, parent)
                self._claim(slot, page, touched)
                return PageLease(slot, page, None, lock, victim)
        return None

    def replace(self, lease: PageLease, page: Page) -> bool:
        """Upgrade a disk reader for a swap. A failed upgrade must be closed."""
        with self._allocator():
            if self._find(_encode(page.key)) is not None:
                return False
            try:
                fcntl.flock(lease.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            if self._records[lease.slot]["state"] != _READY:
                return False
            self._claim(lease.slot, page, time.time_ns())
            lease.page = page
            lease.checksum = None
            return True

    def keep_victim(self, lease: PageLease) -> None:
        """Undo a host reservation when the spill failed before overwriting bytes."""
        if lease.lock.closed or lease.checksum is not None:
            raise RuntimeError("rollback requires an exclusive page lease")
        victim = lease.victim
        with self._allocator():
            record = self._records[lease.slot]
            if victim is None or self._find(_encode(victim.key)) is not None:
                self._clear(lease.slot)
                return
            self._claim(lease.slot, victim, time.time_ns())
            record["state"] = _READY

    def publish(self, lease: PageLease, checksum: int = 0) -> None:
        if lease.lock.closed or lease.checksum is not None:
            raise RuntimeError("publication requires an exclusive page lease")
        # flock conversions can briefly release the old lock. Keep allocators
        # out until the downgrade has completed and readers can see READY.
        with self._allocator():
            record = self._records[lease.slot]
            record["checksum"] = checksum
            fcntl.flock(lease.lock, fcntl.LOCK_SH)
            record["state"] = _READY
            lease.checksum = checksum

    def invalidate(self, lease: PageLease) -> None:
        """A bad read is a miss. Other readers still protect the physical bytes."""
        if lease.lock.closed:
            raise RuntimeError("invalidation requires a live page lease")
        with self._allocator():
            self._clear(lease.slot)

    def _clear(self, slot: int) -> None:
        record = self._records[slot]
        record["state"] = _EMPTY
        record["verified"] = 0
        record["key"] = b""
        record["parent"] = b""

    def close(self) -> None:
        super().close()
        self._index.close()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
