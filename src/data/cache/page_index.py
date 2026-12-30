"""Derived, fixed-size index over the shared host page records."""

from __future__ import annotations

import heapq
from collections.abc import Iterator

import numpy as np

# The first three values are also the persistent slot states, in reuse order.
EMPTY, WRITING, READY, _BRANCH = range(4)
_BUCKET = np.dtype([("key", "S33"), ("slot", "<i4"), ("children", "<i4")], align=True)


def _layout(slots: int) -> np.dtype:
    # A slot contributes at most its own key and one missing parent. Even
    # with completely disjoint pairs the linear-probe table is at most 50% full.
    return np.dtype(
        [
            ("dirty", "u1"),
            ("ready", "<i4"),
            ("buckets", _BUCKET, 4 * slots),
            ("heap", "<i4", slots),
            ("position", "<i4", slots),
            ("rank", "u1", slots),
            ("age", "<u8", slots),
        ],
        align=True,
    )


class _Prefixes:
    """Linear probing with backward-shift deletion, shared by all workers."""

    def __init__(self, buckets: np.ndarray):
        self.buckets = buckets
        self.keys = buckets["key"]
        self.slots = buckets["slot"]
        self.children = buckets["children"]
        self.size = len(buckets)

    def clear(self) -> None:
        self.buckets[:] = (b"", -1, 0)

    def _home(self, key: bytes) -> int:
        # Prefix keys are already uniformly distributed digests. Python's
        # hash(bytes) is salted independently in each spawned process.
        return int.from_bytes(key[:8], "little") % self.size

    def _probe(self, key: bytes) -> int:
        i = self._home(key)
        while (other := self.keys[i]) and other != key:
            i = (i + 1) % self.size
        return i

    def find(self, key: bytes) -> int | None:
        slot = int(self.slots[self._probe(key)])
        return slot if slot >= 0 else None

    def child_count(self, key: bytes) -> int:
        return int(self.children[self._probe(key)])

    def update(
        self, key: bytes, *, slot: int | None = None, delta: int = 0
    ) -> tuple[int, int]:
        i = self._probe(key)
        if slot is None:
            slot = int(self.slots[i])
        children = int(self.children[i]) + delta
        # A child may publish before its parent, or survive a failed parent
        # transfer. Keep its parent count until the last child is removed.
        if slot >= 0 or children:
            self.buckets[i] = (key, slot, children)
        else:
            self._erase(i)
        return slot, children

    def _erase(self, hole: int) -> None:
        size = self.size
        i = (hole + 1) % size
        while key := self.keys[i]:
            home = self._home(key)
            if (hole - home) % size < (i - home) % size:
                # The hole lies on this entry's probe path, including wraparound.
                self.buckets[hole] = self.buckets[i]
                hole = i
            i = (i + 1) % size
        self.buckets[hole] = (b"", -1, 0)


class _Candidates:
    """Indexed min-heap. Free slots precede writers, then LRU leaves, then branches."""

    def __init__(self, data: np.ndarray, records: np.ndarray):
        self.heap = data["heap"]
        self.position = data["position"]
        self.rank = data["rank"]
        self.age = data["age"]
        self.touched = records["touched"]
        self.depth = records["depth"]

    def _priority(self, slot: int) -> tuple[int, int, int, int]:
        rank = int(self.rank[slot])
        if rank == READY:
            return rank, int(self.age[slot]), -int(self.depth[slot]), slot
        return rank, 0, 0, slot

    def _move(self, pos: int, slot: int) -> None:
        self.heap[pos] = slot
        self.position[slot] = pos

    def _down(self, pos: int, slot: int) -> None:
        priority = self._priority(slot)
        size = len(self.heap)
        while (child := 2 * pos + 1) < size:
            best = self._priority(int(self.heap[child]))
            if child + 1 < size:
                right = self._priority(int(self.heap[child + 1]))
                if right < best:
                    child += 1
                    best = right
            if priority <= best:
                break
            self._move(pos, best[-1])
            pos = child
        self._move(pos, slot)

    def rebuild(self) -> None:
        self.heap[:] = self.position[:] = np.arange(len(self.heap))
        self.age[:] = self.touched
        for pos in reversed(range(len(self.heap) // 2)):
            self._down(pos, int(self.heap[pos]))

    def update(self, slot: int, rank: int) -> None:
        self.rank[slot] = rank
        self.age[slot] = self.touched[slot]
        pos = int(self.position[slot])
        priority = self._priority(slot)
        while pos:
            parent = (pos - 1) // 2
            above = int(self.heap[parent])
            if self._priority(above) <= priority:
                break
            self._move(pos, above)
            pos = parent
        self._down(pos, slot)

    def is_leaf(self, slot: int) -> bool:
        return int(self.rank[slot]) == READY

    def refresh(self, slot: int) -> None:
        touched = self.touched[slot]
        if self.is_leaf(slot) and touched > self.age[slot]:
            self.age[slot] = touched
            self._down(int(self.position[slot]), slot)

    def __iter__(self) -> Iterator[int]:
        # Only expand a subtree when its best candidate is locked or protected.
        pending = [(self._priority(int(self.heap[0])), 0)]
        refreshed = set()
        while pending:
            (rank, age, _, slot), pos = heapq.heappop(pending)
            if rank == _BRANCH:
                return
            if (
                rank == READY
                and int(self.touched[slot]) > age
                and slot not in refreshed
            ):
                # A reader that lost the allocator race left a lower bound.
                # Repair it once per victim search, even under continuous reads.
                refreshed.add(slot)
                self.refresh(slot)
                heapq.heappush(pending, (self._priority(int(self.heap[pos])), pos))
                continue
            yield slot
            for child in (2 * pos + 1, 2 * pos + 2):
                if child < len(self.heap):
                    heapq.heappush(
                        pending, (self._priority(int(self.heap[child])), child)
                    )


class PageIndex:
    """The slot records remain authoritative if a worker dies during an edit."""

    @staticmethod
    def size(slots: int) -> int:
        return _layout(slots).itemsize

    def __init__(self, records: np.ndarray, buffer):
        self.records = records
        self.data = np.ndarray((), dtype=_layout(len(records)), buffer=buffer)
        self.prefixes = _Prefixes(self.data["buckets"])
        self.candidates = _Candidates(self.data, records)

    @property
    def dirty(self) -> bool:
        return bool(self.data["dirty"])

    @property
    def ready_count(self) -> int:
        return int(self.data["ready"])

    def begin(self) -> None:
        if self.dirty:
            self.rebuild()
        self.data["dirty"] = 1

    def commit(self) -> None:
        self.data["dirty"] = 0

    def rebuild(self) -> None:
        self.data["dirty"] = 1
        self.prefixes.clear()
        states = self.records["state"]
        self.data["ready"] = np.count_nonzero(states == READY)
        ranks = self.candidates.rank
        ranks[:] = states
        for slot in states.nonzero()[0]:
            record = self.records[slot]
            _, children = self.prefixes.update(record["key"], slot=int(slot))
            if children and int(states[slot]) == READY:
                ranks[slot] = _BRANCH
            if parent := record["parent"]:
                parent_slot, _ = self.prefixes.update(parent, delta=1)
                if parent_slot >= 0 and int(states[parent_slot]) == READY:
                    ranks[parent_slot] = _BRANCH
        self.candidates.rebuild()
        self.commit()

    def _child(self, parent: bytes, delta: int) -> None:
        if parent:
            slot, children = self.prefixes.update(parent, delta=delta)
            if slot >= 0 and int(self.records["state"][slot]) == READY:
                rank = _BRANCH if children else READY
                if int(self.candidates.rank[slot]) != rank:
                    self.candidates.update(slot, rank)

    def _unlink(self, record: np.void) -> None:
        if int(record["state"]) == READY:
            self.data["ready"] -= 1
        # An interrupted replacement must never expose bytes under a new key.
        record["state"] = EMPTY
        self.prefixes.update(record["key"], slot=-1)
        self._child(record["parent"], -1)

    def reserve(
        self, slot: int, key: bytes, parent: bytes, depth: int, touched: int
    ) -> None:
        record = self.records[slot]
        if int(record["state"]) != EMPTY:
            self._unlink(record)
        record["key"] = key
        record["parent"] = parent
        record["depth"] = depth
        record["touched"] = touched
        record["state"] = WRITING
        self.prefixes.update(key, slot=slot)
        self.candidates.update(slot, WRITING)
        self._child(parent, 1)

    def publish(self, slot: int) -> None:
        record = self.records[slot]
        record["state"] = READY
        self.data["ready"] += 1
        children = self.prefixes.child_count(record["key"])
        self.candidates.update(slot, _BRANCH if children else READY)

    def invalidate(self, slot: int) -> None:
        record = self.records[slot]
        self._unlink(record)
        record["key"] = record["parent"] = b""
        self.candidates.update(slot, EMPTY)

    def touch(self, slot: int, touched: int) -> None:
        self.records["touched"][slot] = touched
        if self.candidates.is_leaf(slot):
            self.candidates.update(slot, READY)
