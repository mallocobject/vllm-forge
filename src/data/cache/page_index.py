"""Derived, fixed-size index over the shared host page records."""

from __future__ import annotations

import heapq
from collections.abc import Iterator

import numpy as np

# Only EMPTY, WRITING and READY are stored in the page records. In the
# eviction index, READY denotes a probationary leaf.
EMPTY, WRITING, READY, _PROTECTED, _BRANCH = range(5)
_LEAF_RANKS = (READY, _PROTECTED)
_BUCKET = np.dtype([("key", "S33"), ("slot", "<i4"), ("children", "<i4")], align=True)


def _layout(slots: int) -> np.dtype:
    # A slot contributes at most its own key and one missing parent. Even
    # with completely disjoint pairs the linear-probe table is at most 50% full.
    return np.dtype(
        [
            ("dirty", "u1"),
            ("ready", "<i4"),
            ("buckets", _BUCKET, 4 * slots),
            ("split", "<i8"),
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


class _EvictionOrder:
    """Leaf SLRU with two heaps growing from opposite ends of a shared array.

    The first orders empty slots, writers, probationary leaves and branches.
    The second contains only protected leaves. Positions are heap-relative.
    """

    def __init__(self, data: np.ndarray, records: np.ndarray):
        # Heap comparisons read individual Python integers. Keep zero-copy
        # typed views here and use NumPy for bulk initialization in rebuild().
        self.split = data["split"]
        self.protected_limit = len(records) * 3 // 4
        self.heap = memoryview(data["heap"])
        self.position = memoryview(data["position"])
        self.rank = memoryview(data["rank"])
        self.age = memoryview(data["age"])
        self.touched = memoryview(records["touched"])
        self.depth = memoryview(records["depth"])
        self.reused = memoryview(records["reused"])

    def _segment(self, rank: int) -> memoryview:
        split = int(self.split)
        if rank == _PROTECTED:
            return self.heap[split:][::-1]
        return self.heap[:split]

    def _priority(self, slot: int) -> tuple[int, int, int, int]:
        rank = self.rank[slot]
        if rank in _LEAF_RANKS:
            return rank, self.age[slot], -self.depth[slot], slot
        return rank, 0, 0, slot

    def _move(self, heap: memoryview, pos: int, slot: int) -> None:
        heap[pos] = slot
        self.position[slot] = pos

    def _sift(
        self, heap: memoryview, pos: int, slot: int, *, down_only: bool = False
    ) -> None:
        """Repair a replacement in either direction. Heapify only sifts down."""
        priority = self._priority(slot)
        if not down_only:
            start = pos
            while pos:
                parent = (pos - 1) // 2
                above = heap[parent]
                if self._priority(above) <= priority:
                    break
                self._move(heap, pos, above)
                pos = parent
            if pos != start:
                self._move(heap, pos, slot)
                return

        size = len(heap)
        while (child := 2 * pos + 1) < size:
            best = self._priority(heap[child])
            if child + 1 < size:
                right = self._priority(heap[child + 1])
                if right < best:
                    child += 1
                    best = right
            if priority <= best:
                break
            self._move(heap, pos, best[-1])
            pos = child
        self._move(heap, pos, slot)

    def rebuild(self) -> None:
        ranks = np.asarray(self.rank)
        protected = (ranks == READY) & (np.asarray(self.reused) == 1)
        ranks[protected] = _PROTECTED
        self.split[...] = len(self.heap) - np.count_nonzero(protected)
        self.age[:] = self.touched
        for rank, mask in ((READY, ~protected), (_PROTECTED, protected)):
            heap = self._segment(rank)
            slots = np.flatnonzero(mask)
            np.asarray(heap)[:] = slots
            np.asarray(self.position)[slots] = np.arange(len(heap))
            for pos in reversed(range(len(heap) // 2)):
                self._sift(heap, pos, heap[pos], down_only=True)
        self._demote_excess()

    def _set_rank(self, slot: int, rank: int) -> None:
        old = self.rank[slot]
        pos = self.position[slot]
        heap = self._segment(old)
        if (old == _PROTECTED) != (rank == _PROTECTED):
            # Fill the hole with the old heap's last slot. That frees exactly
            # the cell the other heap needs for its new last element.
            if pos != len(heap) - 1:
                self._sift(heap[:-1], pos, heap[-1])
            self.split[...] = int(self.split) + (1 if old == _PROTECTED else -1)
            heap = self._segment(rank)
            pos = len(heap) - 1
        self.rank[slot] = rank
        self.age[slot] = self.touched[slot]
        self._sift(heap, pos, slot)

    def _demote_excess(self, touched: int = 0) -> None:
        while len(self.heap) - int(self.split) > self.protected_limit:
            slot = next(self._ordered(self._segment(_PROTECTED)))
            self.reused[slot] = 0
            # A demotion gives the old protected leaf another chance in probation.
            self.touched[slot] = max(touched, self.touched[slot])
            self._set_rank(slot, READY)

    def update(self, slot: int, rank: int) -> None:
        if rank == READY and self.reused[slot]:
            self._set_rank(slot, _PROTECTED)
            self._demote_excess(self.touched[slot])
        else:
            self._set_rank(slot, rank)

    def mark_reused(self, slot: int) -> bool:
        """Only a pinned leaf earns protection. The heap update can wait."""
        if not self.protected_limit or self.rank[slot] not in _LEAF_RANKS:
            return False
        self.reused[slot] = 1
        return True

    def refresh(self, slot: int, touched: int | None = None) -> None:
        """Apply a pending read or refresh the age of a duplicate backup."""
        if touched is not None:
            self.touched[slot] = touched
        # A new child may have arrived between the read and the allocator lock.
        rank = self.rank[slot]
        if rank in _LEAF_RANKS:
            self.update(slot, rank)

    def _ordered(self, heap: memoryview) -> Iterator[int]:
        if not heap:
            return
        # Only expand a subtree when its best candidate is locked or protected.
        pending = [(self._priority(heap[0]), 0)]
        refreshed = set()
        while pending:
            (rank, age, _, slot), pos = heapq.heappop(pending)
            if rank == _BRANCH:
                return
            if (
                rank in _LEAF_RANKS
                and self.touched[slot] > age
                and slot not in refreshed
            ):
                # A reader that lost the allocator race left a lower bound.
                # Repair it once per victim search, even under continuous reads.
                refreshed.add(slot)
                self.age[slot] = self.touched[slot]
                self._sift(heap, pos, slot, down_only=True)
                heapq.heappush(pending, (self._priority(heap[pos]), pos))
                continue
            yield slot
            for child in (2 * pos + 1, 2 * pos + 2):
                if child < len(heap):
                    heapq.heappush(pending, (self._priority(heap[child]), child))

    def __iter__(self) -> Iterator[int]:
        promoted = set()
        while True:
            for slot in self._ordered(self._segment(READY)):
                if (
                    self.reused[slot]
                    and self.rank[slot] == READY
                    and slot not in promoted
                ):
                    # A nonblocking reader deferred promotion. Moving between
                    # heaps invalidates positions saved by the iterator.
                    promoted.add(slot)
                    self.update(slot, READY)
                    break
                yield slot
            else:
                yield from self._ordered(self._segment(_PROTECTED))
                return


class PageIndex:
    """The slot records remain authoritative if a worker dies during an edit."""

    @staticmethod
    def size(slots: int) -> int:
        return _layout(slots).itemsize

    def __init__(self, records: np.ndarray, buffer):
        self.records = records
        self.data = np.ndarray((), dtype=_layout(len(records)), buffer=buffer)
        self.prefixes = _Prefixes(self.data["buckets"])
        self.candidates = _EvictionOrder(self.data, records)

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
        if not parent:
            return
        slot, children = self.prefixes.update(parent, delta=delta)
        if slot < 0 or int(self.records["state"][slot]) != READY:
            return
        rank = _BRANCH if children else READY
        if self.candidates.rank[slot] != rank:
            self.candidates.update(slot, rank)

    def _unlink(self, record: np.void) -> bytes:
        if int(record["state"]) == READY:
            self.data["ready"] -= 1
        # An interrupted replacement must never expose bytes under a new key.
        record["state"] = EMPTY
        self.prefixes.update(record["key"], slot=-1)
        return record["parent"]

    def reserve(
        self, slot: int, key: bytes, parent: bytes, depth: int, touched: int
    ) -> None:
        record = self.records[slot]
        old_parent = self._unlink(record) if int(record["state"]) != EMPTY else b""
        record["key"] = key
        record["parent"] = parent
        record["depth"] = depth
        record["touched"] = touched
        record["reused"] = 0
        record["state"] = WRITING
        self.prefixes.update(key, slot=slot)
        # Leave the protected segment before the old parent can rejoin it.
        # Replacing one sibling with another never exposes their parent.
        self.candidates.update(slot, WRITING)
        if old_parent != parent:
            self._child(parent, 1)
            self._child(old_parent, -1)

    def publish(self, slot: int) -> None:
        record = self.records[slot]
        record["state"] = READY
        self.data["ready"] += 1
        children = self.prefixes.child_count(record["key"])
        self.candidates.update(slot, _BRANCH if children else READY)

    def invalidate(self, slot: int) -> None:
        record = self.records[slot]
        parent = self._unlink(record)
        record["key"] = record["parent"] = b""
        self.candidates.update(slot, EMPTY)
        self._child(parent, -1)
