"""Decode row ownership and FIFO admission, independent of request phases."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

from ..data import ScheduledBatch, Sequence


class DecodeSlots:
    """Dense CPU rows. An in-flight batch keeps its own GPU row order."""

    def __init__(self) -> None:
        self.active: list[Sequence] = []
        self._rows: dict[Sequence, int] = {}
        self._ready: OrderedDict[Sequence, None] = OrderedDict()
        self.ready = self._ready.keys()

    def __len__(self) -> int:
        """Both active and queued decoders count toward the admission limit."""
        return len(self.active) + len(self._ready)

    def slot_of(self, seq: Sequence) -> int | None:
        return self._rows.get(seq)

    def enqueue(self, seq: Sequence) -> None:
        self._ready[seq] = None

    def _take_ready(self) -> Sequence:
        return self._ready.popitem(last=False)[0]

    def fill(self, limit: int) -> None:
        while self._ready and len(self.active) < limit:
            seq = self._take_ready()
            self._rows[seq] = len(self.active)
            self.active.append(seq)

    def remove(self, seq: Sequence, *, replace: bool) -> None:
        row = self._rows.pop(seq, None)
        if row is None:
            del self._ready[seq]
            return
        if replace and self._ready:
            moved = self._take_ready()
        else:
            moved = self.active.pop()
            if moved is seq:
                return
        self.active[row] = moved
        self._rows[moved] = row

    def victim(self) -> Sequence | None:
        """Prefer the newest candidate and leave at least one decoder running."""
        if self._ready:
            return next(reversed(self._ready))
        return self.active[-1] if len(self.active) > 1 else None

    def plan_replacements(
        self, width: int, survivors: list[Sequence], sources: list[int]
    ) -> ScheduledBatch:
        """Preview replacements without consuming candidates or changing ownership."""
        slots: list[Sequence | None] = [None] * width
        for row, seq in zip(sources, survivors, strict=True):
            slots[row] = seq
        count = min(width, len(survivors) + len(self._ready))
        ready = iter(self._ready)
        tail = width - 1
        seqs, rows = [], []
        for row in range(count):
            seq = slots[row]
            if seq is None:
                seq = next(ready, None)
                if seq is not None:
                    row = -1  # The candidate already owns a confirmed input token.
                else:
                    while slots[tail] is None:
                        tail -= 1
                    row, seq = tail, slots[tail]
                    tail -= 1
            seqs.append(seq)
            rows.append(row)
        return ScheduledBatch(seqs, count, source_rows=rows)

    def commit(self, submitted: Iterable[Sequence]) -> None:
        """Adopt submitted order, skipping rows retired since submission."""
        active = []
        for seq in submitted:
            if seq in self._ready:
                candidate = self._take_ready()
                assert candidate is seq
            elif seq not in self._rows:
                continue
            active.append(seq)
        self.active = active
        self._rows = {seq: row for row, seq in enumerate(active)}
