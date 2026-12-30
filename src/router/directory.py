"""The router's advisory L1 directory. Workers alone own KV storage."""

from __future__ import annotations


class PrefixDirectory:
    """One entry per chained page key, one bit per GPU that has published it."""

    def __init__(self, ranks: int):
        self._ranks = ranks
        self.resident: dict[bytes, int] = {}
        self.counts = [0] * ranks

    def update(self, rank: int, pages: dict[bytes, bool]) -> None:
        bit = 1 << rank
        for key, present in pages.items():
            mask = self.resident.get(key, 0)
            if bool(mask & bit) == present:
                continue
            self.counts[rank] += 1 if present else -1
            if mask == bit:  # Last copy evicted.
                del self.resident[key]
            else:
                self.resident[key] = mask ^ bit

    def match(self, keys: list[bytes]) -> list[int]:
        """Walk the prefix once. A GPU cannot rejoin after its first missing page."""
        lengths = [len(keys)] * self._ranks
        active = (1 << self._ranks) - 1
        for depth, key in enumerate(keys):
            matched = active & self.resident.get(key, 0)
            dropped = active ^ matched
            while dropped:
                bit = dropped & -dropped
                lengths[bit.bit_length() - 1] = depth
                dropped ^= bit
            if not matched:
                break
            active = matched
        return lengths

    def reset(self) -> None:
        self.resident.clear()
        self.counts = [0] * self._ranks
