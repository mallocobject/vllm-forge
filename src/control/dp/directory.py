"""Advisory per-rank L1 membership and shared L2 readiness. Never holds a lease."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...data.cache.page_store import PageIndex


class PrefixDirectory:
    def __init__(self, ranks: int, host: PageIndex | None):
        self.cached: list[set[bytes]] = [set() for _ in range(ranks)]
        self.host = host

    def update(self, rank: int, pages: dict[bytes, bool]) -> None:
        resident = self.cached[rank]
        for key, present in pages.items():
            if present:
                resident.add(key)
            else:
                resident.discard(key)

    def local_pages(self, rank: int, keys: list[bytes]) -> int:
        resident = self.cached[rank]
        for i, key in enumerate(keys):
            if key not in resident:
                return i
        return len(keys)

    def ready_pages(self, keys: list[bytes], local: int, limit: int) -> int:
        if self.host is None:
            return 0
        end = min(local + limit, self.host.slots, len(keys))
        cursor = local
        while cursor < end and self.host.contains(keys[cursor]):
            cursor += 1
        return cursor - local

    def reset(self) -> None:
        for resident in self.cached:
            resident.clear()
