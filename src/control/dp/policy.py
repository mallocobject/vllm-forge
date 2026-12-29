"""Single-server request placement using the LMETRIC P-token × BS score."""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import NamedTuple

from ...data import RoutePlan
from .cost_model import ServiceCost


class Route(NamedTuple):
    """Estimates at dispatch. The worker revalidates every hit at admission."""

    rank: int
    local_pages: int
    restore_pages: int
    block_size: int
    host_pages: int
    prefill_tokens: int
    queued_prefill_tokens: int
    batch_size: int
    active_decodes: int = 0
    hotspot: bool = False
    cost: ServiceCost | None = None

    @property
    def plan(self) -> RoutePlan:
        # Only the selected candidate needs an IPC object.
        return RoutePlan(self.rank, self.local_pages, self.restore_pages)

    @property
    def local_tokens(self) -> int:
        return self.local_pages * self.block_size

    @property
    def host_tokens(self) -> int:
        return self.host_pages * self.block_size

    @property
    def score(self) -> int:
        return (self.queued_prefill_tokens + self.prefill_tokens) * (
            self.batch_size + 1
        )

    def priority(self) -> tuple[int, int, int, int]:
        # Prefer a local copy over a PCIe upload when the predicted work ties.
        return self.score, -self.local_pages, self.batch_size, self.rank


class LMetricPolicy:
    """Projected Prefill load and a bounded skew check, adapted from LMETRIC §5."""

    def __init__(self, limit: int):
        self.limit = limit
        self.recent: deque[tuple[float, bytes | None]] = deque()
        self.counts: Counter[bytes | None] = Counter()
        self.streaks: dict[bytes, tuple[tuple[int, ...], int]] = {}

    def _observe(self, key: bytes | None) -> None:
        now = time.monotonic()
        while self.recent and (
            self.recent[0][0] <= now - 60 or len(self.recent) >= self.limit
        ):
            _, expired = self.recent.popleft()
            self.counts[expired] -= 1
            if not self.counts[expired]:
                del self.counts[expired]
                self.streaks.pop(expired, None)
        self.recent.append((now, key))
        self.counts[key] += 1

    def choose(self, routes: list[Route], keys: list[bytes]) -> Route:
        best = min(routes, key=Route.priority)
        longest = max(r.local_pages for r in routes)
        # Keep one class per arrival: its longest L1 match. Cold requests
        # contribute to the denominator but cannot form a hotspot by themselves.
        key = keys[longest - 1] if longest else None
        self._observe(key)
        if key is None:
            return best
        owners = tuple(r.rank for r in routes if r.local_pages == longest)
        # x > |M| / N is necessary, but alone doesn't justify a transfer.
        if (
            self.counts[key] * len(routes) <= len(owners) * len(self.recent)
            or best.rank not in owners
            or not best.batch_size
        ):
            self.streaks.pop(key, None)
            return best
        previous, wins = self.streaks.get(key, ((), 0))
        wins = wins + 1 if previous == owners else 1
        self.streaks[key] = owners, wins
        if wins < 2 * len(owners):
            return best
        # Fewer active rows alone can hide a much longer Prefill backlog.
        peers = [
            r
            for r in routes
            if r.rank not in owners
            and r.batch_size < best.batch_size
            and r.queued_prefill_tokens <= best.queued_prefill_tokens
        ]
        if not peers:
            return best
        self.streaks.pop(key)
        return min(peers, key=Route.priority)._replace(hotspot=True)
