"""Single-server request placement using the LMETRIC P-token × BS score."""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import NamedTuple

from ..data import RoutePlan
from .cost_model import ServiceCost


class Route(NamedTuple):
    """Estimates at dispatch. The worker revalidates every hit at admission."""

    rank: int
    local_pages: int
    restore_pages: int
    block_size: int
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
    def score(self) -> int:
        return (self.queued_prefill_tokens + self.prefill_tokens) * (
            self.batch_size + 1
        )

    def priority(self) -> tuple[int, int, int, int]:
        # Prefer the longest local match when the predicted work ties.
        return self.score, -self.local_pages, self.batch_size, self.rank


class LMetricPolicy:
    """Projected Prefill load and a bounded skew check, adapted from LMETRIC §5."""

    def __init__(self, limit: int):
        self.limit = limit
        self.recent: deque[tuple[float, bytes | None]] = deque()
        self.counts: Counter[bytes | None] = Counter()
        self.streaks: dict[bytes, tuple[tuple[int, ...], int]] = {}
        # Only an initially idle peer can have a queue made entirely of
        # redirects for one prefix. Keep at most one such marker per GPU.
        self._bursts: dict[int, tuple[bytes, int]] = {}

    def worker_progress(self, rank: int) -> None:
        self._bursts.pop(rank, None)

    def _same_burst(self, peer: Route, key: bytes) -> bool:
        return self._bursts.get(peer.rank) == (key, peer.batch_size)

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
                for rank, (prefix, _) in tuple(self._bursts.items()):
                    if prefix == expired:
                        del self._bursts[rank]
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
        eligible = wins >= 2 * len(owners)
        if not eligible and not self._bursts:
            return best

        peers = []
        for peer in routes:
            if peer.rank in owners or peer.batch_size >= best.batch_size:
                continue
            # Until the peer's first report, every row of the same burst is
            # charged a full L1 miss. Allow more rows to follow only when all
            # its requests share this prefix and their mean work is no larger.
            can_start = (
                eligible and peer.queued_prefill_tokens <= best.queued_prefill_tokens
            )
            can_follow = self._same_burst(peer, key) and (
                peer.queued_prefill_tokens <= peer.prefill_tokens * peer.batch_size
            )
            if can_start or can_follow:
                peers.append(peer)
        if not peers:
            return best
        self.streaks.pop(key)
        target = min(peers, key=Route.priority)
        if not target.batch_size or self._same_burst(target, key):
            self._bursts[target.rank] = key, target.batch_size + 1
        return target._replace(hotspot=True)
