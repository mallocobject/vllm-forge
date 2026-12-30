"""Single-writer routing state. No access to host pages or GPU block IDs."""

from __future__ import annotations

from .cost_model import CostModel, Workload
from .directory import PrefixDirectory
from .policy import LMetricPolicy, Route


class PrefixRouter:
    def __init__(
        self,
        capacities: list[int],
        block_size: int,
        *,
        host_slots: int = 0,
        cost_models: list[CostModel | None] | None = None,
    ):
        self.capacities = capacities
        self.block_size = block_size
        self.directory = PrefixDirectory(len(capacities))
        self.host_slots = host_slots
        self.cost_models = cost_models or [None] * len(capacities)
        self._remaining: dict[int, int] = {}
        self.reset()

    def reset(self) -> None:
        if self._remaining:
            raise RuntimeError("finish pending requests before reset_kv")
        ranks = len(self.capacities)
        self.batch_size = [0] * ranks
        self.active_decodes = [0] * ranks
        self.queued_prefill = [0] * ranks
        self.dispatches = [0] * ranks
        self.hotspot_redirects = [0] * ranks
        self.directory.reset()
        self.policy = LMetricPolicy(sum(self.capacities))

    def update(
        self,
        rank: int,
        remaining: dict[int, int],
        pages: dict[bytes, bool],
        active_decodes: int | None = None,
    ) -> None:
        """Apply one worker's ordered, confirmed deltas, including preemption."""
        self.policy.worker_progress(rank)
        self.directory.update(rank, pages)
        if active_decodes is not None:
            self.active_decodes[rank] = active_decodes
        for ident, tokens in remaining.items():
            self.queued_prefill[rank] += tokens - self._remaining[ident]
            self._remaining[ident] = tokens

    def _candidate(self, rank: int, local: int, tokens: int) -> Route:
        return Route(
            rank=rank,
            local_pages=local,
            restore_pages=0,
            block_size=self.block_size,
            # The last query is replayed even on a full L1 hit.
            prefill_tokens=max(1, tokens - local * self.block_size) if tokens else 0,
            queued_prefill_tokens=self.queued_prefill[rank],
            batch_size=self.batch_size[rank],
            active_decodes=self.active_decodes[rank],
        )

    def assign(
        self,
        ident: int,
        keys: list[bytes],
        tokens: int,
        max_tokens: int,
        rank: int | None = None,
        *,
        max_restore_pages: int | None = None,
    ) -> Route:
        if rank is not None and (
            type(rank) is not int or not 0 <= rank < len(self.capacities)
        ):
            raise ValueError("rank is outside the DP group")
        if max_restore_pages is not None and (
            type(max_restore_pages) is not int or max_restore_pages < 0
        ):
            raise ValueError("max_restore_pages must be a non-negative integer")
        if not max_tokens:
            # No model invocation, prefix publication or load reservation.
            return self._candidate(rank if rank is not None else 0, 0, 0)

        # The output limit constrains admission only. It is not queued Prefill.
        required = tokens + max_tokens - 1
        local = self.directory.match(keys)
        routes = [
            self._candidate(i, local[i], tokens)
            for i, blocks in enumerate(self.capacities)
            if blocks * self.block_size >= required and (rank is None or i == rank)
        ]
        if not routes:
            raise ValueError("request exceeds the selected GPU KV capacity")
        route = routes[0] if len(routes) == 1 else self.policy.choose(routes, keys)
        # Only the selected worker needs a transfer budget. No host lookup:
        # a ready page can disappear (or become ready) before admission.
        limit = max(0, min(len(keys), self.host_slots) - route.local_pages)
        if max_restore_pages is not None:
            limit = min(limit, max_restore_pages)
        cost_model = self.cost_models[route.rank]
        cost = None
        if cost_model is not None:
            # Advisory baseline if every L1 miss has to be recomputed.
            cost = cost_model.estimate(
                Workload(tokens, route.local_pages, 0, route.active_decodes)
            )
        route = route._replace(restore_pages=limit, cost=cost)
        # Reserve before dispatch so a burst of submissions sees its own load.
        self._remaining[ident] = route.prefill_tokens
        self.queued_prefill[route.rank] += route.prefill_tokens
        self.batch_size[route.rank] += 1
        self.dispatches[route.rank] += 1
        self.hotspot_redirects[route.rank] += route.hotspot
        return route

    def finish(self, rank: int, ident: int) -> None:
        remaining = self._remaining.pop(ident, None)
        if remaining is not None:
            self.policy.worker_progress(rank)
            self.queued_prefill[rank] -= remaining
            self.batch_size[rank] -= 1

    def stats(self) -> list[dict[str, int]]:
        return [
            {
                "rank": rank,
                "l1_pages": self.directory.counts[rank],
                "batch_size": self.batch_size[rank],
                "queued_prefill_tokens": self.queued_prefill[rank],
                "active_decodes": self.active_decodes[rank],
                "dispatches": self.dispatches[rank],
                "hotspot_redirects": self.hotspot_redirects[rank],
            }
            for rank in range(len(self.capacities))
        ]
