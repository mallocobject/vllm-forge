"""Filter feasible ranks, build page budgets and reserve load before dispatch."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cost_model import CostModel, Workload
from .directory import PrefixDirectory
from .policy import LMetricPolicy, Route

if TYPE_CHECKING:
    from ...data.cache.page_store import PageIndex


class PrefixRouter:
    def __init__(
        self,
        capacities: list[int],
        block_size: int,
        host: PageIndex | None = None,
        *,
        disk_slots: int = 0,
        cost_models: list[CostModel | None] | None = None,
    ):
        self.capacities = capacities
        self.block_size = block_size
        self.directory = PrefixDirectory(len(capacities), host)
        self._restore_capacity = host.slots + disk_slots if host is not None else 0
        self.policy = LMetricPolicy(sum(capacities))
        self.cost_models = cost_models or [None] * len(capacities)
        self.batch_size = [0] * len(capacities)
        self.active_decodes = [0] * len(capacities)
        self.queued_prefill = [0] * len(capacities)
        self._remaining: dict[int, int] = {}

    def update(
        self,
        rank: int,
        remaining: dict[int, int],
        pages: dict[bytes, bool],
        active_decodes: int | None = None,
    ) -> None:
        """Apply one worker's ordered, confirmed deltas, including preemption."""
        self.directory.update(rank, pages)
        if active_decodes is not None:
            self.active_decodes[rank] = active_decodes
        for ident, tokens in remaining.items():
            self.queued_prefill[rank] += tokens - self._remaining[ident]
            self._remaining[ident] = tokens

    def _candidate(
        self,
        rank: int,
        keys: list[bytes],
        tokens: int,
        shared: dict[int, tuple[int, int]],
        max_restore_pages: int | None,
    ) -> Route:
        local = self.directory.local_pages(rank, keys)
        # The ceiling allows copies to become ready in the queue. Only pages
        # ready now reduce predicted Prefill, never an unverified L3 hit.
        # Ranks with the same local match share one budget and L2 probe.
        if local in shared:
            limit, ready = shared[local]
        else:
            limit = max(0, min(len(keys), self._restore_capacity) - local)
            if max_restore_pages is not None:
                limit = min(limit, max_restore_pages)
            ready = self.directory.ready_pages(keys, local, limit)
            shared[local] = limit, ready
        return Route(
            rank=rank,
            local_pages=local,
            restore_pages=limit,
            block_size=self.block_size,
            host_pages=ready,
            # Full prefix hits still replay the last query for logits.
            prefill_tokens=max(1, tokens - (local + ready) * self.block_size),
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
            target = rank if rank is not None else 0
            return Route(
                rank=target,
                local_pages=0,
                restore_pages=0,
                block_size=self.block_size,
                host_pages=0,
                prefill_tokens=0,
                queued_prefill_tokens=self.queued_prefill[target],
                batch_size=self.batch_size[target],
                active_decodes=self.active_decodes[target],
            )

        # The output limit constrains admission only. It is not queued Prefill.
        required = tokens + max_tokens - 1
        shared = {}
        routes = [
            self._candidate(i, keys, tokens, shared, max_restore_pages)
            for i, blocks in enumerate(self.capacities)
            if blocks * self.block_size >= required and (rank is None or i == rank)
        ]
        if not routes:
            raise ValueError("request exceeds the selected GPU KV capacity")
        route = routes[0] if len(routes) == 1 else self.policy.choose(routes, keys)
        # Service times are advisory. Only the chosen worker needs a lookup.
        model = self.cost_models[route.rank]
        if model is not None:
            shape = Workload(
                tokens, route.local_pages, route.host_pages, route.active_decodes
            )
            route = route._replace(cost=model.estimate(shape))
        # Reserve before dispatch so a burst of submissions sees its own load.
        self._remaining[ident] = route.prefill_tokens
        self.queued_prefill[route.rank] += route.prefill_tokens
        self.batch_size[route.rank] += 1
        return route

    def finish(self, rank: int, ident: int) -> None:
        remaining = self._remaining.pop(ident, None)
        if remaining is not None:
            self.queued_prefill[rank] -= remaining
            self.batch_size[rank] -= 1

    def reset(self) -> None:
        self.directory.reset()
        self.policy = LMetricPolicy(sum(self.capacities))
