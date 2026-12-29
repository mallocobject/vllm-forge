"""Prefill admission shared by the scheduler and one-step ZOS previews."""

from collections import deque
from dataclasses import dataclass, field

from ..data import Sequence, SequenceStatus

COALESCE_MIN_REQUESTS = 4
COALESCE_STEPS = 2
MAX_MIXED_PREFILLS = 8


@dataclass(frozen=True, slots=True)
class PrefillPlan:
    budget: int
    limit: int


@dataclass(slots=True)
class SchedulingPolicy:
    """Plan from CPU state. Only commit() advances the coalescing window."""

    adaptive_prefill: bool = True
    _remaining_steps: int = field(default=0, init=False)

    def prefill_budget(self, decodes: int, max_tokens: int) -> int:
        budget = max(0, max_tokens - decodes)
        if not decodes or not self.adaptive_prefill:
            return budget
        return min(budget, 1024 if decodes <= 16 else 512)

    def prefill_limit(self, decodes: int, free_slots: int) -> int:
        if not decodes:
            return free_slots
        return min(free_slots, MAX_MIXED_PREFILLS if self.adaptive_prefill else 1)

    def should_prefill(
        self,
        queue: deque[Sequence],
        decodes: int,
        budget: int,
        limit: int,
        *,
        ahead: bool = False,
    ) -> bool:
        if not queue or budget <= 0 or limit <= 0:
            return False
        # ZOS will commit the current Decode before the projected step runs.
        if not decodes or self._remaining_steps <= int(ahead):
            return True
        # Check the count first to bound the length scan. Never probe KV here.
        return (
            len(queue) >= min(COALESCE_MIN_REQUESTS, limit)
            or queue[0].status is SequenceStatus.PREFILL
            or queue[0].num_completion_tokens > 0
            or sum(seq.num_tokens for seq in queue) >= budget
        )

    def plan_prefill(
        self,
        queue: deque[Sequence],
        *,
        decodes: int,
        max_tokens: int,
        free_slots: int,
        ahead: bool = False,
    ) -> PrefillPlan | None:
        budget = self.prefill_budget(decodes, max_tokens)
        limit = self.prefill_limit(decodes, free_slots)
        if self.should_prefill(queue, decodes, budget, limit, ahead=ahead):
            return PrefillPlan(budget, limit)
        return None

    def commit(self, *, decode_only: bool, backlog: bool) -> None:
        if not decode_only:
            self._remaining_steps = (
                COALESCE_STEPS if self.adaptive_prefill and not backlog else 0
            )
        elif self._remaining_steps:
            self._remaining_steps -= 1

    def reset(self) -> None:
        self._remaining_steps = 0
