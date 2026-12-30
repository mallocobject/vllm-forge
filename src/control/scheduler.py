from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ..data import KVManager, PendingBatch, ScheduledBatch, Sequence, SequenceStatus
from .decode_slots import DecodeSlots
from .scheduling_policy import PrefillPlan, SchedulingPolicy


@dataclass(slots=True)
class ResidentPlan:
    """A resident lookahead plan, valid until a row ends or needs a new page."""

    plan: ScheduledBatch
    remaining: int


class Scheduler:
    def __init__(
        self,
        kv: KVManager,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        eos_token_id: int | None,
        max_decode_seqs: int | None = None,
        adaptive_prefill: bool = True,
    ):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_decode_seqs = max_decode_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.policy = SchedulingPolicy(adaptive_prefill)
        self.eos = eos_token_id
        self.prefill_queue: deque[Sequence] = deque()
        self.on_prefill_progress: Callable[[int, int], None] | None = None
        self.decode_slots = DecodeSlots()
        self.pending: PendingBatch | None = None
        # ZOS has exactly one outstanding Decode between steps. Its readback
        # event protects every retired row here until that batch is consumed.
        self.deferred_free_queue: list[tuple[Sequence, bool]] = []
        # Old physical copies still referenced by the in-flight page table.
        self.deferred_blocks: list[int] = []
        self._resident: ResidentPlan | None = None

    @property
    def is_finished(self) -> bool:
        return not self.prefill_queue and not self.decode_slots

    @property
    def decode_batch(self) -> tuple[Sequence, ...]:
        """Snapshot of current slot owners in CPU order."""
        return tuple(self.decode_slots.active)

    @property
    def decode_ready_queue(self) -> tuple[Sequence, ...]:
        """Snapshot of decoders waiting for a slot, in admission order."""
        return tuple(self.decode_slots.ready)

    @property
    def decode_limit(self) -> int:
        return min(
            self.max_decode_seqs or self.max_num_seqs, self.max_num_batched_tokens
        )

    @property
    def adaptive_prefill(self) -> bool:
        return self.policy.adaptive_prefill

    @adaptive_prefill.setter
    def adaptive_prefill(self, enabled: bool) -> None:
        if enabled != self.policy.adaptive_prefill:
            self.policy.adaptive_prefill = enabled
            self.policy.reset()

    def _plan_prefill(self, decodes: int, *, ahead: bool = False) -> PrefillPlan | None:
        if not self.prefill_queue:
            return None
        if ahead:
            # Preview fill() after known exits. Ready requests already hold
            # admission slots, but only replacements will consume tokens.
            admitted = decodes + len(self.decode_slots.ready)
            decodes = min(self.decode_limit, admitted)
        else:
            admitted = len(self.decode_slots)
        return self.policy.plan_prefill(
            self.prefill_queue,
            decodes=decodes,
            max_tokens=self.max_num_batched_tokens,
            free_slots=self.max_num_seqs - admitted,
            ahead=ahead,
        )

    def add(self, seq: Sequence) -> None:
        if seq.status is not SequenceStatus.WAITING:
            raise ValueError("only waiting requests can be added")
        if seq.max_tokens == 0:
            seq.status = SequenceStatus.FINISHED
            return
        self.prefill_queue.append(seq)

    def cancel(self, seq: Sequence) -> None:
        if seq.is_finished:
            return
        if seq.status is not SequenceStatus.DECODE:
            self.prefill_queue.remove(seq)
        self._finish(seq, publish=False)
        if not self.decode_slots:
            self._drain_pending()

    def _finish(self, seq: Sequence, *, publish: bool) -> None:
        if seq.status is SequenceStatus.DECODE:
            self.decode_slots.remove(seq, replace=self.pending is None)
        seq.num_scheduled_tokens = 0
        seq.status = SequenceStatus.FINISHED
        # A stale row can still read and write its own pages. Keep its prefix
        # length at the last confirmed token, ignoring the speculative write.
        self._resident = None
        if self.pending is not None and seq in self.pending.plan.sequences:
            self.deferred_free_queue.append((seq, publish))
        else:
            self.kv.deallocate(seq, publish=publish)

    def _reclaim_completed(self) -> None:
        if self.deferred_blocks:
            self.kv.release_replaced(self.deferred_blocks)
            self.deferred_blocks.clear()
        for seq, publish in self.deferred_free_queue:
            self.kv.deallocate(seq, publish=publish)
        self.deferred_free_queue.clear()

    def complete_pending(self, following: PendingBatch | None = None) -> None:
        """The previous readback has completed. Retire its pages before advancing."""
        if self.deferred_free_queue or self.deferred_blocks:
            self._reclaim_completed()
        self.pending = following

    def _drain_pending(self) -> None:
        if self.pending is not None:
            self.pending.wait()
            self.complete_pending()

    def _reserve_ahead(self, plan: ScheduledBatch) -> bool:
        if self.kv.reserve(plan.sequences, plan.context_lens):
            return True
        if not (self.deferred_free_queue or self.deferred_blocks):
            return False
        # Avoid draining the pipeline or preempting live rows if the last
        # write to retired pages is the only thing blocking this reservation.
        self.pending.wait()
        self._reclaim_completed()
        return self.kv.reserve(plan.sequences, plan.context_lens)

    def clear(self) -> None:
        self._resident = None
        self.policy.reset()
        self._drain_pending()
        for seq in self.decode_ready_queue + self.decode_batch:
            self._finish(seq, publish=False)
        while self.prefill_queue:
            self._finish(self.prefill_queue.popleft(), publish=False)

    def schedule(self) -> ScheduledBatch:
        if self.pending is not None:
            raise RuntimeError("consume pending Decode before scheduling a new batch")
        self._resident = None
        while True:
            self.decode_slots.fill(self.decode_limit)
            decodes = self._schedule_decode()
            plan = self._plan_prefill(len(decodes))
            prefills = self._schedule_prefill(plan) if plan else []
            if decodes or prefills or not self.decode_slots.active:
                return ScheduledBatch(decodes + prefills, len(decodes))

            # A partial prefill may hold the last page needed by a decoder.
            # Drop it before retrying so that it cannot block both queues.
            if (
                self.prefill_queue
                and self.prefill_queue[0].status is SequenceStatus.PREFILL
            ):
                self.preempt(self.prefill_queue[0])
                if self.kv.available_blocks:
                    continue
            victim = self.decode_slots.victim()
            if victim is None:
                return ScheduledBatch([], 0)
            self.preempt(victim)

    def lookahead(self, previous: ScheduledBatch) -> ScheduledBatch | None:
        """Prepare one Decode row per continuing request without advancing CPU history."""
        cached = self._resident
        if not previous.decode_only or previous.num_samples != previous.num_decodes:
            self._resident = None
            return None
        if (
            cached is not None
            and cached.plan is previous
            and cached.remaining > 0
            and previous.sequences == self.decode_slots.active
        ):
            if self._plan_prefill(previous.num_decodes, ahead=True):
                self._resident = None
                return None
            cached.remaining -= 1
            previous.page_rows = None
            previous.advance_inputs = True
            return previous

        self._resident = None
        # Only build a reverse index if running rows moved (e.g. after EOS).
        rows = None
        seqs, source = [], []
        growing = []
        stable = True
        remaining = self.kv.block_size
        for row, seq in enumerate(self.decode_slots.active):
            if row >= previous.num_decodes or previous.sequences[row] is not seq:
                if rows is None:
                    rows = {s: i for i, s in enumerate(previous.sequences)}
                row = rows.get(seq)
                if row is None:
                    return None
            left = seq.max_tokens - seq.num_completion_tokens - 1
            if left <= 0:
                continue
            stable &= row == len(seqs)
            seqs.append(seq)
            source.append(row)
            # The ahead plan writes position num_tokens and produces one
            # sample. Count further writes possible within this same page.
            offset = seq.num_tokens % seq.block_size
            if offset == 0:
                growing.append(len(seqs) - 1)
            remaining = min(remaining, seq.block_size - offset - 1, left - 1)
        # Known length limits can leave holes before CPU retirement. EOS and
        # cancellation may already have compacted the CPU rows.
        replace = len(seqs) < previous.num_decodes and bool(self.decode_slots.ready)
        if not replace and not seqs:
            return None
        if self._plan_prefill(len(seqs), ahead=True):
            return None
        if replace or (not stable and rows is None):
            plan = self.decode_slots.plan_replacements(
                previous.num_decodes, seqs, source
            )
            return plan if self._reserve_ahead(plan) else None
        plan = ScheduledBatch(seqs, len(seqs), source_rows=source)
        if growing and not self._reserve_ahead(plan):
            return None
        if stable and len(seqs) == previous.num_decodes:
            plan.advance_inputs = not growing
            plan.page_rows = growing or None
        if stable and remaining and len(seqs) == len(self.decode_slots.active):
            self._resident = ResidentPlan(plan, remaining)
        return plan

    def _schedule_decode(self) -> list[Sequence]:
        decodes: list[Sequence] = []
        limit = self.decode_limit
        for seq in self.decode_slots.active:
            if len(decodes) == limit:
                break
            if len(seq.block_table) < seq.num_blocks and not self.kv.reserve(
                [seq], [seq.num_tokens]
            ):
                continue
            seq.num_scheduled_tokens = 1
            decodes.append(seq)
        return decodes

    def _schedule_prefill(self, plan: PrefillPlan) -> list[Sequence]:
        budget = plan.budget
        prefills: list[Sequence] = []
        for seq in self.prefill_queue:
            if budget <= 0 or len(prefills) >= plan.limit:
                break
            if seq.status is SequenceStatus.PREFILL:
                end = min(seq.num_tokens, seq.num_cached_tokens + budget)
                if not self.kv.reserve([seq], [end]):
                    break
            else:
                if not self.kv.try_allocate(seq, budget):
                    break
                seq.status = SequenceStatus.PREFILL
                # Even a full prefix hit needs one forward pass for logits.
                seq.num_cached_tokens = min(seq.num_cached_tokens, seq.num_tokens - 1)

            need = seq.num_tokens - seq.num_cached_tokens
            chunk = min(need, budget)
            seq.num_scheduled_tokens = chunk
            prefills.append(seq)
            budget -= chunk
        return prefills

    def preempt(self, seq: Sequence) -> None:
        """Discard KV while preserving the full token history for replay."""
        if seq.status in (SequenceStatus.WAITING, SequenceStatus.FINISHED):
            return
        self._resident = None
        self._drain_pending()
        if seq.status is SequenceStatus.DECODE:
            self.decode_slots.remove(seq, replace=False)
            # Only the head can own a partial Prefill. A replay placed ahead
            # of it could need the very pages held by that unfinished chunk.
            if (
                self.prefill_queue
                and self.prefill_queue[0].status is SequenceStatus.PREFILL
            ):
                self.prefill_queue.insert(1, seq)
            else:
                self.prefill_queue.appendleft(seq)
        # A partial Prefill is already at the head of the Prefill queue.
        self.kv.deallocate(seq, publish=False)
        seq.num_scheduled_tokens = 0
        seq.status = SequenceStatus.WAITING
        if self.on_prefill_progress is not None:
            # Replay includes any already sampled output tokens.
            self.on_prefill_progress(seq.seq_id, seq.num_tokens)

    def postprocess(
        self, batch: ScheduledBatch, token_ids: list[int]
    ) -> list[Sequence]:
        if len(token_ids) != len(batch.sequences):
            raise ValueError("expected one result per scheduled request")
        finished: list[Sequence] = []
        # Stable Decode has already advanced the device inputs. Advance the
        # resident CPU lengths only after consuming this step's snapshot.
        reused = self.pending is not None and self.pending.plan is batch
        deferred = self.deferred_blocks if self.pending is not None else None
        for row, seq in enumerate(batch.sequences):
            # A submitted plan can outlive EOS, cancellation or preemption.
            if not reused and seq.status in (
                SequenceStatus.FINISHED,
                SequenceStatus.WAITING,
            ):
                continue
            seq.num_cached_tokens = batch.context_lens[row]
            seq.num_scheduled_tokens = 0
            if row >= batch.num_decodes and self.on_prefill_progress is not None:
                # Only confirmed queries count. The next sampled token belongs to Decode.
                self.on_prefill_progress(
                    seq.seq_id, seq.num_tokens - seq.num_cached_tokens
                )
            if row >= batch.num_samples:
                self.kv.sync_prefix(seq, deferred=deferred)
                continue

            is_prefill = row >= batch.num_decodes
            if is_prefill:
                assert self.prefill_queue[0] is seq
                self.prefill_queue.popleft()
            token_id = token_ids[row]
            seq.append_token(token_id)
            hit_eos = not seq.ignore_eos and token_id == self.eos
            if reused:
                # The next write still fits on this page and below the length
                # limit, so only an unexpected EOS can retire this row.
                batch.context_lens[row] += 1
                if not hit_eos:
                    continue
            elif not hit_eos and seq.num_completion_tokens < seq.max_tokens:
                self.kv.sync_prefix(seq, deferred=deferred)
                if is_prefill:
                    seq.status = SequenceStatus.DECODE
                    self.decode_slots.enqueue(seq)
                continue

            self._finish(seq, publish=True)
            finished.append(seq)
        if self.pending is not None and self.deferred_blocks:
            # A resident plan advances lengths only *after* submission.
            # Rebuild both the next plan and its inputs from the new page IDs.
            self._resident = None
            self.pending.invalidate_inputs()
        # Several simultaneous exits can make sequential tail swaps differ
        # from the already submitted GPU order. Commit that order once.
        if self.pending is not None and not reused and self.pending.plan.remap:
            self.decode_slots.commit(self.pending.plan.sequences)
        if not self.decode_slots:
            self._drain_pending()
        if self.pending is None:
            self.decode_slots.fill(self.decode_limit)
        self.policy.commit(
            decode_only=batch.decode_only, backlog=bool(self.prefill_queue)
        )
        return finished
