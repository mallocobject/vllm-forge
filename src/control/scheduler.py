from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..data import KVManager, PendingBatch, ScheduledBatch, Sequence, SequenceStatus


@dataclass(slots=True)
class ResidentPlan:
    """A resident lookahead plan, valid until a row ends or needs a new page."""

    plan: ScheduledBatch
    order: deque[Sequence]
    remaining: int


class Scheduler:
    def __init__(
        self,
        kv: KVManager,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        eos_token_id: int,
        max_decode_seqs: int | None = None,
    ):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_decode_seqs = max_decode_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos = eos_token_id
        self.prefill_queue: deque[Sequence] = deque()
        self.decode_ready_queue: deque[Sequence] = deque()
        self.decode_batch: deque[Sequence] = deque()
        self.pending: PendingBatch | None = None
        # ZOS has exactly one outstanding Decode between steps. Its readback
        # event protects every retired row here until that batch is consumed.
        self.deferred_free_queue: list[tuple[Sequence, bool]] = []
        # Old physical copies still referenced by the in-flight page table.
        self.deferred_blocks: list[int] = []
        self._decode: ResidentPlan | None = None

    @property
    def is_finished(self) -> bool:
        return not (self.prefill_queue or self.decode_ready_queue or self.decode_batch)

    @property
    def decode_limit(self) -> int:
        return min(
            self.max_decode_seqs or self.max_num_seqs, self.max_num_batched_tokens
        )

    def _activate(self) -> Sequence:
        seq = self.decode_ready_queue.popleft()
        seq.status = SequenceStatus.RUNNING
        return seq

    def _fill_idle(self) -> None:
        while self.decode_ready_queue and len(self.decode_batch) < self.decode_limit:
            self.decode_batch.append(self._activate())

    def _can_prefill(self, num_decodes: int) -> bool:
        # Ready requests hold admission slots but use no step token budget.
        return (
            bool(self.prefill_queue)
            and num_decodes < self.max_num_batched_tokens
            and num_decodes + len(self.decode_ready_queue) < self.max_num_seqs
        )

    def _retire(self, seq: Sequence) -> None:
        # In-flight GPU rows keep their original mapping until the next lookahead.
        row = self.decode_batch.index(seq)
        if self.pending is None and self.decode_ready_queue:
            self.decode_batch[row] = self._activate()
        else:
            # Keep the active prefix dense without shifting every later row.
            tail = self.decode_batch.pop()
            if tail is not seq:
                self.decode_batch[row] = tail

    def _commit_slots(self, plan: ScheduledBatch) -> None:
        # Some surviving rows may themselves have returned EOS while this
        # forward was in flight. Their pending samples will be discarded.
        self.decode_batch.clear()
        for seq in plan.sequences:
            if seq.status == SequenceStatus.DECODE_READY:
                assert self.decode_ready_queue[0] is seq
                self._activate()
            if seq.status == SequenceStatus.RUNNING:
                self.decode_batch.append(seq)

    def add(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.prefill_queue.append(seq)

    def cancel(self, seq: Sequence) -> None:
        if seq.is_finished:
            return
        if seq.status == SequenceStatus.WAITING:
            self.prefill_queue.remove(seq)
        elif seq.status == SequenceStatus.DECODE_READY:
            self.decode_ready_queue.remove(seq)
        else:
            self._retire(seq)
        self._release(seq, publish=False)
        seq.num_scheduled_tokens = 0
        seq.status = SequenceStatus.FINISHED
        if not self.decode_batch and not self.decode_ready_queue:
            self._drain_pending()

    def _release(self, seq: Sequence, *, publish: bool) -> None:
        # A stale row can still read and write its own pages. Keep its prefix
        # length at the last confirmed token, ignoring the speculative write.
        self._decode = None
        if self.pending is not None and any(
            row is seq for row in self.pending.plan.sequences
        ):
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
        self._decode = None
        self._drain_pending()
        for queue in (self.decode_ready_queue, self.decode_batch, self.prefill_queue):
            while queue:
                self.cancel(queue[0])

    def schedule(self) -> ScheduledBatch:
        if self.pending is not None:
            raise RuntimeError("consume pending Decode before scheduling a new batch")
        self._decode = None
        while True:
            self._fill_idle()
            decodes = self._schedule_decode()
            budget = self.max_num_batched_tokens - len(decodes)
            slots = (
                self.max_num_seqs
                - len(self.decode_batch)
                - len(self.decode_ready_queue)
            )
            if decodes:
                slots = min(slots, 1)
            prefills = self._schedule_prefill(budget, slots)
            if decodes or prefills or not self.decode_batch:
                return ScheduledBatch(decodes + prefills, len(decodes))

            # A partial prefill may hold the last page needed by a decoder.
            # Drop it before retrying so that it cannot block both queues.
            if self.prefill_queue and self.prefill_queue[0].block_table:
                self.kv.deallocate(self.prefill_queue[0], publish=False)
                if self.kv.available_blocks:
                    continue
            if self.decode_ready_queue:
                self.preempt(self.decode_ready_queue.pop())
                continue
            if len(self.decode_batch) == 1:
                return ScheduledBatch([], 0)
            self.preempt(self.decode_batch.pop())

    def lookahead(self, previous: ScheduledBatch) -> ScheduledBatch | None:
        """Prepare one Decode row per continuing request without advancing CPU history."""
        cached = self._decode
        if not previous.decode_only or previous.num_samples != previous.num_decodes:
            self._decode = None
            return None
        if (
            cached is not None
            and cached.plan is previous
            and cached.remaining > 0
            and cached.order == self.decode_batch
            and not self._can_prefill(len(self.decode_batch))
        ):
            cached.remaining -= 1
            previous.page_rows = None
            previous.advance_inputs = True
            return previous

        self._decode = None
        # Only build a reverse index if running rows moved (e.g. after EOS).
        rows = None
        seqs, source = [], []
        growing = []
        stable = True
        remaining = self.kv.block_size
        for row, seq in enumerate(self.decode_batch):
            if row >= len(previous.sequences) or previous.sequences[row] is not seq:
                if rows is None:
                    rows = {s.seq_id: i for i, s in enumerate(previous.sequences)}
                row = rows.get(seq.seq_id)
                if row is None or previous.sequences[row] is not seq:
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
        if self.decode_ready_queue and len(seqs) < previous.num_decodes:
            return self._replace_slots(previous, seqs, source)
        if not seqs:
            return None
        # Drain when a new Prefill can actually use the next step. A full
        # Decode batch can keep advancing even when the waiting queue is long.
        if self._can_prefill(len(seqs)):
            return None
        # Known terminations leave holes before _retire runs. After an EOS or
        # cancellation the CPU queue has already been compacted by _retire.
        if not stable and rows is None:
            return self._replace_slots(previous, seqs, source)
        plan = ScheduledBatch(seqs, len(seqs), source_rows=source)
        if growing and not self._reserve_ahead(plan):
            return None
        if stable and len(seqs) == previous.num_decodes:
            plan.advance_inputs = not growing
            plan.page_rows = growing or None
        if stable and remaining and len(seqs) == len(self.decode_batch):
            self._decode = ResidentPlan(plan, self.decode_batch.copy(), remaining)
        return plan

    def _replace_slots(self, previous, survivors, source) -> ScheduledBatch | None:
        # Fill previous GPU slots with FIFO candidates, then take live tail
        # rows for any remaining holes. Dequeue only after submission.
        slots = [None] * previous.num_decodes
        for row, seq in zip(source, survivors, strict=True):
            slots[row] = seq
        count = min(len(slots), len(survivors) + len(self.decode_ready_queue))
        ready = iter(self.decode_ready_queue)
        tail = len(slots) - 1
        seqs, rows = [], []
        for row in range(count):
            seq = slots[row]
            if seq is None:
                seq = next(ready, None)
                if seq is not None:
                    row = -1
                else:
                    # Exactly enough live rows lie outside the new prefix.
                    while slots[tail] is None:
                        tail -= 1
                    row, seq = tail, slots[tail]
                    tail -= 1
            seqs.append(seq)
            rows.append(row)
        plan = ScheduledBatch(seqs, len(seqs), source_rows=rows)
        if not self._reserve_ahead(plan):
            return None
        return plan

    def _schedule_decode(self) -> list[Sequence]:
        decodes: list[Sequence] = []
        limit = self.decode_limit
        for seq in self.decode_batch:
            if len(decodes) == limit:
                break
            if len(seq.block_table) < seq.num_blocks and not self.kv.reserve(
                [seq], [seq.num_tokens]
            ):
                continue
            seq.num_scheduled_tokens = 1
            decodes.append(seq)
        return decodes

    def _schedule_prefill(self, budget: int, slots: int) -> list[Sequence]:
        prefills: list[Sequence] = []
        for seq in self.prefill_queue:
            if budget <= 0 or len(prefills) >= slots:
                break
            if seq.block_table:
                end = min(seq.num_tokens, seq.num_cached_tokens + budget)
                if not self.kv.reserve([seq], [end]):
                    break
            else:
                if not self.kv.try_allocate(seq, budget):
                    break
                # Even a full prefix hit needs one forward pass for logits.
                seq.num_cached_tokens = min(seq.num_cached_tokens, seq.num_tokens - 1)

            need = seq.num_tokens - seq.num_cached_tokens
            chunk = min(need, budget)
            seq.num_scheduled_tokens = chunk
            prefills.append(seq)
            budget -= chunk
        return prefills

    def preempt(self, seq: Sequence) -> None:
        if seq.status == SequenceStatus.FINISHED:
            return
        self._decode = None
        self._drain_pending()
        seq.status = SequenceStatus.WAITING
        self.kv.deallocate(seq, publish=False)
        self.prefill_queue.appendleft(seq)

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
            if (
                not reused
                and batch.source_rows is not None
                and seq.status != SequenceStatus.RUNNING
            ):
                continue
            seq.num_cached_tokens = batch.context_lens[row]
            seq.num_scheduled_tokens = 0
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
                    seq.status = SequenceStatus.DECODE_READY
                    self.decode_ready_queue.append(seq)
                continue

            if not is_prefill:
                self._retire(seq)
            seq.status = SequenceStatus.FINISHED
            self._release(seq, publish=True)
            finished.append(seq)
        if self.pending is not None and self.deferred_blocks:
            # A resident plan advances lengths only *after* submission.
            # Rebuild both the next plan and its inputs from the new page IDs.
            self._decode = None
            self.pending.invalidate_inputs()
        # Several simultaneous exits can make sequential tail swaps differ
        # from the already submitted GPU order. Commit that order once.
        if self.pending is not None and not reused and self.pending.plan.remap:
            self._commit_slots(self.pending.plan)
        if not self.decode_batch and not self.decode_ready_queue:
            self._drain_pending()
        if self.pending is None:
            self._fill_idle()
        return finished
