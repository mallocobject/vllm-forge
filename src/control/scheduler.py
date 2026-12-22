from __future__ import annotations

from collections import deque

from ..data import KVManager, ScheduledBatch, Sequence, SequenceStatus


class Scheduler:
    def __init__(
        self,
        kv: KVManager,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        eos_token_id: int,
    ):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos = eos_token_id
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    @property
    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def cancel(self, seq: Sequence) -> None:
        if seq.is_finished:
            return
        queue = self.waiting if seq.status == SequenceStatus.WAITING else self.running
        queue.remove(seq)
        self.kv.deallocate(seq, publish=False)
        seq.num_scheduled_tokens = 0
        seq.status = SequenceStatus.FINISHED

    def clear(self) -> None:
        for queue in (self.running, self.waiting):
            while queue:
                self.cancel(queue[0])

    def schedule(self) -> ScheduledBatch:
        while True:
            decodes = self._schedule_decode()
            budget = self.max_num_batched_tokens - len(decodes)
            slots = self.max_num_seqs - len(decodes)
            if decodes:
                slots = min(slots, 1)
            prefills = self._schedule_prefill(budget, slots)
            if decodes or prefills or not self.running:
                return ScheduledBatch(decodes + prefills, len(decodes))

            # A partial prefill may hold the last page needed by a decoder.
            # Drop it before retrying so that it cannot block both queues.
            if self.waiting and self.waiting[0].block_table:
                self.kv.deallocate(self.waiting[0], publish=False)
                if self.kv.available_blocks:
                    continue
            if len(self.running) == 1:
                return ScheduledBatch([], 0)
            self.preempt(self.running.pop())

    def _schedule_decode(self) -> list[Sequence]:
        decodes: list[Sequence] = []
        limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        for seq in self.running:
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
        while self.waiting and budget > 0 and len(prefills) < slots:
            seq = self.waiting[0]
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
            if seq.need_sample:
                self.waiting.popleft()
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
        return prefills

    def preempt(self, seq: Sequence) -> None:
        if seq.status == SequenceStatus.FINISHED:
            return
        seq.status = SequenceStatus.WAITING
        self.kv.deallocate(seq, publish=False)
        self.waiting.appendleft(seq)

    def postprocess(
        self, batch: ScheduledBatch, token_ids: list[int]
    ) -> list[Sequence]:
        if len(token_ids) != len(batch.sequences):
            raise ValueError("expected one result per scheduled request")
        finished: list[Sequence] = []
        for seq, token_id in zip(batch.sequences, token_ids, strict=True):
            need_sample = seq.need_sample
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            if need_sample:
                seq.append_token(token_id)
                hit_eos = not seq.ignore_eos and token_id == self.eos
                if hit_eos or seq.num_completion_tokens >= seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.kv.finish(seq)
                    self.running.remove(seq)
                    finished.append(seq)
                    continue
            self.kv.sync_prefix(seq)
        return finished
