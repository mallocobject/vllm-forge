from __future__ import annotations

from collections import deque

from ..kv import KVManager, Sequence, SequenceStatus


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

    def schedule(self) -> tuple[list[Sequence], list[Sequence]]:
        while True:
            decodes = self._schedule_decode()
            budget = self.max_num_batched_tokens - len(decodes)
            slots = self.max_num_seqs - len(decodes)
            if decodes:
                slots = min(slots, 1)
            prefills = self._schedule_prefill(budget, slots)
            if decodes or prefills or len(self.running) < 2:
                return prefills, decodes

            # Only preempt when neither queue can make progress.
            self.preempt(self.running.pop())

    def _schedule_decode(self) -> list[Sequence]:
        decodes: list[Sequence] = []
        limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        for seq in self.running:
            if len(decodes) == limit:
                break
            if not self.kv.can_append(seq):
                continue
            self.kv.ensure_blocks(seq)
            seq.num_scheduled_tokens = 1
            decodes.append(seq)
        return decodes

    def _schedule_prefill(self, budget: int, slots: int) -> list[Sequence]:
        prefills: list[Sequence] = []
        while self.waiting and budget > 0 and len(prefills) < slots:
            seq = self.waiting[0]
            if not seq.block_table:
                if not self.kv.try_allocate(seq):
                    break
                # Even a full prefix hit needs one forward pass for logits.
                seq.num_cached_tokens = min(seq.num_cached_tokens, seq.num_tokens - 1)

            need = seq.num_tokens - seq.num_cached_tokens
            chunk = min(need, budget)
            seq.num_scheduled_tokens = chunk
            prefills.append(seq)
            budget -= chunk
            if chunk == need:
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
        self, seqs: list[Sequence], token_ids: list[int], *, is_prefill: bool
    ) -> list[Sequence]:
        finished: list[Sequence] = []
        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            if not is_prefill or seq.num_cached_tokens == seq.num_tokens:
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
