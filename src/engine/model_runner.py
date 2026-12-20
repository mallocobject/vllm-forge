from __future__ import annotations

import torch
from torch import nn

from ..kv import (
    ForwardContext,
    KVManager,
    Sequence,
    get_forward_context,
    set_forward_context,
)
from ..sampler import Sampler
from .batch import Batch, BatchBuilder, ScheduledBatch


class ModelRunner:
    def __init__(
        self,
        model: nn.Module,
        kv: KVManager,
        sampler: Sampler,
        *,
        device: torch.device,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ):
        self.model = model
        self.kv = kv
        self.sampler = sampler
        self.builder = BatchBuilder(
            max_seqs=max_num_seqs,
            max_tokens=max_num_batched_tokens,
            max_pages=kv.pool.num_blocks,
            device=device,
        )

    def _forward(
        self, plan: ScheduledBatch, batch: Batch, first: int, stop: int
    ) -> torch.Tensor:
        rows = slice(first, stop)
        tokens = slice(plan.offsets[first], plan.offsets[stop])
        seqs = plan.sequences[rows]
        ctx = ForwardContext(
            is_prefill=first >= plan.num_decodes,
            store=self.kv.store,
            block_tables=batch.block_tables[rows],
            slot_mapping=batch.slot_mapping[tokens],
            query_lens=[s.num_scheduled_tokens for s in seqs],
            context_lens=plan.context_lens[rows],
            cached_lens=[s.num_cached_tokens for s in seqs],
        )
        previous = get_forward_context()
        set_forward_context(ctx)
        try:
            ids = batch.input_ids[tokens].view(len(seqs), -1)
            positions = batch.positions[tokens].view_as(ids)
            return self.model(ids, positions)
        finally:
            set_forward_context(previous)

    def _sample_one(
        self, logits: torch.Tensor, seq: Sequence, batch: Batch, row: int
    ) -> torch.Tensor:
        if seq.temperature <= 0:
            return logits.argmax(dim=-1)
        index = slice(row, row + 1)
        return self.sampler(
            logits,
            batch.temperatures[index],
            batch.min_ps[index] if seq.min_p is not None else None,
            batch.top_ps[index] if seq.top_p is not None else None,
            batch.top_ks[index] if seq.top_k is not None else None,
        )

    @torch.inference_mode()
    def run(self, plan: ScheduledBatch) -> list[int]:
        batch = self.builder.build(plan)
        # Eager SDPA still expects [B, 1] for decode and [1, T] per prefill.
        groups = [(0, plan.num_decodes)] if plan.num_decodes else []
        groups.extend((i, i + 1) for i in range(plan.num_decodes, len(plan.sequences)))
        samples = []
        sampled_rows = []
        for first, stop in groups:
            hidden = self._forward(plan, batch, first, stop)
            if not plan.sequences[first].need_sample:
                continue
            logits = self.model.compute_logits(hidden[:, -1])
            sampled_rows.extend(range(first, stop))
            seqs = plan.sequences[first:stop]
            if all(s.temperature <= 0 for s in seqs):
                samples.append(logits.argmax(dim=-1))
            else:
                samples.extend(
                    self._sample_one(logits[i : i + 1], seq, batch, first + i)
                    for i, seq in enumerate(seqs)
                )

        results = [-1] * len(plan.sequences)
        if samples:
            tokens = samples[0] if len(samples) == 1 else torch.cat(samples)
            for row, token in zip(sampled_rows, tokens.tolist(), strict=True):
                results[row] = token
        return results
