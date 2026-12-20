from __future__ import annotations

import torch
from torch import nn

from ..data import Batch, BatchBuilder, BlockPool, ScheduledBatch, Sequence
from .context import ForwardContext, get_forward_context, set_forward_context
from .kv_store import PagedStore
from .sampler import Sampler


class ModelRunner:
    def __init__(
        self,
        model: nn.Module,
        pool: BlockPool,
        sampler: Sampler,
        *,
        device: torch.device,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ):
        self.model = model
        self.store = PagedStore(pool)
        self.sampler = sampler
        self.builder = BatchBuilder(
            max_seqs=max_num_seqs,
            max_tokens=max_num_batched_tokens,
            max_pages=pool.num_blocks,
            device=device,
        )

    def _forward(self, plan: ScheduledBatch, batch: Batch) -> torch.Tensor:
        ctx = ForwardContext(
            is_prefill=plan.num_decodes < len(plan.sequences),
            store=self.store,
            block_tables=batch.block_tables,
            slot_mapping=batch.slot_mapping,
            cu_seqlens_q=batch.cu_seqlens_q,
            cu_seqlens_k=batch.cu_seqlens_k,
            cache_seqlens=batch.cache_seqlens,
            max_seqlen_q=max(s.num_scheduled_tokens for s in plan.sequences),
            max_seqlen_k=max(plan.context_lens),
        )
        previous = get_forward_context()
        set_forward_context(ctx)
        try:
            return self.model(batch.input_ids, batch.positions)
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
        hidden = self._forward(plan, batch)
        # Only the final prefill can exhaust the budget before it can sample.
        partial = not plan.sequences[-1].need_sample
        count = len(plan.sequences) - int(partial)
        if not count:
            return [-1]
        if plan.num_decodes != len(plan.sequences):
            last = batch.cu_seqlens_q[1 : count + 1] - 1
            hidden = hidden.index_select(0, last)
        logits = self.model.compute_logits(hidden)
        seqs = plan.sequences[:count]
        if all(s.temperature <= 0 for s in seqs):
            tokens = logits.argmax(dim=-1)
        else:
            tokens = torch.cat(
                [
                    self._sample_one(logits[i : i + 1], seq, batch, i)
                    for i, seq in enumerate(seqs)
                ]
            )
        results = tokens.tolist()
        if partial:
            results.append(-1)
        return results
