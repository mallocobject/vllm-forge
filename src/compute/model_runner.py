from __future__ import annotations

from functools import cached_property

import torch
from torch import nn

from ..data import Batch, BatchBuilder, BlockPool, ScheduledBatch
from .context import ForwardContext, get_forward_context, set_forward_context
from .decode_graph import DecodeGraphs, decode_bucket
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
        enforce_eager: bool = False,
    ):
        self.model = model
        self.store = PagedStore(pool)
        self.sampler = sampler
        self.optimized = device.type == "cuda" and not enforce_eager
        self.decode_graphs = DecodeGraphs()
        # A limit of e.g. 7 still needs room for the 8-row graph.
        largest = decode_bucket(min(max_num_seqs, max_num_batched_tokens)) or 0
        self.builder = BatchBuilder(
            max_seqs=max(max_num_seqs, largest),
            max_tokens=max(max_num_batched_tokens, largest),
            max_pages=pool.num_blocks,
            device=device,
        )

    @cached_property
    def prefill_model(self):
        return torch.compile(
            self.model,
            fullgraph=True,
            dynamic=True,
            options={"triton.cudagraphs": False},
        )

    def close(self) -> None:
        if self.builder is None:
            return
        if self.builder.storage.is_cuda:
            torch.cuda.synchronize(self.builder.storage.device)
        self.decode_graphs.close()
        self.__dict__.pop("prefill_model", None)
        self.builder = self.store = self.model = None

    def _forward(
        self, plan: ScheduledBatch, batch: Batch, bucket: int | None = None
    ) -> torch.Tensor:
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
            if bucket is not None:
                return self.decode_graphs.run(self.model, batch, plan.num_decodes)
            model = (
                self.prefill_model if self.optimized and ctx.is_prefill else self.model
            )
            return model(batch.input_ids, batch.positions)
        finally:
            set_forward_context(previous)

    @torch.inference_mode()
    def run(self, plan: ScheduledBatch) -> list[int]:
        bucket = None
        if self.optimized and plan.num_decodes == len(plan.sequences):
            bucket = decode_bucket(plan.num_decodes)
        batch = self.builder.build(plan, decode_bucket=bucket)
        hidden = self._forward(plan, batch, bucket)
        count = plan.num_samples
        if not count:
            return [-1]
        if plan.num_decodes != len(plan.sequences):
            last = batch.cu_seqlens_q[1 : count + 1] - 1
            hidden = hidden.index_select(0, last)
        logits = self.model.compute_logits(hidden)
        tokens = self.sampler(
            logits,
            batch.temperatures[:count],
            batch.min_ps[:count],
            batch.top_ps[:count],
            batch.top_ks[:count],
            plan=batch.sampling,
        )
        results = tokens.tolist()
        if count < len(plan.sequences):
            results.append(-1)
        return results
