from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
from torch import nn

from ..data import Batch, BatchBuilder, BlockPool, DecodeInputs, ScheduledBatch
from .context import ForwardContext, forward_context
from .decode_graph import DecodeGraphs, decode_bucket
from .kv_store import PagedStore
from .sampler import Sampler


def compile_prefill(model: nn.Module) -> nn.Module:
    return torch.compile(
        model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
    )


@dataclass
class PendingBatch:
    plan: ScheduledBatch
    inputs: Batch | None  # Invalidated when prefix publication remaps a page.
    samples: torch.Tensor
    host: torch.Tensor
    ready: torch.cuda.Event

    def result(self) -> list[int]:
        self.ready.synchronize()
        return self.host.tolist()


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
        context_len: int | None = None,
        prefill_model: nn.Module | None = None,
    ):
        self.model = model
        if prefill_model is not None:
            self.prefill_model = prefill_model
        self.store = PagedStore(pool)
        self.sampler = sampler
        self._readbacks = []
        self._next_slot = 0
        self.optimized = device.type == "cuda" and not enforce_eager
        self.max_model_len = model.model.rotary_emb.cos_sin_cache.size(0)
        max_pages = min(
            pool.num_blocks,
            (self.max_model_len + pool.block_size - 1) // pool.block_size,
        )
        self.decode_inputs = DecodeInputs(
            max_seqs=max_num_seqs,
            max_pages=max_pages,
            context_pages=(
                (context_len + pool.block_size - 1) // pool.block_size
                if context_len is not None
                else None
            ),
            device=device,
        )
        self.decode_graphs = DecodeGraphs(
            max_num_seqs, self.decode_inputs.updates, pool.block_size
        )
        self.builder = BatchBuilder(
            max_seqs=max_num_seqs,
            max_tokens=max_num_batched_tokens,
            max_pages=max_pages,
            device=device,
        )

    @cached_property
    def prefill_model(self):
        return compile_prefill(self.model)

    def close(self) -> None:
        if self.builder is None:
            return
        if self.builder.storage.is_cuda:
            torch.cuda.synchronize(self.builder.storage.device)
        self.decode_graphs.close()
        self._readbacks.clear()
        self.__dict__.pop("prefill_model", None)
        self.decode_inputs = self.builder = self.store = self.model = None

    def _context(self, plan: ScheduledBatch | None, batch: Batch) -> ForwardContext:
        # Startup uses a one-token Decode layout without scheduling a request.
        prefill = plan is not None and not plan.decode_only
        return ForwardContext(
            is_prefill=prefill,
            store=self.store,
            block_tables=batch.block_tables,
            slot_mapping=batch.slot_mapping,
            cu_seqlens_q=batch.cu_seqlens_q,
            cu_seqlens_k=batch.cu_seqlens_k,
            cache_seqlens=batch.cache_seqlens,
            max_seqlen_q=(
                max(s.num_scheduled_tokens for s in plan.sequences) if prefill else 1
            ),
            max_seqlen_k=max(plan.context_lens) if plan is not None else 1,
        )

    @torch.inference_mode()
    def capture_decode_graphs(self, *, zos: bool) -> None:
        """Capture on the final KV pool, largest first to share graph memory."""
        if not self.optimized:
            return
        inputs = self.decode_inputs
        graphs = self.decode_graphs
        widths = sorted({inputs.context_pages, inputs.max_pages}, reverse=True)
        modes = (False, True) if zos else (False,)
        for rows in reversed(graphs.buckets):
            for pages in widths:
                batch = inputs.capture_batch(rows, pages)
                with forward_context(self._context(None, batch)):
                    for advance in modes:
                        graphs.capture(self.model, batch, advance=advance)

    def _forward(self, plan: ScheduledBatch, batch: Batch) -> torch.Tensor | None:
        with forward_context(self._context(plan, batch)) as ctx:
            model = (
                self.prefill_model if self.optimized and ctx.is_prefill else self.model
            )
            hidden = model(batch.input_ids, batch.positions)
        if not plan.num_samples:
            return None
        if ctx.is_prefill:
            last = batch.cu_seqlens_q[1 : plan.num_samples + 1] - 1
            hidden = hidden.index_select(0, last)
        return self.model.compute_logits(hidden)

    @torch.inference_mode()
    def run(self, plan: ScheduledBatch) -> list[int]:
        tokens, _ = self._execute(plan)
        results = tokens.tolist() if tokens is not None else []
        if plan.num_samples < len(plan.sequences):
            results.append(-1)
        return results

    @torch.inference_mode()
    def submit(
        self, plan: ScheduledBatch, previous: PendingBatch | None = None
    ) -> PendingBatch:
        """Queue a pure Decode step. At most two results can coexist."""
        if (
            not plan.decode_only
            or not plan.num_decodes
            or plan.num_samples != plan.num_decodes
        ):
            raise ValueError("ZOS requires a pure Decode batch")
        stream = torch.cuda.current_stream(self.decode_inputs.storage.device)
        if previous is not None:
            # Also order calls made under different current CUDA streams.
            stream.wait_event(previous.ready)
            previous.samples.record_stream(stream)
        if not self._readbacks:
            self._readbacks = [
                (
                    torch.empty(
                        self.decode_inputs.max_seqs, dtype=torch.long, pin_memory=True
                    ),
                    torch.cuda.Event(),
                )
                for _ in range(2)
            ]
        tokens, inputs = self._execute(plan, previous)
        host, ready = self._readbacks[self._next_slot]
        self._next_slot ^= 1
        host = host[: plan.num_samples]
        host.copy_(tokens, non_blocking=True)
        ready.record(stream)
        return PendingBatch(plan, inputs, tokens, host, ready)

    def _execute(
        self, plan: ScheduledBatch, previous: PendingBatch | None = None
    ) -> tuple[torch.Tensor | None, Batch]:
        bucket = (
            decode_bucket(plan.num_decodes, self.decode_graphs.buckets)
            if self.optimized and plan.decode_only
            else None
        )
        advance_in_graph = False
        resident = previous.inputs if previous is not None else None
        if not plan.decode_only:
            batch = self.builder.build(plan)
        elif resident is not None and (
            plan.advance_inputs or self.decode_inputs.stage_pages(plan, resident)
        ):
            batch = resident
            # Only greedy sampling writes to the graph's fixed token buffer.
            advance_in_graph = bucket is not None and not batch.sampling.groups
            if not advance_in_graph:
                from .decode_step import advance_decode

                advance_decode(
                    batch,
                    previous.samples,
                    self.decode_inputs.updates,
                    self.store.pool.block_size,
                )
        else:
            batch = self.decode_inputs.build(
                plan,
                decode_bucket=bucket,
                previous_tokens=previous.samples if previous is not None else None,
                previous_batch=resident,
            )

        count = plan.num_samples
        if bucket is None:
            logits = self._forward(plan, batch)
            if logits is None:
                return None, batch
            greedy = None
        else:
            if not self.decode_graphs.replay(batch, advance=advance_in_graph):
                with forward_context(self._context(plan, batch)):
                    self.decode_graphs.capture(
                        self.model, batch, advance=advance_in_graph
                    )
            if advance_in_graph:
                # Argmax updated the same view used by the preceding step.
                return previous.samples, batch
            logits, greedy = self.decode_graphs.outputs(count)
            if not batch.sampling.groups:
                return greedy, batch
        tokens = self.sampler(
            logits,
            batch.temperatures[:count],
            batch.min_ps[:count],
            batch.top_ps[:count],
            batch.top_ks[:count],
            plan=batch.sampling,
            greedy_tokens=greedy,
        )
        return tokens, batch
