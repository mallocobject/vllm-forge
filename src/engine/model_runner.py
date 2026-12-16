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
from ..paged_attention import slots_tensor
from ..sampler import Sampler


class ModelRunner:
    def __init__(
        self, model: nn.Module, kv: KVManager, sampler: Sampler, *, device: torch.device
    ):
        self.model = model
        self.kv = kv
        self.sampler = sampler
        self.block_size = kv.block_size
        self.device = device

    def _tensor(self, data, dtype=torch.long) -> torch.Tensor:
        return torch.tensor(data, device=self.device, dtype=dtype)

    def _forward(
        self, ids: torch.Tensor, positions: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        previous = get_forward_context()
        set_forward_context(ctx)
        try:
            return self.model(ids, positions)
        finally:
            set_forward_context(previous)

    def _sample_one(self, logits: torch.Tensor, seq: Sequence) -> int:
        if seq.temperature is not None and seq.temperature <= 0:
            return int(torch.argmax(logits, dim=-1).item())

        def opt(v, dtype):
            return None if v is None else self._tensor([v], dtype)

        token = self.sampler(
            logits,
            opt(seq.temperature, torch.float),
            opt(seq.min_p, torch.float),
            opt(seq.top_p, torch.float),
            opt(seq.top_k, torch.int),
        )

        return int(token.item())

    @torch.inference_mode()
    def run_prefill_one(self, seq: Sequence) -> int:
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        ctx = ForwardContext(
            is_prefill=True,
            store=self.kv.store,
            block_tables=[seq.block_table],
            slot_mapping=slots_tensor(
                seq.block_table, start, end, self.block_size, device=self.device
            ),
            query_lens=[end - start],
            context_lens=[end],
            cached_lens=[start],
        )
        ids = self._tensor([seq.token_ids[start:end]])
        positions = torch.arange(start, end, device=self.device).unsqueeze(0)
        hidden = self._forward(ids, positions, ctx)
        if end < seq.num_tokens:
            return -1  # Intermediate chunks only populate the KV cache.
        return self._sample_one(self.model.compute_logits(hidden[:, -1]), seq)

    @torch.inference_mode()
    def run_decode_batch(self, seqs: list[Sequence]) -> list[int]:
        ids = self._tensor([seq.last_token for seq in seqs]).unsqueeze(1)
        positions = [len(seq) - 1 for seq in seqs]
        slots = [
            seq.block_table[-1] * self.block_size + pos % self.block_size
            for seq, pos in zip(seqs, positions)
        ]
        ctx = ForwardContext(
            is_prefill=False,
            store=self.kv.store,
            block_tables=[s.block_table for s in seqs],
            slot_mapping=self._tensor(slots),
            query_lens=[1] * len(seqs),
            context_lens=[len(s) for s in seqs],
        )
        hidden = self._forward(ids, self._tensor(positions).unsqueeze(1), ctx)
        logits = self.model.compute_logits(hidden[:, -1])
        return [self._sample_one(logits[i : i + 1], seq) for i, seq in enumerate(seqs)]

    def run(
        self, prefills: list[Sequence], decodes: list[Sequence]
    ) -> tuple[list[int], list[int]]:
        decode_ids = self.run_decode_batch(decodes) if decodes else []
        prefill_ids = [self.run_prefill_one(seq) for seq in prefills]
        return prefill_ids, decode_ids
