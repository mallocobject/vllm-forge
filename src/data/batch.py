from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate

import torch

from .sequence import Sequence
from .slots import slots_for_range


@dataclass
class ScheduledBatch:
    """One step in decode-first order. Offsets survive progress updates."""

    sequences: list[Sequence]
    num_decodes: int
    offsets: list[int] = field(init=False)
    context_lens: list[int] = field(init=False)

    def __post_init__(self):
        counts = [s.num_scheduled_tokens for s in self.sequences]
        self.offsets = list(accumulate(counts, initial=0))
        self.context_lens = [
            s.num_cached_tokens + n for s, n in zip(self.sequences, counts)
        ]

    @property
    def num_tokens(self) -> int:
        return self.offsets[-1]


@dataclass
class Batch:
    """Device views valid until the next build on the same stream."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cache_seqlens: torch.Tensor
    block_tables: torch.Tensor
    temperatures: torch.Tensor
    min_ps: torch.Tensor
    top_ps: torch.Tensor
    top_ks: torch.Tensor

    @classmethod
    def views(cls, storage: torch.Tensor, tokens: int, rows: int, pages: int) -> Batch:
        # Embedding, RoPE and KV slots use int64. Metadata uses 32-bit words.
        ids, pos, slots = storage[: 6 * tokens].view(torch.long).split(tokens)
        q, k, lengths, tables, temps, mins, tops, ks = storage[6 * tokens :].split(
            [rows + 1, rows + 1, rows, rows * pages, rows, rows, rows, rows]
        )
        return cls(
            ids,
            pos,
            slots,
            q,
            k,
            lengths,
            tables.view(rows, pages),
            temps.view(torch.float32),
            mins.view(torch.float32),
            tops.view(torch.float32),
            ks,
        )


class BatchBuilder:
    def __init__(
        self, *, max_seqs: int, max_tokens: int, max_pages: int, device: torch.device
    ):
        capacity = self._words(max_tokens, max_seqs, max_pages)
        cuda = device.type == "cuda"
        self.host = torch.empty(capacity, dtype=torch.int32, pin_memory=cuda)
        self.storage = torch.empty_like(self.host, device=device) if cuda else self.host
        self.copied = torch.cuda.Event() if cuda else None

    @staticmethod
    def _words(tokens: int, rows: int, pages: int) -> int:
        return 6 * tokens + 2 * (rows + 1) + rows * (pages + 5)

    def build(self, plan: ScheduledBatch) -> Batch:
        seqs = plan.sequences
        tokens, rows = plan.num_tokens, len(seqs)
        pages = max(len(s.block_table) for s in seqs)
        size = self._words(tokens, rows, pages)
        if size > self.host.numel():
            raise ValueError("scheduled inputs exceed batch capacity")

        # A partial prefill can return without any synchronous sample readback.
        if self.copied is not None:
            self.copied.synchronize()
        cpu = Batch.views(self.host[:size], tokens, rows, pages)
        ids, pos, slots = (
            x.numpy() for x in (cpu.input_ids, cpu.positions, cpu.slot_mapping)
        )
        tables = cpu.block_tables.numpy()
        tables.fill(-1)
        cpu.cu_seqlens_q.numpy()[:] = plan.offsets
        cpu.cu_seqlens_k.numpy()[:] = list(accumulate(plan.context_lens, initial=0))
        cpu.cache_seqlens.numpy()[:] = plan.context_lens
        temps, mins, tops, ks = (
            x.numpy() for x in (cpu.temperatures, cpu.min_ps, cpu.top_ps, cpu.top_ks)
        )
        for row, seq in enumerate(seqs):
            start, end = seq.num_cached_tokens, plan.context_lens[row]
            target = slice(plan.offsets[row], plan.offsets[row + 1])
            ids[target] = seq.token_ids[start:end]
            pos[target] = range(start, end)
            # On a full hit we replay the last query for logits only. The page
            # may be shared by other rows and must remain read-only.
            if end <= seq.num_prefix_tokens:
                slots[target] = -1
            else:
                slots[target] = slots_for_range(
                    seq.block_table, start, end, seq.block_size
                )
            tables[row, : len(seq.block_table)] = seq.block_table
            temps[row] = seq.temperature
            mins[row] = seq.min_p or 0.0
            tops[row] = seq.top_p or 1.0
            ks[row] = seq.top_k or 0

        if self.copied is None:
            return cpu
        self.storage[:size].copy_(self.host[:size], non_blocking=True)
        self.copied.record(torch.cuda.current_stream(self.storage.device))
        return Batch.views(self.storage[:size], tokens, rows, pages)
