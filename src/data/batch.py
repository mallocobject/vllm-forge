from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    num_samples: int = field(init=False)

    def __post_init__(self):
        counts = [s.num_scheduled_tokens for s in self.sequences]
        self.offsets = list(accumulate(counts, initial=0))
        self.context_lens = [
            s.num_cached_tokens + n for s, n in zip(self.sequences, counts)
        ]

        # Only the last prefill can run out of budget mid-request.
        self.num_samples = len(self.sequences)
        if self.sequences and not self.sequences[-1].need_sample:
            self.num_samples -= 1

    @property
    def num_tokens(self) -> int:
        return self.offsets[-1]


@dataclass
class SamplingGroup:
    rows: list[int] = field(default_factory=list)
    max_k: int = 0
    variable_k: bool = False
    use_top_p: bool = False
    use_min_p: bool = False


@dataclass
class SamplingPlan:
    """Choose sampling kernels on the CPU, without reading CUDA scalars."""

    groups: dict[str, SamplingGroup] = field(default_factory=dict)
    any_greedy: bool = False
    order: torch.Tensor | None = None

    def add(self, row: int, temperature: float, k: int, p: float, min_p: float):
        if temperature <= 0:
            self.any_greedy = True
            return
        if k > 0:
            kind = "top_k"
        elif 0 < p < 1:
            kind = "top_p"
        elif min_p > 0:
            kind = "min_p"
        else:
            kind = "temperature"
        if kind not in self.groups:
            self.groups[kind] = SamplingGroup()
        group = self.groups[kind]
        group.rows.append(row)
        if k > 0:
            if group.max_k and group.max_k != k:
                group.variable_k = True
            group.max_k = max(group.max_k, k)
        group.use_top_p |= 0 < p < 1
        group.use_min_p |= min_p > 0

    def row_order(self) -> list[int]:
        return [row for group in self.groups.values() for row in group.rows]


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
    sampling: SamplingPlan

    @classmethod
    def views(
        cls,
        storage: torch.Tensor,
        tokens: int,
        rows: int,
        pages: int,
        sampling: SamplingPlan | None = None,
    ) -> Batch:
        # Embedding, RoPE and KV slots use int64. Metadata uses 32-bit words.
        ids, pos, slots = storage[: 6 * tokens].view(torch.long).split(tokens)
        q, k, lengths, tables, temps, mins, tops, ks, order = storage[
            6 * tokens :
        ].split([rows + 1, rows + 1, rows, rows * pages, rows, rows, rows, rows, rows])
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
            (
                SamplingPlan(order=order)
                if sampling is None
                else replace(sampling, order=order)
            ),
        )


class BatchBuilder:
    def __init__(
        self, *, max_seqs: int, max_tokens: int, max_pages: int, device: torch.device
    ):
        self.max_pages = max_pages
        capacity = self._words(max_tokens, max_seqs, max_pages)
        cuda = device.type == "cuda"
        self.host = torch.empty(capacity, dtype=torch.int32, pin_memory=cuda)
        self.storage = torch.empty_like(self.host, device=device) if cuda else self.host
        self.copied = torch.cuda.Event() if cuda else None

    @staticmethod
    def _words(tokens: int, rows: int, pages: int) -> int:
        return 6 * tokens + 2 * (rows + 1) + rows * (pages + 6)

    def build(self, plan: ScheduledBatch, *, decode_bucket: int | None = None) -> Batch:
        seqs = plan.sequences
        tokens, rows = plan.num_tokens, len(seqs)
        padding = 0
        if decode_bucket is not None:
            if plan.num_decodes != rows or tokens != rows or decode_bucket < rows:
                raise ValueError(
                    "decode bucket must fit a pure single-token decode batch"
                )
            # The graph references views of this storage by address. Their offsets
            # and strides must stay fixed even when a sequence acquires a page.
            padding = decode_bucket - rows
            tokens = rows = decode_bucket
            pages = self.max_pages
        else:
            pages = max(len(s.block_table) for s in seqs)
        size = self._words(tokens, rows, pages)
        if size > self.host.numel():
            raise ValueError("scheduled inputs exceed batch capacity")

        # A partial prefill can return without any synchronous sample readback.
        if self.copied is not None:
            self.copied.synchronize()
        cpu = Batch.views(self.host[:size], tokens, rows, pages)
        sampling = cpu.sampling
        ids, pos, slots = (
            x.numpy() for x in (cpu.input_ids, cpu.positions, cpu.slot_mapping)
        )
        tables = cpu.block_tables.numpy()
        tables.fill(0 if decode_bucket is not None else -1)
        if padding:
            # A dummy query reads one valid slot but never modifies the pool.
            ids[-padding:] = 0
            pos[-padding:] = 0
            slots[-padding:] = -1
            tables[-padding:, 0] = seqs[0].block_table[0]
        lengths = plan.context_lens + [1] * padding if padding else plan.context_lens
        cpu.cu_seqlens_q.numpy()[:] = range(rows + 1) if padding else plan.offsets
        cpu.cu_seqlens_k.numpy()[:] = list(accumulate(lengths, initial=0))
        cpu.cache_seqlens.numpy()[:] = lengths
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
            k, p, min_p = seq.top_k or 0, seq.top_p or 1.0, seq.min_p or 0.0
            temps[row], ks[row], tops[row], mins[row] = seq.temperature, k, p, min_p
            if row < plan.num_samples:
                sampling.add(row, seq.temperature, k, p, min_p)

        if len(sampling.groups) > 1:
            order = sampling.row_order()
            sampling.order.numpy()[: len(order)] = order

        if self.copied is None:
            return cpu
        self.storage[:size].copy_(self.host[:size], non_blocking=True)
        self.copied.record(torch.cuda.current_stream(self.storage.device))
        return Batch.views(self.storage[:size], tokens, rows, pages, sampling)
