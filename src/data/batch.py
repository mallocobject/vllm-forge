from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import accumulate

import torch

from .sequence import Sequence


@dataclass
class ScheduledBatch:
    """Decode-first plan. A resident Decode plan advances on CPU commit."""

    sequences: list[Sequence]
    num_decodes: int
    # A non-negative row reads the preceding GPU sample. -1 takes the
    # already confirmed last token of a newly admitted Decode request.
    source_rows: list[int] | None = field(default=None, kw_only=True)
    advance_inputs: bool = field(default=False, init=False)
    # Only the first step of a resident plan may append pages.
    page_rows: list[int] | None = field(default=None, init=False)
    remap: bool = field(default=False, init=False)
    offsets: list[int] = field(init=False)
    context_lens: list[int] = field(init=False)
    num_samples: int = field(init=False)

    def __post_init__(self):
        if self.source_rows is not None:
            if not self.decode_only or len(self.source_rows) != self.num_decodes:
                raise ValueError("lookahead requires one source row per Decode")
            # The sample at position num_tokens is still on the GPU. Do not
            # append placeholders to the token history used for prefix hashing.
            self.offsets = list(range(self.num_decodes + 1))
            # A fresh row (-1) also differs from its destination index.
            self.remap = any(i != row for i, row in enumerate(self.source_rows))
            self.context_lens = [
                s.num_tokens + (row != -1)
                for s, row in zip(self.sequences, self.source_rows, strict=True)
            ]
            self.num_samples = self.num_decodes
            return
        counts = [s.num_scheduled_tokens for s in self.sequences]
        self.offsets = list(accumulate(counts, initial=0))
        self.context_lens = [
            s.num_cached_tokens + n for s, n in zip(self.sequences, counts, strict=True)
        ]

        # Only the last prefill can run out of budget mid-request.
        self.num_samples = len(self.sequences)
        if self.sequences and not self.sequences[-1].need_sample:
            self.num_samples -= 1

    @property
    def decode_only(self) -> bool:
        return self.num_decodes == len(self.sequences)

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
    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_k: torch.Tensor | None
    cache_seqlens: torch.Tensor
    block_tables: torch.Tensor
    temperatures: torch.Tensor
    min_ps: torch.Tensor
    top_ps: torch.Tensor
    top_ks: torch.Tensor
    sampling: SamplingPlan

    @staticmethod
    def storage_words(
        tokens: int, rows: int, pages: int, *, decode: bool = False
    ) -> int:
        # Three int64 token fields, optional offsets, lengths, page IDs and
        # five sampling fields. Keep the sampling fields last for greedy Decode.
        offsets = 0 if decode else 2 * (rows + 1)
        return 6 * tokens + offsets + rows * (1 + pages + 5)

    @classmethod
    def views(
        cls,
        storage: torch.Tensor,
        tokens: int,
        rows: int,
        pages: int,
        sampling: SamplingPlan | None = None,
        *,
        decode: bool = False,
    ) -> Batch:
        # Embedding, RoPE and KV slots use int64. Metadata uses 32-bit words.
        ids, pos, slots = storage[: 6 * tokens].view(torch.long).split(tokens)
        metadata = storage[6 * tokens :]
        q = k = None
        if not decode:
            q, k = metadata[: 2 * (rows + 1)].split(rows + 1)
            metadata = metadata[2 * (rows + 1) :]
        lengths, tables, temps, mins, tops, ks, order = metadata.split(
            [rows, rows * pages, rows, rows, rows, rows, rows]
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
            (
                SamplingPlan(order=order)
                if sampling is None
                else replace(sampling, order=order)
            ),
        )


@dataclass
class PendingBatch:
    """A submitted Decode plan and its input, sample and readback buffers."""

    plan: ScheduledBatch
    inputs: Batch | None  # Invalidated when prefix publication remaps a page.
    samples: torch.Tensor
    host: torch.Tensor
    ready: torch.cuda.Event

    def invalidate_inputs(self) -> None:
        """Keep sampled IDs, but require the next submission to rebuild the page table."""
        self.inputs = None

    def wait(self) -> None:
        self.ready.synchronize()

    def result(self) -> list[int]:
        self.wait()
        return self.host.tolist()


def fill_sampling(cpu: Batch, plan: ScheduledBatch) -> SamplingPlan:
    """Pack the sampling parameters and group order for real rows only."""
    sampling = SamplingPlan(order=cpu.sampling.order)
    temps, mins, tops, ks = (
        x.numpy() for x in (cpu.temperatures, cpu.min_ps, cpu.top_ps, cpu.top_ks)
    )
    for row, seq in enumerate(plan.sequences):
        k, p, min_p = seq.top_k or 0, seq.top_p or 1.0, seq.min_p or 0.0
        temps[row], ks[row], tops[row], mins[row] = seq.temperature, k, p, min_p
        if row < plan.num_samples:
            sampling.add(row, seq.temperature, k, p, min_p)
    if len(sampling.groups) > 1:
        order = sampling.row_order()
        sampling.order.numpy()[: len(order)] = order
    return sampling


def _kv_slots(seq: Sequence, start: int, end: int) -> list[int]:
    # A full hit replays the last query for logits. Other rows may share its page.
    if end <= seq.num_prefix_tokens:
        return [-1] * (end - start)
    pages, size = seq.block_table, seq.block_size
    return [pages[pos // size] * size + pos % size for pos in range(start, end)]


class BatchBuilder:
    def __init__(
        self, *, max_seqs: int, max_tokens: int, max_pages: int, device: torch.device
    ):
        capacity = Batch.storage_words(max_tokens, max_seqs, max_pages)
        cuda = device.type == "cuda"
        self.host = torch.empty(capacity, dtype=torch.int32, pin_memory=cuda)
        self.storage = torch.empty_like(self.host, device=device) if cuda else self.host
        self.copied = torch.cuda.Event() if cuda else None

    def build(self, plan: ScheduledBatch) -> Batch:
        seqs = plan.sequences
        tokens, rows = plan.num_tokens, len(seqs)
        pages = max(len(s.block_table) for s in seqs)
        size = Batch.storage_words(tokens, rows, pages)
        if size > self.host.numel():
            raise ValueError("scheduled inputs exceed batch capacity")

        # A partial prefill can return without any synchronous sample readback.
        if self.copied is not None:
            self.copied.synchronize()
        cpu = Batch.views(self.host[:size], tokens, rows, pages)
        cpu.sampling = fill_sampling(cpu, plan)
        ids, pos, slots = (
            x.numpy() for x in (cpu.input_ids, cpu.positions, cpu.slot_mapping)
        )
        tables = cpu.block_tables.numpy()
        tables.fill(-1)
        cpu.cu_seqlens_q.numpy()[:] = plan.offsets
        cpu.cu_seqlens_k.numpy()[:] = list(accumulate(plan.context_lens, initial=0))
        cpu.cache_seqlens.numpy()[:] = plan.context_lens
        for row, seq in enumerate(seqs):
            start, end = seq.num_cached_tokens, plan.context_lens[row]
            target = slice(plan.offsets[row], plan.offsets[row + 1])
            ids[target] = seq.token_ids[start:end]
            pos[target] = range(start, end)
            slots[target] = _kv_slots(seq, start, end)
            tables[row, : len(seq.block_table)] = seq.block_table

        if self.copied is None:
            return cpu
        self.storage[:size].copy_(self.host[:size], non_blocking=True)
        self.copied.record(torch.cuda.current_stream(self.storage.device))
        return Batch.views(self.storage[:size], tokens, rows, pages, cpu.sampling)
