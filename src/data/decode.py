"""Fixed-address, one-token-per-row inputs for Decode."""

from dataclasses import replace

import torch

from .batch import Batch, SamplingPlan, ScheduledBatch, fill_sampling


class DecodeInputs:
    def __init__(
        self,
        *,
        max_seqs: int,
        max_pages: int,
        device: torch.device,
        context_pages: int | None = None,
    ):
        self.max_seqs = max_seqs
        self.max_pages = max_pages
        self.context_pages = min(context_pages or max_pages, max_pages)
        capacity = Batch.storage_words(max_seqs, max_seqs, max_pages, decode=True)
        cuda = device.type == "cuda"
        self.storage = torch.empty(capacity, dtype=torch.int32, device=device)
        self.host = (
            [
                torch.empty(capacity, dtype=torch.int32, pin_memory=True)
                for _ in range(2)
            ]
            if cuda
            else [self.storage]
        )
        self._events = [torch.cuda.Event() for _ in self.host] if cuda else []
        self._slot = 0
        self._layouts = {}

    def _layout(self, rows: int, pages: int):
        # Offsets depend on the padded shape, never on the number of live rows.
        key = rows, pages
        if key not in self._layouts:
            size = Batch.storage_words(rows, rows, pages, decode=True)
            device = Batch.views(self.storage[:size], rows, rows, pages, decode=True)
            stages = []
            for host in self.host:
                cpu = Batch.views(host[:size], rows, rows, pages, decode=True)
                stages.append(
                    (
                        cpu,
                        cpu.input_ids.numpy(),
                        cpu.positions.numpy(),
                        cpu.slot_mapping.numpy(),
                        cpu.cache_seqlens.numpy(),
                        cpu.block_tables.numpy(),
                    )
                )
            self._layouts[key] = (
                device,
                stages,
                device.temperatures.storage_offset(),
                size,
            )
        return self._layouts[key]

    def build(self, plan: ScheduledBatch, *, decode_bucket: int | None = None) -> Batch:
        seqs = plan.sequences
        count = len(seqs)
        rows = decode_bucket if decode_bucket is not None else count
        if (
            not (0 < count <= rows <= self.max_seqs)
            or not plan.decode_only
            or plan.num_tokens != count
        ):
            raise ValueError(
                "decode inputs require one token per request and a fitting bucket"
            )

        # Generation may extend beyond the configured prompt length. Keep a
        # second stable layout for long contexts without truncating any pages.
        required = max(len(seq.block_table) for seq in seqs)
        if required > self.max_pages:
            raise ValueError("decode page table exceeds KV pool capacity")
        pages = self.context_pages if required <= self.context_pages else self.max_pages
        device, stages, greedy_words, size = self._layout(rows, pages)
        index = self._slot
        if self._events:
            self._events[index].synchronize()
            self._slot ^= 1
        cpu, ids, pos, slots, lengths, tables = stages[index]
        tables.fill(0 if self._events else -1)
        greedy = True
        for i, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            page, offset = divmod(start, seq.block_size)
            ids[i] = seq.token_ids[start]
            pos[i] = start
            lengths[i] = start + 1
            slots[i] = (
                -1
                if start < seq.num_prefix_tokens
                else seq.block_table[page] * seq.block_size + offset
            )
            tables[i, : len(seq.block_table)] = seq.block_table
            greedy = greedy and seq.temperature <= 0

        if count < rows:
            ids[count:] = pos[count:] = 0
            slots[count:] = -1
            lengths[count:] = 1
            tables[count:, 0] = seqs[0].block_table[0]

        if greedy:
            sampling = SamplingPlan(any_greedy=True)
        else:
            sampling = fill_sampling(cpu, plan)
            sampling.order = device.sampling.order
        if self._events:
            words = greedy_words if greedy else size
            self.storage[:words].copy_(self.host[index][:words], non_blocking=True)
            self._events[index].record(torch.cuda.current_stream(self.storage.device))
        return replace(device, sampling=sampling)
