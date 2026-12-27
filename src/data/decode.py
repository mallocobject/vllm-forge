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
        # Only consecutive ZOS batches can reuse the live layout. The compact
        # update buffer never aliases the resident tables or sampling fields.
        self.updates = torch.empty_like(self.storage)
        self._packets = [t.numpy() for t in self.host]
        self._floats = [t.view(torch.float32).numpy() for t in self.host]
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

    def capture_batch(self, rows: int, pages: int) -> Batch:
        """Use the live input addresses with read-only attention to page zero."""
        batch, _, _, _ = self._layout(rows, pages)
        batch.input_ids.zero_()
        batch.positions.zero_()
        batch.slot_mapping.fill_(-1)
        batch.cache_seqlens.fill_(1)
        batch.block_tables.zero_()
        return batch

    def _stage(self) -> int:
        index = self._slot
        if self._events:
            self._events[index].synchronize()
            self._slot ^= 1
        return index

    def _upload(self, index: int, target: torch.Tensor, start: int, end: int) -> None:
        target[start:end].copy_(self.host[index][start:end], non_blocking=True)
        self._events[index].record(torch.cuda.current_stream(self.storage.device))

    def stage_pages(self, plan: ScheduledBatch, batch: Batch) -> bool:
        """Only crossing rows read their new page ID in the advance kernel."""
        rows = plan.page_rows
        if not rows:
            return False
        width = batch.block_tables.size(1)
        if any(len(plan.sequences[i].block_table) > width for i in rows):
            return False
        index = self._stage()
        packet = self._packets[index]
        for i in rows:
            packet[i] = plan.sequences[i].block_table[-1]
        # Include gaps in one transfer. The kernel ignores non-crossing rows.
        self._upload(index, self.updates, rows[0], rows[-1] + 1)
        return True

    def _patch_rows(
        self, plan: ScheduledBatch, batch: Batch, samples: torch.Tensor
    ) -> Batch | None:
        """Update changed rows in a compatible, GPU-resident Decode layout."""
        from ..compute.decode_step import patch_decode

        seqs = plan.sequences
        rows = batch.input_ids.numel()
        greedy = all(s.temperature <= 0 for s in seqs)
        if not greedy and not batch.sampling.groups:
            # Greedy-only builds deliberately omit all sampling fields.
            return None

        index = self._stage()
        packet = self._packets[index]
        floats = self._floats[index]
        sampling = SamplingPlan(any_greedy=greedy, order=batch.sampling.order)
        # One header word per row: 0 advances, ~bid appends a page, a positive
        # offset addresses a replacement record (source, position, params, IDs).
        end = rows if greedy else 2 * rows
        for i, (seq, source) in enumerate(zip(seqs, plan.source_rows, strict=True)):
            pos = plan.context_lens[i] - 1
            if not greedy:
                k, p, m = seq.top_k or 0, seq.top_p or 1.0, seq.min_p or 0.0
                sampling.add(i, seq.temperature, k, p, m)
            if source == i:
                packet[i] = ~seq.block_table[-1] if pos % seq.block_size == 0 else 0
                continue
            packet[i] = end
            packet[end] = ~seq.last_token if source == -1 else source
            packet[end + 1] = pos
            end += 2
            if not greedy:
                floats[end : end + 3] = seq.temperature, m, p
                packet[end + 3] = k
                end += 4
            stop = end + len(seq.block_table)
            packet[end:stop] = seq.block_table
            end = stop
        if len(sampling.groups) > 1:
            order = sampling.row_order()
            packet[rows : rows + len(order)] = order
        self._upload(index, self.updates, 0, end)
        updated = replace(batch, sampling=sampling)
        patch_decode(updated, samples, self.updates, len(seqs), seqs[0].block_size)
        return updated

    def build(
        self,
        plan: ScheduledBatch,
        *,
        decode_bucket: int | None = None,
        previous_tokens: torch.Tensor | None = None,
        previous_batch: Batch | None = None,
    ) -> Batch:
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

        source_rows = plan.source_rows
        if (source_rows is None) != (previous_tokens is None):
            raise ValueError("lookahead requires both source rows and GPU samples")
        # Both Triton paths read samples by raw row index. Validate the CPU
        # mapping before uploading it, reserving -1 for a new request.
        if source_rows is not None and (
            min(source_rows) < -1 or max(source_rows) >= previous_tokens.numel()
        ):
            raise ValueError("invalid Decode source row")
        remap = plan.remap
        # Generation may extend beyond the configured prompt length. Keep a
        # second stable layout for long contexts without truncating any pages.
        required = max(len(seq.block_table) for seq in seqs)
        if required > self.max_pages:
            raise ValueError("decode page table exceeds per-sequence page limit")
        pages = self.context_pages if required <= self.context_pages else self.max_pages
        # Bucket and width determine every offset in the shared input buffer.
        if (
            previous_batch is not None
            and self.storage.is_cuda
            and previous_batch.block_tables.shape == (rows, pages)
        ):
            if previous_tokens is None:
                raise ValueError("a resident batch requires previous GPU samples")
            patched = self._patch_rows(plan, previous_batch, previous_tokens)
            if patched is not None:
                return patched

        device, stages, greedy_words, size = self._layout(rows, pages)
        index = self._stage()
        cpu, ids, pos, slots, lengths, tables = stages[index]
        tables.fill(0 if self._events else -1)
        greedy = True
        for i, seq in enumerate(seqs):
            start = plan.context_lens[i] - 1
            page, offset = divmod(start, seq.block_size)
            if source_rows is None:
                ids[i] = seq.token_ids[start]
            elif remap:
                # Pack a fresh token as ~id so token 0 is distinct from
                # sample row 0. The entire input still uses one H2D copy.
                source = source_rows[i]
                ids[i] = ~seq.last_token if source == -1 else source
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
            # Skip the live int64 ID prefix when the GPU can copy it directly.
            begin = 2 * count if previous_tokens is not None and not remap else 0
            self._upload(index, self.storage, begin, words)
        if previous_tokens is not None:
            # Resolve row numbers before replay can overwrite the previous
            # graph's shared greedy output. Padding stays zero.
            dest = device.input_ids[:count]
            if not remap:
                dest.copy_(previous_tokens[:count])
            elif dest.is_cuda:
                from ..compute.decode_step import resolve_slots

                resolve_slots(dest, previous_tokens)
            else:
                dest.copy_(
                    torch.where(dest < 0, ~dest, previous_tokens[dest.clamp_min(0)])
                )
        return replace(device, sampling=sampling)
