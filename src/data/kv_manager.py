from __future__ import annotations

import torch
from torch import nn

from .block_pool import BlockPool
from .prefix import HashPrefixIndex, NoopPrefixIndex, PrefixBackend, RadixPrefixIndex
from .sequence import Sequence


def _make_index(backend: PrefixBackend):
    if backend == "hash":
        return HashPrefixIndex()
    if backend == "radix":
        return RadixPrefixIndex()
    return NoopPrefixIndex()


class KVManager:
    def __init__(
        self,
        model: nn.Module,
        *,
        num_blocks: int,
        block_size: int,
        prefix_backend: PrefixBackend,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.block_size = block_size
        self.prefix_backend = prefix_backend
        self.pool = BlockPool.allocate(
            model,
            num_blocks=num_blocks,
            block_size=self.block_size,
            device=device,
            dtype=dtype,
        )
        self.index = _make_index(prefix_backend)
        self.pool.on_evict = self.index.invalidate
        self.last_num_cached_tokens = 0

    def reset(self, prefix_backend: PrefixBackend) -> None:
        self.prefix_backend = prefix_backend
        self.index = _make_index(prefix_backend)
        self.pool.reset()
        self.pool.on_evict = self.index.invalidate
        self.last_num_cached_tokens = 0

    @property
    def available_blocks(self) -> int:
        return len(self.pool.free_ids) + len(self.pool.cached_ids)

    def _pages(self, end: int) -> int:
        return (end + self.block_size - 1) // self.block_size

    def _fit_prefix(
        self, seq: Sequence, token_budget: int | None
    ) -> tuple[list[int], int] | None:
        if token_budget is None:
            token_budget = seq.num_tokens
        if seq.block_table:
            raise ValueError("use reserve for an existing block table")
        if (
            token_budget <= 0
            or not seq.num_tokens
            or seq.num_blocks > self.pool.num_blocks
        ):
            return None

        hit = self.index.match(seq, self.pool)
        end = min(seq.num_tokens, len(hit) * self.block_size + token_budget)
        pages = self._pages(end)
        # Cached hits consume available pages. Only live hits are already paid for.
        shared = sum(bid in self.pool.used_ids for bid in hit)
        if pages - shared > self.available_blocks:
            return None
        return hit, pages

    def can_allocate(self, seq: Sequence, token_budget: int | None = None) -> bool:
        return self._fit_prefix(seq, token_budget) is not None

    def allocate(self, seq: Sequence, token_budget: int | None = None) -> None:
        if not self.try_allocate(seq, token_budget):
            raise RuntimeError("not enough KV blocks for sequence")

    def try_allocate(self, seq: Sequence, token_budget: int | None = None) -> bool:
        """Match once and claim only the prefix and the first scheduled chunk."""
        plan = self._fit_prefix(seq, token_budget)
        if plan is None:
            return False
        hit, pages = plan
        # Reclaim every hit before fresh allocations can evict cached blocks.
        for bid in hit:
            if bid in self.pool.used_ids:
                self.pool.blocks[bid].ref_count += 1
            elif bid in self.pool.cached_ids:
                self.pool.reclaim_cached(bid)
            else:
                raise RuntimeError(f"prefix hit on non-resident block {bid}")
        seq.block_table[:] = hit
        self._grow(seq, pages - len(hit))
        seq.num_cached_tokens = len(hit) * self.block_size
        seq.num_prefix_tokens = seq.num_cached_tokens
        self.last_num_cached_tokens = seq.num_cached_tokens
        if hit:
            self.index.pin_match(seq, len(hit))
        return True

    def _grow(self, seq: Sequence, count: int) -> None:
        for _ in range(count):
            seq.block_table.append(self.pool.allocate_fresh())

    def reserve(self, seqs: list[Sequence], ends: list[int]) -> bool:
        """Reserve through exclusive token ends, or leave all tables unchanged."""
        needed = [
            max(0, self._pages(end) - len(seq.block_table))
            for seq, end in zip(seqs, ends, strict=True)
        ]
        if sum(needed) > self.available_blocks:
            return False
        for seq, count in zip(seqs, needed):
            self._grow(seq, count)
        return True

    def sync_prefix(self, seq: Sequence) -> int:
        n_full = min(
            seq.num_full_blocks,
            seq.num_cached_tokens // self.block_size,
            len(seq.block_table),
        )
        if n_full > 0:
            self.index.publish(seq, n_full, self.pool)
        return n_full

    def deallocate(self, seq: Sequence, *, publish: bool = True):
        n_full = self.sync_prefix(seq) if publish else 0
        self.index.release_seq(seq.seq_id)
        for i, bid in enumerate(seq.block_table):
            keep = i < n_full and self.index.can_cache(bid, self.pool)
            if not keep and self.pool.blocks[bid].ref_count == 1:
                self.index.invalidate(bid, self.pool)
            self.pool.release_to_cached_or_free(bid, keep_cached=keep)
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        seq.num_prefix_tokens = 0

    def finish(self, seq: Sequence) -> None:
        self.deallocate(seq, publish=True)
