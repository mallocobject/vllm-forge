from __future__ import annotations

import torch
from torch import nn

from ..config import PrefixBackend
from ..paged_attention import PagedStore
from .pool import BlockPool
from .prefix import HashPrefixIndex, NoopPrefixIndex, RadixPrefixIndex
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
        self.store = PagedStore(self.pool)
        self.index = _make_index(prefix_backend)
        self.pool.on_evict = lambda bid: self.index.invalidate(bid, self.pool)
        self.last_num_cached_tokens = 0

    def _fit_prefix(self, seq: Sequence) -> list[int] | None:
        """An empty hit list is allocatable. None means insufficient capacity."""
        need = seq.num_blocks
        if need == 0:
            return None

        hit = self.index.match(seq, self.pool)
        # Matched blocks in use are shared. Cached hits already count as available.
        shared = sum(bid in self.pool.used_ids for bid in hit)
        if need - shared > len(self.pool.free_ids) + len(self.pool.cached_ids):
            return None
        return hit

    def can_allocate(self, seq: Sequence) -> bool:
        return self._fit_prefix(seq) is not None

    def allocate(self, seq: Sequence) -> None:
        if not self.try_allocate(seq):
            raise RuntimeError("not enough KV blocks for sequence")

    def try_allocate(self, seq: Sequence) -> bool:
        """Match the prefix once, reserving the sequence only if it fits."""
        hit = self._fit_prefix(seq)
        if hit is None:
            return False
        for bid in hit:
            if bid in self.pool.used_ids:
                self.pool.blocks[bid].ref_count += 1
            elif bid in self.pool.cached_ids:
                self.pool.reclaim_cached(bid)
            else:
                raise RuntimeError(f"prefix hit on non-resident block {bid}")
        seq.block_table[:] = hit
        self.ensure_blocks(seq)
        seq.num_cached_tokens = len(hit) * self.block_size
        self.last_num_cached_tokens = seq.num_cached_tokens
        if hit:
            self.index.pin_match(seq, len(hit))
        return True

    # decode 阶段，多出一个 token 时才申请新块
    def can_append(self, seq: Sequence) -> bool:
        need = seq.num_blocks - len(seq.block_table)
        return need <= len(self.pool.free_ids) + len(self.pool.cached_ids)

    def ensure_blocks(self, seq: Sequence) -> None:
        while len(seq.block_table) < seq.num_blocks:
            seq.block_table.append(self.pool.allocate_fresh())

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

    def finish(self, seq: Sequence) -> None:
        self.deallocate(seq, publish=True)
