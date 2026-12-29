from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True, slots=True)
class KVLayout:
    """Geometry shared by the memory budget and the actual K/V allocations."""

    num_layers: int
    num_key_value_heads: int
    head_dim: int

    def shape(self, num_blocks: int, block_size: int) -> tuple[int, ...]:
        return (
            self.num_layers,
            num_blocks,
            block_size,
            self.num_key_value_heads,
            self.head_dim,
        )

    def block_bytes(self, block_size: int, dtype: torch.dtype) -> int:
        return 2 * prod(self.shape(1, block_size)) * dtype.itemsize


@dataclass
class _Block:
    ref_count: int = 0
    hash: int = -1
    token_ids: tuple[int, ...] = ()

    def update(self, h: int, token_ids: tuple[int, ...]):
        self.hash = h
        self.token_ids = token_ids

    def clear_meta(self) -> None:
        self.hash = -1
        self.token_ids = ()


class BlockPool:
    def __init__(
        self,
        layout: KVLayout,
        *,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.on_evict: Callable[[int, BlockPool], bool] | None = None
        self.reset()

        shape = layout.shape(num_blocks, block_size)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    def reset(self) -> None:
        """Invalidate every mapping while retaining the physical KV storage."""
        self.blocks = [_Block() for _ in range(self.num_blocks)]
        self.free_ids = deque(range(self.num_blocks))
        self.used_ids: set[int] = set()
        # Only unreferenced pages participate in LRU. Expose a live, set-like
        # view so prefix indexes can still check residency in constant time.
        self._cached: OrderedDict[int, None] = OrderedDict()
        self.cached_ids = self._cached.keys()

    def _evict_cached(self, bid: int) -> bool:
        if bid not in self.cached_ids:
            return False
        if self.on_evict is not None and not self.on_evict(bid, self):
            return False
        self.discard_cached(bid)
        return True

    def discard_cached(self, bid: int):
        """Free a cached block after its index entry has been removed."""
        del self._cached[bid]
        evict_block = self.blocks[bid]
        evict_block.ref_count = 0
        evict_block.clear_meta()
        self.free_ids.append(bid)

    def allocate_fresh(self) -> int:
        if not self.free_ids:
            # Tail-first release normally puts a leaf first. Skip protected
            # ancestors without refreshing their LRU order.
            for bid in self.cached_ids:
                if self._evict_cached(bid):
                    break
            else:
                raise RuntimeError("KV block pool exhausted")

        bid = self.free_ids.popleft()
        cur_block = self.blocks[bid]
        cur_block.ref_count = 1
        self.used_ids.add(bid)

        return bid

    def acquire(self, bid: int) -> None:
        """Take a reference to a resident prefix page without clearing its KV."""
        if bid in self.cached_ids:
            del self._cached[bid]
            self.used_ids.add(bid)
        elif bid not in self.used_ids:
            raise RuntimeError(f"prefix hit on non-resident block {bid}")
        self.blocks[bid].ref_count += 1

    def release(self, bid: int, *, keep_cached: bool) -> None:
        block = self.blocks[bid]
        block.ref_count -= 1
        if block.ref_count > 0:
            return
        self.used_ids.remove(bid)
        # Cancellation can drop its own leaf, but must preserve the path
        # to any already cached descendant.
        if block.token_ids and (
            keep_cached or (self.on_evict is not None and not self.on_evict(bid, self))
        ):
            self._cached[bid] = None
            return
        block.clear_meta()
        self.free_ids.append(bid)
