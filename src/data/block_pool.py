from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class _Block:
    ref_count: int = 0
    hash: int = -1
    token_ids: list[int] = field(default_factory=list)

    def update(self, h: int, token_ids: list[int]):
        self.hash = h
        self.token_ids = token_ids.copy()

    def clear_meta(self) -> None:
        self.hash = -1
        self.token_ids.clear()


class BlockPool:
    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_key_value_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.on_evict: Callable[[int, BlockPool], None] | None = None
        self.reset()

        shape = (num_layers, num_blocks, block_size, num_key_value_heads, head_dim)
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

    @staticmethod
    def block_bytes(model: nn.Module, block_size: int, dtype: torch.dtype) -> int:
        layers = model.model.layers
        attn = layers[0].self_attn
        return (
            2
            * len(layers)
            * block_size
            * attn.num_key_value_heads
            * attn.head_dim
            * dtype.itemsize
        )

    @classmethod
    def allocate(
        cls,
        model: nn.Module,
        *,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> BlockPool:
        layer0 = model.model.layers[0].self_attn
        return cls(
            num_layers=len(model.model.layers),
            num_blocks=num_blocks,
            block_size=block_size,
            num_key_value_heads=layer0.num_key_value_heads,
            head_dim=layer0.head_dim,
            device=device,
            dtype=dtype,
        )

    def _evict_cached(self, bid: int):
        if self.on_evict is not None:
            self.on_evict(bid, self)
        self.discard_cached(bid)

    def discard_cached(self, bid: int):
        """Free a cached block after its index entry has been removed."""
        del self._cached[bid]
        evict_block = self.blocks[bid]
        evict_block.ref_count = 0
        evict_block.clear_meta()
        self.free_ids.append(bid)

    def allocate_fresh(self) -> int:
        if not self.free_ids:
            if not self.cached_ids:
                raise RuntimeError("KV block pool exhausted")
            bid = next(iter(self.cached_ids))
            self._evict_cached(bid)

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
        if keep_cached and block.hash != -1:
            self._cached[bid] = None
            return
        if block.hash != -1 and self.on_evict is not None:
            self.on_evict(bid, self)
        block.clear_meta()
        self.free_ids.append(bid)
