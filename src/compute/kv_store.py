from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..data import BlockPool


class PagedStore:
    def __init__(self, pool: BlockPool):
        self.pool = pool
        # Pool resets only change metadata, so these views stay valid across requests.
        self.layers = tuple(zip(pool.k.unbind(0), pool.v.unbind(0), strict=True))

    def write(
        self,
        layer_id: int,
        slot_mapping: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write packed [tokens, kv_heads, head_dim] and return this layer's pages."""
        key, value = self.layers[layer_id]
        if k.shape != v.shape or k.shape != (slot_mapping.numel(), *key.shape[2:]):
            raise ValueError("K/V shape must match slots and KV cache head layout")
        if k.is_cuda:
            from .kv_kernel import write_kv

            if not slot_mapping.is_contiguous() or any(
                x.stride(-1) != 1 or x.stride(-2) != x.size(-1) for x in (k, v)
            ):
                raise ValueError("KV heads and slot mapping must be contiguous")
            write_kv(k, v, key, value, slot_mapping)
        else:
            valid = slot_mapping >= 0
            slots = slot_mapping[valid]
            key.flatten(0, 1).index_copy_(0, slots, k[valid])
            value.flatten(0, 1).index_copy_(0, slots, v[valid])
        return key, value
