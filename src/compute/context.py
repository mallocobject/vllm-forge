from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .kv_store import PagedStore


@dataclass
class ForwardContext:
    is_prefill: bool
    store: PagedStore
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_k: torch.Tensor | None
    cache_seqlens: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


_forward_ctx: ForwardContext | None = None


def set_forward_context(ctx: ForwardContext | None):
    global _forward_ctx
    _forward_ctx = ctx


def get_forward_context() -> ForwardContext | None:
    return _forward_ctx
