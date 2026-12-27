from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .kv_store import PagedStore


@dataclass
class ForwardContext:
    is_prefill: bool
    # Startup Prefill runs on the packed K/V projections before allocating KV.
    store: PagedStore | None
    block_tables: torch.Tensor | None
    slot_mapping: torch.Tensor | None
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


@contextmanager
def forward_context(ctx: ForwardContext) -> Iterator[ForwardContext]:
    previous = get_forward_context()
    set_forward_context(ctx)
    try:
        yield ctx
    finally:
        set_forward_context(previous)
