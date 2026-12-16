from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..paged_attention import PagedStore


@dataclass
class ForwardContext:
    is_prefill: bool
    store: PagedStore
    block_tables: list[list[int]]
    slot_mapping: torch.Tensor
    query_lens: list[int]  # q 长度
    context_lens: list[int]  # kv 长度
    cached_lens: list[int] = field(default_factory=list)


_forward_ctx: ForwardContext | None = None


def set_forward_context(ctx: ForwardContext | None):
    global _forward_ctx
    _forward_ctx = ctx


def get_forward_context() -> ForwardContext | None:
    return _forward_ctx
