import torch
import torch.nn.functional as F
from torch import nn

from ..context import ForwardContext, get_forward_context


@torch.library.custom_op("forge::paged_prefill", mutates_args=())
def _paged_prefill(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, scale: float
) -> torch.Tensor:
    # The page pool belongs to the runner, outside the compiled model. Resolve
    # the current batch at execution time, including its variable sequence lengths.
    return _run_attention(q, k, v, get_forward_context(), layer_id, scale)


@_paged_prefill.register_fake
def _(q, k, v, layer_id, scale):
    return q.new_empty(q.shape)


def _flash_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: ForwardContext, scale: float
) -> torch.Tensor:
    try:
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError(
            "CUDA inference requires Dao-AILab flash-attn 2 with a compatible PyTorch build"
        ) from exc

    if ctx.is_prefill:
        # The query span excludes the cached prefix. FlashAttention aligns
        # the causal mask to the bottom right for these unequal lengths.
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=ctx.cu_seqlens_q,
            cu_seqlens_k=ctx.cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            softmax_scale=scale,
            causal=True,
            block_table=ctx.block_tables,
        )
    # The scatter already wrote the new token. Lengths include it.
    return flash_attn_with_kvcache(
        q.unsqueeze(1),
        k,
        v,
        cache_seqlens=ctx.cache_seqlens,
        softmax_scale=scale,
        causal=True,
        block_table=ctx.block_tables,
    ).squeeze(1)


def _cpu_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: ForwardContext, scale: float
) -> torch.Tensor:
    """Small CPU reference: mask physical slots directly in a single SDPA."""
    pages, size = k.shape[:2]
    requests = torch.arange(len(ctx.cache_seqlens))
    if ctx.is_prefill:
        rows = requests.repeat_interleave(ctx.cu_seqlens_q.diff())
        q_pos = (
            ctx.cache_seqlens[rows] - ctx.cu_seqlens_q[rows + 1] + torch.arange(len(q))
        )
    else:
        rows = requests
        q_pos = ctx.cache_seqlens - 1

    # Invert each page table. The extra column absorbs padding (-1).
    logical = torch.full((len(requests), pages + 1), -1)
    logical[requests[:, None], ctx.block_tables] = torch.arange(
        ctx.block_tables.size(1)
    )
    k_pos = logical[rows, :pages, None] * size + torch.arange(size)
    k_pos = k_pos.flatten(1)
    mask = (k_pos >= 0) & (k_pos <= q_pos[:, None])
    return F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.flatten(0, 1).transpose(0, 1),
        v.flatten(0, 1).transpose(0, 1),
        attn_mask=mask,
        scale=scale,
        enable_gqa=q.size(1) != k.size(2),
    ).transpose(0, 1)


def _run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ctx: ForwardContext,
    layer_id: int,
    scale: float,
) -> torch.Tensor:
    if ctx.store is not None:
        k, v = ctx.store.write(layer_id, ctx.slot_mapping, k, v)
    attention = _flash_attention if q.is_cuda else _cpu_attention
    return attention(q, k, v, ctx, scale)


class Attention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scaling: float,
        num_key_value_heads: int,
        layer_id: int,
    ):
        super().__init__()
        if num_heads % num_key_value_heads != 0:
            raise ValueError("num_heads must be divisible by num_key_value_heads")
        self.layer_id = layer_id
        self.scaling = scaling

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        ctx = get_forward_context()
        if ctx is None:
            # Standalone model calls have dense [batch, time, heads, dim] inputs.
            return F.scaled_dot_product_attention(
                q.transpose(-3, -2),
                k.transpose(-3, -2),
                v.transpose(-3, -2),
                is_causal=True,
                scale=self.scaling,
                enable_gqa=q.size(-2) != k.size(-2),
            ).transpose(-3, -2)

        if q.is_cuda and ctx.is_prefill and torch.compiler.is_compiling():
            return _paged_prefill(q, k, v, self.layer_id, self.scaling)
        return _run_attention(q, k, v, ctx, self.layer_id, self.scaling)
