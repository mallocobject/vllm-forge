import torch
import torch.nn.functional as F
from torch import nn

from ..kv.context import ForwardContext, get_forward_context


def _sdpa_supports_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_GQA = _sdpa_supports_gqa()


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

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.layer_id = layer_id
        self.num_kv_groups = num_heads // num_key_value_heads
        self.scaling = scaling

    def _expand_gqa(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_kv_groups <= 1:
            return k, v
        b, hkv, s, d = k.shape
        k = (
            k.unsqueeze(2)
            .expand(b, hkv, self.num_kv_groups, s, d)
            .reshape(b, self.num_heads, s, d)
        )
        v = (
            v.unsqueeze(2)
            .expand(b, hkv, self.num_kv_groups, s, d)
            .reshape(b, self.num_heads, s, d)
        )
        return k, v

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_causal: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs: dict = {"scale": self.scaling}
        if attn_mask is not None:
            kwargs["attn_mask"] = attn_mask
        else:
            kwargs["is_causal"] = is_causal
        if k.shape[1] != q.shape[1]:
            if _SDPA_HAS_GQA:
                kwargs["enable_gqa"] = True
            else:
                k, v = self._expand_gqa(k, v)
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        ctx = get_forward_context()
        if ctx is not None:
            ctx.store.write(self.layer_id, ctx.slot_mapping, k, v)

        q = q.transpose(1, 2)
        if ctx is not None and not ctx.is_prefill:
            out = self._decode(q, ctx)
        elif ctx is not None and ctx.cached_lens and ctx.cached_lens[0]:
            out = self._prefill_cached(q, ctx)
        else:
            out = self._sdpa(q, k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return out.transpose(1, 2).contiguous()

    def _gather(self, ctx: ForwardContext, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = ctx.store.gather(self.layer_id, ctx.block_tables[i], ctx.context_lens[i])
        return k.unsqueeze(0).transpose(1, 2), v.unsqueeze(0).transpose(1, 2)

    def _prefill_cached(self, q: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        cached = ctx.cached_lens[0]
        ctx_len = ctx.context_lens[0]
        q_len = ctx.query_lens[0]

        k_c, v_c = self._gather(ctx, 0)
        device, dtype = q.device, q.dtype
        q_pos = torch.arange(q_len, device=device).unsqueeze(1) + cached
        kv_pos = torch.arange(ctx_len, device=device).unsqueeze(0)
        attn_mask = torch.zeros(q_len, ctx_len, device=device, dtype=dtype)
        attn_mask.masked_fill_(kv_pos > q_pos, torch.finfo(dtype).min)
        return self._sdpa(q, k_c, v_c, is_causal=False, attn_mask=attn_mask)

    def _decode(self, q: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        outs = []
        for b in range(q.shape[0]):
            k_c, v_c = self._gather(ctx, b)
            outs.append(self._sdpa(q[b : b + 1], k_c, v_c, is_causal=False))
        return torch.cat(outs, dim=0)
