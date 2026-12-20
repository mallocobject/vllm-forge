"""Opaque inference kernels. Keep CUDA imports out of CPU and fake execution."""

import torch


def use_fused(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)


@torch.library.custom_op("forge::rmsnorm", mutates_args=())
def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    from flashinfer.norm import rmsnorm as norm

    # Keep the token stride of Q/K views from the packed QKV projection.
    if x.ndim == 3:
        return norm(x, weight, eps)
    return norm(x.reshape(-1, x.size(-1)), weight, eps).view_as(x)


@rmsnorm.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape)


@torch.library.custom_op("forge::fused_add_rmsnorm", mutates_args=("x", "residual"))
def fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    from flashinfer.norm import fused_add_rmsnorm as add_norm

    # Both views must alias the caller's buffers.
    add_norm(x.view(-1, x.size(-1)), residual.view(-1, x.size(-1)), weight, eps)


@fused_add_rmsnorm.register_fake
def _(x, residual, weight, eps):
    return None


@torch.library.custom_op("forge::silu_and_mul", mutates_args=())
def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    from flashinfer.activation import silu_and_mul as activate

    return activate(x)


@silu_and_mul.register_fake
def _(x):
    return x.new_empty((*x.shape[:-1], x.size(-1) // 2))


@torch.library.custom_op("forge::rotary_embedding", mutates_args=())
def rotary_embedding(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer.rope import apply_rope_with_cos_sin_cache

    n = positions.numel()
    qo, ko = apply_rope_with_cos_sin_cache(
        positions.flatten().contiguous(),
        q.reshape(n, -1).contiguous(),
        k.reshape(n, -1).contiguous(),
        head_size,
        cache,
        is_neox=True,
    )
    return qo.view_as(q), ko.view_as(k)


@rotary_embedding.register_fake
def _(q, k, positions, cache, head_size):
    return q.new_empty(q.shape), k.new_empty(k.shape)


@torch.library.custom_op("forge::qk_norm_rope", mutates_args=())
def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .qk_kernel import launch_qk_norm_rope

    with torch.cuda.device(q.device):
        return launch_qk_norm_rope(
            q, k, q_weight, k_weight, positions.contiguous(), cache, eps
        )


@qk_norm_rope.register_fake
def _(q, k, q_weight, k_weight, positions, cache, eps):
    return q.new_empty(q.shape), k.new_empty(k.shape)
