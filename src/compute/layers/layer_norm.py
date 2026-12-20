import torch
from torch import nn

from . import ops


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if ops.use_fused(x) and self.weight.dtype == x.dtype:
            if residual is None:
                return ops.rmsnorm(x, self.weight, self.eps)
            if (
                x.is_contiguous()
                and residual.is_contiguous()
                and residual.dtype == x.dtype
            ):
                ops.fused_add_rmsnorm(x, residual, self.weight, self.eps)
                return x, residual

        if residual is not None:
            residual = (x + residual).to(x.dtype)
            x = residual

        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        normalized = (x_f32 * rms).to(x.dtype)
        out = (normalized * self.weight).to(x.dtype)

        return (out, residual) if residual is not None else out
