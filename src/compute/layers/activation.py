import torch
import torch.nn.functional as F
from torch import nn

from . import ops


class SwiGLU(nn.Module):
    def forward(self, gate_up: torch.Tensor):
        if ops.use_fused(gate_up):
            return ops.silu_and_mul(gate_up.contiguous())
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up
