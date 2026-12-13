import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    def forward(self, gate: torch.Tensor, up: torch.Tensor):
        return F.silu(gate) * up
