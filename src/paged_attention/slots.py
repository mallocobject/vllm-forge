from __future__ import annotations

import torch


def slots_tensor(
    block_table: list[int],
    begin: int,
    end: int,
    block_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Map logical positions in [begin, end) to physical KV slots."""
    if end < begin:
        raise ValueError("invalid range")
    slots = [
        block_table[pos // block_size] * block_size + pos % block_size
        for pos in range(begin, end)
    ]

    return torch.tensor(slots, device=device, dtype=torch.long)
