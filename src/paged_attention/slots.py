from __future__ import annotations

import torch


# logic pos -> physical pos
# physical space is alse coutinuous
def slots_tensor(
    block_table: list[int],
    begin: int,
    end: int,
    block_size: int,
    *,
    device: torch.device,
):
    if end < begin:
        raise ValueError("invalid range")
    slots = [
        block_table[pos // block_size] * block_size + pos % block_size
        for pos in range(begin, end)
    ]

    return torch.tensor(slots, device=device, dtype=torch.long)
