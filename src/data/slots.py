from __future__ import annotations


def slots_for_range(
    block_table: list[int],
    begin: int,
    end: int,
    block_size: int,
) -> list[int]:
    """Map logical positions in [begin, end) to physical KV slots."""
    if end < begin:
        raise ValueError("invalid range")
    return [
        block_table[pos // block_size] * block_size + pos % block_size
        for pos in range(begin, end)
    ]
