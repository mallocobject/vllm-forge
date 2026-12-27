from __future__ import annotations

from functools import lru_cache
from struct import Struct

from xxhash import xxh64_intdigest


@lru_cache(maxsize=16)
def _token_struct(size: int) -> Struct:
    return Struct(f"<{size}i")


def compute_block_hash(token_ids: list[int], prefix: int = -1) -> int:
    """Hash one complete block, including the parent key for the flat index."""
    data = _token_struct(len(token_ids)).pack(*token_ids)
    if prefix != -1:
        data = prefix.to_bytes(8, "little") + data
    return xxh64_intdigest(data)
