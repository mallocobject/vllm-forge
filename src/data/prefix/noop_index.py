from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..block_pool import BlockPool
    from ..sequence import Sequence


class NoopPrefixIndex:
    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        return []

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool):
        return

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        return False

    def invalidate(self, block_id: int, pool: BlockPool):
        return

    def pin_match(self, seq: Sequence, num_blocks: int):
        return

    def release_seq(self, seq_id: int):
        return
