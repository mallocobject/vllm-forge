from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..block_pool import BlockPool
    from ..sequence import Sequence


class NoopPrefixIndex:
    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        return []

    def publish(
        self, seq: Sequence, num_full_blocks: int, pool: BlockPool, *, start: int = 0
    ) -> list[int] | None:
        """Return already indexed physical pages overlapping the new suffix."""
        return None

    def can_cache(self, block_id: int, pool: BlockPool) -> bool:
        return False

    def invalidate(self, block_id: int, pool: BlockPool) -> bool:
        """Remove the mapping, or return False if other pages depend on it."""
        return True
