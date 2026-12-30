"""Request and capacity records are usable independently of tensor storage."""

from typing import TYPE_CHECKING

from .memory_plan import MemoryPlan
from .prefix import PREFIX_BACKENDS, PrefixBackend
from .sampling_params import SamplingParams
from .sequence import RoutePlan, Sequence, SequenceStatus

if TYPE_CHECKING:
    from .batch import Batch, BatchBuilder, PendingBatch, ScheduledBatch
    from .block_pool import BlockPool, KVLayout
    from .kv_manager import KVManager

__all__ = [
    "PREFIX_BACKENDS",
    "Batch",
    "BatchBuilder",
    "BlockPool",
    "KVLayout",
    "KVManager",
    "MemoryPlan",
    "PendingBatch",
    "PrefixBackend",
    "RoutePlan",
    "SamplingParams",
    "ScheduledBatch",
    "Sequence",
    "SequenceStatus",
]


def __getattr__(name: str):
    # The CPU router only exchanges records. Keep torch and the KV pool
    # out of that import path, including when unpickling a worker's plan.
    if name in ("Batch", "BatchBuilder", "PendingBatch", "ScheduledBatch"):
        from . import batch

        return getattr(batch, name)
    if name in ("BlockPool", "KVLayout"):
        from . import block_pool

        return getattr(block_pool, name)
    if name == "KVManager":
        from .kv_manager import KVManager

        return KVManager
    raise AttributeError(name)
