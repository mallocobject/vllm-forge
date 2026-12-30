"""GPU capacity reported to the router and the client during startup."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryPlan:
    total_bytes: int
    free_bytes: int
    block_bytes: int
    workspace_bytes: int
    num_blocks: int

    @property
    def kv_bytes(self) -> int:
        return self.num_blocks * self.block_bytes

    @classmethod
    def resolve(
        cls,
        *,
        total: int,
        free: int,
        block_bytes: int,
        workspace: int,
        utilization: float,
        requested: int = 0,
    ):
        # mem_get_info already excludes weights, CUDA libraries and other processes.
        budget = int(total * utilization) - (total - free) - workspace
        blocks = requested or budget // block_bytes
        if blocks < 1 or blocks * block_bytes > free:
            raise RuntimeError(
                f"Insufficient GPU memory for KV cache: free={free >> 20} MiB, "
                f"workspace={workspace >> 20} MiB, block={block_bytes >> 20} MiB, "
                f"requested={requested or 'auto'}, utilization={utilization:.2f}"
            )
        return cls(total, free, block_bytes, workspace, blocks)
