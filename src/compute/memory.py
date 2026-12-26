"""Size the persistent KV pool after loading weights and measuring runtime overhead."""

from dataclasses import dataclass
from math import ceil

import torch
from torch import nn

from ..data import BlockPool, ScheduledBatch, Sequence
from .decode_graph import DECODE_BUCKETS
from .model_runner import ModelRunner
from .sampler import Sampler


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


def _probe_sequence(length: int, block_size: int, *, greedy: bool = False) -> Sequence:
    # Identical, read-only histories share the probe pages. No page is written
    # by multiple rows and none of the synthetic inputs enter the real index.
    seq = Sequence(
        [0] * length,
        block_size=block_size,
        block_table=list(range(ceil(length / block_size))),
        num_scheduled_tokens=length,
        temperature=0.0 if greedy else 1.0,
        top_p=None if greedy else 0.95,
    )
    seq.num_prefix_tokens = length
    return seq


def _probe_decode(runner: ModelRunner, rows: int, block_size: int, zos: bool) -> None:
    # Capture large buckets first so smaller graphs can reuse the pool.
    for size in reversed(DECODE_BUCKETS):
        if size > runner.decode_graphs.max_rows:
            continue
        n = min(rows, size)
        seqs = [_probe_sequence(1, block_size, greedy=zos) for _ in range(n)]
        plan = ScheduledBatch(seqs, n)
        if not zos:
            runner.run(plan)
            continue

        # Both graphs share read-only pages and the same greedy output buffer.
        first = runner.submit(plan)
        ahead = ScheduledBatch(seqs, n, source_rows=list(range(n)))
        ahead.advance_inputs = True
        runner.submit(ahead, first).result()


@torch.inference_mode()
def _profile(
    model, device, dtype, block_size, max_seqs, max_tokens, enforce_eager, zos
):
    rows = min(max_seqs, max_tokens)
    tokens = min(max_tokens, rows * model.model.rotary_emb.cos_sin_cache.size(0))
    length, extra = divmod(tokens, rows)
    pages = ceil(ceil(tokens / rows) / block_size)
    pool = BlockPool.allocate(
        model, num_blocks=pages, block_size=block_size, device=device, dtype=dtype
    )
    runner = ModelRunner(
        model,
        pool,
        Sampler(),
        device=device,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=max_tokens,
        enforce_eager=enforce_eager,
    )
    try:
        if not enforce_eager:
            _probe_decode(runner, rows, block_size, zos)
        batch = [_probe_sequence(length + (i < extra), block_size) for i in range(rows)]
        runner.run(ScheduledBatch(batch, 0))
        torch.cuda.synchronize(device)
        # Keep the allocator's cached activation and graph workspaces in the
        # measurement but exclude the temporary K/V tensors.
        return torch.cuda.memory_reserved(device) - 2 * pool.k.nbytes
    finally:
        runner.close()


def plan_memory(
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    block_size: int,
    max_seqs: int,
    max_tokens: int,
    enforce_eager: bool,
    utilization: float,
    requested: int,
    zos: bool = False,
) -> MemoryPlan:
    block_bytes = BlockPool.block_bytes(model, block_size, dtype)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    workspace = 0
    if not requested:
        if int(total * utilization) - (total - free) < block_bytes:
            raise RuntimeError(
                "GPU memory utilization budget exhausted after loading weights"
            )
        baseline = torch.cuda.memory_reserved(device)
        try:
            with torch.random.fork_rng(devices=[device]):
                reserved = _profile(
                    model,
                    device,
                    dtype,
                    block_size,
                    max_seqs,
                    max_tokens,
                    enforce_eager,
                    zos,
                )
            workspace = max(0, reserved - baseline)
        finally:
            torch.cuda.empty_cache()
        # Re-read free memory after loading lazy CUDA libraries and releasing
        # probe allocations. Leave slack for allocator rounding and page tables.
        free, total = torch.cuda.mem_get_info(device)
        workspace += 128 << 20
    return MemoryPlan.resolve(
        total=total,
        free=free,
        block_bytes=block_bytes,
        workspace=workspace,
        utilization=utilization,
        requested=requested,
    )
