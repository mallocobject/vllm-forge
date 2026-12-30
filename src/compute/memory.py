"""Size the persistent KV pool after loading weights and measuring runtime overhead."""

import torch
from torch import nn

from ..data import MemoryPlan
from ..data.batch import SamplingPlan
from .context import ForwardContext, forward_context
from .sampler import Sampler


@torch.inference_mode()
def warmup_model(
    model: nn.Module,
    prefill_model: nn.Module,
    device: torch.device,
    max_seqs: int,
    max_tokens: int,
) -> None:
    """Run one packed Prefill and Top-p sampling before KV storage exists."""
    rows = min(max_seqs, max_tokens)
    tokens = min(max_tokens, rows * model.max_model_len)
    length, extra = divmod(tokens, rows)
    lengths = torch.full((rows,), length, dtype=torch.int32, device=device)
    lengths[:extra] += 1
    offsets = torch.zeros(rows + 1, dtype=torch.int32, device=device)
    torch.cumsum(lengths, dim=0, out=offsets[1:])
    ids = torch.zeros(tokens, dtype=torch.long, device=device)
    positions = torch.arange(tokens, device=device) - torch.repeat_interleave(
        offsets[:-1], lengths, output_size=tokens
    )
    longest = length + int(extra > 0)
    ctx = ForwardContext(
        is_prefill=True,
        store=None,
        block_tables=None,
        slot_mapping=None,
        cu_seqlens_q=offsets,
        cu_seqlens_k=offsets,
        cache_seqlens=lengths,
        max_seqlen_q=longest,
        max_seqlen_k=longest,
    )
    with forward_context(ctx):
        hidden = prefill_model(ids, positions)
    logits = model.compute_logits(hidden.index_select(0, offsets[1:] - 1))
    sampling = SamplingPlan()
    for row in range(rows):
        sampling.add(row, 1.0, 0, 0.95, 0.0)
    Sampler()(
        logits,
        temperatures=torch.ones(rows, device=device),
        top_ps=torch.full((rows,), 0.95, device=device),
        plan=sampling,
    )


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
    prefill_model: nn.Module,
) -> MemoryPlan:
    block_bytes = model.kv_layout.block_bytes(block_size, dtype)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    if not requested and int(total * utilization) - (total - free) < block_bytes:
        raise RuntimeError(
            "GPU memory utilization budget exhausted after loading weights"
        )

    torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.random.fork_rng(devices=[device]):
            warmup_model(model, prefill_model, device, max_seqs, max_tokens)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    finally:
        torch.cuda.empty_cache()

    # Persistent allocations are already reflected in the new free-memory reading.
    free, total = torch.cuda.mem_get_info(device)
    workspace = 0
    if not requested:
        workspace = max(0, peak - torch.cuda.memory_allocated(device))
        if not enforce_eager:
            # All captured graphs share the same output tensors.
            workspace += max_seqs * (model.lm_head.weight.size(0) * dtype.itemsize + 8)
        workspace += 128 << 20
    return MemoryPlan.resolve(
        total=total,
        free=free,
        block_bytes=block_bytes,
        workspace=workspace,
        utilization=utilization,
        requested=requested,
    )
