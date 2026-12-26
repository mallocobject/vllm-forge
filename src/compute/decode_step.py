"""Advance live Decode rows within their current KV pages."""

import triton
import triton.language as tl


@triton.jit
def _resolve_slots(ids, samples, count, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < count
    source = tl.load(ids + i, valid, other=-1)
    existing = source >= 0
    token = tl.load(samples + tl.maximum(source, 0), valid & existing, other=0)
    tl.store(ids + i, tl.where(existing, token, ~source), valid)


def resolve_slots(ids, samples):
    """Merge previous GPU samples and fresh FIFO tokens before graph replay."""
    rows = ids.numel()
    _resolve_slots[(triton.cdiv(rows, 128),)](ids, samples, rows, 128, num_warps=1)


@triton.jit
def _advance(samples, ids, positions, lengths, slots, count, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # Graph replay uses the whole bucket. The number of live rows can
    # change between uses of the same graph, so read it from the slots.
    slot = tl.load(slots + i, i < count, other=-1)
    mask = slot >= 0
    token = tl.load(samples + i, mask, other=0)
    pos = tl.load(positions + i, mask, other=0)
    tl.store(ids + i, token, mask)
    tl.store(positions + i, pos + 1, mask)
    tl.store(lengths + i, pos + 2, mask)
    tl.store(slots + i, slot + 1, mask)


def advance_decode(batch, samples):
    rows = samples.numel()
    _advance[(triton.cdiv(rows, 128),)](
        samples,
        batch.input_ids,
        batch.positions,
        batch.cache_seqlens,
        batch.slot_mapping,
        rows,
        128,
        num_warps=1,
    )
