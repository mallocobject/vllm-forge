"""Advance Decode inputs and patch resident KV page tables in place."""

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
    """Resolve each entry in place as samples[row] or a fresh token encoded as ~id."""
    rows = ids.numel()
    _resolve_slots[(triton.cdiv(rows, 128),)](ids, samples, rows, 128, num_warps=1)


@triton.jit
def _advance(
    samples,
    ids,
    positions,
    lengths,
    slots,
    tables,
    updates,
    count,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots + i, i < count, other=-1)
    live = slot >= 0
    token = tl.load(samples + i, live, other=0)
    pos = tl.load(positions + i, live, other=0) + 1
    # The scheduler stages page IDs only on boundaries. Other rows never
    # read the update buffer, including padding during graph capture.
    cross = live & (pos % BLOCK == 0)
    bid = tl.load(updates + i, cross, other=0)
    tl.store(tables + i * WIDTH + pos // BLOCK, bid, cross)
    tl.store(ids + i, token, live)
    tl.store(positions + i, pos, live)
    tl.store(lengths + i, pos + 1, live)
    tl.store(slots + i, tl.where(cross, bid.to(tl.int64) * BLOCK, slot + 1), live)


def advance_decode(batch, samples, updates, block_size):
    rows, pages = batch.block_tables.shape
    _advance[(triton.cdiv(rows, 128),)](
        samples,
        batch.input_ids,
        batch.positions,
        batch.cache_seqlens,
        batch.slot_mapping,
        batch.block_tables,
        updates,
        rows,
        pages,
        block_size,
        128,
        num_warps=1,
    )


@triton.jit
def _patch_rows(
    samples,
    packet,
    ids,
    positions,
    lengths,
    slots,
    tables,
    temps,
    mins,
    tops,
    ks,
    order,
    count,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    MIXED: tl.constexpr,
    GROUPED: tl.constexpr,
):
    row = tl.program_id(0)
    table = tables + row * WIDTH
    if row >= count:
        tl.store(ids + row, 0)
        tl.store(positions + row, 0)
        tl.store(lengths + row, 1)
        tl.store(slots + row, -1)
        tl.store(table, 0)
        return

    if GROUPED:
        tl.store(order + row, tl.load(packet + ROWS + row))
    tag = tl.load(packet + row)
    if tag > 0:
        # Moved rows are reconstructed from the CPU's page list. Reading a
        # previous GPU row here would race its replacement or padding writer.
        record = packet + tag
        src = tl.load(record)
        token = tl.load(samples + tl.maximum(src, 0), src >= 0, other=0)
        token = tl.where(src < 0, ~src, token)
        pos = tl.load(record + 1).to(tl.int64)
        if MIXED:
            tl.store(temps + row, tl.load(record + 2).to(tl.float32, bitcast=True))
            tl.store(mins + row, tl.load(record + 3).to(tl.float32, bitcast=True))
            tl.store(tops + row, tl.load(record + 4).to(tl.float32, bitcast=True))
            tl.store(ks + row, tl.load(record + 5))
        pages = record + (6 if MIXED else 2)
        col = tl.arange(0, TILE)
        last = pos // BLOCK
        bids = tl.load(pages + col, col <= last, other=0)
        tl.store(table + col, bids, col <= last)
        slot = tl.load(pages + last).to(tl.int64) * BLOCK + pos % BLOCK
    else:
        token = tl.load(samples + row)
        pos = tl.load(positions + row) + 1
        slot = tl.load(slots + row) + 1
        if tag < 0:
            tl.store(table + pos // BLOCK, ~tag)
            slot = (~tag).to(tl.int64) * BLOCK
    tl.store(ids + row, token)
    tl.store(positions + row, pos)
    tl.store(lengths + row, pos + 1)
    tl.store(slots + row, slot)


def patch_decode(batch, samples, updates, count, block_size):
    rows, width = batch.block_tables.shape
    groups = batch.sampling.groups
    _patch_rows[(rows,)](
        samples,
        updates,
        batch.input_ids,
        batch.positions,
        batch.cache_seqlens,
        batch.slot_mapping,
        batch.block_tables,
        batch.temperatures,
        batch.min_ps,
        batch.top_ps,
        batch.top_ks,
        batch.sampling.order,
        count,
        rows,
        width,
        block_size,
        triton.next_power_of_2(width),
        bool(groups),
        len(groups) > 1,
        num_warps=1,
    )
