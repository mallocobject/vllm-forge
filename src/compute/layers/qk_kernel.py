"""Fused per-head RMSNorm and NeoX RoPE for packed Qwen3 projections."""

import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope(
    Q,
    K,
    WQ,
    WK,
    POS,
    CACHE,
    OUT_Q,
    OUT_K,
    tokens,
    q_stride,
    k_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    # Each row owns a complete head, including both halves of every rotary pair.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = row // (Q_HEADS + K_HEADS)
    head = row % (Q_HEADS + K_HEADS)
    is_q = head < Q_HEADS
    kh = head - Q_HEADS
    src = tl.where(
        is_q, Q + token * q_stride + head * DIM, K + token * k_stride + kh * DIM
    )
    dst = tl.where(
        is_q,
        OUT_Q + (token * Q_HEADS + head) * DIM,
        OUT_K + (token * K_HEADS + kh) * DIM,
    )
    weight = tl.where(is_q, WQ, WK)
    # Reduce each head in its original channel order before pairing RoPE halves.
    channel = tl.arange(0, 2 * HALF_BLOCK)
    valid = (token[:, None] < tokens) & (channel[None, :] < DIM)
    values = tl.load(src[:, None] + channel[None, :], valid, other=0).to(tl.float32)
    gamma = tl.load(weight[:, None] + channel[None, :], valid, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, axis=1) / DIM + EPS)
    norm = (values * inv[:, None] * gamma).to(Q.dtype.element_ty).to(tl.float32)
    col = tl.arange(0, HALF_BLOCK)
    mask = (token[:, None] < tokens) & (col[None, :] < DIM // 2)
    if DIM == 2 * HALF_BLOCK:
        halves = tl.reshape(norm, (ROWS, 2, HALF_BLOCK))
        x, y = tl.split(tl.permute(halves, (0, 2, 1)))
    else:
        indices = tl.broadcast_to(col[None, :], (ROWS, HALF_BLOCK))
        x = tl.gather(norm, indices, axis=1)
        y = tl.gather(norm, indices + DIM // 2, axis=1)
    pos = tl.load(POS + token, token < tokens, other=0)
    angles = CACHE + pos[:, None] * DIM + col[None, :]
    cos = tl.load(angles, mask, other=0)
    sin = tl.load(angles + DIM // 2, mask, other=0)
    out = dst[:, None] + col[None, :]
    tl.store(out, tl.fma(x, cos, -y * sin), mask)
    tl.store(out + DIM // 2, tl.fma(y, cos, x * sin), mask)


def launch_qk_norm_rope(q, k, wq, wk, positions, cache, eps):
    tokens, q_heads, dim = q.shape
    k_heads = k.size(1)
    qo, ko = q.new_empty(q.shape), k.new_empty(k.shape)
    rows = 4
    grid = (triton.cdiv(tokens * (q_heads + k_heads), rows),)
    _qk_norm_rope[grid](
        q,
        k,
        wq,
        wk,
        positions,
        cache,
        qo,
        ko,
        tokens,
        q.stride(0),
        k.stride(0),
        q_heads,
        k_heads,
        dim,
        eps,
        rows,
        triton.next_power_of_2(dim // 2),
        num_warps=4,
    )
    return qo, ko
