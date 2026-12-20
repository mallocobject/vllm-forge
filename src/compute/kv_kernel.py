import torch
import triton
import triton.language as tl


@triton.jit
def _write_kv(
    K,
    V,
    K_CACHE,
    V_CACHE,
    SLOTS,
    stride_k,
    stride_v,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(SLOTS + token).to(tl.int64)
    if slot < 0:
        return

    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    # K and V may have different token pitches after RoPE and the QKV split.
    k = tl.load(K + token * stride_k + col, mask=valid, other=0)
    v = tl.load(V + token * stride_v + col, mask=valid, other=0)
    dest = slot * WIDTH + col
    tl.store(K_CACHE + dest, k, mask=valid)
    tl.store(V_CACHE + dest, v, mask=valid)


def write_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    width = k.shape[1] * k.shape[2]
    with torch.cuda.device(k.device):
        _write_kv[(k.shape[0],)](
            k,
            v,
            k_cache,
            v_cache,
            slots,
            k.stride(0),
            v.stride(0),
            width,
            triton.next_power_of_2(width),
        )
