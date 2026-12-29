import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from src.compute.context import ForwardContext, get_forward_context, set_forward_context
from src.compute.kv_store import PagedStore
from src.compute.layers import Attention
from src.data import BatchBuilder, BlockPool, KVLayout, ScheduledBatch, Sequence


def make_store(dtype):
    return PagedStore(
        BlockPool(
            KVLayout(num_layers=1, num_key_value_heads=2, head_dim=128),
            num_blocks=7,
            block_size=256,
            device=torch.device("cuda"),
            dtype=dtype,
        )
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PagedAttentionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_triton_strided_kv_skips_read_only_slot(self):
        store = make_store(torch.bfloat16)
        packed = torch.randn(5, 8, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(5, 2, 128, device="cuda", dtype=packed.dtype)
        v = packed[:, 6:]
        self.assertNotEqual(k.stride(0), v.stride(0))
        slots = torch.tensor([513, 255, -1, 256, 7], device="cuda")
        key, value = store.write(0, slots, k, v)
        for cache, source in [(key, k), (value, v)]:
            expected = torch.zeros_like(cache.flatten(0, 1))
            expected[slots[slots >= 0]] = source[slots >= 0]
            self.assertTrue(torch.equal(cache.flatten(0, 1), expected))

    @torch.inference_mode()
    def test_paged_gqa_matches_dense_sdpa(self):
        import flash_attn

        for dtype in (torch.float16, torch.bfloat16):
            for decodes, queries in [
                (3, [1, 1, 1]),
                (1, [1, 5, 263]),
                (0, [1, 1, 1]),
                (0, [17, 258, 519]),
            ]:
                with self.subTest(dtype=dtype, decodes=decodes, queries=queries):
                    store = make_store(dtype)
                    store.pool.k.normal_()
                    store.pool.v.normal_()
                    seqs = [
                        Sequence(
                            list(range(end)),
                            block_size=256,
                            block_table=table,
                            num_cached_tokens=end - count,
                            num_scheduled_tokens=count,
                        )
                        for end, table, count in zip(
                            [17, 258, 519],
                            [[3], [6, 1], [5, 2, 0]],
                            queries,
                            strict=True,
                        )
                    ]
                    plan = ScheduledBatch(seqs, decodes)
                    batch = BatchBuilder(
                        max_seqs=3,
                        max_tokens=plan.num_tokens,
                        max_pages=7,
                        device=torch.device("cuda"),
                    ).build(plan)
                    ctx = ForwardContext(
                        is_prefill=decodes != len(seqs),
                        store=store,
                        block_tables=batch.block_tables,
                        slot_mapping=batch.slot_mapping,
                        cu_seqlens_q=batch.cu_seqlens_q,
                        cu_seqlens_k=batch.cu_seqlens_k,
                        cache_seqlens=batch.cache_seqlens,
                        max_seqlen_q=max(queries),
                        max_seqlen_k=max(plan.context_lens),
                    )
                    packed = torch.randn(
                        plan.num_tokens, 8, 128, device="cuda", dtype=dtype
                    )
                    q, k, v = packed.split([4, 2, 2], 1)
                    layer = Attention(4, 128, 2, 0)
                    name = (
                        "flash_attn_varlen_func"
                        if ctx.is_prefill
                        else "flash_attn_with_kvcache"
                    )
                    previous = get_forward_context()
                    set_forward_context(ctx)
                    try:
                        with patch.object(
                            flash_attn, name, wraps=getattr(flash_attn, name)
                        ) as op:
                            result = layer(q, k, v)
                            self.assertEqual(op.call_count, 1)
                    finally:
                        set_forward_context(previous)
                    self.assertIsNotNone(batch.block_tables)
                    self.assertIsNotNone(op.call_args.kwargs["block_table"])
                    key_cache, value_cache = store.layers[0]
                    self.assertIs(op.call_args.args[1], key_cache)
                    self.assertIs(op.call_args.args[2], value_cache)
                    expected = []
                    for qi, seq in zip(q.split(queries), seqs, strict=True):
                        key, value = [
                            x[0, seq.block_table].flatten(0, 1)[: len(seq)].float()
                            for x in (store.pool.k, store.pool.v)
                        ]
                        mask = torch.ones(
                            len(qi), len(seq), device="cuda", dtype=torch.bool
                        )
                        mask = mask.tril(seq.num_cached_tokens)
                        ref = F.scaled_dot_product_attention(
                            qi.float().transpose(0, 1),
                            key.transpose(0, 1),
                            value.transpose(0, 1),
                            attn_mask=mask,
                            enable_gqa=True,
                        )
                        expected.append(ref.transpose(0, 1))
                    tol = 0.015 if dtype == torch.bfloat16 else 0.002
                    torch.testing.assert_close(
                        result.float(), torch.cat(expected), atol=tol, rtol=tol
                    )
