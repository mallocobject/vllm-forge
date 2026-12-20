import unittest
from itertools import product
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from src.compute.layers import RMSNorm, RotaryEmbedding, SwiGLU, ops
from src.compute.models import Qwen3ForCausalLM


class ProjectionTest(unittest.TestCase):
    def test_hf_shards_load_in_any_order(self):
        config = SimpleNamespace(
            hidden_size=16,
            intermediate_size=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            vocab_size=32,
            max_position_embeddings=32,
            rms_norm_eps=1e-6,
            attention_bias=True,
        )
        model = Qwen3ForCausalLM(config)
        weights = dict(model.named_parameters())
        gate, up = torch.randn(2, 24, 16)
        q, k, v = torch.randn(32, 16).split((16, 8, 8))
        prefix = "model.layers.0."
        del weights[prefix + "mlp.gate_up_proj.weight"]
        del weights[prefix + "self_attn.qkv_proj.weight"]
        bias = weights.pop(prefix + "self_attn.qkv_proj.bias")
        bq, bk, bv = torch.randn_like(bias).split((16, 8, 8))
        weights.update(
            {
                prefix + "mlp.up_proj.weight": up,
                prefix + "self_attn.v_proj.weight": v,
                prefix + "mlp.gate_proj.weight": gate,
                prefix + "self_attn.q_proj.weight": q,
                prefix + "self_attn.k_proj.weight": k,
                prefix + "self_attn.k_proj.bias": bk,
                prefix + "self_attn.q_proj.bias": bq,
                prefix + "self_attn.v_proj.bias": bv,
            }
        )
        model.load_weights(weights.items())
        layer = model.model.layers[0]
        torch.testing.assert_close(
            layer.self_attn.qkv_proj.weight, torch.cat((q, k, v))
        )
        torch.testing.assert_close(
            layer.self_attn.qkv_proj.bias, torch.cat((bq, bk, bv))
        )
        x = torch.randn(2, 5, 16)
        expected = layer.mlp.down_proj(F.silu(F.linear(x, gate)) * F.linear(x, up))
        torch.testing.assert_close(layer.mlp(x), expected)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FusedLayerTest(unittest.TestCase):
    @torch.inference_mode()
    def test_norm_residual_and_silu(self):
        for dtype in (torch.float16, torch.bfloat16):
            norm = RMSNorm(1024).to("cuda", dtype)
            norm.weight.uniform_(0.5, 1.5)
            x, residual = torch.randn(2, 7, 1024, device="cuda", dtype=dtype)

            def reference(t):
                return F.rms_norm(t.float(), (1024,), norm.weight.float(), norm.eps).to(
                    dtype
                )

            torch.testing.assert_close(norm(x), reference(x))
            summed = x.float() + residual.float()
            out, skip = norm(x, residual)
            self.assertIs(out, x)
            self.assertIs(skip, residual)
            torch.testing.assert_close(skip, summed.to(dtype))
            torch.testing.assert_close(out, reference(summed))
            gate, up = out.float().chunk(2, -1)
            torch.testing.assert_close(SwiGLU()(out), (F.silu(gate) * up).to(dtype))

    @torch.inference_mode()
    def test_qk_norm_and_rope_match_fp32(self):
        for dtype, dim in product((torch.float16, torch.bfloat16), (64, 96, 128)):
            rope = RotaryEmbedding(dim, dim, 1024, 1000000).to("cuda", dtype)
            self.assertEqual(rope.cos_sin_cache.dtype, torch.float32)
            q_norm = RMSNorm(dim).to("cuda", dtype)
            k_norm = RMSNorm(dim).to("cuda", dtype)
            q_norm.weight.uniform_(0.5, 1.5)
            k_norm.weight.uniform_(0.5, 1.5)
            for n in (1, 7, 129):
                # Q and K share the projection's token stride with V.
                qkv = torch.randn(n, 12, dim, dtype=dtype, device="cuda")
                q, k, _ = qkv.split((6, 3, 3), 1)
                original = qkv.clone()
                pos = (torch.arange(n, device="cuda") * 191) % 1024
                separate = rope(pos, q_norm(q), k_norm(k))
                fused = ops.qk_norm_rope(
                    q,
                    k,
                    q_norm.weight,
                    k_norm.weight,
                    pos,
                    rope.cos_sin_cache,
                    q_norm.eps,
                )

                def ref_norm(t, w):
                    return F.rms_norm(t.float(), (dim,), w.float(), 1e-6).to(dtype)

                qn, kn = ref_norm(q, q_norm.weight), ref_norm(k, k_norm.weight)
                reference = rope(pos, qn.float(), kn.float())
                tol = 2 * torch.finfo(dtype).eps
                for result in (separate, fused):
                    for y, z in zip(result, reference):
                        self.assertTrue(y.is_contiguous())
                        torch.testing.assert_close(y, z.to(dtype), rtol=tol, atol=tol)
                self.assertTrue(torch.equal(original, qkv))

    @torch.inference_mode()
    def test_compile_fullgraph(self):
        norm = RMSNorm(1024).cuda().half()
        rope = RotaryEmbedding(128, 128, 256, 10000).cuda().half()
        act = SwiGLU()
        q_norm = RMSNorm(128).cuda().half()
        k_norm = RMSNorm(128).cuda().half()

        def forward(x, y, qkv, pos):
            z = norm(x)
            x, y = norm(x, y)
            q, k, _ = qkv.split((4, 2, 2), 1)
            return (
                z,
                x,
                y,
                act(x),
                ops.qk_norm_rope(
                    q,
                    k,
                    q_norm.weight,
                    k_norm.weight,
                    pos,
                    rope.cos_sin_cache,
                    q_norm.eps,
                ),
            )

        compiled = torch.compile(
            forward, backend="aot_eager", fullgraph=True, dynamic=True
        )
        for n in (3, 9):
            x, y = torch.randn(2, n, 1024, dtype=torch.float16, device="cuda")
            qkv = torch.randn(n, 8, 128, dtype=x.dtype, device="cuda")
            pos = torch.arange(n, device="cuda")
            expected = forward(x.clone(), y.clone(), qkv, pos)
            actual = compiled(x, y, qkv, pos)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
