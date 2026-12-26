import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from src import Engine, EngineConfig
from src.compute import Qwen3ForCausalLM, Sampler
from src.compute.decode_graph import DecodeGraphs
from src.compute.memory import MemoryPlan, plan_memory
from src.data import BlockPool


def config():
    return SimpleNamespace(
        hidden_size=16,
        intermediate_size=24,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )


class MemoryBudgetTest(unittest.TestCase):
    def test_gqa_page_bytes(self):
        attn = SimpleNamespace(num_key_value_heads=8, head_dim=128)
        layers = [SimpleNamespace(self_attn=attn)] * 28
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        self.assertEqual(BlockPool.block_bytes(model, 256, torch.bfloat16), 28 << 20)
        self.assertEqual(BlockPool.block_bytes(model, 256, torch.float32), 56 << 20)

    def test_shared_gpu_and_insufficient_memory(self):
        args = {"total": 1000, "block_bytes": 32, "workspace": 100, "utilization": 0.8}
        plan = MemoryPlan.resolve(free=680, **args)
        self.assertEqual(plan.num_blocks, 11)
        self.assertEqual(plan.kv_bytes, 352)
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            MemoryPlan.resolve(free=331, **args)
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            MemoryPlan.resolve(free=331, requested=11, **args)

    def test_fixed_block_count_skips_probe(self):
        model = Qwen3ForCausalLM(config())
        with patch("torch.cuda.synchronize"), patch("torch.cuda.empty_cache"), patch(
            "torch.cuda.mem_get_info", return_value=(1 << 28, 1 << 30)
        ), patch("src.compute.memory._profile", side_effect=AssertionError):
            plan = plan_memory(
                model,
                device=torch.device("cuda"),
                dtype=torch.float16,
                block_size=256,
                max_seqs=4,
                max_tokens=32,
                enforce_eager=False,
                utilization=0.1,
                requested=6,
            )
        self.assertEqual(plan.num_blocks, 6)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_auto_probe_preserves_rng_and_reserves_workspace(self):
        cfg = config()
        cfg.hidden_size, cfg.intermediate_size = 128, 256
        model = Qwen3ForCausalLM(cfg).cuda().half().eval()
        rng = torch.cuda.get_rng_state()
        plan = plan_memory(
            model,
            device=torch.device("cuda:0"),
            dtype=torch.float16,
            block_size=256,
            max_seqs=3,
            max_tokens=32,
            enforce_eager=True,
            utilization=1.0,
            requested=0,
        )
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertGreaterEqual(plan.workspace_bytes, 128 << 20)
        self.assertLessEqual(plan.kv_bytes + plan.workspace_bytes, plan.free_bytes)
        self.assertLess(
            plan.free_bytes - plan.workspace_bytes - plan.kv_bytes, plan.block_bytes
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_zos_memory_probe_captures_both_modes(self):
        cfg = config()
        cfg.hidden_size, cfg.intermediate_size = 128, 256
        model = Qwen3ForCausalLM(cfg).cuda().half().eval()
        captured = set()
        close = DecodeGraphs.close

        def record_and_close(graphs):
            captured.update(graphs.graphs)
            close(graphs)

        with patch.object(DecodeGraphs, "close", record_and_close):
            plan_memory(
                model,
                device=torch.device("cuda:0"),
                dtype=torch.float16,
                block_size=256,
                max_seqs=3,
                max_tokens=32,
                enforce_eager=False,
                utilization=1.0,
                requested=0,
                zos=True,
            )
        self.assertEqual(
            captured,
            {(size, 1, advance) for size in (1, 2, 4) for advance in (False, True)},
        )

    @patch("src.control.config.AutoConfig.from_pretrained")
    def test_settings(self, load_config):
        self.assertEqual(EngineConfig("model").num_kv_blocks, 0)
        for kwargs in (
            {"num_kv_blocks": -1},
            {"max_decode_seqs": 0},
            {"max_decode_seqs": 9},
            {"max_decode_seqs": True},
            {"gpu_memory_utilization": 0},
            {"gpu_memory_utilization": 1.01},
        ):
            with self.assertRaises(ValueError):
                EngineConfig("model", **kwargs)


class CheckpointTest(unittest.TestCase):
    def test_sharded_checkpoint_preserves_dtype_and_tied_parameters(self):
        source = Qwen3ForCausalLM(config())
        weights = dict(source.named_parameters())
        prefix = "model.layers.0.mlp."
        gate, up = weights.pop(prefix + "gate_up_proj.weight").chunk(2, 0)
        weights[prefix + "up_proj.weight"] = up.contiguous()
        with tempfile.TemporaryDirectory() as path:
            save_file(weights, str(Path(path) / "01.safetensors"))
            save_file(
                {prefix + "gate_proj.weight": gate.contiguous()},
                str(Path(path) / "02.safetensors"),
            )
            rng = torch.random.get_rng_state()
            model = Qwen3ForCausalLM.from_pretrained(
                config(), path, device=torch.device("cpu"), dtype=torch.bfloat16
            )
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertFalse(model.training)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            self.assertEqual(model.model.rotary_emb.cos_sin_cache.dtype, torch.float32)
            for name, w in model.named_parameters():
                self.assertFalse(w.requires_grad)
                torch.testing.assert_close(
                    w, source.get_parameter(name).bfloat16(), rtol=0, atol=0
                )
            save_file({}, str(Path(path) / "02.safetensors"))
            with self.assertRaisesRegex(ValueError, "gate_up_proj"):
                Qwen3ForCausalLM.from_pretrained(
                    config(), path, device=torch.device("cpu"), dtype=torch.float16
                )


class ResourceTest(unittest.TestCase):
    def make_engine(self):
        # Use the CPU execution path with a small real model and pool.
        engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(
            num_kv_blocks=8,
            block_size=4,
            prefix_backend="radix",
            max_num_seqs=3,
            max_num_batched_tokens=4,
            enforce_eager=True,
        )
        engine.device = torch.device("cpu")
        engine.dtype = torch.float32
        engine._closed = False
        engine.context_len = 32
        engine.block_size = 4
        engine.eos_token_id = -1
        engine.tokenizer = SimpleNamespace(decode=str)
        engine.model = Qwen3ForCausalLM(config())
        engine.sampler = Sampler()
        engine._init_kv()
        return engine

    def test_reset_reuses_storage_and_close_is_idempotent(self):
        with self.make_engine() as engine:
            k = weakref.ref(engine.kv.pool.k)
            runner = engine.model_runner
            engine.add_request([1, 2, 3, 4])
            engine.step()
            self.assertTrue(engine.kv.pool.used_ids)
            engine.reset_kv("hash")
            self.assertIs(engine.model_runner, runner)
            self.assertIs(engine.kv.pool.k, k())
            self.assertEqual(len(engine.kv.pool.free_ids), 8)
            self.assertTrue(engine.scheduler.is_finished)
            self.assertEqual(engine.config.prefix_backend, "hash")
            self.assertEqual(engine.kv.prefix_backend, "hash")
            self.assertEqual(engine.last_num_cached_tokens, 0)
        self.assertIsNone(k())
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.step()

    def test_interrupted_generation_releases_only_its_own_request(self):
        with self.make_engine() as engine:
            other = engine.add_request([3, 4])
            stream = engine.generate([2, 1, 3], max_new_tokens=4)
            next(stream)
            stream.close()
            self.assertEqual(list(engine.scheduler.decode_batch), [other])
            self.assertEqual(engine.kv.pool.used_ids, set(other.block_table))
            engine.reset_kv()
            with self.assertRaisesRegex(ValueError, "empty prompt"):
                engine.generate_batch([[3], []])
            self.assertTrue(engine.scheduler.is_finished)
