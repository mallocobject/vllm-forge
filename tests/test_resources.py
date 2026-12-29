import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from src import Engine, EngineConfig, SamplingParams
from src.compute import ModelRunner, Qwen3ForCausalLM, Sampler
from src.compute.context import get_forward_context
from src.compute.kv_store import PagedStore
from src.compute.memory import MemoryPlan, plan_memory
from src.data import BlockPool, KVLayout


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
        layout = KVLayout(num_layers=28, num_key_value_heads=8, head_dim=128)
        self.assertEqual(layout.block_bytes(256, torch.bfloat16), 28 << 20)
        self.assertEqual(layout.block_bytes(256, torch.float32), 56 << 20)

    def test_shared_gpu_and_insufficient_memory(self):
        args = {"total": 1000, "block_bytes": 32, "workspace": 100, "utilization": 0.8}
        plan = MemoryPlan.resolve(free=680, **args)
        self.assertEqual(plan.num_blocks, 11)
        self.assertEqual(plan.kv_bytes, 352)
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            MemoryPlan.resolve(free=331, **args)
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            MemoryPlan.resolve(free=331, requested=11, **args)

    def test_fixed_block_count_still_warms_up(self):
        model = Qwen3ForCausalLM(config())
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(1 << 28, 1 << 30)),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated"),
            patch("torch.random.fork_rng"),
            patch("src.compute.memory.warmup_model") as warmup,
        ):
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
                prefill_model=model,
            )
        warmup.assert_called_once_with(model, model, torch.device("cuda"), 4, 32)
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
            prefill_model=model,
        )
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertGreaterEqual(plan.workspace_bytes, 128 << 20)
        self.assertLessEqual(plan.kv_bytes + plan.workspace_bytes, plan.free_bytes)
        self.assertLess(
            plan.free_bytes - plan.workspace_bytes - plan.kv_bytes, plan.block_bytes
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_startup_captures_on_final_pool_before_first_request(self):
        cfg = config()
        cfg.max_position_embeddings = 257
        cfg.hidden_size, cfg.intermediate_size = 128, 256
        model = Qwen3ForCausalLM(cfg).cuda().half().eval()
        with patch("src.control.config.AutoConfig.from_pretrained", return_value=cfg):
            settings = EngineConfig(
                "model",
                dtype="float16",
                max_num_seqs=4,
                max_num_batched_tokens=3,
                max_decode_seqs=3,
                adaptive_prefill=False,
                context_len=256,
                num_kv_blocks=6,
            )
        tokenizer = SimpleNamespace(eos_token_id=-1, pad_token="")
        with (
            patch(
                "src.control.engine.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch.object(Qwen3ForCausalLM, "from_pretrained", return_value=model),
            patch("src.data.kv_manager.BlockPool", wraps=BlockPool) as allocate,
            patch("src.control.engine.ModelRunner", wraps=ModelRunner) as runner,
            Engine(settings) as engine,
        ):
            allocate.assert_called_once()
            runner.assert_called_once()
            self.assertTrue(engine.zos)
            self.assertFalse(engine.scheduler.adaptive_prefill)
            self.assertIsNone(get_forward_context())
            self.assertFalse(engine.kv.pool.used_ids)
            self.assertFalse(engine.kv.pool.k.count_nonzero().item())
            self.assertFalse(engine.kv.pool.v.count_nonzero().item())
            graphs = engine.model_runner.decode_graphs
            self.assertEqual(
                list(graphs.graphs),
                [
                    (size, pages, advance)
                    for size in (4, 2, 1)
                    for pages in (2, 1)
                    for advance in (False, True)
                ],
            )
            with patch.object(graphs, "capture", side_effect=AssertionError):
                seq = engine.add_request(
                    [1, 2, 3], SamplingParams(max_tokens=5, ignore_eos=True)
                )
                engine.step()  # Prefill
                self.assertIsNone(engine.scheduler.pending)
                engine.step()  # First Decode queues the next one.
                self.assertIsNotNone(engine.scheduler.pending)
                while not engine.scheduler.is_finished:
                    engine.step()
                self.assertEqual(seq.num_completion_tokens, 5)
        self.assertFalse(graphs.graphs)

    @patch("src.control.config.AutoConfig.from_pretrained")
    def test_settings(self, load_config):
        defaults = EngineConfig("model")
        self.assertEqual(defaults.num_kv_blocks, 0)
        self.assertEqual(defaults.max_num_seqs, 32)
        self.assertTrue(defaults.zos)
        self.assertTrue(defaults.adaptive_prefill)
        self.assertFalse(EngineConfig("model", adaptive_prefill=False).adaptive_prefill)
        with self.assertRaisesRegex(TypeError, "adaptive_prefill"):
            EngineConfig("model", adaptive_prefill="false")
        self.assertFalse(EngineConfig("model", zos=False).zos)
        for limit in (1, 2, 32, 64, 128):
            self.assertEqual(
                EngineConfig("model", max_num_seqs=limit).max_num_seqs, limit
            )
        for limit in (0, -2, 3, 48, True, 4.0):
            with self.assertRaisesRegex(ValueError, "max_num_seqs"):
                EngineConfig("model", max_num_seqs=limit)
        for kwargs in (
            {"num_kv_blocks": -1},
            {"num_kv_blocks": True},
            {"num_kv_blocks": 1.5},
            {"host_kv_blocks": -1},
            {"host_kv_blocks": True},
            {"host_cache_dir": "/tmp"},
            {"disk_kv_blocks": 4, "disk_cache_dir": "/tmp"},
            {"host_kv_blocks": 2, "disk_kv_blocks": 1},
            {"host_kv_blocks": 2, "disk_cache_dir": "/tmp"},
            {"host_kv_blocks": 2, "disk_kv_blocks": -1},
            {"host_kv_blocks": 2, "host_cache_dir": ""},
            {"max_decode_seqs": 0},
            {"max_decode_seqs": 33},
            {"max_decode_seqs": True},
            {"gpu_memory_utilization": 0},
            {"gpu_memory_utilization": 1.01},
        ):
            with self.assertRaises(ValueError):
                EngineConfig("model", **kwargs)


class CheckpointTest(unittest.TestCase):
    def test_cache_identity_accepts_relative_and_symlinked_model_paths(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"qwen3"}')
            alias = Path(root) / "alias"
            alias.symlink_to(model, target_is_directory=True)
            layout = KVLayout(2, 2, 64)
            expected = EngineConfig(str(model)).cache_id(layout, "float16")
            for path in (os.path.relpath(model), str(alias)):
                with self.subTest(path=path):
                    config = EngineConfig(path)
                    self.assertEqual(config.cache_id(layout, "float16"), expected)
                    self.assertEqual(config.hf_config.name_or_path, path)

    @patch("src.control.config.AutoConfig.from_pretrained")
    def test_cache_identity_tracks_model_revision_layout_and_namespace(self, load):
        load.return_value.to_dict.return_value = {"rope_theta": 10000}
        with tempfile.TemporaryDirectory() as path:
            shard = Path(path) / "model.safetensors"
            shard.write_bytes(b"checkpoint")
            cfg = EngineConfig(path, host_kv_blocks=2)
            layout = KVLayout(2, 2, 64)
            key = cfg.cache_id(layout, "float16")
            self.assertEqual(EngineConfig(path).cache_id(layout, "float16"), key)
            self.assertNotEqual(cfg.cache_id(layout, "bfloat16"), key)
            self.assertNotEqual(cfg.cache_id(KVLayout(1, 2, 64), "float16"), key)
            cfg.cache_namespace = "private"
            self.assertNotEqual(cfg.cache_id(layout, "float16"), key)
            cfg.cache_namespace = ""
            shard.write_bytes(b"updated weights")
            self.assertNotEqual(cfg.cache_id(layout, "float16"), key)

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
    def test_prompt_and_generation_limits_leave_caller_inputs_intact(self):
        with self.make_engine() as engine:
            engine.context_len = 3
            engine.model_runner.max_model_len = 4
            prompt = [0, 1, 2, 3]
            sampling = SamplingParams(max_tokens=8)
            seq = engine.add_request(prompt, sampling)
            self.assertEqual(seq.token_ids, [1, 2, 3])
            self.assertEqual(seq.max_tokens, 2)
            self.assertEqual(prompt, [0, 1, 2, 3])
            self.assertEqual(sampling.max_tokens, 8)

    def test_batch_rejects_length_mismatch_before_admission(self):
        with (
            self.make_engine() as engine,
            patch.object(engine, "add_request", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "sampling_params length"),
        ):
            engine.generate_batch([[1], [2]], [SamplingParams()])

    def test_close_releases_cache_and_runner_after_scheduler_error(self):
        engine = self.make_engine()
        runner = engine.model_runner
        with (
            patch.object(engine.scheduler, "clear", side_effect=RuntimeError("clear")),
            patch.object(engine, "host_cache") as host,
            patch.object(runner, "close", wraps=runner.close) as close,
        ):
            with self.assertRaisesRegex(RuntimeError, "clear"):
                engine.close()
            engine.close()
            host.close.assert_called_once_with()
            close.assert_called_once_with()
            self.assertIsNone(engine.kv)

    def test_zero_token_requests_finish_at_admission_without_forward(self):
        with self.make_engine() as engine:
            zero = SamplingParams(max_tokens=0)
            with patch.object(engine.model_runner, "run", side_effect=AssertionError):
                seq = engine.add_request([1], zero)
                self.assertTrue(seq.is_finished)
                self.assertEqual(seq.num_completion_tokens, 0)
                self.assertEqual(engine.step(), ([], 0))
                self.assertEqual(list(engine.generate([2], max_new_tokens=0)), [])
                self.assertEqual(engine.generate_batch([[3], [4]], zero), ["", ""])
                self.assertFalse(engine.kv.pool.used_ids)

            output = engine.generate_batch(
                [[1], [2], [3]], [zero, SamplingParams(max_tokens=1), zero]
            )
            self.assertEqual(output[0], "")
            self.assertTrue(output[1])
            self.assertEqual(output[2], "")
            self.assertTrue(engine.scheduler.is_finished)

    def test_writes_reuse_each_layers_pool_views(self):
        pool = BlockPool(
            KVLayout(num_layers=2, num_key_value_heads=1, head_dim=2),
            num_blocks=2,
            block_size=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        store = PagedStore(pool)
        slots = torch.tensor([5])
        for layer in range(pool.k.size(0)):
            data = torch.full((1, 1, 2), float(layer + 1))
            key, value = store.write(layer, slots, data, -data)
            again = store.write(layer, slots, data, -data)
            self.assertIs(key, again[0])
            self.assertIs(value, again[1])
            self.assertEqual(key.data_ptr(), pool.k[layer].data_ptr())
            self.assertEqual(value.data_ptr(), pool.v[layer].data_ptr())
            torch.testing.assert_close(pool.k[layer, 1, 1], data[0])
            torch.testing.assert_close(pool.v[layer, 1, 1], -data[0])

    def make_engine(self):
        # Use the CPU execution path with a small real model and pool.
        engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(
            num_kv_blocks=8,
            block_size=4,
            prefix_backend="radix",
            max_num_seqs=3,
            max_decode_seqs=None,
            max_num_batched_tokens=4,
            adaptive_prefill=True,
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
            key, value = map(weakref.ref, runner.store.layers[0])
            engine.add_request([1, 2, 3, 4])
            engine.step()
            self.assertTrue(engine.kv.pool.used_ids)
            engine.reset_kv("hash")
            self.assertIs(engine.model_runner, runner)
            self.assertIs(engine.kv.pool.k, k())
            self.assertIs(runner.store.layers[0][0], key())
            self.assertIs(runner.store.layers[0][1], value())
            self.assertEqual(len(engine.kv.pool.free_ids), 8)
            self.assertTrue(engine.scheduler.is_finished)
            self.assertEqual(engine.config.prefix_backend, "hash")
            self.assertEqual(engine.kv.prefix_backend, "hash")
            self.assertEqual(engine.last_num_cached_tokens, 0)
        self.assertIsNone(k())
        self.assertIsNone(key())
        self.assertIsNone(value())
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.step()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.flush_cache()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.prefetch_prefix([1, 2, 3])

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
