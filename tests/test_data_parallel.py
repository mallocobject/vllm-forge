import multiprocessing as mp
import os
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path

import torch

from src import DataParallelEngine, EngineConfig, SamplingParams
from src.control.dp.engine import Generation
from src.data import RoutePlan
from src.router import CostModel, ProfileKey, Workload


class RouterClientTest(unittest.TestCase):
    def setUp(self):
        engine = DataParallelEngine.__new__(DataParallelEngine)
        engine._lock = threading.Lock()
        engine._closed = False
        receiver, sender = mp.Pipe(duplex=False)
        self.addCleanup(receiver.close)
        self.addCleanup(sender.close)
        engine._conn = receiver
        engine._pending = {1: Generation(engine, False), 2: Generation(engine, True)}
        self.engine = engine
        self.sender = sender

    def assert_callers_failed(self, error, message):
        futures = list(self.engine._pending.values())
        self.sender.close()
        self.engine._receive()
        for future in futures:
            with self.assertRaisesRegex(error, message):
                future.result(timeout=1)
            with self.assertRaisesRegex(error, message):
                future._accepted.result(timeout=1)
        with self.assertRaisesRegex(error, message):
            self.engine._check_open()

    def test_router_eof_wakes_all_pending_callers(self):
        self.assert_callers_failed(RuntimeError, "DP router exited")

    def test_worker_failure_propagates_to_pending_callers(self):
        self.sender.send(("error", "GPU 0 worker failed"))
        self.assert_callers_failed(RuntimeError, "GPU 0 worker failed")

    def test_incomplete_result_wakes_its_own_caller_and_other_pending_callers(self):
        self.sender.send(("result", 2, [3]))
        self.assert_callers_failed(ValueError, "not enough values")

    def test_result_without_route_cannot_leave_submit_waiting(self):
        self.sender.send(("result", 2, [3], 0, 0, 0, None, None))
        self.assert_callers_failed(RuntimeError, "before its route")


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two GPUs")
class DataParallelTest(unittest.TestCase):
    def test_two_gpus_share_kv_and_keep_independent_schedulers(self):
        from safetensors.torch import save_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast, Qwen3Config

        from src.compute import Qwen3ForCausalLM

        # A real, self-contained checkpoint. Spawned processes do not inherit mocks.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hf = Qwen3Config(
            hidden_size=128,
            intermediate_size=256,
            head_dim=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            vocab_size=128,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        hf.save_pretrained(root)
        vocab = {str(i): i for i in range(hf.vocab_size)}
        tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="0"))
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="0", eos_token="1"
        ).save_pretrained(root)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(173)
            model = Qwen3ForCausalLM(hf)
        save_file(dict(model.named_parameters()), str(root / "model.safetensors"))
        config = EngineConfig(
            str(root),
            num_kv_blocks=8,
            host_kv_blocks=2,
            max_num_seqs=2,
            max_num_batched_tokens=512,
            dtype="float16",
            enforce_eager=True,
        )
        ids = [2, 3, 4, 5] * 128 + [6]
        sp = SamplingParams(max_tokens=4, ignore_eos=True)
        # Observe the recompute baseline and actual host restore separately.
        table = root / "profile.json"
        key = ProfileKey(
            config.cache_id(model.kv_layout, "torch.float16"),
            torch.cuda.get_device_name(1),
            str(torch.__version__),
            config.block_size,
            config.max_num_batched_tokens,
            config.enforce_eager,
            config.adaptive_prefill,
            config.prefix_backend,
        )
        CostModel(
            key, {Workload(513, 0, 0, 0): [7.5], Workload(513, 0, 2, 0): [3]}
        ).save(table)
        with DataParallelEngine(config, cost_profile=table) as engine:
            pids = {os.getpid(), engine._router.pid, *(w.pid for w in engine._workers)}
            self.assertEqual(len(pids), 4)
            self.assertEqual(engine.tokenizer.eos_token_id, 1)
            self.assertEqual(engine.tokenizer.encode("6"), [6])
            path = Path(engine.config.host_cache_dir)
            self.assertIsNone(config.host_cache_dir)
            with self.assertRaises(ValueError):
                engine.submit([hf.vocab_size])
            with self.assertRaisesRegex(ValueError, "sampling_params length"):
                engine.generate_batch([ids, ids], [sp])
            first = engine.submit(ids, sp, rank=1)
            # A client callback may itself need a synchronous router reply.
            queried = Future()
            first.add_done_callback(
                lambda _: queried.set_result(engine.routing_stats())
            )
            tokens = first.result(timeout=120)
            self.assertEqual(queried.result(timeout=10)[1]["l1_pages"], 2)
            self.assertEqual(first.route.cost.service_ms, 7.5)
            self.assertGreater(first.prefill_ms, 0)
            self.assertEqual((first.num_prefix_tokens, first.num_host_tokens), (0, 0))
            stats = engine.flush_cache()
            self.assertEqual(stats[1]["host_writes"], 2)
            self.assertEqual(stats[0]["host_ready"], 2)
            # Host readiness does not reduce the score of the idle peer.
            local = engine.submit(ids, sp)
            self.assertEqual((local.rank, local.route.local_tokens), (1, 512))
            self.assertIsNone(local.route.cost)
            self.assertEqual(local.result(timeout=120), tokens)
            self.assertEqual(local.num_host_tokens, 0)
            # Two consecutive wins by a busy owner trigger a hotspot redirect.
            busy = engine.submit(
                [8], SamplingParams(max_tokens=900, ignore_eos=True), rank=1
            )
            win = engine.submit(ids, sp)
            self.assertEqual(win.rank, 1)
            second = engine.submit(ids, sp)
            self.assertEqual((second.rank, second.route.prefill_tokens), (0, 513))
            self.assertTrue(second.route.hotspot)
            self.assertEqual(win.result(timeout=120), tokens)
            self.assertEqual(second.result(timeout=120), tokens)
            busy.cancel()
            engine.flush_cache()
            stats = engine.routing_stats()
            self.assertEqual(stats[0]["hotspot_redirects"], 1)
            for gpu in stats:
                self.assertEqual(gpu["batch_size"], 0)
                self.assertEqual(gpu["active_decodes"], 0)
                self.assertEqual(gpu["queued_prefill_tokens"], 0)
                self.assertEqual(gpu["l1_pages"], 2)
            self.assertEqual(
                (second.num_prefix_tokens, second.num_host_tokens), (512, 512)
            )
            again = engine.submit(ids, sp, rank=0)
            self.assertEqual(again.result(timeout=120), tokens)
            self.assertEqual((again.num_prefix_tokens, again.num_host_tokens), (512, 0))
            self.assertEqual(
                engine.generate_batch([ids, [9]], [sp, SamplingParams(max_tokens=0)]),
                [engine.tokenizer.decode(tokens), ""],
            )
            encoded = engine.submit([6], sp).result(timeout=120)
            self.assertEqual(engine.submit("6", sp).result(timeout=120), encoded)
            text = engine.generate_batch(["6"], SamplingParams(max_tokens=10))[0]
            self.assertEqual("".join(engine.generate("6", max_new_tokens=10)), text)
            pending = engine.submit(
                [5], SamplingParams(max_tokens=900, ignore_eos=True)
            )
            with self.assertRaisesRegex(RuntimeError, "finish pending"):
                engine.reset_kv()
            self.assertTrue(pending.cancel())
            stream = engine.generate([6], max_new_tokens=10)
            next(stream)
            stream.close()
            engine.flush_cache()
            engine.reset_kv()
            replay = engine.submit(ids, sp)
            self.assertEqual(replay.result(timeout=120), tokens)
            self.assertEqual(replay.num_host_tokens, 512)
            self.assertEqual(replay.route.cost.service_ms, 7.5)
            self.assertEqual(replay.cost.savings_ms, 4.5)

            for cap in (0, 1):
                engine.reset_kv()
                job = engine.submit(ids, sp, rank=1, max_restore_pages=cap)
                self.assertEqual(job.route.plan, RoutePlan(1, 0, cap))
                self.assertEqual(job.route.prefill_tokens, 513)
                self.assertEqual(job.result(timeout=120), tokens)
                self.assertEqual(job.num_host_tokens, 256 * cap)
                self.assertEqual(job.num_prefix_tokens, 256 * cap)
                self.assertEqual(job.num_restored_pages, cap)

            # Only the two leading pages fit in the shared host pool.
            longer = ids[:-1] + [7] * 256 + [6]
            reference = engine.submit(longer, sp, rank=0).result(timeout=120)
            self.assertEqual(engine.flush_cache()[0]["host_ready"], 2)
            engine.reset_kv()
            remote = engine.submit(longer, sp, rank=1)
            self.assertEqual(remote.result(timeout=120), reference)
            self.assertEqual(
                (remote.num_host_tokens, remote.num_restored_pages), (512, 2)
            )

            # Replace both host pages, then clear the two L1 indexes. The old
            # prefix must be computed again and still yield the same tokens.
            engine.submit([99] * 512, sp, rank=0).result(timeout=120)
            stats = engine.flush_cache()
            self.assertEqual(sum(s["host_evictions"] for s in stats), 2)
            self.assertEqual(stats[0]["host_ready"], 2)
            engine.reset_kv()
            cold = engine.submit(ids, sp)
            self.assertEqual(cold.result(timeout=120), tokens)
            self.assertEqual((cold.num_prefix_tokens, cold.num_host_tokens), (0, 0))
        self.assertFalse(path.exists())
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.submit([2])
