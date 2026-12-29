import multiprocessing as mp
import tempfile
import threading
import unittest
from pathlib import Path

import torch

from src import DataParallelEngine, EngineConfig, SamplingParams
from src.control.dp.cost_model import CostModel, ProfileKey, Workload
from src.control.dp.engine import Generation
from src.control.dp.router import PrefixRouter
from src.data import RoutePlan


class WorkerTest(unittest.TestCase):
    def setUp(self):
        engine = DataParallelEngine.__new__(DataParallelEngine)
        engine._lock = threading.Lock()
        engine._closed = False
        receiver, sender = mp.Pipe(duplex=False)
        self.addCleanup(receiver.close)
        self.addCleanup(sender.close)
        engine._outboxes = {receiver: 1}
        engine._router = PrefixRouter([8, 8], 4)
        engine._pending = {
            ident: Generation(engine._router.assign(ident, [], 1, 1, rank=rank), False)
            for ident, rank in ((1, 0), (2, 1))
        }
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
            self.engine._check_open()

    def test_worker_eof_wakes_all_pending_callers(self):
        self.assert_callers_failed(RuntimeError, "GPU 1 worker exited")

    def test_incomplete_result_wakes_its_own_caller_and_other_pending_callers(self):
        self.sender.send(("result", 2, [3]))
        self.assert_callers_failed(ValueError, "not enough values")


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
            disk_kv_blocks=4,
            disk_cache_dir=str(root / "spill"),
            max_num_seqs=2,
            max_num_batched_tokens=512,
            dtype="float16",
            enforce_eager=True,
        )
        ids = [2, 3, 4, 5] * 128 + [6]
        sp = SamplingParams(max_tokens=4, ignore_eos=True)
        # Observe one calibrated point, leaving all other shapes unmeasured.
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
        CostModel(key, {Workload(513, 0, 0, 0): [7.5]}).save(table)
        with DataParallelEngine(config, cost_profile=table) as engine:
            path = Path(engine.config.host_cache_dir)
            self.assertIsNone(config.host_cache_dir)
            with self.assertRaises(ValueError):
                engine.submit([hf.vocab_size])
            with self.assertRaisesRegex(ValueError, "sampling_params length"):
                engine.generate_batch([ids, ids], [sp])
            first = engine.submit(ids, sp, rank=1)
            tokens = first.result(timeout=120)
            self.assertEqual(first.route.cost.service_ms, 7.5)
            self.assertGreater(first.prefill_ms, 0)
            self.assertEqual((first.num_prefix_tokens, first.num_host_tokens), (0, 0))
            stats = engine.flush_cache()
            self.assertEqual(stats[1]["host_writes"], 2)
            self.assertEqual(sum(s["disk_writes"] for s in stats), 0)
            # Equal work: stay on the L1 owner instead of copying via PCIe.
            local = engine.submit(ids, sp)
            self.assertEqual((local.rank, local.route.local_tokens), (1, 512))
            self.assertIsNone(local.route.cost)
            self.assertEqual(local.result(timeout=120), tokens)
            self.assertEqual(local.num_host_tokens, 0)
            # While the owner is busy the same prompt can use ready L2 pages.
            busy = engine.submit(
                [8], SamplingParams(max_tokens=900, ignore_eos=True), rank=1
            )
            second = engine.submit(ids, sp)
            self.assertEqual((second.rank, second.route.host_tokens), (0, 512))
            self.assertEqual(second.result(timeout=120), tokens)
            busy.cancel()
            engine.flush_cache()
            self.assertEqual(engine._router.batch_size, [0, 0])
            self.assertEqual(engine._router.queued_prefill, [0, 0])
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
            pending = engine.submit(
                [5], SamplingParams(max_tokens=900, ignore_eos=True)
            )
            self.assertTrue(pending.cancel())
            stream = engine.generate([6], max_new_tokens=10)
            next(stream)
            stream.close()
            engine.flush_cache()
            engine.reset_kv()
            replay = engine.submit(ids, sp)
            self.assertEqual(replay.result(timeout=120), tokens)
            self.assertEqual(replay.num_host_tokens, 512)

            for cap in (0, 1):
                engine.reset_kv()
                job = engine.submit(ids, sp, rank=1, max_restore_pages=cap)
                self.assertEqual(job.route.plan, RoutePlan(1, 0, cap))
                self.assertEqual(job.route.host_tokens, 256 * cap)
                self.assertEqual(job.result(timeout=120), tokens)
                self.assertEqual(
                    (job.num_host_tokens, job.num_disk_tokens), (256 * cap, 0)
                )
                self.assertEqual(job.num_prefix_tokens, 256 * cap)
                self.assertEqual(job.num_restored_pages, cap)

            # Only the third page overflows. A different rank consumes the
            # verification performed by prefetch_prefix on rank 0.
            longer = ids[:-1] + [7] * 256 + [6]
            reference = engine.submit(longer, sp, rank=0).result(timeout=120)
            stats = engine.flush_cache()
            self.assertEqual(sum(s["disk_writes"] for s in stats), 1)
            engine.reset_kv()
            engine.prefetch_prefix(longer)
            self.assertEqual(engine.flush_cache()[0]["disk_reads"], 1)
            remote = engine.submit(longer, sp, rank=1)
            self.assertEqual(remote.result(timeout=120), reference)
            self.assertEqual(
                (remote.num_host_tokens, remote.num_disk_tokens), (512, 256)
            )
            self.assertEqual(remote.num_restored_pages, 3)
            stats = engine.flush_cache()
            self.assertEqual(sum(s["disk_reads"] for s in stats), 1)
            self.assertEqual(sum(s["disk_errors"] for s in stats), 0)
        self.assertFalse(path.exists())
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            engine.submit([2])
