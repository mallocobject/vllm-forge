"""Exercise the router wire protocol without a model or CUDA context."""

import multiprocessing as mp
import pickle
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

from src.data import MemoryPlan, SamplingParams, Sequence
from src.router import RouterConfig, RouterService


class RouterServiceTest(unittest.TestCase):
    def setUp(self):
        self.client, server = mp.Pipe()
        self.addCleanup(self.client.close)
        self.addCleanup(server.close)
        config = RouterConfig(
            model="model",
            block_size=4,
            cache_prefixes=True,
            host_kv_blocks=2,
            context_len=16,
            vocab_size=100,
        )
        self.tokenizer = Mock(
            eos_token_id=1,
            backend_tokenizer=None,
            encode=Mock(return_value=[4, 5, 6, 7, 8]),
            decode=Mock(side_effect=lambda ids: " ".join(map(str, ids))),
        )
        self.inboxes = [Queue(), Queue()]
        self.outboxes = []
        self.workers = []
        for _ in self.inboxes:
            conn, worker = mp.Pipe(duplex=False)
            self.addCleanup(conn.close)
            self.addCleanup(worker.close)
            self.outboxes.append(conn)
            self.workers.append(worker)
            worker.send(
                ("ready", MemoryPlan(2048, 1024, 64, 128, 8), 32, "shared", None)
            )
        with patch(
            "src.router.service.load_tokenizer", return_value=self.tokenizer
        ) as load:
            self.service = RouterService(config, server, self.inboxes, self.outboxes)
            self.service.start()
            load.assert_called_once_with("model")
        op, self.plans, eos = self.reply()
        self.assertEqual((op, eos), ("ready", 1))
        self.assertEqual([plan.num_blocks for plan in self.plans], [8, 8])
        for inbox in self.inboxes:
            self.assertEqual(inbox.get_nowait(), ("init", 1))

    def reply(self):
        self.assertTrue(self.client.poll(1))
        return self.client.recv()

    def test_router_reports_worker_eof_with_the_failed_rank(self):
        self.workers[1].close()
        with self.assertRaisesRegex(RuntimeError, "GPU 1 worker exited"):
            self.service._read(self.outboxes[1])

    def test_startup_records_load_without_engine_or_gpu_dependencies(self):
        # Spawn imports the entry point before unpickling the config. Neither
        # the entry point nor the worker capacity records should pull in kernels.
        check = """
import pickle
import sys
import run

config, plans = pickle.load(sys.stdin.buffer)
from src.router import PrefixRouter

router = PrefixRouter([p.num_blocks for p in plans], config.block_size)
assert router.assign(1, [], 1, 1).rank == 0
assert not {"src.control", "src.compute", "torch", "transformers"} & sys.modules.keys()
"""
        subprocess.run(
            [sys.executable, "-S", "-c", check],
            cwd=Path(__file__).resolve().parents[1],
            input=pickle.dumps((self.service.config, self.plans)),
            check=True,
        )

    def test_disabled_prefix_cache_skips_keys_and_preserves_context_limits(self):
        self.service.config = replace(self.service.config, cache_prefixes=False)
        self.service._command("add", 7, list(range(24)), None, 0, None, "ids")
        _, _, route = self.reply()
        _, seq, _ = self.inboxes[0].get_nowait()
        self.assertEqual(seq.token_ids, list(range(8, 24)))
        self.assertEqual(seq.max_tokens, 32 - 16 + 1)
        self.assertIsNone(seq._storage_keys)
        self.assertEqual((route.local_pages, route.restore_pages), (0, 0))

    def test_router_tokenizes_and_dispatches_only_prepared_sequences(self):
        sp = SamplingParams(max_tokens=2)
        self.service._command("add", 1, "prompt", sp, 1, None, "ids")
        op, ident, route = self.reply()
        self.assertEqual((op, ident, route.rank), ("accepted", 1, 1))
        op, seq, streaming = self.inboxes[1].get_nowait()
        self.assertEqual((op, seq.seq_id), ("add", 1))
        self.assertFalse(streaming)
        self.assertEqual(seq.token_ids, [4, 5, 6, 7, 8])
        self.assertEqual(seq.route_plan, route.plan)
        keys = Sequence.from_prompt(seq.token_ids, block_size=4).storage_keys()
        self.assertEqual(seq._storage_keys, keys)
        self.service._worker_message(
            self.outboxes[1], ("progress", {1: 0}, {keys[0]: True}, 1)
        )
        self.service._command("add", 2, seq.token_ids, sp, None, None, "text")
        self.tokenizer.encode.assert_called_once_with("prompt")
        self.assertEqual(self.inboxes[1].get_nowait()[1].seq_id, 2)
        self.service._worker_message(
            self.outboxes[1], ("result", 2, [11, 12], 4, 0, 0, None)
        )
        self.assertEqual(self.reply(), ("reply", 2, "11 12"))
        self.service._command("cancel", 1)
        self.assertEqual(self.inboxes[1].get_nowait(), ("cancel", 1))
        self.service._worker_message(
            self.outboxes[1], ("result", 1, None, 0, 0, 0, None)
        )
        self.assertEqual(self.reply()[:3], ("result", 1, None))
        self.assertEqual(self.service.router.batch_size, [0, 0])
        self.assertEqual(self.service.router.queued_prefill, [0, 0])

    def test_invalid_input_is_local_to_the_caller_and_stream_state_is_released(self):
        self.service._command("add", 1, [100], None, 0, None, "ids")
        op, _, error = self.reply()
        self.assertEqual(op, "rejected")
        self.assertIsInstance(error, ValueError)
        self.assertFalse(self.service.active)
        self.assertTrue(self.inboxes[0].empty())
        self.service._command(
            "add", 2, [4], SamplingParams(max_tokens=2), 0, None, "stream"
        )
        self.assertEqual(self.reply()[0], "accepted")
        self.service._command("reset", 3)
        self.assertEqual(self.reply()[0], "rejected")
        for token, final, expected in [(11, False, "11"), (12, True, " 12")]:
            self.service._worker_message(self.outboxes[0], ("token", 2, token, final))
            self.assertEqual(self.reply(), ("text", 2, expected))
        self.service._worker_message(
            self.outboxes[0], ("result", 2, [11, 12], 0, 0, 0, None)
        )
        self.assertEqual(self.reply()[:3], ("result", 2, [11, 12]))
        self.assertFalse(self.service.active)

    def test_dispatch_failure_is_not_reported_as_invalid_input(self):
        with (
            patch.object(self.inboxes[1], "put", side_effect=ValueError("closed")),
            self.assertRaisesRegex(ValueError, "closed"),
        ):
            self.service._command("add", 1, [4], None, 1, None, "ids")
        self.assertFalse(self.client.poll())

    def test_only_the_selected_worker_can_advance_a_text_stream(self):
        self.service._command("add", 7, [4], None, 1, None, "stream")
        self.assertEqual(self.reply()[0], "accepted")
        with self.assertRaisesRegex(RuntimeError, "unexpected GPU 0 token"):
            self.service._worker_message(self.outboxes[0], ("token", 7, 11, False))
        self.assertFalse(self.client.poll())
        self.tokenizer.decode.assert_not_called()

    def test_flush_orders_a_single_occupancy_read_after_per_worker_publications(self):
        for i, worker in enumerate(self.workers):
            worker.send(("reply", 1, {"host_writes": i}))
        self.workers[0].send(("reply", 1, 1))
        self.service._command("flush", 1)
        self.assertEqual(
            self.reply(),
            (
                "reply",
                1,
                [
                    {"host_ready": 1, "host_writes": 0},
                    {"host_ready": 1, "host_writes": 1},
                ],
            ),
        )
        for inbox in self.inboxes:
            self.assertEqual(inbox.get_nowait(), ("flush", 1))
        self.assertEqual(self.inboxes[0].get_nowait(), ("host_ready", 1))
        self.assertTrue(self.inboxes[1].empty())
