import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.compute import ModelRunner, Qwen3ForCausalLM, Sampler
from src.compute.context import get_forward_context
from src.control import Scheduler
from src.data import BatchBuilder, KVManager, SamplingParams, ScheduledBatch, Sequence


class BatchTest(unittest.TestCase):
    def test_packed_inputs_and_buffer_reuse(self):
        builder = BatchBuilder(
            max_seqs=3, max_tokens=8, max_pages=6, device=torch.device("cpu")
        )
        decode = Sequence(
            [1, 2, 3, 4, 5],
            block_size=4,
            block_table=[3, 0],
            num_cached_tokens=4,
            num_scheduled_tokens=1,
        )
        prefill = Sequence(
            [6, 7, 8, 9, 10, 11],
            block_size=4,
            block_table=[5, 1],
            num_cached_tokens=3,
            num_scheduled_tokens=3,
            temperature=0.5,
            top_p=0.75,
            top_k=3,
            min_p=0.25,
        )
        short = Sequence(
            [12, 13],
            block_size=4,
            block_table=[4],
            num_scheduled_tokens=2,
        )
        batch = builder.build(ScheduledBatch([decode, prefill, short], 1))
        self.assertEqual(batch.input_ids.tolist(), [5, 9, 10, 11, 12, 13])
        self.assertEqual(batch.positions.tolist(), [4, 3, 4, 5, 0, 1])
        self.assertEqual(batch.slot_mapping.tolist(), [0, 23, 4, 5, 16, 17])
        self.assertEqual(batch.cu_seqlens_q.tolist(), [0, 1, 4, 6])
        self.assertEqual(batch.cu_seqlens_k.tolist(), [0, 5, 11, 13])
        self.assertEqual(batch.cache_seqlens.tolist(), [5, 6, 2])
        self.assertEqual(batch.block_tables.tolist(), [[3, 0], [5, 1], [4, -1]])
        self.assertEqual(batch.temperatures.tolist(), [0, 0.5, 0])
        self.assertEqual(batch.min_ps.tolist(), [0, 0.25, 0])
        self.assertEqual(batch.top_ps.tolist(), [1, 0.75, 1])
        self.assertEqual(batch.top_ks.tolist(), [0, 3, 0])

        single = builder.build(ScheduledBatch([short], 0))
        self.assertEqual(single.input_ids.data_ptr(), batch.input_ids.data_ptr())
        self.assertEqual(single.input_ids.tolist(), [12, 13])
        self.assertEqual(single.block_tables.tolist(), [[4]])

    @torch.inference_mode()
    def test_chunked_runner_matches_full_history(self):
        config = SimpleNamespace(
            hidden_size=16,
            intermediate_size=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            vocab_size=32,
            max_position_embeddings=32,
            rms_norm_eps=1e-6,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = Qwen3ForCausalLM(config).eval()

        device = torch.device("cpu")
        for backend in ("noop", "hash", "radix"):
            with self.subTest(backend=backend):
                kv = KVManager(
                    model,
                    num_blocks=8,
                    block_size=2,
                    prefix_backend=backend,
                    device=device,
                    dtype=torch.float32,
                )
                scheduler = Scheduler(
                    kv, max_num_seqs=3, max_num_batched_tokens=3, eos_token_id=-1
                )
                runner = ModelRunner(
                    model,
                    kv.pool,
                    Sampler(),
                    device=device,
                    max_num_seqs=3,
                    max_num_batched_tokens=3,
                )
                for prompt in ([1, 2], [1, 2, 3, 4, 5, 6], [7, 8, 9, 10]):
                    scheduler.add(
                        Sequence.from_prompt(
                            list(prompt),
                            block_size=2,
                            chained_hashes=backend == "hash",
                            sampling=SamplingParams(max_tokens=3),
                        )
                    )
                for _ in range(20):
                    if scheduler.is_finished:
                        break
                    plan = scheduler.schedule()
                    self.assertGreater(plan.num_tokens, 0)
                    with patch.object(model, "forward", wraps=model.forward) as forward:
                        tokens = runner.run(plan)
                        self.assertEqual(forward.call_count, 1)
                        self.assertEqual(
                            forward.call_args.args[0].shape, (plan.num_tokens,)
                        )
                    self.assertIsNone(get_forward_context())
                    for seq, token in zip(plan.sequences, tokens, strict=True):
                        if not seq.need_sample:
                            self.assertEqual(token, -1)
                            continue
                        hidden = model(
                            torch.tensor([seq.token_ids]), torch.arange(len(seq))
                        )
                        expected = model.compute_logits(hidden[:, -1]).argmax(-1).item()
                        self.assertEqual(token, expected)
                    scheduler.postprocess(plan, tokens)
                self.assertTrue(scheduler.is_finished)
                self.assertFalse(kv.pool.used_ids)
