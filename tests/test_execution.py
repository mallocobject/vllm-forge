import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.compute import ModelRunner, Qwen3ForCausalLM, Sampler
from src.compute.context import get_forward_context
from src.compute.decode_graph import DECODE_BUCKETS, decode_bucket
from src.data import BatchBuilder, BlockPool, ScheduledBatch, Sequence


def sequence(page, start, count=1, extra=0):
    end = start + count
    return Sequence(
        [(page + i) % 97 for i in range(end + extra)],
        block_size=256,
        block_table=[page] if end <= 256 else [page, page + 34],
        num_cached_tokens=start,
        num_scheduled_tokens=count,
    )


def decode(rows, start):
    return ScheduledBatch([sequence(i + 1, start) for i in range(rows)], rows)


class DecodeLayoutTest(unittest.TestCase):
    def test_bucket_selection_and_padding(self):
        self.assertEqual(DECODE_BUCKETS, (1, 2, 4, 8, 16, 32))
        for size in range(1, 33):
            self.assertEqual(decode_bucket(size), 1 << (size - 1).bit_length())
        self.assertIsNone(decode_bucket(33))
        builder = BatchBuilder(
            max_seqs=4, max_tokens=4, max_pages=40, device=torch.device("cpu")
        )

        def layout(batch):
            return [
                (x.data_ptr(), x.shape, x.stride())
                for x in (
                    batch.input_ids,
                    batch.positions,
                    batch.slot_mapping,
                    batch.cache_seqlens,
                    batch.block_tables,
                )
            ]

        full = builder.build(decode(4, 255), decode_bucket=4)
        original = layout(full)
        padded = builder.build(decode(3, 256), decode_bucket=4)
        self.assertEqual(layout(padded), original)
        self.assertEqual(
            padded.slot_mapping.tolist(), [35 * 256, 36 * 256, 37 * 256, -1]
        )
        self.assertEqual(padded.cache_seqlens.tolist(), [257, 257, 257, 1])
        self.assertEqual(padded.positions.tolist(), [256, 256, 256, 0])
        self.assertEqual(padded.input_ids[-1].item(), 0)
        self.assertEqual(padded.block_tables[-1, 0], 1)
        with self.assertRaises(ValueError):
            builder.build(ScheduledBatch([sequence(1, 0, 3)], 0), decode_bucket=4)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ExecutionTest(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            vocab_size=128,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            self.model = Qwen3ForCausalLM(config).cuda().half().eval()
        device = torch.device("cuda")

        def runner(eager):
            pool = BlockPool.allocate(
                self.model,
                num_blocks=40,
                block_size=256,
                device=device,
                dtype=torch.float16,
            )
            return ModelRunner(
                self.model,
                pool,
                Sampler(),
                device=device,
                max_num_seqs=33,
                max_num_batched_tokens=512,
                enforce_eager=eager,
            )

        self.eager, self.fast = runner(True), runner(False)

    def compare(self, plan):
        logits = []
        hook = self.model.lm_head.register_forward_hook(
            lambda module, inputs, output: logits.append(output.clone())
        )
        try:
            expected = self.eager.run(plan)
            actual = self.fast.run(plan)
        finally:
            hook.remove()
        self.assertIsNone(get_forward_context())
        self.assertEqual(len(actual), len(plan.sequences))
        self.assertEqual(actual, expected)
        if plan.num_samples:
            self.assertEqual(logits[1].size(0), plan.num_samples)
            torch.testing.assert_close(logits[0], logits[1], rtol=0.01, atol=0.005)
        else:
            self.assertEqual(logits, [])
        for name in ("k", "v"):
            torch.testing.assert_close(
                getattr(self.eager.store.pool, name),
                getattr(self.fast.store.pool, name),
                rtol=0.005,
                atol=0.002,
            )

    def test_decode_replay_across_pages_and_buckets(self):
        for rows in (1, 2, 4, 7, 9, 17):
            self.compare(decode(rows, 255))
        graphs = self.fast.decode_graphs.graphs
        self.assertEqual(tuple(graphs), DECODE_BUCKETS)
        # Reuse the 4-row graph after crossing a page boundary with 3 live rows.
        expected = self.eager.run(decode(3, 256))
        with patch.object(self.model, "forward", side_effect=AssertionError):
            result = self.fast.run(decode(3, 256))
        self.assertEqual(result, expected)
        for name in ("k", "v"):
            torch.testing.assert_close(
                getattr(self.eager.store.pool, name),
                getattr(self.fast.store.pool, name),
                rtol=0.005,
                atol=0.002,
            )
        self.compare(decode(33, 7))
        self.assertEqual(tuple(graphs), DECODE_BUCKETS)

    def test_compiled_prefill_mixed_and_partial(self):
        with patch("torch.compile", wraps=torch.compile) as compile_model:
            self.compare(ScheduledBatch([sequence(1, 0, 7, extra=2)], 0))
            self.compare(ScheduledBatch([sequence(1, 7, 2), sequence(2, 0, 4)], 0))
            self.compare(
                ScheduledBatch([sequence(1, 9), sequence(3, 0, 4, extra=2)], 1)
            )
            self.compare(ScheduledBatch([sequence(1, 10), sequence(3, 4, 2)], 1))
            compile_model.assert_called_once()
        self.assertFalse(self.fast.decode_graphs.graphs)
