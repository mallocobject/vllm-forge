import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.compute import DecodeInputs, ModelRunner, Qwen3ForCausalLM, Sampler
from src.compute.context import get_forward_context
from src.compute.decode_graph import DECODE_BUCKETS, decode_bucket, decode_buckets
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
        self.assertEqual(decode_buckets(1), (1,))
        buckets = decode_buckets(128)
        self.assertEqual(buckets, (1, 2, 4, 8, 16, 32, 64, 128))
        self.assertEqual(decode_bucket(33, buckets), 64)
        self.assertEqual(decode_bucket(64, buckets), 64)
        self.assertEqual(decode_bucket(65, buckets), 128)
        self.assertIsNone(decode_bucket(129, buckets))
        with self.assertRaises(ValueError):
            decode_buckets(0)
        builder = DecodeInputs(max_seqs=4, max_pages=40, device=torch.device("cpu"))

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

    def test_remap_rejects_invalid_source_rows(self):
        inputs = DecodeInputs(max_seqs=2, max_pages=2, device=torch.device("cpu"))
        samples = torch.tensor([11, 12])
        for source in (-2, 2):
            plan = ScheduledBatch([sequence(1, 0)], 1, source_rows=[source])
            with (
                self.subTest(source=source),
                self.assertRaisesRegex(ValueError, "source row"),
            ):
                inputs.build(plan, previous_tokens=samples)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_bucket_shrink_resolves_gpu_samples_in_place(self):
        from src.compute.decode_step import resolve_slots

        device = torch.device("cuda")
        inputs = DecodeInputs(max_seqs=8, max_pages=2, device=device)
        first = decode(5, 1)
        samples = torch.tensor([11, 12, 13, 14, 15], device=device)
        fresh = sequence(6, 0)
        fresh.token_ids[-1] = 0
        for source, expected, launches in (
            ([0, 4, 2], [11, 15, 13, 0], 1),
            ([4, -1, 0], [15, 0, 11, 0], 1),
            ([0, 1, 2], [11, 12, 13, 0], 0),
        ):
            with self.subTest(source=source):
                previous = inputs.build(first, decode_bucket=8)
                rows = [fresh if i == -1 else first.sequences[i] for i in source]
                plan = ScheduledBatch(rows, len(rows), source_rows=source)
                with (
                    patch(
                        "src.compute.decode_step.resolve_slots", wraps=resolve_slots
                    ) as resolve,
                    patch.object(samples, "index_select", side_effect=AssertionError),
                ):
                    batch = inputs.build(
                        plan,
                        decode_bucket=4,
                        previous_batch=previous,
                        previous_tokens=samples,
                    )
                self.assertEqual(resolve.call_count, launches)
                self.assertEqual(batch.input_ids.tolist(), expected)
                self.assertEqual(batch.slot_mapping[-1].item(), -1)

    def test_single_token_prefill_stays_on_general_path(self):
        device = torch.device("cpu")
        inputs = DecodeInputs(max_seqs=2, max_pages=4, device=device)
        generic = BatchBuilder(max_seqs=2, max_tokens=2, max_pages=4, device=device)
        for decodes in (0, 1):
            seqs = [sequence(i, 0) for i in range(decodes + 1)]
            plan = ScheduledBatch(seqs, decodes)
            self.assertFalse(plan.decode_only)
            with self.assertRaises(ValueError):
                inputs.build(plan)
            batch = generic.build(plan)
            self.assertEqual(batch.cu_seqlens_q.tolist(), plan.offsets)

    def test_decode_layout_and_sampling_switch(self):
        dev = torch.device("cpu")
        inputs = DecodeInputs(max_seqs=4, max_pages=40, context_pages=2, device=dev)
        generic = BatchBuilder(max_seqs=4, max_tokens=4, max_pages=40, device=dev)
        plan = decode(3, 256)
        plan.sequences[0].num_prefix_tokens = 257
        plan.sequences[1].temperature = 0.6
        plan.sequences[1].top_p = 0.9
        plan.sequences[2].temperature = 0.7
        plan.sequences[2].top_k = 8
        batch = inputs.build(plan, decode_bucket=4)
        self.assertIsNone(batch.cu_seqlens_q)
        self.assertIsNone(batch.cu_seqlens_k)
        self.assertEqual(batch.block_tables.shape, (4, 2))
        self.assertEqual(batch.slot_mapping.tolist(), [-1, 36 * 256, 37 * 256, -1])
        expected = generic.build(plan)
        for field in (
            "input_ids",
            "positions",
            "slot_mapping",
            "block_tables",
            "cache_seqlens",
            "temperatures",
            "top_ks",
            "top_ps",
            "min_ps",
        ):
            torch.testing.assert_close(
                getattr(batch, field)[:3], getattr(expected, field)
            )
        self.assertEqual(batch.sampling.groups, expected.sampling.groups)
        self.assertEqual(batch.sampling.order[:2].tolist(), [1, 2])
        with patch(
            "src.compute.decode_inputs.fill_sampling", side_effect=AssertionError
        ):
            greedy = inputs.build(decode(3, 1), decode_bucket=4)
        self.assertFalse(greedy.sampling.groups)
        self.assertTrue(greedy.sampling.any_greedy)
        self.assertEqual(greedy.block_tables[0].tolist(), [1, -1])
        self.assertEqual(batch.input_ids.data_ptr(), greedy.input_ids.data_ptr())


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
            pool = BlockPool(
                self.model.kv_layout,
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
                max_num_seqs=64,
                max_num_batched_tokens=512,
                enforce_eager=eager,
            )

        self.eager, self.fast = runner(True), runner(False)

    def compare(self, plan):
        logits = []
        hook = self.model.lm_head.register_forward_hook(
            lambda _module, _inputs, output: logits.append(output.clone())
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
            if plan.num_decodes == len(plan.sequences) and decode_bucket(
                plan.num_decodes, self.fast.decode_graphs.buckets
            ):
                self.assertEqual(len(logits), 1)
                logits.append(self.fast.decode_graphs.logits[: plan.num_samples])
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
        self.assertEqual(tuple(graphs), tuple((n, 2, False) for n in DECODE_BUCKETS))
        # Reuse the 4-row graph after crossing a page boundary with 3 live rows.
        expected = self.eager.run(decode(3, 256))
        with (
            patch.object(self.model, "forward", side_effect=AssertionError),
            patch.object(self.model, "compute_logits", side_effect=AssertionError),
            patch.object(self.fast, "sampler", side_effect=AssertionError),
        ):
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
        self.assertEqual(
            tuple(graphs), tuple((n, 2, False) for n in (*DECODE_BUCKETS, 64))
        )

    def test_decode_and_prefill_use_independent_buffers(self):
        runner = self.fast
        self.assertNotEqual(
            runner.decode_inputs.storage.data_ptr(), runner.builder.storage.data_ptr()
        )
        self.assertEqual(len(runner.decode_inputs.host), 2)
        self.assertTrue(all(t.is_pinned() for t in runner.decode_inputs.host))
        with patch.object(runner.builder, "build", side_effect=AssertionError):
            self.compare(decode(3, 0))
            self.compare(decode(3, 1))
            self.compare(decode(33, 2))
        snapshot = runner.decode_inputs.storage.clone()
        with patch.object(runner.decode_inputs, "build", side_effect=AssertionError):
            self.compare(ScheduledBatch([sequence(1, 0, 3)], 0))
            self.compare(ScheduledBatch([sequence(1, 3), sequence(2, 0, 3)], 1))
        self.assertTrue(torch.equal(snapshot, runner.decode_inputs.storage))
        runner.close()
        self.assertIsNone(runner.decode_inputs)

    def test_stable_graph_advances_once_and_reuses_padded_bucket(self):
        runner = self.fast
        graphs = runner.decode_graphs

        def run_steps(rows):
            padding = 4 - rows
            first = decode(rows, 0)
            pending = runner.submit(first)
            samples = pending.result()
            plan = ScheduledBatch(first.sequences, rows, source_rows=list(range(rows)))
            plan.advance_inputs = True
            for pos in range(1, 4):
                pending = runner.submit(plan, pending)
                batch = pending.inputs
                self.assertEqual(pending.samples.data_ptr(), graphs.greedy.data_ptr())
                self.assertEqual(batch.input_ids.tolist(), samples + [0] * padding)
                self.assertEqual(batch.positions.tolist(), [pos] * rows + [0] * padding)
                self.assertEqual(
                    batch.cache_seqlens.tolist(), [pos + 1] * rows + [1] * padding
                )
                slots = [(i + 1) * 256 + pos for i in range(rows)]
                self.assertEqual(batch.slot_mapping.tolist(), slots + [-1] * padding)
                samples = pending.result()
            self.assertIsNone(get_forward_context())

        run_steps(3)
        self.assertEqual(set(graphs.graphs), {(4, 2, False), (4, 2, True)})
        # Both layouts must replay without recapture or a Python kernel launch.
        with (
            patch("src.compute.decode_step.advance_decode", side_effect=AssertionError),
            patch.object(graphs, "capture", side_effect=AssertionError),
        ):
            run_steps(4)
            run_steps(3)
        self.assertFalse(runner.store.pool.k[:, 0].count_nonzero().item())
        self.assertFalse(runner.store.pool.v[:, 0].count_nonzero().item())

    def test_stable_mixed_sampling_keeps_separate_advance(self):
        first = decode(3, 0)
        first.sequences[1].temperature = 0.8
        first.sequences[1].top_k = 1
        pending = self.fast.submit(first)
        samples = pending.result()
        ahead = ScheduledBatch(first.sequences, 3, source_rows=[0, 1, 2])
        ahead.advance_inputs = True
        pending = self.fast.submit(ahead, pending)
        self.assertEqual(pending.inputs.input_ids.tolist(), samples + [0])
        self.assertEqual(set(self.fast.decode_graphs.graphs), {(4, 2, False)})

    def test_page_limit_preserves_high_physical_block_ids(self):
        inputs = self.fast.decode_inputs
        self.assertEqual(inputs.max_pages, 2)
        plan = decode(1, 511)
        batch = inputs.build(plan, decode_bucket=1)
        self.assertEqual(batch.block_tables.tolist(), [[1, 35]])
        self.assertEqual(batch.slot_mapping.item(), 35 * 256 + 255)
        self.compare(plan)
        plan.sequences[0].block_table.append(36)
        with self.assertRaisesRegex(ValueError, "page limit"):
            inputs.build(plan, decode_bucket=1)

    def test_decode_graph_widens_for_generated_tokens(self):
        for runner in (self.eager, self.fast):
            runner.decode_inputs.context_pages = 1
            runner.capture_decode_graphs(zos=False)
        self.assertFalse(self.eager.decode_graphs.graphs)
        graphs = self.fast.decode_graphs
        self.assertEqual(
            list(graphs.graphs),
            [
                (rows, pages, False)
                for rows in (64, 32, 16, 8, 4, 2, 1)
                for pages in (2, 1)
            ],
        )
        with patch.object(graphs, "capture", side_effect=AssertionError):
            self.compare(decode(3, 255))
            self.compare(decode(3, 256))
            self.compare(decode(4, 0))

    def test_graph_reuses_outputs_and_accepts_new_sampling_params(self):
        self.fast.run(decode(4, 0))
        graphs = self.fast.decode_graphs
        ptrs = graphs.logits.data_ptr(), graphs.greedy.data_ptr()
        graph = graphs.graphs[4, 2, False]
        self.fast.run(decode(8, 0))
        plan = decode(3, 1)
        plan.sequences[1].temperature = 0.8
        plan.sequences[1].top_k = 4
        plan.sequences[2].temperature = 0.7
        with patch.object(self.fast, "sampler", wraps=self.fast.sampler) as sample:
            result = self.fast.run(plan)
            sample.assert_called_once()
            self.assertEqual(sample.call_args.args[0].shape, (3, 128))
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], graphs.logits[0].argmax().item())
        self.assertIn(result[1], graphs.logits[1].topk(4).indices.tolist())
        self.assertIs(graphs.graphs[4, 2, False], graph)
        self.assertEqual((graphs.logits.data_ptr(), graphs.greedy.data_ptr()), ptrs)
        self.fast.close()
        self.assertIsNone(graphs.logits)
        self.assertIsNone(graphs.greedy)
        self.assertFalse(graphs.graphs)

    def test_prefill_layout_includes_page_tables(self):
        builder = self.fast.builder
        first = builder.build(ScheduledBatch([sequence(1, 0, 7, extra=2)], 0))
        self.assertEqual(first.block_tables.tolist(), [[1]])
        self.assertIsNot(first.cu_seqlens_q, first.cu_seqlens_k)
        self.assertEqual(first.cu_seqlens_q.tolist(), [0, 7])
        self.assertEqual(first.cu_seqlens_k.tolist(), [0, 7])
        for plan in (
            ScheduledBatch([sequence(1, 7, 2), sequence(2, 0, 4)], 0),
            ScheduledBatch([sequence(1, 0), sequence(2, 0, 4)], 1),
        ):
            batch = builder.build(plan)
            self.assertEqual(batch.block_tables.tolist(), [[1], [2]])
            self.assertIsNot(batch.cu_seqlens_q, batch.cu_seqlens_k)
        replay = sequence(1, 255)
        replay.num_prefix_tokens = 256
        hit = builder.build(ScheduledBatch([replay], 0))
        self.assertEqual(hit.block_tables.tolist(), [[1]])
        self.assertEqual(hit.slot_mapping.tolist(), [-1])
        self.assertEqual(hit.cu_seqlens_k.tolist(), [0, 256])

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
