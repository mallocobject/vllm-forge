import unittest
from unittest.mock import Mock, patch

import torch

from src.compute import ModelRunner, Sampler
from src.data import BlockPool, KVLayout, ScheduledBatch, Sequence


class SamplerTest(unittest.TestCase):
    def test_greedy_skips_rng_and_filters(self):
        logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 3.0, 1.0]])
        gen = torch.Generator().manual_seed(7)
        before = gen.get_state()
        with patch("torch.topk", side_effect=AssertionError):
            result = Sampler()(
                logits,
                torch.zeros(2),
                top_ks=torch.ones(2, dtype=torch.int32),
                generator=gen,
            )
        self.assertEqual(result.tolist(), [1, 0])
        self.assertTrue(torch.equal(before, gen.get_state()))

    def test_filter_without_temperature_uses_unit_scale(self):
        logits = torch.tensor([[0.0, 2.0, 1.0], [2.0, 0.0, 1.0]])
        with patch(
            "torch.multinomial", return_value=torch.ones(2, 1, dtype=torch.long)
        ) as draw:
            result = Sampler()(logits, top_ks=torch.tensor([2, -1]))
        weights = draw.call_args.args[0]
        torch.testing.assert_close(weights[0], torch.tensor([2.0, 1.0]).softmax(0))
        self.assertEqual(result.tolist(), [2, 0])

    def test_ordered_candidates_share_probabilities(self):
        logits = torch.tensor(
            [[3.0, 0.0, 1.0, 2.0], [1.0, 0.0, 3.0, 2.0], [1.0, 4.0, 2.0, 3.0]],
            dtype=torch.bfloat16,
        )
        original = logits.clone()
        with (
            patch(
                "torch.multinomial", return_value=torch.tensor([[1], [0], [0]])
            ) as draw,
            patch("torch.sort", side_effect=AssertionError),
            patch("torch.topk", wraps=torch.topk) as topk,
        ):
            result = Sampler()(
                logits,
                temperatures=torch.tensor([1.0, 0.5, 0.0]),
                top_ks=torch.tensor([3, 2, 0]),
                top_ps=torch.tensor([0.8, 1.0, 1.0]),
                min_ps=torch.tensor([0.0, 0.2, 0.0]),
            )
        self.assertEqual(topk.call_count, 1)
        self.assertEqual(topk.call_args.args[1], 3)
        self.assertEqual(draw.call_count, 1)
        weights = draw.call_args.args[0]
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(weights.shape, (3, 3))
        torch.testing.assert_close(
            weights[0, :2], torch.tensor([3.0, 2.0, 1.0]).softmax(0)[:2]
        )
        self.assertEqual(weights[0, 2], 0)
        self.assertEqual(weights[1, 1:].sum(), 0)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(result.tolist(), [3, 2, 1])
        self.assertTrue(torch.equal(original, logits))

    def test_top_p_keeps_threshold_token_and_min_p_alone_avoids_sort(self):
        logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [2.0, 4.0, 3.0, 1.0]])
        with patch(
            "torch.multinomial", return_value=torch.zeros(2, 1, dtype=torch.long)
        ) as draw:
            out = Sampler()(logits, torch.ones(2), top_ps=torch.tensor([0.5, 0.01]))
        self.assertEqual(draw.call_args.args[0].count_nonzero(dim=1).tolist(), [2, 1])
        self.assertEqual(out[1], 1)
        with (
            patch("torch.sort", side_effect=AssertionError),
            patch("torch.topk", side_effect=AssertionError),
        ):
            out = Sampler()(logits[1:], torch.ones(1), min_ps=torch.ones(1))
        self.assertEqual(out.item(), 1)

    def test_exact_k_and_oversized_k(self):
        logits = torch.zeros(2, 4)
        with patch(
            "torch.multinomial", return_value=torch.zeros(2, 1, dtype=torch.long)
        ) as draw:
            Sampler()(logits, torch.ones(2), top_ks=torch.tensor([2, 100]))
        self.assertEqual(draw.call_args.args[0].count_nonzero(dim=1).tolist(), [2, 4])

    def test_gumbel_distribution_and_reproducibility(self):
        logits = torch.tensor([[0.0, 1.0, -0.5]]).expand(30000, -1)
        temp = torch.full((len(logits),), 0.7)
        with patch("torch.multinomial", side_effect=AssertionError):

            def draw():
                return Sampler()(
                    logits, temp, generator=torch.Generator().manual_seed(47)
                )

            out = draw()
            self.assertTrue(torch.equal(out, draw()))
        observed = out.bincount(minlength=3) / len(out)
        torch.testing.assert_close(
            observed, (logits[0] / 0.7).softmax(0), atol=0.012, rtol=0
        )

    def test_heterogeneous_batch(self):
        self.check_mixed(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_heterogeneous_batch_cuda(self):
        self.check_mixed(torch.device("cuda"))

    def check_mixed(self, device):
        options = [
            {"temperature": 1.0, "top_k": 1},
            {"temperature": 0.0, "top_k": 100},
            {"temperature": 0.5, "top_k": -1},
            {"temperature": 1.0, "min_p": 0.9},
            {"temperature": 1.0, "top_p": 0.1},
            {"temperature": 1.0, "top_k": 2, "top_p": 0.3},
            {"temperature": 1.0, "top_k": 50},
        ]
        seqs = [
            Sequence(
                [i, i + 1] if i == 6 else [i],
                block_size=4,
                block_table=[i],
                num_scheduled_tokens=1,
                **opts,
            )
            for i, opts in enumerate(options)
        ]
        plan = ScheduledBatch(seqs, 6)
        sampler = Mock(wraps=Sampler())
        logits = torch.eye(7, device=device).roll(2, dims=1) * 100
        model = Mock(return_value=logits)
        model.max_model_len = 32
        model.compute_logits.side_effect = lambda x: x
        runner = ModelRunner(
            model,
            BlockPool(
                KVLayout(num_layers=1, num_key_value_heads=1, head_dim=1),
                num_blocks=7,
                block_size=4,
                device=device,
                dtype=logits.dtype,
            ),
            sampler,
            device=device,
            max_num_seqs=7,
            max_num_batched_tokens=8,
            enforce_eager=True,
        )
        with (
            patch("torch.topk", wraps=torch.topk) as topk,
            patch("torch.sort", wraps=torch.sort) as sort,
            patch("torch.multinomial", wraps=torch.multinomial) as draw,
            patch("src.compute.sampler._plan_from_tensors", side_effect=AssertionError),
        ):
            results = runner.run(plan)
        self.assertEqual(results, [2, 3, 4, 5, 6, 0, -1])
        self.assertEqual(sampler.call_count, 1)
        self.assertEqual(sampler.call_args.args[0].shape, (6, 7))
        self.assertEqual(topk.call_count, 1)
        self.assertEqual(topk.call_args.args[0].shape, (2, 7))
        self.assertEqual(topk.call_args.args[1], 2)
        self.assertEqual(sort.call_count, 1)
        self.assertEqual(sort.call_args.args[0].shape, (1, 7))
        self.assertEqual(draw.call_count, 3)
