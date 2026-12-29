import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from benchmarks.kv_cost import workloads
from src.control.dp.cost_model import CostModel, ProfileKey, ServiceCost, Workload
from src.control.dp.router import PrefixRouter
from src.data.cache.page_store import PageStore


class CostModelTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = ProfileKey(
            "revision", "test-gpu", "torch-version", 4, 16, True, True, "radix"
        )
        self.shape = Workload(13, 1, 2, 3)
        self.cold = replace(self.shape, restore_pages=0)
        self.model = CostModel(self.key, {self.shape: [2.5, 1, 5], self.cold: [7, 9]})

    def test_round_trip_median_and_comparison_use_the_same_local_hit(self):
        path = self.root / "table.json"
        self.model.save(path)
        loaded = CostModel.load(path)
        self.assertEqual(loaded.key, self.key)
        observed = loaded.estimate(self.shape)
        self.assertEqual(observed, ServiceCost(2.5, 8))
        self.assertEqual(observed.savings_ms, 5.5)
        self.assertEqual(loaded.estimate(self.cold).savings_ms, 0)
        for change in (
            {"tokens": 12},
            {"restore_pages": 1},
            {"active_decodes": 0},
            {"local_pages": 0},
        ):
            self.assertIsNone(loaded.estimate(replace(self.shape, **change)))
        single = CostModel(self.key, {self.shape: [5]})
        self.assertIsNone(single.estimate(self.shape).savings_ms)

    def test_invalid_or_ambiguous_profiles_are_rejected(self):
        for times in ([], [0], [-1], [True], [float("nan")], [float("inf")], ["1"]):
            with self.assertRaises(ValueError):
                CostModel(self.key, {self.shape: times})
        for shape in (
            Workload(0, 0, 0, 0),
            Workload(4, 2, 0, 0),
            Workload(8, 0, 0, -1),
        ):
            with self.assertRaises(ValueError):
                CostModel(self.key, {shape: [1.0]})
        path = self.root / "table.json"
        self.model.save(path)
        sample = json.loads(path.read_text())
        for invalid in (
            {},
            {**sample, "version": 100},
            {**sample, "version": True},
            {**sample, "key": {**sample["key"], "enforce_eager": "true"}},
            {
                **sample,
                "measurements": [{**sample["measurements"][0], "samples_ms": 1}],
            },
            {**sample, "measurements": sample["measurements"] * 2},
        ):
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "invalid KV cost profile"):
                CostModel.load(path)

    def test_measurements_are_advisory_even_when_recomputation_looks_cheaper(self):
        host = PageStore(self.root, 3, 64, host=True)
        self.addCleanup(host.close)
        keys = [b"a", b"b", b"c"]
        for i, key in enumerate(keys):
            page = host.reserve(key, i + 1, 1, keys[i - 1] if i else None)
            host.publish(page)
            page.close()
        expensive = CostModel(self.key, {self.shape: [100], self.cold: [1]})
        router = PrefixRouter([8, 8], 4, host, cost_models=[self.model, expensive])
        router.update(1, {}, {b"a": True}, active_decodes=3)
        with patch.object(self.model, "estimate", side_effect=AssertionError):
            pick = router.assign(0, keys, 13, 1)
        self.assertEqual((pick.rank, pick.score, pick.host_tokens), (1, 1, 8))
        self.assertEqual(pick.cost.savings_ms, -99)
        router.finish(1, 0)
        router.update(1, {}, {}, active_decodes=2)
        miss = router.assign(1, keys, 13, 1)
        self.assertEqual((miss.rank, miss.score), (1, 1))
        self.assertIsNone(miss.cost)

    def test_calibration_grid_includes_paired_recomputation_and_full_l1(self):
        for exhaustive in (False, True):
            grid = workloads([3, 17, 17], [0, 3], 4, exhaustive)
            self.assertEqual(len(grid), (1 + (15 if exhaustive else 6)) * 2)
            for case in grid:
                self.assertIn(replace(case, restore_pages=0), grid)
                self.assertIn(
                    replace(
                        case,
                        local_pages=case.local_pages + case.restore_pages,
                        restore_pages=0,
                    ),
                    grid,
                )
