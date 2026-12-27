"""Offline score reproduction and strict separation of simulation and evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango.training.ascend_infra_bench import (
    ALL_TASKS, AscendInfraBenchRunner, conditional_geomean, load_bench_seed,
    score_official_leaderboard,
)
from autotango.training.storage import TrainingStore


class OfficialScoring(TestCase):
    def setUp(self):
        self.seed = load_bench_seed()

    def test_complete_leaderboard(self):
        rows = self.seed["configurations"]
        self.assertEqual(len(rows), 9)
        self.assertEqual(self.seed["runs"], 216)
        for row in rows:
            self.assertEqual(set(row["task_results"]), set(ALL_TASKS))
            score = score_official_leaderboard(row["task_results"])
            for key in ("coverage_1.1", "coverage_2", "valid", "unchanged_baselines",
                        "stage_gm", "scope_gm", "conditional_geomean"):
                self.assertAlmostEqual(score[key], row[key], places=13)
            for dim in ("infrastructure_stage", "engineering_scope"):
                for name, group in row[dim].items():
                    trial = score[dim][name]
                    self.assertEqual(trial["valid"], group["valid"])
                    self.assertAlmostEqual(trial["conditional_geomean"], group["conditional_geomean"])
        self.assertEqual(rows[0]["valid"], 24)
        self.assertAlmostEqual(rows[0]["conditional_geomean"], 1.6278482433199715)
        self.assertEqual([(r["configuration"], r["reported_coverage_1.1"], r["coverage_1.1"])
                          for r in rows if r["reported_coverage_1.1"] != r["coverage_1.1"]],
                         [("DeepSeek-V4-Pro", 11, 12)])

    def test_inclusive_thresholds_and_missing_domains(self):
        rows = {"T01": {"status": "admitted", "ratio": 1.1},
                "T02": {"status": "admitted", "ratio": 2},
                "R01": {"status": "correctness_failure", "ratio": 20}}
        score = score_official_leaderboard(rows)
        self.assertEqual((score["valid"], score["coverage_1.1"], score["coverage_2"]), (2, 2, 1))
        self.assertAlmostEqual(score["conditional_geomean"], 2.2 ** .5)
        self.assertIsNone(score["stage_gm"])
        self.assertIsNone(score["scope_gm"])
        self.assertIsNone(conditional_geomean([]))

    def test_invalid_ratios_and_codes(self):
        for x in (True, None, 0, -1, "1.5", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                score_official_leaderboard({"T03": {"status": "admitted", "ratio": x}})
        with self.assertRaises(ValueError):
            score_official_leaderboard({"T07": {}})

    def test_offline_seed_corruption(self):
        self.seed["configurations"][0]["task_results"]["T03"]["ratio"] = 100
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "seed.json"
            bad.write_text(json.dumps(self.seed))
            with self.assertRaises(ValueError):
                load_bench_seed(bad)

    def test_readonly_summary_and_untrusted_inputs(self):
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp) / "store")
            runner = AscendInfraBenchRunner(store)
            report = runner.summary()
            self.assertAlmostEqual(report["official_top1"]["training_geomean"], 1.3586696724580285)
            self.assertAlmostEqual(report["highest_training_geomean"], 1.4477516558562846)
            for key in ("virtual_shadow_track", "hardware_verified_track"):
                self.assertEqual(report[key]["scores"]["valid"], 0)
                self.assertFalse(report[key]["verified_npu"])
                self.assertFalse(report[key]["official_leaderboard_eligible"])
            for receipt in ({"speedup": 2}, 10, None, True, [], report["virtual_shadow_track"]):
                with self.assertRaises(ValueError):
                    runner.import_real_bench_receipt(receipt)
            for stage, seed in (("rl", 42), ("serving", 42), ("training", True), ("training", -1)):
                with self.assertRaises(ValueError):
                    runner.run(stage, seed)
            self.assertFalse(store.root.exists())
