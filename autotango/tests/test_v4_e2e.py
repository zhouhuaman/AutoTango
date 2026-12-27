"""Offline acceptance through the public CLI with isolated stores."""
from __future__ import annotations

import json
from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango import REPO_ROOT
from autotango.training.contracts import decode, FSIR, fsir_id


class OfflineTests(TestCase):
    def call(self, root, command, *args, expected=0):
        p = run([executable, "-B", "-m", "autotango", "train-" + command,
                 "--store", str(root), *args], cwd=REPO_ROOT, capture_output=True,
                text=True, timeout=180)
        self.assertEqual(p.returncode, expected, (command, p.stdout[:300], p.stderr[:300]))
        return json.loads(p.stdout)

    def test_offline(self):
        with TemporaryDirectory() as d:
            a = self.call(d, "ingest", "--offline")
            self.assertGreater(a["atoms"], 0)
            self.assertEqual(a, self.call(d, "ingest", "--offline"))
            hits = self.call(d, "query", "--signal", "incast", "--layer", "comm")
            self.assertTrue(hits["hits"])
            self.assertTrue(hits["guard_ids"])
            self.call(d, "status", "--run-id", "../unknown", expected=2)

    def test_double_export(self):
        for framework, profile, seed in (("mindspeed", "ms_v3_moe", "17"),
                                         ("torchtitan_npu", "tt_v4_graph", "23")):
            with self.subTest(profile=profile), TemporaryDirectory() as d:
                args = ["--profile", profile, "--topology", "a5_16", "--seed", seed]
                sim = self.call(d, "sim", *args)
                self.assertEqual(sim["result"]["level"], "V1")
                self.assertGreater(sim["events"], 0)
                run_id = "local" + seed
                row = self.call(d, "evolve", *args, "--run-id", run_id, "--generations", "2",
                                "--proposals", "6", "--replays", "3")
                self.assertGreaterEqual(row["speedup"], 1)
                self.assertTrue(row["frontier"])
                self.assertEqual(row, self.call(d, "status", "--run-id", run_id))
                out = self.call(d, "export-patch", "--run-id", run_id, "--target", framework)
                self.assertFalse(out["verified_npu"])
                target = Path(d) / "exports" / run_id / framework
                record = json.loads((target / "fsir.json").read_bytes())
                self.assertEqual(fsir_id(decode(FSIR, record)), out["fsir_id"])
                for name in ("patch.json", "recipe.toml", "hccl_tuner_config.json", "frontier.json"):
                    self.assertGreater((target / name).stat().st_size, 2)
                summary = self.call(d, "benchmark", "--run-id", run_id)["summary"]
                self.assertEqual(summary["virtual"]["eligible"], 1)
                self.assertEqual(summary["npu"]["tasks"], 0)
