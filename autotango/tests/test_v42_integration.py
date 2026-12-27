"""Exercise opt-in execution, frozen V1 snapshots, and the V2 trust boundary."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from autotango.studio.training_snapshot import build_training_snapshot
from autotango.training.contracts import Episode, digest
from autotango.training.ports import Budget
from autotango.training.session import TrainingSession
from autotango.training.shadow_workloads import CASES
from autotango.training.storage import TrainingStore
from autotango.training.virtual_runtime import (
    BottleneckAttribution,
    EvolutionFeedbackHints,
    MemoryReport,
    TinyNumericalReport,
    V15VerificationResult,
    VirtualProfileReport,
)
from autotango.training.virtual_runtime.integration import read_profile


def observation(passed=True):
    profile = VirtualProfileReport(
        10.0,
        6.0,
        2.0,
        1.0,
        1 / 3,
        1.0,
        1.0,
        9,
        2,
        1,
        1.0,
        MemoryReport(10, 20, 0.5, False, {}),
        BottleneckAttribution(),
    )
    return V15VerificationResult(
        passed,
        profile,
        TinyNumericalReport(passed, 0.0, 0.0, 0.0, 0.0, 0.0),
        EvolutionFeedbackHints(("enable_dist_opt_overlap",), ("exposed",)),
    )


class IntegrationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TrainingStore(Path(tmp.name) / "store")
        self.initial, self.ctx = CASES[0].prepare(17)

    def test_feedback_changes_priority_and_failed_tiny_cannot_win(self):
        session = TrainingSession(self.store, enable_v15=True)
        with patch("autotango.training.virtual_runtime.integration.make_verifier") as factory:
            verify = factory.return_value.verify
            verify.side_effect = lambda f, *a, **kw: observation(f == self.initial.fsir)
            manifest = session.run(self.initial, self.ctx, Budget(1, 2, 2))
            self.assertEqual(verify.call_count, 3)
            for call in verify.call_args_list:
                self.assertTrue(call.kwargs["tiny"])
                self.assertEqual(call.kwargs["steps"], 2)
                self.assertEqual(call.args[1]["fsir_id"], digest(call.args[0]))
        episodes = [self.store.get(manifest.episodes[t], Episode) for t in sorted(manifest.episodes)]
        self.assertEqual(episodes[1].genome.operator, "enable_dist_opt_overlap")
        self.assertEqual(manifest.selected_trial, episodes[0].trial_id)
        self.assertTrue(all(ep.result.level == "V1" for ep in episodes))
        snap = build_training_snapshot(self.store)
        self.assertTrue(snap.v15_virtual_runtime["tiny_passed"])
        self.assertFalse(snap.v15_virtual_runtime["verified_npu"])
        self.assertEqual(snap.v15_virtual_runtime["exposed_comm_ratio"], 0.2)
        failed = build_training_snapshot(self.store, self.ctx.run_id, episodes[1].trial_id)
        self.assertFalse(failed.v15_virtual_runtime["tiny_passed"])
        self.store.path("virtual", "v15", snap.snapshot_id, snap.trial_id).write_bytes(b"bad")
        self.assertIsNone(build_training_snapshot(self.store).v15_virtual_runtime)
        self.assertEqual(self.store.read(), manifest)

    def test_v1_cache_can_be_profiled_without_rewriting_it(self):
        budget = Budget(1, 2, 2)
        old = TrainingSession(self.store).run(self.initial, self.ctx, budget)
        self.assertIsNone(build_training_snapshot(self.store).v15_virtual_runtime)
        current = TrainingSession(self.store, enable_v15=True, v15_top_k=1).run(
            self.initial, self.ctx, budget
        )
        self.assertEqual(current, old)
        snap = build_training_snapshot(self.store)
        self.assertTrue(snap.v15_virtual_runtime["tiny_passed"])
        self.assertGreater(snap.v15_virtual_runtime["comm_count"], 0)
        self.assertEqual(snap.result.level, "V1")
        self.assertIsNone(snap.result.receipt_id)
        self.assertFalse(self.store.path("hardware", self.ctx.context_id, "ledger").exists())
        self.assertIsNone(read_profile(self.store, snap.snapshot_id, snap.trial_id, "other"))

    def test_comparison_and_standalone_projection(self):
        from autotango.training.virtual_runtime.comparison import compare

        path = self.store.root / "profile.json"
        report = compare(self.store, "mindspeed", "T03", path)
        for name in ("profile.json", "profile.baseline.json"):
            self.assertTrue(json.loads((path.parent / name).read_bytes())["traceEvents"])
        a, b = report["baseline"], report["candidate"]
        self.assertTrue(a.passed and b.passed)
        self.assertGreater(b.profile.fused_hits, a.profile.fused_hits)
        self.assertGreater(b.profile.metadata_reads, 0)
        self.assertLess(b.profile.exposed_comm_ms, a.profile.exposed_comm_ms)
        self.assertEqual(build_training_snapshot(self.store).v15_virtual_runtime["task"], "T03")
        with self.assertRaises(ValueError):
            compare(self.store, "mindspeed", "fsdp2")

    def test_only_passing_registered_v2_can_calibrate_operator_lut(self):
        # Synthetic contract fixture. The temporary registry and weights die with the test.
        import os

        from autotango.training.benchmark import Probes
        from autotango.training.contracts import FSIR, Patch, Receipt, canonical
        from autotango.training.structural_lowering import structural_patches
        from autotango.training.virtual_runtime import HardwareOpLUT, VirtualOpEvent
        from autotango.training.virtual_runtime.integration import lut_path

        session = TrainingSession(self.store)
        manifest = session.run(self.initial, self.ctx, Budget(1, 2, 2))
        ledger_dir = self.store.root.parent / "fixtures"
        ledger_dir.mkdir()
        path = lut_path(self.store, self.ctx.topology.arch)
        base = next(t for t, fid in manifest.fsirs.items() if fid == self.initial.genome.fsir_id)
        self.assertNotEqual(base, manifest.selected_trial)

        def fixture(key, parent=None, numeric=True):
            trial = manifest.selected_trial if parent else base
            ep = self.store.get(manifest.episodes[trial], Episode)
            f = self.store.get(ep.result.fsir_id, FSIR)
            p = self.store.get(manifest.patches[trial][0], Patch)
            step = 50000000 if parent else 55000000
            data = dict(
                run_id=manifest.run_id,
                trial_id=trial,
                task_id="T01",
                case="default",
                pair_order=["AB", "BA", "AB"],
                groups=[[step] * 35] * 3,
                structural_patch_digest=digest(structural_patches(f, self.ctx)),
                source_review="pass",
                wall_ns=[step * 36] * 3,
                elapsed_s=80,
                probes=Probes((0.1,), (0.2,), (0.3,), "c", "m", "r", 0, f.workload.step_tokens),
            )
            if parent:
                data["op_measurements"] = [{"name": "aten.mm.default", "duration_ms": 0.321}]
            receipt = Receipt(
                key,
                p.fsir_id,
                manifest.context_id,
                "V2",
                parent,
                "paired",
                p.revision,
                manifest.topology_id,
                True,
                numeric,
                p.patch_id,
                p.hooks,
                (replace(ep.result.metrics, step_ns=step),) * 105,
                digest(data),
            )
            file = ledger_dir / (key + ".json")
            file.write_bytes(canonical({"receipt": receipt, "evidence": data}))
            file.chmod(0o400)
            return receipt

        with patch.dict(os.environ, {"AUTOTANGO_RECEIPTS": str(ledger_dir)}):
            fixture("base")
            challenger = fixture("candidate", "base")
            with self.assertRaises(ValueError):
                session.import_receipt(replace(challenger, evidence_digest="wrong"))
            self.assertFalse(path.exists())
            self.assertEqual(session.import_receipt(challenger).verdict, "pass")
            lut = HardwareOpLUT.load(path)
            self.assertAlmostEqual(lut.estimate_ms(VirtualOpEvent(name="aten.mm.default")), 0.321)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                session.import_receipt(challenger)
            self.assertEqual(before, path.read_bytes())

    def test_native_ddp_rebuilds_real_reducer_buckets(self):
        import torch

        from autotango.training.virtual_runtime import VirtualCommEvent, VirtualOpEvent
        from autotango.training.virtual_runtime.native_ddp import capture_ddp

        tape = capture_ddp(
            lambda: torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.Linear(32, 32)),
            lambda model, step: model(torch.ones(32, 32)).sum(),
            bucket_cap_mb=0.001,
        )
        self.assertFalse(torch.distributed.is_initialized())
        buckets = tape.info["native_ddp_buckets"]
        for step in (1, 2):
            self.assertEqual(sum(size for i, _, size in buckets if i == step), 2112)
            self.assertTrue(any(isinstance(e, VirtualCommEvent) and e.step == step for e in tape.events))
            self.assertTrue(
                any(
                    isinstance(e, VirtualOpEvent) and e.phase == "optimizer" and e.step == step
                    for e in tape.events
                )
            )
