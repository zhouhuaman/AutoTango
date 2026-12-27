"""Structural mutations must conserve training work and pass native readback."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from autotango.training.session import TrainingSession, _candidate
from autotango.training.shadow_workloads import CASES
from autotango.training.storage import TrainingStore
from autotango.training.structural_lowering import (
    STRUCTURAL_OPERATORS, active_transforms, structural_patches,
)


class Structural(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = TrainingSession(TrainingStore(Path(tmp.name)))
        self.runtime = self.session.services

    def test_native_five_layer_lowering_and_replay(self):
        self.assertEqual(len(set(STRUCTURAL_OPERATORS)), 6)
        for profile in ("ms_v3_moe", "tt_v4_graph"):
            c, ctx = self.session.prepare(profile, "a5_16", 42)
            control = self.runtime.simulate(c, ctx).result
            for op in STRUCTURAL_OPERATORS:
                with self.subTest(profile=profile, op=op):
                    child = self.session.transform(c, op, ctx)
                    f = child.fsir
                    self.assertEqual(c.fsir.workload, f.workload)
                    for field in ("sched", "parallel", "graph", "comm", "kir"):
                        self.assertNotEqual(getattr(f, field), getattr(c.fsir, field), field)
                    self.assertIn(op, active_transforms(f))
                    plan = structural_patches(f, ctx)
                    self.assertTrue(plan["readback_exact"])
                    self.assertTrue(plan["hccl_tuner"]["first_hit_verified"])
                    self.assertTrue(plan["mindspeed"]["cli_args"])
                    self.assertTrue(plan["torchtitan_npu"]["recipe_overrides"])
                    self.assertTrue(plan["invariants"]["conserved_batch_tokens"])
                    self.assertIsNone(plan["invariants"]["document_leaks"])
                    result = self.runtime.simulate(child, ctx).result
                    self.assertEqual((result.level, result.verdict), ("V1", "pass"))
                    if op == "enable_fused_ascend_kernels":
                        self.assertGreater(control.metrics.step_ns / result.metrics.step_ns, 1.25)

    def test_bucket_split_conserves_work(self):
        c, ctx = CASES[0].prepare(42)
        self.runtime.initial = c.fsir
        f = self.session.transform(c, "enable_dist_opt_overlap", ctx).fsir
        with patch("autotango.training.shadow_workloads.overlap_buckets", lambda ts, f: tuple(ts)):
            before = self.runtime.env.expand(f, ctx)
        after = self.runtime.env.expand(f, ctx)
        self.assertGreater(len(after), len(before))
        for key in ("flops", "hbm_traffic_bytes", "launch_ns"):
            self.assertEqual(sum(getattr(t, key) for t in before), sum(getattr(t, key) for t in after))
        self.assertEqual([t.comm_op for t in before if t.comm_op], [t.comm_op for t in after if t.comm_op])

    def test_explicit_vetoes(self):
        c, ctx = CASES[0].prepare(42)
        self.runtime.initial = f = c.fsir
        bad = replace(f, graph=replace(f.graph, passes=(*f.graph.passes, "async_stale_policy_lag_gt_0")))
        nodes = f.graph.nodes
        cycle = replace(nodes[0], deps=(nodes[1].id,))
        wait = replace(nodes[1], deps=(nodes[0].id,))
        blocked = replace(f, graph=replace(f.graph, nodes=(cycle, wait, *nodes[2:])))
        low = replace(ctx, topology=replace(ctx.topology, hbm_bytes=1024))
        for fsir, context, code in [(bad, ctx, "STATE_LEAK"), (blocked, ctx, "DEADLOCK"), (f, low, "HBM_OOM")]:
            with self.subTest(reason=code):
                child = _candidate(fsir, 42)
                v0 = self.runtime.validate(child, context)
                v1 = self.runtime.simulate(child, context).result
                for row in (v0, v1):
                    self.assertEqual(row.verdict, "reject", row.issues)
                    self.assertIn(code, {i.code for i in row.issues})
                self.assertIsNone(v1.metrics)

    def test_packing_reduces_attention_work_only(self):
        for case in CASES[2:4]:
            c, ctx = case.prepare(42)
            self.runtime.initial = c.fsir
            child = self.session.transform(c, "enable_varlen_thd_packing", ctx)
            self.assertEqual(child.fsir.workload, c.fsir.workload)
            before, after = (self.runtime.env.expand(x.fsir, ctx) for x in (c, child))
            self.assertGreater(sum(t.flops for t in before), sum(t.flops for t in after))
            args = structural_patches(child.fsir, ctx)["mindspeed"]["cli_args"]
            self.assertIn("--reset-attention-mask", args)
            self.assertNotIn("--eod-mask-loss", args)
