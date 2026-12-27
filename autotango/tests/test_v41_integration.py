"""Cross-module acceptance with tiny, isolated stores and no NPU dependency."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango.kb.training_ingestor import TrainingIngestor, load_lessons, TRAINING_GUARD_REGISTRY
from autotango.studio.training_http import dispatch, API_TRAINING_BASE
from autotango.training.contracts import Episode, FSIR, Query, Snapshot, decode, encode, loads
from autotango.training.ports import Budget
from autotango.training.session import TrainingSession, _candidate, adapter
from autotango.training.shadow_workloads import CASES
from autotango.training.storage import TrainingStore


class Integrated(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store = TrainingStore(Path(root.name) / "store")
        self.session = TrainingSession(self.store)

    def test_default_ingestion_and_all_codes(self):
        atoms = TrainingIngestor().ingest()
        gpu = [a for a in atoms if a.atom_id.startswith("ATOM-GPU2ASCEND-")]
        self.assertGreaterEqual(len(gpu), 45)
        self.assertEqual(len(atoms), len({a.atom_id for a in atoms}))
        lessons = [l for l in load_lessons() if l.lesson_id.startswith(("LL-GPU2ASCEND-", "LL-RL-"))]
        self.assertGreaterEqual(len(lessons), 16)
        for lesson in lessons:
            self.assertIn(lesson.guard, TRAINING_GUARD_REGISTRY)
        f, ctx = self.session.prepare("ms_v3_moe", "a5_16", 42)
        index = {a.atom_id: a for a in gpu}
        for stage, count in (("T", 6), ("R", 5), ("S", 13)):
            for i in range(1, count + 1):
                code = f"{stage}{i:02d}"
                query = Query(f.fsir.framework, ctx.profile.id, None, (code,), (), (), 1)
                hit = self.session.services.retrieve(query, ctx).hits[0]
                self.assertIn(hit.atom_id, index, code)
                self.assertIn(code, str(index[hit.atom_id]).upper(), code)

    def test_old_and_extended_wire_snapshots(self):
        status, _, body = dispatch("GET", API_TRAINING_BASE, {}, self.store)
        self.assertEqual(status, 200)
        payload = loads(body)
        snap = decode(Snapshot, payload)
        self.assertIsInstance(snap.ascend_infra_bench, dict)
        self.assertGreaterEqual(snap.gpu_ecosystem["atoms"], 45)
        for key in ("ascend_infra_bench", "gpu_ecosystem"):
            del payload[key]
        self.assertEqual(encode(decode(Snapshot, payload)), payload)
        with self.assertRaises(ValueError):
            decode(Snapshot, dict(payload, unexpected=True))
        self.assertFalse(self.store.root.exists())

    def test_workload_roundtrip_and_v0(self):
        for case in CASES:
            cand, ctx = case.prepare(42)
            f = cand.fsir
            runtime = self.session.services
            runtime.initial = f
            self.assertEqual(runtime.validate(cand, ctx).verdict, "pass", case)
            self.assertEqual(f.workload.step_tokens, case.gbs * case.seq)
            self.assertEqual(f.parallel.world_size, case.npus)
            self.assertEqual(f.parallel.tp, case.tp)
            self.assertEqual(f.parallel.pp, case.pp)
            self.assertEqual(ctx.profile.arch, "910B2")
            patch = runtime.lower(f, ctx)
            self.assertEqual(adapter(f.framework).readback(patch, ctx), f)
            low = replace(ctx, topology=replace(ctx.topology, hbm_bytes=1024))
            self.assertEqual(runtime.validate(cand, low).verdict, "reject")
            if case.code in ("T01", "T02", "T03"):
                bad = replace(f, sched=replace(f.sched, micro_tokens=2*f.sched.micro_tokens,
                                               accum=f.sched.accum//2))
                self.assertEqual(runtime.validate(_candidate(bad, 42), ctx).verdict, "reject")

    def test_structural_search_and_trace(self):
        from autotango.training.structural_lowering import active_transforms
        from autotango.training.exports import export
        from autotango.training.session import _selected
        cand, ctx = CASES[2].prepare(42)
        manifest = self.session.run(cand, ctx, Budget(2, 4, 3))
        base, best, episodes = _selected(self.store, manifest)
        f = self.store.get(best.result.fsir_id, FSIR)
        self.assertEqual(f.workload, cand.fsir.workload)
        self.assertIn("enable_varlen_thd_packing", active_transforms(f))
        self.assertLess(best.result.metrics.step_ns, base.result.metrics.step_ns)
        self.assertTrue(any(a.startswith("ATOM-GPU2ASCEND-") for a in best.atom_ids))
        for ep in episodes:
            if ep.result.metrics:
                self.assertEqual(ep.result.level, "V1")
                self.assertIsNone(ep.result.receipt_id)
                trace = self.store.get(ep.result.trace_id, list)
                self.assertEqual(ep.result.metrics.step_ns, max(e["end_ns"] for e in trace))
        bundle = export(self.store, manifest, f.framework)
        self.assertIn("structural_patch.json", bundle["files"])
        self.assertFalse(bundle["verified_npu"])


class HostHooks(TestCase):
    def test_packed_state_and_lengths(self):
        from autotango.training.structural_hooks import packed_forward, packed_attention
        def block(values, **state):
            self.assertEqual(state, dict(conv_state=None, kv_cache=None))
            return [sum(values[:i+1]) for i in range(len(values))]
        xs = [8, 7, 1, 5]
        self.assertEqual(packed_forward(block, xs, [0, 2, 4], cat=lambda ys, dim: sum(ys, [])),
                         [8, 15, 1, 6])
        for bad in ((0, 2, 2, 4), (1, 4), (0, 3), (0, True, 4)):
            with self.assertRaises(ValueError):
                packed_forward(block, xs, bad, cat=None)
        result = packed_attention(lambda *a, **k: k, xs, xs, xs, 1, [0, 1, 4], atten_mask="causal")
        self.assertEqual(result["actual_seq_qlen"], (1, 4))
        self.assertEqual(result["actual_seq_kvlen"], (1, 4))

    def test_no_rollout_before_weight_barrier(self):
        import asyncio
        from autotango.training.structural_hooks import RolloutHandoff
        handoff = RolloutHandoff((0,), (1, 2))
        log = []
        async def reshard(*args):
            return {1: "a", 2: "b"}
        async def install(rank, data, version):
            log.append(rank)
            return version
        async def stale(*args):
            return 1
        async def sample(v):
            log.append("sample")
            return v, [9]
        async def update(v):
            log.append("update")
            return v
        with self.assertRaises(ValueError):
            asyncio.run(handoff.exchange(2, reshard=reshard, install=stale, sample=sample, update=update))
        self.assertFalse(log)
        self.assertEqual(asyncio.run(handoff.exchange(2, reshard=reshard, install=install,
                                                      sample=sample, update=update)), ([9], 2, 3))
        self.assertEqual(log[:2], [1, 2])
        with self.assertRaises(ValueError):
            RolloutHandoff((0,), (0, 1))


class PairedEvidence(TestCase):
    """Synthetic observations live only in a temporary registrar for contract tests."""

    def test_two_card_wall_time_and_leak_veto(self):
        import os
        from unittest.mock import patch
        from autotango.training.contracts import Patch, Receipt, canonical, digest
        from autotango.training.benchmark import Probes, Score
        from autotango.training.session import _selected
        from autotango.training.evidence import registered

        with TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "registry"
            registry.mkdir()
            store = TrainingStore(root / "store")
            session = TrainingSession(store)
            candidate, ctx = CASES[0].prepare(42)
            from autotango.training.ascend_infra_bench import AscendInfraBenchRunner
            runner = AscendInfraBenchRunner(store)
            shadow = runner.run(seed=42)
            # A cached V1 run cannot consume its own newly consolidated posterior.
            self.assertEqual(shadow, runner.run(seed=42))
            v1 = shadow["virtual_shadow_track"]
            self.assertEqual(v1["scores"]["valid"], 6)
            self.assertEqual(len(v1["cases"]), 8)
            self.assertFalse(v1["verified_npu"])
            self.assertEqual(shadow["hardware_verified_track"]["scores"]["valid"], 0)
            for row in v1["cases"]:
                self.assertTrue(row["gpu_atoms"])
                self.assertTrue(row["transforms"])
                self.assertTrue(row["source_audit"])
                self.assertAlmostEqual(row["speedup"], row["baseline"]["step_ns"]/row["best"]["step_ns"])
                overlay = loads((store.root / row["patch"]).read_bytes())
                launch = loads((store.root / row["export"] / "launch.json").read_bytes())
                self.assertEqual(launch["argv"], overlay["mindspeed"]["cli_args"])
                self.assertEqual(digest(overlay), row["structural_patch_digest"])
                self.assertFalse(row["official_leaderboard_eligible"])
            manifest = store.read(ctx.run_id)
            base, best, _ = _selected(store, manifest)
            self.assertNotEqual(base.result.fsir_id, best.result.fsir_id)

            def arm(ep, key, step, baseline_id=None, leaks=0, task="T01"):
                p = store.get(manifest.patches[ep.trial_id][0], Patch)
                from autotango.training.structural_lowering import structural_patches
                struct = structural_patches(store.get(p.fsir_id, FSIR), ctx)
                probes = Probes((0.25,), (0.5,), (1.,), "ckpt", "moments", "rng",
                                leaks, candidate.fsir.workload.step_tokens)
                data = dict(run_id=ctx.run_id, trial_id=ep.trial_id, task_id=task, case="default",
                            pair_order=["AB", "BA", "AB"], groups=[[step]*35]*3, source_review="pass",
                            structural_patch_digest=digest(struct),
                            probes=encode(probes), wall_ns=[(step+100)*35]*3, elapsed_s=80)
                receipt = Receipt(key, p.fsir_id, manifest.context_id, "V2", baseline_id, "paired",
                                  p.revision, manifest.topology_id, True, True, p.patch_id, p.hooks,
                                  (replace(ep.result.metrics, step_ns=step),)*105, digest(data))
                path = registry / (key + ".json")
                path.write_bytes(canonical({"receipt": receipt, "evidence": data}))
                path.chmod(0o400)
                return registered(store, key)[0]

            with patch.dict(os.environ, {"AUTOTANGO_RECEIPTS": str(registry)}):
                arm(base, "ref", 1200)
                with self.assertRaises(ValueError):
                    session.import_receipt(arm(best, "wrong", 1000, "ref", task="T02"))
                self.assertEqual(session.import_receipt(arm(best, "bad", 1000, "ref", leaks=1)).verdict,
                                 "reject")
                arm(base, "ref2", 1300)
                actual = arm(best, "good", 1100, "ref2")
                result = runner.import_real_bench_receipt(actual.receipt_id)
                self.assertEqual((result["level"], result["verdict"]), ("V2", "pass"))
                self.assertTrue(result["verified_npu"])
                comparison = result["comparison_vs_official_top1"]
                self.assertEqual(comparison["v2_training_valid_tasks"], 1)
                self.assertIsNone(comparison["training_delta_vs_top1"])
                self.assertIsNone(comparison["v2_overall_geomean"])
                self.assertEqual(v1, runner.summary()["virtual_shadow_track"])
                ledger = loads(store.path("hardware", ctx.context_id, "ledger").read_bytes())
                score = store.get(ledger[-1]["score"], Score)
                self.assertEqual(score.task_id, "T01.default")
                self.assertAlmostEqual(score.speedup, (1300/1100)**0.8 * (1400/1200)**0.2)
                with self.assertRaises(ValueError):
                    session.import_receipt(actual)
                self.assertEqual(store.read(ctx.run_id), manifest)
