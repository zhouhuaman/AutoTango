"""Session-level invariants across real adapters, retriever, simulator and search."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from unittest import TestCase
from unittest.mock import patch

from autotango.training.benchmark import Probes
from autotango.training.contracts import (Episode, FSIR, Patch, Profile, Receipt, canonical, digest, encode)
from autotango.training.ports import Budget
from autotango.training.session import TrainingSession, summary
from autotango.training.storage import TrainingStore


class SessionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TrainingStore(Path(tmp.name) / "runs")
        self.registry = Path(tmp.name) / "registry"
        self.registry.mkdir()
        self.session = TrainingSession(self.store)

    def test_initial_gate(self):
        initial, ctx = self.session.prepare("ms_v3_moe", "a5_64", 17)
        self.assertEqual(self.session.services.validate(initial, ctx).verdict, "pass")
        with self.assertRaises(ValueError):
            self.session.services.validate(replace(initial, genome=replace(initial.genome, fsir_id="wrong")), ctx)
        self.assertFalse(self.store.root.exists())

    def test_replay_and_identity(self):
        candidate, ctx = self.session.prepare("tt_v4_graph", "a5_16", 23)
        budget = Budget(2, 5, 3)
        manifest = self.session.run(candidate, ctx, budget)
        self.assertEqual(manifest, self.session.run(candidate, ctx, budget))
        self.assertEqual(summary(self.store, manifest)["level"], "V1")
        self.assertEqual(manifest.memory.maturity["L3"], 0)
        with self.assertRaises(ValueError):
            self.session.run(candidate, replace(ctx, context_id="other"), budget)

    def _evidence(self, manifest, ep, key, baseline, step):
        f = self.store.get(ep.result.fsir_id, FSIR)
        p = self.store.get(manifest.patches[ep.trial_id][0], Patch)
        profile = self.store.get(manifest.profile_id, Profile)
        probes = Probes((1.0, 0.9), (2.0,), (0.01,), "ckpt", "moments", "rng", 0, f.workload.step_tokens)
        evidence = {"run_id": manifest.run_id, "trial_id": ep.trial_id,
                    "physical_planes": [0, 1], "pair_order": ["AB", "BA", "AB"],
                    "source_review": "pass", "elapsed_s": 60, "groups": [[step] * 35] * 3,
                    "probes": encode(probes)}
        receipt = Receipt(key, ep.result.fsir_id, manifest.context_id, "V3", baseline, "family",
                          profile.stack_rev, manifest.topology_id, True, True, p.patch_id, p.hooks,
                          (replace(ep.result.metrics, step_ns=step),) * 105, digest(evidence))
        path = self.registry / (key + ".json")
        path.write_bytes(canonical({"receipt": receipt, "evidence": evidence}))
        path.chmod(0o400)
        return receipt

    def test_isolated_hardware_registry(self):
        start, ctx = self.session.prepare("ms_v3_moe", "a5_64", 17)
        m = self.session.run(start, ctx, Budget(2, 8, 4))
        eps = [self.store.get(k, Episode) for k in m.episodes.values()]
        base = next(e for e in eps if e.result.fsir_id == start.genome.fsir_id and e.result.metrics)
        child = next(e for e in eps if e.result.fsir_id != start.genome.fsir_id and e.result.metrics)
        self._evidence(m, base, "control", None, 1050)
        receipt = self._evidence(m, child, "challenger", "control", 1000)
        with patch.dict(os.environ, {"AUTOTANGO_RECEIPTS": str(self.registry)}):
            with self.assertRaises(ValueError):
                self.session.import_receipt(replace(receipt, stack_rev="wrong"))
            result = self.session.import_receipt(receipt)
            self.assertEqual((result.verdict, result.backend), ("pass", "npu"))
            with self.assertRaises(ValueError):
                self.session.import_receipt(receipt)
        self.assertEqual(self.store.read(), m)

    def test_retrieval_feedback_and_isolation(self):
        from autotango.kb.training_hgr import TrainingHGR
        from autotango.kb.training_ingestor import TrainingIngestor, load_lessons
        from autotango.kb.kir import KIRKnowledgeBase
        from autotango.training.contracts import Posterior, Query
        _, ctx = self.session.prepare("ms_v3_moe", "a5_64", 17)
        source = TrainingIngestor().ingest(None)[0]
        atom = replace(source, atom_id="FSIR-RSI-example", applies=("mindspeed", "partition.virtual"))
        stats = Posterior(atom.atom_id, "mindspeed.ms_v3_moe", "V1", 2, 2, "L1_PATTERN", ())
        hgr = TrainingHGR([atom], load_lessons(), KIRKnowledgeBase.load_or_default())
        hgr.refresh([atom], [stats])
        q = Query("mindspeed", ctx.profile.id, atom.layer, atom.triggers, (), (), 10)
        self.assertIn((atom.atom_id, "L1_PATTERN"), [(h.atom_id, h.maturity) for h in hgr.retrieve(q, ctx).hits])
        real = hgr.retrieve(q, replace(ctx, backend="npu"))
        self.assertNotIn(atom.atom_id, [h.atom_id for h in real.hits])

    def test_source_extraction_reproducible(self):
        from autotango import REPO_ROOT
        from autotango.kb.training_ingestor import TrainingIngestor
        kb = TrainingIngestor()
        baseline = kb.ingest(None)
        refs = REPO_ROOT / "refs_v4"
        if refs.is_dir():
            atoms = kb.ingest(refs)
            self.assertGreater(len(atoms), len(baseline))
            self.assertEqual(atoms, kb.ingest(refs))
            self.assertEqual({a.sources[0].repo for a in atoms if a.atom_id.startswith("FSIR-SRC-")},
                             {"mindspeed", "torchtitan_npu", "hccl"})
        self.assertTrue(all(a.sources for a in baseline))
