"""AutoTango v5.2 comprehensive verification of openPangu Full-Stack KB, Tango-KIR, HGR & Dual-Target Guards."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from autotango import ASSETS_DIR, REPO_ROOT, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase, VALID_PROVENANCE_FAMILIES, kir_atom_to_gene
from autotango.kb.openpangu_infra_ingestor import (
    EXPECTED_OPENPANGU_REVISIONS,
    OPENPANGU_GUARDS,
    OPENPANGU_KIR_PROVENANCE,
    OPENPANGU_OP_GUARDS,
    OPENPANGU_REPO_DIRS,
    OPENPANGU_RL_GUARDS,
    OPENPANGU_SERVE_GUARDS,
    OPENPANGU_TRAIN_GUARDS,
    OpenPanguInfraIngestor,
    build_openpangu_kir_atoms,
)
from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever
from autotango.kb.rl_ecosystem_ingestor import evaluate_rl_guards
from autotango.kb.serving_ecosystem_ingestor import evaluate_serving_guards
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY,
    TrainingIngestor,
    load_lessons,
    load_profile,
)
from autotango.rl.contracts import RLFSIR, RLWorkloadSpec
from autotango.rl.rl_evo import apply_rl_atom, evolve_rl_with_trace
from autotango.serving.contracts import ServingFSIR, ServingWorkloadSpec
from autotango.serving.serving_evo import apply_serving_atom, evolve_serving_with_trace
from autotango.training.ascend_infra_bench import CASES
from autotango.training.contracts import (
    Atom,
    LAYERS,
    Lesson,
    Plane,
    Posterior,
    Query,
    Topology,
    decode,
    digest,
    encode,
)
from autotango.training.framework_adapters import MindSpeedAdapter, TorchTitanNPUAdapter
from autotango.training.ports import Calibration, RunContext
from autotango.training.storage import safe_payload


def _make_ctx(profile_id: str, world_size: int = 16) -> RunContext:
    prof = load_profile(profile_id)
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"topo_v52_{profile_id}_{world_size}",
        arch=prof.arch,
        world_size=world_size,
        hbm_bytes=64_000_000_000,
        peak_flops_s=376_000_000_000_000 if "910" in prof.arch else 400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=(
            Plane(
                0,
                "nd_fullmesh",
                (world_size,),
                world_size,
                500,
                200_000_000_000,
                "directed_link",
                (),
            ),
        ),
    )
    return RunContext(
        run_id=f"test_v52_{profile_id}",
        trial_id="t00001",
        context_id=digest([prof, topo]),
        profile=prof,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=42,
        backend="virtual",
    )


class TestV52OpenPanguIngestorAndUnifiedKB(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = OpenPanguInfraIngestor()

    def test_exact_openpangu_counts_contracts_and_live_refs_verification(self) -> None:
        atoms = self.ingestor.ingest(None)
        lessons = self.ingestor.lessons(None)
        kir_atoms = build_openpangu_kir_atoms()

        self.assertEqual(len(atoms), 58)
        self.assertEqual(len(kir_atoms), 8)
        self.assertEqual(len(lessons), 30)
        self.assertEqual(len(OPENPANGU_GUARDS), 69)
        self.assertEqual(len(OPENPANGU_TRAIN_GUARDS), 47)
        self.assertEqual(len(OPENPANGU_SERVE_GUARDS), 8)
        self.assertEqual(len(OPENPANGU_RL_GUARDS), 8)
        self.assertEqual(len(OPENPANGU_OP_GUARDS), 6)

        # Strict disjointness of domain guard subsets
        subsets = (
            set(OPENPANGU_TRAIN_GUARDS),
            set(OPENPANGU_SERVE_GUARDS),
            set(OPENPANGU_RL_GUARDS),
            set(OPENPANGU_OP_GUARDS),
        )
        self.assertEqual(sum(len(s) for s in subsets), len(set().union(*subsets)))

        # Domain atom breakdown: 16 train + 16 serve + 16 rl + 10 op = 58
        breakdown = self.ingestor.domain_breakdown()
        self.assertEqual(len(breakdown["training"]), 16)
        self.assertEqual(len(breakdown["serving"]), 16)
        self.assertEqual(len(breakdown["rl"]), 16)
        self.assertEqual(len(breakdown["op"]), 10)

        # Domain lesson breakdown: 8 train + 8 serve + 8 rl + 6 op = 30
        self.assertEqual(sum(1 for l in lessons if l.lesson_id.startswith("LL-PANGU-TRAIN-")), 8)
        self.assertEqual(sum(1 for l in lessons if l.lesson_id.startswith("LL-PANGU-SERVE-")), 8)
        self.assertEqual(sum(1 for l in lessons if l.lesson_id.startswith("LL-PANGU-RL-")), 8)
        self.assertEqual(sum(1 for l in lessons if l.lesson_id.startswith("LL-PANGU-OP-")), 6)

        # Wire roundtrip, sanitization, and KIR resolution
        kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        self.assertEqual({a.layer for a in atoms}, set(LAYERS))
        for atom in atoms:
            self.assertEqual(decode(Atom, encode(atom)), atom)
            self.assertIsNotNone(safe_payload(atom))
            for g in atom.guards:
                self.assertIn(g, OPENPANGU_GUARDS)
                self.assertIn(g, TRAINING_GUARD_REGISTRY)
            for kid in atom.kir_ids:
                self.assertIn(kid, kir_kb)

        for les in lessons:
            self.assertEqual(les.status, "validated")
            self.assertEqual(decode(Lesson, encode(les)), les)
            self.assertIsNotNone(safe_payload(les))
            self.assertIn(les.guard, OPENPANGU_GUARDS)
            self.assertIn(les.guard, TRAINING_GUARD_REGISTRY)
            self.assertTrue(les.atom_ids)
            self.assertTrue(les.evidence_ids)

        # Live refs_v4/openpangu disk + line + symbol + revision verification
        refs_root = REPO_ROOT / "refs_v4"
        if (refs_root / "openpangu").is_dir():
            for repo_key, folder in OPENPANGU_REPO_DIRS.items():
                self.assertTrue((refs_root / "openpangu" / folder).is_dir(), f"missing {repo_key} -> {folder}")
                self.assertIn(repo_key, EXPECTED_OPENPANGU_REVISIONS)
            live_atoms = self.ingestor.ingest(refs_root)
            live_lessons = self.ingestor.lessons(refs_root)
            self.assertEqual(live_atoms, atoms)
            self.assertEqual(live_lessons, lessons)

        # Negative disk verification: incomplete refs/openpangu directory must raise FileNotFoundError
        with tempfile.TemporaryDirectory() as tmp:
            fake_openpangu = Path(tmp) / "openpangu"
            fake_openpangu.mkdir()
            with self.assertRaises(FileNotFoundError):
                self.ingestor.ingest(Path(tmp))

    def test_unified_kb_totals_and_kir_leaf_bridge(self) -> None:
        kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        self.assertEqual(len(kir_kb), 635)
        self.assertIn(OPENPANGU_KIR_PROVENANCE, VALID_PROVENANCE_FAMILIES)
        self.assertEqual(kir_kb.counts_by_provenance().get("openpangu_op"), 8)

        for idx in range(1, 9):
            kid = f"KIR-PANGU-OP-00{idx}"
            self.assertIn(kid, kir_kb)
            ka = kir_kb.get(kid)
            self.assertEqual(set(ka.projections.keys()), {"tilelang", "triton", "ascend_npu_ir"})
            gene = kir_atom_to_gene(ka)
            self.assertEqual(gene.gene_id, kid)

        # Operator-level TangoHGRRetriever recall on KIR-PANGU-OP-001..008
        op_ret = TangoHGRRetriever(kir_kb)
        for op_name, arch, expected_kid in (
            ("PanguSparseFlashAttentionPioneer", "910B2", "KIR-PANGU-OP-001"),
            ("PanguLightningIndexer", "910B2", "KIR-PANGU-OP-002"),
            ("PanguMegaMhc", "950DT", "KIR-PANGU-OP-005"),
            ("PanguMoonEpReduceGrad", "950DT", "KIR-PANGU-OP-008"),
        ):
            bundle = op_ret.retrieve(
                RetrievalQuery(
                    op_name=op_name,
                    archetype="any",
                    bottlenecks=("HBM_BW_OR_TAIL_SPLIT", "MULTI_KERNEL_CHAIN"),
                    arch_id=arch,
                    context_text=op_name,
                ),
                top_k=5,
            )
            self.assertIn(expected_kid, [r.atom.atom_id for r in bundle.results])

        offline_atoms = TrainingIngestor().ingest(None)
        lessons = load_lessons()
        self.assertEqual(len(offline_atoms), 289)
        self.assertEqual(len(lessons), 133)
        self.assertEqual(len(TRAINING_GUARD_REGISTRY), 171)

        # Idempotency check
        self.assertEqual(len(KIRKnowledgeBase.load_or_default(ASSETS_DIR)), 635)
        self.assertEqual(len(TrainingIngestor().ingest(None)), 289)
        self.assertEqual(len(load_lessons()), 133)

        refs_root = REPO_ROOT / "refs_v4"
        if (refs_root / "MindSpeed").is_dir() and (refs_root / "openpangu").is_dir():
            live_total = TrainingIngestor().ingest(refs_root)
            self.assertEqual(len(live_total), 343)

        mod_path = REPO_ROOT / "autotango" / "kb" / "openpangu_infra_ingestor.py"
        mod_txt = mod_path.read_text("utf-8")
        self.assertEqual(sanitize_text(mod_txt), mod_txt)


class TestV52DualTargetGuardsAndExecutableLowering(unittest.TestCase):
    def test_zero_attribute_error_across_all_69_guards_on_all_baselines(self) -> None:
        ms_adapter = MindSpeedAdapter()
        tt_adapter = TorchTitanNPUAdapter()
        fsir_baselines = [
            *(ms_adapter.normalize({}, _make_ctx("ms_v3_moe", w)) for w in (8, 16, 64, 1024)),
            *(tt_adapter.normalize({}, _make_ctx("tt_v4_graph", w)) for w in (8, 16, 64, 1024)),
            *(c.prepare(42)[0].fsir for c in CASES),
        ]
        for fsir in fsir_baselines:
            for gid, gfn in OPENPANGU_GUARDS.items():
                self.assertTrue(gfn(fsir), f"FSIR baseline {fsir.workload.model} failed {gid}")

        all_pangu_gids = tuple(OPENPANGU_GUARDS.keys())
        for idx in range(1, 14):
            code = f"S{idx:02d}"
            spec = ServingWorkloadSpec.for_task(code)
            plan = ServingFSIR.baseline(code)
            for gid, gfn in OPENPANGU_GUARDS.items():
                self.assertTrue(gfn(plan, spec), f"Serving baseline {code} failed {gid}")
            ok, failed = evaluate_serving_guards(plan, all_pangu_gids, spec)
            self.assertTrue(ok, f"evaluate_serving_guards failed on {code}: {failed}")

        for idx in range(1, 6):
            code = f"R{idx:02d}"
            spec = RLWorkloadSpec.for_task(code)
            plan = RLFSIR.baseline(code)
            for gid, gfn in OPENPANGU_GUARDS.items():
                self.assertTrue(gfn(plan, spec), f"RL baseline {code} failed {gid}")
            ok, failed = evaluate_rl_guards(plan, all_pangu_gids, spec)
            self.assertTrue(ok, f"evaluate_rl_guards failed on {code}: {failed}")

    def test_deliberate_antipattern_mutations_vetoed_across_fsir_serving_and_rl(self) -> None:
        tt_base = TorchTitanNPUAdapter().normalize({}, _make_ctx("tt_v4_graph", 16))

        # 1. FSIR structural antipattern vetoes
        bad_mxfp8 = replace(tt_base, sched=replace(tt_base.sched, quant_states="mxfp8", dtype="fp16"))
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_mxfp8_scope_and_scale"](bad_mxfp8))
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_op_a950_dual_axis_mx_quant_contract"](bad_mxfp8))

        bad_hsdp = replace(tt_base, parallel=replace(tt_base.parallel, fsdp="hsdp", pp=2))
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_hsdp_dual_mesh_and_drain"](bad_hsdp))

        bad_hsdp_1024 = replace(
            tt_base,
            parallel=replace(tt_base.parallel, fsdp="hsdp"),
            options=replace(tt_base.options, expert_shard=2, expert_replicate=8),
        )
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_hsdp_1024_ep64_profile"](bad_hsdp_1024))

        bad_muon = replace(tt_base, sched=replace(tt_base.sched, optimizer="muon", dtype="fp16"))
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_muon_whole_matrix_owner"](bad_muon))

        bad_hmc = replace(
            tt_base,
            comm=replace(tt_base.comm, dispatcher="hmc"),
            parallel=replace(tt_base.parallel, tp=2),
        )
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_megamoe_bf16_hmc_graph"](bad_hmc))

        bad_mhc = replace(
            tt_base,
            sched=replace(tt_base.sched, recompute_policy="dsv4_mhc", recompute="full"),
        )
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_train_mhc_replay_exclusivity"](bad_mhc))
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap"](bad_mhc))

        bad_moonep = replace(
            tt_base,
            comm=replace(tt_base.comm, dispatcher="moonep"),
            parallel=replace(tt_base.parallel, ep=1),
        )
        self.assertFalse(OPENPANGU_GUARDS["guard_pangu_op_moonep_urma_single_owner_poison_fence"](bad_moonep))

        # Every training & operator atom's negative tags trigger its bound openPangu guard(s) on FSIR
        ing_atoms = OpenPanguInfraIngestor().ingest(None)
        for atom in ing_atoms:
            if atom.atom_id.startswith(("ATOM-PANGU-TRAIN-", "ATOM-PANGU-OP-")):
                neg_fsir = replace(tt_base, graph=replace(tt_base.graph, passes=tuple(atom.negatives)))
                self.assertTrue(
                    any(not OPENPANGU_GUARDS[g](neg_fsir) for g in atom.guards),
                    f"Atom {atom.atom_id} negatives did not trigger any of {atom.guards}",
                )

        # 2. ServingFSIR antipattern vetoes (evaluated through evaluate_serving_guards!)
        s06_spec = ServingWorkloadSpec.for_task("S06")
        s06_base = ServingFSIR.baseline("S06")

        bad_srv_radix_hisparse = replace(s06_base, kv=replace(s06_base.kv, radix=True, kv_tier="hisparse"))
        ok, failed = evaluate_serving_guards(
            bad_srv_radix_hisparse,
            ("guard_pangu_serve_prefix_replay", "guard_pangu_op_grouped_sfa_shared_topk_contract"),
            s06_spec,
        )
        self.assertFalse(ok)
        self.assertEqual(
            set(failed),
            {"guard_pangu_serve_prefix_replay", "guard_pangu_op_grouped_sfa_shared_topk_contract"},
        )

        bad_srv_mome_chunk = replace(
            s06_base,
            kv=replace(s06_base.kv, conv_state=True, radix=True),
            sched=replace(s06_base.sched, chunk_tokens=256),
        )
        ok, failed = evaluate_serving_guards(bad_srv_mome_chunk, ("guard_pangu_serve_prefix_replay",), s06_spec)
        self.assertFalse(ok)
        self.assertIn("guard_pangu_serve_prefix_replay", failed)

        bad_srv_pd_static = replace(
            s06_base,
            parallel=replace(s06_base.parallel, disagg_mode="pd_mooncake"),
            sched=replace(s06_base.sched, continuous=False),
        )
        ok, _ = evaluate_serving_guards(bad_srv_pd_static, ("guard_pangu_serve_pd_pool_lifetime",), s06_spec)
        self.assertFalse(ok)

        bad_srv_msprobe_graph = replace(
            s06_base,
            kir=replace(s06_base.kir, msprobe_diag=True),
            graph=replace(s06_base.graph, capture="aclgraph"),
        )
        ok, _ = evaluate_serving_guards(bad_srv_msprobe_graph, ("guard_pangu_serve_graph_state",), s06_spec)
        self.assertFalse(ok)

        bad_srv_c8_hicache = replace(
            s06_base,
            kv=replace(s06_base.kv, kv_quant="int8_dsa", kv_tier="hicache"),
        )
        ok, _ = evaluate_serving_guards(
            bad_srv_c8_hicache,
            ("guard_pangu_serve_mixed_precision", "guard_pangu_op_indexer_arch_adaptive_cube_offload"),
            s06_spec,
        )
        self.assertFalse(ok)

        bad_srv_tbo_800 = replace(
            s06_base,
            parallel=replace(s06_base.parallel, moe_dual_path_threshold=800),
        )
        ok, _ = evaluate_serving_guards(bad_srv_tbo_800, ("guard_pangu_serve_prefill_partition",), s06_spec)
        self.assertFalse(ok)

        bad_srv_beam = replace(
            s06_base,
            sched=replace(s06_base.sched, continuous=False, short_first=True),
        )
        ok, _ = evaluate_serving_guards(bad_srv_beam, ("guard_pangu_serve_beam_lineage",), s06_spec)
        self.assertFalse(ok)

        bad_srv_user_kv = replace(
            s06_base,
            kv=replace(s06_base.kv, kv_tier="cpu_offload"),
            sched=replace(s06_base.sched, max_sequences=1),
            graph=replace(s06_base.graph, capture="aclgraph"),
        )
        ok, _ = evaluate_serving_guards(bad_srv_user_kv, ("guard_pangu_serve_user_kv_fence",), s06_spec)
        self.assertFalse(ok)

        # 3. RLFSIR antipattern vetoes (evaluated through evaluate_rl_guards!)
        r02_spec = RLWorkloadSpec.for_task("R02")
        r02_base = RLFSIR.baseline("R02")

        bad_rl_det_split = replace(
            r02_base,
            train=replace(r02_base.train, npu_deterministic=True),
            rollout=replace(r02_base.rollout, partial_rollout_max_split=4),
        )
        ok, failed = evaluate_rl_guards(
            bad_rl_det_split,
            ("guard_pangu_rl_unique_response_and_score_alignment",),
            r02_spec,
        )
        self.assertFalse(ok)
        self.assertIn("guard_pangu_rl_unique_response_and_score_alignment", failed)

        r01_spec = RLWorkloadSpec.for_task("R01")
        r01_base = RLFSIR.baseline("R01")
        bad_rl_multipd_1rank = replace(r01_base, rollout=replace(r01_base.rollout, multi_pd=True))
        ok, failed = evaluate_rl_guards(
            bad_rl_multipd_1rank,
            ("guard_pangu_rl_tail_credit_and_turn_boundary", "guard_pangu_rl_versioned_refit_and_pool_ownership"),
            r01_spec,
        )
        self.assertFalse(ok)
        self.assertEqual(
            set(failed),
            {"guard_pangu_rl_tail_credit_and_turn_boundary", "guard_pangu_rl_versioned_refit_and_pool_ownership"},
        )

        bad_rl_coloc_nosleep = replace(
            r01_base,
            train=replace(r01_base.train, sandbox_fusion=True),
            memory=replace(r01_base.memory, sleep_kv=False),
        )
        ok, _ = evaluate_rl_guards(
            bad_rl_coloc_nosleep,
            ("guard_pangu_rl_runtime_readiness_and_npu_release",),
            r01_spec,
        )
        self.assertFalse(ok)

        bad_rl_conntrack = replace(
            r02_base,
            train=replace(r02_base.train, sandbox_fusion=True),
            rollout=replace(r02_base.rollout, lanes=96),
        )
        ok, _ = evaluate_rl_guards(
            bad_rl_conntrack,
            ("guard_pangu_rl_route_lifetime_and_conntrack_budget",),
            r02_spec,
        )
        self.assertFalse(ok)

    def test_apply_serving_atom_and_apply_rl_atom_execute_openpangu_atoms_cleanly(self) -> None:
        atoms = OpenPanguInfraIngestor().ingest(None)
        serve_atoms = [a for a in atoms if a.atom_id.startswith("ATOM-PANGU-SERVE-")]
        rl_atoms = [a for a in atoms if a.atom_id.startswith("ATOM-PANGU-RL-")]
        serve_op_atoms = [
            a for a in atoms if a.atom_id.startswith("ATOM-PANGU-OP-") and "vllm_ascend" in a.applies
        ]
        self.assertEqual(len(serve_atoms), 16)
        self.assertEqual(len(rl_atoms), 16)
        self.assertEqual(len(serve_op_atoms), 4)

        for atom in (*serve_atoms, *serve_op_atoms):
            lowered = None
            for code in tuple(f"S{i:02d}" for i in range(1, 14)):
                spec = ServingWorkloadSpec.for_task(code)
                res = apply_serving_atom(ServingFSIR.baseline(code), atom, spec)
                if res is not None:
                    lowered = res
                    break
            self.assertIsNotNone(lowered, f"Failed to lower openPangu serving atom {atom.atom_id}")

        # Verify apply_serving_atom enforces guard_pangu_op_* veto on conflicting state
        sfa_atom = next(a for a in serve_op_atoms if a.atom_id.startswith("ATOM-PANGU-OP-01-"))
        s06_radix_on = replace(ServingFSIR.baseline("S06"), kv=replace(ServingFSIR.baseline("S06").kv, radix=True))
        self.assertIsNone(apply_serving_atom(s06_radix_on, sfa_atom, ServingWorkloadSpec.for_task("S06")))

        for atom in rl_atoms:
            lowered_rl = None
            for code in ("R01", "R02", "R03", "R04", "R05"):
                spec = RLWorkloadSpec.for_task(code)
                res = apply_rl_atom(RLFSIR.baseline(code), atom, spec)
                if res is not None:
                    lowered_rl = res
                    break
            self.assertIsNotNone(lowered_rl, f"Failed to lower openPangu RL atom {atom.atom_id}")

        # Verify apply_rl_atom enforces guard_pangu_rl_* veto on single-rank R01 for Multi-PD
        bulk_tail_atom = next(a for a in rl_atoms if a.atom_id.startswith("ATOM-PANGU-RL-01-"))
        self.assertIsNone(apply_rl_atom(RLFSIR.baseline("R01"), bulk_tail_atom, RLWorkloadSpec.for_task("R01")))

        # Verify closed-loop evolve_serving_with_trace & evolve_rl_with_trace still run cleanly
        hgr = TrainingHGR()
        frontier_s, _ = evolve_serving_with_trace("S08", generations=1, width=2, hgr=hgr)
        self.assertTrue(frontier_s)
        frontier_r, _ = evolve_rl_with_trace("R02", generations=1, width=2, hgr=hgr)
        self.assertTrue(frontier_r)


class TestV52TrainingHGRPhaseIsolationAndFlagshipRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hgr = TrainingHGR()

    def test_strict_phase_isolation_across_pretraining_serving_and_rl(self) -> None:
        # 1. Pre-Training frameworks reject ATOM-PANGU-SERVE-* and ATOM-PANGU-RL-* (and their guards)
        for fw, pid in (
            ("mindspeed", "ms_v3_moe"),
            ("torchtitan_npu", "tt_v4_graph"),
            ("openpangu_train", "tt_v4_graph"),
        ):
            ret = self.hgr.retrieve(
                Query(
                    framework=fw,
                    profile=pid,
                    layer=None,
                    terms=("fusionpool", "bulk_tail", "lego", "hyper_fsdp", "pangu_mhc"),
                    signals=(),
                    dead_ends=(),
                    top_k=25,
                ),
                _make_ctx(pid, 16),
            )
            self.assertTrue(ret.hits)
            for h in ret.hits:
                self.assertFalse(
                    h.atom_id.startswith(("ATOM-PANGU-SERVE-", "ATOM-PANGU-RL-", "ATOM-SERVING-", "ATOM-RL-")),
                    f"Serving/RL atom leaked into {fw}: {h.atom_id}",
                )
            for gid in ret.guard_ids:
                self.assertFalse(
                    gid.startswith(("guard_pangu_serve_", "guard_pangu_rl_", "guard_serving_", "guard_rl_")),
                    f"Serving/RL guard leaked into {fw}: {gid}",
                )

        # 2. Serving frameworks reject ATOM-PANGU-TRAIN-* and ATOM-PANGU-RL-* (and training-only OP atoms)
        for fw, pid in (
            ("vllm_ascend", "vllm_ascend_910b2"),
            ("sglang", "sglang_910b2"),
            ("openpangu_infer", "vllm_ascend_910b2"),
        ):
            ret = self.hgr.retrieve(
                Query(
                    framework=fw,
                    profile=pid,
                    layer=None,
                    terms=("lego", "hyper_fsdp", "bulk_tail", "fusionpool", "grouped_sfa", "pangu_mhc"),
                    signals=(),
                    dead_ends=(),
                    top_k=25,
                ),
                _make_ctx(pid, 2),
            )
            self.assertTrue(ret.hits)
            for h in ret.hits:
                self.assertFalse(
                    h.atom_id.startswith(("ATOM-PANGU-TRAIN-", "ATOM-PANGU-RL-", "ATOM-RL-", "ATOM-TRAIN-")),
                    f"Train/RL atom leaked into {fw}: {h.atom_id}",
                )
                if h.atom_id.startswith("ATOM-PANGU-OP-"):
                    self.assertIn(
                        h.atom_id,
                        {
                            "ATOM-PANGU-OP-01-GROUPED-SFA-4QUERY-DEDUP-NZ-GATHER",
                            "ATOM-PANGU-OP-02-LIGHTNING-INDEXER-CUBE-OFFLOAD-L0C2L1",
                            "ATOM-PANGU-OP-03-INDEXER-DYNAMIC-PRUNING-TOPK-QUANT",
                            "ATOM-PANGU-OP-10-MLA-KV-RMSNORM-ROPE-CACHE-AND-DELTA-RECURRENCE",
                        },
                    )
            for gid in ret.guard_ids:
                self.assertFalse(
                    gid.startswith(("guard_pangu_train_", "guard_pangu_rl_", "guard_ms_", "guard_tt_", "guard_infra_")),
                    f"Train/RL guard leaked into {fw}: {gid}",
                )

        # 3. RL frameworks reject ATOM-PANGU-TRAIN-*, ATOM-PANGU-SERVE-*, and ATOM-PANGU-OP-*
        for fw, pid in (
            ("verl", "verl_910b2_rl"),
            ("mindspeed_rl", "mindspeed_rl_910b2"),
            ("openpangu_rl", "verl_910b2_rl"),
        ):
            ret = self.hgr.retrieve(
                Query(
                    framework=fw,
                    profile=pid,
                    layer=None,
                    terms=("lego", "fusionpool", "grouped_sfa", "bulk_tail", "asyncflow", "oversubscription"),
                    signals=(),
                    dead_ends=(),
                    top_k=25,
                ),
                _make_ctx(pid, 2),
            )
            self.assertTrue(ret.hits)
            for h in ret.hits:
                self.assertFalse(
                    h.atom_id.startswith((
                        "ATOM-PANGU-TRAIN-",
                        "ATOM-PANGU-SERVE-",
                        "ATOM-PANGU-OP-",
                        "ATOM-SERVING-",
                        "ATOM-TRAIN-",
                    )),
                    f"Train/Serve/Op atom leaked into {fw}: {h.atom_id}",
                )
            for gid in ret.guard_ids:
                self.assertFalse(
                    gid.startswith((
                        "guard_pangu_train_",
                        "guard_pangu_serve_",
                        "guard_pangu_op_",
                        "guard_serving_",
                        "guard_ms_",
                        "guard_tt_",
                    )),
                    f"Train/Serve/Op guard leaked into {fw}: {gid}",
                )

    def test_flagship_openpangu_queries_hit_top5_and_bind_lessons(self) -> None:
        cases = (
            ("mindspeed", "ms_v3_moe", ("lego_hetero_parallel",), ("ATOM-PANGU-TRAIN-01-LEGO-SCHEDULE-BRIDGE",), "LL-PANGU-TRAIN-001"),
            ("openpangu_train", "ms_v3_moe", ("schedulebridge", "lego"), ("ATOM-PANGU-TRAIN-01-LEGO-SCHEDULE-BRIDGE",), "LL-PANGU-TRAIN-001"),
            ("torchtitan_npu", "tt_v4_graph", ("hyper_fsdp",), ("ATOM-PANGU-TRAIN-02-HYPER-FSDP-HYBRID-PREFETCH",), "LL-PANGU-TRAIN-002"),
            ("torchtitan_npu", "tt_v4_graph", ("megamoe", "hmc"), ("ATOM-PANGU-TRAIN-08-MEGAMOE-HMC-FUSED-ROUTED",), "LL-PANGU-TRAIN-003"),
            ("vllm_ascend", "vllm_ascend_910b2", ("fusionpool_kv",), ("ATOM-PANGU-SERVE-02-FUSIONPOOL-FUSIONCOMM",), "LL-PANGU-SERVE-001"),
            ("vllm_ascend", "vllm_ascend_910b2", ("omni_proxy",), ("ATOM-PANGU-SERVE-03-OMNI-PROXY-WORK-AWARE",), "LL-PANGU-SERVE-002"),
            ("vllm_ascend", "vllm_ascend_910b2", ("flexmoe_two_wave",), ("ATOM-PANGU-SERVE-06-FLEXMOE-TBO-EPLB",), "LL-PANGU-SERVE-003"),
            ("vllm_ascend", "vllm_ascend_910b2", ("w4a8c8",), ("ATOM-PANGU-SERVE-08-W4A8C8-MIXED-PRECISION",), "LL-PANGU-SERVE-005"),
            ("vllm_ascend", "vllm_ascend_910b2", ("genrec_beam_search",), ("ATOM-PANGU-SERVE-11-GENREC-SID-BEAM-SEARCH", "ATOM-PANGU-SERVE-12-GENREC-LITEATTENTION"), "LL-PANGU-SERVE-006"),
            ("verl", "verl_910b2_rl", ("bulk_tail_pool",), ("ATOM-PANGU-RL-01-BULK-TAIL-HETEROGENEOUS-PD-POOLS",), "LL-PANGU-RL-001"),
            ("verl", "verl_910b2_rl", ("asyncflow", "flexfetch"), ("ATOM-PANGU-RL-07-ASYNCFLOW-TQ-STALENESS-ROLE-PLACEMENT", "ATOM-PANGU-RL-08-FLEXFETCH-MULTIVERSION-CHECKPOINT-ENGINE"), "LL-PANGU-RL-004"),
            ("verl", "verl_910b2_rl", ("npu_sandbox_oversubscription",), ("ATOM-PANGU-RL-12-NPU-SHARED-OVERSUBSCRIPTION-ON-DEMAND-BINDING",), "LL-PANGU-RL-005"),
            ("mindspeed", "ms_v3_moe", ("grouped_sfa",), ("ATOM-PANGU-OP-01-GROUPED-SFA-4QUERY-DEDUP-NZ-GATHER",), "LL-PANGU-OP-001"),
            ("vllm_ascend", "vllm_ascend_910b2", ("grouped_sfa",), ("ATOM-PANGU-OP-01-GROUPED-SFA-4QUERY-DEDUP-NZ-GATHER",), "LL-PANGU-OP-001"),
            ("mindspeed", "ms_v3_moe", ("pangu_indexer",), ("ATOM-PANGU-OP-02-LIGHTNING-INDEXER-CUBE-OFFLOAD-L0C2L1", "ATOM-PANGU-OP-03-INDEXER-DYNAMIC-PRUNING-TOPK-QUANT"), "LL-PANGU-OP-002"),
            ("mindspeed", "ms_v3_moe", ("pangu_mhc",), ("ATOM-PANGU-OP-04-MHC-3BF16-CASCADE-AND-CUBE-POST", "ATOM-PANGU-OP-05-MEGA-MHC-CROSS-LAYER-5OP-FUSION"), "LL-PANGU-OP-003"),
            ("torchtitan_npu", "tt_v4_graph", ("engram", "pypto"), ("ATOM-PANGU-OP-07-PYPTO-ENGRAM-CV-PIPELINE-GATED-MEMORY",), "LL-PANGU-OP-005"),
            ("torchtitan_npu", "tt_v4_graph", ("moonep", "urma"), ("ATOM-PANGU-OP-09-MOONEP-URMA-ZERO-DCCI-POISON-GRAD-REDUCE",), "LL-PANGU-OP-006"),
        )
        for fw, pid, terms, expected_any, expected_lesson in cases:
            ctx = _make_ctx(pid, 2 if "910b2" in pid else 16)
            ret = self.hgr.retrieve(Query(fw, pid, None, terms, (), (), 5), ctx)
            top5 = [h.atom_id for h in ret.hits]
            self.assertTrue(
                any(eid in top5 for eid in expected_any),
                f"Query {fw}/{terms} missed {expected_any}; got top5={top5}",
            )
            matched_hit = next(h for h in ret.hits if h.atom_id in expected_any)
            self.assertIn(expected_lesson, matched_hit.lesson_ids)

        # V1 virtual posterior maturity cap (LL-TRAIN-004) preserved on openPangu atoms
        local_hgr = TrainingHGR()
        local_hgr.refresh(
            (),
            (
                Posterior(
                    atom_id="ATOM-PANGU-TRAIN-01-LEGO-SCHEDULE-BRIDGE",
                    scope_id="ms_v3_moe",
                    level="V1",
                    trials=20,
                    wins=20,
                    maturity="L4_STANDARD",
                    receipt_ids=(),
                ),
            ),
        )
        ret_v1 = local_hgr.retrieve(
            Query("mindspeed", "ms_v3_moe", "sched", ("lego", "schedule", "bridge"), (), (), 10),
            _make_ctx("ms_v3_moe", 16),
        )
        v1_hit = next(h for h in ret_v1.hits if h.atom_id == "ATOM-PANGU-TRAIN-01-LEGO-SCHEDULE-BRIDGE")
        self.assertEqual(v1_hit.maturity, "L1_PATTERN")

    def test_24_of_24_bare_catalogue_code_top1_invariance(self) -> None:
        ms_ctx = _make_ctx("ms_v3_moe", 16)
        for stage, count in (("T", 6), ("R", 5), ("S", 13)):
            for idx in range(1, count + 1):
                code = f"{stage}{idx:02d}"
                q_bare = Query("mindspeed", "ms_v3_moe", None, (code,), (), (), 1)
                top1 = self.hgr.retrieve(q_bare, ms_ctx).hits[0]
                self.assertTrue(
                    top1.atom_id.startswith("ATOM-GPU2ASCEND-"),
                    f"Bare code {code} broke Top-1 invariance: {top1}",
                )

    def test_openpangu_950_cross_layer_kir_links_profile_and_26_query_recall(self) -> None:
        # 1. Native openpangu_950_supernode profile accepts all 16 Training + 10 Op atoms
        p950 = load_profile("openpangu_950_supernode")
        self.assertEqual(p950.id, "openpangu_950_supernode")
        ctx950 = _make_ctx("openpangu_950_supernode", 16)
        q_all = Query("openpangu_train", "openpangu_950_supernode", None, ("pangu",), (), (), 100)
        for aid, atom in self.hgr._atoms.items():
            if aid.startswith(("ATOM-PANGU-TRAIN-", "ATOM-PANGU-OP-")):
                self.assertTrue(
                    self.hgr._is_compatible(atom, q_all, ctx950, set()),
                    f"{aid} rejected on native openpangu_950_supernode profile",
                )

        # 2. Cross-layer kir_ids on kernel-backed Training & Serving atoms + Ascend 950 Indexer transforms
        self.assertEqual(
            set(self.hgr._atoms["ATOM-PANGU-TRAIN-11-DSA-LIGHTNING-INDEXCACHE"].kir_ids),
            {"KIR-PANGU-OP-001", "KIR-PANGU-OP-002", "KIR-PANGU-OP-003"},
        )
        self.assertIn("KIR-PANGU-OP-004", self.hgr._atoms["ATOM-PANGU-TRAIN-10-MHC-PRE-SINKHORN-POST"].kir_ids)
        self.assertIn("KIR-PANGU-OP-005", self.hgr._atoms["ATOM-PANGU-TRAIN-10-MHC-PRE-SINKHORN-POST"].kir_ids)
        self.assertIn("KIR-PANGU-OP-006", self.hgr._atoms["ATOM-PANGU-TRAIN-03-MXFP8-SCALE-POLICY-MONITOR"].kir_ids)
        self.assertIn("KIR-PANGU-OP-007", self.hgr._atoms["ATOM-PANGU-TRAIN-09-ENGRAM-D1SHARD-OWNER-POOL"].kir_ids)
        self.assertIn("KIR-PANGU-OP-008", self.hgr._atoms["ATOM-PANGU-TRAIN-08-MEGAMOE-HMC-FUSED-ROUTED"].kir_ids)
        self.assertIn("KIR-PANGU-OP-001", self.hgr._atoms["ATOM-PANGU-SERVE-09-OMNI-MULTISTREAM-FUSION"].kir_ids)
        self.assertIn("KIR-PANGU-OP-003", self.hgr._atoms["ATOM-PANGU-SERVE-09-OMNI-MULTISTREAM-FUSION"].kir_ids)

        kir_kb = KIRKnowledgeBase.load_or_default()
        k3 = kir_kb.get("KIR-PANGU-OP-003")
        self.assertIsNotNone(k3)
        self.assertIn("DirectL0CToUB(arch35_QK_CV_Path)", k3.canonical_transforms)
        self.assertIn("QResidentL0A_KBlockDoubleBuffer", k3.canonical_transforms)
        self.assertIn("CompareSelectDynamicThresholdPruning(ReduceSort50Pct_1.35x_E2E3Pct)", k3.canonical_transforms)

        # 3. KIR-level Top-3 retrieval on Ascend 950DT across all 6 flagship operator families
        kr = TangoHGRRetriever(kir_kb)
        for op, kws, exp_kir in (
            ("lightning_indexer", ("L0C", "UB", "Q_L0A", "K_double_buffer", "Compare", "Select", "pruning", "topk"), "KIR-PANGU-OP-003"),
            ("sparse_flash_attention", ("grouped_sfa", "4query", "bitmask", "dedup", "nz", "topk"), "KIR-PANGU-OP-001"),
            ("mhc", ("mhc", "3bf16", "sinkhorn", "L0C", "UB", "L1"), "KIR-PANGU-OP-004"),
            ("block_mx_quant", ("dual_axis", "32x32", "mxfp8", "ue8m0", "swiglu"), "KIR-PANGU-OP-006"),
            ("engram", ("engram", "pypto", "rmsnorm", "fixpipe"), "KIR-PANGU-OP-007"),
            ("moonep", ("moonep", "urma", "poison", "sentinel", "grad_reduce"), "KIR-PANGU-OP-008"),
        ):
            bundle = kr.retrieve(RetrievalQuery(op_name=op, bottlenecks=kws, context_text=" ".join(kws), arch_id="950DT"), top_k=3)
            top3 = [r.atom.atom_id for r in bundle.results]
            self.assertIn(exp_kir, top3, f"KIR 950DT query {op} missed {exp_kir}; got {top3}")

        # 4. All 26 openPangu flagship queries across Training (16), Serving (6), RL/Sandbox (4) hit Top-5
        full_queries = (
            ("openpangu_train", "openpangu_950_supernode", ("lego", "schedulebridge", "hetero_parallel", "encoder"), "ATOM-PANGU-TRAIN-01"),
            ("openpangu_train", "openpangu_950_supernode", ("hyper_fsdp", "hsdp", "pp1", "prefetch"), "ATOM-PANGU-TRAIN-02"),
            ("openpangu_train", "openpangu_950_supernode", ("mxfp8", "scale_policy", "monitor", "ue8m0"), "ATOM-PANGU-TRAIN-03"),
            ("openpangu_train", "openpangu_950_supernode", ("mxfp8", "directional", "allgather", "1.03125"), "ATOM-PANGU-TRAIN-04"),
            ("openpangu_train", "openpangu_950_supernode", ("mxfp4", "qat", "e2m1", "routed_expert"), "ATOM-PANGU-TRAIN-05"),
            ("openpangu_train", "openpangu_950_supernode", ("autofuse", "router_forward", "noaux_tc", "fp32_gating"), "ATOM-PANGU-TRAIN-06"),
            ("openpangu_train", "openpangu_950_supernode", ("muon", "newton_schulz", "whole_matrix", "owner"), "ATOM-PANGU-TRAIN-07"),
            ("openpangu_train", "openpangu_950_supernode", ("megamoe", "hmc", "fused_routed"), "ATOM-PANGU-TRAIN-08"),
            ("openpangu_train", "openpangu_950_supernode", ("engram", "d1shard", "symmetric_memory"), "ATOM-PANGU-TRAIN-09"),
            ("openpangu_train", "openpangu_950_supernode", ("mhc", "sinkhorn", "pre_post", "L0C_UB_L1"), "ATOM-PANGU-TRAIN-10"),
            ("openpangu_train", "openpangu_950_supernode", ("Lightning_Indexer", "L0C_UB", "Compare_Select", "Q_L0A", "K_double_buffer"), "ATOM-PANGU-TRAIN-11"),
            ("openpangu_train", "openpangu_950_supernode", ("ccu_sched", "ccu_ms", "aicpu_ts", "hccl_op_expansion_mode"), "ATOM-PANGU-TRAIN-12"),
            ("openpangu_train", "openpangu_950_supernode", ("kv_cp", "use_balance_kv", "head_tail", "512k"), "ATOM-PANGU-TRAIN-13"),
            ("openpangu_train", "openpangu_950_supernode", ("fastvit", "dp_data_balanced_rearrange", "lpt"), "ATOM-PANGU-TRAIN-14"),
            ("openpangu_train", "openpangu_950_supernode", ("mindio", "step_recovery", "uce", "ttp"), "ATOM-PANGU-TRAIN-15"),
            ("openpangu_train", "openpangu_950_supernode", ("hyper_dcp", "async_reshard", "checkpoint"), "ATOM-PANGU-TRAIN-16"),
            ("vllm_ascend", "vllm_ascend_910b2", ("fusionpool", "omni_proxy", "256", "kv_pool"), "ATOM-PANGU-SERVE-02"),
            ("vllm_ascend", "vllm_ascend_910b2", ("mome", "replay", "256", "rollback"), "ATOM-PANGU-SERVE-04"),
            ("vllm_ascend", "vllm_ascend_910b2", ("flexmoe", "800us", "d2h", "two_wave", "eplb"), "ATOM-PANGU-SERVE-06"),
            ("vllm_ascend", "vllm_ascend_910b2", ("w4a8c8", "517gb", "270gb", "kv_b_proj"), "ATOM-PANGU-SERVE-08"),
            ("vllm_ascend", "vllm_ascend_910b2", ("genrec", "beam_search", "sidlmhead", "128"), "ATOM-PANGU-SERVE-11"),
            ("vllm_ascend", "vllm_ascend_910b2", ("liteattention", "beam", "lse", "online_softmax"), "ATOM-PANGU-SERVE-12"),
            ("verl", "verl_910b2_rl", ("bulk", "tail", "heterogeneous_pd", "53.1"), "ATOM-PANGU-RL-01"),
            ("verl", "verl_910b2_rl", ("r6", "slow_trajectory", "migration", "lpt"), "ATOM-PANGU-RL-02"),
            ("verl", "verl_910b2_rl", ("asyncflow", "flexfetch", "flex_pool", "staleness"), "ATOM-PANGU-RL-07"),
            ("verl", "verl_910b2_rl", ("npu_sandbox", "oversubscription", "on_demand", "10x"), "ATOM-PANGU-RL-12"),
        )
        for fw, pid, terms, exp_prefix in full_queries:
            ret = self.hgr.retrieve(
                Query(fw, pid, None, terms, (), (), 5),
                _make_ctx(pid, 2 if "910b2" in pid else 16),
            )
            top5 = [h.atom_id for h in ret.hits]
            self.assertTrue(
                any(aid.startswith(exp_prefix) for aid in top5),
                f"Query {fw}/{terms} missed {exp_prefix}; got {top5}",
            )


if __name__ == "__main__":
    unittest.main()
