"""Unit and integration tests for AutoTango v4.4 AscendInfraBench Top-Solution 910B Knowledge Base."""
from __future__ import annotations

from dataclasses import replace
import html
import json
from pathlib import Path
import re
import tempfile
import unittest

from autotango import ASSETS_DIR, REPO_ROOT, sanitize_text
from autotango.kb.ascend_infra_top_ingestor import (
    ASCEND_INFRA_GUARDS,
    ASCEND_INFRA_KIR_PROVENANCE,
    ASCEND_INFRA_TECHNIQUE_SPECS,
    ASCEND_INFRA_TOP_ATOMS_SEED_PATH,
    ASCEND_INFRA_TOP_LESSONS_SEED_PATH,
    AscendInfraTopIngestor,
    KIR_ATOM_IDS_BRIDGE,
    build_ascend_infra_kir_atoms,
)
from autotango.kb.governance import evaluate_atom_maturity
from autotango.kb.kir import KIRKnowledgeBase, VALID_PROVENANCE_FAMILIES, kir_atom_to_gene
from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY,
    TrainingIngestor,
    load_lessons,
    load_profile,
)
from autotango.tests.training_fixtures import pair
from autotango.training.contracts import (
    LAYERS,
    Atom,
    Lesson,
    Plane,
    Posterior,
    Profile,
    Query,
    Topology,
    decode,
    digest,
    encode,
)
from autotango.training.framework_adapters import MindSpeedAdapter, TorchTitanNPUAdapter
from autotango.training.ports import Calibration, RunContext
from autotango.training.shadow_workloads import CASES
from autotango.training.storage import TrainingStore, safe_payload


def _make_950_ctx(profile: Profile, world_size: int = 16, backend: str = "python") -> RunContext:
    planes = (
        (Plane(0, "nd_fullmesh", (world_size,), world_size, 500, 200_000_000_000, "directed_link", ()),)
        if world_size <= 8
        else (
            Plane(0, "nd_fullmesh", (8,), 8, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (world_size // 8, 2), world_size, 2000, 100_000_000_000, "leaf_uplink", ()),
        )
    )
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"a5_{world_size}",
        arch="950DT",
        world_size=world_size,
        hbm_bytes=64_000_000_000,
        peak_flops_s=400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=planes,
    )
    return RunContext(
        run_id="run_v44_infra_top_kb",
        trial_id="trial_v44_0",
        context_id=digest([profile, topo]),
        profile=profile,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=44,
        backend=backend,  # type: ignore[arg-type]
    )


class TestAscendInfraTopSeedsAndGuards(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = AscendInfraTopIngestor()

    def test_eight_real_910b_techniques_persisted_offline_and_live_verified(self) -> None:
        self.assertEqual(len(ASCEND_INFRA_TECHNIQUE_SPECS), 8)
        atoms = self.ingestor.ingest(None)
        lessons = self.ingestor.lessons(None)
        self.assertEqual(len(atoms), 8)
        self.assertEqual(len(lessons), 8)
        # Strict idempotence
        self.assertEqual(atoms, self.ingestor.ingest(None))
        self.assertEqual(lessons, self.ingestor.lessons(None))

        expected_atom_ids = [s.atom_id for s in ASCEND_INFRA_TECHNIQUE_SPECS]
        expected_lesson_ids = [s.lesson_id for s in ASCEND_INFRA_TECHNIQUE_SPECS]
        self.assertEqual([a.atom_id for a in atoms], expected_atom_ids)
        self.assertEqual([l.lesson_id for l in lessons], expected_lesson_ids)
        self.assertEqual({a.layer for a in atoms}, set(LAYERS))

        kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        for atom, spec in zip(atoms, ASCEND_INFRA_TECHNIQUE_SPECS):
            self.assertEqual(decode(Atom, encode(atom)), atom)
            self.assertIsNotNone(safe_payload(atom))
            self.assertIn(spec.guard_id, atom.guards)
            self.assertIn(spec.guard_id, ASCEND_INFRA_GUARDS)
            self.assertIn(spec.guard_id, TRAINING_GUARD_REGISTRY)
            for t_code in spec.target_tasks:
                self.assertIn(t_code, atom.applies)
                self.assertIn(t_code, atom.triggers)
            self.assertEqual(atom.kir_ids, spec.kir_atom_ids)
            for kid in atom.kir_ids:
                self.assertIn(kid, kir_kb)

        for lesson, spec in zip(lessons, ASCEND_INFRA_TECHNIQUE_SPECS):
            self.assertEqual(lesson.status, "validated")
            self.assertEqual(decode(Lesson, encode(lesson)), lesson)
            self.assertIsNotNone(safe_payload(lesson))
            self.assertEqual(lesson.guard, spec.guard_id)
            self.assertIn(spec.atom_id, lesson.atom_ids)

        cov = self.ingestor.task_coverage()
        for code in ("T01", "T02", "T03", "T04", "T05", "T06"):
            self.assertGreaterEqual(len(cov[code]), 1, f"missing coverage for {code}")

        # Content-addressed TrainingStore roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            for a in atoms:
                self.assertEqual(store.get(store.put(a), Atom), a)
            for les in lessons:
                self.assertEqual(store.get(store.put(les), Lesson), les)

        # Pure offline isolation check without refs_v4
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_copy = tmp_p / "ascend_infra_top_atoms.json"
            l_copy = tmp_p / "ascend_infra_top_lessons.json"
            a_copy.write_bytes(ASCEND_INFRA_TOP_ATOMS_SEED_PATH.read_bytes())
            l_copy.write_bytes(ASCEND_INFRA_TOP_LESSONS_SEED_PATH.read_bytes())
            offline = AscendInfraTopIngestor(atoms_seed_path=a_copy, lessons_seed_path=l_copy)
            self.assertEqual(offline.ingest(None), atoms)
            self.assertEqual(offline.lessons(None), lessons)

        # Live refs_v4 AST & JSON anchor verification when present
        refs_dir = REPO_ROOT / "refs_v4"
        if (refs_dir / "MindSpeed").is_dir() and (refs_dir / "ascendinfrabench").is_dir():
            self.assertEqual(self.ingestor.ingest(refs=refs_dir), atoms)
            self.assertEqual(self.ingestor.lessons(refs=refs_dir), lessons)
            full_atoms = TrainingIngestor().ingest(refs=refs_dir)
            self.assertTrue({s.atom_id for s in ASCEND_INFRA_TECHNIQUE_SPECS}.issubset({a.atom_id for a in full_atoms}))

    def test_negative_validation_rejects_bad_guards_revisions_links_and_symlinks(self) -> None:
        base_atom = encode(self.ingestor.ingest()[0])
        base_lesson = encode(self.ingestor.lessons()[0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            p_guard = tmp_p / "bad_guard.json"
            p_guard.write_text(json.dumps({"atoms": [dict(base_atom, guards=["guard_unknown"])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                AscendInfraTopIngestor(atoms_seed_path=p_guard).ingest()

            bad_src = dict(base_atom["sources"][0], revision="deadbeef0000")
            p_rev = tmp_p / "bad_rev.json"
            p_rev.write_text(json.dumps({"atoms": [dict(base_atom, sources=[bad_src])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                AscendInfraTopIngestor(atoms_seed_path=p_rev).ingest()

            p_kir = tmp_p / "bad_kir.json"
            p_kir.write_text(json.dumps({"atoms": [dict(base_atom, kir_ids=["KIR-NONEXISTENT"])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                AscendInfraTopIngestor(atoms_seed_path=p_kir).ingest()

            p_ll = tmp_p / "bad_lesson.json"
            p_ll.write_text(
                json.dumps({"lessons": [dict(base_lesson, atom_ids=["ATOM-ASCEND-INFRA-99-MISSING"])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                AscendInfraTopIngestor(lessons_seed_path=p_ll).lessons()

            sym = tmp_p / "sym_atoms.json"
            sym.symlink_to(ASCEND_INFRA_TOP_ATOMS_SEED_PATH)
            with self.assertRaises(FileNotFoundError):
                AscendInfraTopIngestor(atoms_seed_path=sym).ingest()

    def test_all_eight_910b_950dt_guards_pass_valid_baselines_and_reject_antipatterns(self) -> None:
        self.assertEqual(len(ASCEND_INFRA_GUARDS), 8)
        f_pair, _ = pair()
        ms_fsir = MindSpeedAdapter().normalize({}, _make_950_ctx(load_profile("ms_v3_moe"), world_size=16))
        tt_fsir = TorchTitanNPUAdapter().normalize({}, _make_950_ctx(load_profile("tt_v4_graph"), world_size=16))
        case_fsirs = [c.prepare(42)[0].fsir for c in CASES]

        for g_name, g_fn in ASCEND_INFRA_GUARDS.items():
            self.assertTrue(g_fn(f_pair), f"{g_name} rejected pair baseline")
            self.assertTrue(g_fn(ms_fsir), f"{g_name} rejected MindSpeed 950DT baseline")
            self.assertTrue(g_fn(tt_fsir), f"{g_name} rejected TorchTitan 950DT baseline")
            for idx, cf in enumerate(case_fsirs):
                self.assertTrue(g_fn(cf), f"{g_name} rejected 910B2 shadow case {CASES[idx].code}")

        # 1. RoPE cache version/stream/inference & odd head_dim guard
        g1 = ASCEND_INFRA_GUARDS["guard_infra_rope_cache_version_and_zerocopy"]
        self.assertFalse(g1(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("rope_global_unversioned_cache",)))))
        self.assertFalse(g1(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("rope_cross_stream_unsafe_cache",)))))
        self.assertFalse(g1(replace(ms_fsir, workload=replace(ms_fsir.workload, hidden=96, heads=32))))

        # 2. In-place _foreach_mul_ grad clip guard
        g2 = ASCEND_INFRA_GUARDS["guard_infra_inplace_grad_clip_foreach_scale"]
        self.assertFalse(g2(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("grad_clip_ephemeral_copy_loop",)))))
        self.assertFalse(g2(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("inplace_clip_distinct_dst_overwrite",)))))

        # 3. Multi-tensor list-batched AdamW guard
        g3 = ASCEND_INFRA_GUARDS["guard_infra_multi_tensor_batch_adamw"]
        self.assertFalse(g3(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("per_param_single_list_fused_adamw",)))))
        self.assertFalse(
            g3(
                replace(
                    tt_fsir,
                    sched=replace(tt_fsir.sched, optimizer="muon"),
                    options=replace(tt_fsir.options, virtual_optimizer=True),
                )
            )
        )

        # 4. Native npu_vocab_cross_entropy TP==1 / <=200000 rows / int64 bounds guard
        g4 = ASCEND_INFRA_GUARDS["guard_infra_npu_vocab_cross_entropy_bounds"]
        self.assertFalse(g4(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("npu_vocab_ce_with_tp_gt_1",)))))
        self.assertFalse(g4(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("npu_vocab_ce_int32_or_oob_target",)))))
        self.assertFalse(
            g4(
                replace(
                    ms_fsir,
                    parallel=replace(ms_fsir.parallel, tp=2),
                    graph=replace(ms_fsir.graph, passes=("npu_vocab_cross_entropy_strict_tp1",)),
                )
            )
        )
        self.assertFalse(
            g4(
                replace(
                    ms_fsir,
                    sched=replace(ms_fsir.sched, micro_tokens=204_800),
                    graph=replace(ms_fsir.graph, passes=("npu_vocab_cross_entropy_strict_tp1",)),
                )
            )
        )

        # 5. Cross-TP-rank synchronized gc.collect() boundary guard
        g5 = ASCEND_INFRA_GUARDS["guard_infra_tp_sync_gc_boundary"]
        self.assertFalse(g5(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("async_rank_skewed_auto_gc",)))))
        self.assertFalse(g5(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("per_microbatch_full_gc_collect",)))))

        # 6. Megatron DDP pp_rank > 0 overlap_param_gather bucketing guard
        g6 = ASCEND_INFRA_GUARDS["guard_infra_ddp_pp_overlap_param_gather_bucketing"]
        self.assertFalse(
            g6(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("ddp_disable_bucketing_pp_gt_0_with_param_gather",))))
        )
        self.assertFalse(
            g6(
                replace(
                    ms_fsir,
                    parallel=replace(ms_fsir.parallel, pp=1),
                    graph=replace(ms_fsir.graph, passes=("require_pp_param_gather_buckets",)),
                )
            )
        )

        # 7. E2E fast_exit checkpoint fsync / rank barrier / stdio flush guard
        g7 = ASCEND_INFRA_GUARDS["guard_infra_e2e_fast_exit_checkpoint_and_log_flush"]
        self.assertFalse(g7(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("fast_exit_before_checkpoint_fsync",)))))
        self.assertFalse(g7(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("fast_exit_without_rank_barrier",)))))

        # 8. T06 fused AscendC/TileLang AdamW + float-free init + zstd checkpoint continuity guard
        g8 = ASCEND_INFRA_GUARDS["guard_infra_t06_fused_adamw_init_zstd_continuity"]
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("runtime_jit_compile_during_benchmark",)))))
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("bf16_truncation_no_rne_writeback",)))))
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("lossy_ckpt_drop_fp32_master_or_moments",)))))
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("double_count_tied_embedding_grad_norm",)))))


class TestV3TangoKIRBridgeAndV4TrainingHGRRecall(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.atoms = TrainingIngestor().ingest(None)
        cls.lessons = load_lessons()
        cls.kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        cls.default_hgr = TrainingHGR()
        cls.full_hgr = TrainingHGR(cls.atoms, cls.lessons, cls.kir_kb)
        cls.ms_950_ctx = _make_950_ctx(load_profile("ms_v3_moe"), world_size=16)
        cls.tt_950_ctx = _make_950_ctx(load_profile("tt_v4_graph"), world_size=16)
        cls.case_ctx = {c.code: c.prepare(42)[1] for c in CASES}

    def test_v3_tango_kir_kernel_primitives_bridge(self) -> None:
        self.assertIn(ASCEND_INFRA_KIR_PROVENANCE, VALID_PROVENANCE_FAMILIES)
        self.assertEqual(
            evaluate_atom_maturity(trials=0, wins=0, source_family=ASCEND_INFRA_KIR_PROVENANCE),
            "L2_DRAFT",
        )
        kir_atoms = build_ascend_infra_kir_atoms()
        self.assertEqual(len(kir_atoms), 3)
        self.assertIn(
            "KIR-ASCEND-INFRA-FUSED-CLIP-ADAMW-BF16-WRITEBACK",
            KIR_ATOM_IDS_BRIDGE["ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK"],
        )

        for ka in kir_atoms:
            self.assertIn(ka.atom_id, self.kir_kb)
            self.assertTrue(ka.semantic_signature.matches_platform("910B2"))
            self.assertTrue(ka.semantic_signature.matches_platform("950DT"))
            self.assertEqual(set(ka.projections.keys()), {"tilelang", "triton", "ascend_npu_ir"})
            bridged_gene = kir_atom_to_gene(ka)
            self.assertEqual(bridged_gene.gene_id, ka.atom_id)

        # Verify v3 TangoHGRRetriever operator-level recall for T06 fused vector kernel
        v3_ret = TangoHGRRetriever(self.kir_kb)
        bundle = v3_ret.retrieve(
            RetrievalQuery(
                op_name="FusedClipAdamWBF16Writeback",
                archetype="elementwise",
                bottlenecks=("MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT"),
                arch_id="910B2",
                context_text="single pass clip fp32 adamw rne bf16 writeback precompiled zero jit",
            ),
            top_k=5,
        )
        self.assertIn(
            "KIR-ASCEND-INFRA-FUSED-CLIP-ADAMW-BF16-WRITEBACK",
            [r.atom.atom_id for r in bundle.results],
        )

    def test_t01_to_t06_keyword_queries_precisely_recall_all_eight_atoms_in_default_offline_hgr(self) -> None:
        infra_ids = {a.atom_id for a in self.atoms if a.atom_id.startswith("ATOM-ASCEND-INFRA-")}
        infra_ll_ids = {l.lesson_id for l in self.lessons if l.lesson_id.startswith("LL-ASCEND-INFRA-")}
        self.assertEqual(len(infra_ids), 8)
        self.assertEqual(len(infra_ll_ids), 8)

        query_matrix = (
            # (task_code, framework, terms, expected_atom_id, expected_lesson_id, expected_guard)
            (
                "T01",
                "mindspeed",
                ("T01", "rope", "cos_sin", "t_pass", "zero_copy"),
                "ATOM-ASCEND-INFRA-01-ROPE-CONST-CACHE-ZEROCOPY",
                "LL-ASCEND-INFRA-001",
                "guard_infra_rope_cache_version_and_zerocopy",
            ),
            (
                "T03",
                "mindspeed",
                ("T03", "rope_cache", "elide_cat", "full_head_dim"),
                "ATOM-ASCEND-INFRA-01-ROPE-CONST-CACHE-ZEROCOPY",
                "LL-ASCEND-INFRA-001",
                "guard_infra_rope_cache_version_and_zerocopy",
            ),
            (
                "T02",
                "mindspeed",
                ("T02", "grad_clip", "foreach_mul", "multi_tensor_scale"),
                "ATOM-ASCEND-INFRA-02-INPLACE-FOREACH-GRAD-CLIP-SCALE",
                "LL-ASCEND-INFRA-002",
                "guard_infra_inplace_grad_clip_foreach_scale",
            ),
            (
                "T01",
                "mindspeed",
                ("T01", "fused_adamw", "batch_compatible_params", "group_tensors_by_device_and_dtype"),
                "ATOM-ASCEND-INFRA-03-MULTI-TENSOR-BATCH-FUSED-ADAMW",
                "LL-ASCEND-INFRA-003",
                "guard_infra_multi_tensor_batch_adamw",
            ),
            (
                "T05",
                "mindspeed",
                ("T05", "npu_vocab_cross_entropy", "unsharded_tp1_vocab", "max_rows_200000"),
                "ATOM-ASCEND-INFRA-04-NPU-VOCAB-CROSS-ENTROPY",
                "LL-ASCEND-INFRA-004",
                "guard_infra_npu_vocab_cross_entropy_bounds",
            ),
            (
                "T02",
                "mindspeed",
                ("T02", "gc_collect", "tp_sync_gc", "full_gc_jitter"),
                "ATOM-ASCEND-INFRA-05-TP-SYNC-GC-COLLECT-ALIGNMENT",
                "LL-ASCEND-INFRA-005",
                "guard_infra_tp_sync_gc_boundary",
            ),
            (
                "T04",
                "mindspeed",
                ("T04", "overlap_param_gather", "pp_rank_gt_0", "ddp_bucketing"),
                "ATOM-ASCEND-INFRA-06-DDP-PP-RANK-BUCKET-PREFETCH-FIX",
                "LL-ASCEND-INFRA-006",
                "guard_infra_ddp_pp_overlap_param_gather_bucketing",
            ),
            (
                "T01",
                "mindspeed",
                ("T01", "fast_exit", "e2e_wall_time", "checkpoint_fsync_guard"),
                "ATOM-ASCEND-INFRA-07-E2E-FAST-EXIT-SAFE-FLUSH",
                "LL-ASCEND-INFRA-007",
                "guard_infra_e2e_fast_exit_checkpoint_and_log_flush",
            ),
            (
                "T06",
                "open_build",
                ("T06", "ascendc", "tilelang", "clip_adamw_bf16_writeback", "splitmix64", "zstd"),
                "ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK",
                "LL-ASCEND-INFRA-008",
                "guard_infra_t06_fused_adamw_init_zstd_continuity",
            ),
        )

        for code, fw, terms, exp_aid, exp_ll, exp_guard in query_matrix:
            for hgr_label, hgr in (("default_offline", self.default_hgr), ("full_kir", self.full_hgr)):
                for ctx_label, ctx in (("910B2", self.case_ctx[code]), ("950DT", self.ms_950_ctx)):
                    with self.subTest(code=code, hgr=hgr_label, arch=ctx_label, expected=exp_aid):
                        q = Query(
                            framework=fw,
                            profile=code if fw == "open_build" else ctx.profile.id,
                            layer=None,
                            terms=terms,
                            signals=("dense_pretrain",),
                            dead_ends=(),
                            top_k=4,
                        )
                        ret = hgr.retrieve(q, ctx)
                        self.assertGreaterEqual(len(ret.hits), 1)
                        self.assertEqual(ret.hits[0].atom_id, exp_aid)
                        self.assertIn(exp_ll, ret.hits[0].lesson_ids)
                        self.assertIn(exp_guard, ret.guard_ids)

        # Verify soft negative discount (0.5x), hard taboo removal, and V1 maturity cap on T06 atom
        q_t06 = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="kir",
            terms=("T06", "ascendc", "zstd", "splitmix64"),
            signals=(),
            dead_ends=(),
            top_k=5,
        )
        clean_hit = self.full_hgr.retrieve(q_t06, self.ms_950_ctx).hits[0]
        self.assertEqual(clean_hit.atom_id, "ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK")
        self.assertEqual(clean_hit.penalty, 1.0)

        soft_ret = self.full_hgr.retrieve(
            replace(q_t06, dead_ends=("runtime_jit_compile_in_scored_window",)),
            self.ms_950_ctx,
        )
        soft_hit = next(
            h for h in soft_ret.hits if h.atom_id == "ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK"
        )
        self.assertEqual(soft_hit.penalty, 0.5)
        self.assertAlmostEqual(soft_hit.score, clean_hit.score * 0.5, places=5)

        hard_ret = self.full_hgr.retrieve(
            replace(q_t06, dead_ends=("hard:runtime_jit_compile_in_scored_window",)),
            self.ms_950_ctx,
        )
        self.assertNotIn(
            "ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK",
            {h.atom_id for h in hard_ret.hits},
        )

        # V1 virtual posterior never exceeds L1_PATTERN (LL-TRAIN-004)
        isolated_hgr = TrainingHGR()
        isolated_hgr.refresh(
            (),
            (
                Posterior(
                    atom_id="ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK",
                    scope_id="ms_v3_moe",
                    level="V1",
                    trials=20,
                    wins=20,
                    maturity="L4_STANDARD",
                    receipt_ids=(),
                ),
            ),
        )
        capped_hit = isolated_hgr.retrieve(q_t06, self.ms_950_ctx).hits[0]
        self.assertEqual(capped_hit.maturity, "L1_PATTERN")

        # Bare 24/24 catalogue task-code Top-1 invariant remains 100% intact
        for stage, count in (("T", 6), ("R", 5), ("S", 13)):
            for idx in range(1, count + 1):
                code = f"{stage}{idx:02d}"
                q_bare = Query("mindspeed", "ms_v3_moe", None, (code,), (), (), 1)
                top1 = self.full_hgr.retrieve(q_bare, self.ms_950_ctx).hits[0]
                self.assertTrue(top1.atom_id.startswith("ATOM-GPU2ASCEND-"), f"{code} broke catalogue Top-1: {top1}")


class TestZeroSecretsAndZeroUpstreamCodeCopy(unittest.TestCase):
    def test_zero_secrets_and_zero_official_patch_code_copied(self) -> None:
        deliverables = (
            ASCEND_INFRA_TOP_ATOMS_SEED_PATH,
            ASCEND_INFRA_TOP_LESSONS_SEED_PATH,
            REPO_ROOT / "autotango" / "kb" / "ascend_infra_top_ingestor.py",
        )
        for path in deliverables:
            self.assertTrue(path.is_file(), f"missing deliverable {path}")
            self.assertFalse(path.is_symlink(), f"symlink forbidden: {path}")
            raw_text = path.read_text(encoding="utf-8")
            self.assertEqual(sanitize_text(raw_text), raw_text, f"unsanitized text in {path.name}")
            if path.suffix == ".json":
                safe_payload(json.loads(raw_text))

            # Ensure no git diff markers or copied upstream patch headers appear anywhere
            for forbidden_marker in (
                "diff --git",
                "@@ -",
                "_mindspeed_rotary_cos_sin",
                "_cached_rotary_cos_sin",
                "release_rank_after_training",
                "MS_LLM_FAST_EXIT",
                "MINDSPEED_QWEN3_BENCHMARK_FAST_EXIT",
                "OPENBUILD_CHECKPOINT_ENCODING=zstd-byte-shuffle-v1",
                "vocab_parallel_cross_entropy_wrapper",
            ):
                self.assertNotIn(forbidden_marker, raw_text, f"copied patch symbol {forbidden_marker} in {path.name}")

        # Cross-check against read-only HTML run dumps when present: no non-trivial patch line copied
        runs_dir = REPO_ROOT / "refs_v4" / "ascendinfrabench" / "astra_t01_t06_runs"
        if runs_dir.is_dir():
            patch_lines = set()
            for html_path in sorted(runs_dir.glob("*.html")):
                txt = html_path.read_text(encoding="utf-8", errors="replace")
                clean = html.unescape(re.sub(r"<[^>]+>", "\n", txt))
                for ln in clean.splitlines():
                    s = ln.strip()
                    if s.startswith("+") and not s.startswith("+++"):
                        code_line = s[1:].strip()
                        if len(code_line) >= 42 and not code_line.startswith(("#", '"""', "from ", "import ")):
                            patch_lines.add(code_line)

            combined_deliverables = "\n".join(p.read_text(encoding="utf-8") for p in deliverables)
            for pl in patch_lines:
                self.assertNotIn(pl, combined_deliverables, f"verbatim official patch line found: {pl[:60]}")


if __name__ == "__main__":
    unittest.main()
