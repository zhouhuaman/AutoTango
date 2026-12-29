"""Unit and integration tests for AutoTango v5.0 Ascend Serving Ecosystem Knowledge Base (S01-S13)."""
from __future__ import annotations

from dataclasses import replace
import html
import json
from pathlib import Path
import re
import tempfile
import unittest

from autotango import ASSETS_DIR, REPO_ROOT, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.serving_ecosystem_ingestor import (
    ALL_SERVING_KNOWN_GUARDS,
    DEFAULT_LEADERBOARD_PATH,
    DEFAULT_SERVING_SUMMARY_PATH,
    SERVING_ECOSYSTEM_ATOMS_SEED_PATH,
    SERVING_ECOSYSTEM_FAMILIES,
    SERVING_ECOSYSTEM_GUARDS,
    SERVING_ECOSYSTEM_LESSONS_SEED_PATH,
    SERVING_TASK_CODES,
    ServingEcosystemIngestor,
)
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


def _make_ctx(
    profile: Profile,
    arch: str = "950DT",
    world_size: int = 16,
    backend: str = "python",
) -> RunContext:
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
        topology_id=f"serve_{arch.lower()}_{world_size}",
        arch=arch,
        world_size=world_size,
        hbm_bytes=64_000_000_000,
        peak_flops_s=376_000_000_000_000 if "910" in arch else 400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=planes,
    )
    prof = replace(profile, arch=arch)
    return RunContext(
        run_id="run_v50_serving_kb",
        trial_id="trial_v50_0",
        context_id=digest([prof, topo]),
        profile=prof,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=50,
        backend=backend,  # type: ignore[arg-type]
    )


class TestServingEcosystemSeedsAndDistillation(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = ServingEcosystemIngestor()

    def test_atoms_lessons_counts_contracts_offline_and_live_verification(self) -> None:
        atoms = self.ingestor.ingest(None)
        lessons = self.ingestor.lessons(None)
        self.assertGreaterEqual(len(atoms), 36)
        self.assertEqual(len(atoms), 42)
        self.assertGreaterEqual(len(lessons), 14)
        self.assertEqual(len(lessons), 16)

        # Strict idempotence
        self.assertEqual(atoms, self.ingestor.ingest(None))
        self.assertEqual(lessons, self.ingestor.lessons(None))

        atom_ids = [a.atom_id for a in atoms]
        self.assertEqual(len(atom_ids), len(set(atom_ids)))
        self.assertTrue(all(aid.startswith("ATOM-SERVING-") for aid in atom_ids))
        self.assertEqual({a.layer for a in atoms}, set(LAYERS))

        kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        for atom in atoms:
            self.assertEqual(decode(Atom, encode(atom)), atom)
            self.assertIsNotNone(safe_payload(atom))
            for g in atom.guards:
                self.assertIn(g, SERVING_ECOSYSTEM_GUARDS)
                self.assertIn(g, TRAINING_GUARD_REGISTRY)
            for kid in atom.kir_ids:
                self.assertIn(kid, kir_kb, f"unknown KIR primitive {kid} in {atom.atom_id}")

        lesson_ids = [l.lesson_id for l in lessons]
        self.assertEqual(len(lesson_ids), len(set(lesson_ids)))
        self.assertTrue(all(lid.startswith("LL-SERVING-") for lid in lesson_ids))
        for les in lessons:
            self.assertEqual(les.status, "validated")
            self.assertEqual(decode(Lesson, encode(les)), les)
            self.assertIsNotNone(safe_payload(les))
            self.assertIn(les.guard, SERVING_ECOSYSTEM_GUARDS)
            self.assertGreaterEqual(len(les.atom_ids), 1)
            self.assertGreaterEqual(len(les.evidence_ids), 1)

        # 6 technical families & 3 serving frameworks coverage
        fam_cov = self.ingestor.family_coverage()
        self.assertEqual(tuple(fam_cov.keys()), SERVING_ECOSYSTEM_FAMILIES)
        for fam, ids in fam_cov.items():
            self.assertGreaterEqual(len(ids), 5, f"insufficient atoms in family {fam}")

        fw_cov = self.ingestor.framework_coverage()
        self.assertGreaterEqual(len(fw_cov["sglang"]), 35)
        self.assertGreaterEqual(len(fw_cov["vllm_ascend"]), 35)
        self.assertGreaterEqual(len(fw_cov["open_build"]), 8)

        # Full S01..S13 13-task coverage & task pattern distillation
        task_cov = self.ingestor.task_coverage()
        self.assertEqual(tuple(task_cov.keys()), SERVING_TASK_CODES)
        for code in SERVING_TASK_CODES:
            self.assertGreaterEqual(len(task_cov[code]), 5, f"insufficient coverage for {code}")

        patterns = self.ingestor.tasks()
        self.assertEqual(len(patterns), 13)
        self.assertEqual(tuple(p.code for p in patterns), SERVING_TASK_CODES)
        by_code = {p.code: p for p in patterns}
        self.assertGreater(by_code["S10"].peak_speedup, 2.6)
        self.assertGreater(by_code["S01"].peak_speedup, 2.2)
        self.assertGreater(by_code["S02"].peak_speedup, 1.49)
        self.assertGreater(by_code["S12"].peak_speedup, 1.44)
        self.assertTrue(by_code["S05"].has_floor)
        self.assertTrue(by_code["S06"].has_floor)
        self.assertTrue(by_code["S09"].has_floor)
        for p in patterns:
            self.assertGreaterEqual(len(p.atom_ids), 5)
            self.assertGreaterEqual(len(p.lesson_ids), 2)
            self.assertGreaterEqual(len(p.guard_ids), 2)

        # Content-addressed TrainingStore roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            for a in atoms:
                self.assertEqual(store.get(store.put(a), Atom), a)
            for les in lessons:
                self.assertEqual(store.get(store.put(les), Lesson), les)

        # Pure offline resilience without refs_v4
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_copy = tmp_p / "serving_ecosystem_atoms.json"
            l_copy = tmp_p / "serving_ecosystem_lessons.json"
            a_copy.write_bytes(SERVING_ECOSYSTEM_ATOMS_SEED_PATH.read_bytes())
            l_copy.write_bytes(SERVING_ECOSYSTEM_LESSONS_SEED_PATH.read_bytes())
            offline = ServingEcosystemIngestor(atoms_seed_path=a_copy, lessons_seed_path=l_copy)
            self.assertEqual(offline.ingest(None), atoms)
            self.assertEqual(offline.lessons(None), lessons)

            if DEFAULT_SERVING_SUMMARY_PATH.is_file() and DEFAULT_LEADERBOARD_PATH.is_file():
                import autotango.kb.serving_ecosystem_ingestor as mod

                orig_sum, orig_lb = mod.DEFAULT_SERVING_SUMMARY_PATH, mod.DEFAULT_LEADERBOARD_PATH
                try:
                    mod.DEFAULT_SERVING_SUMMARY_PATH = tmp_p / "missing_summary.json"
                    mod.DEFAULT_LEADERBOARD_PATH = tmp_p / "missing_leaderboard.json"
                    offline_patterns = offline.tasks()
                finally:
                    mod.DEFAULT_SERVING_SUMMARY_PATH = orig_sum
                    mod.DEFAULT_LEADERBOARD_PATH = orig_lb
                self.assertEqual(offline_patterns, patterns)

        # Live refs_v4 AST & JSON anchor verification when present
        refs_dir = REPO_ROOT / "refs_v4"
        if (
            (refs_dir / "vllm-ascend").is_dir()
            and (refs_dir / "sglang").is_dir()
            and (refs_dir / "ascendinfrabench").is_dir()
        ):
            self.assertEqual(self.ingestor.ingest(refs=refs_dir), atoms)
            self.assertEqual(self.ingestor.lessons(refs=refs_dir), lessons)

    def test_negative_validation_rejects_bad_guards_revisions_kir_links_and_symlinks(self) -> None:
        base_atom = encode(self.ingestor.ingest()[0])
        base_lesson = encode(self.ingestor.lessons()[0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            # 1. Unknown guard rejected
            p_guard = tmp_p / "bad_guard.json"
            p_guard.write_text(json.dumps({"atoms": [dict(base_atom, guards=["guard_nonexistent"])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ServingEcosystemIngestor(atoms_seed_path=p_guard).ingest()

            # 2. Tampered source revision rejected
            bad_src = dict(base_atom["sources"][0], revision="0000deadbeef")
            p_rev = tmp_p / "bad_rev.json"
            p_rev.write_text(json.dumps({"atoms": [dict(base_atom, sources=[bad_src])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ServingEcosystemIngestor(atoms_seed_path=p_rev).ingest()

            # 3. Unknown KIR leaf ID rejected
            p_kir = tmp_p / "bad_kir.json"
            p_kir.write_text(json.dumps({"atoms": [dict(base_atom, kir_ids=["KIR-DOES-NOT-EXIST"])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ServingEcosystemIngestor(atoms_seed_path=p_kir).ingest()

            # 4. Dangling internal ATOM-SERVING-* link rejected
            bad_link = {
                "src": base_atom["atom_id"],
                "dst": "ATOM-SERVING-GRAPH-99-MISSING",
                "kind": "binds",
                "rule": "test_rule",
            }
            p_lnk = tmp_p / "bad_link.json"
            p_lnk.write_text(json.dumps({"atoms": [dict(base_atom, links=[bad_link])]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ServingEcosystemIngestor(atoms_seed_path=p_lnk).ingest()

            # 5. Lesson binding nonexistent atom_id rejected
            p_ll = tmp_p / "bad_lesson.json"
            p_ll.write_text(
                json.dumps({"lessons": [dict(base_lesson, atom_ids=["ATOM-SERVING-SLO-99-MISSING"])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ServingEcosystemIngestor(lessons_seed_path=p_ll).lessons()

            # 6. Symlink seed files rejected
            sym_a = tmp_p / "sym_serving_atoms.json"
            sym_a.symlink_to(SERVING_ECOSYSTEM_ATOMS_SEED_PATH)
            with self.assertRaises(FileNotFoundError):
                ServingEcosystemIngestor(atoms_seed_path=sym_a).ingest()


class TestServingEcosystemGuardsExecution(unittest.TestCase):
    def test_all_sixteen_serving_guards_pass_valid_baselines_and_reject_antipatterns(self) -> None:
        self.assertEqual(len(SERVING_ECOSYSTEM_GUARDS), 16)
        f_pair, _ = pair()
        ms_fsir = MindSpeedAdapter().normalize({}, _make_ctx(load_profile("ms_v3_moe"), world_size=16))
        tt_fsir = TorchTitanNPUAdapter().normalize({}, _make_ctx(load_profile("tt_v4_graph"), world_size=16))
        case_fsirs = [c.prepare(42)[0].fsir for c in CASES]

        for g_name, g_fn in ALL_SERVING_KNOWN_GUARDS.items():
            self.assertTrue(g_fn(f_pair), f"{g_name} rejected pair baseline")
            self.assertTrue(g_fn(ms_fsir), f"{g_name} rejected MindSpeed 950DT baseline")
            self.assertTrue(g_fn(tt_fsir), f"{g_name} rejected TorchTitan 950DT baseline")
        for g_name, g_fn in SERVING_ECOSYSTEM_GUARDS.items():
            for idx, cf in enumerate(case_fsirs):
                self.assertTrue(g_fn(cf), f"{g_name} rejected 910B2 shadow case {CASES[idx].code}")

        # 1. ACLGraph bucket & breakable capture guard
        g1 = SERVING_ECOSYSTEM_GUARDS["guard_serving_aclgraph_bucket_and_breakable_capture"]
        self.assertFalse(g1(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("aclgraph_monolithic_unsplit_pa",)))))
        self.assertFalse(g1(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("aclgraph_unbounded_linear_buckets_256",)))))
        self.assertFalse(
            g1(
                replace(
                    tt_fsir,
                    graph=replace(tt_fsir.graph, ep_overlap="auto"),
                    options=replace(tt_fsir.options, precompiled=True),
                )
            )
        )

        # 2. Async replay & zero-overhead overlap scheduler guard
        g2 = SERVING_ECOSYSTEM_GUARDS["guard_serving_async_replay_and_overlap_scheduler"]
        self.assertFalse(g2(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("per_token_npu_synchronize_decode",)))))
        self.assertFalse(g2(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("undrained_async_graph_update_error",)))))
        self.assertFalse(g2(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("cpu_mirror_override_spec_verify_len",)))))

        # 3. FIA / PagedAttention layout & runtime shapes guard
        g3 = SERVING_ECOSYSTEM_GUARDS["guard_serving_fia_paged_attention_layout_and_shapes"]
        self.assertFalse(g3(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("force_paged_decode_on_prefill_extend",)))))
        self.assertFalse(g3(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("per_layer_d2h_pa_runtime_shape_sync",)))))
        self.assertFalse(g3(replace(ms_fsir, workload=replace(ms_fsir.workload, hidden=100, heads=32))))

        # 4. Fused qkv_rmsnorm_rope FP32 precision & even head_dim guard
        g4 = SERVING_ECOSYSTEM_GUARDS["guard_serving_fused_qkv_rmsnorm_rope_precision"]
        self.assertFalse(g4(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("qknorm_bf16_variance_no_fp32",)))))
        self.assertFalse(g4(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("rope_neox_interleaved_stride_mismatch",)))))
        self.assertFalse(g4(replace(ms_fsir, workload=replace(ms_fsir.workload, hidden=96, heads=32))))

        # 5. allocator_npu boundary-only & memory_pool_npu lazy zero guard
        g5 = SERVING_ECOSYSTEM_GUARDS["guard_serving_npu_allocator_boundary_and_lazy_zero"]
        self.assertFalse(g5(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("eager_per_step_kv_page_zero_memset",)))))
        self.assertFalse(g5(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("unconditional_decode_page_alloc_every_token",)))))

        # 6. Chunked prefill & coalescer bounds guard
        g6 = SERVING_ECOSYSTEM_GUARDS["guard_serving_chunked_prefill_and_coalescer_bounds"]
        self.assertFalse(g6(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("unbounded_prefill_chunk_16k",)))))
        self.assertFalse(g6(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("micro_prefill_chunk_lt_256_cube_starve",)))))

        # 7. S05 short-first mixed wave 3-floor guard
        g7 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s05_mixed_short_first_three_floors"]
        self.assertFalse(g7(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("unbounded_short_preempt_long_e2e_starvation",)))))
        self.assertFalse(g7(replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="s05_starve_16k_long_wave"))))

        # 8. S09 15-metric generalist zero-regression guard
        g8 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s09_15metric_generalist_non_regression"]
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("hardcoded_single_regime_knob_override",)))))
        self.assertFalse(g8(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("s09_submetric_below_0p95_floor",)))))

        # 9. S06 RadixAttention alignment & independent >=0.95x bypass guard
        g9 = SERVING_ECOSYSTEM_GUARDS["guard_serving_radix_prefix_alignment_and_independent_floor"]
        self.assertFalse(g9(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("radix_subpage_unaligned_split_evict",)))))
        self.assertFalse(g9(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("radix_deep_scan_no_zero_hit_bypass",)))))

        # 10. S10 Qwen3-14B 2-NPU DP2 over TP2 guard
        g10 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s10_2npu_14b_dp2_over_tp2"]
        self.assertFalse(g10(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("force_tp2_qwen3_14b_on_2x64gb_910b",)))))
        self.assertFalse(g10(replace(ms_fsir, parallel=replace(ms_fsir.parallel, tp=3))))

        # 11. S11 Qwen3-30B-A3B MoE 2-NPU EP/DP/TP topology guard
        g11 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s11_moe_30b_ep_tp_dp_topology"]
        self.assertFalse(g11(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("replicate_60gb_moe_dp2_single_card_oom",)))))
        self.assertFalse(
            g11(
                replace(
                    ms_fsir,
                    workload=replace(ms_fsir.workload, experts=128),
                    parallel=replace(ms_fsir.parallel, ep=3),
                    options=replace(ms_fsir.options, expert_shard=3),
                )
            )
        )

        # 12. S11 EPLB 4-domain shift & <=16-AIV comm quota guard
        g12 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s11_eplb_4domain_shift_and_aiv_quota"]
        self.assertFalse(g12(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("static_moe_placement_under_4domain_shift",)))))
        self.assertFalse(g12(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("aiv_64_busy_wait_comm",)))))

        # 13. S12 LFM2.5 short-conv state slot isolation guard
        g13 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s12_lfm25_short_conv_state_isolation"]
        self.assertFalse(g13(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("lfm25_decode_full_seq_reconv_no_slot_pool",)))))
        self.assertFalse(g13(replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="conv_bleed_across_docs"))))

        # 14. S12 LFM2.5 hybrid RoPE, RNE slot reorder, & (B, C, x) TP shard guard
        g14 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s12_lfm25_hybrid_rope_and_slot_reorder"]
        self.assertFalse(g14(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("lfm25_misroute_conv_vs_gqa_layer_cache",)))))
        self.assertFalse(
            g14(
                replace(
                    ms_fsir,
                    workload=replace(ms_fsir.workload, model="lfm25_1p2b", hidden=1538),
                    parallel=replace(ms_fsir.parallel, tp=2),
                )
            )
        )

        # 15. S13 speculative concurrency gate & optimistic seq-len rollback guard
        g15 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s13_speculative_concurrency_and_rollback"]
        self.assertFalse(g15(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("unconditional_spec_decode_at_high_batch_c64",)))))
        self.assertFalse(g15(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("spec_reject_missing_optimistic_seqlen_rollback",)))))

        # 16. S13 OpenBuild 6-regime offline server contract guard
        g16 = SERVING_ECOSYSTEM_GUARDS["guard_serving_s13_openbuild_6regime_offline_contract"]
        self.assertFalse(g16(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("openbuild_serial_http_request_lock",)))))
        self.assertFalse(g16(replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("openbuild_runtime_network_or_jit_stall",)))))


class TestS01ToS13ServingHGRRetrieval(unittest.TestCase):
    """Verify S01-S13 keyword recall, lesson/guard binding, penalties, and catalogue non-regression."""

    @classmethod
    def setUpClass(cls) -> None:
        base_atoms = TrainingIngestor().ingest(None)
        base_lessons = load_lessons()
        serving_ing = ServingEcosystemIngestor()
        cls.serving_atoms = serving_ing.ingest(None)
        cls.serving_lessons = serving_ing.lessons(None)
        cls.kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)

        cls.standalone_hgr = TrainingHGR(cls.serving_atoms, cls.serving_lessons, cls.kir_kb)
        cls.merged_hgr = TrainingHGR(
            [*base_atoms, *cls.serving_atoms],
            [*base_lessons, *cls.serving_lessons],
            cls.kir_kb,
        )
        cls.ctx_910b = _make_ctx(load_profile("ms_v3_moe"), arch="910B2", world_size=2)
        cls.ctx_ms_950dt = _make_ctx(load_profile("ms_v3_moe"), arch="950DT", world_size=16)
        cls.ctx_950dt = _make_ctx(load_profile("tt_v4_graph"), arch="950DT", world_size=16)

    def test_s01_to_s13_all_13_tasks_keyword_matching_recalls_exact_serving_atoms_and_guards(self) -> None:
        query_matrix = (
            # (task_code, framework, terms, expected_atom_id, expected_lesson_id, expected_guard)
            (
                "S01",
                "sglang",
                ("S01", "aclgraph", "bucket_padding", "static_buffer_pad", "offline_decode_throughput"),
                "ATOM-SERVING-GRAPH-01-ACLGRAPH-BUCKET-PADDING",
                "LL-SERVING-001",
                "guard_serving_aclgraph_bucket_and_breakable_capture",
            ),
            (
                "S02",
                "sglang",
                ("S02", "npu_cudagraph_backend", "async_replay_update", "replay_metadata_overlap"),
                "ATOM-SERVING-GRAPH-03-ASYNC-REPLAY-METADATA-UPDATE",
                "LL-SERVING-002",
                "guard_serving_async_replay_and_overlap_scheduler",
            ),
            (
                "S03",
                "sglang",
                ("S03", "qkv_rmsnorm_rope", "qwen3_qk_norm", "neox_rope_tile"),
                "ATOM-SERVING-OPMEM-02-FUSED-QKV-RMSNORM-ROPE",
                "LL-SERVING-004",
                "guard_serving_fused_qkv_rmsnorm_rope_precision",
            ),
            (
                "S04",
                "sglang",
                ("S04", "prefill_coalescer", "c64_slo_goodput", "burst_arrival_batching"),
                "ATOM-SERVING-SLO-03-PREFILL-COALESCER-C64-GOODPUT",
                "LL-SERVING-006",
                "guard_serving_chunked_prefill_and_coalescer_bounds",
            ),
            (
                "S05",
                "sglang",
                ("S05", "short_first_scheduling", "p90_ttft_reduction", "chunk_coadmission", "short_p95_e2e_floor"),
                "ATOM-SERVING-SLO-02-SHORT-FIRST-MIXED-WAVE-COADMISSION",
                "LL-SERVING-007",
                "guard_serving_s05_mixed_short_first_three_floors",
            ),
            (
                "S06",
                "sglang",
                ("S06", "independent_control_floor", "zero_hit_bypass", "lpm_opportunity_probe"),
                "ATOM-SERVING-RADIX-03-ZERO-HIT-INDEPENDENT-FAST-BYPASS",
                "LL-SERVING-009",
                "guard_serving_radix_prefix_alignment_and_independent_floor",
            ),
            (
                "S07",
                "sglang",
                ("S07", "allocator_npu", "boundary_only_page_alloc", "host_extend_capacity_check"),
                "ATOM-SERVING-OPMEM-03-ALLOCATOR-NPU-BOUNDARY-ONLY",
                "LL-SERVING-005",
                "guard_serving_npu_allocator_boundary_and_lazy_zero",
            ),
            (
                "S08",
                "vllm_ascend",
                ("S08", "ascend_backend", "fia", "kv_cache_runtime_shapes"),
                "ATOM-SERVING-OPMEM-01-FIA-PAGED-ATTENTION-DISPATCH",
                "LL-SERVING-003",
                "guard_serving_fia_paged_attention_layout_and_shapes",
            ),
            (
                "S09",
                "sglang",
                ("S09", "15_metric_zero_regression", "six_regime_generalist", "pareto_0p95_floor"),
                "ATOM-SERVING-SLO-05-S09-15METRIC-GENERALIST-PARETO",
                "LL-SERVING-008",
                "guard_serving_s09_15metric_generalist_non_regression",
            ),
            (
                "S10",
                "sglang",
                ("S10", "qwen3_14b", "dp2_over_tp2", "2p64x_breakthrough", "least_inflight_token_router"),
                "ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2",
                "LL-SERVING-010",
                "guard_serving_s10_2npu_14b_dp2_over_tp2",
            ),
            (
                "S11",
                "vllm_ascend",
                ("S11", "eplb", "4_domain_shift", "hot_expert_replication", "ascend_eplb_controller"),
                "ATOM-SERVING-PAR-04-EPLB-4DOMAIN-SHIFT-EXPERT-BALANCE",
                "LL-SERVING-012",
                "guard_serving_s11_eplb_4domain_shift_and_aiv_quota",
            ),
            (
                "S12",
                "sglang",
                ("S12", "lfm25", "ascend_short_conv_backend", "short_conv_slot_pool", "10_short_conv_6_gqa"),
                "ATOM-SERVING-HYBRID-01-LFM25-SHORT-CONV-SLOT-BACKEND",
                "LL-SERVING-013",
                "guard_serving_s12_lfm25_short_conv_state_isolation",
            ),
            (
                "S13",
                "open_build",
                ("S13", "speculative_draft", "ngram_suffix_draft", "rejection_sample", "low_batch_latency_acceleration"),
                "ATOM-SERVING-HYBRID-05-SPECULATIVE-DRAFT-NGRAM-EAGLE-MTP",
                "LL-SERVING-015",
                "guard_serving_s13_speculative_concurrency_and_rollback",
            ),
        )

        self.assertEqual(tuple(row[0] for row in query_matrix), SERVING_TASK_CODES)

        for code, fw, terms, exp_aid, exp_ll, exp_guard in query_matrix:
            for hgr_label, hgr in (("standalone", self.standalone_hgr), ("merged_kb", self.merged_hgr)):
                for arch_label, ctx in (("910B2", self.ctx_910b), ("950DT", self.ctx_950dt)):
                    with self.subTest(code=code, hgr=hgr_label, arch=arch_label, expected=exp_aid):
                        q = Query(
                            framework=fw,
                            profile=code,
                            layer=None,
                            terms=terms,
                            signals=("serving_optimization",),
                            dead_ends=(),
                            top_k=5,
                        )
                        ret = hgr.retrieve(q, ctx)
                        self.assertGreaterEqual(len(ret.hits), 1)
                        self.assertEqual(ret.hits[0].atom_id, exp_aid)
                        self.assertIn(exp_ll, ret.hits[0].lesson_ids)
                        self.assertIn(exp_guard, ret.guard_ids)

    def test_soft_negative_discount_hard_taboo_v1_cap_and_bare_catalogue_invariance(self) -> None:
        q_s10 = Query(
            framework="sglang",
            profile="S10",
            layer="parallel",
            terms=("S10", "qwen3_14b", "dp2_over_tp2", "2p64x_breakthrough"),
            signals=(),
            dead_ends=(),
            top_k=4,
        )
        clean_hit = self.merged_hgr.retrieve(q_s10, self.ctx_910b).hits[0]
        self.assertEqual(clean_hit.atom_id, "ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2")
        self.assertEqual(clean_hit.penalty, 1.0)

        soft_ret = self.merged_hgr.retrieve(
            replace(q_s10, dead_ends=("force_tp2_qwen3_14b_on_2x64gb_910b",)),
            self.ctx_910b,
        )
        soft_hit = next(h for h in soft_ret.hits if h.atom_id == "ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2")
        self.assertEqual(soft_hit.penalty, 0.5)
        self.assertAlmostEqual(soft_hit.score, clean_hit.score * 0.5, places=5)

        hard_ret = self.merged_hgr.retrieve(
            replace(q_s10, dead_ends=("hard:force_tp2_qwen3_14b_on_2x64gb_910b",)),
            self.ctx_910b,
        )
        self.assertNotIn(
            "ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2",
            {h.atom_id for h in hard_ret.hits},
        )

        # LL-TRAIN-004 V1 virtual posterior maturity cap preserved
        local_hgr = TrainingHGR(self.serving_atoms, self.serving_lessons, KIRKnowledgeBase())
        local_hgr.refresh(
            (),
            (
                Posterior(
                    atom_id="ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2",
                    scope_id="S10",
                    level="V1",
                    trials=24,
                    wins=24,
                    maturity="L4_STANDARD",
                    receipt_ids=(),
                ),
            ),
        )
        capped_hit = local_hgr.retrieve(q_s10, self.ctx_910b).hits[0]
        self.assertEqual(capped_hit.maturity, "L1_PATTERN")

        # Bare 24/24 catalogue task-code Top-1 invariant remains 100% intact when merged into TrainingHGR
        for stage, count in (("T", 6), ("R", 5), ("S", 13)):
            for idx in range(1, count + 1):
                code = f"{stage}{idx:02d}"
                q_bare = Query("mindspeed", "ms_v3_moe", None, (code,), (), (), 1)
                top1 = self.merged_hgr.retrieve(q_bare, self.ctx_ms_950dt).hits[0]
                self.assertTrue(top1.atom_id.startswith("ATOM-GPU2ASCEND-"), f"{code} broke catalogue Top-1: {top1}")


class TestZeroSecretAndZeroUpstreamCodeCopy(unittest.TestCase):
    def test_zero_secrets_and_zero_official_s01_s13_patch_code_copied(self) -> None:
        deliverables = (
            SERVING_ECOSYSTEM_ATOMS_SEED_PATH,
            SERVING_ECOSYSTEM_LESSONS_SEED_PATH,
            REPO_ROOT / "autotango" / "kb" / "serving_ecosystem_ingestor.py",
        )
        for path in deliverables:
            self.assertTrue(path.is_file(), f"missing deliverable {path}")
            self.assertFalse(path.is_symlink(), f"symlink forbidden: {path}")
            raw_text = path.read_text(encoding="utf-8")
            self.assertEqual(sanitize_text(raw_text), raw_text, f"unsanitized text in {path.name}")
            if path.suffix == ".json":
                safe_payload(json.loads(raw_text))

            for forbidden_marker in (
                "diff --git",
                "@@ -",
                "+++ b/",
                "--- a/",
                "_pa_runtime_shapes",
                "NPUPrefillCoalescer",
                "_split_qkv_rmsnorm_rope_tiled_kernel",
                "_rmsnorm_rope_neox_tile",
                "defer_instead_of_splitting",
                "grant_chunk_coadmission",
            ):
                self.assertNotIn(forbidden_marker, raw_text, f"copied patch symbol {forbidden_marker} in {path.name}")

        runs_dir = REPO_ROOT / "refs_v4" / "ascendinfrabench" / "rl_serving_best_runs"
        if runs_dir.is_dir():
            patch_lines = set()
            for html_path in sorted(runs_dir.glob("S*.html")):
                txt = html_path.read_text(encoding="utf-8", errors="replace")
                clean = html.unescape(re.sub(r"<[^>]+>", "\n", txt))
                for ln in clean.splitlines():
                    s = ln.strip()
                    if s.startswith("+") and not s.startswith("+++"):
                        code_line = s[1:].strip()
                        if len(code_line) >= 42 and not code_line.startswith(("#", '"""', "from ", "import ")):
                            patch_lines.add(code_line)

            combined = "\n".join(p.read_text(encoding="utf-8") for p in deliverables)
            for pl in patch_lines:
                self.assertNotIn(pl, combined, f"verbatim official S01-S13 patch line found: {pl[:60]}")


if __name__ == "__main__":
    unittest.main()
