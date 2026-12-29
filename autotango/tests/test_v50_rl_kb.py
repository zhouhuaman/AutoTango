"""Unit and HGR retrieval tests for AutoTango v5.0 Ascend RL Ecosystem Knowledge Base."""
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
from autotango.kb.rl_ecosystem_ingestor import (
    DEFAULT_RL_SUMMARY_PATH,
    RL_ECOSYSTEM_ATOMS_SEED_PATH,
    RL_ECOSYSTEM_FAMILIES,
    RL_ECOSYSTEM_GUARDS,
    RL_ECOSYSTEM_LESSONS_SEED_PATH,
    RL_TECHNIQUE_SPECS,
    RLEcosystemIngestor,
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
    world_size: int = 16,
    arch: str = "950DT",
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
        topology_id=f"rl_{arch.lower()}_{world_size}",
        arch=arch,
        world_size=world_size,
        hbm_bytes=64_000_000_000,
        peak_flops_s=400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=planes,
    )
    return RunContext(
        run_id="run_v50_rl_kb",
        trial_id="trial_v50_0",
        context_id=digest([profile, topo]),
        profile=profile,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=50,
        backend=backend,  # type: ignore[arg-type]
    )


class TestRLEcosystemSeedsContractsAndLiveAnchors(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = RLEcosystemIngestor()

    def test_atoms_lessons_counts_contracts_breakthroughs_and_live_anchors(self) -> None:
        atoms = self.ingestor.ingest(None)
        lessons = self.ingestor.lessons(None)
        self.assertGreaterEqual(len(atoms), 28)
        self.assertEqual(len(atoms), 53)
        self.assertGreaterEqual(len(lessons), 12)
        self.assertEqual(len(lessons), 30)
        self.assertGreaterEqual(len(RL_ECOSYSTEM_GUARDS), 30)

        # Strict idempotence
        self.assertEqual(atoms, self.ingestor.ingest(None))
        self.assertEqual(lessons, self.ingestor.lessons(None))

        expected_atom_ids = [s.atom_id for s in RL_TECHNIQUE_SPECS]
        self.assertEqual([a.atom_id for a in atoms], expected_atom_ids)
        self.assertEqual(len({a.atom_id for a in atoms}), len(atoms))
        self.assertEqual({a.layer for a in atoms}, set(LAYERS))

        kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        for atom, spec in zip(atoms, RL_TECHNIQUE_SPECS):
            self.assertEqual(decode(Atom, encode(atom)), atom)
            self.assertIsNotNone(safe_payload(atom))
            self.assertIn(spec.guard_id, atom.guards)
            self.assertIn(spec.guard_id, RL_ECOSYSTEM_GUARDS)
            self.assertIn(spec.guard_id, TRAINING_GUARD_REGISTRY)
            for r_code in spec.target_tasks:
                self.assertIn(r_code, atom.applies)
            for kid in atom.kir_ids:
                self.assertIn(kid, kir_kb)

        lesson_ids = [l.lesson_id for l in lessons]
        self.assertEqual(len(set(lesson_ids)), len(lessons))
        self.assertIn("LL-RL-001", lesson_ids)
        for lesson in lessons:
            self.assertEqual(lesson.status, "validated")
            self.assertEqual(decode(Lesson, encode(lesson)), lesson)
            self.assertIsNotNone(safe_payload(lesson))
            self.assertIn(lesson.guard, RL_ECOSYSTEM_GUARDS)
            self.assertGreaterEqual(len(lesson.atom_ids), 1)
            self.assertGreaterEqual(len(lesson.evidence_ids), 1)

        # Verify 5 RL ecosystem pillars and R01..R05 task coverage
        fam_cov = self.ingestor.family_coverage()
        self.assertEqual(tuple(fam_cov.keys()), RL_ECOSYSTEM_FAMILIES)
        for fam, ids in fam_cov.items():
            self.assertGreaterEqual(len(ids), 5, f"insufficient atoms in pillar {fam}")

        task_cov = self.ingestor.task_coverage()
        for code in ("R01", "R02", "R03", "R04", "R05"):
            self.assertGreaterEqual(len(task_cov[code]), 5, f"insufficient atoms for {code}")

        # Verify R01..R05 breakthrough pattern distillation
        runs = self.ingestor.best_runs()
        self.assertEqual([r.code for r in runs], ["R01", "R02", "R03", "R04", "R05"])
        by_code = {r.code: r for r in runs}
        self.assertAlmostEqual(by_code["R01"].peak_ratio, 2.2102, places=3)
        self.assertAlmostEqual(by_code["R02"].peak_ratio, 5.9939, places=3)
        self.assertAlmostEqual(by_code["R03"].peak_ratio, 16.4321, places=3)
        self.assertAlmostEqual(by_code["R04"].peak_ratio, 1.4902, places=3)
        self.assertAlmostEqual(by_code["R05"].peak_ratio, 3.0049, places=3)
        self.assertIn("LL-RL-001", by_code["R04"].lesson_ids)
        for r in runs:
            self.assertGreaterEqual(len(r.eliminated_bottlenecks), 4)
            self.assertGreaterEqual(len(r.atom_ids), 5)
            self.assertGreaterEqual(len(r.lesson_ids), 3)

        # Content-addressed TrainingStore roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            for a in atoms:
                self.assertEqual(store.get(store.put(a), Atom), a)
            for les in lessons:
                self.assertEqual(store.get(store.put(les), Lesson), les)

        # Pure offline resilience without refs_v4 or summary.json
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_copy = tmp_p / "rl_ecosystem_atoms.json"
            l_copy = tmp_p / "rl_ecosystem_lessons.json"
            a_copy.write_bytes(RL_ECOSYSTEM_ATOMS_SEED_PATH.read_bytes())
            l_copy.write_bytes(RL_ECOSYSTEM_LESSONS_SEED_PATH.read_bytes())
            offline = RLEcosystemIngestor(atoms_seed_path=a_copy, lessons_seed_path=l_copy)
            self.assertEqual(offline.ingest(None), atoms)
            self.assertEqual(offline.lessons(None), lessons)

            if DEFAULT_RL_SUMMARY_PATH.is_file():
                import autotango.kb.rl_ecosystem_ingestor as mod

                orig_sum = mod.DEFAULT_RL_SUMMARY_PATH
                try:
                    mod.DEFAULT_RL_SUMMARY_PATH = tmp_p / "absent_summary.json"
                    self.assertEqual(offline.best_runs(), runs)
                finally:
                    mod.DEFAULT_RL_SUMMARY_PATH = orig_sum

        # Live refs_v4 AST & SHA-256 verification across verl, MindSpeed-RL, and ascendinfrabench
        refs_dir = REPO_ROOT / "refs_v4"
        if (
            (refs_dir / "verl").is_dir()
            and (refs_dir / "MindSpeed-RL").is_dir()
            and (refs_dir / "ascendinfrabench").is_dir()
        ):
            self.assertEqual(self.ingestor.ingest(refs=refs_dir), atoms)
            self.assertEqual(self.ingestor.lessons(refs=refs_dir), lessons)

    def test_negative_validation_rejects_bad_guards_revisions_links_kir_and_symlinks(self) -> None:
        base_atom = encode(self.ingestor.ingest()[0])
        base_lesson = encode(self.ingestor.lessons()[0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            p_guard = tmp_p / "bad_guard.json"
            p_guard.write_text(
                json.dumps({"atoms": [dict(base_atom, links=[], guards=["guard_rl_nonexistent"])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                RLEcosystemIngestor(atoms_seed_path=p_guard).ingest()

            bad_src = dict(base_atom["sources"][0], revision="0000deadbeef")
            p_rev = tmp_p / "bad_rev.json"
            p_rev.write_text(
                json.dumps({"atoms": [dict(base_atom, links=[], sources=[bad_src])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                RLEcosystemIngestor(atoms_seed_path=p_rev).ingest()

            p_kir = tmp_p / "bad_kir.json"
            p_kir.write_text(
                json.dumps({"atoms": [dict(base_atom, links=[], kir_ids=["KIR-RL-UNKNOWN"])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                RLEcosystemIngestor(atoms_seed_path=p_kir).ingest()

            bad_link = {
                "src": base_atom["atom_id"],
                "dst": "ATOM-RL-99-MISSING",
                "kind": "binds",
                "rule": "broken",
            }
            p_link = tmp_p / "bad_link.json"
            p_link.write_text(
                json.dumps({"atoms": [dict(base_atom, links=[bad_link])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                RLEcosystemIngestor(atoms_seed_path=p_link).ingest()

            p_ll = tmp_p / "bad_lesson.json"
            p_ll.write_text(
                json.dumps({"lessons": [dict(base_lesson, atom_ids=["ATOM-RL-99-UNKNOWN"])]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                RLEcosystemIngestor(lessons_seed_path=p_ll).lessons()

            sym = tmp_p / "sym_atoms.json"
            sym.symlink_to(RL_ECOSYSTEM_ATOMS_SEED_PATH)
            with self.assertRaises(FileNotFoundError):
                RLEcosystemIngestor(atoms_seed_path=sym).ingest()


class TestRLEcosystemGuardsExecution(unittest.TestCase):
    def test_all_nineteen_rl_guards_pass_valid_baselines_and_reject_antipatterns(self) -> None:
        self.assertEqual(len(RL_ECOSYSTEM_GUARDS), 30)
        f_pair, _ = pair()
        ms_fsir = MindSpeedAdapter().normalize({}, _make_ctx(load_profile("ms_v3_moe"), world_size=16))
        tt_fsir = TorchTitanNPUAdapter().normalize({}, _make_ctx(load_profile("tt_v4_graph"), world_size=16))
        case_fsirs = [c.prepare(42)[0].fsir for c in CASES]

        for g_name, g_fn in RL_ECOSYSTEM_GUARDS.items():
            self.assertTrue(g_fn(f_pair), f"{g_name} rejected valid pair baseline")
            self.assertTrue(g_fn(ms_fsir), f"{g_name} rejected valid MindSpeed 950DT baseline")
            self.assertTrue(g_fn(tt_fsir), f"{g_name} rejected valid TorchTitan 950DT baseline")
            for idx, cf in enumerate(case_fsirs):
                self.assertTrue(g_fn(cf), f"{g_name} rejected valid 910B2 case {CASES[idx].code}")

        pass_rejections = (
            ("guard_rl_lfm25_packed_conv_boundary_reset", "packed_no_conv_state_reset"),
            ("guard_rl_lfm25_packed_conv_boundary_reset", "lfm25_rmpad_no_cu_seqlens_conv_zero"),
            ("guard_rl_sleep_level1_and_kv_reuse", "vllm_ascend_sleep_level2_unsupported"),
            ("guard_rl_sleep_level1_and_kv_reuse", "rebuild_kv_cache_every_rl_step"),
            ("guard_rl_npu_rmpad_tnd_flash_attn", "dense_4d_rl_padding_mask"),
            ("guard_rl_fused_lm_head_fp32_logprob", "full_padded_fp32_vocab_logits"),
            ("guard_rl_fused_lm_head_fp32_logprob", "ulysses_double_roll_shift_labels"),
            ("guard_rl_fp32_master_and_fused_optim", "drop_fp32_master_on_rollout_sleep"),
            ("guard_rl_fp32_master_and_fused_optim", "per_param_unbatched_rl_adamw"),
            ("guard_rl_no_hotloop_host_sync", "per_microbatch_host_item_sync"),
            ("guard_rl_zero_ray_objstore_pickle", "ray_objstore_cpu_tensor_pickle"),
            ("guard_rl_bucketed_policy_transfer_completeness", "unaligned_bucket_dtype_view"),
            ("guard_rl_bucketed_policy_transfer_completeness", "drop_oversized_bucket_parameter"),
            ("guard_rl_strict_on_policy_version_barrier", "async_stale_policy_lag_gt_0"),
            ("guard_rl_ascend_decoder_graph_and_sampling", "heavy_http_server_for_short_2npu_ppo"),
            ("guard_rl_ascend_decoder_graph_and_sampling", "graphed_decode_stale_kv_position_ptr"),
            ("guard_rl_ppo_4role_isolation_and_no_thrash", "four_role_sequential_cpu_offload_thrash"),
            ("guard_rl_ppo_4role_isolation_and_no_thrash", "ref_rm_autograd_enabled"),
            ("guard_rl_fp32_gae_kl_eos_mask", "bf16_gae_reverse_scan"),
            ("guard_rl_fp32_gae_kl_eos_mask", "gae_leak_post_eos_padding"),
            ("guard_rl_lpt_load_balance_and_global_token_norm", "per_microbatch_local_token_mean_loss_bias"),
            ("guard_rl_lfm25_tp2_bcx_and_hybrid_cache", "naive_concat_in_proj_tp_split"),
            ("guard_rl_openbuild_inproc_zero_ray_version_sync", "openbuild_stale_inproc_weight_view"),
            ("guard_rl_workload_invariance_and_probe_continuity", "truncate_rollout_trajs"),
            ("guard_rl_msrl_resharding_table_alignment", "msrl_unpadded_fragmented_weight_reshard"),
            ("guard_rl_msrl_persistent_hccl_group_reuse", "msrl_per_step_hccl_new_group_leak"),
            ("guard_rl_msrl_packing_dock_and_offload", "msrl_packed_seq_unaligned_to_tp_size"),
        )
        for g_name, bad_pass in pass_rejections:
            mutated = replace(ms_fsir, graph=replace(ms_fsir.graph, passes=(bad_pass,)))
            self.assertFalse(RL_ECOSYSTEM_GUARDS[g_name](mutated), f"{g_name} failed to reject {bad_pass}")

        # Structural field invariants (conv_bleed bucket, LFM2.5 odd channel TP2 split, step_tokens cheat, TP pack align)
        self.assertFalse(
            RL_ECOSYSTEM_GUARDS["guard_rl_lfm25_packed_conv_boundary_reset"](
                replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="conv_bleed_across_docs"))
            )
        )
        self.assertFalse(
            RL_ECOSYSTEM_GUARDS["guard_rl_lfm25_tp2_bcx_and_hybrid_cache"](
                replace(
                    ms_fsir,
                    workload=replace(ms_fsir.workload, model="lfm25_1p2b", hidden=1538),
                    parallel=replace(ms_fsir.parallel, tp=2),
                )
            )
        )
        self.assertFalse(
            RL_ECOSYSTEM_GUARDS["guard_rl_workload_invariance_and_probe_continuity"](
                replace(ms_fsir, workload=replace(ms_fsir.workload, step_tokens=512))
            )
        )
        self.assertFalse(
            RL_ECOSYSTEM_GUARDS["guard_rl_msrl_packing_dock_and_offload"](
                replace(
                    ms_fsir,
                    parallel=replace(ms_fsir.parallel, tp=3),
                    sched=replace(ms_fsir.sched, micro_tokens=4096),
                    graph=replace(ms_fsir.graph, passes=("msrl_require_tp_aligned_pack",)),
                )
            )
        )


class TestR01ToR05AndMindSpeedRLHGRRecall(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ing = RLEcosystemIngestor()
        cls.rl_atoms = ing.ingest(None)
        cls.rl_lessons = ing.lessons(None)
        cls.kir_kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        cls.rl_hgr = TrainingHGR(cls.rl_atoms, cls.rl_lessons, cls.kir_kb)

        base_atoms = TrainingIngestor().ingest(None)
        base_lessons = load_lessons()
        merged_lessons_map = {x.lesson_id: x for x in [*base_lessons, *cls.rl_lessons]}
        cls.merged_hgr = TrainingHGR(
            [*base_atoms, *cls.rl_atoms],
            list(merged_lessons_map.values()),
            cls.kir_kb,
        )

        verl_prof = replace(load_profile("tt_v4_graph"), id="verl_910b_rl", arch="910B2", stack_rev="5b337616684d")
        msrl_prof = replace(load_profile("ms_v3_moe"), id="msrl_950dt_rl", arch="950DT", stack_rev="adb494ad777e")
        cls.verl_910b_ctx = _make_ctx(verl_prof, world_size=2, arch="910B2")
        cls.msrl_950_ctx = _make_ctx(msrl_prof, world_size=16, arch="950DT")
        cls.ms_950_ctx = _make_ctx(load_profile("ms_v3_moe"), world_size=16, arch="950DT")

    def test_r01_to_r05_and_mindspeed_rl_keyword_queries_recall_exact_atoms_and_guards(self) -> None:
        query_matrix = (
            # R01: Colocated FSDP2 + TP1 vLLM-Ascend Sleep/Wake, rmpad TND, fused LM-head logprob, persistent KV
            (
                "R01",
                "verl",
                self.verl_910b_ctx,
                ("R01", "colocated_grpo", "vllm_sleep_level_1", "tp1_rollout"),
                "ATOM-RL-01-COLOC-FSDP2-TP1-SLEEP-WAKE-LEVEL1",
                "LL-RL-009",
                "guard_rl_sleep_level1_and_kv_reuse",
            ),
            (
                "R01",
                "verl",
                self.verl_910b_ctx,
                ("R01", "npu_flash_attention", "rmpad", "actual_seq_qlen", "tnd_layout"),
                "ATOM-RL-02-NPU-FA-RMPAD-TND-VARLEN-PACK",
                "LL-RL-010",
                "guard_rl_npu_rmpad_tnd_flash_attn",
            ),
            (
                "R01",
                "verl",
                self.verl_910b_ctx,
                ("R01", "fused_lm_head", "packed_logprob", "ulysses_shift_labels"),
                "ATOM-RL-03-FUSED-LM-HEAD-SELECTIVE-LOGPROB",
                "LL-RL-011",
                "guard_rl_fused_lm_head_fp32_logprob",
            ),
            (
                "R01",
                "verl",
                self.verl_910b_ctx,
                ("R01", "persistent_kv_pool", "avoid_kv_rebuild", "cann_page_allocator"),
                "ATOM-RL-05-PERSISTENT-PAGED-KV-POOL-NO-REALLOC",
                "LL-RL-009",
                "guard_rl_sleep_level1_and_kv_reuse",
            ),
            # R02 (5.99x): Resident workers zero Ray pickle + bucketed HCCL/IPC policy_transfer + lag=0 pipeline
            (
                "R02",
                "verl",
                self.verl_910b_ctx,
                ("R02", "ray_objectstore", "zero_ray_pickle", "resident_actor_rollout", "5p99x_speedup"),
                "ATOM-RL-07-RESIDENT-WORKER-RAY-OBJSTORE-BYPASS",
                "LL-RL-014",
                "guard_rl_zero_ray_objstore_pickle",
            ),
            (
                "R02",
                "verl",
                self.verl_910b_ctx,
                ("R02", "policy_transfer", "direct_hccl", "bucketed_weight_transfer", "shm_fallback"),
                "ATOM-RL-08-BUCKETED-DIRECT-HCCL-IPC-POLICY-TRANSFER",
                "LL-RL-015",
                "guard_rl_bucketed_policy_transfer_completeness",
            ),
            (
                "R02",
                "verl",
                self.verl_910b_ctx,
                ("R02", "colocated_vs_disaggregated", "zero_policy_lag", "intra_step_overlap"),
                "ATOM-RL-10-DISAGG-ACTOR-ROLLOUT-ONPOLICY-PIPELINE",
                "LL-RL-016",
                "guard_rl_strict_on_policy_version_barrier",
            ),
            # R03 (16.43x): Custom ascend_decoder ACLGraph + 4-role PPO placement + frozen Ref/RM + FP32 GAE/KL
            (
                "R03",
                "verl",
                self.verl_910b_ctx,
                ("R03", "ascend_decoder", "graphed_decode", "aclgraph", "batch_generation", "16p43x_ppo"),
                "ATOM-RL-11-CUSTOM-ASCEND-DECODER-ACLGRAPH-BATCH-GEN",
                "LL-RL-017",
                "guard_rl_ascend_decoder_graph_and_sampling",
            ),
            (
                "R03",
                "verl",
                self.verl_910b_ctx,
                ("R03", "4_role_ppo", "1p7b_actor_0p6b_critic", "avoid_4role_offload_thrash"),
                "ATOM-RL-12-PPO-4ROLE-DUAL-NPU-COOPERATIVE-PLACEMENT",
                "LL-RL-018",
                "guard_rl_ppo_4role_isolation_and_no_thrash",
            ),
            (
                "R03",
                "verl",
                self.verl_910b_ctx,
                ("R03", "gae", "kl_divergence", "gamma_1p0_lambda_0p95", "eos_response_mask"),
                "ATOM-RL-14-FUSED-FP32-GAE-KL-EOS-MASK-SCAN",
                "LL-RL-019",
                "guard_rl_fp32_gae_kl_eos_mask",
            ),
            # R04 (1.49x): LPT rollout_load_balancer + LFM2.5 packed short-conv K-1 reset (LL-RL-001) + TP2 BCX shard
            (
                "R04",
                "verl",
                self.verl_910b_ctx,
                ("R04", "rollout_load_balancer", "lpt_scheduling", "global_request_load_balancer"),
                "ATOM-RL-15-ROLLOUT-LPT-SEQLEN-LOAD-BALANCER",
                "LL-RL-020",
                "guard_rl_lpt_load_balance_and_global_token_norm",
            ),
            (
                "R04",
                "verl",
                self.verl_910b_ctx,
                ("R04", "lfm25", "short_conv", "gqa", "packed_sequence", "k_minus_1_conv_zero"),
                "ATOM-RL-17-LFM25-PACKED-SHORT-CONV-BOUNDARY-ZERO",
                "LL-RL-001",
                "guard_rl_lfm25_packed_conv_boundary_reset",
            ),
            (
                "R04",
                "verl",
                self.verl_910b_ctx,
                ("R04", "lfm25", "bcx_deinterleave", "fsdp2_to_tp2_conv_shard"),
                "ATOM-RL-18-LFM25-BCX-DEINTERLEAVED-TP2-CONV-SHARD",
                "LL-RL-021",
                "guard_rl_lfm25_tp2_bcx_and_hybrid_cache",
            ),
            # R05 (3.00x): OpenBuild torchrun + HCCL zero-Ray + in-process weight view sharing + policy version refresh
            (
                "R05",
                "open_build",
                self.verl_910b_ctx,
                ("R05", "openbuild", "torchrun", "zero_ray", "ray_free_grpo", "3p00x_speedup"),
                "ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE",
                "LL-RL-022",
                "guard_rl_openbuild_inproc_zero_ray_version_sync",
            ),
            (
                "R05",
                "open_build",
                self.verl_910b_ctx,
                ("R05", "in_process_weight_share", "zero_copy_weight_view", "zero_duplicate_weights"),
                "ATOM-RL-21-IN-PROCESS-ZERO-COPY-WEIGHT-VIEW-SHARING",
                "LL-RL-022",
                "guard_rl_openbuild_inproc_zero_ray_version_sync",
            ),
            (
                "R05",
                "open_build",
                self.verl_910b_ctx,
                ("R05", "policy_version_refresh", "seed_provenance", "zero_variance_advantage_guard"),
                "ATOM-RL-23-PER-STEP-POLICY-VERSION-AND-SEED-PROVENANCE",
                "LL-RL-022",
                "guard_rl_openbuild_inproc_zero_ray_version_sync",
            ),
            # MindSpeed-RL Ascend-native mechanisms: Weight Resharding Table, Dynamic Packing, HCCL Group Reuse
            (
                "R02",
                "mindspeed_rl",
                self.msrl_950_ctx,
                ("mindspeed_rl", "weight_resharding_table", "megatron_sharding_manager", "model_weight_buffer"),
                "ATOM-RL-25-MSRL-WEIGHT-RESHARDING-TABLE-BUFFER",
                "LL-RL-024",
                "guard_rl_msrl_resharding_table_alignment",
            ),
            (
                "R01",
                "mindspeed_rl",
                self.msrl_950_ctx,
                ("mindspeed_rl", "dynamic_packing", "preprocess_packed_seqs", "balanced_bin_packing"),
                "ATOM-RL-26-MSRL-TP-ALIGNED-DYNAMIC-PACKING",
                "LL-RL-026",
                "guard_rl_msrl_packing_dock_and_offload",
            ),
            (
                "R02",
                "mindspeed_rl",
                self.msrl_950_ctx,
                ("mindspeed_rl", "hccl_group_reuse", "vllm_parallel_state", "tp_allgather_group"),
                "ATOM-RL-27-MSRL-PERSISTENT-HCCL-GROUP-REUSE",
                "LL-RL-025",
                "guard_rl_msrl_persistent_hccl_group_reuse",
            ),
        )

        for code, fw, ctx, terms, exp_aid, exp_ll, exp_guard in query_matrix:
            for label, hgr in (("standalone_rl", self.rl_hgr), ("merged_fullstack", self.merged_hgr)):
                with self.subTest(code=code, hgr=label, expected=exp_aid):
                    q = Query(
                        framework=fw,
                        profile=code,
                        layer=None,
                        terms=terms,
                        signals=(),
                        dead_ends=(),
                        top_k=5,
                    )
                    ret = hgr.retrieve(q, ctx)
                    self.assertGreaterEqual(len(ret.hits), 1)
                    hit_ids = [h.atom_id for h in ret.hits]
                    self.assertEqual(hit_ids[0], exp_aid)
                    self.assertIn(exp_ll, ret.hits[0].lesson_ids)
                    self.assertIn(exp_guard, ret.guard_ids)

    def test_penalties_v1_maturity_cap_and_merged_catalogue_top1_preservation(self) -> None:
        q_r05 = Query(
            framework="open_build",
            profile="R05",
            layer="parallel",
            terms=("R05", "openbuild", "torchrun", "zero_ray"),
            signals=(),
            dead_ends=(),
            top_k=5,
        )
        clean_hit = self.rl_hgr.retrieve(q_r05, self.verl_910b_ctx).hits[0]
        self.assertEqual(clean_hit.atom_id, "ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE")
        self.assertEqual(clean_hit.penalty, 1.0)

        soft_ret = self.rl_hgr.retrieve(
            replace(q_r05, dead_ends=("openbuild_external_ray_http_daemon",)),
            self.verl_910b_ctx,
        )
        soft_hit = next(
            h for h in soft_ret.hits if h.atom_id == "ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE"
        )
        self.assertEqual(soft_hit.penalty, 0.5)
        self.assertAlmostEqual(soft_hit.score, clean_hit.score * 0.5, places=5)

        hard_ret = self.rl_hgr.retrieve(
            replace(q_r05, dead_ends=("hard:openbuild_external_ray_http_daemon",)),
            self.verl_910b_ctx,
        )
        self.assertNotIn(
            "ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE",
            {h.atom_id for h in hard_ret.hits},
        )

        # V1 virtual posterior maturity never exceeds L1_PATTERN (LL-TRAIN-004)
        local_hgr = TrainingHGR(self.rl_atoms, self.rl_lessons, KIRKnowledgeBase())
        local_hgr.refresh(
            (),
            (
                Posterior(
                    atom_id="ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE",
                    scope_id="R05",
                    level="V1",
                    trials=20,
                    wins=20,
                    maturity="L4_STANDARD",
                    receipt_ids=(),
                ),
            ),
        )
        capped_hit = local_hgr.retrieve(q_r05, self.verl_910b_ctx).hits[0]
        self.assertEqual(capped_hit.maturity, "L1_PATTERN")

        # Merged full-stack HGR preserves 24/24 bare catalogue Top-1 AND LL-RL-001 cross-ecosystem binding
        for stage, count in (("T", 6), ("R", 5), ("S", 13)):
            for idx in range(1, count + 1):
                code = f"{stage}{idx:02d}"
                q_bare = Query("mindspeed", "ms_v3_moe", None, (code,), (), (), 1)
                top1 = self.merged_hgr.retrieve(q_bare, self.ms_950_ctx).hits[0]
                self.assertTrue(top1.atom_id.startswith("ATOM-GPU2ASCEND-"), f"{code} broke catalogue Top-1: {top1}")

        q_gpu_r04 = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="kir",
            terms=("ATOM-GPU2ASCEND-RL-05-PACKED-DOC-LFM25-CONV-STATE-RESET",),
            signals=(),
            dead_ends=(),
            top_k=3,
        )
        gpu_r04_hit = self.merged_hgr.retrieve(q_gpu_r04, self.ms_950_ctx).hits[0]
        self.assertIn("LL-RL-001", gpu_r04_hit.lesson_ids)


class TestZeroSecretsAndZeroUpstreamRLCodeCopy(unittest.TestCase):
    def test_zero_secrets_and_zero_upstream_or_best_run_code_copied(self) -> None:
        deliverables = (
            RL_ECOSYSTEM_ATOMS_SEED_PATH,
            RL_ECOSYSTEM_LESSONS_SEED_PATH,
            REPO_ROOT / "autotango" / "kb" / "rl_ecosystem_ingestor.py",
            REPO_ROOT / "autotango" / "tests" / "test_v50_rl_kb.py",
        )
        for path in deliverables:
            self.assertTrue(path.is_file(), f"missing deliverable {path}")
            self.assertFalse(path.is_symlink(), f"symlink forbidden: {path}")
            raw_text = path.read_text(encoding="utf-8")
            self.assertEqual(sanitize_text(raw_text), raw_text, f"unsanitized text in {path.name}")
            if path.suffix == ".json":
                safe_payload(json.loads(raw_text))

        kb_deliverables = deliverables[:3]
        for path in kb_deliverables:
            raw_text = path.read_text(encoding="utf-8")
            for forbidden_marker in (
                "diff --git",
                "@@ -",
                "prepare_npu_fa_kwargs",
                "ResidentPolicyTransfer",
                "CurrentDeviceExecutor",
                "MasterAdamW",
                "_cap_sleep_mode_num_blocks",
                "derive_seed(",
                "post_rewards(",
            ):
                self.assertNotIn(forbidden_marker, raw_text, f"copied patch symbol {forbidden_marker} in {path.name}")

        combined_kb = "\n".join(p.read_text(encoding="utf-8") for p in kb_deliverables)

        # Cross-check against R01..R05 HTML best-run diffs when present: zero non-trivial patch lines copied
        runs_dir = REPO_ROOT / "refs_v4" / "ascendinfrabench" / "rl_serving_best_runs"
        if runs_dir.is_dir():
            patch_lines = set()
            for html_path in sorted(runs_dir.glob("R0*.html")):
                txt = html_path.read_text(encoding="utf-8", errors="replace")
                clean = html.unescape(re.sub(r"<[^>]+>", "\n", txt))
                for ln in clean.splitlines():
                    s = ln.strip()
                    if s.startswith("+") and not s.startswith("+++"):
                        code_line = s[1:].strip()
                        if len(code_line) >= 38 and not code_line.startswith(("#", '"""', "from ", "import ")):
                            patch_lines.add(code_line)
            self.assertGreater(len(patch_lines), 100)
            for pl in patch_lines:
                self.assertNotIn(pl, combined_kb, f"verbatim R01-R05 patch line found: {pl[:60]}")

        # Cross-check against referenced upstream verl & MindSpeed-RL source files: zero code lines copied
        refs_dir = REPO_ROOT / "refs_v4"
        if (refs_dir / "verl").is_dir() and (refs_dir / "MindSpeed-RL").is_dir():
            from autotango.kb.rl_ecosystem_ingestor import _resolve_rl_source

            ing = RLEcosystemIngestor()
            upstream_lines = set()
            for atom in ing.ingest(None):
                for src in atom.sources:
                    if src.repo in ("verl", "mindspeed_rl"):
                        src_file = _resolve_rl_source(refs_dir, src)
                        for ln in src_file.read_text(encoding="utf-8", errors="replace").splitlines():
                            code_line = ln.strip()
                            if len(code_line) >= 42 and not code_line.startswith(("#", '"""', "'''", "from ", "import ")):
                                upstream_lines.add(code_line)
            self.assertGreater(len(upstream_lines), 200)
            for ul in upstream_lines:
                self.assertNotIn(ul, combined_kb, f"verbatim upstream RL code line found: {ul[:60]}")


if __name__ == "__main__":
    unittest.main()
