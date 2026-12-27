"""Unit and explicit TrainingHGR injection tests for Carbon E1 (AutoTango v4.1 GPU Ecosystem & AscendInfraBench KB)."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from autotango import REPO_ROOT
from autotango.kb.gpu_ecosystem_ingestor import (
    ALL_KNOWN_GUARDS,
    DEFAULT_LEADERBOARD_PATH,
    GPU_ATOMS_SEED_PATH,
    GPU_ECOSYSTEM_FAMILIES,
    GPU_GUARDS,
    GPU_LESSONS_SEED_PATH,
    GPUEcosystemIngestor,
    _resolve_gpu_kb_source,
    _verify_gpu_kb_anchor,
)
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import (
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
from autotango.training.storage import TrainingStore, safe_payload


def _make_topology(world_size: int = 16, hbm_bytes: int = 64_000_000_000) -> Topology:
    if world_size <= 8:
        planes = (
            Plane(0, "nd_fullmesh", (world_size,), world_size, 500, 200_000_000_000, "directed_link", ()),
        )
    else:
        planes = (
            Plane(0, "nd_fullmesh", (8,), 8, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (world_size // 8, 2), world_size, 2000, 100_000_000_000, "leaf_uplink", ()),
        )
    return Topology(
        schema="autotango.topology.v1",
        topology_id=f"a5_{world_size}",
        arch="950DT",
        world_size=world_size,
        hbm_bytes=hbm_bytes,
        peak_flops_s=400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=planes,
    )


def _make_ctx(profile: Profile, world_size: int = 16, backend: str = "python") -> RunContext:
    topo = _make_topology(world_size=world_size)
    return RunContext(
        run_id="run_v41_gpu_kb",
        trial_id="trial_v41_0",
        context_id=digest([profile, topo]),
        profile=profile,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=41,
        backend=backend,  # type: ignore[arg-type]
    )


class TestGPUEcosystemSeedsAndDistillation(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = GPUEcosystemIngestor()

    def test_atoms_lessons_counts_contracts_and_store_roundtrip(self) -> None:
        atoms = self.ingestor.ingest()
        self.assertIsInstance(atoms, list)
        self.assertGreaterEqual(len(atoms), 45)
        # Idempotence check
        self.assertEqual(atoms, self.ingestor.ingest())

        atom_ids = [a.atom_id for a in atoms]
        self.assertEqual(len(atom_ids), len(set(atom_ids)))
        self.assertTrue(all(aid.startswith("ATOM-GPU2ASCEND-") for aid in atom_ids))
        self.assertEqual({a.layer for a in atoms}, set(LAYERS))

        kir_kb = KIRKnowledgeBase.load_or_default()
        known_kir_ids = set(kir_kb._atoms.keys())
        for a in atoms:
            self.assertEqual(decode(Atom, encode(a)), a)
            self.assertIsNotNone(safe_payload(a))
            for kid in a.kir_ids:
                self.assertIn(kid, known_kir_ids, f"unknown KIR leaf {kid} in {a.atom_id}")

        lessons = self.ingestor.lessons()
        self.assertIsInstance(lessons, list)
        self.assertGreaterEqual(len(lessons), 16)
        gpu_ll = [l for l in lessons if l.lesson_id.startswith("LL-GPU2ASCEND-")]
        rl_ll = [l for l in lessons if l.lesson_id.startswith("LL-RL-")]
        self.assertGreaterEqual(len(gpu_ll), 10)
        self.assertGreaterEqual(len(rl_ll), 6)

        for les in lessons:
            self.assertEqual(les.status, "validated")
            self.assertEqual(decode(Lesson, encode(les)), les)
            self.assertIsNotNone(safe_payload(les))
            self.assertIn(les.guard, GPU_GUARDS)

        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            for a in atoms:
                k = store.put(a)
                self.assertEqual(store.get(k, Atom), a)
            for les in lessons:
                k = store.put(les)
                self.assertEqual(store.get(k, Lesson), les)

    def test_six_gpu_ecosystem_frameworks_coverage(self) -> None:
        cov = self.ingestor.framework_coverage()
        self.assertEqual(tuple(cov.keys()), GPU_ECOSYSTEM_FAMILIES)
        for fam, ids in cov.items():
            self.assertGreaterEqual(len(ids), 5, f"insufficient coverage for {fam}")

        atoms = self.ingestor.ingest()
        all_triggers = {t for a in atoms for t in a.triggers}
        required_mechanisms = (
            # 1. Megatron-Core / TransformerEngine
            "dualpipe",
            "zerobubble",
            "zb_v",
            "userbuffers",
            "overlap_grad_reduce",
            "overlap_param_gather",
            "reuse_fp32_param",
            "thd",
            "delayed_scaling",
            # 2. DeepSeek-V3/V4 Infra
            "dualpipev",
            "deepep",
            "hccs",
            "uboe",
            "aux_loss_free",
            "mtp",
            "finegrained_fp8",
            "1x128",
            "mla",
            # 3. PyTorch TorchTitan
            "fsdp2",
            "dtensor",
            "symmetric_memory",
            "regional_compile",
            "torchair",
            "npugraph_ex",
            "selective_recompute",
            "async_offload",
            # 4. DeepSpeed ZeRO++
            "hpz",
            "qz",
            "qwz",
            # 5. verl / OpenRLHF
            "3d_hybrid_engine",
            "actor_rollout_disagg",
            "4_role_ppo",
            "sleep_mode",
            "lfm25",
            "short_conv",
            # 6. SGLang / vLLM
            "radix_attention",
            "chunked_prefill",
            "pd_disaggregation",
            "eplb",
            "tbo",
            "aclgraph",
        )
        for mech in required_mechanisms:
            self.assertIn(mech, all_triggers, f"missing required GPU ecosystem trigger: {mech}")

    def test_ascendinfrabench_24_tasks_live_and_offline_distillation(self) -> None:
        patterns = self.ingestor.tasks()
        self.assertEqual(len(patterns), 24)

        codes = [p.code for p in patterns]
        expected_codes = (
            [f"S{i:02d}" for i in range(1, 14)]
            + [f"T{i:02d}" for i in range(1, 7)]
            + [f"R{i:02d}" for i in range(1, 6)]
        )
        self.assertEqual(codes, expected_codes)

        by_code = {p.code: p for p in patterns}
        self.assertEqual(sum(1 for p in patterns if p.stage == "serving"), 13)
        self.assertEqual(sum(1 for p in patterns if p.stage == "pre_training"), 6)
        self.assertEqual(sum(1 for p in patterns if p.stage == "rl"), 5)
        self.assertEqual(
            {p.domain for p in patterns},
            {"implementation", "joint", "model_adaptation", "open_build"},
        )

        # Verify key benchmark findings & bindings
        self.assertGreater(by_code["R03"].peak_speedup, 16.0)
        self.assertGreater(by_code["R02"].peak_speedup, 5.9)
        self.assertGreater(by_code["T06"].peak_speedup, 4.8)
        self.assertGreater(by_code["S10"].peak_speedup, 2.6)
        self.assertIn("correctness_failure:6", by_code["R04"].failure_modes)
        self.assertIn("LL-RL-001", by_code["R04"].lesson_ids)
        self.assertIn("LL-RL-001", by_code["T05"].lesson_ids)
        self.assertIn("LL-RL-004", by_code["R03"].lesson_ids)

        for p in patterns:
            self.assertGreaterEqual(len(p.bottlenecks), 3, f"{p.code} missing bottleneck tags")
            self.assertGreaterEqual(len(p.atom_ids), 1, f"{p.code} unbound to ATOM-GPU2ASCEND-*")
            self.assertGreaterEqual(len(p.lesson_ids), 1, f"{p.code} unbound to LL-*")

        # Live refs_v4 AST/JSON source verification
        refs_dir = REPO_ROOT / "refs_v4"
        if refs_dir.is_dir():
            verified_atoms = self.ingestor.ingest(refs=refs_dir)
            self.assertEqual(verified_atoms, self.ingestor.ingest(None))
            for les in self.ingestor.lessons():
                src_file = _resolve_gpu_kb_source(refs_dir, les.source)
                _verify_gpu_kb_anchor(src_file, les.source)

        # Pure offline resilience: copy only seed JSONs into an isolated directory without refs_v4
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            atoms_copy = tmp_p / "gpu_ecosystem_atoms.json"
            lessons_copy = tmp_p / "gpu_ecosystem_lessons.json"
            atoms_copy.write_bytes(GPU_ATOMS_SEED_PATH.read_bytes())
            lessons_copy.write_bytes(GPU_LESSONS_SEED_PATH.read_bytes())

            offline_ing = GPUEcosystemIngestor(
                atoms_seed_path=atoms_copy,
                lessons_seed_path=lessons_copy,
            )
            self.assertEqual(offline_ing.ingest(None), self.ingestor.ingest(None))
            self.assertEqual(offline_ing.lessons(), self.ingestor.lessons())

            # Validate _OFFLINE_LEADERBOARD_SNAPSHOT exactly matches live leaderboard.json when present
            if DEFAULT_LEADERBOARD_PATH.is_file():
                import autotango.kb.gpu_ecosystem_ingestor as mod

                orig_lb = mod.DEFAULT_LEADERBOARD_PATH
                try:
                    mod.DEFAULT_LEADERBOARD_PATH = tmp_p / "absent_leaderboard.json"
                    offline_tasks = offline_ing.tasks()
                finally:
                    mod.DEFAULT_LEADERBOARD_PATH = orig_lb
                self.assertEqual(offline_tasks, patterns)

    def test_negative_validation_rejects_bad_revisions_guards_and_symlinks(self) -> None:
        base_atom = encode(self.ingestor.ingest()[0])
        base_lesson = encode(self.ingestor.lessons()[0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            # 1. Unregistered guard rejected
            bad_guard_atom = dict(base_atom, guards=["guard_does_not_exist"])
            p1 = tmp_p / "bad_guard.json"
            p1.write_text(json.dumps({"atoms": [bad_guard_atom]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                GPUEcosystemIngestor(atoms_seed_path=p1).ingest()

            # 2. Tampered revision rejected
            bad_src = dict(base_atom["sources"][0], revision="000000000000")
            bad_rev_atom = dict(base_atom, sources=[bad_src])
            p2 = tmp_p / "bad_rev.json"
            p2.write_text(json.dumps({"atoms": [bad_rev_atom]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                GPUEcosystemIngestor(atoms_seed_path=p2).ingest()

            # 3. Lesson binding unknown atom_id rejected
            bad_ll = dict(base_lesson, atom_ids=["ATOM-GPU2ASCEND-NONEXISTENT"])
            p3 = tmp_p / "bad_ll.json"
            p3.write_text(json.dumps({"lessons": [bad_ll]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                GPUEcosystemIngestor(lessons_seed_path=p3).lessons()

            # 4. Symlink seed file rejected
            sym_p = tmp_p / "sym_atoms.json"
            sym_p.symlink_to(GPU_ATOMS_SEED_PATH)
            with self.assertRaises(FileNotFoundError):
                GPUEcosystemIngestor(atoms_seed_path=sym_p).ingest()


class TestGPUGuardsExecution(unittest.TestCase):
    def test_all_gpu_guards_pass_valid_baselines_and_reject_antipatterns(self) -> None:
        self.assertGreaterEqual(len(GPU_GUARDS), 20)
        f_pair, _ = pair()
        ms_ctx = _make_ctx(load_profile("ms_v3_moe"), world_size=16)
        tt_ctx = _make_ctx(load_profile("tt_v4_graph"), world_size=16)
        ms_fsir = MindSpeedAdapter().normalize({}, ms_ctx)
        tt_fsir = TorchTitanNPUAdapter().normalize({}, tt_ctx)

        for g_name, g_fn in ALL_KNOWN_GUARDS.items():
            self.assertTrue(g_fn(f_pair), f"{g_name} rejected valid pair baseline")
            self.assertTrue(g_fn(ms_fsir), f"{g_name} rejected valid MindSpeed baseline")
            self.assertTrue(g_fn(tt_fsir), f"{g_name} rejected valid TorchTitan baseline")

        # 1. FP8 on 910B or FP8 AllReduce(sum) rejected
        fp8_910b = replace(ms_fsir, profile="ms_910b_dense", sched=replace(ms_fsir.sched, dtype="fp8"))
        self.assertFalse(GPU_GUARDS["guard_gpu_fp8_arch_and_block_scale"](fp8_910b))
        fp8_ar = replace(
            f_pair,
            comm=replace(f_pair.comm, ops=(replace(f_pair.comm.ops[0], dtype="fp8"),)),
        )
        self.assertFalse(GPU_GUARDS["guard_gpu_fp8_arch_and_block_scale"](fp8_ar))
        self.assertFalse(GPU_GUARDS["guard_gpu_zeropp_qz_no_lowbit_rs_sum"](fp8_ar))

        # 2. UserBuffers pass or tp_mc2 + moe_mc2 conflict rejected
        ub_fsir = replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("cuda_userbuffers_ipc",)))
        self.assertFalse(GPU_GUARDS["guard_gpu_userbuffers_to_mc2"](ub_fsir))
        mc2_conflict = replace(
            ms_fsir,
            options=replace(ms_fsir.options, tp_mc2=True, moe_mc2=True, sequence_parallel=True),
        )
        self.assertFalse(GPU_GUARDS["guard_gpu_userbuffers_to_mc2"](mc2_conflict))

        # 3. Packed thd dense 4D mask or missing reset rejected
        bad_thd = replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="thd_no_mask_reset"))
        self.assertFalse(GPU_GUARDS["guard_gpu_packed_thd_to_tnd_mask_reset"](bad_thd))

        # 4. DeepEP with EP == 1 rejected
        bad_deepep = replace(
            tt_fsir,
            comm=replace(tt_fsir.comm, dispatcher="deepep"),
            parallel=replace(tt_fsir.parallel, ep=1),
        )
        self.assertFalse(GPU_GUARDS["guard_gpu_deepep_hierarchical_plane"](bad_deepep))

        # 5. DualPipeV with PP == 1 rejected
        bad_dpv = replace(ms_fsir, sched=replace(ms_fsir.sched, schedule="dualpipev"))
        self.assertFalse(GPU_GUARDS["guard_gpu_dualpipe_zerobubble_910b_hbm"](bad_dpv))

        # 6. Aux-loss-free bias inside autograd rejected
        bad_aux = replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="aux_bias_in_autograd"))
        self.assertFalse(GPU_GUARDS["guard_gpu_aux_loss_free_bias_sync"](bad_aux))

        # 7. FSDP2 / VirtualOptimizer with Muon rejected
        bad_muon = replace(
            tt_fsir,
            sched=replace(tt_fsir.sched, optimizer="muon"),
            options=replace(tt_fsir.options, virtual_optimizer=True),
        )
        self.assertFalse(GPU_GUARDS["guard_gpu_fsdp2_stream_alloc_and_offload"](bad_muon))

        # 8. ACLGraph precompiled + ep_overlap != off rejected
        bad_acl = replace(
            tt_fsir,
            graph=replace(tt_fsir.graph, ep_overlap="auto"),
            options=replace(tt_fsir.options, precompiled=True),
        )
        self.assertFalse(GPU_GUARDS["guard_gpu_aclgraph_static_capture"](bad_acl))

        # 9. TBO 64-AIV busy-wait comm & Serving floor violations rejected
        self.assertFalse(
            GPU_GUARDS["guard_gpu_tbo_aiv_comm_quota"](
                replace(tt_fsir, graph=replace(tt_fsir.graph, passes=("aiv_64_busy_wait_comm",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_gpu_serving_generalist_floor"](
                replace(tt_fsir, graph=replace(tt_fsir.graph, passes=("unbounded_prefill_chunk_16k",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_gpu_2npu_dense_dp_over_tp_serving"](
                replace(ms_fsir, parallel=replace(ms_fsir.parallel, tp=3))
            )
        )

        # 10. RL LFM2.5 conv boundary reset, TP2 conv sharding, sleep/wake flush, freshness, rmpad, master weights, 4-role PPO, workload invariance
        lfm_fsir = replace(
            ms_fsir,
            workload=replace(ms_fsir.workload, model="lfm25_1p2b", hidden=1538),
            parallel=replace(ms_fsir.parallel, tp=2),
        )
        self.assertFalse(GPU_GUARDS["guard_rl_lfm25_fsdp2_to_tp_conv_shard"](lfm_fsir))
        self.assertFalse(
            GPU_GUARDS["guard_rl_lfm25_packed_conv_boundary_reset"](
                replace(ms_fsir, options=replace(ms_fsir.options, routing_bucket="conv_bleed_across_docs"))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_rl_sleep_wake_kv_and_graph_flush"](
                replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("wake_without_kv_prefix_flush",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_rl_disagg_on_policy_freshness"](
                replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("async_stale_policy_lag_gt_0",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_rl_rmpad_vocab_logits_oom_and_fp32_kl"](
                replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("full_padded_fp32_vocab_logits",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_rl_hybrid_engine_master_weight_continuity"](
                replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("drop_fp32_master_on_rollout_sleep",)))
            )
        )
        self.assertFalse(
            GPU_GUARDS["guard_rl_ppo_4role_frozen_inference_isolation"](
                replace(ms_fsir, graph=replace(ms_fsir.graph, passes=("ref_rm_autograd_enabled",)))
            )
        )
        broken_tokens = replace(ms_fsir, workload=replace(ms_fsir.workload, step_tokens=123))
        self.assertFalse(GPU_GUARDS["guard_rl_anti_cheat_workload_invariance"](broken_tokens))


class TestExplicitTrainingHGRInjection(unittest.TestCase):
    """Explicitly inject GPUEcosystemIngestor atoms & lessons into TrainingHGR without altering defaults."""

    @classmethod
    def setUpClass(cls) -> None:
        base_atoms = TrainingIngestor().ingest(None)
        base_lessons = load_lessons()
        gpu_ingestor = GPUEcosystemIngestor()
        cls.gpu_atoms = gpu_ingestor.ingest(None)
        cls.gpu_lessons = gpu_ingestor.lessons()
        cls.kir_kb = KIRKnowledgeBase.load_or_default()
        cls.hgr = TrainingHGR(
            [*base_atoms, *cls.gpu_atoms],
            [*base_lessons, *cls.gpu_lessons],
            cls.kir_kb,
        )
        cls.ms_ctx = _make_ctx(load_profile("ms_v3_moe"), world_size=64)
        cls.tt_ctx = _make_ctx(load_profile("tt_v4_graph"), world_size=16)

    def test_megatron_packed_thd_and_async_tp_retrieval(self) -> None:
        # T03 Packed-Document thd -> TND FlashAttention query
        q_t03 = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="kir",
            terms=("thd", "packed_doc", "reset_attention_mask", "T03"),
            signals=("many_boundary",),
            dead_ends=(),
            top_k=5,
        )
        ret_t03 = self.hgr.retrieve(q_t03, self.ms_ctx)
        hit_ids = [h.atom_id for h in ret_t03.hits]
        self.assertIn("ATOM-GPU2ASCEND-MCORE-08-PACKED-THD-FLASH-ATTN", hit_ids)
        thd_hit = next(h for h in ret_t03.hits if h.atom_id == "ATOM-GPU2ASCEND-MCORE-08-PACKED-THD-FLASH-ATTN")
        self.assertIn("LL-GPU2ASCEND-003", thd_hit.lesson_ids)
        self.assertIn("guard_gpu_packed_thd_to_tnd_mask_reset", ret_t03.guard_ids)

        # T02 Async-TP UserBuffers -> Ascend MC2 query
        q_t02 = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="comm",
            terms=("async_tp", "userbuffers", "mc2", "T02"),
            signals=("comm_exposed",),
            dead_ends=(),
            top_k=5,
        )
        ret_t02 = self.hgr.retrieve(q_t02, self.ms_ctx)
        t02_ids = [h.atom_id for h in ret_t02.hits]
        self.assertIn("ATOM-GPU2ASCEND-MCORE-04-ASYNC-TP-MC2", t02_ids)
        mc2_hit = next(h for h in ret_t02.hits if h.atom_id == "ATOM-GPU2ASCEND-MCORE-04-ASYNC-TP-MC2")
        self.assertIn("LL-GPU2ASCEND-002", mc2_hit.lesson_ids)
        self.assertIn("guard_gpu_userbuffers_to_mc2", ret_t02.guard_ids)

    def test_deepseek_fp8_mxfp8_and_deepep_950dt_retrieval(self) -> None:
        q_fp8 = Query(
            framework="torchtitan_npu",
            profile="tt_v4_graph",
            layer="kir",
            terms=("deepgemm", "finegrained_fp8", "1x128", "mxfp8"),
            signals=("950dt_mmad_mx",),
            dead_ends=(),
            top_k=5,
        )
        ret_fp8 = self.hgr.retrieve(q_fp8, self.tt_ctx)
        self.assertIn("ATOM-GPU2ASCEND-DSV34-06-FINEGRAINED-FP8-GEMM-1X128", [h.atom_id for h in ret_fp8.hits])
        fp8_hit = next(h for h in ret_fp8.hits if h.atom_id == "ATOM-GPU2ASCEND-DSV34-06-FINEGRAINED-FP8-GEMM-1X128")
        self.assertIn("LL-GPU2ASCEND-001", fp8_hit.lesson_ids)
        self.assertGreater(fp8_hit.hw_cosine, 0.0)
        self.assertIn("guard_gpu_fp8_arch_and_block_scale", ret_fp8.guard_ids)

        q_ep = Query(
            framework="torchtitan_npu",
            profile="tt_v4_graph",
            layer="comm",
            terms=("deepep", "950dt", "uboe", "netlayer", "combine_bottleneck"),
            signals=("incast",),
            dead_ends=(),
            top_k=5,
        )
        ret_ep = self.hgr.retrieve(q_ep, self.tt_ctx)
        self.assertIn("ATOM-GPU2ASCEND-DSV34-03-DEEPEP-950DT-MULTINETLAYER-UBOE", [h.atom_id for h in ret_ep.hits])
        self.assertIn("guard_gpu_deepep_hierarchical_plane", ret_ep.guard_ids)

    def test_verl_rl_r02_r03_16x_and_r04_lfm25_conv_reset_retrieval(self) -> None:
        # R02 / R03 Actor-Rollout heterogeneous disaggregated pipeline + 4-role PPO (>16x)
        q_r03 = Query(
            framework="verl",
            profile="R03",
            layer="sched",
            terms=("verl", "actor_rollout_disagg", "4_role_ppo", "16x_speedup", "R03"),
            signals=("source_rejection",),
            dead_ends=(),
            top_k=5,
        )
        ret_r03 = self.hgr.retrieve(q_r03, self.tt_ctx)
        r03_ids = {h.atom_id for h in ret_r03.hits}
        self.assertIn("ATOM-GPU2ASCEND-RL-02-ACTOR-ROLLOUT-DISAGG-ASYNC-PIPE", r03_ids)
        self.assertIn("ATOM-GPU2ASCEND-RL-03-PPO-4ROLE-COLOC-MICROBATCH-FUSION", r03_ids)
        self.assertIn("guard_rl_disagg_on_policy_freshness", ret_r03.guard_ids)
        self.assertIn("guard_rl_ppo_4role_frozen_inference_isolation", ret_r03.guard_ids)
        self.assertIn("guard_rl_anti_cheat_workload_invariance", ret_r03.guard_ids)

        # Mandatory guards remain untruncated even at top_k=1
        ret_r03_top1 = self.hgr.retrieve(replace(q_r03, top_k=1), self.tt_ctx)
        self.assertEqual(len(ret_r03_top1.hits), 1)
        self.assertEqual(ret_r03_top1.guard_ids, ret_r03.guard_ids)

        # R04 / T05 LFM2.5 packed-doc short-conv boundary state zeroing
        q_r04 = Query(
            framework="verl",
            profile="R04",
            layer="kir",
            terms=("lfm25", "short_conv", "packed_doc", "state_reset", "R04", "T05"),
            signals=("document_leaks",),
            dead_ends=(),
            top_k=4,
        )
        ret_r04 = self.hgr.retrieve(q_r04, self.tt_ctx)
        self.assertEqual(ret_r04.hits[0].atom_id, "ATOM-GPU2ASCEND-RL-05-PACKED-DOC-LFM25-CONV-STATE-RESET")
        self.assertIn("LL-RL-001", ret_r04.hits[0].lesson_ids)
        self.assertIn("guard_rl_lfm25_packed_conv_boundary_reset", ret_r04.guard_ids)

    def test_serving_sglang_vllm_zeropp_penalties_and_v1_maturity_isolation(self) -> None:
        # SGLang S10 2-NPU DP2 vs TP2 joint serving
        q_s10 = Query(
            framework="sglang",
            profile="S10",
            layer="parallel",
            terms=("sglang", "qwen3_14b", "dp2_vs_tp2", "two_npu_serving", "S10"),
            signals=(),
            dead_ends=(),
            top_k=4,
        )
        ret_s10 = self.hgr.retrieve(q_s10, self.ms_ctx)
        self.assertEqual(ret_s10.hits[0].atom_id, "ATOM-GPU2ASCEND-SERVE-04-TWO-NPU-DP2-VS-TP2-JOINT")
        self.assertIn("LL-GPU2ASCEND-012", ret_s10.hits[0].lesson_ids)
        self.assertGreater(ret_s10.diversity, 0.7)

        # vLLM-Ascend S11 TBO + ACLGraph
        q_s11 = Query(
            framework="vllm_ascend",
            profile="S11",
            layer="graph",
            terms=("tbo", "two_batch_overlap", "aclgraph", "piecewise_capture", "S11"),
            signals=("aiv_contention",),
            dead_ends=(),
            top_k=4,
        )
        ret_s11 = self.hgr.retrieve(q_s11, self.tt_ctx)
        s11_ids = {h.atom_id for h in ret_s11.hits}
        self.assertIn("ATOM-GPU2ASCEND-SERVE-06-TWO-BATCH-OVERLAP-TBO", s11_ids)
        self.assertIn("ATOM-GPU2ASCEND-SERVE-07-ACLGRAPH-PIECEWISE-CAPTURE", s11_ids)
        tbo_hit = next(h for h in ret_s11.hits if h.atom_id == "ATOM-GPU2ASCEND-SERVE-06-TWO-BATCH-OVERLAP-TBO")
        self.assertGreater(tbo_hit.coupling, 0.0)

        # DeepSpeed ZeRO++ qZ soft negative penalty & hard taboo removal
        q_qz = Query(
            framework="deepspeed",
            profile="ms_v3_moe",
            layer="comm",
            terms=("zeropp", "qz", "quantized_gradients"),
            signals=(),
            dead_ends=(),
            top_k=20,
        )
        ret_qz = self.hgr.retrieve(q_qz, self.ms_ctx)
        qz_clean = next(h for h in ret_qz.hits if h.atom_id == "ATOM-GPU2ASCEND-ZEROPP-02-QZ-GRAD-COMM-QUANT")
        self.assertEqual(qz_clean.penalty, 1.0)
        self.assertEqual(ret_qz.hits[0].atom_id, "ATOM-GPU2ASCEND-ZEROPP-02-QZ-GRAD-COMM-QUANT")

        ret_qz_soft = self.hgr.retrieve(
            replace(q_qz, dead_ends=("hccl_fp8_int4_reduce_scatter_sum_overflow",)),
            self.ms_ctx,
        )
        qz_soft = next(h for h in ret_qz_soft.hits if h.atom_id == "ATOM-GPU2ASCEND-ZEROPP-02-QZ-GRAD-COMM-QUANT")
        self.assertEqual(qz_soft.penalty, 0.5)
        self.assertAlmostEqual(qz_soft.score, qz_clean.score * 0.5, places=5)

        ret_qz_hard = self.hgr.retrieve(
            replace(q_qz, dead_ends=("hard:hccl_fp8_int4_reduce_scatter_sum_overflow",)),
            self.ms_ctx,
        )
        self.assertNotIn(
            "ATOM-GPU2ASCEND-ZEROPP-02-QZ-GRAD-COMM-QUANT",
            {h.atom_id for h in ret_qz_hard.hits},
        )

        # LL-TRAIN-004 V1 virtual posterior maturity cap preserved on GPU2ASCEND atoms
        local_hgr = TrainingHGR(self.gpu_atoms, self.gpu_lessons, KIRKnowledgeBase())
        target_aid = "ATOM-GPU2ASCEND-SERVE-04-TWO-NPU-DP2-VS-TP2-JOINT"
        local_hgr.refresh(
            (),
            (
                Posterior(
                    atom_id=target_aid,
                    scope_id="S10",
                    level="V1",
                    trials=15,
                    wins=15,
                    maturity="L4_STANDARD",
                    receipt_ids=(),
                ),
            ),
        )
        ret_capped = local_hgr.retrieve(q_s10, self.ms_ctx)
        hit_capped = next(h for h in ret_capped.hits if h.atom_id == target_aid)
        self.assertEqual(hit_capped.maturity, "L1_PATTERN")


if __name__ == "__main__":
    unittest.main()
