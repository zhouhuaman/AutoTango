"""Comprehensive Unit & End-to-End Integration Tests for AutoTango v1.0 + v2.0."""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    MAX_WORKER_HINT_BYTES,
    REPO_ROOT,
    AscendAnalyticalCostModel,
    AscendEcosystemIngestor,
    AscendHistoryIngestor,
    Ascend950FieldKBIngestor,
    AutoTangoRSISession,
    CANNbotKnowledgeIngestor,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    MetaEvolutionAOS,
    MsprofReportParser,
    PreBoardAccuracyVerifier,
    PreBoardCompileVerifier,
    RSIGenome,
    WorkerSupervisorBridge,
    __version__,
    ensure_safe_write_path,
    sanitize_text,
)
from autotango.cli import generate_plan_bundle, main as cli_main
from autotango.evolution.coevolution import BiShengIRCoEvolutionEngine, CoEvoIndividual, PassChromosome
from autotango.evolution.egir import (
    CANONICAL_IMMUTABLE_GUARDS,
    MutationEdge,
    kir_guided_mutate,
    occam_prune_mutate,
    regime_split_mutate,
    regime_subtree_crossover,
)
from autotango.evolution.ir import (
    REGIME_LARGE,
    REGIME_MID,
    REGIME_TINY,
    build_canonical_schedule_ir,
    mutate_engine_aiv_to_aic,
    mutate_grid_wave,
    mutate_pipeline_depth,
    mutate_ub_tiling_ratio,
    splice_multi_regime_dispatch,
)
from autotango.evolution.selector import (
    CausalBayesianGeneSelector,
    EarlyStopCircuitBreaker,
    EliteCell,
    MAPElitesArchive,
    legacy_v6_route_score,
)
from autotango.kb.adapters import get_backend_adapter
from autotango.kb.hardware import ASCEND_910B2, ASCEND_950DT, get_hardware_spec
from autotango.kb.kir import gene_to_kir_atom, kir_atom_to_gene
from autotango.kb.seed_genes import build_seed_gene_bank
from autotango.memory.auto_memory import build_naive_baseline_genome
from autotango.memory.episodic import EpisodicLedger
from autotango.memory.semantic import RSIAssetMiner, SemanticDistiller
from autotango.memory.working import MAX_BRIEF_BYTES, WorkingMemoryBriefBuilder
from autotango.verification.contract import (
    build_verification_suite,
    parse_operator_contract,
    run_local_s3_adversarial_harness,
)
from autotango.verification.cost_model import WorkloadCase
from autotango.verification.microscope import MsprofCausalMicroscope
from autotango.verification.preboard import simulate_bf16, simulate_fp16

MANDATORY_GENE_IDS = [
    "G01_SUBWAVE_DYNAMIC_LOW_GRID",
    "G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
    "G03_CONTRACT_INPLACE_2N_ELISION",
    "G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
    "G05_UB_MULTI_ITER_REGISTER_PERSISTENCE",
    "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE",
    "G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD",
    "G08_UB_HISTOGRAM_RADIX_SELECT",
    "G09_COALESCED_2D_TILE_TRANSPOSE_UB",
    "G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP",
    "G11_SEGMENT_CSR_TWO_STAGE_REDUCTION",
    "G12_ALGORITHMIC_STRENGTH_REDUCTION_BINARY_SIMD",
    "AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS",
    "AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
    "AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD",
    "AP04_SIMDVF_6KB_THREAD_STACK_CAP",
]


# =========================================================================
# v1.0 Backward-Compatible Core Test Suite (13 Tests)
# =========================================================================

class TestPillar1KnowledgeBase(unittest.TestCase):
    def test_hardware_specs_950dt_and_910b2(self) -> None:
        self.assertEqual(__version__, "3.0.0")
        hw950 = get_hardware_spec("950DT")
        self.assertEqual(hw950.aic_cores, 32)
        self.assertEqual(hw950.aiv_cores, 64)
        self.assertEqual(hw950.ub_size_kb, 248)
        self.assertEqual(hw950.l1_size_kb, 512)
        self.assertEqual(hw950.l2_size_mb, 128)
        self.assertEqual(hw950.dma_align_bytes, 32)
        self.assertAlmostEqual(hw950.single_wave_launch_floor_us, 1.05)
        self.assertAlmostEqual(hw950.simdvf_thread_stack_cap_kb, 6.0)
        self.assertTrue(hw950.supports_tla_regbase)
        self.assertLessEqual(hw950.recommend_subwave_grid(16384), 8)

        hw910 = get_hardware_spec("910B2")
        self.assertEqual(hw910.aic_cores, 24)
        self.assertEqual(hw910.aiv_cores, 48)
        self.assertEqual(hw910.ub_size_kb, 192)
        self.assertFalse(hw910.supports_tla_regbase)

    def test_seed_gene_bank_completeness_and_three_projections(self) -> None:
        bank = build_seed_gene_bank()
        self.assertGreaterEqual(len(bank), 16)
        for gid in MANDATORY_GENE_IDS:
            self.assertIn(gid, bank, f"Missing mandatory RSI gene {gid}")
            gene = bank.get(gid)
            for backend in ("tilelang", "triton", "ascend_npu_ir"):
                proj = gene.get_projection(backend)
                self.assertTrue(proj.primitives, f"{gid} missing primitives for {backend}")
                self.assertTrue(proj.code_snippet, f"{gid} missing snippet for {backend}")

    def test_three_backend_adapters_projection(self) -> None:
        bank = build_seed_gene_bank()
        genes = [
            bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID"),
            bank.get("G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER"),
            bank.get("G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE"),
        ]
        guards = [
            bank.get("AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS"),
            bank.get("AP02_BF16_FP16_CANCELLATION_FP32_ACCUM"),
            bank.get("AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD"),
            bank.get("AP04_SIMDVF_6KB_THREAD_STACK_CAP"),
        ]
        ir = build_canonical_schedule_ir(
            op_name="MhcPostGrad",
            archetype="matmul_conv",
            hw=ASCEND_950DT,
            selected_genes=genes,
            guard_genes=guards,
        )

        tl_art = get_backend_adapter("tilelang").project(ir, ASCEND_950DT, genes, guards)
        self.assertIn("import tilelang", tl_art.code_skeleton)
        self.assertIn("@T.prim_func", tl_art.code_skeleton)
        self.assertIn("T.MixedKernel", tl_art.code_skeleton)
        self.assertIn("T.gemm_v0", tl_art.code_skeleton)
        self.assertIn("T.fill(acc_ub, 0.0)", tl_art.code_skeleton)
        self.assertNotIn("import triton", tl_art.code_skeleton)

        tr_art = get_backend_adapter("triton").project(ir, ASCEND_950DT, genes, guards)
        self.assertIn("@triton.jit", tr_art.code_skeleton)
        self.assertIn("@triton.autotune", tr_art.code_skeleton)
        self.assertIn("tl.make_block_ptr", tr_art.code_skeleton)
        self.assertIn("tl.dot", tr_art.code_skeleton)
        self.assertIn("tl.where", tr_art.code_skeleton)

        ir_art_950 = get_backend_adapter("ascend_npu_ir").project(ir, ASCEND_950DT, genes, guards)
        self.assertIn('#hacc.target<"Ascend950DT_9582">', ir_art_950.code_skeleton)
        self.assertIn("hacc.entry", ir_art_950.code_skeleton)
        self.assertIn("hivm.hir.mmadL1", ir_art_950.code_skeleton)
        self.assertIn("#hivm.tcore_type<CUBE>", ir_art_950.code_skeleton)
        self.assertIn("init_out_buffer = true", ir_art_950.code_skeleton)
        self.assertTrue(any("--enable-auto-multi-buffer=" in f for f in ir_art_950.compile_options))
        self.assertIn("--enable-tla-mode=true", ir_art_950.compile_options)

        ir_art_910 = get_backend_adapter("ascend_npu_ir").project(ir, ASCEND_910B2, genes, guards)
        self.assertIn('#hacc.target<"Ascend910B2">', ir_art_910.code_skeleton)
        self.assertNotIn("--enable-tla-mode=true", ir_art_910.compile_options)


class TestPillar2EvolutionAndCoEvolution(unittest.TestCase):
    def test_schedule_ir_mutations_and_crossover(self) -> None:
        bank = build_seed_gene_bank()
        base = build_canonical_schedule_ir(
            op_name="MoeReRouting",
            archetype="routing_scatter",
            hw=ASCEND_950DT,
            selected_genes=[bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID")],
            guard_genes=[bank.get("AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS")],
        )
        h0 = base.compute_hash()
        m_grid = mutate_grid_wave(base, ASCEND_950DT, factor=0.5)
        self.assertEqual(m_grid.parent_hash, h0)
        self.assertNotEqual(m_grid.compute_hash(), h0)

        m_ub = mutate_ub_tiling_ratio(base, ASCEND_950DT, target_ratio=0.82)
        self.assertLessEqual(
            m_ub.dispatch_plan.get_regime(REGIME_MID).estimated_ub_bytes(),
            int(ASCEND_950DT.ub_size_bytes * 0.88),
        )

        m_pipe = mutate_pipeline_depth(base, ASCEND_950DT, stages=3)
        self.assertEqual(m_pipe.dispatch_plan.get_regime(REGIME_MID).pipeline_stages, 3)

        m_aic = mutate_engine_aiv_to_aic(base, ASCEND_950DT)
        self.assertEqual(m_aic.dispatch_plan.get_regime(REGIME_LARGE).engine, "MIX_CV")

        spliced = splice_multi_regime_dispatch(m_grid, m_aic)
        self.assertEqual(
            spliced.dispatch_plan.get_regime(REGIME_TINY).max_grid,
            m_grid.dispatch_plan.get_regime(REGIME_TINY).max_grid,
        )
        self.assertEqual(spliced.dispatch_plan.get_regime(REGIME_LARGE).engine, "MIX_CV")

    def test_selector_circuit_breaker_and_map_elites(self) -> None:
        self.assertGreater(legacy_v6_route_score(0.8, 0.2, 1.0), 0.5)
        bank = build_seed_gene_bank()
        selector = CausalBayesianGeneSelector(bank, seed=7)
        breaker = EarlyStopCircuitBreaker(min_meaningful_gain_pct=3.0, max_stagnant_streak=2)

        self.assertFalse(breaker.record_outcome("launch_geometry", "KEEP", 1.2))
        self.assertTrue(breaker.record_outcome("launch_geometry", "KEEP", 2.1))
        self.assertTrue(breaker.is_pruned("launch_geometry"))

        selected, guards = selector.select_top_genes(
            hw=ASCEND_950DT,
            active_bottlenecks=["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
            archetype="routing_scatter",
            top_k=3,
            circuit_breaker=breaker,
        )
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(g.family != "launch_geometry" for _, g in selected))
        self.assertGreaterEqual(len(guards), 4)

        ts_selected, _ = selector.select_top_genes(
            hw=ASCEND_950DT,
            active_bottlenecks=["MULTI_KERNEL_CHAIN"],
            archetype="sort_select",
            top_k=2,
            mode="thompson",
        )
        self.assertEqual(len(ts_selected), 2)

        archive = MAPElitesArchive()
        self.assertTrue(
            archive.update(
                EliteCell(REGIME_TINY, "LAUNCH_TAX_BOUND", "h1", 60.0, ["G01"], "tilelang", "Unique")
            )
        )
        self.assertFalse(
            archive.update(
                EliteCell(REGIME_TINY, "LAUNCH_TAX_BOUND", "h2", 58.0, ["G01"], "tilelang", "Unique")
            )
        )
        self.assertTrue(
            archive.update(
                EliteCell(REGIME_TINY, "LAUNCH_TAX_BOUND", "h3", 64.5, ["G01"], "tilelang", "Unique")
            )
        )
        self.assertEqual(archive.get_elite(REGIME_TINY, "LAUNCH_TAX_BOUND").ir_hash, "h3")

    def test_bishengir_schedule_pass_coevolution(self) -> None:
        bank = build_seed_gene_bank()
        ir = build_canonical_schedule_ir(
            op_name="MhcPostGrad",
            archetype="matmul_conv",
            hw=ASCEND_950DT,
            selected_genes=[bank.get("G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE")],
            guard_genes=[bank.get("AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS")],
        )
        engine = BiShengIRCoEvolutionEngine(seed=123)
        best_ind, history = engine.evolve(
            base_ir=ir,
            hw=ASCEND_950DT,
            active_bottlenecks=["CUBE_OFFLOAD_CANDIDATE", "HBM_BW_OR_TAIL_SPLIT"],
            generations=4,
            pop_size=6,
        )
        self.assertGreaterEqual(best_ind.synergy_fitness, history[0])

        bad_pc = PassChromosome(enable_tla_mode=True, enable_tla_cv_pipelining=True)
        bad_ind = CoEvoIndividual(schedule_ir=ir, pass_chromosome=bad_pc)
        score_910 = engine.evaluate_synergy(bad_ind, ASCEND_910B2, ["CUBE_OFFLOAD_CANDIDATE"])
        self.assertLess(score_910, best_ind.synergy_fitness)


class TestPillar3VerificationAndMicroscope(unittest.TestCase):
    def test_contract_parser_and_s3_20x_dirty_buffer_gate(self) -> None:
        contract = parse_operator_contract("MoeReRouting", repo_root=REPO_ROOT)
        self.assertEqual(contract.archetype, "routing_scatter")
        suite = build_verification_suite(contract)
        self.assertEqual([s.stage_id for s in suite.stages], ["S0", "S1", "S2", "S3"])
        probe_ids = {p.probe_id for p in suite.adversarial_probes}
        self.assertIn("P01_DIRTY_OUTPUT_20X_REENTRY", probe_ids)
        self.assertIn("P02_IEEE_NAN_INF_OOB_COORDS", probe_ids)

        def ref_fn(xs, n):
            return [2.0 * xs[i] + 1.0 for i in range(n)]

        def buggy_dirty_kernel(src, out_buf, n):
            if n == 0:
                return out_buf
            for i in range(n):
                if out_buf[i] != out_buf[i]:
                    out_buf[i] = 2.0 * src[i] + 1.0
                else:
                    out_buf[i] += 2.0 * src[i] + 1.0
            return out_buf

        res_dirty = run_local_s3_adversarial_harness(buggy_dirty_kernel, ref_fn)
        self.assertFalse(res_dirty["passed"])
        self.assertFalse(res_dirty["probes"]["P01_DIRTY_OUTPUT_20X_REENTRY"])

        def buggy_inf_mul_kernel(src, out_buf, n):
            if n == 0:
                return out_buf
            blk = len(src)
            for i in range(min(blk, len(out_buf))):
                mask = 1.0 if i < n else 0.0
                val = (2.0 * src[i] + 1.0) * mask
                out_buf[i] = val
            if any(x != x for x in out_buf[:blk]):
                out_buf[0] = float("nan")
            return out_buf

        res_inf = run_local_s3_adversarial_harness(buggy_inf_mul_kernel, ref_fn)
        self.assertFalse(res_inf["passed"])
        self.assertFalse(res_inf["probes"]["P02_IEEE_NAN_INF_OOB_COORDS"])

        def guarded_kernel(src, out_buf, n):
            if n == 0:
                return out_buf
            for i in range(n):
                safe_idx = min(max(i, 0), n - 1)
                val_f64 = float(src[safe_idx])
                out_buf[i] = 2.0 * val_f64 + 1.0
            return out_buf

        res_ok = run_local_s3_adversarial_harness(guarded_kernel, ref_fn)
        self.assertTrue(res_ok["passed"], f"Expected guarded kernel to pass S3: {res_ok}")

    def test_proto_yaml_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            op_dir = tmp_root / "ops" / "MockProtoOp"
            op_dir.mkdir(parents=True)
            (op_dir / "proto.yaml").write_text(
                "inputs:\n  - query: bfloat16\n  - key: bfloat16\n"
                "outputs:\n  - attn_out: bfloat16\n"
                "dtypes: [bfloat16, float16]\n"
                "allow_inplace: true\n",
                encoding="utf-8",
            )
            c = parse_operator_contract("MockProtoOp", repo_root=tmp_root)
            self.assertTrue(c.allow_inplace)
            self.assertEqual(len(c.inputs), 2)
            self.assertIn("bfloat16", c.dtypes)

    def test_msprof_causal_microscope_cache_and_reconstructed_ops(self) -> None:
        microscope = MsprofCausalMicroscope(repo_root=REPO_ROOT)
        for op_name in ("MoeReRouting", "Unique", "MhcPostGrad"):
            diag = microscope.diagnose(op_name, arch="950DT")
            self.assertEqual(diag.op_name, op_name)
            self.assertEqual(sum(diag.bottleneck_histogram.values()), 20)
            self.assertLessEqual(len(diag.top_loss_cases), 6)
            self.assertGreater(len(diag.triggered_gene_ids), 0)
            self.assertIn("mandatory_guards", diag.f2_accuracy_contract)


class TestPillar4MemoryRSIClosedLoopAndSecurity(unittest.TestCase):
    def test_working_memory_brief_strict_4096_byte_cap(self) -> None:
        builder = WorkingMemoryBriefBuilder(repo_root=REPO_ROOT, assets_dir=ASSETS_DIR)
        for op in ("MoeReRouting", "Unique", "MhcPostGrad", "AddRmsNormDynamicQuant", "TensorProgramVm"):
            for backend in ("tilelang", "triton", "ascend_npu_ir"):
                brief = builder.build_brief(op_name=op, backend=backend, arch="950DT")
                b_len = len(brief.encode("utf-8"))
                self.assertLessEqual(
                    b_len,
                    MAX_BRIEF_BYTES,
                    f"Brief for {op}/{backend} exceeded 4096 bytes: {b_len}",
                )
                self.assertIn(op, brief)
                self.assertIn("S0->S3", brief)

    def test_episodic_genealogy_and_semantic_bayesian_feedback_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_path = tmp_dir / "gene_bank.json"
            ledger_path = tmp_dir / "episodic_ledger.jsonl"

            bank = build_seed_gene_bank()
            bank.save(bank_path, allowed_root=tmp_dir)
            g01_before = bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID").posterior_win_rate

            ledger = EpisodicLedger(ledger_path=ledger_path, allowed_root=tmp_dir)
            distiller = SemanticDistiller(gene_bank_path=bank_path, allowed_root=tmp_dir)

            ep1 = ledger.append_episode(
                op_name="MoeReRouting",
                backend="tilelang",
                genes=["G01_SUBWAVE_DYNAMIC_LOW_GRID"],
                verdict="KEEP",
                delta_pct=12.5,
                std_score=62.6,
                note=(
                    "Tested on "
                    + ("0" * 4 + "5")
                    + " node "
                    + ".".join(["122", "9", "1", "2"])
                    + " with token "
                    + "cnb"
                    + "_secret12345"
                ),
            )
            self.assertNotIn("122.9.", ep1.note)
            self.assertNotIn("cnb_", ep1.note)
            self.assertIn("<NPU_NODE>", ep1.note)
            self.assertIn("<REDACTED_TOKEN>", ep1.note)

            updated_bank, _ = distiller.distill_episode(ep1)
            self.assertGreater(
                updated_bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID").posterior_win_rate,
                g01_before,
            )

            ep2 = ledger.append_episode(
                op_name="MoeReRouting",
                backend="tilelang",
                genes=["G03_CONTRACT_INPLACE_2N_ELISION"],
                verdict="HIDDEN_FAIL",
                delta_pct=-100.0,
                note="Mutated read-only input tensor",
            )
            self.assertEqual(ep2.parent_hash, ep1.ir_hash)
            dag = ledger.build_dag(op_name="MoeReRouting")
            self.assertTrue(
                dag.is_dead_end_combo("MoeReRouting", "tilelang", ["G03_CONTRACT_INPLACE_2N_ELISION"])
            )
            self.assertEqual(len(dag.lineage_chain(ep2.ir_hash)), 2)

            updated_bank2, _ = distiller.distill_episode(ep2)
            self.assertEqual(
                updated_bank2.get("G03_CONTRACT_INPLACE_2N_ELISION").hidden_fail_count,
                1,
            )

    def test_60_operator_asset_mining_and_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            miner = RSIAssetMiner(
                repo_root=REPO_ROOT,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            payload, bank = miner.mine_all()
            if (REPO_ROOT / "ops").is_dir():
                self.assertEqual(payload["summary"]["total_operators"], 60)
                self.assertEqual(payload["summary"]["total_cases_analyzed"], 1200)
            self.assertTrue((tmp_assets / "rsi_60ops_assets.json").is_file())
            self.assertTrue((tmp_assets / "gene_bank.json").is_file())
            self.assertGreaterEqual(len(bank), 16)

            for backend in ("tilelang", "triton", "ascend_npu_ir"):
                bundle = generate_plan_bundle(
                    op_name="MoeReRouting",
                    backend=backend,
                    arch="950DT",
                    repo_root=REPO_ROOT,
                    assets_dir=tmp_assets,
                )
                self.assertEqual(bundle["backend"], backend)
                self.assertTrue(bundle["projected_artifact"]["code_skeleton"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["diagnose", "--op", "Unique", "--json"]), 0)
            self.assertEqual(cli_main(["brief", "--op", "MhcPostGrad", "--backend", "ascend_npu_ir"]), 0)
            self.assertEqual(cli_main(["plan", "--op", "MoeReRouting", "--backend", "triton", "--json"]), 0)
            self.assertEqual(cli_main(["query-kir", "--op", "MoeReRouting", "--json"]), 0)
            self.assertEqual(cli_main(["precheck", "--op", "MoeReRouting", "--backend", "tilelang", "--json"]), 0)
            self.assertEqual(cli_main(["stats"]), 0)
        self.assertIn("Unique", buf.getvalue())

    def test_write_isolation_and_zero_pii_secret_audit(self) -> None:
        outside_target = REPO_ROOT / "ops" / "FORBIDDEN_WRITE.txt"
        with self.assertRaises(PermissionError):
            ensure_safe_write_path(outside_target, allowed_root=AUTOTANGO_ROOT)

        ip_tok = ".".join(["122", "9", "130", "212"])
        node_tok = "0" * 4 + "5"
        key_tok = "cnb" + "_abcdef12345"
        path_tok = "/" + "Users" + "/alice/test"
        dirty = f"ssh root@{ip_tok} on {node_tok} key={key_tok} path={path_tok}"
        cleaned = sanitize_text(dirty)
        self.assertNotIn("122.9", cleaned)
        self.assertNotIn(node_tok, cleaned)
        self.assertNotIn("cnb_", cleaned)
        self.assertNotIn("/" + "Users/", cleaned)

        forbidden_patterns = [
            re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+"),
            re.compile(r"/" + r"tmp/ascend-sekd"),
            re.compile(r"\b122\.9\.\d+\.\d+\b"),
            re.compile(r"\b193\.112\.\d+\.\d+\b"),
            re.compile(r"\b0000[45]\b"),
            re.compile(r"\b(?:cnb|agg)_[A-Za-z0-9_-]{6,}\b"),
            re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"),
        ]
        scanned_files = 0
        for path in AUTOTANGO_ROOT.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in (".py", ".md", ".json", ".jsonl"):
                continue
            scanned_files += 1
            content = path.read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                match = pat.search(content)
                self.assertIsNone(
                    match,
                    f"Zero-PII/Secret violation in {path.name}: matched '{match.group(0) if match else ''}'",
                )
        self.assertGreaterEqual(scanned_files, 20)


# =========================================================================
# v2.0 Architectural Upgrade Test Suite (Upgrades 1 .. 4)
# =========================================================================

class TestV2Upgrade1TangoKIRAndCANNbotIngestor(unittest.TestCase):
    def test_gene_to_kir_bidirectional_bridge(self) -> None:
        bank = build_seed_gene_bank()
        for g in bank.all_genes():
            atom = gene_to_kir_atom(g)
            self.assertIsInstance(atom, KnowledgeAtomIR)
            self.assertTrue(atom.canonical_transforms)
            self.assertIn("tilelang", atom.projections)
            self.assertIn("triton", atom.projections)
            self.assertIn("ascend_npu_ir", atom.projections)
            roundtrip_g = kir_atom_to_gene(atom)
            self.assertEqual(roundtrip_g.gene_id, g.gene_id)
            self.assertEqual(roundtrip_g.kind, g.kind)

    def test_cannbot_ingestor_and_standalone_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            ingestor = CANNbotKnowledgeIngestor(
                repo_root=REPO_ROOT,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            # Copy cached corpus first if running in an environment without `refs/`
            if not (REPO_ROOT / "refs" / "cannbot-knowledge").is_dir() and (
                ASSETS_DIR / "kir_cannbot_corpus.json"
            ).is_file():
                shutil.copy2(ASSETS_DIR / "kir_cannbot_corpus.json", tmp_assets / "kir_cannbot_corpus.json")

            ingested, unified_kb = ingestor.ingest(limit=80)
            self.assertGreaterEqual(len(ingested), 60)
            self.assertGreaterEqual(len(unified_kb), 80)
            prov_counts = unified_kb.counts_by_provenance()
            self.assertIn("cannbot_knowledge", prov_counts)
            self.assertIn("autotriton_v6_kkb", prov_counts)

            # Verify standalone offline fallback when `repo_root` has NO `refs/` or `.claude/`!
            empty_repo = tmp_assets / "empty_standalone_clone"
            empty_repo.mkdir()
            offline_ingestor = CANNbotKnowledgeIngestor(
                repo_root=empty_repo,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            offline_atoms, offline_kb = offline_ingestor.ingest(limit=80)
            self.assertEqual(len(offline_atoms), len(ingested))
            self.assertGreaterEqual(len(offline_kb), 80)

            top_fa = offline_kb.query(
                archetype="attention",
                bottlenecks=["MULTI_KERNEL_CHAIN", "CUBE_OFFLOAD_CANDIDATE"],
                arch_id="950DT",
                top_k=5,
            )
            self.assertEqual(len(top_fa), 5)


class TestV2Upgrade2TangoEGIRAndMetaEvolutionAOS(unittest.TestCase):
    def test_egir_tree_immutable_guards_and_four_structural_operators(self) -> None:
        kb = KIRKnowledgeBase.load_or_default(assets_dir=ASSETS_DIR)
        base = build_naive_baseline_genome("GroupedMatmulSwigluQuant", "matmul_conv", ASCEND_950DT)

        # Immutable guards cannot be stripped even if emptied manually
        base.branches[0].immutable_guards = ()
        base.branches[0].__post_init__()
        self.assertEqual(base.branches[0].immutable_guards, CANONICAL_IMMUTABLE_GUARDS)

        # 1. kir_guided_mutate
        _, atom = kb.query(archetype="matmul_conv", bottlenecks=["CUBE_OFFLOAD_CANDIDATE"], top_k=1)[0]
        g1, e1 = kir_guided_mutate(base, atom, ASCEND_950DT)
        self.assertEqual(e1.parent_genome_id, base.genome_id)
        self.assertEqual(e1.child_genome_id, g1.genome_id)
        self.assertNotEqual(g1.genome_id, base.genome_id)

        # 2. regime_split_mutate
        g2, e2 = regime_split_mutate(g1, ASCEND_950DT)
        self.assertEqual(e2.operator_type, "regime_split_mutate")
        self.assertEqual(len(g2.branches), 4)

        # 3. regime_subtree_crossover
        g3, e3 = regime_subtree_crossover(base, g2)
        self.assertEqual(e3.operator_type, "regime_subtree_crossover")
        self.assertEqual(len(g3.parent_ids), 2)

        # 4. occam_prune_mutate
        g4, e4 = occam_prune_mutate(g3, ASCEND_950DT)
        self.assertEqual(e4.operator_type, "occam_prune_mutate")
        ir_lowered = g4.to_canonical_schedule_ir()
        self.assertEqual(len(ir_lowered.dispatch_plan.regimes), 3)

    def test_meta_evolution_aos_second_order_credit_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy_path = Path(tmp) / "meta_evolution_policy.json"
            aos = MetaEvolutionAOS()
            w_before = aos.operator_weights("routing_scatter")["regime_split_mutate"]
            for _ in range(4):
                aos.record_credit("routing_scatter", "regime_split_mutate", "KEEP", 18.0)
                aos.record_credit("routing_scatter", "occam_prune_mutate", "DROP", -1.0)
            w_after = aos.operator_weights("routing_scatter")["regime_split_mutate"]
            self.assertGreater(w_after, w_before)

            aos.save(policy_path, allowed_root=Path(tmp))
            reloaded = MetaEvolutionAOS.load_or_default(policy_path)
            self.assertAlmostEqual(
                reloaded.operator_weights("routing_scatter")["regime_split_mutate"],
                w_after,
                places=4,
            )


class TestV2Upgrade3DualLoopPreBoardCostModelAndMsprofParser(unittest.TestCase):
    def test_preboard_compile_ub_stack_and_race_interception(self) -> None:
        verifier = PreBoardCompileVerifier()
        base = build_naive_baseline_genome("RmsNorm", "norm_quant", ASCEND_950DT)
        ir = base.to_canonical_schedule_ir()
        bank = build_seed_gene_bank()
        art = get_backend_adapter("tilelang").project(
            ir,
            ASCEND_950DT,
            [bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID")],
            [bank.get("AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS")],
        )
        ok_rep = verifier.verify(base, art, ASCEND_950DT)
        self.assertTrue(ok_rep.passed, f"Expected clean genome to pass preboard compile: {ok_rep.errors}")

        # Trigger UB capacity overflow (>253,952B on 950DT) & SimdVF stack overflow (>6KB)
        bloated = base.clone_for_mutation()
        bloated.get_branch(REGIME_MID).tiling_memory.tile_shape = (65536,)
        bloated.get_branch(REGIME_MID).pipeline_sync.stages = 2
        bloated.get_branch(REGIME_MID).tiling_memory.thread_local_stack_bytes = 8192
        bad_rep = verifier.verify(bloated, art, ASCEND_950DT)
        self.assertFalse(bad_rep.passed)
        err_blob = " ".join(bad_rep.errors)
        self.assertIn("UB_CAPACITY_OVERFLOW", err_blob)
        self.assertIn("SIMDVF_STACK_OVERFLOW", err_blob)

    def test_preboard_accuracy_lowp_simulation_and_cancellation_detection(self) -> None:
        self.assertAlmostEqual(simulate_fp16(1.0), 1.0)
        self.assertAlmostEqual(simulate_bf16(1.0), 1.0)

        acc_verifier = PreBoardAccuracyVerifier()
        for op_name, arch_t in (
            ("RmsNorm", "norm_quant"),
            ("Softmax", "reduction"),
            ("MoeReRouting", "routing_scatter"),
            ("MhcPostGrad", "matmul_conv"),
        ):
            g_good = build_naive_baseline_genome(op_name, arch_t, ASCEND_950DT)
            rep_good = acc_verifier.verify(g_good)
            self.assertTrue(rep_good.passed, f"{op_name} FP32-accum genome should pass: {rep_good.failures}")

        # Disabling FP32 accumulation on cancellation-sensitive projection must fail MARE gate!
        g_lowp_bad = build_naive_baseline_genome("MhcPostGrad", "matmul_conv", ASCEND_950DT)
        g_lowp_bad.get_branch(REGIME_MID).tiling_memory.l0c_accum_fp32 = False
        rep_bad = acc_verifier.verify(g_lowp_bad)
        self.assertFalse(rep_bad.passed)
        self.assertTrue(any("LOWP_CANCELLATION_MARE_EXCEEDED" in f for f in rep_bad.failures))

    def test_analytical_cost_model_l2_curve_overlap_and_cube_offload(self) -> None:
        cm = AscendAnalyticalCostModel("950DT")
        naive = build_naive_baseline_genome("GroupedMatmul", "matmul_conv", ASCEND_950DT)

        # L2-resident (<128MB) effective BW must exceed HBM-sustained (>256MB) effective BW
        opt_vec = build_naive_baseline_genome("VecCopy", "elementwise", ASCEND_950DT)
        opt_vec.get_branch(REGIME_MID).tiling_memory.l2_policy = "L2_DOUBLE_BUFFER"
        opt_vec.get_branch(REGIME_MID).tiling_memory.grid_cap = 64
        opt_vec.get_branch(REGIME_LARGE).tiling_memory.l2_policy = "STREAMING_NO_ALLOC"
        wl_l2 = WorkloadCase("l2_32mb", 16 * 1024 * 1024, 16 * 1024 * 1024, 16 * 1024 * 1024)
        wl_hbm = WorkloadCase("hbm_320mb", 160 * 1024 * 1024, 160 * 1024 * 1024, 160 * 1024 * 1024)
        est_l2 = cm.predict_case(opt_vec, wl_l2)
        est_hbm = cm.predict_case(opt_vec, wl_hbm)
        self.assertGreater(est_l2.effective_bw_gbps, est_hbm.effective_bw_gbps * 1.4)

        # Cube MIX_CV + AxisFold(BatchOrGroup->M) + nk=1 must strongly outperform naive AIV nk=2
        kb = KIRKnowledgeBase.load_or_default(assets_dir=ASSETS_DIR)
        _, cube_atom = kb.query(archetype="matmul_conv", bottlenecks=["CUBE_OFFLOAD_CANDIDATE"], top_k=1)[0]
        cube_g, _ = kir_guided_mutate(naive, cube_atom, ASCEND_950DT)
        for b in cube_g.branches:
            b.pipeline_sync.kernel_launches_nk = 1
            b.pipeline_sync.stages = 2
        ev = cm.evaluate_genome(cube_g, baseline_genome=naive)
        self.assertGreater(ev.predicted_speedup_vs_baseline, 1.5)

        cal = cm.calibrate_from_msprof(measured_us=40.0, predicted_us=32.0)
        self.assertGreater(cal, 1.0)

    def test_msprof_8csv_and_47col_kernel_details_parser(self) -> None:
        parser = MsprofReportParser()
        with tempfile.TemporaryDirectory() as tmp:
            opprof_dir = Path(tmp) / "OPPROF_test"
            opprof_dir.mkdir()

            # 1. Write realistic `msprof op` CSVs (OpBasicInfo, multi-core PipeUtilization, L2Cache, ResourceConflictRatio)
            (opprof_dir / "OpBasicInfo.csv").write_text(
                "Op Name,Op Type,Task Duration(us),Block Dim,Mix Block Dim,Current Freq,Rated Freq\n"
                "moe_routing_kernel,AIV,42.5,64,N/A,1650,1650\n",
                encoding="utf-8",
            )
            (opprof_dir / "PipeUtilization.csv").write_text(
                "Op Name,block_id,sub_block_id,aiv_time(us),aiv_vec_ratio,aiv_mte2_ratio,aiv_mte3_ratio,aiv_scalar_ratio,aiv_icache_miss_rate\n"
                "moe_routing_kernel,0,aiv0,38.0,0.18,0.64,0.42,0.05,0.08\n"
                "moe_routing_kernel,1,aiv1,19.0,0.16,0.60,0.40,0.05,0.07\n",
                encoding="utf-8",
            )
            (opprof_dir / "L2Cache.csv").write_text(
                "Op Name,aiv_total_hit_rate(%)\nmoe_routing_kernel,41.2\n",
                encoding="utf-8",
            )
            (opprof_dir / "ResourceConflictRatio.csv").write_text(
                "Op Name,aiv_vec_total_cflt_ratio,aiv_vec_bank_cflt_ratio,aiv_mte2_wait_ratio\n"
                "moe_routing_kernel,0.18,0.09,0.35\n",
                encoding="utf-8",
            )

            rep_8csv = parser.parse(opprof_dir, op_name="MoeReRouting")
            self.assertEqual(rep_8csv.source_format, "msprof_op_8csv")
            anom_blob = " ".join(rep_8csv.anomalies)
            self.assertIn("SEVERE_CORE_IMBALANCE", anom_blob)
            self.assertIn("SEVERE_UB_BANK_CONFLICT", anom_blob)
            self.assertIn("CRITICAL_L2_HIT_RATE", anom_blob)
            self.assertIn("HIGH_ICACHE_MISS", anom_blob)
            self.assertGreater(len(rep_8csv.recommended_kir_atoms), 0)

            # 2. Write 47-col style `kernel_details.csv` exhibiting CANNbot §5.4 misleading `cube_utilization(%)` trap!
            kd_path = Path(tmp) / "kernel_details.csv"
            kd_path.write_text(
                "Name,Type,Accelerator Core,Duration(us),Block Dim,aic_mac_ratio,cube_utilization(%),aiv_vec_ratio,aic_mte2_ratio,aic_scalar_ratio\n"
                "fa_fwd_kernel,FlashAttention,MIX_AIC,128.4,32,0.084,88.383,0.41,0.38,0.34\n",
                encoding="utf-8",
            )
            rep_kd = parser.parse(kd_path, op_name="FlashAttentionScoreGradEnhance")
            self.assertEqual(rep_kd.source_format, "kernel_details_csv")
            self.assertEqual(rep_kd.dominant_bottleneck, "UNDERUTILIZED_CUBE_OFFLOAD")
            warn_blob = " ".join(rep_kd.misleading_metric_warnings)
            self.assertIn("TRAP(§5.4)", warn_blob)
            self.assertIn("cube_utilization", warn_blob)


class TestV2Upgrade4AutonomousRSISessionAndKnowledgeCrystallization(unittest.TestCase):
    def test_autonomous_rsi_session_stm_ltm_and_kir_crystallization_standalone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            standalone_dir = Path(tmp)
            standalone_assets = standalone_dir / "assets"
            standalone_assets.mkdir()
            empty_repo = standalone_dir / "standalone_repo_no_refs_no_ops"
            empty_repo.mkdir()

            # Seed only the portable CANNbot corpus into standalone_assets (no `refs/` or `ops/`!)
            if (ASSETS_DIR / "kir_cannbot_corpus.json").is_file():
                shutil.copy2(
                    ASSETS_DIR / "kir_cannbot_corpus.json",
                    standalone_assets / "kir_cannbot_corpus.json",
                )

            session = AutoTangoRSISession(
                op_name="MhcPostGrad",
                backend="ascend_npu_ir",
                arch="950DT",
                repo_root=empty_repo,
                assets_dir=standalone_assets,
                allowed_root=standalone_dir,
                seed=42,
            )
            initial_kir_count = len(session.kir_kb)

            # Inject 1 deliberate UB-overflow failure trial to verify Taboo + AntiPattern + Guard Crystal!
            bad_g = session.stm.elite_genome.clone_for_mutation()
            bad_g.get_branch(REGIME_MID).tiling_memory.tile_shape = (131072,)
            bad_g.get_branch(REGIME_MID).tiling_memory.engine = "AIV"
            bad_edge = MutationEdge(
                parent_genome_id=session.stm.elite_genome.genome_id,
                child_genome_id=bad_g.genome_id,
                operator_type="kir_guided_mutate",
                applied_kir_atom_id=None,
                target_regime=REGIME_MID,
                delta_summary="Deliberate 512KB UB tile overflow probe",
            )
            t_fail = session.step_round(round_idx=0, candidate_override=(bad_g, bad_edge))
            self.assertEqual(t_fail.verdict, "COMPILE_FAIL")
            self.assertTrue(session.stm.taboo.is_genome_taboo(bad_g.genome_id))

            # Now run 3 autonomous evolutionary rounds + finalize!
            summary = session.run(rounds=3)

            self.assertGreater(summary["cumulative_speedup_pct"], 5.0)
            self.assertLessEqual(summary["working_prompt_bytes"], MAX_BRIEF_BYTES)
            self.assertGreaterEqual(summary["long_term_memory_update"]["new_trajectories"], 1)
            self.assertGreaterEqual(summary["long_term_memory_update"]["new_antipatterns"], 1)

            crystals = summary["kir_consolidation"]["crystallized_kir_atoms"]
            self.assertTrue(any(c.startswith("KIR-RSI-") for c in crystals))
            self.assertTrue(any(c.startswith("KIR-RSI-GUARD-") for c in crystals))
            self.assertGreater(summary["kir_consolidation"]["total_kir_atoms"], initial_kir_count)

            # Verify all persistent files were written cleanly inside standalone_assets
            self.assertTrue((standalone_assets / "long_term_memory.json").is_file())
            self.assertTrue((standalone_assets / "meta_evolution_policy.json").is_file())
            self.assertTrue((standalone_assets / "kir_knowledge_base.json").is_file())
            self.assertTrue((standalone_assets / "episodic_ledger.jsonl").is_file())


class TestV21FullEcosystemAndWorkerBridge(unittest.TestCase):
    def test_ascend_ecosystem_ingestor_9_families_and_standalone_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            if (ASSETS_DIR / "kir_cannbot_corpus.json").is_file():
                shutil.copy2(ASSETS_DIR / "kir_cannbot_corpus.json", tmp_assets / "kir_cannbot_corpus.json")
            if not (REPO_ROOT / "refs_ops").is_dir() and (ASSETS_DIR / "kir_ecosystem_corpus.json").is_file():
                shutil.copy2(ASSETS_DIR / "kir_ecosystem_corpus.json", tmp_assets / "kir_ecosystem_corpus.json")

            ingestor = AscendEcosystemIngestor(
                repo_root=REPO_ROOT,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            eco_atoms, unified_kb = ingestor.ingest()
            self.assertGreaterEqual(len(eco_atoms), 80)
            self.assertGreaterEqual(len(unified_kb), 210)
            self.assertIn("KIR-GUARD-TL-DIALECT", unified_kb)

            provs = unified_kb.counts_by_provenance()
            for expected_fam in (
                "deepinfer_tilelang",
                "deepseek_tilekernels",
                "tilelang_950_native",
                "deepgemm_flashmla_deepep",
                "cann_samples_950_stories",
                "cann_ops_transformer_nn_math_cv",
                "cannbot_dsl",
                "pypto_catlass",
                "triton_flaggems_vllm_mindspeed_atb",
            ):
                self.assertGreater(provs.get(expected_fam, 0), 0, f"Missing ecosystem family {expected_fam}")

            # Standalone offline fallback without `refs_ops/` or `knowledge/`
            empty_clone = tmp_assets / "isolated_clone"
            empty_clone.mkdir()
            offline_ing = AscendEcosystemIngestor(
                repo_root=empty_clone,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            off_atoms, off_kb = offline_ing.ingest()
            self.assertEqual(len(off_atoms), len(eco_atoms))
            self.assertGreaterEqual(len(off_kb), 210)

    def test_worker_hint_strict_1200_byte_cap_across_operators(self) -> None:
        bridge = WorkerSupervisorBridge(
            repo_root=REPO_ROOT,
            assets_dir=ASSETS_DIR,
            allowed_root=AUTOTANGO_ROOT,
        )
        for op in ("LactTttChunk", "SwiGlu", "MoeReRouting", "RmsNorm", "MhcPostGrad", "Unique"):
            hint = bridge.build_worker_hint(op_name=op, backend="tilelang", arch="950DT")
            byte_len = len(hint.encode("utf-8"))
            self.assertLessEqual(
                byte_len,
                MAX_WORKER_HINT_BYTES,
                f"worker-hint for {op} exceeded 1200B: {byte_len}B",
            )
            self.assertEqual(len(hint.strip().splitlines()), 4)
            self.assertIn("[AutoTango CostModel & 显微镜处方]", hint)
            self.assertIn("[Tango-KIR 匹配调优基因]", hint)
            self.assertIn("[昇腾生态算子库对标借鉴]", hint)
            self.assertIn("[S0->S3 防零分护栏 & 已知禁忌]", hint)

    def test_worker_feedback_parses_result_md_and_crystallizes_kir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_assets = tmp_dir / "assets"
            tmp_assets.mkdir()
            for fname in ("kir_cannbot_corpus.json", "kir_ecosystem_corpus.json"):
                src = ASSETS_DIR / fname
                if src.is_file():
                    shutil.copy2(src, tmp_assets / fname)

            mock_result = tmp_dir / "RESULT.md"
            node_alias = "0" * 4 + "5"
            mock_result.write_text(
                f"KEEP | tl_used=100% (OK: TL-only) | 20/20 得分=68.13 | AB Δ分=+4.48 | node={node_alias}\n"
                "- 全量 <256 MiB 切换 l2_cache_ctrl='NORMAL_FV' + grid<=32 动态缩核 + T.Pipelined (+36.7%)\n"
                "- 消融否证：vpack4 长依赖链导致 c14 降速 15%，已剔除。\n",
                encoding="utf-8",
            )

            bridge = WorkerSupervisorBridge(
                repo_root=REPO_ROOT,
                assets_dir=tmp_assets,
                allowed_root=tmp_dir,
            )
            receipt = bridge.process_worker_feedback(
                op_name="RmsNorm",
                result_file=mock_result,
                backend="tilelang",
            )
            self.assertEqual(receipt["verdict"], "KEEP")
            self.assertAlmostEqual(receipt["ab_delta_pts"], 4.48)
            self.assertIsNotNone(receipt["crystallized_kir_atom"])
            self.assertTrue(receipt["crystallized_kir_atom"].startswith("KIR-RSI-WKR-"))
            self.assertEqual(receipt["ltm_added_trajectories"], 1)
            self.assertEqual(receipt["ltm_added_antipatterns"], 1)
            self.assertGreaterEqual(receipt["total_kir_atoms"], 210)

            # Ensure PII node alias was scrubbed from persisted assets
            ltm_txt = (tmp_assets / "long_term_memory.json").read_text(encoding="utf-8")
            self.assertNotIn(node_alias, ltm_txt)


class TestV30UnifiedPlatformAndClowderAbsorption(unittest.TestCase):
    def test_l0_l4_knowledge_maturity_ladder(self) -> None:
        from autotango.kb.governance import evaluate_atom_maturity

        self.assertEqual(evaluate_atom_maturity(trials=1, wins=1), "L0_EPISODE")
        self.assertEqual(evaluate_atom_maturity(trials=2, wins=1), "L1_PATTERN")
        self.assertEqual(evaluate_atom_maturity(trials=3, wins=2), "L2_DRAFT")
        self.assertEqual(evaluate_atom_maturity(trials=0, wins=0, source_family="deepinfer_tilelang"), "L2_DRAFT")
        self.assertEqual(evaluate_atom_maturity(trials=6, wins=5, distinct_ops=2), "L3_VALIDATED")
        self.assertEqual(evaluate_atom_maturity(trials=12, wins=11, distinct_ops=3), "L4_STANDARD")
        # Unverified claims cannot reach L3/L4
        self.assertNotEqual(
            evaluate_atom_maturity(trials=20, wins=20, distinct_ops=5, verified_npu=False),
            "L4_STANDARD",
        )

    def test_ll_xxx_lessons_ledger_admission_and_e4_metabolism(self) -> None:
        from autotango.kb.governance import EvalGovernanceGate, LessonCard, LessonsLedger

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ledger = LessonsLedger(ledger_path=tmp_dir / "lessons_learned.json", allowed_root=tmp_dir)
            self.assertGreaterEqual(len(ledger.lessons), 8)

            # Vague lesson without executable guard must be rejected
            bad_card = LessonCard(
                lesson_id="LL-099",
                title="Vague advice",
                status="draft",
                updated_at="2026-12-17",
                pitfall="Something failed on hidden cases.",
                root_cause="Unknown subtle precision bug.",
                trigger_condition="Some fp16 inputs.",
                fix="Be careful when writing kernels.",
                executable_guard="be careful next time",
                source_anchor="docs/notes.md",
            )
            ok, errs = ledger.add_or_update(bad_card)
            self.assertFalse(ok)
            self.assertTrue(errs)

            # E4 platform failure metabolism turns real Hidden crash into probe + lesson
            meta = EvalGovernanceGate.metabolize_platform_failure(
                op_name="SyntheticFusionOp",
                case_id="case_99_hidden",
                error_msg="ACL error 107000 EE1017 dyn_ubuf_bytes=264192 > 248 KiB",
                archetype="elementwise",
                ledger=ledger,
            )
            self.assertEqual(meta["category"], "ub_overflow_ee1017")
            self.assertIn("wide_hidden_ub_clamp_probe", meta["synthesized_probe"])

    def test_e2_multidim_vetoes_and_e5_anti_pollution_gate(self) -> None:
        from autotango.kb.governance import EvalGovernanceGate

        # E2: high AB gain cannot hide UB overflow or dirty-buffer failure
        e2_bad = EvalGovernanceGate.evaluate_e2_multidim(
            std_passed=20,
            std_total=20,
            ab_delta_pts=12.5,
            determinism_20x_ok=False,
            peak_ub_kb=258.0,
        )
        self.assertFalse(e2_bad["admitted"])
        self.assertIn("determinism_20x_breach", e2_bad["vetoes"])
        self.assertTrue(any("ub_capacity_breach" in v for v in e2_bad["vetoes"]))

        # E5: unverified self-claimed KEEP must NOT crystallize into KIR or LTM
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_assets = tmp_dir / "assets"
            tmp_assets.mkdir()
            fake_result = tmp_dir / "RESULT.md"
            fake_result.write_text("KEEP | I think this kernel is probably faster!\n", encoding="utf-8")
            bridge = WorkerSupervisorBridge(repo_root=REPO_ROOT, assets_dir=tmp_assets, allowed_root=tmp_dir)
            receipt = bridge.process_worker_feedback(op_name="RmsNorm", result_file=fake_result, backend="tilelang")
            self.assertFalse(receipt["e5_evidence_verified"])
            self.assertIsNone(receipt["crystallized_kir_atom"])
            self.assertEqual(receipt["ltm_added_trajectories"], 0)

    def test_precheck_file_catches_ee1017_atomic_and_lowp_hidden_traps(self) -> None:
        from autotango.cli import _audit_candidate_file

        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "bad_hidden.py"
            cand.write_text(
                "@T.prim_func\n"
                "def bad_kernel():\n"
                "    a = T.alloc_shared((32768,), 'float32')\n"
                "    b = T.alloc_shared((36864,), 'float32')\n"
                "    T.atomic_add(a, b)\n"
                "    y = T.exp(a)  # float16 softmax\n",
                encoding="utf-8",
            )
            report = _audit_candidate_file(cand, backend="tilelang")
            self.assertFalse(report["passed"])
            self.assertTrue(any("EE1017" in e for e in report["errors"]))
            self.assertTrue(any("atomic_add" in w for w in report["warnings"]))

    def test_code_as_harness_friction_ledger_promotes_at_two(self) -> None:
        from autotango.swarm.harness import FrictionLedger

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fl = FrictionLedger(ledger_path=tmp_dir / "friction.json", allowed_root=tmp_dir)
            r1 = fl.record("fp16_tail_nan", "FP16 tail pad NaN", op_name="OpA", guardrail_proposal="add clamp")
            self.assertEqual(r1.status, "observed")
            r2 = fl.record("fp16_tail_nan", "FP16 tail pad NaN", op_name="OpB")
            self.assertEqual(r2.status, "promote_to_harness")
            self.assertIn("fp16_tail_nan", [p.friction_key for p in fl.pending_promotions()])
            r3 = fl.mark_codified("fp16_tail_nan", "autotango/cli.py:precheck")
            self.assertIsNotNone(r3)
            self.assertEqual(r3.status, "codified")

    def test_verify_bundle_imports_detects_missing_relative_module(self) -> None:
        import zipfile
        from autotango.swarm.harness import verify_bundle_imports

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            good_zip = tmp_dir / "good.zip"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("cann_bench/__init__.py", "import tilelang\nfrom ._cand_rms import run\n")
                zf.writestr("cann_bench/_cand_rms.py", "def run(x):\n    return x\n")
            ok, errs = verify_bundle_imports(good_zip)
            self.assertTrue(ok, errs)

            bad_zip = tmp_dir / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("cann_bench/__init__.py", "from .candidate import run\n")
            ok_bad, errs_bad = verify_bundle_imports(bad_zip)
            self.assertFalse(ok_bad)
            self.assertTrue(any("unresolved relative import" in e for e in errs_bad))

    def test_fresh_context_reviewer_finding_generator_and_handoff(self) -> None:
        from autotango.swarm.handoff import FreshContextReviewer, StructuredHandoffPackage

        reviewer = FreshContextReviewer()
        bad_src = (
            "@T.prim_func\n"
            "def k():\n"
            "    x = T.alloc_shared((70000,), 'float32')\n"
            "    T.atomic_add(x, x)\n"
        )
        rep = reviewer.review_source(bad_src, file_label="test_op.py")
        self.assertEqual(rep["role"], "fresh_context_finding_generator")
        self.assertTrue(rep["has_blocking_findings"])
        self.assertGreaterEqual(rep["severity_counts"]["CRITICAL"], 1)
        self.assertNotIn("approved", rep)

        pkg = StructuredHandoffPackage(
            op_name="SwiGlu",
            goal="Fix Hidden case 94 EE1017",
            current_state="79/80 Hidden",
            verified_facts=["Std 20/20 = 76.2"],
            failed_attempts=["Unbounded dynamic tile width"],
            next_hypothesis="Clamp tile <= 236KB",
        )
        md = pkg.to_markdown()
        self.assertIn("Structured Handoff Package", md)
        self.assertIn("Fix Hidden case 94 EE1017", md)

    def test_quota_aware_swarm_router_3plus1_and_82pct_guard(self) -> None:
        from autotango.swarm.router import QuotaAwareSwarmRouter, SwarmTask, WorkerQuotaState

        tasks = [
            SwarmTask(op_name="SwiGlu", lane="P0_HIDDEN_REPAIR", priority_score=100.0),
            SwarmTask(op_name="Conv2D", lane="P1_HARD_OP", priority_score=80.0),
            SwarmTask(op_name="Exp", lane="STANDARD_RSI", priority_score=50.0),
            SwarmTask(op_name="Gather", lane="STANDARD_RSI", priority_score=45.0),
        ]
        # Normal quota (67%): specialist picks P0_HIDDEN_REPAIR first; fast fleet gets STANDARD_RSI
        r1 = QuotaAwareSwarmRouter(WorkerQuotaState(specialist_7d_used_pct=67.0)).route(tasks)
        self.assertEqual(r1["specialist_assignments"][0]["op_name"], "SwiGlu")
        self.assertEqual(len(r1["fast_assignments"]), 2)

        # Quota 85% (>82% P1 cap, <92% P0 cap): P1 must enter standby while P0 still allowed
        p1_only = [SwarmTask(op_name="Conv2D", lane="P1_HARD_OP", priority_score=80.0)]
        r2 = QuotaAwareSwarmRouter(WorkerQuotaState(specialist_7d_used_pct=85.0)).route(p1_only)
        self.assertEqual(len(r2["specialist_assignments"]), 0)
        self.assertIn("specialist_quota_guard_p1", r2["specialist_standby_reason"])

        # Curve-slope triage classifier (Rising vs Stagnant Overhaul vs Saturated Freeze)
        from autotango.swarm.router import (
            CURVE_REGIME_RISING,
            CURVE_REGIME_SATURATED,
            CURVE_REGIME_STAGNANT,
            classify_curve_regime,
        )
        t_rise = classify_curve_regime(std_gap_to_top1=7.4, last_verdict="KEEP", last_ab_delta=3.68)
        self.assertEqual(t_rise["regime"], CURVE_REGIME_RISING)
        t_stag = classify_curve_regime(std_gap_to_top1=18.1, hid_gap_to_top1=22.9, last_verdict="DROP", recent_drops=3)
        self.assertEqual(t_stag["regime"], CURVE_REGIME_STAGNANT)
        t_sat = classify_curve_regime(std_gap_to_top1=-1.2, beats_top1=True)
        self.assertEqual(t_sat["regime"], CURVE_REGIME_SATURATED)

    def test_studio_unified_v3_snapshot_and_zero_secret(self) -> None:
        from autotango.studio import STUDIO_WEB_DIR, build_studio_dashboard_payload
        from autotango.studio.server import build_unified_v3_snapshot

        snap = build_unified_v3_snapshot(repo_root=REPO_ROOT, assets_dir=ASSETS_DIR, allowed_root=AUTOTANGO_ROOT)
        self.assertEqual(snap["version"], "3.0.0")
        self.assertIn("kir_maturity_histogram", snap["layers"]["core"])
        self.assertGreaterEqual(snap["layers"]["core"]["lessons_validated"], 8)
        self.assertEqual(snap["layers"]["swarm"]["topology"], "3x_fast+1x_specialist")
        raw = json.dumps(snap, ensure_ascii=False)
        self.assertNotIn("AIza" + "Sy", raw)
        self.assertNotIn("122." + "9.130", raw)

        # Verify AutoTango v3.0 Studio HTML & rich dashboard payload
        self.assertTrue((STUDIO_WEB_DIR / "index.html").is_file())
        dash = build_studio_dashboard_payload(repo_root=REPO_ROOT, assets_dir=ASSETS_DIR, allowed_root=AUTOTANGO_ROOT)
        self.assertEqual(dash["brand"], "AutoTango v3.0 Studio")
        self.assertIn("autotango_kb", dash)
        self.assertIn("swarm", dash)
        self.assertGreaterEqual(dash["autotango_kb"]["kir_total"], 210)
        dash_raw = json.dumps(dash, ensure_ascii=False)
        self.assertNotIn("AIza" + "Sy", dash_raw)
        self.assertNotIn("122." + "9.130", dash_raw)

    def test_cli_v3_subcommands_lessons_friction_studio_fresh_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_py = Path(tmp) / "clean.py"
            clean_py.write_text("def ok(x):\n    return x\n", encoding="utf-8")
            for argv in (
                ["fresh-review", "--file", str(clean_py), "--json"],
                ["lessons", "--archetype", "attention", "--json"],
                ["friction", "--json"],
                ["studio", "--snapshot"],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0, f"CLI failed for {argv}")
                parsed = json.loads(buf.getvalue())
                self.assertTrue(isinstance(parsed, (dict, list)))


class TestV3HistoryFlashAttentionDistillation(unittest.TestCase):
    def test_history_ingestor_11_groups_offline_and_idempotent(self) -> None:
        from autotango.kb.history_ingestor import HISTORY_CORPUS_SCHEMA

        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            ingestor = AscendHistoryIngestor(
                repo_root=Path(tmp) / "empty_clone",
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            hist_atoms, unified_kb = ingestor.ingest()
            self.assertGreaterEqual(len(hist_atoms), 70)
            self.assertEqual(len({a.atom_id for a in hist_atoms}), len(hist_atoms))

            groups: dict = {}
            for atom in hist_atoms:
                self.assertEqual(atom.provenance["source_family"], "ascend_history_fa")
                group = atom.provenance["history_group"]
                groups[group] = groups.get(group, 0) + 1
                self.assertEqual(set(atom.projections), {"tilelang", "triton", "ascend_npu_ir"})
                for proj in atom.projections.values():
                    self.assertTrue(proj.code_snippet.strip())
                    self.assertTrue(proj.primitives)
            for expected_group in (
                "910a_fa", "v2c", "exp", "tsa", "decode", "bwd",
                "short", "long", "sync", "fp8", "npuir",
            ):
                self.assertGreater(groups.get(expected_group, 0), 0, f"Missing history group {expected_group}")

            corpus = json.loads((tmp_assets / "kir_history_corpus.json").read_text(encoding="utf-8"))
            self.assertEqual(corpus["schema_version"], HISTORY_CORPUS_SCHEMA)
            self.assertTrue(corpus["zero_pii_sanitized"])
            self.assertEqual(corpus["ingested_count"], len(hist_atoms))
            self.assertEqual(len(corpus["history_family_breakdown"]), 11)
            self.assertEqual(unified_kb.counts_by_provenance().get("ascend_history_fa"), len(hist_atoms))

            # Re-ingest is deterministic/idempotent for the history family
            hist_atoms_2, kb_2 = ingestor.ingest()
            self.assertEqual([a.atom_id for a in hist_atoms_2], [a.atom_id for a in hist_atoms])
            self.assertEqual(kb_2.counts_by_provenance().get("ascend_history_fa"), len(hist_atoms))

    def test_history_corpus_preserved_by_ecosystem_and_cannbot_reingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            for fname in (
                "gene_bank.json",
                "kir_cannbot_corpus.json",
                "kir_ecosystem_corpus.json",
                "kir_history_corpus.json",
            ):
                src = ASSETS_DIR / fname
                if src.is_file():
                    shutil.copy2(src, tmp_assets / fname)
            raw_hist = json.loads((tmp_assets / "kir_history_corpus.json").read_text(encoding="utf-8"))
            n_hist = len(raw_hist["atoms"])
            self.assertGreaterEqual(n_hist, 70)

            empty_clone = Path(tmp) / "empty_clone"
            empty_clone.mkdir()
            eco_ing = AscendEcosystemIngestor(
                repo_root=empty_clone,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            _, eco_kb = eco_ing.ingest()
            self.assertEqual(eco_kb.counts_by_provenance().get("ascend_history_fa"), n_hist)

            cb_ing = CANNbotKnowledgeIngestor(
                repo_root=empty_clone,
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            _, cb_kb = cb_ing.ingest(limit=1)
            self.assertEqual(cb_kb.counts_by_provenance().get("ascend_history_fa"), n_hist)

    def test_history_atoms_query_and_maturity_curation(self) -> None:
        from autotango.kb.governance import evaluate_atom_maturity
        from autotango.kb.kir import VALID_PROVENANCE_FAMILIES

        self.assertIn("ascend_history_fa", VALID_PROVENANCE_FAMILIES)
        self.assertEqual(
            evaluate_atom_maturity(trials=0, wins=0, source_family="ascend_history_fa"),
            "L2_DRAFT",
        )
        kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        self.assertGreaterEqual(kb.counts_by_provenance().get("ascend_history_fa", 0), 70)
        hits = kb.query(
            archetype="attention",
            bottlenecks=["CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"],
            arch_id="910B2",
            kind="optimization",
            top_k=40,
            op_name="FlashAttentionScoreGradEnhance",
            provenance_filter=("ascend_history_fa",),
        )
        self.assertGreaterEqual(len(hits), 5)
        ir_snips = "\n".join(atom.projections["ascend_npu_ir"].code_snippet for _, atom in hits)
        self.assertGreater(len(ir_snips), 100)

        # 950DT architecture also accepts history atoms whose platforms include 950
        hits_950 = kb.query(
            archetype="attention",
            bottlenecks=["CUBE_OFFLOAD_CANDIDATE"],
            arch_id="950DT",
            kind="optimization",
            top_k=10,
            op_name="FlashAttention",
            provenance_filter=("ascend_history_fa",),
        )
        self.assertGreaterEqual(len(hits_950), 1)

    def test_history_lessons_seeded_valid_and_cli_parser(self) -> None:
        from autotango.cli import build_parser
        from autotango.kb.governance import LessonsLedger, default_ascend_lessons

        cards = default_ascend_lessons()
        ids = {c.lesson_id for c in cards}
        for ll_id in (
            "LL-009", "LL-010", "LL-011", "LL-012", "LL-013",
            "LL-014", "LL-015", "LL-016", "LL-017",
        ):
            self.assertIn(ll_id, ids)
        for card in cards:
            ok, errs = card.validate()
            self.assertTrue(ok, f"{card.lesson_id} invalid: {errs}")
        ledger = LessonsLedger()
        self.assertGreaterEqual(len(ledger.lessons), 17)

        args = build_parser().parse_args(["ingest-history"])
        self.assertEqual(args.func.__name__, "cmd_ingest_history")


class TestV31TangoHGRHybridGraphRetriever(unittest.TestCase):
    def test_tango_hgr_outperforms_legacy_ucb_in_precision_diversity_and_ll_binding(self) -> None:
        from autotango.kb.governance import LessonsLedger
        from autotango.kb.retriever import benchmark_hgr_vs_legacy_ucb

        kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        ledger = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
        rep = benchmark_hgr_vs_legacy_ucb(kb, ledger)
        hgr = rep["tango_hgr"]
        ucb = rep["legacy_ucb"]
        self.assertGreaterEqual(hgr["precision_at_3"], ucb["precision_at_3"])
        self.assertGreaterEqual(hgr["precision_at_3"], 0.90)
        self.assertGreaterEqual(hgr["mean_diversity"], ucb["mean_diversity"])
        self.assertGreater(hgr["distinct_lessons_bound"], ucb["distinct_lessons_bound"])
        self.assertLess(hgr["mean_latency_ms"], 50.0)

    def test_tango_hgr_1hop_graph_binds_error_and_fa_lessons(self) -> None:
        from autotango.kb.governance import LessonsLedger
        from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever

        kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        ledger = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
        ret = TangoHGRRetriever(kb, ledger)
        b_gqa = ret.retrieve(
            RetrievalQuery(op_name="GQA", archetype="attention", bottlenecks=("CUBE_OFFLOAD_CANDIDATE",), error_signals=("ffts_cross_core_sync", "flag_id")),
            top_k=3,
            lesson_limit=3,
        )
        ll_ids = [c.lesson_id for c in b_gqa.bound_lessons]
        self.assertIn("LL-009", ll_ids)

    def test_tango_hgr_falsification_counter_penalty_demotes_dead_ends(self) -> None:
        from autotango.kb.governance import LessonsLedger
        from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever

        kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        ledger = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
        ret = TangoHGRRetriever(kb, ledger)
        b_clean = ret.retrieve(
            RetrievalQuery(op_name="SwiGlu", archetype="elementwise", bottlenecks=("HBM_BW_OR_TAIL_SPLIT",)),
            top_k=5,
        )
        top_atom = b_clean.results[0].atom
        dead_phrase = " ".join(top_atom.canonical_transforms) + " " + " ".join(top_atom.falsification_boundary)
        b_pen = ret.retrieve(
            RetrievalQuery(
                op_name="SwiGlu",
                archetype="elementwise",
                bottlenecks=("HBM_BW_OR_TAIL_SPLIT",),
                dead_ends=(dead_phrase,),
            ),
            top_k=20,
        )
        pen_item = next((r for r in b_pen.results if r.atom.atom_id == top_atom.atom_id), None)
        if pen_item is not None:
            self.assertLessEqual(pen_item.falsification_factor, 0.5)

    def test_cli_bench_retrieval_and_query_kir_hgr(self) -> None:
        for argv in (
            ["bench-retrieval", "--json"],
            ["query-kir", "--op", "MhcSinkhorn", "--mode", "hgr", "--top-k", "3", "--json"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(isinstance(parsed, (dict, list)))


class TestBigJumpDiagnosticEngine(unittest.TestCase):
    def test_clean_slate_and_hidden_cliff_classification_and_cli(self) -> None:
        import zipfile
        from autotango.eval.big_jump_diag import build_big_jump_prescription

        with tempfile.TemporaryDirectory() as tmp:
            z_valley = Path(tmp) / "Valley_tl_candidate.zip"
            with zipfile.ZipFile(z_valley, "w") as zf:
                big_code = "import tilelang\n" + "\n".join(
                    f"@T.prim_func\ndef k_{i}():\n    pass\n" for i in range(25)
                )
                zf.writestr("cann_bench/valley.py", big_code)

            p_valley = build_big_jump_prescription(
                op_name="GridSampler3D",
                archetype="stencil_vm",
                zip_path=z_valley,
                official_std=36.8,
                official_hidden=34.8,
                top1_std=59.0,
                top1_hidden=54.2,
            )
            self.assertEqual(p_valley.mode, "CLEAN_SLATE_REWRITE")
            self.assertEqual(p_valley.audit.prim_func_count, 25)
            self.assertFalse(p_valley.audit.uses_pipeline)
            self.assertEqual(p_valley.max_ssh_budget, 10)
            md = p_valley.to_markdown()
            self.assertIn("白板极简重写模式", md)

            p_cliff = build_big_jump_prescription(
                op_name="GroupedMatmulSwigluQuant",
                archetype="matmul_conv",
                zip_path=z_valley,
                official_std=72.7,
                official_hidden=49.9,
                top1_std=79.8,
                top1_hidden=65.9,
            )
            self.assertEqual(p_cliff.mode, "HIDDEN_CLIFF_REPAIR")
            self.assertLess(p_cliff.hidden_cliff, -20.0)
            self.assertIn("0.45*Std + 0.55*SynthHidden", p_cliff.to_markdown())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([
                    "big-jump-diag", "--op", "GridSampler3D",
                    "--zip", str(z_valley),
                    "--std", "36.8", "--hid", "34.8",
                    "--top1-std", "59.0", "--top1-hid", "54.2",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["mode"], "CLEAN_SLATE_REWRITE")


class TestV32Ascend950FieldKBDistillation(unittest.TestCase):
    def test_field_kb_ingestor_7_groups_offline_and_idempotent(self) -> None:
        from autotango.kb.field_kb_ingestor import FIELD_KB_CORPUS_SCHEMA

        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            ingestor = Ascend950FieldKBIngestor(
                repo_root=Path(tmp) / "empty_clone",
                assets_dir=tmp_assets,
                allowed_root=tmp_assets,
            )
            field_atoms, unified_kb = ingestor.ingest()
            self.assertEqual(len(field_atoms), 32)
            self.assertEqual(len({a.atom_id for a in field_atoms}), len(field_atoms))

            groups: dict = {}
            for atom in field_atoms:
                self.assertEqual(atom.provenance["source_family"], "ascend_950dt_field_kb")
                group = atom.provenance["field_group"]
                groups[group] = groups.get(group, 0) + 1
                self.assertEqual(set(atom.projections), {"tilelang", "triton", "ascend_npu_ir"})
                for proj in atom.projections.values():
                    self.assertTrue(proj.code_snippet.strip())
                    self.assertTrue(proj.primitives)
            for expected_group in (
                "simd_vector_isa",
                "cube_mixed_cv",
                "triton_ascend_rules",
                "compiler_sync_pipeline",
                "memory_l2_ablation",
                "algorithmic_kernels",
                "verification_eval_ops",
            ):
                self.assertGreater(groups.get(expected_group, 0), 0, f"Missing field_kb group {expected_group}")

            corpus = json.loads((tmp_assets / "kir_field_kb_corpus.json").read_text(encoding="utf-8"))
            self.assertEqual(corpus["schema_version"], FIELD_KB_CORPUS_SCHEMA)
            self.assertTrue(corpus["zero_pii_sanitized"])
            self.assertEqual(corpus["ingested_count"], len(field_atoms))
            self.assertEqual(len(corpus["field_group_breakdown"]), 7)
            self.assertEqual(unified_kb.counts_by_provenance().get("ascend_950dt_field_kb"), len(field_atoms))

            # Deterministic & idempotent re-ingest
            field_atoms_2, kb_2 = ingestor.ingest()
            self.assertEqual([a.atom_id for a in field_atoms_2], [a.atom_id for a in field_atoms])
            self.assertEqual(kb_2.counts_by_provenance().get("ascend_950dt_field_kb"), len(field_atoms))

    def test_field_kb_corpus_preserved_by_other_ingestors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            for fname in (
                "gene_bank.json",
                "kir_cannbot_corpus.json",
                "kir_ecosystem_corpus.json",
                "kir_history_corpus.json",
                "kir_field_kb_corpus.json",
            ):
                src = ASSETS_DIR / fname
                if src.is_file():
                    shutil.copy2(src, tmp_assets / fname)
            raw_fkb = json.loads((tmp_assets / "kir_field_kb_corpus.json").read_text(encoding="utf-8"))
            n_fkb = len(raw_fkb["atoms"])
            self.assertEqual(n_fkb, 32)

            empty_clone = Path(tmp) / "empty_clone"
            empty_clone.mkdir()
            for ingestor_cls, kwargs in (
                (AscendEcosystemIngestor, {}),
                (CANNbotKnowledgeIngestor, {"limit": 1}),
                (AscendHistoryIngestor, {}),
            ):
                ing = ingestor_cls(
                    repo_root=empty_clone,
                    assets_dir=tmp_assets,
                    allowed_root=tmp_assets,
                )
                _, kb = ing.ingest(**kwargs)
                self.assertEqual(
                    kb.counts_by_provenance().get("ascend_950dt_field_kb"),
                    n_fkb,
                    f"{ingestor_cls.__name__} dropped ascend_950dt_field_kb atoms",
                )

    def test_field_kb_query_maturity_and_hgr_lesson_binding(self) -> None:
        from autotango.kb.governance import LessonsLedger, default_ascend_lessons, evaluate_atom_maturity
        from autotango.kb.kir import VALID_PROVENANCE_FAMILIES
        from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever

        self.assertIn("ascend_950dt_field_kb", VALID_PROVENANCE_FAMILIES)
        self.assertEqual(
            evaluate_atom_maturity(trials=0, wins=0, source_family="ascend_950dt_field_kb"),
            "L2_DRAFT",
        )
        kb = KIRKnowledgeBase.load_or_default(ASSETS_DIR)
        self.assertEqual(kb.counts_by_provenance().get("ascend_950dt_field_kb", 0), 32)
        hits = kb.query(
            archetype="reduction",
            bottlenecks=["UB_SPILL_OR_SYNC_STALL", "VECTOR_COMPUTE_BOUND"],
            arch_id="950DT",
            kind=None,
            top_k=10,
            op_name="Cummin",
            provenance_filter=("ascend_950dt_field_kb",),
        )
        self.assertGreaterEqual(len(hits), 3)

        cards = default_ascend_lessons()
        ids = {c.lesson_id for c in cards}
        for ll_id in tuple(f"LL-{i:03d}" for i in range(18, 28)):
            self.assertIn(ll_id, ids)
        for card in cards:
            ok, errs = card.validate()
            self.assertTrue(ok, f"{card.lesson_id} invalid: {errs}")

        ledger = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
        self.assertGreaterEqual(len(ledger.lessons), 27)
        ret = TangoHGRRetriever(kb, ledger)
        bundle = ret.retrieve(
            RetrievalQuery(
                op_name="Cummin",
                archetype="reduction",
                bottlenecks=("UB_SPILL_OR_SYNC_STALL",),
                error_signals=("507034", "PIPE_MTE2"),
            ),
            top_k=5,
            lesson_limit=3,
        )
        self.assertIn("LL-018", [c.lesson_id for c in bundle.bound_lessons])

    def test_field_kb_cli_parser_and_friction_ledger(self) -> None:
        from autotango.cli import build_parser
        from autotango.swarm.harness import FrictionLedger

        args = build_parser().parse_args(["ingest-field-kb"])
        self.assertEqual(args.func.__name__, "cmd_ingest_field_kb")

        fl = FrictionLedger(ledger_path=ASSETS_DIR / "friction_ledger.json", allowed_root=AUTOTANGO_ROOT)
        keys = {r.friction_key for r in fl.records.values()}
        self.assertIn("cross_core_wait_mte2_507034_deadlock", keys)
        self.assertIn("workspace_reuse_nan_poison_perf_flake", keys)
        self.assertIn("stale_whl_and_venv_race_in_eval", keys)


if __name__ == "__main__":
    unittest.main()
