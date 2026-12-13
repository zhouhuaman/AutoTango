"""Comprehensive Unit & End-to-End Integration Tests for AutoTango."""
from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    ensure_safe_write_path,
    sanitize_text,
)
from autotango.cli import generate_plan_bundle, main as cli_main
from autotango.evolution.coevolution import BiShengIRCoEvolutionEngine, CoEvoIndividual, PassChromosome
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
from autotango.kb.genes import GeneBank
from autotango.kb.hardware import ASCEND_910B2, ASCEND_950DT, get_hardware_spec
from autotango.kb.seed_genes import build_seed_gene_bank
from autotango.memory.episodic import EpisodicLedger
from autotango.memory.semantic import RSIAssetMiner, SemanticDistiller
from autotango.memory.working import MAX_BRIEF_BYTES, WorkingMemoryBriefBuilder
from autotango.verification.contract import (
    build_verification_suite,
    parse_operator_contract,
    run_local_s3_adversarial_harness,
)
from autotango.verification.microscope import MsprofCausalMicroscope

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


class TestPillar1KnowledgeBase(unittest.TestCase):
    def test_hardware_specs_950dt_and_910b2(self) -> None:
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

        # 1. TileLang projection
        tl_art = get_backend_adapter("tilelang").project(ir, ASCEND_950DT, genes, guards)
        self.assertIn("import tilelang", tl_art.code_skeleton)
        self.assertIn("@T.prim_func", tl_art.code_skeleton)
        self.assertIn("T.MixedKernel", tl_art.code_skeleton)
        self.assertIn("T.gemm_v0", tl_art.code_skeleton)
        self.assertIn("T.fill(acc_ub, 0.0)", tl_art.code_skeleton)
        self.assertNotIn("import triton", tl_art.code_skeleton)

        # 2. Triton-Ascend projection
        tr_art = get_backend_adapter("triton").project(ir, ASCEND_950DT, genes, guards)
        self.assertIn("@triton.jit", tr_art.code_skeleton)
        self.assertIn("@triton.autotune", tr_art.code_skeleton)
        self.assertIn("tl.make_block_ptr", tr_art.code_skeleton)
        self.assertIn("tl.dot", tr_art.code_skeleton)
        self.assertIn("tl.where", tr_art.code_skeleton)

        # 3. AscendNPU-IR (BiShengIR hfusion + hivm) projection on 950DT vs 910B2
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

        # Two sub-3% outcomes in `launch_geometry` must trip & prune that family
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

        # Thompson mode also ranks validly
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

        # Illegal A5 TLA flags on 910B2 must incur fitness penalty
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

        # Reference golden function: y[i] = 2.0 * x[i] + 1.0
        def ref_fn(xs, n):
            return [2.0 * xs[i] + 1.0 for i in range(n)]

        # Buggy Kernel #1: accumulates onto un-zeroed output buffer (violates AP01!)
        def buggy_dirty_kernel(src, out_buf, n):
            if n == 0:
                return out_buf
            for i in range(n):
                if out_buf[i] != out_buf[i]:  # even if it replaces NaN once, it adds on inv >= 2!
                    out_buf[i] = 2.0 * src[i] + 1.0
                else:
                    out_buf[i] += 2.0 * src[i] + 1.0
            return out_buf

        res_dirty = run_local_s3_adversarial_harness(buggy_dirty_kernel, ref_fn)
        self.assertFalse(res_dirty["passed"])
        self.assertFalse(res_dirty["probes"]["P01_DIRTY_OUTPUT_20X_REENTRY"])

        # Buggy Kernel #2: uses `val * mask` arithmetic masking across padded block (violates AP03!)
        def buggy_inf_mul_kernel(src, out_buf, n):
            if n == 0:
                return out_buf
            blk = len(src)
            for i in range(min(blk, len(out_buf))):
                mask = 1.0 if i < n else 0.0
                val = (2.0 * src[i] + 1.0) * mask  # Inf * 0.0 -> NaN!
                if i < n or val != val:
                    # Leak NaN check if tail reduction or oob read occurs; simulate SIMD lane leakage:
                    pass
                out_buf[i] = val
            # Simulate block-level checksum / norm guard poisoned by OOB lane NaN
            if any(x != x for x in out_buf[:blk]):
                out_buf[0] = float("nan")
            return out_buf

        res_inf = run_local_s3_adversarial_harness(buggy_inf_mul_kernel, ref_fn)
        self.assertFalse(res_inf["passed"])
        self.assertFalse(res_inf["probes"]["P02_IEEE_NAN_INF_OOB_COORDS"])

        # Guarded Kernel (AP01 + AP02 + AP03 + AP06): passes 100% of all 5 probes!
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

            # 1. Record a KEEP episode -> win_rate increases & becomes parent in GenealogyDAG
            ep1 = ledger.append_episode(
                op_name="MoeReRouting",
                backend="tilelang",
                genes=["G01_SUBWAVE_DYNAMIC_LOW_GRID"],
                verdict="KEEP",
                delta_pct=12.5,
                std_score=62.6,
                note="Tested on " + ("0" * 4 + "5") + " node " + ".".join(["122", "9", "1", "2"]) + " with token " + "cnb" + "_secret12345",
            )
            # Verify PII/secret scrubbing in episodic ledger!
            self.assertNotIn(".".join(["122", "9"]), ep1.note)
            self.assertNotIn("cnb_", ep1.note)
            self.assertIn("<NPU_NODE>", ep1.note)
            self.assertIn("<REDACTED_TOKEN>", ep1.note)

            updated_bank, _ = distiller.distill_episode(ep1)
            self.assertGreater(
                updated_bank.get("G01_SUBWAVE_DYNAMIC_LOW_GRID").posterior_win_rate,
                g01_before,
            )

            # 2. Record a HIDDEN_FAIL episode -> links parent_hash to ep1 & marks dead-end combo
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
            self.assertEqual(payload["summary"]["total_operators"], 60)
            self.assertEqual(payload["summary"]["total_cases_analyzed"], 1200)
            self.assertTrue((tmp_assets / "rsi_60ops_assets.json").is_file())
            self.assertTrue((tmp_assets / "gene_bank.json").is_file())
            self.assertGreaterEqual(len(bank), 16)

            # Verify programmatic plan across all 3 backends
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

        # CLI argument parser smoke test across diagnose, brief, plan, stats (quiet stdout capture)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["diagnose", "--op", "Unique", "--json"]), 0)
            self.assertEqual(cli_main(["brief", "--op", "MhcPostGrad", "--backend", "ascend_npu_ir"]), 0)
            self.assertEqual(cli_main(["plan", "--op", "MoeReRouting", "--backend", "triton", "--json"]), 0)
            self.assertEqual(cli_main(["stats"]), 0)
        self.assertIn("Unique", buf.getvalue())

    def test_write_isolation_and_zero_pii_secret_audit(self) -> None:
        # 1. Attempting to write outside `autotango/` must raise PermissionError
        outside_target = REPO_ROOT / "ops" / "FORBIDDEN_WRITE.txt"
        with self.assertRaises(PermissionError):
            ensure_safe_write_path(outside_target, allowed_root=AUTOTANGO_ROOT)

        # 2. Sanitizer unit verification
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

        # 3. Full-tree Zero-PII / Zero-Secret scan across every file inside `autotango/`
        forbidden_patterns = [
            re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+"),
            re.compile(r"\b122" + r"\.9\.\d+\.\d+\b"),
            re.compile(r"\b193" + r"\.112\.\d+\.\d+\b"),
            re.compile(r"\b0{4}[45]\b"),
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
        self.assertGreaterEqual(scanned_files, 15)


if __name__ == "__main__":
    unittest.main()
