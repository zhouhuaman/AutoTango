"""Unified Command-Line Interface for AutoTango v2.0 Operator Generation & RSI Foundation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, __version__, to_rel_posix_path
from autotango.evolution.coevolution import BiShengIRCoEvolutionEngine
from autotango.evolution.egir import MetaEvolutionAOS, RSIGenome
from autotango.evolution.ir import build_canonical_schedule_ir
from autotango.evolution.selector import CausalBayesianGeneSelector, EliteCell, MAPElitesArchive
from autotango.kb.adapters import ADAPTER_REGISTRY, get_backend_adapter
from autotango.kb.cannbot_ingestor import CANNbotKnowledgeIngestor
from autotango.kb.ecosystem_ingestor import AscendEcosystemIngestor
from autotango.kb.field_kb_ingestor import Ascend950FieldKBIngestor
from autotango.kb.history_ingestor import AscendHistoryIngestor
from autotango.kb.genes import GeneBank
from autotango.kb.governance import MATURITY_LEVELS, LessonsLedger, evaluate_atom_maturity
from autotango.kb.hardware import get_hardware_spec, list_supported_hardware
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever, benchmark_hgr_vs_legacy_ucb
from autotango.memory.auto_memory import AutoTangoRSISession, LongTermMemory
from autotango.memory.episodic import EpisodicLedger
from autotango.memory.semantic import RSIAssetMiner, SemanticDistiller
from autotango.memory.working import MAX_BRIEF_BYTES, WorkingMemoryBriefBuilder
from autotango.studio.server import build_unified_v3_snapshot, launch_studio_server
from autotango.swarm.handoff import FreshContextReviewer
from autotango.swarm.harness import FrictionLedger
from autotango.verification.contract import infer_operator_archetype, parse_operator_contract
from autotango.verification.cost_model import AscendAnalyticalCostModel
from autotango.verification.microscope import BOTTLENECK_TYPES, MsprofCausalMicroscope
from autotango.verification.msprof_parser import MsprofReportParser
from autotango.verification.preboard import PreBoardAccuracyVerifier, PreBoardCompileVerifier
from autotango.worker_bridge import MAX_WORKER_HINT_BYTES, WorkerSupervisorBridge


def cmd_mine(_: argparse.Namespace) -> int:
    miner = RSIAssetMiner(repo_root=REPO_ROOT, assets_dir=ASSETS_DIR, allowed_root=AUTOTANGO_ROOT)
    assets_payload, gene_bank = miner.mine_all()
    s = assets_payload["summary"]
    assets_rel = to_rel_posix_path(ASSETS_DIR / "rsi_60ops_assets.json", REPO_ROOT)
    bank_rel = to_rel_posix_path(ASSETS_DIR / "gene_bank.json", REPO_ROOT)

    print(f"[AutoTango RSI Asset Miner v{__version__}]")
    print(f"  Operators Mined         : {s['total_operators']} ({s['total_cases_analyzed']} benchmark cases)")
    print(
        f"  Profile Coverage        : {s['case_gap_cache_direct_ops']} direct cache + "
        f"{s['doc_reconstructed_ops']} doc-calibrated"
    )
    print(f"  TL-Only Verified Ops    : {s['tl_only_verified_ops']}/{s['total_operators']}")
    print(
        f"  Aggregate Std Score     : {s['aggregate_current_std_score']:.2f} vs "
        f"#1 Clowder-RSI {s['aggregate_clowder_rsi_top1_std']:.2f} (gap +{s['aggregate_std_gap']:.2f})"
    )
    print(
        f"  Aggregate Hid Score     : {s['aggregate_current_hid_score']:.2f} vs "
        f"#1 Clowder-RSI {s['aggregate_clowder_rsi_top1_hid']:.2f} (gap +{s['aggregate_hid_gap']:.2f})"
    )
    print(f"  Est. Recoverable Std Pts: +{s['estimated_recoverable_std_points']:.2f}")
    print(
        f"  RSI Gene Bank Size      : {len(gene_bank)} "
        f"({len(gene_bank.optimization_genes())} opt + {len(gene_bank.guard_genes())} guard)"
    )
    print(f"  Saved Sanitized Assets  : {assets_rel}")
    print(f"  Saved Posterior Bank    : {bank_rel}")
    return 0


def cmd_ingest_cannbot(args: argparse.Namespace) -> int:
    ingestor = CANNbotKnowledgeIngestor(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    ingested, unified_kb = ingestor.ingest(limit=args.limit)
    corpus_rel = to_rel_posix_path(ASSETS_DIR / "kir_cannbot_corpus.json", REPO_ROOT)
    kb_rel = to_rel_posix_path(ASSETS_DIR / "kir_knowledge_base.json", REPO_ROOT)

    print(f"[AutoTango v{__version__} · CANNbot & Ascend Skill -> Tango-KIR Compiler]")
    print(f"  Ingested CANNbot/Skill Atoms : {len(ingested)}")
    print(f"  Unified Tango-KIR Total Atoms: {len(unified_kb)}")
    print(f"  Provenance Breakdown         : {json.dumps(unified_kb.counts_by_provenance(), ensure_ascii=False)}")
    print(f"  Saved Sanitized Corpus       : {corpus_rel}")
    print(f"  Saved Unified KIR Database   : {kb_rel}")
    return 0


def cmd_ingest_ecosystem(_: argparse.Namespace) -> int:
    ingestor = AscendEcosystemIngestor(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    eco_atoms, unified_kb = ingestor.ingest()
    eco_rel = to_rel_posix_path(ASSETS_DIR / "kir_ecosystem_corpus.json", REPO_ROOT)
    kb_rel = to_rel_posix_path(ASSETS_DIR / "kir_knowledge_base.json", REPO_ROOT)

    fam_counts: Dict[str, int] = {}
    for a in eco_atoms:
        f = str(a.provenance.get("source_family", "unknown"))
        fam_counts[f] = fam_counts.get(f, 0) + 1

    print(f"[AutoTango v{__version__} · Full Ascend Ecosystem -> Tango-KIR Compiler]")
    print(f"  Ingested Ecosystem Atoms     : {len(eco_atoms)} across {len(fam_counts)} library families")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"    - {fam:<36}: {cnt:>2} atoms")
    print(f"  Unified Tango-KIR Total Atoms: {len(unified_kb)}")
    print(f"  Global Provenance Breakdown  : {json.dumps(unified_kb.counts_by_provenance(), ensure_ascii=False)}")
    print(f"  Saved Ecosystem Corpus       : {eco_rel}")
    print(f"  Saved Unified KIR Database   : {kb_rel}")
    return 0


def cmd_ingest_history(_: argparse.Namespace) -> int:
    ingestor = AscendHistoryIngestor(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    hist_atoms, unified_kb = ingestor.ingest()
    hist_rel = to_rel_posix_path(ASSETS_DIR / "kir_history_corpus.json", REPO_ROOT)
    kb_rel = to_rel_posix_path(ASSETS_DIR / "kir_knowledge_base.json", REPO_ROOT)

    grp_counts: Dict[str, int] = {}
    for a in hist_atoms:
        g = str(a.provenance.get("history_group", "unknown"))
        grp_counts[g] = grp_counts.get(g, 0) + 1

    print(f"[AutoTango v{__version__} · Historical Ascend FlashAttention -> Tango-KIR Compiler]")
    print(f"  Ingested History Atoms       : {len(hist_atoms)} across {len(grp_counts)} knowledge groups")
    for grp, cnt in sorted(grp_counts.items()):
        print(f"    - {grp:<36}: {cnt:>2} atoms")
    print(f"  Unified Tango-KIR Total Atoms: {len(unified_kb)}")
    print(f"  Global Provenance Breakdown  : {json.dumps(unified_kb.counts_by_provenance(), ensure_ascii=False)}")
    print(f"  Saved History Corpus         : {hist_rel}")
    print(f"  Saved Unified KIR Database   : {kb_rel}")
    return 0


def cmd_ingest_field_kb(_: argparse.Namespace) -> int:
    ingestor = Ascend950FieldKBIngestor(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    field_atoms, unified_kb = ingestor.ingest()
    field_rel = to_rel_posix_path(ASSETS_DIR / "kir_field_kb_corpus.json", REPO_ROOT)
    kb_rel = to_rel_posix_path(ASSETS_DIR / "kir_knowledge_base.json", REPO_ROOT)

    grp_counts: Dict[str, int] = {}
    for a in field_atoms:
        g = str(a.provenance.get("field_group", "unknown"))
        grp_counts[g] = grp_counts.get(g, 0) + 1

    print(f"[AutoTango v{__version__} · Ascend 950DT Field KB -> Tango-KIR Compiler]")
    print(f"  Ingested Field KB Atoms      : {len(field_atoms)} across {len(grp_counts)} knowledge groups")
    for grp, cnt in sorted(grp_counts.items()):
        print(f"    - {grp:<36}: {cnt:>2} atoms")
    print(f"  Unified Tango-KIR Total Atoms: {len(unified_kb)}")
    print(f"  Global Provenance Breakdown  : {json.dumps(unified_kb.counts_by_provenance(), ensure_ascii=False)}")
    print(f"  Saved Field KB Corpus        : {field_rel}")
    print(f"  Saved Unified KIR Database   : {kb_rel}")
    return 0


def cmd_worker_hint(args: argparse.Namespace) -> int:
    bridge = WorkerSupervisorBridge(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    hint = bridge.build_worker_hint(
        op_name=args.op,
        backend=args.backend,
        arch=args.arch,
        max_bytes=MAX_WORKER_HINT_BYTES,
    )
    b_len = len(hint.encode("utf-8"))
    if b_len > MAX_WORKER_HINT_BYTES:
        raise RuntimeError(f"worker-hint exceeded {MAX_WORKER_HINT_BYTES}B budget: {b_len}B")
    sys.stdout.write(hint)
    return 0


def cmd_worker_feedback(args: argparse.Namespace) -> int:
    bridge = WorkerSupervisorBridge(
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    receipt = bridge.process_worker_feedback(
        op_name=args.op,
        result_file=Path(args.result_file),
        backend=args.backend,
        arch=args.arch,
    )
    print(json.dumps(receipt, ensure_ascii=False))
    return 0


def cmd_query_kir(args: argparse.Namespace) -> int:
    kb = KIRKnowledgeBase.load_or_default(assets_dir=ASSETS_DIR)
    lessons_led = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
    archetype = infer_operator_archetype(args.op)
    if args.bottleneck:
        b_list = [args.bottleneck]
    else:
        diag = MsprofCausalMicroscope(repo_root=REPO_ROOT).diagnose(args.op, arch=args.arch)
        b_list = diag.f3_hardware_bottleneck.get("active_bottlenecks", [diag.dominant_bottleneck])

    mode = getattr(args, "mode", "hgr")
    err_sig = [getattr(args, "error", "")] if getattr(args, "error", "") else []
    bound_lessons = []
    if mode == "hgr":
        retriever = TangoHGRRetriever(kir_kb=kb, lessons_ledger=lessons_led)
        bundle = retriever.retrieve(
            RetrievalQuery(
                op_name=args.op,
                archetype=archetype,
                bottlenecks=b_list,
                arch_id=args.arch,
                kind=None,
                error_signals=err_sig,
            ),
            top_k=args.top_k,
            lesson_limit=3,
        )
        results = [(r.final_score, r.atom) for r in bundle.results]
        bound_lessons = bundle.bound_lessons
        meta_tail = f"mode=Tango-HGR | div={bundle.transform_diversity:.2f} | {bundle.latency_ms:.1f}ms"
    else:
        results = kb.query(
            archetype=archetype,
            bottlenecks=b_list,
            arch_id=args.arch,
            kind=None,
            top_k=args.top_k,
            op_name=args.op,
        )
        meta_tail = "mode=legacy-ucb"

    if args.json:
        payload = [
            {"ucb_utility": score, "atom": atom.to_dict()}
            for score, atom in results
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(
        f"=== Tango-KIR Query ({meta_tail}): op={args.op} (archetype={archetype}) | "
        f"bottlenecks={b_list} | arch={args.arch} ==="
    )
    for rank, (score, atom) in enumerate(results, start=1):
        prov = atom.provenance.get("source_family", "unknown")
        cat = atom.provenance.get("category_path", "")
        print(
            f"{rank}. [{atom.atom_id}] (score={score:.3f}, win={atom.posterior.win_rate:.1%}, "
            f"gain={list(atom.posterior.expected_gain_range_pct)}%) :: {atom.title}"
        )
        print(f"   Provenance : {prov} ({cat})")
        print(f"   Transforms : {', '.join(atom.canonical_transforms)}")
        if atom.falsification_boundary:
            print(f"   Falsify [!] : {atom.falsification_boundary[0]}")
    if bound_lessons:
        print("\n[1-Hop Graph-Bound LL-XXX Guardrails]")
        for card in bound_lessons:
            print(f"  - {card.lesson_id}: {card.title} -> {card.executable_guard}")
    return 0


def cmd_bench_retrieval(args: argparse.Namespace) -> int:
    kb = KIRKnowledgeBase.load_or_default(assets_dir=ASSETS_DIR)
    lessons_led = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
    report = benchmark_hgr_vs_legacy_ucb(kb, lessons_led)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    u = report["legacy_ucb"]
    h = report["tango_hgr"]
    print(f"=== Tango-HGR vs Legacy UCB Retrieval Benchmark ({report['kir_pool_size']} KIR Atoms, {report['total_cases']} Ops) ===")
    print(f"  Legacy UCB : P@3={u['precision_at_3']:.1%} | Diversity={u['mean_diversity']:.3f} | Bound LL={u['distinct_lessons_bound']} | Latency={u['mean_latency_ms']:.2f}ms")
    print(f"  Tango-HGR  : P@3={h['precision_at_3']:.1%} | Diversity={h['mean_diversity']:.3f} | Bound LL={h['distinct_lessons_bound']} | Latency={h['mean_latency_ms']:.2f}ms")
    for c in report["cases"]:
        print(f"  - {c['op']:<30} UCB={c['ucb_p3']:.2f} -> HGR={c['hgr_p3']:.2f} | LL={c['hgr_lessons']} | {c['latency_ms']:.1f}ms | {c['hgr_top3']}")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    microscope = MsprofCausalMicroscope(repo_root=REPO_ROOT)
    diag = microscope.diagnose(args.op, arch=args.arch)
    if args.json:
        print(json.dumps(diag.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"=== MsprofCausalMicroscope Diagnosis: {diag.op_name} ({diag.arch_id}) ===")
    print(
        f"Archetype: {diag.archetype} | Source: {diag.profile_source} | "
        f"Dominant Bottleneck: {diag.dominant_bottleneck}"
    )
    print(
        f"Scores   : Std {diag.current_std_score:.2f} vs #1 {diag.top1_std_score:.2f} (gap +{diag.std_gap_to_top1:.2f}) | "
        f"Hid {diag.current_hid_score:.2f} vs #1 {diag.top1_hid_score:.2f} (gap +{diag.hid_gap_to_top1:.2f})"
    )
    print(
        f"Perf Loss: -{diag.perf_points_lost_of_60:.2f}/60.0 pts | "
        f"Estimated Recoverable Std: +{diag.estimated_recoverable_std_pts:.2f} pts"
    )
    print("\n[Regime Breakdown]")
    for r in diag.regime_summaries:
        print(
            f"  - {r.regime:<22} ({r.case_count:>2} cases): mean={r.mean_us:>7.2f}us vs "
            f"thw={r.mean_thw:>6.2f}us | lost=-{r.lost_points:>5.2f} pts | {r.dominant_bottleneck}"
        )
    print("\n[Top-6 Point-Loss Cases]")
    for c in diag.top_loss_cases:
        print(
            f"  - {c.case_id:<28} [{c.regime:<18}] lost=-{c.lost_points:.2f} (ps={c.ps:.3f}) | "
            f"{c.us:.2f}us vs thw={c.thw:.2f}us ({c.slowdown_vs_thw:.1f}x, nk={c.nk}) -> {c.bottleneck}"
        )
    print(f"\n[F1 Compile/Purity] {json.dumps(diag.f1_compile_purity, ensure_ascii=False)}")
    print(f"[F2 Contract/Guard] {json.dumps(diag.f2_accuracy_contract, ensure_ascii=False)}")
    print(f"[Triggered RSI Genes] {', '.join(diag.triggered_gene_ids)}")
    return 0


def generate_plan_bundle(
    op_name: str,
    backend: str,
    arch: str = "950DT",
    mode: str = "ucb",
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = ASSETS_DIR,
) -> Dict[str, Any]:
    """Programmatic entry for `plan`: produces Schedule IR + EGIR Genome + projected DSL/IR."""
    hw = get_hardware_spec(arch)
    bank = GeneBank.load_or_seed(assets_dir / "gene_bank.json")
    microscope = MsprofCausalMicroscope(repo_root=repo_root)
    diag = microscope.diagnose(op_name, arch=hw.arch_id)
    contract = parse_operator_contract(op_name, repo_root=repo_root)

    ledger = EpisodicLedger(ledger_path=assets_dir / "episodic_ledger.jsonl")
    dag = ledger.build_dag(op_name=op_name)

    selector = CausalBayesianGeneSelector(bank)
    active_b = diag.f3_hardware_bottleneck.get("active_bottlenecks", [diag.dominant_bottleneck])
    selected_scored, guards = selector.select_top_genes(
        hw=hw,
        active_bottlenecks=active_b,
        archetype=contract.archetype,
        top_k=3,
        mode=mode,
        dead_end_checker=lambda combo: dag.is_dead_end_combo(op_name, backend, combo),
    )
    selected_genes = [g for _, g in selected_scored]

    parent_rec = dag.best_keep_for_op(op_name, backend=backend)
    base_ir = build_canonical_schedule_ir(
        op_name=op_name,
        archetype=contract.archetype,
        hw=hw,
        selected_genes=selected_genes,
        guard_genes=guards,
        allow_inplace=contract.allow_inplace,
        parent_hash=parent_rec.ir_hash if parent_rec else None,
        generation=(1 if parent_rec else 0),
    )

    pass_chrom = None
    coevo_summary = None
    final_ir = base_ir
    adapter = get_backend_adapter(backend)
    if adapter.backend_name == "ascend_npu_ir":
        coevo = BiShengIRCoEvolutionEngine(seed=42)
        best_ind, history = coevo.evolve(
            base_ir=base_ir,
            hw=hw,
            active_bottlenecks=active_b,
            generations=5,
            pop_size=6,
        )
        final_ir = best_ind.schedule_ir
        pass_chrom = best_ind.pass_chromosome
        coevo_summary = {
            "synergy_fitness": best_ind.synergy_fitness,
            "fitness_trajectory": history,
            "synergy_notes": best_ind.notes,
        }

    egir_genome = RSIGenome.from_canonical_schedule_ir(final_ir, hw)
    artifact = adapter.project(
        ir=final_ir,
        hw=hw,
        genes=selected_genes,
        guards=guards,
        pass_chromosome=pass_chrom,
    )

    return {
        "op_name": op_name,
        "backend": adapter.backend_name,
        "arch_id": hw.arch_id,
        "diagnosis_summary": {
            "dominant_bottleneck": diag.dominant_bottleneck,
            "std_gap_to_top1": diag.std_gap_to_top1,
            "recoverable_std_pts": diag.estimated_recoverable_std_pts,
        },
        "selected_genes": [
            {"gene_id": g.gene_id, "score": s, "win_rate": round(g.posterior_win_rate, 4)}
            for s, g in selected_scored
        ],
        "guard_genes": [g.gene_id for g in guards],
        "canonical_schedule_ir": final_ir.to_dict(),
        "egir_genome": egir_genome.to_dict(),
        "coevolution": coevo_summary,
        "projected_artifact": artifact.to_dict(),
    }


def cmd_plan(args: argparse.Namespace) -> int:
    bundle = generate_plan_bundle(
        op_name=args.op,
        backend=args.backend,
        arch=args.arch,
        mode=args.mode,
    )
    if args.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
        return 0

    ir_d = bundle["canonical_schedule_ir"]
    art = bundle["projected_artifact"]
    print(
        f"=== AutoTango Synthesis Plan: {bundle['op_name']} -> "
        f"backend={bundle['backend']} | arch={bundle['arch_id']} ==="
    )
    print(
        f"Canonical IR / EGIR ID    : {ir_d['ir_hash']} / {bundle['egir_genome']['genome_id']} "
        f"(parent={ir_d['parent_hash']})"
    )
    print(
        f"Causal Bottleneck         : {bundle['diagnosis_summary']['dominant_bottleneck']} "
        f"(recoverable +{bundle['diagnosis_summary']['recoverable_std_pts']:.2f} pts)"
    )
    print("Selected Top RSI Genes    :")
    for item in bundle["selected_genes"]:
        print(f"  * {item['gene_id']} (UCB={item['score']:.3f}, posterior_win={item['win_rate']:.1%})")
    print(f"Mandatory Guard Genes     : {', '.join(bundle['guard_genes'])}")

    print("\n[Multi-Regime Dispatch Plan]")
    for reg in ir_d["dispatch_plan"]["regimes"]:
        print(
            f"  - {reg['regime_name']:<22}: engine={reg['engine']:<6} max_grid={reg['max_grid']:<3} "
            f"tiles={reg['tile_sizes']} stages={reg['pipeline_stages']} cache={reg['l2_cache_policy']}"
        )

    if bundle["coevolution"] is not None:
        ce = bundle["coevolution"]
        print(
            f"\n[BiShengIR Schedule x Pass Co-Evolution] synergy_fitness={ce['synergy_fitness']:.4f} "
            f"trajectory={ce['fitness_trajectory']}"
        )
        for note in ce["synergy_notes"]:
            print(f"  - {note}")

    print(f"\n[Compiler / Autotune Options]\n  {' '.join(art['compile_options'])}")
    if art["opt_pass_pipeline"]:
        print(f"[Optimization Pass Pipeline]\n  {' '.join(art['opt_pass_pipeline'])}")
    print(f"\n[Projected `{bundle['backend']}` Skeleton]\n{art['code_skeleton']}")
    return 0


def _audit_candidate_file(file_path: str, backend: str) -> dict:
    """Fast (<0.1s) local AST + Ascend 950DT static gate before SSH/NPU compilation."""
    import ast, os, re

    errors: list[str] = []
    warnings: list[str] = []
    if not os.path.isfile(file_path):
        return {"passed": False, "file": file_path, "errors": [f"File not found: {file_path}"], "warnings": []}
    src = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    # 1. Python AST syntax check
    try:
        ast.parse(src, filename=file_path)
    except SyntaxError as exc:
        errors.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
    # 2. Pure TileLang checks (no Triton / hybrid leaks)
    if backend == "tilelang":
        has_rel_delegate = bool(re.search(r"^\s*from\s+\.[A-Za-z0-9_.]+\s+import\b", src, re.M))
        if "tilelang" not in src and not has_rel_delegate:
            warnings.append("No `tilelang` reference found in this file (ensure top-level `cann_bench/__init__.py` has unconditional `import tilelang`).")
        if re.search(r"^\s*(?:import\s+triton|from\s+triton\b)|@triton\.jit", src, re.M):
            errors.append("Forbidden Triton import/@triton.jit found in pure TileLang candidate.")
        if re.search(r"is_npu\s*=\s*True", src):
            errors.append("Legacy `T.Kernel(..., is_npu=True)` is invalid on TileLang 0.1.15 Ascend950DT.")
        if re.search(r"T\.alloc_ub\s*\(", src):
            warnings.append("Detected `T.alloc_ub` (verify TileLang 0.1.15 uses `T.alloc_shared` / `T.simd.alloc_var`).")
        if re.search(r"T\.SimdVF\b", src) and "T.simd.alloc_var" not in src and "alloc_var" not in src:
            warnings.append("`T.SimdVF` used without `T.simd.alloc_var`: watch for scalar spill/stack overflow.")
        if re.search(r"bfloat16_t\s*\)\s*\(\s*float", src):
            errors.append("Forbidden scalar `(bfloat16_t)(float)` cast detected (bisheng compile/precision pitfall).")
        # Heuristic UB static sum check per @T.prim_func (catches EE1017 dyn_ubuf_bytes > 248KB!)
        elem_bytes = {"float32": 4, "int32": 4, "float16": 2, "bfloat16": 2, "int16": 2, "int8": 1, "uint8": 1}
        prim_blocks = re.split(r"(?=@T\.prim_func\b)", src)
        large_bufs = []
        over_limit_funcs = []
        for idx_b, blk in enumerate(prim_blocks):
            if "@T.prim_func" not in blk and len(prim_blocks) > 1:
                continue
            ub_allocs = re.findall(
                r"T\.alloc_shared\s*\(\s*\(([^)]+)\)\s*,\s*['\"](float32|float16|bfloat16|int32|int16|int8|uint8)['\"]",
                blk,
            )
            func_total = 0
            for shape_s, dt in ub_allocs:
                dims = [d.strip() for d in shape_s.split(",") if d.strip()]
                if all(d.isdigit() for d in dims):
                    prod = 1
                    for d in dims:
                        prod *= int(d)
                    nbytes = prod * elem_bytes.get(dt, 4)
                    func_total += nbytes
                    if nbytes > 240 * 1024:
                        large_bufs.append(f"({shape_s},{dt})={nbytes // 1024}KB")
            if func_total > 248 * 1024 and not large_bufs:
                fn_m = re.search(r"def\s+([A-Za-z0-9_]+)\s*\(", blk)
                fn_name = fn_m.group(1) if fn_m else f"prim_func_{idx_b}"
                over_limit_funcs.append(f"{fn_name}={func_total // 1024}KB>248KB")
            elif func_total > 200 * 1024 and re.search(r"num_stages\s*=\s*[2-9]", blk):
                fn_m = re.search(r"def\s+([A-Za-z0-9_]+)\s*\(", blk)
                fn_name = fn_m.group(1) if fn_m else f"prim_func_{idx_b}"
                warnings.append(
                    f"EE1017 risk in `{fn_name}`: static UB sum {func_total // 1024}KB + `num_stages>=2` may exceed 248KB hardware UB limit on wide Hidden shapes."
                )
        if large_bufs:
            errors.append(f"Single static shared/UB buffer exceeds 240KB 950DT UB budget: {', '.join(large_bufs[:4])}")
        if over_limit_funcs:
            errors.append(f"Cumulative static UB in prim_func exceeds 248KB 950DT EE1017 limit: {', '.join(over_limit_funcs[:3])}")
        # Hidden S3 non-determinism risk (back-to-back invocation dirty accumulator check)
        if re.search(r"T\.atomic_add\b", src) and not re.search(r"\bzero_\s*\(|\bzeros_like\b|\bT\.clear\b|\bT\.fill\b", src):
            warnings.append("`T.atomic_add` used without explicit zero-init (`zero_`/`T.clear`/`T.fill`): risk of invocation-7/8 dirty-buffer non-determinism on Hidden!")
        # Hidden low-precision cancellation / small-value MARE risk
        if re.search(r"['\"](?:float16|bfloat16)['\"]", src) and re.search(r"\b(?:exp|softmax|reduce_sum|sum)\b", src, re.I):
            if "float32" not in src:
                warnings.append("Low-precision (`fp16`/`bf16`) exp/softmax/reduction detected without `float32` accumulation — high risk of Hidden cancellation/small-value MARE failure!")
        # Warn against hardcoded exact-tuple shape branches (Std overfitting hurts Hidden!)
        exact_branches = len(re.findall(r"shape\s*==\s*\(\s*\d+\s*,", src))
        if exact_branches >= 4:
            warnings.append(f"Detected {exact_branches} hardcoded exact `shape == (...)` branches — prefer generalized range thresholds for Hidden generalization!")
    return {"passed": len(errors) == 0, "file": file_path, "errors": errors, "warnings": warnings}


def cmd_precheck(args: argparse.Namespace) -> int:
    if getattr(args, "file", None):
        f_rep = _audit_candidate_file(args.file, args.backend)
        if args.json:
            print(json.dumps(f_rep, indent=2, ensure_ascii=False))
            return 0 if f_rep["passed"] else 1
        print(f"=== AutoTango v{__version__} Pre-Board File Check: {args.op} ({args.file}) ===")
        print(f"Status: {'PASS' if f_rep['passed'] else 'FAIL'} | errors={len(f_rep['errors'])} | warnings={len(f_rep['warnings'])}")
        for e in f_rep["errors"]:
            print(f"  [ERROR] {e}")
        for w in f_rep["warnings"]:
            print(f"  [WARN]  {w}")
        return 0 if f_rep["passed"] else 1

    bundle = generate_plan_bundle(op_name=args.op, backend=args.backend, arch=args.arch)
    hw = get_hardware_spec(args.arch)
    genome = RSIGenome.from_dict(bundle["egir_genome"])
    from autotango.kb.adapters.base import ProjectedArtifact

    artifact = ProjectedArtifact(**bundle["projected_artifact"])

    comp_rep = PreBoardCompileVerifier().verify(genome, artifact, hw)
    acc_rep = PreBoardAccuracyVerifier().verify(genome)
    cm_eval = AscendAnalyticalCostModel(arch=hw.arch_id).evaluate_genome(genome)

    payload = {
        "op_name": args.op,
        "backend": artifact.backend,
        "arch_id": hw.arch_id,
        "genome_id": genome.genome_id,
        "compile_verification": comp_rep.to_dict(),
        "accuracy_verification": acc_rep.to_dict(),
        "analytical_cost_model": cm_eval.to_dict(),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"=== AutoTango v{__version__} Pre-Board Verification: {args.op} ({artifact.backend} | {hw.arch_id}) ===")
    print(
        f"1. Static Compile & Capacity : {'PASS' if comp_rep.passed else 'FAIL'} | "
        f"Peak UB={comp_rep.peak_ub_bytes // 1024}KB/{comp_rep.ub_limit_bytes // 1024}KB | "
        f"Peak L1={comp_rep.peak_l1_bytes // 1024}KB | Stack={comp_rep.max_thread_stack_bytes}B"
    )
    for err in comp_rep.errors:
        print(f"   [ERROR] {err}")
    print(
        f"2. Low-P & S3 20x Dirty Gate : {'PASS' if acc_rep.passed else 'FAIL'} | "
        f"LowP MARE={acc_rep.simulated_lowp_mare:.3e} (<= {acc_rep.mare_threshold:.1e}) | "
        f"Probes={sum(1 for v in acc_rep.s3_probes.values() if v)}/{len(acc_rep.s3_probes)} PASS"
    )
    print(
        f"3. Analytical CostModel      : Geomean={cm_eval.geomean_predicted_us:.2f}us | "
        f"Dominant Pipe={cm_eval.dominant_pipe}"
    )
    for c in cm_eval.cases:
        print(
            f"   - {c.case_id:<24} [{c.routed_regime:<20}]: pred={c.predicted_us:>7.2f}us | "
            f"BW={c.effective_bw_gbps:>6.1f} GB/s | MFU={c.mfu_pct:>5.2f}% | dom={c.dominant_pipe}"
        )
    return 0 if (comp_rep.passed and acc_rep.passed) else 1


def cmd_parse_msprof(args: argparse.Namespace) -> int:
    parser = MsprofReportParser()
    rep = parser.parse(args.input, op_name=args.op, expected_kernel=args.kernel)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(f"=== AutoTango msprof Raw Telemetry Diagnosis ({rep.source_format}) ===")
    print(
        f"Kernel / Op       : {rep.kernel_name} ({rep.op_name}, archetype={rep.archetype}, core={rep.core_type})"
    )
    print(
        f"Task Duration     : {rep.task_duration_us:.2f} us | Block Dim={rep.block_dim} | "
        f"Overlap Est={rep.double_buffer_overlap_est:.0%} | Core Imbalance={rep.core_imbalance_ratio:.1%}"
    )
    print(f"Pipe Ratios       : {json.dumps(rep.pipe_ratios)}")
    print(f"Dominant Bottleneck: {rep.dominant_bottleneck} (-> {rep.microscope_bottleneck_tag})")
    for w in rep.misleading_metric_warnings:
        print(f"  [!] {w}")
    for a in rep.anomalies:
        print(f"  * Anomaly: {a}")
    print(f"Prescribed KIR Atoms     : {', '.join(rep.recommended_kir_atoms)}")
    print(f"Prescribed EGIR Mutations: {', '.join(rep.recommended_egir_mutations)}")
    return 0


def cmd_run_rsi(args: argparse.Namespace) -> int:
    session = AutoTangoRSISession(
        op_name=args.op,
        backend=args.backend,
        arch=args.arch,
        repo_root=REPO_ROOT,
        assets_dir=ASSETS_DIR,
        allowed_root=AUTOTANGO_ROOT,
    )
    result = session.run(rounds=args.rounds, msprof_input=args.msprof)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(
        f"=== AutoTango v{__version__} Autonomous RSI Session: {result['op_name']} "
        f"({result['backend']} | {result['arch_id']}) ==="
    )
    print(
        f"Session ID / Elite Genome: {result['session_id']} / {result['elite_genome_id']}"
    )
    print(
        f"Analytical Geomean Latency: {result['baseline_geomean_us']:.2f} us -> "
        f"{result['elite_geomean_us']:.2f} us (Speedup: +{result['cumulative_speedup_pct']:.2f}%)"
    )
    print("\n[Round-by-Round Inner+Outer Loop Trajectory]")
    for tr in result["traces"]:
        me = tr["mutation_edge"]
        atom_lbl = me["applied_kir_atom_id"] or me["operator_type"]
        print(
            f"  R{tr['round_idx']} [{tr['verdict']:<12}] {me['operator_type']:<24} ({atom_lbl}) -> "
            f"{tr['predicted_geomean_us']:.2f}us ({tr['speedup_vs_incumbent_pct']:+.1f}%)"
        )
        print(f"     Delta: {me['delta_summary']}")

    ltm_u = result["long_term_memory_update"]
    kir_u = result["kir_consolidation"]
    print("\n[Autonomous Memory Consolidation & Tango-KIR Crystallization]")
    print(
        f"  - Short-Term Working Prompt : {result['working_prompt_bytes']} bytes (<= 4096B)"
    )
    print(
        f"  - Long-Term Memory Added    : +{ltm_u['new_trajectories']} trajectories, "
        f"+{ltm_u['new_antipatterns']} antipatterns"
    )
    print(
        f"  - Meta-Evolution AOS Weights: {json.dumps(result['aos_operator_weights'])}"
    )
    print(
        f"  - Tango-KIR Updated Atoms   : {len(kir_u['updated_kir_atoms'])} "
        f"({', '.join(kir_u['updated_kir_atoms'][:4])})"
    )
    print(
        f"  - Tango-KIR New Crystals    : {kir_u['crystallized_kir_atoms']} "
        f"(Total KIR DB={kir_u['total_kir_atoms']} atoms)"
    )
    return 0


def cmd_brief(args: argparse.Namespace) -> int:
    builder = WorkingMemoryBriefBuilder(repo_root=REPO_ROOT, assets_dir=ASSETS_DIR)
    brief_md = builder.build_brief(op_name=args.op, backend=args.backend, arch=args.arch)
    byte_len = len(brief_md.encode("utf-8"))
    if byte_len > MAX_BRIEF_BYTES:
        raise RuntimeError(f"COMPACT_BRIEF budget exceeded: {byte_len} > {MAX_BRIEF_BYTES}")
    sys.stdout.write(brief_md)
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    gene_list = [g.strip() for g in args.genes.split(",") if g.strip()]
    ledger = EpisodicLedger(
        ledger_path=ASSETS_DIR / "episodic_ledger.jsonl",
        allowed_root=AUTOTANGO_ROOT,
    )
    episode = ledger.append_episode(
        op_name=args.op,
        backend=args.backend,
        genes=gene_list,
        verdict=args.verdict,
        delta_pct=args.delta_pct,
        arch_id=args.arch,
        std_score=args.std_score,
        hid_score=args.hid_score,
        note=args.note or "",
    )

    distiller = SemanticDistiller(
        gene_bank_path=ASSETS_DIR / "gene_bank.json",
        allowed_root=AUTOTANGO_ROOT,
    )
    _, updates = distiller.distill_episode(episode)

    ledger_rel = to_rel_posix_path(ASSETS_DIR / "episodic_ledger.jsonl", REPO_ROOT)
    bank_rel = to_rel_posix_path(ASSETS_DIR / "gene_bank.json", REPO_ROOT)
    print("[AutoTango RSI Feedback Closed-Loop]")
    print(
        f"  Episode Recorded : {episode.episode_id} | op={episode.op_name} | "
        f"backend={episode.backend} | verdict={episode.verdict} | delta={episode.delta_pct:+.2f}%"
    )
    print(f"  IR Hash / Parent : {episode.ir_hash} (parent={episode.parent_hash})")
    print(f"  Episodic Ledger  : {ledger_rel}")
    print(f"  Semantic Bank    : {bank_rel}")
    for u in updates:
        print(
            f"  * {u['gene_id']}: win_rate {u['before_win_rate']:.4f} -> {u['after_win_rate']:.4f} | "
            f"mean_gain {u['before_mean_gain_pct']:.2f}% -> {u['after_mean_gain_pct']:.2f}% "
            f"({u['wins']}/{u['trials']})"
        )
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    hw_specs = list_supported_hardware()
    bank = GeneBank.load_or_seed(ASSETS_DIR / "gene_bank.json")
    kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=ASSETS_DIR)
    ltm = LongTermMemory(ltm_path=ASSETS_DIR / "long_term_memory.json")
    ledger = EpisodicLedger(ledger_path=ASSETS_DIR / "episodic_ledger.jsonl")
    episodes = ledger.load_all()

    selector = CausalBayesianGeneSelector(bank)
    ranked = selector.rank_genes(
        hw=hw_specs[0],
        active_bottlenecks=list(BOTTLENECK_TYPES),
        archetype="any",
        mode="ucb",
    )

    print(f"=== AutoTango Operator Generation & RSI Foundation Stats (v{__version__}) ===")
    print("[Supported Ascend NPU Targets]")
    for h in hw_specs:
        print(
            f"  - {h.arch_id:<6} ({h.bishengir_target:<18}): {h.aic_cores} AIC / {h.aiv_cores} AIV | "
            f"UB={h.ub_size_kb}KB | L1={h.l1_size_kb}KB | L2={h.l2_size_mb}MB | "
            f"1-wave floor={h.single_wave_launch_floor_us}us | TLA={h.supports_tla_regbase}"
        )

    canonical_backends = ["tilelang", "triton", "ascend_npu_ir"]
    active_adapters = [b for b in canonical_backends if b in ADAPTER_REGISTRY]
    print(f"\n[Projection Backends ({len(active_adapters)}/3 Ready)]")
    print("  - tilelang      : Pure-SIMD TileLang 0.1.15 (`@T.prim_func`, `T.SimdVF`, `T.MixedKernel`)")
    print("  - triton        : Triton-Ascend (`@triton.jit`, 32B block_ptr, multibuffer autotune)")
    print("  - ascend_npu_ir : BiShengIR (`hfusion` + `hivm` MLIR + Schedule x Pass Co-Evolution)")

    print(
        f"\n[Tango-KIR Unified Knowledge Base] total={len(kir_kb)} atoms | "
        f"breakdown={json.dumps(kir_kb.counts_by_provenance())}"
    )
    maturity_hist = {lvl: 0 for lvl in MATURITY_LEVELS}
    for atom in kir_kb.all_atoms():
        lvl = evaluate_atom_maturity(
            trials=atom.posterior.trials,
            wins=atom.posterior.wins,
            distinct_ops=max(1, len(atom.posterior.evidence_ops)),
            verified_npu=True,
            source_family=str(atom.provenance.get("source_family", "")),
        )
        maturity_hist[lvl] = maturity_hist.get(lvl, 0) + 1
    lessons_led = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
    friction_led = FrictionLedger(ledger_path=ASSETS_DIR / "friction_ledger.json", allowed_root=AUTOTANGO_ROOT)
    print(f"[Tango-KIR L0-L4 Maturity Ladder] {json.dumps(maturity_hist)}")
    print(
        f"[Governance & Swarm Harness] LL-XXX Lessons={len(lessons_led.lessons)} | "
        f"Friction Ledger={json.dumps(friction_led.summary_counts())}"
    )
    print(
        f"[Autonomous RSI Memory] Episodic={len(episodes)} | "
        f"LTM Trajectories={len(ltm.trajectories)} | LTM AntiPatterns={len(ltm.antipatterns)}"
    )
    print(
        f"[Seed/Posterior GeneBank] total={len(bank)} "
        f"({len(bank.optimization_genes())} ExperienceGenes + {len(bank.guard_genes())} GuardGenes)"
    )
    print("  Top-6 Optimization Genes by Global Causal Bayesian UCB:")
    for idx, (ucb, g) in enumerate(ranked[:6], start=1):
        print(
            f"    {idx}. {g.gene_id:<48} UCB={ucb:.3f} | win={g.posterior_win_rate:>5.1%} "
            f"({g.wins}/{g.trials}) | gain=+{g.mean_gain_pct:>4.1f}% | ops_hit={len(g.mined_op_hits)}"
        )

    assets_path = ASSETS_DIR / "rsi_60ops_assets.json"
    if assets_path.is_file():
        assets = json.loads(assets_path.read_text(encoding="utf-8"))
        s = assets["summary"]
        archive = MAPElitesArchive()
        for op_name, op_data in assets.get("operators", {}).items():
            archive.update(
                EliteCell(
                    regime="Mid_L2_Resident",
                    bottleneck=op_data["dominant_bottleneck"],
                    ir_hash=op_name[:12],
                    fitness_score=float(op_data["current_std_score"]),
                    genes=list(op_data["triggered_genes"][:2]),
                    backend="tilelang",
                    op_name=op_name,
                )
            )
        print("\n[60-Operator Battle-Tested RSI Asset Summary]")
        print(
            f"  - Mined Operators       : {s['total_operators']} ops ({s['total_cases_analyzed']} cases) | "
            f"TL-only={s['tl_only_verified_ops']}/{s['total_operators']} | "
            f"Verdicts={s['latest_verdict_distribution']}"
        )
        print(
            f"  - Aggregate Std / Top1  : {s['aggregate_current_std_score']:.2f} / "
            f"{s['aggregate_clowder_rsi_top1_std']:.2f} (gap +{s['aggregate_std_gap']:.2f}, "
            f"est. recoverable +{s['estimated_recoverable_std_points']:.2f})"
        )
        print(
            f"  - Aggregate Hid / Top1  : {s['aggregate_current_hid_score']:.2f} / "
            f"{s['aggregate_clowder_rsi_top1_hid']:.2f} (gap +{s['aggregate_hid_gap']:.2f})"
        )
        print(
            f"  - Case Bottleneck Dist  : "
            f"{json.dumps(s['global_case_bottleneck_histogram'], ensure_ascii=False)}"
        )
    return 0


def cmd_fresh_review(args: argparse.Namespace) -> int:
    reviewer = FreshContextReviewer()
    report = reviewer.review_file(Path(args.file))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        sc = report["severity_counts"]
        print(
            f"[AutoTango v{__version__} Fresh-Context Pre-Review] file={report['file']} | "
            f"findings={report['finding_count']} (CRITICAL={sc['CRITICAL']}, HIGH={sc['HIGH']}, MEDIUM={sc['MEDIUM']})"
        )
        for f in report["findings"]:
            print(f"  - [{f['severity']}] {f['rule_id']} (L{f['line']}): {f['message']}")
            print(f"    Fix: {f['remediation']}")
    return 2 if report["has_blocking_findings"] else 0


def cmd_lessons(args: argparse.Namespace) -> int:
    ledger = LessonsLedger(ledger_path=ASSETS_DIR / "lessons_learned.json", allowed_root=AUTOTANGO_ROOT)
    items = (
        ledger.query_for_archetype(args.archetype, limit=args.limit)
        if args.archetype
        else ledger.lessons[: args.limit]
    )
    if args.json:
        print(json.dumps([l.to_dict() for l in items], indent=2, ensure_ascii=False))
        return 0
    print(f"[AutoTango v{__version__} LL-XXX Lessons Ledger] showing {len(items)}/{len(ledger.lessons)}")
    for l in items:
        print(f"  - {l.lesson_id} [{l.status}] {l.title}")
        print(f"    Guard : {l.executable_guard}")
    return 0


def cmd_friction(args: argparse.Namespace) -> int:
    ledger = FrictionLedger(ledger_path=ASSETS_DIR / "friction_ledger.json", allowed_root=AUTOTANGO_ROOT)
    if args.record:
        rec = ledger.record(
            friction_key=args.record,
            summary=args.summary or args.record,
            op_name=args.op or "",
            guardrail_proposal=args.guardrail or "",
        )
        print(json.dumps(rec.to_dict(), indent=2, ensure_ascii=False))
        return 0
    payload = {
        "counts": ledger.summary_counts(),
        "pending_promotions": [r.to_dict() for r in ledger.pending_promotions()],
        "frictions": [r.to_dict() for r in ledger.records.values()],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"[AutoTango v{__version__} Code-as-Harness Friction Ledger] {json.dumps(payload['counts'])}")
    for r in ledger.records.values():
        print(f"  - {r.friction_key:<36} [{r.status:<18}] x{r.occurrences} :: {r.summary[:90]}")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    if args.snapshot:
        snap = build_unified_v3_snapshot(
            repo_root=REPO_ROOT,
            assets_dir=ASSETS_DIR,
            allowed_root=AUTOTANGO_ROOT,
        )
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        return 0
    return launch_studio_server(host=args.host, port=args.port)


def cmd_big_jump_diag(args: argparse.Namespace) -> int:
    import os
    from autotango.eval.big_jump_diag import build_big_jump_prescription

    op = args.op
    root = Path(os.getcwd())
    zip_path = Path(args.zip) if getattr(args, "zip", "") else (root / "official" / "zips" / f"{op}_tl_candidate.zip")
    op_dir = root / "ops" / op
    arch = infer_operator_archetype(op)

    ostd = float(getattr(args, "std", 0.0) or 0.0)
    ohid = float(getattr(args, "hid", 0.0) or 0.0)
    tstd = float(getattr(args, "top1_std", 0.0) or 0.0)
    thid = float(getattr(args, "top1_hid", 0.0) or 0.0)

    # Auto-enrich from local Studio telemetry when scores are omitted
    if ostd == 0.0 and tstd == 0.0:
        try:
            import urllib.request
            with urllib.request.urlopen("http://127.0.0.1:8765/api/autotango/studio", timeout=2.5) as resp:
                snap = json.loads(resp.read().decode("utf-8", errors="ignore"))
            for c in snap.get("operator_curves") or []:
                if c.get("op_name") == op:
                    ostd = float(c.get("official_std") or 0.0)
                    ohid = float(c.get("official_hidden") or 0.0)
                    tstd = float(c.get("top1_std") or 0.0)
                    thid = float(c.get("top1_hidden") or 0.0)
                    arch = str(c.get("archetype") or arch)
                    break
        except Exception:
            pass

    presc = build_big_jump_prescription(
        op_name=op,
        archetype=arch,
        zip_path=zip_path,
        op_dir=op_dir,
        official_std=ostd,
        official_hidden=ohid,
        top1_std=tstd,
        top1_hidden=thid,
        force_mode=getattr(args, "mode", None) or None,
    )
    md = presc.to_markdown()
    if getattr(args, "write", False):
        op_dir.mkdir(parents=True, exist_ok=True)
        (op_dir / "BIG_JUMP_DIAG.md").write_text(md, encoding="utf-8")
    if getattr(args, "json", False):
        out = {
            "op_name": presc.op_name,
            "mode": presc.mode,
            "std_gap": presc.std_gap,
            "hid_gap": presc.hid_gap,
            "hidden_cliff": presc.hidden_cliff,
            "target_jump_pts": presc.target_jump_pts,
            "max_ssh_budget": presc.max_ssh_budget,
            "total_lines": presc.audit.total_lines,
            "prim_func_count": presc.audit.prim_func_count,
            "uses_pipeline": presc.audit.uses_pipeline,
            "uses_gemm": presc.audit.uses_gemm,
            "uses_simdvf": presc.audit.uses_simdvf,
            "has_torch_npu_fallback": presc.audit.has_torch_npu_fallback,
            "bottlenecks": presc.bottlenecks,
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(md)
    return 0


def cmd_docs_serve(args: argparse.Namespace) -> int:
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    docs_dir = Path(args.dir).resolve() if getattr(args, "dir", "") else (REPO_ROOT / "docs").resolve()
    if not docs_dir.is_dir():
        print(f"[AutoTango Docs] docs directory not found: {docs_dir}", file=sys.stderr)
        return 2
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[AutoTango v{__version__} Docs Portal] Serving {docs_dir} at {url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[AutoTango Docs] Stopped.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autotango",
        description="AutoTango v3.0: Unified 3-Layer Ascend NPU Operator RSI & Multi-Agent Swarm Platform",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_mine = sub.add_parser("mine", help="Mine 60-operator RSI assets & initialize Bayesian gene bank")
    p_mine.set_defaults(func=cmd_mine)

    p_ing = sub.add_parser(
        "ingest-cannbot",
        help="Compile CANNbot-knowledge & Ascend skills into sanitized Tango-KIR atoms",
    )
    p_ing.add_argument("--limit", type=int, default=110, help="Max high-value documents to compile")
    p_ing.set_defaults(func=cmd_ingest_cannbot)

    p_eco = sub.add_parser(
        "ingest-ecosystem",
        help="Compile 16 Ascend open-source operator libraries & 950DT hardware notes into Tango-KIR",
    )
    p_eco.set_defaults(func=cmd_ingest_ecosystem)

    p_hist = sub.add_parser(
        "ingest-history",
        help="Compile historical Ascend FlashAttention designs & kernel code into Tango-KIR atoms",
    )
    p_hist.set_defaults(func=cmd_ingest_history)

    p_fkb = sub.add_parser(
        "ingest-field-kb",
        help="Compile field-proven Ascend 950DT / TileLang 0.1.15 / Triton-Ascend rules into Tango-KIR atoms",
    )
    p_fkb.set_defaults(func=cmd_ingest_field_kb)

    p_wh = sub.add_parser(
        "worker-hint",
        help="Emit <=1200B ultra-compact 4-line RSI + Ecosystem prescription for worker_supervisor",
    )
    p_wh.add_argument("--op", required=True, help="Target operator name")
    p_wh.add_argument("--backend", default="tilelang", choices=["tilelang", "triton", "ascend_npu_ir"])
    p_wh.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_wh.set_defaults(func=cmd_worker_hint)

    p_wf = sub.add_parser(
        "worker-feedback",
        help="Parse read-only ops/<Op>/RESULT.md & auto-consolidate into LTM + Tango-KIR",
    )
    p_wf.add_argument("--op", required=True, help="Operator name")
    p_wf.add_argument("--result-file", required=True, help="Path to worker RESULT.md (read-only)")
    p_wf.add_argument("--backend", default="tilelang", choices=["tilelang", "triton", "ascend_npu_ir"])
    p_wf.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_wf.set_defaults(func=cmd_worker_feedback)

    p_qkir = sub.add_parser("query-kir", help="Query unified Tango-KIR knowledge atoms via Tango-HGR or legacy UCB")
    p_qkir.add_argument("--op", required=True, help="Operator name (e.g. FlashAttentionScoreGradEnhance)")
    p_qkir.add_argument("--bottleneck", default=None, help="Optional explicit bottleneck filter")
    p_qkir.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_qkir.add_argument("--top-k", type=int, default=6)
    p_qkir.add_argument("--mode", default="hgr", choices=["hgr", "ucb"], help="Retrieval engine (default: hgr)")
    p_qkir.add_argument("--error", default="", help="Optional runtime error signal (e.g. EE1017, MARE, NaN)")
    p_qkir.add_argument("--json", action="store_true")
    p_qkir.set_defaults(func=cmd_query_kir)

    p_bret = sub.add_parser("bench-retrieval", help="Benchmark Tango-HGR vs legacy UCB retrieval precision & diversity")
    p_bret.add_argument("--json", action="store_true")
    p_bret.set_defaults(func=cmd_bench_retrieval)

    p_diag = sub.add_parser("diagnose", help="Run 20-case MsprofCausalMicroscope bottleneck attribution")
    p_diag.add_argument("--op", required=True, help="Target operator name")
    p_diag.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_diag.add_argument("--json", action="store_true")
    p_diag.set_defaults(func=cmd_diagnose)

    p_plan = sub.add_parser("plan", help="Synthesize CanonicalScheduleIR / EGIR + target DSL/IR projection")
    p_plan.add_argument("--op", required=True)
    p_plan.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_plan.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_plan.add_argument("--mode", default="ucb", choices=["ucb", "thompson"])
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=cmd_plan)

    p_pre = sub.add_parser(
        "precheck",
        help="Run pre-board static compile/UB check, low-p S3 accuracy sim & Analytical CostModel",
    )
    p_pre.add_argument("--op", required=True)
    p_pre.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_pre.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_pre.add_argument("--file", default="", help="Optional candidate .py path for fast (<0.1s) local pre-board static gate before NPU upload")
    p_pre.add_argument("--json", action="store_true")
    p_pre.set_defaults(func=cmd_precheck)

    p_msp = sub.add_parser(
        "parse-msprof",
        help="Parse raw msprof op 8-CSV dir / kernel_details.csv / JSON -> KIR & EGIR prescriptions",
    )
    p_msp.add_argument("--input", required=True, help="Path to msprof CSV, 8-CSV dir, or JSON")
    p_msp.add_argument("--op", default="UnknownOp", help="Operator name")
    p_msp.add_argument("--kernel", default=None, help="Optional expected kernel name filter")
    p_msp.add_argument("--json", action="store_true")
    p_msp.set_defaults(func=cmd_parse_msprof)

    p_rsi = sub.add_parser(
        "run-rsi",
        help="Run autonomous multi-round RSI session (STM -> LTM -> Tango-KIR crystallization)",
    )
    p_rsi.add_argument("--op", required=True, help="Operator name")
    p_rsi.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_rsi.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_rsi.add_argument("--rounds", type=int, default=3, help="Number of evolutionary RSI rounds")
    p_rsi.add_argument("--msprof", default=None, help="Optional initial msprof CSV/dir/JSON input")
    p_rsi.add_argument("--json", action="store_true")
    p_rsi.set_defaults(func=cmd_run_rsi)

    p_brief = sub.add_parser("brief", help="Emit <=4096-byte high-signal COMPACT_BRIEF")
    p_brief.add_argument("--op", required=True)
    p_brief.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_brief.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_brief.set_defaults(func=cmd_brief)

    p_fb = sub.add_parser("feedback", help="Record RSI trial outcome & update Bayesian gene bank")
    p_fb.add_argument("--op", required=True)
    p_fb.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_fb.add_argument("--genes", required=True, help="Comma-separated gene IDs")
    p_fb.add_argument(
        "--verdict",
        required=True,
        choices=["KEEP", "DROP", "HIDDEN_FAIL", "COMPILE_FAIL"],
    )
    p_fb.add_argument("--delta-pct", type=float, required=True)
    p_fb.add_argument("--std-score", type=float, default=None)
    p_fb.add_argument("--hid-score", type=float, default=None)
    p_fb.add_argument("--note", type=str, default="")
    p_fb.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_fb.set_defaults(func=cmd_feedback)

    p_stats = sub.add_parser("stats", help="Display AutoTango v3.0 foundation, KIR L0-L4 & Swarm statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_fr = sub.add_parser(
        "fresh-review",
        help="Run stateless Fresh-Context Hidden red-flag Finding Generator on a candidate .py file",
    )
    p_fr.add_argument("--file", required=True, help="Path to candidate .py file")
    p_fr.add_argument("--json", action="store_true")
    p_fr.set_defaults(func=cmd_fresh_review)

    p_ll = sub.add_parser("lessons", help="Inspect 7-slot LL-XXX failure lessons ledger")
    p_ll.add_argument("--archetype", default="", help="Optional operator archetype filter")
    p_ll.add_argument("--limit", type=int, default=20)
    p_ll.add_argument("--json", action="store_true")
    p_ll.set_defaults(func=cmd_lessons)

    p_fric = sub.add_parser("friction", help="Inspect or record Code-as-Harness operational frictions")
    p_fric.add_argument("--record", default="", help="Optional friction_key to increment/record")
    p_fric.add_argument("--summary", default="", help="Friction summary when using --record")
    p_fric.add_argument("--op", default="", help="Optional affected operator name")
    p_fric.add_argument("--guardrail", default="", help="Optional guardrail proposal")
    p_fric.add_argument("--json", action="store_true")
    p_fric.set_defaults(func=cmd_friction)

    p_st = sub.add_parser("studio", help="Launch AutoTango v3.0 Studio cockpit or dump unified JSON telemetry")
    p_st.add_argument("--snapshot", action="store_true", help="Print unified v3.0 JSON snapshot and exit")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    p_st.set_defaults(func=cmd_studio)

    p_docs = sub.add_parser("docs-serve", help="Serve the interactive AutoTango v5.0 textbook docs website locally")
    p_docs.add_argument("--host", default="127.0.0.1")
    p_docs.add_argument("--port", type=int, default=8080)
    p_docs.add_argument("--dir", default="", help="Optional custom docs directory (default: <repo>/docs)")
    p_docs.set_defaults(func=cmd_docs_serve)

    p_bj = sub.add_parser(
        "big-jump-diag",
        help="Run Roofline + Bloat Audit + Synthetic-Hidden Big-Jump prescription for an operator",
    )
    p_bj.add_argument("--op", required=True, help="Operator name")
    p_bj.add_argument("--zip", default="", help="Optional candidate zip path")
    p_bj.add_argument("--mode", default="", choices=["", "CLEAN_SLATE_REWRITE", "HIDDEN_CLIFF_REPAIR", "BIG_JUMP_PARADIGM"])
    p_bj.add_argument("--std", type=float, default=0.0)
    p_bj.add_argument("--hid", type=float, default=0.0)
    p_bj.add_argument("--top1-std", type=float, default=0.0)
    p_bj.add_argument("--top1-hid", type=float, default=0.0)
    p_bj.add_argument("--write", action="store_true", help="Write prescription to ops/<op>/BIG_JUMP_DIAG.md")
    p_bj.add_argument("--json", action="store_true")
    p_bj.set_defaults(func=cmd_big_jump_diag)

    from autotango.training.commands import register_training_commands
    register_training_commands(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
