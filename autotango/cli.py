"""Unified Command-Line Interface for AutoTango Operator Generation & RSI Foundation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, __version__, to_rel_posix_path
from autotango.evolution.coevolution import BiShengIRCoEvolutionEngine
from autotango.evolution.ir import build_canonical_schedule_ir
from autotango.evolution.selector import CausalBayesianGeneSelector, EliteCell, MAPElitesArchive
from autotango.kb.adapters import ADAPTER_REGISTRY, get_backend_adapter
from autotango.kb.genes import GeneBank
from autotango.kb.hardware import get_hardware_spec, list_supported_hardware
from autotango.memory.episodic import EpisodicLedger
from autotango.memory.semantic import RSIAssetMiner, SemanticDistiller
from autotango.memory.working import MAX_BRIEF_BYTES, WorkingMemoryBriefBuilder
from autotango.verification.contract import parse_operator_contract
from autotango.verification.microscope import BOTTLENECK_TYPES, MsprofCausalMicroscope


def cmd_mine(args: argparse.Namespace) -> int:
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
    print(f"  RSI Gene Bank Size      : {len(gene_bank)} ({len(gene_bank.optimization_genes())} opt + {len(gene_bank.guard_genes())} guard)")
    print(f"  Saved Sanitized Assets  : {assets_rel}")
    print(f"  Saved Posterior Bank    : {bank_rel}")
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
    """Programmatic entry for `plan`: produces Schedule IR + selected genes + projected DSL/IR."""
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
    print(f"Canonical Schedule IR Hash: {ir_d['ir_hash']} (parent={ir_d['parent_hash']})")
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
    print(f"[AutoTango RSI Feedback Closed-Loop]")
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
        f"\n[RSI Gene Bank] total={len(bank)} "
        f"({len(bank.optimization_genes())} ExperienceGenes + {len(bank.guard_genes())} GuardGenes) | "
        f"Episodic Ledger Records={len(episodes)}"
    )
    print("  Top-8 Optimization Genes by Global Causal Bayesian UCB:")
    for idx, (ucb, g) in enumerate(ranked[:8], start=1):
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
        print(f"\n[60-Operator Battle-Tested RSI Asset Summary]")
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
        print(f"  - Archetype Breakdown   : {json.dumps(s['archetype_distribution'], ensure_ascii=False)}")
        print(
            f"  - Case Bottleneck Dist  : "
            f"{json.dumps(s['global_case_bottleneck_histogram'], ensure_ascii=False)}"
        )
    else:
        print("\n[60-Operator RSI Assets] Not mined yet. Run `python3 -m autotango mine`.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autotango",
        description="AutoTango: Language-Agnostic Ascend NPU Operator Generation & RSI Foundation",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_mine = sub.add_parser("mine", help="Mine 60-operator RSI assets & initialize Bayesian gene bank")
    p_mine.set_defaults(func=cmd_mine)

    p_diag = sub.add_parser("diagnose", help="Run 20-case MsprofCausalMicroscope bottleneck attribution")
    p_diag.add_argument("--op", required=True, help="Target operator name (e.g. MoeReRouting)")
    p_diag.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_diag.add_argument("--json", action="store_true", help="Emit JSON diagnosis packet")
    p_diag.set_defaults(func=cmd_diagnose)

    p_plan = sub.add_parser("plan", help="Synthesize CanonicalScheduleIR + target DSL/IR projection")
    p_plan.add_argument("--op", required=True, help="Target operator name")
    p_plan.add_argument(
        "--backend",
        required=True,
        choices=["tilelang", "triton", "ascend_npu_ir"],
        help="Target DSL / compiler IR projection backend",
    )
    p_plan.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_plan.add_argument("--mode", default="ucb", choices=["ucb", "thompson"])
    p_plan.add_argument("--json", action="store_true", help="Emit full plan bundle as JSON")
    p_plan.set_defaults(func=cmd_plan)

    p_brief = sub.add_parser("brief", help="Emit <=4096-byte high-signal COMPACT_BRIEF")
    p_brief.add_argument("--op", required=True, help="Target operator name")
    p_brief.add_argument(
        "--backend",
        required=True,
        choices=["tilelang", "triton", "ascend_npu_ir"],
    )
    p_brief.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_brief.set_defaults(func=cmd_brief)

    p_fb = sub.add_parser("feedback", help="Record RSI trial outcome & update Bayesian gene bank")
    p_fb.add_argument("--op", required=True, help="Operator name")
    p_fb.add_argument("--backend", required=True, choices=["tilelang", "triton", "ascend_npu_ir"])
    p_fb.add_argument("--genes", required=True, help="Comma-separated gene IDs")
    p_fb.add_argument(
        "--verdict",
        required=True,
        choices=["KEEP", "DROP", "HIDDEN_FAIL", "COMPILE_FAIL"],
    )
    p_fb.add_argument("--delta-pct", type=float, required=True, help="Measured speedup/score delta %")
    p_fb.add_argument("--std-score", type=float, default=None)
    p_fb.add_argument("--hid-score", type=float, default=None)
    p_fb.add_argument("--note", type=str, default="")
    p_fb.add_argument("--arch", default="950DT", choices=["950DT", "910B2"])
    p_fb.set_defaults(func=cmd_feedback)

    p_stats = sub.add_parser("stats", help="Display AutoTango foundation & 60-op RSI statistics")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
