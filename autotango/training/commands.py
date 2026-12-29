"""Training commands. Import compute services only when a training command runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from autotango import ASSETS_DIR
from .contracts import LAYERS, Query, encode, identifier
from .ports import Budget
from .storage import TrainingStore, safe_payload


def _emit(data):
    print(json.dumps(safe_payload(data), ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


def _execute(args):
    try:
        return args.action(args)
    except (ValueError, KeyError, PermissionError, TypeError, OverflowError):
        _emit({"error": "INVALID_INPUT"})
        return 2
    except (LookupError, FileNotFoundError, NotImplementedError):
        _emit({"error": "EVIDENCE_OR_CAPABILITY_UNAVAILABLE"})
        return 4
    except Exception:
        _emit({"error": "INTERNAL_ERROR"})
        return 5


def _session(args):
    from .session import TrainingSession
    return TrainingSession(TrainingStore(args.store), backend=getattr(args, "backend", "python"),
                           enable_v15=getattr(args, "enable_v15", False))


def _prepare(args):
    session = _session(args)
    candidate, ctx = session.prepare(args.profile, args.topology, args.seed)
    return session, candidate, ctx


def cmd_train_ingest(args):
    from .session import ingest
    return _emit(ingest(TrainingStore(args.store), args.refs))


def cmd_train_query(args):
    session, candidate, ctx = _prepare(args)
    query = Query(candidate.fsir.framework, ctx.profile.id, args.layer,
                  tuple(map(identifier, args.term)), tuple(map(identifier, args.signal)), (), args.top_k)
    return _emit(session.services.retrieve(query, ctx))


def cmd_train_sim(args):
    session, candidate, ctx = _prepare(args)
    result = session.services.validate(candidate, ctx)
    events = ()
    if result.verdict == "pass":
        sim = session.services.simulate(candidate, ctx)
        result, events = sim.result, sim.events
    _emit({"profile": args.profile, "topology": args.topology, "result": encode(result),
           "events": len(events), "timeline": events if args.trace else events[:10]})
    return {"pass": 0, "reject": 3}.get(result.verdict, 4)


def cmd_train_evolve(args):
    from dataclasses import replace
    from .session import summary
    session, candidate, ctx = _prepare(args)
    ctx = replace(ctx, run_id=identifier(args.run_id))
    budget = Budget(args.generations, args.proposals, args.replays, args.patience)
    manifest = session.run(candidate, ctx, budget)
    return _emit(summary(session.store, manifest))


def _manifest(store, args):
    m = store.read(args.run_id)
    if not m:
        raise LookupError("missing run")
    return m


def cmd_train_export_patch(args):
    from .exports import export
    store = TrainingStore(args.store)
    return _emit(export(store, _manifest(store, args), args.target))


def cmd_train_status(args):
    from .session import summary
    store = TrainingStore(args.store)
    return _emit(summary(store, _manifest(store, args)))


def cmd_train_calibrate(args):
    from .evidence import registered
    session = _session(args)
    receipt, _ = registered(session.store, identifier(args.receipt_id))
    result = session.import_receipt(receipt)
    _emit(result)
    return 0 if result.verdict == "pass" else 3


def cmd_train_v15_profile(args):
    from .virtual_runtime.comparison import compare
    report = compare(TrainingStore(args.store), args.framework, args.task, args.export_trace, args.seed, args.arch)
    _emit(report)
    return 0 if report["baseline"].passed and report["candidate"].passed else 3


def _upstream_card(framework, result):
    if (result["framework"] != framework or result["level"] != "V1.5"
            or result["verified_npu"] is not False or result["V2"] != 0):
        raise ValueError("invalid evidence for upstream snapshot")
    card = {key: result[key] for key in (
        "framework", "level", "verified_npu", "V2", "passed", "arch", "generations_completed",
        "workload", "winner_patches", "speedup", "memory_reduction_bytes")}
    for arm in ("baseline", "best"):
        trial = result[arm]
        profile = trial["profile"]
        card[arm] = {k: profile[k] for k in (
            "step_time_ms", "op_count", "comm_count", "exposed_comm_ms", "comm_overlap_ratio",
            "fused_hits", "memory")}
        card[arm]["hot_ops"] = profile["bottlenecks"]["hot_ops"][:5]
        card[arm]["tiny_passed"] = trial["tiny_gate"]["passed"]
    card["full_depth_passed"] = result["full_depth_smoke"].get("passed")
    return card


def cmd_train_pretrain_rsi(args):
    from .virtual_runtime.pretrain_suite import FROZEN, TASKS, run_pretrain_rsi
    return _emit(run_pretrain_rsi(args.tasks or TASKS, results=args.results or FROZEN, out_dir=args.out_dir))


def cmd_train_serving_rsi(args):
    from dataclasses import asdict
    import math
    from autotango.serving import check_guardrails, evolve_serving, simulate_serving
    tasks = tuple(args.tasks) if args.tasks else tuple(f"S{i:02d}" for i in range(1, 14))
    rows = {}
    scores = []
    for code in tasks:
        base = simulate_serving(code, capacity_gib=args.capacity_gib)
        frontier = evolve_serving(
            code,
            generations=args.generations,
            width=args.width,
            capacity_gib=args.capacity_gib,
        )
        best = frontier[0] if frontier else base
        rep = check_guardrails(base.spec, base, best)
        scores.append(rep.score)
        rows[code] = {
            "framework": base.spec.framework,
            "model": base.spec.model,
            "npus": base.spec.npus,
            "score": round(rep.score, 4),
            "guardrails_passed": rep.passed,
            "violations": list(rep.violations),
            "min_ratio": round(min(rep.ratios.values()), 4) if rep.ratios else 0.0,
            "peak_hbm_gib": round(best.peak_hbm_gib, 2),
            "frontier_size": len(frontier),
            "winner_plan": asdict(best.plan),
        }
    gm = math.exp(sum(math.log(max(1e-9, s)) for s in scores) / len(scores)) if scores else 0.0
    return _emit({
        "level": "V1",
        "verified_npu": False,
        "arch": "Ascend910B2",
        "geomean_score": round(gm, 4),
        "tasks": rows,
    })


def cmd_train_rl_rsi(args):
    from dataclasses import asdict
    import math
    from autotango.rl import check_equivalence, evolve_rl, simulate_rl
    tasks = tuple(args.tasks) if args.tasks else ("R01", "R02", "R03", "R04", "R05")
    rows = {}
    ratios = []
    for code in tasks:
        base = simulate_rl(code, capacity_gib=args.capacity_gib)
        frontier = evolve_rl(
            code,
            generations=args.generations,
            width=args.width,
            capacity_gib=args.capacity_gib,
        )
        best = frontier[0] if frontier else base
        eq = check_equivalence(best)
        ratio = best.pooled_response_tok_s / max(1e-9, base.pooled_response_tok_s)
        ratios.append(ratio)
        rows[code] = {
            "framework": base.spec.framework,
            "algorithm": base.spec.algorithm,
            "model": base.spec.model,
            "npus": base.spec.npus,
            "baseline_tok_s": round(base.pooled_response_tok_s, 2),
            "best_tok_s": round(best.pooled_response_tok_s, 2),
            "speedup": round(ratio, 4),
            "weight_refit_ms": round(best.weight_refit_ms, 2),
            "straggler_ms": round(best.straggler_ms, 2),
            "peak_hbm_gib": round(best.peak_hbm_gib, 2),
            "equivalence_passed": eq.passed,
            "violations": list(eq.violations),
            "frontier_size": len(frontier),
            "winner_plan": asdict(best.plan),
        }
    gm = math.exp(sum(math.log(max(1e-9, r)) for r in ratios) / len(ratios)) if ratios else 0.0
    return _emit({
        "level": "V1",
        "verified_npu": False,
        "arch": "Ascend910B2",
        "geomean_speedup": round(gm, 4),
        "tasks": rows,
    })


def cmd_train_upstream_rsi(args):
    from .contracts import canonical
    from .virtual_runtime.upstream_rsi_loop import run_rsi
    store = TrainingStore(args.store)
    frameworks = ("mindspeed-llm", "torchtitan-npu") if args.framework == "both" else (args.framework,)
    results = {}
    for name in frameworks:
        record = run_rsi(name, args.out_dir, generations=args.generations, layers=args.layers,
                         seq_len=args.seq_len, world_size=args.world_size, full_depth=not args.slice_only)
        if record.get("skipped") or record.get("status") == "skipped":
            results[name] = {"status": "skipped", "reason": "upstream unavailable"}
            continue
        card = _upstream_card(name, record)
        store.write(("virtual", "upstream", name), canonical(store.put(card)))
        results[name] = card
    _emit({"level": "V1.5", "V2": 0, "frameworks": results})
    return 3 if any(row.get("passed") is False for row in results.values()) else 0


def cmd_train_shadow_bench(args):
    from .ascend_infra_bench import AscendInfraBenchRunner
    runner = AscendInfraBenchRunner(TrainingStore(args.store), enable_v15=args.enable_v15)
    if args.seed < 0:
        raise ValueError("negative seed")
    if args.receipt_id:
        return _emit(runner.import_real_bench_receipt(identifier(args.receipt_id)))
    if args.summary:
        return _emit(runner.summary())
    return _emit(runner.run(stage=args.stage, seed=args.seed))


def cmd_train_benchmark(args):
    from .benchmark import TASKS, BenchmarkSuite
    if args.list:
        return _emit(TASKS)
    from .session import benchmark
    store = TrainingStore(args.store)
    rows = []
    for run in args.runs or [None]:
        m = store.read(run)
        if not m:
            raise LookupError("missing run")
        rows.extend(benchmark(store, m, args.domain))
    _emit({"scores": rows, "summary": BenchmarkSuite.summarize(rows)})
    return 3 if any(r.verdict == "reject" for r in rows) else 0


def _positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("positive integer required")
    return n


def register_training_commands(sub: argparse._SubParsersAction) -> None:
    def command(name, action, help_text):
        p = sub.add_parser("train-" + name, help=help_text)
        p.set_defaults(func=_execute, action=action)
        p.add_argument("--store", type=Path, default=ASSETS_DIR / "training",
                       help="Local run store. Bundled offline seeds remain read-only.")
        return p

    def common(p):
        p.add_argument("--profile", default="ms_v3_moe")
        p.add_argument("--topology", default="a5_64")
        p.add_argument("--seed", type=int, default=17)

    p = command("ingest", cmd_train_ingest, "Index local framework sources or offline seeds")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--refs", type=Path)
    mode.add_argument("--offline", action="store_true")
    p = command("query", cmd_train_query, "Search full-stack knowledge and guards")
    common(p)
    p.add_argument("--layer", choices=LAYERS)
    p.add_argument("--term", action="append", default=[])
    p.add_argument("--signal", action="append", default=[])
    p.add_argument("--top-k", type=_positive, default=5)
    for name, action, help_text in (("sim", cmd_train_sim, "Replay a training update"),
                                    ("evolve", cmd_train_evolve, "Run Pareto MAP-Elites")):
        p = command(name, action, help_text)
        common(p)
        p.add_argument("--backend", choices=("python", "auto", "hccl-vm"), default="python")
        if name == "sim":
            p.add_argument("--trace", action="store_true")
        else:
            p.add_argument("--run-id", required=True)
            p.add_argument("--enable-v15", action="store_true", help="Verify V1 leaders in PyTorch")
            for key, value in (("generations", 5), ("proposals", 16), ("replays", 8), ("patience", 5)):
                p.add_argument("--" + key, type=_positive, default=value)
    p = command("status", cmd_train_status, "Show committed generation and prediction")
    p.add_argument("--run-id")
    p = command("export-patch", cmd_train_export_patch, "Export read-back checked recipes")
    p.add_argument("--run-id", required=True)
    p.add_argument("--select", choices=("fastest-feasible",), default="fastest-feasible")
    p.add_argument("--target", choices=("mindspeed", "torchtitan_npu"), required=True)
    p = command("calibrate", cmd_train_calibrate, "Import a registered hardware-reference receipt")
    p.add_argument("--receipt-id", required=True)
    p = command("v15-profile", cmd_train_v15_profile, "Compare PyTorch intercepts and modeled Ascend times")
    p.add_argument("--framework", choices=("mindspeed", "torchtitan-npu"), required=True)
    p.add_argument("--task", choices=("T01", "T02", "T03", "fsdp2"), required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--arch", choices=("Ascend910B2", "Ascend950DT_9582"), default="Ascend910B2")
    p.add_argument("--export-trace", type=Path, help="Candidate trace path. Control uses .baseline suffix.")
    p = sub.add_parser("train-pretrain-rsi", help="Audit or rerun the six V1.5 pre-training tasks",
                       description="Audit saved V1.5 results by default. Use --out-dir to run fresh searches.")
    p.set_defaults(func=_execute, action=cmd_train_pretrain_rsi)
    p.add_argument("--task", dest="tasks", action="append", choices=("T01", "T02", "T03", "T04", "T05", "T06"),
                   help="Repeat for a subset. Defaults to all six tasks.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path, help="Read-only directory containing T01..T06")
    source.add_argument("--out-dir", type=Path, help="Run new searches under DIR/results using installed adapters")
    p = sub.add_parser("train-serving-rsi", help="Run V1 Ascend 910B2 Serving DES + Pareto RSI across S01..S13")
    p.set_defaults(func=_execute, action=cmd_train_serving_rsi)
    p.add_argument("--task", dest="tasks", action="append",
                   choices=tuple(f"S{i:02d}" for i in range(1, 14)),
                   help="Repeat for a subset. Defaults to all 13 serving tasks S01..S13.")
    p.add_argument("--generations", type=_positive, default=2)
    p.add_argument("--width", type=_positive, default=3)
    p.add_argument("--capacity-gib", type=float, default=64.0)
    p = sub.add_parser("train-rl-rsi", help="Run V1 Ascend 910B2 RL Simulator + Pareto RSI across R01..R05")
    p.set_defaults(func=_execute, action=cmd_train_rl_rsi)
    p.add_argument("--task", dest="tasks", action="append",
                   choices=("R01", "R02", "R03", "R04", "R05"),
                   help="Repeat for a subset. Defaults to all 5 RL tasks R01..R05.")
    p.add_argument("--generations", type=_positive, default=2)
    p.add_argument("--width", type=_positive, default=3)
    p.add_argument("--capacity-gib", type=float, default=64.0)
    p = command("upstream-rsi", cmd_train_upstream_rsi, "Profile upstream Qwen3 training (virtual V1.5)")
    p.add_argument("--framework", choices=("mindspeed-llm", "torchtitan-npu", "both"), default="both")
    p.add_argument("--generations", type=_positive, default=3)
    p.add_argument("--layers", type=_positive, default=2)
    p.add_argument("--seq-len", type=_positive, default=1024)
    p.add_argument("--world-size", type=_positive, default=8)
    p.add_argument("--slice-only", action="store_true", help="Skip the 36-layer deployment smoke test")
    p.add_argument("--out-dir", type=Path, required=True)
    p = command("shadow-bench", cmd_train_shadow_bench, "AscendInfraBench V1 predictions and separate V2 evidence")
    p.add_argument("--stage", choices=("training",), default="training")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable-v15", action="store_true", help="Verify V1 leaders in PyTorch")
    shadow_mode = p.add_mutually_exclusive_group()
    shadow_mode.add_argument("--summary", action="store_true", help="Read scores without running a search")
    shadow_mode.add_argument("--receipt-id", help="Import a paired V2 receipt from the read-only registry")
    p = command("benchmark", cmd_train_benchmark, "Score virtual and measured runs separately")
    p.add_argument("--list", action="store_true")
    p.add_argument("--run-id", action="append", dest="runs")
    p.add_argument("--domain", choices=("implementation", "joint", "model_adaptation", "open_build"),
                   default="joint")
