"""Direction-aware scoring, vetoes, KB-guided mutations, and deterministic elitist Pareto evolution."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from .contracts import ServingFSIR, ServingWorkloadSpec
from .des_simulator import ServingResult, simulate_serving

if TYPE_CHECKING:
    from autotango.kb.training_hgr import TrainingHGR
    from autotango.training.contracts import Atom
    from autotango.training.ports import RunContext

_SERVING_SECTIONS: Tuple[str, ...] = ("sched", "graph", "kv", "parallel", "kir")

_FRAMEWORK_TO_QUERY: Dict[str, Tuple[str, str]] = {
    "vLLM-Ascend": ("vllm_ascend", "vllm_ascend_910b2"),
    "SGLang": ("sglang", "sglang_910b2"),
    "Open Build": ("open_build", "vllm_ascend_910b2"),
}


@dataclass(frozen=True)
class GuardReport:
    ratios: dict[str, float]
    violations: tuple[str, ...]
    score: float

    @property
    def passed(self):
        return not self.violations


def check_guardrails(task, baseline, candidate):
    """Also accepts raw metric maps from replay. Never drop a missing control."""
    spec = ServingWorkloadSpec.for_task(task) if isinstance(task, str) else task
    failures = []
    for result in (baseline, candidate):
        if isinstance(result, ServingResult):
            if result.spec != spec:
                failures.append("workload")
            if result.oom:
                failures.append("oom")
    before = baseline.values if isinstance(baseline, ServingResult) else baseline
    after = candidate.values if isinstance(candidate, ServingResult) else candidate
    ratios = {}
    log_score = 0.0
    for obj in spec.objectives:
        key = obj.key
        a, b = before.get(key), after.get(key)
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (a, b)):
            failures.append(key)
            continue
        ratio = a / b if obj.minimize else b / a
        if not math.isfinite(ratio) or ratio <= 0:
            failures.append(key)
            continue
        ratios[key] = ratio
        if obj.floor and ratio < math.nextafter(0.95, 0.0):
            failures.append(key)
            continue
        log_score += obj.weight * math.log(ratio)
    return GuardReport(ratios, tuple(failures), 0.0 if failures else math.exp(log_score))


def pareto_evolve(initial, mutate, evaluate, generations, width):
    """All axes maximized. Bound the parent pool, retain the entire global frontier."""
    if generations < 0 or width < 1:
        raise ValueError("invalid evolution budget")
    seen = set()
    frontier = []

    def dominates(a, b):
        return all(x >= y for x, y in zip(a, b))

    pending = [initial]
    for generation in range(generations + 1):
        for plan in pending:
            if plan in seen:
                continue
            seen.add(plan)
            evaluated = evaluate(plan)
            if evaluated is None:
                continue
            axes, result = evaluated
            if any(dominates(old, axes) for old, _ in frontier):
                continue
            frontier = [(old, r) for old, r in frontier if not dominates(axes, old)]
            frontier.append((axes, result))
        frontier.sort(key=lambda item: item[0], reverse=True)
        if generation == generations:
            break
        if not frontier:
            # An over-budget seed can have feasible first mutations.
            if generation == 0:
                pending = list(mutate(initial))
                continue
            break
        # Sample across the throughput range, including extreme points.
        n = min(width, len(frontier))
        parents = [frontier[i * (len(frontier) - 1) // max(1, n - 1)][1] for i in range(n)]
        pending = [child for parent in parents for child in mutate(parent.plan)]
    return tuple(result for _, result in frontier)


def _apply_serving_edits_raw(plan: ServingFSIR, atom: Atom) -> Optional[ServingFSIR]:
    """Execute `ServingFSIR`-targeted `Edit`s (`sched.*`, `graph.*`, `kv.*`, `parallel.*`, `kir.*`) without guard checks."""
    current = plan
    touched = False
    for edit in atom.edits:
        if "." not in edit.field:
            continue
        sec_name, attr_name = edit.field.split(".", 1)
        if sec_name not in _SERVING_SECTIONS:
            continue
        sec_obj = getattr(current, sec_name, None)
        if sec_obj is None or not hasattr(sec_obj, attr_name):
            return None
        old_val = getattr(sec_obj, attr_name)
        val = edit.after
        if isinstance(old_val, tuple) and isinstance(val, (list, tuple)):
            val = tuple(val)
        elif isinstance(old_val, bool):
            if not isinstance(val, bool):
                return None
        elif isinstance(old_val, int) and not isinstance(old_val, bool):
            if not isinstance(val, int) or isinstance(val, bool):
                return None
        elif isinstance(old_val, float):
            if type(val) not in (int, float) or not math.isfinite(float(val)):
                return None
            val = float(val)
        elif isinstance(old_val, str):
            if not isinstance(val, str):
                return None
        try:
            new_sec = replace(sec_obj, **{attr_name: val})
            current = replace(current, **{sec_name: new_sec})
            touched = True
        except (TypeError, ValueError):
            return None
    if not touched or current == plan:
        return None
    return current


def apply_serving_atom(
    plan: ServingFSIR,
    atom: Atom,
    spec: ServingWorkloadSpec,
) -> Optional[ServingFSIR]:
    """Execute all `ServingFSIR` edits in `atom`, validate against `spec` and `atom.guards`, or return `None`."""
    from autotango.kb.serving_ecosystem_ingestor import evaluate_serving_guards

    mutated = _apply_serving_edits_raw(plan, atom)
    if mutated is None:
        return None
    try:
        mutated.validate(spec)
    except ValueError:
        return None
    ok, _ = evaluate_serving_guards(mutated, atom.guards, spec)
    if not ok:
        return None
    return mutated


@lru_cache(maxsize=1)
def _default_serving_hgr() -> TrainingHGR:
    from autotango.kb.kir import KIRKnowledgeBase
    from autotango.kb.serving_ecosystem_ingestor import ServingEcosystemIngestor
    from autotango.kb.training_hgr import TrainingHGR

    ing = ServingEcosystemIngestor()
    return TrainingHGR(
        atoms=ing.ingest(None),
        lessons=ing.lessons(None),
        kir=KIRKnowledgeBase.load_or_default(),
    )


def _make_serving_context(
    spec: ServingWorkloadSpec,
    capacity_gib: float = 64.0,
) -> Tuple[str, RunContext]:
    from autotango.kb.training_ingestor import load_profile
    from autotango.training.contracts import (
        Plane,
        Profile as TrainingProfile,
        Resource,
        Shape,
        Topology,
        identifier,
    )
    from autotango.training.ports import Calibration, RunContext

    fw_id, prof_name = _FRAMEWORK_TO_QUERY.get(
        spec.framework, ("vllm_ascend", "vllm_ascend_910b2")
    )
    try:
        prof = load_profile(prof_name)
    except (KeyError, FileNotFoundError, ValueError):
        model_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", spec.model).strip("_").lower() or "model"
        prof = TrainingProfile(
            id=prof_name,
            arch="910B2",
            hardware_id="ascend_910b2_24c48v",
            stack_rev="",
            model_digest=identifier(model_slug),
            data_bucket="serving_online_v1",
            optimizer_digest="inference_only_v1",
            precision_policy="bf16_fp32_accum",
            atol=0.01,
            rtol=0.01,
            capabilities=(f"framework.{fw_id}", "dtype.bf16", "backend.npugraph_ex"),
            rules=("safety",),
            shapes=(
                Shape(
                    layer=0,
                    params_bytes=134217728,
                    grads_bytes=0,
                    optimizer_bytes=0,
                    activation_bytes=33554432,
                    saved_bytes=0,
                    local_tokens=2048,
                    route_capacity=8192,
                ),
            ),
            aic=24,
            aiv=48,
            reserve_bytes=1073741824,
            launch_ns=2500,
            resources=(Resource("AIV", 0, 16, 0.85, 1500, 16777216),),
        )
    else:
        prof = replace(prof, arch="910B2", stack_rev="")

    world = max(1, spec.npus)
    hbm_bytes = max(1, int(min(1e15, max(1.0, capacity_gib)) * (1 << 30)))
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"serving_910b2_w{world}",
        arch="910B2",
        world_size=world,
        hbm_bytes=hbm_bytes,
        peak_flops_s=320_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=(
            Plane(
                0,
                "nd_fullmesh",
                (world,),
                world,
                500,
                200_000_000_000,
                "directed_link",
                (),
            ),
        ),
    )
    ctx = RunContext(
        run_id=f"run_serving_{spec.code}",
        trial_id=f"trial_serving_{spec.code}",
        context_id=f"ctx_serving_{spec.code}_910b2",
        profile=prof,
        topology=topo,
        calibration=Calibration("ascend910b2_v2_lut", {}, None),
        seed=9102,
        backend="python",  # type: ignore[arg-type]
    )
    return fw_id, ctx


def _neighbors(code, plan):
    for mode in ("piecewise", "aclgraph"):
        yield replace(plan, graph=replace(plan.graph, capture=mode))
    yield replace(plan, kir=replace(plan.kir, qkv_rmsnorm_rope=True))
    if code in ("S05", "S09", "S10"):
        yield replace(plan, sched=replace(plan.sched, chunk_tokens=1024))
        yield replace(plan, sched=replace(plan.sched, short_first=True))
    if code in ("S06", "S09"):
        yield replace(plan, kv=replace(plan.kv, radix=True))
        yield replace(plan, kv=replace(plan.kv, slot_partitioned_radix=True))
    if code in ("S10", "S11"):
        for topology in ("dp2", "single") if code == "S10" else ("ep2", "dp2"):
            yield replace(plan, parallel=replace(plan.parallel, topology=topology))
    if code == "S11":
        yield replace(plan, parallel=replace(plan.parallel, balance_experts=True))
        yield replace(plan, parallel=replace(plan.parallel, moe_dual_path_threshold=64))
    if code == "S12":
        yield replace(plan, kv=replace(plan.kv, conv_state=True))
        yield replace(plan, graph=replace(plan.graph, block_verify_size=8))
    if code == "S13":
        yield replace(plan, graph=replace(plan.graph, draft_tokens=3))
        yield replace(plan, graph=replace(plan.graph, jit_warmup=True))


def evolve_serving_with_trace(
    task,
    generations: int = 2,
    width: int = 3,
    capacity_gib: float = 64.0,
    hgr: Optional[TrainingHGR] = None,
    use_kb: bool = True,
) -> Tuple[Tuple[ServingResult, ...], Dict[str, Any]]:
    """Run closed-loop KB-guided Pareto serving evolution and return `(frontier, trace_dict)`."""
    from autotango.kb.serving_ecosystem_ingestor import (
        SERVING_ECOSYSTEM_GUARDS,
        _SERVING_TASK_BOTTLENECKS,
        _SERVING_TASK_MECHANISMS,
        evaluate_serving_guards,
    )
    from autotango.training.contracts import Posterior, Query, identifier

    reference = simulate_serving(task)
    spec = reference.spec
    fw_id, ctx = _make_serving_context(spec, capacity_gib=capacity_gib)

    active_hgr: Optional[TrainingHGR] = None
    retrieved_atom_ids: Tuple[str, ...] = ()
    retrieved_atoms: Tuple[Atom, ...] = ()
    guard_ids: Tuple[str, ...] = tuple(SERVING_ECOSYSTEM_GUARDS.keys())

    if use_kb:
        active_hgr = hgr if hgr is not None else _default_serving_hgr()
        model_slug = identifier(
            re.sub(r"[^a-zA-Z0-9]+", "_", spec.model).strip("_").lower() or "model"
        )
        modes = tuple(sorted({identifier(p.mode) for p in spec.profiles}))
        terms = (
            spec.code,
            fw_id,
            model_slug,
            *_SERVING_TASK_MECHANISMS.get(spec.code, ()),
        )
        signals = (
            "serving_optimization",
            *modes,
            *_SERVING_TASK_BOTTLENECKS.get(spec.code, ()),
        )
        query = Query(
            framework=fw_id,
            profile=spec.code,
            layer=None,
            terms=terms,
            signals=signals,
            dead_ends=(),
            top_k=14,
        )
        retrieval = active_hgr.retrieve(query, ctx)
        retrieved_atom_ids = tuple(h.atom_id for h in retrieval.hits)
        retrieved_atoms = tuple(
            active_hgr._atoms[h.atom_id]
            for h in retrieval.hits
            if h.atom_id in active_hgr._atoms
        )
        if retrieval.guard_ids:
            guard_ids = retrieval.guard_ids

    plan_to_atoms: Dict[ServingFSIR, Set[str]] = {reference.plan: set()}
    applied_order: List[str] = []
    applied_seen: Set[str] = set()
    vetoed_order: List[str] = []
    vetoed_seen: Set[str] = set()
    atom_trials: Counter = Counter()
    atom_wins: Counter = Counter()

    def _record_vetoes(failed_guards: Tuple[str, ...]) -> None:
        for gid in failed_guards:
            if gid not in vetoed_seen:
                vetoed_seen.add(gid)
                vetoed_order.append(gid)

    def mutate(parent_plan: ServingFSIR):
        parent_lineage = plan_to_atoms.get(parent_plan, set())

        # 1. KB-driven mutations via apply_serving_atom + retrieved guard filtering
        for atom in retrieved_atoms:
            raw_cand = _apply_serving_edits_raw(parent_plan, atom)
            if raw_cand is None:
                continue
            try:
                raw_cand.validate(spec)
            except ValueError:
                continue
            ok_atom, failed_atom_g = evaluate_serving_guards(raw_cand, atom.guards, spec)
            if not ok_atom:
                _record_vetoes(failed_atom_g)
                continue
            cand = apply_serving_atom(parent_plan, atom, spec)
            if cand is None:
                continue
            ok_all, failed_all_g = evaluate_serving_guards(cand, guard_ids, spec)
            if not ok_all:
                _record_vetoes(failed_all_g)
                continue
            if atom.atom_id not in applied_seen:
                applied_seen.add(atom.atom_id)
                applied_order.append(atom.atom_id)
            plan_to_atoms.setdefault(cand, set()).update(parent_lineage | {atom.atom_id})
            yield cand

        # 2. Structural _neighbors fallbacks filtered through the exact same Serving KB guards
        for nb in _neighbors(spec.code, parent_plan):
            if nb == parent_plan:
                continue
            try:
                nb.validate(spec)
            except ValueError:
                continue
            ok_nb, failed_nb_g = evaluate_serving_guards(nb, guard_ids, spec)
            if not ok_nb:
                _record_vetoes(failed_nb_g)
                continue
            plan_to_atoms.setdefault(nb, set()).update(parent_lineage)
            yield nb

    def evaluate(plan: ServingFSIR):
        ok_eval, failed_eval_g = evaluate_serving_guards(plan, guard_ids, spec)
        if not ok_eval:
            _record_vetoes(failed_eval_g)
            return None
        lineage = plan_to_atoms.get(plan, set())
        for aid in lineage:
            atom_trials[aid] += 1
        result = simulate_serving(spec, plan, capacity_gib)
        report = check_guardrails(spec, reference, result)
        if not report.passed:
            return None
        if report.score > 1.0 + 1e-9:
            for aid in lineage:
                atom_wins[aid] += 1
        tail = max(p.p95_e2e for p in result.profiles.values())
        return (report.score, min(report.ratios.values()), -tail, -result.peak_hbm_gib), result

    frontier = pareto_evolve(reference.plan, mutate, evaluate, generations, width)

    posteriors_updated: List[str] = []
    if use_kb and active_hgr is not None and atom_trials:
        posteriors: List[Posterior] = []
        for aid in sorted(atom_trials):
            prev = active_hgr._posteriors.get((aid, spec.code, "V1"))
            trials = (prev.trials if prev is not None else 0) + int(atom_trials[aid])
            wins = (prev.wins if prev is not None else 0) + int(atom_wins[aid])
            # Strictly enforce LL-TRAIN-004: V1 virtual evidence capped at L1_PATTERN with empty receipt_ids
            posteriors.append(
                Posterior(
                    atom_id=aid,
                    scope_id=spec.code,
                    level="V1",
                    trials=trials,
                    wins=min(trials, wins),
                    maturity="L1_PATTERN",
                    receipt_ids=(),
                )
            )
            posteriors_updated.append(aid)
        active_hgr.refresh((), tuple(posteriors))

    trace: Dict[str, Any] = {
        "task": spec.code,
        "framework": fw_id,
        "retrieved_atom_ids": retrieved_atom_ids,
        "applied_atom_ids": tuple(applied_order),
        "vetoed_by_guards": tuple(vetoed_order),
        "guard_ids": guard_ids,
        "posteriors_updated": tuple(posteriors_updated),
    }
    return frontier, trace


def evolve_serving(
    task,
    generations: int = 2,
    width: int = 3,
    capacity_gib: float = 64.0,
    hgr: Optional[TrainingHGR] = None,
    use_kb: bool = True,
) -> Tuple[ServingResult, ...]:
    frontier, _ = evolve_serving_with_trace(
        task,
        generations=generations,
        width=width,
        capacity_gib=capacity_gib,
        hgr=hgr,
        use_kb=use_kb,
    )
    return frontier
