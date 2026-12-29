"""Direction-aware scoring, vetoes and deterministic elitist Pareto evolution."""

import math
from dataclasses import dataclass, replace

from .contracts import ServingWorkloadSpec
from .des_simulator import ServingResult, simulate_serving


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


def _neighbors(code, plan):
    for mode in ("piecewise", "aclgraph"):
        yield replace(plan, graph=replace(plan.graph, capture=mode))
    yield replace(plan, kir=replace(plan.kir, qkv_rmsnorm_rope=True))
    if code in ("S05", "S09", "S10"):
        yield replace(plan, sched=replace(plan.sched, chunk_tokens=1024))
        yield replace(plan, sched=replace(plan.sched, short_first=True))
    if code in ("S06", "S09"):
        yield replace(plan, kv=replace(plan.kv, radix=True))
    if code in ("S10", "S11"):
        for topology in ("dp2", "single") if code == "S10" else ("ep2", "dp2"):
            yield replace(plan, parallel=replace(plan.parallel, topology=topology))
    if code == "S11":
        yield replace(plan, parallel=replace(plan.parallel, balance_experts=True))
    if code == "S12":
        yield replace(plan, kv=replace(plan.kv, conv_state=True))
    if code == "S13":
        yield replace(plan, graph=replace(plan.graph, draft_tokens=3))


def evolve_serving(task, generations=2, width=3, capacity_gib=64.0):
    reference = simulate_serving(task)
    spec = reference.spec

    def evaluate(plan):
        result = simulate_serving(spec, plan, capacity_gib)
        report = check_guardrails(spec, reference, result)
        if not report.passed:
            return None
        tail = max(p.p95_e2e for p in result.profiles.values())
        return (report.score, min(report.ratios.values()), -tail, -result.peak_hbm_gib), result

    return pareto_evolve(
        reference.plan, lambda p: _neighbors(spec.code, p), evaluate, generations, width
    )
