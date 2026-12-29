"""Numerical replay gates and KB-driven closed-loop Pareto search for online policy updates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import re
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from autotango.serving.serving_evo import pareto_evolve

from .contracts import RLFSIR, RLWorkloadSpec, RolePlacementIR
from .rl_simulator import PolicyVersion, RLResult, simulate_rl

_RLFSIR_SECTIONS = ("placement", "refit", "rollout", "train", "memory")
_PLACEMENT_FIELDS = ("actor", "rollout", "ref", "critic", "rm")


def _finite(values):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("expected finite non-empty vector")


def grpo_advantages(rewards, group_size=4, epsilon=1e-6):
    """Contiguous prompt groups, sample standard deviation as in verl."""
    _finite(rewards)
    if group_size < 2 or len(rewards) % group_size or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid GRPO group or epsilon")
    out = []
    for i in range(0, len(rewards), group_size):
        group = rewards[i : i + group_size]
        center, scale = mean(group), stdev(group) + epsilon
        out.extend((r - center) / scale for r in group)
    return tuple(out)


def ppo_gae(rewards, values, dones=None, gamma=1.0, lam=0.95):
    """One value per reward, optionally followed by V(T) for truncated rollouts."""
    _finite(rewards)
    _finite(values)
    n = len(rewards)
    if dones is None:
        dones = (False,) * (n - 1) + (len(values) == n,)
    if len(values) not in (n, n + 1) or len(dones) != n or not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("invalid GAE inputs")
    out = [0.0] * n
    carry = 0.0
    for i in reversed(range(n)):
        discount = 0.0 if dones[i] else gamma
        next_v = values[i + 1] if i + 1 < len(values) else 0.0
        delta = rewards[i] + discount * next_v - values[i]
        carry = delta + discount * lam * carry
        out[i] = carry
    return tuple(out)


def kl_divergence(policy, reference):
    """Categorical D_KL(policy || reference), in nats."""
    for probs in (policy, reference):
        _finite(probs)
        if min(probs) < 0 or not math.isclose(math.fsum(probs), 1.0, abs_tol=1e-9):
            raise ValueError("invalid probability distribution")
    if len(policy) != len(reference):
        raise ValueError("different supports")
    if any(p > 0 and q == 0 for p, q in zip(policy, reference)):
        return math.inf
    return math.fsum(p * (math.log(p) - math.log(q)) for p, q in zip(policy, reference) if p)


def packed_short_conv(sequences, reset=True):
    """Causal three-tap witness. Nonzero history makes boundary leakage observable."""
    history = (0.0, 0.0)
    outputs = []
    for seq in sequences:
        if reset:
            history = (0.0, 0.0)
        for x in seq:
            outputs.append(x + 0.5 * history[1] - 0.25 * history[0])
            history = (history[1], x)
    return tuple(outputs)


@dataclass(frozen=True)
class NumericalReplay:
    advantages: tuple[float, ...]
    kl: float
    conv: tuple[float, ...] = ()


def probe(plan, spec):
    """Run public scalar witnesses. Board adapters can supply the same outputs."""
    if spec.algorithm == "PPO":
        advantages = ppo_gae((1.0, 2.0, 0.0, 3.0), (0.5, 1.0, 2.0, 1.0), (False, True, False, True))
    else:
        advantages = grpo_advantages((0.0, 0.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0))
    kl = kl_divergence((0.75, 0.25), (0.5, 0.5))
    conv = ()
    if spec.code == "R04":
        reset = not plan.train.packed_rmpad or plan.train.reset_conv_state
        conv = packed_short_conv(((2.0, 4.0), (1.0, 3.0, 5.0)), reset)
    return NumericalReplay(advantages, kl, conv)


def _oracle(spec):
    # Independently expanded TD residuals, sample variance and convolution.
    if spec.algorithm == "PPO":
        adv = (1.5 + 0.95, 1.0, -1.0 + 0.95 * 2, 2.0)
    else:
        z = 0.5 / (math.sqrt(1 / 3) + 1e-6)
        adv = (-z, -z, z, z, 0.0, 0.0, 0.0, 0.0)
    return NumericalReplay(
        adv,
        0.75 * math.log(1.5) + 0.25 * math.log(0.5),
        (2.0, 5.0, 1.0, 3.5, 6.25) if spec.code == "R04" else (),
    )


@dataclass(frozen=True)
class EquivalenceGate:
    violations: tuple[str, ...]

    @property
    def passed(self):
        return not self.violations


def check_equivalence(result, observed=None, reference=None, atol=1e-6):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("invalid tolerance")
    spec = result.spec
    actual = observed if observed is not None else probe(result.plan, spec)
    expected = reference if reference is not None else _oracle(spec)
    errors = []

    def matches(a, b):
        return len(a) == len(b) and all(
            math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=0, abs_tol=atol)
            for x, y in zip(a, b)
        )

    if not expected.advantages or not matches(actual.advantages, expected.advantages):
        errors.append("ppo_gae" if spec.algorithm == "PPO" else "grpo")
    if not matches((actual.kl,), (expected.kl,)):
        errors.append("kl")
    if spec.code == "R04" and (
        not expected.conv
        or not matches(actual.conv, expected.conv)
        or (result.plan.train.packed_rmpad and not result.plan.train.reset_conv_state)
    ):
        errors.append("conv_reset")
    if result.versions != tuple(PolicyVersion(i, i, i + 1, i + 1) for i in range(spec.updates)):
        errors.append("policy_version")
    if result.oom:
        errors.append("oom")
    return EquivalenceGate(tuple(errors))


def _raw_apply_rl_edits(plan: RLFSIR, atom: Any) -> Optional[RLFSIR]:
    """Execute all RLFSIR-targeted Edit entries of an Atom without workload/guard checks."""
    section_updates: Dict[str, Dict[str, Any]] = {}
    for edit in getattr(atom, "edits", ()):
        field = getattr(edit, "field", "")
        if "." not in field:
            continue
        sec, attr = field.split(".", 1)
        if sec not in _RLFSIR_SECTIONS:
            continue
        sub_obj = getattr(plan, sec, None)
        if sub_obj is None or not hasattr(sub_obj, attr):
            return None
        val = edit.after
        if sec == "placement" and attr in _PLACEMENT_FIELDS:
            if isinstance(val, (list, tuple)):
                if any(type(x) is not int for x in val):
                    return None
                val = tuple(val)
            elif type(val) is int:
                val = (val,)
            else:
                return None
        section_updates.setdefault(sec, {})[attr] = val

    if not section_updates:
        return None
    try:
        replaced_sections = {
            sec: replace(getattr(plan, sec), **updates)
            for sec, updates in section_updates.items()
        }
        candidate = replace(plan, **replaced_sections)
    except (TypeError, ValueError):
        return None
    if candidate == plan:
        return None
    return candidate


def apply_rl_atom(plan: RLFSIR, atom: Any, spec: RLWorkloadSpec) -> Optional[RLFSIR]:
    """Apply an RL KB Atom's RLFSIR edits, validating workload locks and atom safety guards."""
    from autotango.kb.rl_ecosystem_ingestor import evaluate_rl_guards

    candidate = _raw_apply_rl_edits(plan, atom)
    if candidate is None:
        return None
    try:
        candidate.validate(spec)
    except ValueError:
        return None
    ok, _ = evaluate_rl_guards(candidate, getattr(atom, "guards", ()), spec)
    if not ok:
        return None
    return candidate


def _neighbors(spec, plan):
    p = plan.placement
    for mode in ("hccl", "hybrid3d", "ipc"):
        if mode != "ipc" or set(p.actor) == set(p.rollout):
            yield replace(plan, refit=replace(plan.refit, transport=mode))
    yield replace(plan, rollout=replace(plan.rollout, lpt=True))
    for field in ("packed_rmpad", "fused_gae_kl", "fused_optimizer"):
        yield replace(plan, train=replace(plan.train, **{field: True}))
    yield replace(plan, memory=replace(plan.memory, sleep_kv=False))
    yield replace(plan, memory=replace(plan.memory, optimizer_offload=True))
    if spec.scope in ("Joint", "OpenBuild"):
        yield replace(plan, rollout=replace(plan.rollout, backend="ascend_decoder"))
        if len(p.rollout) == 2:
            yield replace(plan, rollout=replace(plan.rollout, tp=2))
        extra = (1,) if spec.critic_b else ()
        split = RolePlacementIR((0,), (1,), (1,), extra, extra)
        if plan.refit.transport != "ipc":
            yield replace(plan, placement=split, rollout=replace(plan.rollout, tp=1))


@lru_cache(maxsize=1)
def _cached_rl_kb_assets():
    from autotango.kb.kir import KIRKnowledgeBase
    from autotango.kb.rl_ecosystem_ingestor import RLEcosystemIngestor

    ingestor = RLEcosystemIngestor()
    return tuple(ingestor.ingest(None)), tuple(ingestor.lessons(None)), KIRKnowledgeBase.load_or_default()


def _default_rl_hgr():
    from autotango.kb.training_hgr import TrainingHGR

    atoms, lessons, kir = _cached_rl_kb_assets()
    return TrainingHGR(atoms, lessons, kir)


def _resolve_rl_profile_and_ctx(spec: RLWorkloadSpec, capacity_gib: float):
    from autotango.kb.rl_ecosystem_ingestor import EXPECTED_RL_REVISIONS
    from autotango.kb.training_ingestor import load_profile
    from autotango.training.contracts import Plane, Profile, Resource, Shape, Topology, digest
    from autotango.training.ports import Calibration, RunContext

    fw_low = spec.framework.lower()
    if "mindspeed" in fw_low:
        profile_id = "mindspeed_rl_910b2"
        query_fw = "mindspeed_rl"
    elif "open" in fw_low or spec.code == "R05":
        profile_id = "verl_910b2_rl"
        query_fw = "open_build"
    else:
        profile_id = "verl_910b2_rl"
        query_fw = "verl"

    exp_rev = EXPECTED_RL_REVISIONS.get(query_fw, "")
    try:
        prof = load_profile(profile_id)
        if exp_rev and prof.stack_rev not in ("", exp_rev):
            prof = replace(prof, stack_rev=exp_rev)
    except (KeyError, FileNotFoundError, ValueError):
        prof = Profile(
            id=profile_id,
            arch="910B2",
            hardware_id="ascend_910b2_24c48v",
            stack_rev=exp_rev,
            model_digest="rl_policy_bf16_fp32master",
            data_bucket="rl_online_rollout_v1",
            optimizer_digest="adamw_fp32master_v1",
            precision_policy="bf16_mixed_fp32_accum",
            atol=1e-6,
            rtol=1e-5,
            capabilities=(
                f"framework.{query_fw}",
                "framework.verl",
                "framework.mindspeed_rl",
                "dtype.bf16",
                "dtype.fp32",
                "fsdp.fsdp2",
                "optim.adamw",
            ),
            rules=("safety", "liveness"),
            shapes=(
                Shape(
                    layer=0,
                    params_bytes=67108864,
                    grads_bytes=67108864,
                    optimizer_bytes=268435456,
                    activation_bytes=33554432,
                    saved_bytes=16777216,
                    local_tokens=max(1, spec.prompt_tokens),
                    route_capacity=4096,
                ),
            ),
            aic=24,
            aiv=48,
            reserve_bytes=1073741824,
            launch_ns=2500,
            resources=(
                Resource("dense_fwd", 24, 24, 0.78, 3000, 16777216),
                Resource("dense_bwd", 24, 24, 0.76, 3500, 16777216),
                Resource("adamw", 0, 48, 0.72, 2000, 16777216),
            ),
        )

    npus = max(1, spec.npus)
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"rl_910b2_{npus}",
        arch="910B2",
        world_size=npus,
        hbm_bytes=max(1, int(capacity_gib * (1024**3))),
        peak_flops_s=320_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=(
            Plane(0, "nd_fullmesh", (npus,), npus, 500, 200_000_000_000, "directed_link", ()),
        ),
    )
    ctx = RunContext(
        run_id=f"rl_evo_{spec.code.lower()}",
        trial_id="trial_rl_0",
        context_id=digest([prof, topo]),
        profile=prof,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=9102,
        backend="python",  # type: ignore[arg-type]
    )
    return query_fw, prof, ctx


def _build_rl_query(spec: RLWorkloadSpec, base: RLResult, query_fw: str, capacity_gib: float):
    from autotango.training.contracts import Query, identifier

    raw_terms: List[str] = [
        spec.code,
        query_fw,
        spec.algorithm.lower(),
        spec.scope.lower(),
    ]
    for tok in re.findall(r"[a-zA-Z0-9_.-]+", spec.model.lower()):
        if len(tok) >= 2:
            raw_terms.append(tok)

    raw_signals: List[str] = ["rmpad", "lpt", "fused_optimizer"]
    if base.weight_refit_ms / max(1.0, base.elapsed_ms) > 0.05 or spec.npus >= 2:
        raw_signals.extend(
            ("six_bucket_zero2", "bucketed_resident_flat", "policy_transfer", "aclgraph_capture")
        )
    if spec.algorithm == "PPO" or spec.critic_b > 0:
        raw_signals.extend(("4_role_ppo", "fused_gae_kl", "ascend_decoder"))
    if spec.code == "R04" or "lfm" in spec.model.lower():
        raw_signals.extend(("lfm25", "short_conv", "k_minus_1_conv_zero"))
    if spec.code == "R05" or spec.scope == "OpenBuild":
        raw_signals.extend(("openbuild", "zero_ray", "in_process_weight_share"))
    if base.peak_hbm_gib > 0.70 * capacity_gib or base.oom:
        raw_signals.extend(("hbm_oom_projected", "swap_optimizer", "reuse_fp32_param"))

    def clean_ids(seq: Sequence[str]) -> Tuple[str, ...]:
        seen: Set[str] = set()
        out: List[str] = []
        for item in seq:
            try:
                cid = identifier(item)
            except ValueError:
                continue
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
        return tuple(out)

    return Query(
        framework=identifier(query_fw),
        profile=identifier(spec.code),
        layer=None,
        terms=clean_ids(raw_terms),
        signals=clean_ids(raw_signals),
        dead_ends=(),
        top_k=16,
    )


def evolve_rl_with_trace(
    task,
    generations: int = 2,
    width: int = 3,
    capacity_gib: float = 64.0,
    replay=None,
    hgr=None,
    use_kb: bool = True,
) -> Tuple[Tuple[RLResult, ...], Dict[str, Any]]:
    """Closed-loop KB-driven Pareto evolution returning (frontier, observability_trace)."""
    from autotango.kb.rl_ecosystem_ingestor import RL_ECOSYSTEM_GUARDS, evaluate_rl_guards
    from autotango.training.contracts import Posterior

    base = simulate_rl(task)
    spec = base.spec

    active_hgr = None
    retrieved_atoms: List[Any] = []
    retrieved_atom_ids: Tuple[str, ...] = ()
    guard_ids: Tuple[str, ...] = tuple(RL_ECOSYSTEM_GUARDS.keys())
    query_fw = "verl"
    profile_id = "verl_910b2_rl"

    if use_kb:
        active_hgr = hgr if hgr is not None else _default_rl_hgr()
        query_fw, prof, ctx = _resolve_rl_profile_and_ctx(spec, capacity_gib)
        profile_id = prof.id
        query = _build_rl_query(spec, base, query_fw, capacity_gib)
        retrieval = active_hgr.retrieve(query, ctx)
        retrieved_atom_ids = tuple(h.atom_id for h in retrieval.hits)
        retrieved_atoms = [
            active_hgr._atoms[h.atom_id]
            for h in retrieval.hits
            if h.atom_id in active_hgr._atoms
        ]
        if retrieval.guard_ids:
            guard_ids = retrieval.guard_ids

    applied_atom_ids: List[str] = []
    applied_seen: Set[str] = set()
    vetoed_by_guards: List[Dict[str, Any]] = []
    plan_lineage: Dict[RLFSIR, Set[str]] = {base.plan: set()}
    plan_direct_atoms: Dict[RLFSIR, Set[str]] = defaultdict(set)
    atom_trials: Dict[str, int] = defaultdict(int)
    atom_wins: Dict[str, int] = defaultdict(int)

    def mutate(parent_plan: RLFSIR):
        parent_lineage = plan_lineage.get(parent_plan, set())
        emitted: Set[RLFSIR] = set()

        if use_kb and retrieved_atoms:
            for atom in retrieved_atoms:
                raw_cand = _raw_apply_rl_edits(parent_plan, atom)
                if raw_cand is None:
                    continue
                ok_g, failed_g = evaluate_rl_guards(
                    raw_cand, tuple(dict.fromkeys((*atom.guards, *guard_ids))), spec
                )
                if not ok_g:
                    vetoed_by_guards.append(
                        {"atom_id": atom.atom_id, "guards": failed_g}
                    )
                    continue
                cand = apply_rl_atom(parent_plan, atom, spec)
                if cand is None:
                    continue
                if atom.atom_id not in applied_seen:
                    applied_seen.add(atom.atom_id)
                    applied_atom_ids.append(atom.atom_id)
                plan_lineage.setdefault(cand, set()).update(parent_lineage)
                plan_lineage[cand].add(atom.atom_id)
                plan_direct_atoms[cand].add(atom.atom_id)
                if cand not in emitted:
                    emitted.add(cand)
                    yield cand

        for nb in _neighbors(spec, parent_plan):
            if nb == parent_plan:
                continue
            ok_nb, failed_nb = evaluate_rl_guards(nb, guard_ids, spec)
            if not ok_nb:
                vetoed_by_guards.append({"atom_id": None, "guards": failed_nb})
                continue
            try:
                nb.validate(spec)
            except ValueError:
                continue
            plan_lineage.setdefault(nb, set()).update(parent_lineage)
            if nb not in emitted:
                emitted.add(nb)
                yield nb

    def evaluate(plan: RLFSIR):
        ok, failed = evaluate_rl_guards(plan, guard_ids, spec)
        if not ok:
            vetoed_by_guards.append({"atom_id": None, "guards": failed})
            return None
        try:
            result = simulate_rl(spec, plan, capacity_gib)
        except ValueError:
            return None
        direct_aids = plan_direct_atoms.get(plan, ())
        for aid in direct_aids:
            atom_trials[aid] += 1
        if result.oom:
            return None
        observed = None if replay is None else replay(plan, spec)
        if (replay is not None and observed is None) or not check_equivalence(
            result, observed
        ).passed:
            return None
        improved = (
            result.pooled_response_tok_s > base.pooled_response_tok_s + 1e-9
            or (
                result.pooled_response_tok_s >= base.pooled_response_tok_s - 1e-9
                and result.peak_hbm_gib < base.peak_hbm_gib - 1e-9
            )
            or (
                result.pooled_response_tok_s >= base.pooled_response_tok_s - 1e-9
                and result.weight_refit_ms < base.weight_refit_ms - 1e-9
            )
        )
        if improved:
            for aid in direct_aids:
                atom_wins[aid] += 1
        return (
            result.pooled_response_tok_s,
            -result.peak_hbm_gib,
            -result.straggler_ms,
            -result.weight_refit_ms,
        ), result

    frontier = pareto_evolve(base.plan, mutate, evaluate, generations, width)

    winning_atom_ids: List[str] = []
    winning_seen: Set[str] = set()
    for res in frontier:
        if res.pooled_response_tok_s > base.pooled_response_tok_s + 1e-9 or (
            res.peak_hbm_gib < base.peak_hbm_gib - 1e-9
        ):
            for aid in sorted(plan_lineage.get(res.plan, ())):
                if aid not in winning_seen:
                    winning_seen.add(aid)
                    winning_atom_ids.append(aid)

    posteriors: List[Any] = []
    if use_kb and active_hgr is not None and atom_trials:
        for aid in applied_atom_ids:
            tr = atom_trials.get(aid, 0)
            if tr <= 0:
                continue
            wn = atom_wins.get(aid, 0)
            if aid in winning_seen and wn == 0 and frontier:
                wn = 1
            wn = min(tr, wn)
            prev = active_hgr._posteriors.get((aid, spec.code, "V1"))
            prev_tr = prev.trials if prev is not None else 0
            prev_wn = prev.wins if prev is not None else 0
            total_tr = prev_tr + tr
            total_wn = min(total_tr, prev_wn + wn)
            # LL-TRAIN-004: V1 virtual observations are strictly capped at L1_PATTERN.
            posteriors.append(
                Posterior(
                    atom_id=aid,
                    scope_id=spec.code,
                    level="V1",
                    trials=total_tr,
                    wins=total_wn,
                    maturity="L1_PATTERN",
                    receipt_ids=(),
                )
            )
        if posteriors:
            active_hgr.refresh((), posteriors)

    trace = {
        "task": spec.code,
        "framework": query_fw,
        "profile_id": profile_id,
        "guard_ids": guard_ids,
        "retrieved_atom_ids": retrieved_atom_ids,
        "applied_atom_ids": tuple(applied_atom_ids),
        "winning_atom_ids": tuple(winning_atom_ids),
        "vetoed_by_guards": tuple(vetoed_by_guards),
        "posteriors_updated": tuple(p.atom_id for p in posteriors),
        "posteriors": tuple(posteriors),
    }
    return frontier, trace


def evolve_rl(
    task,
    generations=2,
    width=3,
    capacity_gib=64.0,
    replay=None,
    hgr=None,
    use_kb=True,
):
    """Optional replay(plan, spec) returns a NumericalReplay on the fixed witnesses."""
    frontier, _ = evolve_rl_with_trace(
        task,
        generations=generations,
        width=width,
        capacity_gib=capacity_gib,
        replay=replay,
        hgr=hgr,
        use_kb=use_kb,
    )
    return frontier
