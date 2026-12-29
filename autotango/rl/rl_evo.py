"""Numerical replay gates and Pareto search for online policy updates."""

import math
from dataclasses import dataclass, replace
from statistics import mean, stdev

from autotango.serving.serving_evo import pareto_evolve

from .contracts import RolePlacementIR
from .rl_simulator import PolicyVersion, simulate_rl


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


def evolve_rl(task, generations=2, width=3, capacity_gib=64.0, replay=None):
    """Optional replay(plan, spec) returns a NumericalReplay on the fixed witnesses."""
    base = simulate_rl(task)

    def evaluate(plan):
        result = simulate_rl(base.spec, plan, capacity_gib)
        if result.oom:
            return None
        observed = None if replay is None else replay(plan, base.spec)
        if (replay is not None and observed is None) or not check_equivalence(
            result, observed
        ).passed:
            return None
        return (
            result.pooled_response_tok_s,
            -result.peak_hbm_gib,
            -result.straggler_ms,
            -result.weight_refit_ms,
        ), result

    return pareto_evolve(
        base.plan, lambda p: _neighbors(base.spec, p), evaluate, generations, width
    )
