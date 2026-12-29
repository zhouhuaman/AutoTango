"""Rank-aware online RL timeline. Simulation does not run a training framework."""

import math
import random
from dataclasses import dataclass

from autotango.serving.des_simulator import GIB, calibration

from .contracts import RLFSIR, RLWorkloadSpec


@dataclass(frozen=True)
class Stage:
    step: int
    name: str
    start_ms: float
    end_ms: float
    hbm_gib: tuple[float, ...]

    @property
    def duration_ms(self):
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class PolicyVersion:
    actor_before: int
    sampled: int
    actor_after: int
    installed: int


@dataclass(frozen=True)
class RLResult:
    spec: RLWorkloadSpec
    plan: RLFSIR
    timeline: tuple[Stage, ...]
    versions: tuple[PolicyVersion, ...]
    response_tokens: int
    straggler_ms: float
    capacity_gib: float

    def duration(self, *names):
        return sum(s.duration_ms for s in self.timeline if s.name in names)

    @property
    def rollout_ms(self):
        return self.duration("rollout")

    @property
    def weight_refit_ms(self):
        return self.duration("weight_refit")

    @property
    def ref_rm_logprob_ms(self):
        return self.duration("ref_rm_logprob")

    @property
    def actor_critic_update_ms(self):
        return self.duration("actor_critic_update")

    @property
    def sleep_wake_ms(self):
        return self.duration("sleep", "wake")

    @property
    def elapsed_ms(self):
        return self.timeline[-1].end_ms

    @property
    def pooled_response_tok_s(self):
        return 1000 * self.response_tokens / self.elapsed_ms

    @property
    def stage_peaks(self):
        peaks = {}
        for s in self.timeline:
            peaks[s.name] = max(peaks.get(s.name, 0), *s.hbm_gib)
        return peaks

    @property
    def peak_hbm_gib(self):
        return max(self.stage_peaks.values())

    @property
    def oom_stages(self):
        return tuple(k for k, v in self.stage_peaks.items() if v > self.capacity_gib)

    @property
    def oom(self):
        return bool(self.oom_stages)


def lane_loads(lengths, lanes, lpt):
    """Dynamic refill, one response at a time. Stable ties by lane ID."""
    loads = [0] * lanes
    for n in sorted(lengths, reverse=True) if lpt else lengths:
        slot = min(range(lanes), key=loads.__getitem__)
        loads[slot] += n
    return tuple(loads)


def _rollout(spec, plan, lengths, lut):
    engine = plan.rollout
    replicas = len(plan.placement.rollout) // engine.tp
    lanes = min(len(lengths), replicas * engine.lanes)
    loads = lane_loads(lengths, lanes, engine.lpt)
    tp = engine.tp
    prompts = spec.groups * spec.prompt_tokens
    prefill = 2 * spec.actor_b * prompts * lut.ops["mm"] / (320 * 0.58 * tp * replicas)
    read = 2 * spec.actor_b * lut.ops["mm"] / (1.6 * 0.76 * tp)
    host = 1.7 if engine.backend == "vllm_ascend" else 0.52
    conv = 0.08 * lut.ops["convolution"] if spec.code == "R04" else 0.0
    step = host + read + conv + 48 * lut.comm_ms("all_reduce", tp, engine.lanes * 4096)
    decode = max(loads) * step
    tail = (max(loads) - sum(loads) / lanes) * step
    return prefill + decode, tail


def _refit(spec, plan, lut):
    p = plan.placement
    size = 2 * spec.actor_b * 1e9
    world = len(set(p.actor + p.rollout))
    collective = lut.comm_ms("all_gather", world, size)
    local = size / 1.6e9
    sharded = plan.train.fsdp2 and len(p.actor) > 1
    gather = collective if sharded and plan.rollout.tp == 1 else 0.0
    if plan.refit.transport == "ray":
        return 55 + 2 * size / 18e6 + collective
    if plan.refit.transport == "hybrid3d":
        return 9 + local * 2 + collective
    if plan.refit.transport == "ipc":
        return 1 + local + gather
    return 3 + local + collective


def _role_time(spec, plan, tokens, lut, train):
    """Independent rank sets overlap. Shared ranks serialize whole collectives."""
    p = plan.placement
    clocks = [0.0] * spec.npus

    def schedule(ranks, params, backward=False):
        if not ranks:
            return
        world = len(ranks)
        ops = lut.ops
        flops = 2 * params * tokens * (3 if backward else 1)
        ms = flops * ops["mm"] / (320 * 0.54 * world)
        ms += tokens * 0.002 * ops["npu_fusion_attention"] / world
        if spec.code == "R04":
            ms += tokens * 0.0015 * ops["convolution"] / world
        if backward:
            size = 2 * params * 1e9
            if plan.train.fsdp2:
                ms += 2 * lut.comm_ms("all_gather", world, size) + lut.comm_ms(
                    "reduce_scatter", world, size
                )
            else:
                ms += lut.comm_ms("all_reduce", world, size)
            ms += params * (20 if plan.train.fused_optimizer else 46) / world
        finish = max(clocks[i] for i in ranks) + ms
        for i in ranks:
            clocks[i] = finish

    if train:
        schedule(p.actor, spec.actor_b, True)
        schedule(p.critic, spec.critic_b, True)
    else:
        schedule(p.ref, spec.actor_b)
        schedule(p.rm, spec.critic_b)
        schedule(p.critic, spec.critic_b)
        schedule(p.actor, spec.actor_b)  # behavior log probabilities
    bookkeeping = tokens * (0.00045 if plan.train.fused_gae_kl else 0.002)
    return max(clocks) + bookkeeping


def _watermarks(spec, plan, name, tokens, max_length):
    p, m = plan.placement, plan.memory
    gib = [0.0] * spec.npus

    def add(ranks, total_bytes, shard=True):
        for i in ranks:
            gib[i] += total_bytes / GIB / (len(ranks) if shard else 1)

    for ranks, b in ((p.actor, spec.actor_b), (p.critic, spec.critic_b)):
        # BF16 weights, FP32 master + moments, gradients and temporary activations.
        add(ranks, 2 * b * 1e9, plan.train.fsdp2)
        if not m.optimizer_offload or name in ("actor_critic_update", "sleep", "wake"):
            add(ranks, 12 * b * 1e9, plan.train.fsdp2)
        if name == "actor_critic_update":
            add(ranks, 2 * b * 1e9, plan.train.fsdp2)
            add(ranks, tokens * 180000 * b)
    add(p.ref, 2 * spec.actor_b * 1e9)
    add(p.rm, 2 * spec.critic_b * 1e9)
    add(p.rollout, 2 * spec.actor_b * 1e9 / plan.rollout.tp, False)
    if name == "ref_rm_logprob":
        add(p.ref, tokens * 48000 * spec.actor_b)
        add(p.rm, tokens * 48000 * spec.critic_b)
    if name == "weight_refit":
        add(
            p.rollout,
            2 * spec.actor_b * 1e9 * (2 if plan.refit.transport == "ray" else 0.25),
            False,
        )
    if not m.sleep_kv or name == "rollout":
        kv = (spec.prompt_tokens + max_length) * plan.rollout.lanes * 112 * 1024
        add(p.rollout, kv / plan.rollout.tp, False)
    return tuple(x + 2 if x else 0.0 for x in gib)


def simulate_rl(task, plan=None, capacity_gib=64.0):
    spec = RLWorkloadSpec.for_task(task) if isinstance(task, str) else task
    plan = plan or RLFSIR.baseline(spec.code)
    plan.validate(spec)
    if not math.isfinite(capacity_gib) or capacity_gib <= 0:
        raise ValueError("invalid HBM cap")
    lut = calibration()
    rng = random.Random(9102)
    trace = spec.response_lengths or tuple(
        rng.randint(32, 384) for _ in range(spec.updates * spec.batch_size)
    )
    timeline = []
    versions = []
    tail = clock = 0.0
    installed = 0
    for step in range(spec.updates):
        lengths = trace[step * spec.batch_size : (step + 1) * spec.batch_size]
        tokens = spec.batch_size * spec.prompt_tokens
        tokens += sum(lengths) if plan.train.packed_rmpad else spec.batch_size * max(lengths)

        def append(name, duration, step=step, tokens=tokens, lengths=lengths):
            nonlocal clock
            hbm = _watermarks(spec, plan, name, tokens, max(lengths))
            timeline.append(Stage(step, name, clock, clock + duration, hbm))
            clock += duration

        rollout, straggler = _rollout(spec, plan, lengths, lut)
        tail += straggler
        sampled = installed
        append("rollout", rollout)
        movement = 14.0 if plan.memory.sleep_kv else 0.0
        if plan.memory.optimizer_offload:
            movement += (
                max(
                    12 * spec.actor_b / len(plan.placement.actor),
                    12 * spec.critic_b / max(1, len(plan.placement.critic)),
                )
                * 1e9
                / 24e6
            )
        append("sleep", movement)
        append("ref_rm_logprob", _role_time(spec, plan, tokens, lut, False))
        append("actor_critic_update", _role_time(spec, plan, tokens, lut, True))
        refresh = (step + 1) % plan.refit.refresh_every == 0
        append("weight_refit", _refit(spec, plan, lut) if refresh else 0.0)
        if refresh:
            installed = step + 1
        versions.append(PolicyVersion(step, sampled, step + 1, installed))
        append("wake", movement)
    return RLResult(spec, plan, tuple(timeline), tuple(versions), sum(trace), tail, capacity_gib)
