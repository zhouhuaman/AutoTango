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


def _is_resident_six_bucket(plan):
    return plan.refit.bucketed_resident_flat or plan.train.sharding_mode == "six_bucket_zero2"


def _rollout(spec, plan, lengths, lut):
    engine = plan.rollout
    replicas = len(plan.placement.rollout) // engine.tp
    lanes = min(len(lengths), replicas * engine.lanes)
    loads = lane_loads(lengths, lanes, engine.lpt)
    tp = engine.tp
    prompts = spec.groups * spec.prompt_tokens
    prefill = 2 * spec.actor_b * prompts * lut.ops["mm"] / (320 * 0.58 * tp * replicas)
    read = 2 * spec.actor_b * lut.ops["mm"] / (1.6 * 0.76 * tp)
    if engine.backend == "vllm_ascend":
        host = 1.7
    elif engine.backend == "sglang":
        host = 1.15
    else:
        host = 0.52
    if _is_resident_six_bucket(plan):
        # Invariant flat bucket data_ptr() eliminates 8x -> 1x per-step graph recaptures.
        host *= 0.72
    if engine.aclgraph_capture:
        host *= 0.58
    if plan.train.lora_enabled:
        host *= 0.95
    conv = 0.08 * lut.ops["convolution"] if spec.code == "R04" else 0.0
    step = host + read + conv + 48 * lut.comm_ms("all_reduce", tp, engine.lanes * 4096)
    decode = max(loads) * step
    tail = (max(loads) - sum(loads) / lanes) * step
    if engine.chunked_prefill:
        prefill *= 0.80
    if engine.prefix_cache:
        if spec.responses > 1:
            prefill *= (1.0 + 0.18 * (spec.responses - 1)) / spec.responses
        else:
            prefill *= 0.88
    if engine.multi_pd:
        prefill *= 0.84
        decode *= 0.93
    if engine.eplb_enabled:
        decode *= 0.94
        tail *= 0.72
    if engine.partial_rollout_max_split > 1:
        splits = min(4, engine.partial_rollout_max_split - 1)
        decode *= 0.95
        tail /= 1.0 + 0.35 * splits
    if engine.rollout_kv_offload:
        decode *= 1.025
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
        ms = 55 + 2 * size / 18e6 + collective
    elif plan.refit.transport == "hybrid3d":
        ms = 9 + local * 2 + collective
    elif plan.refit.transport == "ipc":
        ms = 1 + local + gather
    else:
        ms = 3 + local + collective

    if plan.train.lora_enabled:
        ms = 1.5 + 0.04 * ms
    if _is_resident_six_bucket(plan):
        buckets = max(1, plan.refit.bucket_count)
        # Resident 6-bucket flat storage avoids FSDP2 data_ptr() drift and pipelines bucket transfers.
        if plan.refit.transport == "ray":
            ms = 6.0 + local + collective / (1.0 + 0.15 * min(8, buckets - 1))
        else:
            ms = (0.22 * ms) / (1.0 + 0.12 * min(8, buckets - 1))
    elif plan.refit.bucket_count > 1:
        ms /= 1.0 + 0.08 * min(8, plan.refit.bucket_count - 1)

    if plan.train.sharding_mode == "fsdp_turbo":
        ms *= 0.78
    elif plan.train.sharding_mode in ("megatron_lite", "megatron"):
        ms *= 0.82
    return ms


def _role_time(spec, plan, tokens, lut, train):
    """Independent rank sets overlap. Shared ranks serialize whole collectives."""
    p = plan.placement
    clocks = [0.0] * spec.npus

    def schedule(ranks, params, backward=False, is_actor=False):
        if not ranks:
            return
        world = len(ranks)
        ops = lut.ops
        lora_bwd = backward and is_actor and plan.train.lora_enabled
        flops_mult = 2.1 if lora_bwd else (3 if backward else 1)
        flops = 2 * params * tokens * flops_mult
        ms = flops * ops["mm"] / (320 * 0.54 * world)
        attn_ms = tokens * 0.002 * ops["npu_fusion_attention"] / world
        if is_actor and plan.train.cp_size > 1:
            attn_ms = attn_ms * 0.88 + 0.25 * lut.comm_ms(
                "all_gather", min(world, plan.train.cp_size), tokens * 4096
            )
        ms += attn_ms
        if spec.code == "R04":
            ms += tokens * 0.0015 * ops["convolution"] / world
        if is_actor and plan.train.vpp_stages > 1:
            ms *= 0.94
        if backward:
            eff_params = params * 0.05 if lora_bwd else params
            size = 2 * eff_params * 1e9
            if _is_resident_six_bucket(plan) and is_actor:
                # 6-Bucket ZeRO-2 keeps forward flat buckets resident (1x AllGather + pipelined ReduceScatter).
                comm = lut.comm_ms("all_gather", world, size) + 0.65 * lut.comm_ms(
                    "reduce_scatter", world, size
                )
            elif plan.train.fsdp2:
                comm = 2 * lut.comm_ms("all_gather", world, size) + lut.comm_ms(
                    "reduce_scatter", world, size
                )
                if plan.train.sharding_mode == "fsdp_turbo":
                    comm *= 0.72
            else:
                comm = lut.comm_ms("all_reduce", world, size)
                if plan.train.sharding_mode in ("megatron_lite", "megatron"):
                    comm *= 0.88
            ms += comm
            opt_ms = eff_params * (20 if plan.train.fused_optimizer else 46) / world
            if plan.train.sharding_mode == "fsdp_turbo":
                opt_ms *= 0.85
            ms += opt_ms
            if plan.memory.recompute_norm:
                ms *= 1.015
            if plan.memory.recompute_activation:
                ms *= 1.18
            if plan.memory.swap_attention:
                ms *= 1.035
        if plan.train.npu_deterministic:
            ms *= 1.06 if plan.train.guarantee_order else 1.04
        if plan.memory.msprobe_diag:
            ms *= 1.05
        finish = max(clocks[i] for i in ranks) + ms
        for i in ranks:
            clocks[i] = finish

    if train:
        schedule(p.actor, spec.actor_b, True, True)
        schedule(p.critic, spec.critic_b, True, False)
    else:
        schedule(p.ref, spec.actor_b)
        schedule(p.rm, spec.critic_b)
        schedule(p.critic, spec.critic_b)
        schedule(p.actor, spec.actor_b)  # behavior log probabilities
    bookkeeping = tokens * (0.00045 if plan.train.fused_gae_kl else 0.002)
    if plan.train.algo_variant == "dapo":
        bookkeeping *= 0.92
    elif plan.train.algo_variant in ("rloo", "opo", "gpg"):
        bookkeeping *= 0.88
    if plan.train.rollout_is_corr:
        bookkeeping += tokens * 0.00012
    if plan.train.multi_turn_mask:
        bookkeeping *= 0.94
    if not train and plan.train.sandbox_fusion:
        bookkeeping = max(0.0, bookkeeping - tokens * 0.00035)
    return max(clocks) + bookkeeping


def _watermarks(spec, plan, name, tokens, max_length):
    p, m = plan.placement, plan.memory
    gib = [0.0] * spec.npus
    sharded = plan.train.fsdp2 or plan.train.sharding_mode in (
        "six_bucket_zero2",
        "fsdp_turbo",
        "megatron_lite",
        "megatron",
    )

    def add(ranks, total_bytes, shard=True):
        for i in ranks:
            gib[i] += total_bytes / GIB / (len(ranks) if shard else 1)

    for is_actor, ranks, b in ((True, p.actor, spec.actor_b), (False, p.critic, spec.critic_b)):
        # BF16 weights, FP32 master + moments, gradients and temporary activations.
        add(ranks, 2 * b * 1e9, sharded)
        lora_scale = 0.04 if (is_actor and plan.train.lora_enabled) else 1.0
        opt_bytes_per_param = 8.0 if m.reuse_fp32_param else 12.0
        if not m.optimizer_offload or name in ("actor_critic_update", "sleep", "wake"):
            opt_factor = 1.0
            if m.swap_optimizer:
                opt_factor = 0.65 if name == "actor_critic_update" else 0.25
            add(ranks, opt_bytes_per_param * b * 1e9 * lora_scale * opt_factor, sharded)
        if name == "actor_critic_update":
            add(ranks, 2 * b * 1e9 * lora_scale, sharded)
            act_factor = 0.65 if (is_actor and plan.train.lora_enabled) else 1.0
            if m.recompute_norm:
                act_factor *= 0.82
            if m.recompute_activation:
                act_factor *= 0.45
            if m.swap_attention:
                act_factor *= 0.70
            add(ranks, tokens * 180000 * b * act_factor)
    add(p.ref, 2 * spec.actor_b * 1e9)
    add(p.rm, 2 * spec.critic_b * 1e9)
    add(p.rollout, 2 * spec.actor_b * 1e9 / plan.rollout.tp, False)
    if name == "ref_rm_logprob":
        add(p.ref, tokens * 48000 * spec.actor_b)
        add(p.rm, tokens * 48000 * spec.critic_b)
    if name == "weight_refit":
        if plan.train.lora_enabled:
            refit_staging = 0.05
        elif _is_resident_six_bucket(plan):
            refit_staging = 0.10
        elif plan.refit.transport == "ray":
            refit_staging = 2.0
        else:
            refit_staging = 0.25
        add(p.rollout, 2 * spec.actor_b * 1e9 * refit_staging, False)
    if not m.sleep_kv or name == "rollout":
        kv = (spec.prompt_tokens + max_length) * plan.rollout.lanes * 112 * 1024
        if plan.rollout.rollout_kv_offload:
            kv *= 0.55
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
        if _is_resident_six_bucket(plan) and movement > 0.0:
            movement *= 0.60 if step == 0 else 0.25
        if plan.memory.optimizer_offload:
            movement += (
                max(
                    12 * spec.actor_b / len(plan.placement.actor),
                    12 * spec.critic_b / max(1, len(plan.placement.critic)),
                )
                * 1e9
                / 24e6
            )
        elif plan.memory.swap_optimizer:
            opt_b = 8.0 if plan.memory.reuse_fp32_param else 12.0
            movement += (
                0.18
                * max(
                    opt_b * spec.actor_b / len(plan.placement.actor),
                    opt_b * spec.critic_b / max(1, len(plan.placement.critic)),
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
