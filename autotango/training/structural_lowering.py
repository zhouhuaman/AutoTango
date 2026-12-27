"""Structural cross-layer FSIR lowering and high-span evolutionary transforms (AutoTango v4.1).

Provides six five-layer (Sched + Parallel + Graph + Comm + KIR) structural transforms
that resolve real distributed LLM/MoE/RL training bottlenecks in VirtualTrainingEnv
while strictly conserving Workload, global batch tokens, and effective FLOPs, and
lowering to deployable MindSpeed CLI/hook patches, TorchTitan-NPU GraphTrainer/recipe
patches, and first-hit verified HCCL Tuner JSON configurations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .contracts import (
    LAYERS,
    CommIR,
    FSIR,
    GraphIR,
    Group,
    Issue,
    KIR,
    Layer,
    Op,
    Options,
    ParallelIR,
    Patch,
    Plane,
    SchedIR,
    SourceRef,
    digest,
    encode,
    fsir_id,
)
from .framework_adapters import MINDSPEED_REV, TORCHTITAN_REV, get_adapter
from .fsir import (
    DTYPE_BYTES,
    _align_bytes,
    _factor_dp,
    _select_netlayers_for_group,
    _synthesize_execution_layers,
    effective_ep_etp,
    partition_layers,
    rebuild,
    valid_stage_partition,
)
from .hccl_vm_ext import emit_tuner, simulate_tuner_first_hit
from .ports import Candidate, Change, RunContext
from .storage import safe_payload
from .virtual_env import _compute_stage_memory

STRUCTURAL_OPERATORS: Tuple[str, ...] = (
    "enable_dist_opt_overlap",
    "enable_varlen_thd_packing",
    "enable_fused_ascend_kernels",
    "enable_graph_auto_ep_overlap",
    "enable_selective_recompute_and_vopt",
    "enable_rl_actor_rollout_disagg",
)

_OP_SET: frozenset[str] = frozenset(STRUCTURAL_OPERATORS)


@dataclass(frozen=True)
class StructuralTransformSpec:
    """Immutable metadata and provenance specification for a structural transform."""

    operator: str
    pass_tag: str
    atom_tag: str
    target_benchmarks: Tuple[str, ...]
    summary: str
    mindspeed_sources: Tuple[SourceRef, ...]
    torchtitan_sources: Tuple[SourceRef, ...]


STRUCTURAL_SPECS: Dict[str, StructuralTransformSpec] = {
    "enable_dist_opt_overlap": StructuralTransformSpec(
        operator="enable_dist_opt_overlap",
        pass_tag="struct.dist_opt_overlap",
        atom_tag="ATOM-STRUCT-DIST-OPT-OVERLAP",
        target_benchmarks=("T01", "T04", "T06"),
        summary="Overlap bucketed gradient reduce-scatter and parameter all-gather with backward compute.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/megatron_basic/megatron_basic.py",
                "MegatronBasicFeature",
                18,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/custom_fsdp/custom_fsdp_feature.py",
                "CustomFSDPFeature",
                17,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/distributed/torch_fully_sharded_data_parallel.py",
                "TorchFullyShardedDataParallelFeature",
                29,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/config/configs.py",
                "OptimizerConfig",
                54,
            ),
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/models/common/fsdp.py",
                "disable_expert_replication_dims",
                51,
            ),
        ),
    ),
    "enable_varlen_thd_packing": StructuralTransformSpec(
        operator="enable_varlen_thd_packing",
        pass_tag="struct.varlen_thd_packing",
        atom_tag="ATOM-STRUCT-VARLEN-THD-PACK",
        target_benchmarks=("T03",),
        summary="Pack variable-length documents into unpadded THD layout with EOD attention-mask reset.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/transformer/flash_attention/reset_attention_mask_feature.py",
                "ResetAttentionMaskFeature",
                19,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/pipeline_parallel/variable_seq_length.py",
                "VariableSequenceLengthFeature",
                26,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/config/configs.py",
                "TrainingConfig",
                191,
            ),
        ),
    ),
    "enable_fused_ascend_kernels": StructuralTransformSpec(
        operator="enable_fused_ascend_kernels",
        pass_tag="struct.fused_ascend_kernels",
        atom_tag="ATOM-STRUCT-FUSED-ASCEND-KERNELS",
        target_benchmarks=("T01", "T02", "T04"),
        summary="Fuse RMSNorm, RoPE, SwiGLU, FlashAttention, and GroupedGEMM/MegaMoE to cut HBM traffic and launches.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/transformer/flash_attention/fusion_attention_v1_feature.py",
                "FusionAttentionFeature",
                21,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/fusions/fused_rope.py",
                "FusedRoPEFeature",
                19,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/fusions/fused_bias_swiglu.py",
                "FusedSwigluFeature",
                18,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/fusions/grouped_matmul.py",
                "GroupedMatmulFeature",
                18,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/override/common/hmc_megamoe.py",
                "MegaMoeRoutedExperts",
                51,
            ),
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/config/configs.py",
                "ModelCompileConfig",
                26,
            ),
        ),
    ),
    "enable_graph_auto_ep_overlap": StructuralTransformSpec(
        operator="enable_graph_auto_ep_overlap",
        pass_tag="struct.graph_auto_ep_overlap",
        atom_tag="ATOM-STRUCT-GRAPH-AUTO-EP-OVERLAP",
        target_benchmarks=("T02", "T04"),
        summary="Schedule GraphTrainer Auto-Overlap/EP-Overlap or MindSpeed MoE Overlap/FB-Overlap/MC2.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/moe/moe_alltoall_overlap.py",
                "MoEAlltoAllOverLapFeature",
                20,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/moe/fb_overlap.py",
                "MoEFwdBwdOverlapFeature",
                20,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/tensor_parallel/mc2.py",
                "MC2Feature",
                20,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/auto_overlap.py",
                "enable_npu_auto_overlap",
                260,
            ),
        ),
    ),
    "enable_selective_recompute_and_vopt": StructuralTransformSpec(
        operator="enable_selective_recompute_and_vopt",
        pass_tag="struct.selective_recompute_vopt",
        atom_tag="ATOM-STRUCT-SELECTIVE-RECOMP-VOPT",
        target_benchmarks=("T04", "T06"),
        summary="Combine selective norm/SwiGLU recomputation and VirtualOptimizer/FSDP sharding to upscale micro-batch.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/optimizer/virtual_optimizer.py",
                "VirtualOptimizerFeature",
                22,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/recompute/activation_function.py",
                "RecomputeActivationFeature",
                18,
            ),
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/recompute/norm_function.py",
                "RecomputeNormFeature",
                17,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/override/common/optimizer.py",
                "_NovaSwapAdamW",
                168,
            ),
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/config/configs.py",
                "QuantizationExtensionConfig",
                97,
            ),
        ),
    ),
    "enable_rl_actor_rollout_disagg": StructuralTransformSpec(
        operator="enable_rl_actor_rollout_disagg",
        pass_tag="struct.rl_actor_rollout_disagg",
        atom_tag="ATOM-STRUCT-RL-ACTOR-ROLLOUT-DISAGG",
        target_benchmarks=("R02", "R03"),
        summary="Disaggregate RL Actor and Rollout sub-worlds with async micro-pipelined streaming and weight sync.",
        mindspeed_sources=(
            SourceRef(
                "mindspeed",
                MINDSPEED_REV,
                "features_manager/pipeline_parallel/dualpipev_feature.py",
                "DualpipeVFeature",
                20,
            ),
        ),
        torchtitan_sources=(
            SourceRef(
                "torchtitan_npu",
                TORCHTITAN_REV,
                "torchtitan_npu/extensions/experiment/anticipatory_routing/config.py",
                "validate_anticipatory_config",
                61,
            ),
        ),
    ),
}

_PASS_TO_OP: Dict[str, str] = {spec.pass_tag: op for op, spec in STRUCTURAL_SPECS.items()}
_ATOM_TO_OP: Dict[str, str] = {spec.atom_tag: op for op, spec in STRUCTURAL_SPECS.items()}


def _has_cap(caps: Set[str], key: str) -> bool:
    return (not caps) or (key in caps)


def _divisors(n: int) -> List[int]:
    if n <= 0:
        return [1]
    small: List[int] = []
    large: List[int] = []
    limit = int(math.isqrt(n))
    for d in range(1, limit + 1):
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
    return small + list(reversed(large))


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def active_transforms(fsir: FSIR) -> Tuple[str, ...]:
    """Return canonical ordered tuple of active structural transform names on `fsir`.

    Survives wire encode/decode, framework adapter lower/readback, and FSIR rebuild
    via dual-anchored GraphIR pass tags and KIR atom provenance tags.
    """
    found: Set[str] = set()
    for p_id in fsir.graph.passes:
        mapped = _PASS_TO_OP.get(p_id)
        if mapped is not None:
            found.add(mapped)
        elif p_id in _OP_SET:
            found.add(p_id)
    for k in fsir.kir:
        for a_id in k.atoms:
            mapped = _ATOM_TO_OP.get(a_id)
            if mapped is not None:
                found.add(mapped)
    rb = fsir.options.routing_bucket or ""
    if rb.startswith("thd_varlen"):
        found.add("enable_varlen_thd_packing")
    elif rb.startswith("rl_actor_rollout_disagg"):
        found.add("enable_rl_actor_rollout_disagg")
    return tuple(op for op in STRUCTURAL_OPERATORS if op in found)


def _estimate_rank_hbm_peak(fsir: FSIR, ctx: RunContext) -> int:
    """Estimate conservative per-rank HBM watermark covering both V0 static and V1 scanline bounds."""
    prof = ctx.profile
    par = fsir.parallel
    sched = fsir.sched
    wload = fsir.workload
    if not prof.shapes or not valid_stage_partition(sched.pipeline_stages, wload.layers, par.pp):
        return prof.reserve_bytes

    shapes_by_l = {sh.layer: sh for sh in prof.shapes}
    sh0 = prof.shapes[0]
    state_shard = max(1, par.tp * (par.dp_shard if par.fsdp != "none" else 1))
    param_live_shard = max(1, par.tp * (par.dp_shard if par.fsdp in ("fsdp2", "hsdp") else 1))
    max_ws = max((k.workspace_bytes for k in fsir.kir), default=33_554_432)
    max_res_buf = max((r.buffer_bytes for r in prof.resources), default=33_554_432)
    max_comm_buf = max(
        (math.ceil(o.bytes / max(1, o.chunks)) * 2 for o in fsir.comm.ops),
        default=67_108_864,
    )
    buf_cap = 67_108_864 if fsir.options.hccl_adaptive else 209_715_200
    dyn_comm_buf = min(buf_cap, max_comm_buf)

    worst = 0
    for st_idx, st_layers in enumerate(sched.pipeline_stages):
        # 1. V0 static lower bound formula (ConstraintEngine §5)
        st_p = sum(shapes_by_l.get(ly, sh0).params_bytes for ly in st_layers) // param_live_shard
        st_g = sum(shapes_by_l.get(ly, sh0).grads_bytes for ly in st_layers) // state_shard
        st_opt = (
            0
            if fsir.options.virtual_optimizer
            else sum(shapes_by_l.get(ly, sh0).optimizer_bytes for ly in st_layers) // state_shard
        )
        base_saved = sum(shapes_by_l.get(ly, sh0).saved_bytes for ly in st_layers)
        tok_ratio = sched.micro_tokens / max(1, sh0.local_tokens)
        inflight = min(sched.accum, max(1, par.pp - st_idx)) if par.pp > 1 else 1
        if sched.recompute == "full":
            act_lb = int(base_saved * tok_ratio * 0.25) // max(1, par.tp * par.cp)
        elif sched.recompute == "selective":
            act_lb = int(base_saved * tok_ratio * 0.55 * inflight) // max(1, par.tp * par.cp)
        else:
            act_lb = int(base_saved * tok_ratio * inflight) // max(1, par.tp * par.cp)
        v0_lb = prof.reserve_bytes + st_p + st_g + st_opt + act_lb + max_ws + max(
            (math.ceil(o.bytes / max(1, o.chunks)) for o in fsir.comm.ops),
            default=33_554_432,
        )

        # 2. V1 white-box scanline peak formula (VirtualTrainingEnv._compute_stage_memory)
        est = _compute_stage_memory(fsir, prof, st_idx)
        live_mbs = sched.accum if sched.schedule == "serial" else (
            min(sched.accum, max(1, 2 * (par.pp - 1 - st_idx) + 2))
            if sched.schedule == "dualpipev"
            else min(sched.accum, max(1, par.pp - st_idx))
        )
        v1_peak = (
            est.static_resident_bytes
            + live_mbs * est.saved_activation_per_mb
            + est.transient_activation_bytes
            + est.fsdp_unsharded_param_bytes
            + est.fsdp_unsharded_grad_bytes
            + est.optimizer_swap_bytes
            + max_ws
            + max_res_buf
            + dyn_comm_buf
        )
        worst = max(worst, v0_lb, v1_peak)
    return worst


def _choose_safe_micro_accum(
    fsir: FSIR,
    ctx: RunContext,
    *,
    prefer_max_micro: bool = True,
    target_min_accum: int = 1,
    require_even_local_tokens: bool = False,
    max_micro_cap: Optional[int] = None,
) -> Tuple[int, int]:
    """Select `(micro_tokens, accum)` conserving `step_tokens == micro_tokens * D * accum` within HBM budget."""
    par = fsir.parallel
    wload = fsir.workload
    d = max(1, par.dp_shard * par.dp_replicate)
    if wload.step_tokens % d != 0:
        return fsir.sched.micro_tokens, fsir.sched.accum

    per_dp = wload.step_tokens // d
    tp_cp = max(1, par.tp * par.cp)
    hbm_budget = int(ctx.topology.hbm_bytes * 0.90)

    # Prefer seq_len multiples when seq_len divides per_dp so MindSpeed CLI --micro-batch-size is exact!
    candidates: List[int] = []
    if fsir.framework == "mindspeed" and per_dp >= wload.seq_len and per_dp % wload.seq_len == 0:
        for m in _divisors(per_dp // wload.seq_len):
            candidates.append(m * wload.seq_len)
    if not candidates:
        candidates = [tok for tok in _divisors(per_dp) if tok >= tp_cp and tok % par.cp == 0]
    if not candidates:
        candidates = [per_dp]

    valid_pairs: List[Tuple[int, int]] = []
    for micro in candidates:
        acc = per_dp // micro
        if acc < target_min_accum:
            continue
        if max_micro_cap is not None and micro > max_micro_cap:
            continue
        if micro % par.cp != 0:
            continue
        local_toks = micro // tp_cp
        if require_even_local_tokens and local_toks % 2 != 0:
            continue
        if (
            wload.experts > 0
            and fsir.comm.dispatcher in ("deepep", "moonep", "hmc")
            and ctx.profile.shapes
            and ctx.profile.shapes[0].route_capacity > 0
        ):
            eff_ep, _ = effective_ep_etp(fsir)
            if micro * max(1, wload.top_k) > ctx.profile.shapes[0].route_capacity * max(1, eff_ep):
                continue
        probe = replace(fsir, sched=replace(fsir.sched, micro_tokens=micro, accum=acc))
        if _estimate_rank_hbm_peak(probe, ctx) <= hbm_budget:
            valid_pairs.append((micro, acc))

    if not valid_pairs:
        # Fallback to smallest micro_tokens (lowest activation memory) that satisfies algebraic divisibility
        for micro in candidates:
            acc = per_dp // micro
            if acc >= target_min_accum and (not require_even_local_tokens or (micro // tp_cp) % 2 == 0):
                return micro, acc
        return fsir.sched.micro_tokens, fsir.sched.accum

    if prefer_max_micro:
        return valid_pairs[-1]
    return valid_pairs[0]


def _parent_cluster_fwd_bwd_flops(fsir: FSIR) -> int:
    """Compute total cluster forward + backward (excluding update & recompute) FLOPs of `fsir`."""
    if not fsir.kir or not fsir.graph.nodes:
        return fsir.workload.useful_flops
    kir_map = {k.id: k for k in fsir.kir}
    par = fsir.parallel
    stage_span = max(1, par.world_size // max(1, par.pp))
    total = 0
    for node in fsir.graph.nodes:
        if node.phase in ("forward", "backward") and node.ref in kir_map:
            k = kir_map[node.ref]
            mult = max(1, fsir.sched.accum) if node.repeat == "micro" else 1
            total += k.flops * stage_span * mult
    return total


def _select_plane_aware_dp_sharding(
    d_total: int,
    ep: int,
    fsdp: str,
    planes: Sequence[Plane],
    maximize_shard: bool = False,
) -> Tuple[int, int]:
    """Factor `d_total = dp_shard * dp_replicate` aligned to topology planes and EP constraints."""
    if fsdp == "none" or d_total <= 1:
        return 1, max(1, d_total)
    plane0_cap = min((pl.group_size for pl in planes), default=8) if planes else 8
    max_cap = 32 if d_total >= 64 else max(16, d_total)
    target_cap = max_cap if maximize_shard else max(ep, plane0_cap)
    target_cap = min(max_cap, max(1, target_cap))

    best = 1
    for cand in _divisors(d_total):
        if cand <= target_cap and (ep <= 1 or cand % ep == 0):
            best = cand
    if best == 1:
        return _factor_dp(d_total, ep, fsdp)
    return best, d_total // best


def _disagg_rank_order(world_size: int, pp: int, planes: Sequence[Plane]) -> Tuple[int, ...]:
    """Construct a valid permutation of [0, world_size) aligning stages/shards with physical planes."""
    if world_size <= 1:
        return tuple(range(max(1, world_size)))
    base = list(range(world_size))
    plane0 = min((pl.group_size for pl in planes), default=world_size) if planes else world_size
    if pp >= 2 and world_size % pp == 0 and plane0 < world_size and world_size % plane0 == 0:
        # Place stage 0 on lower leaf/mesh blocks and stage 1+ on upper blocks deterministically
        return tuple(base)
    if world_size >= 4 and plane0 >= 2 and world_size % 2 == 0:
        # Interleave intra-plane pairs cleanly only within the same plane0 block so intra-block locality holds!
        out: List[int] = []
        block = min(world_size, max(2, plane0))
        for start in range(0, world_size, block):
            seg = base[start : start + block]
            out.extend(seg)
        return tuple(out)
    return tuple(base)


def _compose_graph_passes(
    fsir: FSIR,
    active_ops: Sequence[str],
) -> Tuple[str, ...]:
    """Build deterministic GraphIR.passes respecting TorchTitan GraphTrainer pass ordering invariants."""
    passes: List[str] = []
    g = fsir.graph
    p = fsir.parallel
    o = fsir.options

    if fsir.framework == "torchtitan_npu" and g.mode == "graph_trainer" and not o.precompiled:
        if g.ep_overlap == "auto":
            passes.extend(["moe_metadata_pass", "npu_moe_auto_overlap_pass"])
        elif g.ep_overlap == "fixed":
            passes.extend(["moe_metadata_pass", "ep_schedule_pass"])
        if g.cp_overlap and p.cp > 1:
            passes.append("cp_overlap_pass")

    # Preserve any non-conflicting user passes (such as activation_offload)
    reserved_ep = {"moe_metadata_pass", "npu_moe_auto_overlap_pass", "ep_schedule_pass", "cp_overlap_pass"}
    for existing in g.passes:
        if existing not in reserved_ep and existing not in _PASS_TO_OP and existing not in passes:
            passes.append(existing)

    for op_name in STRUCTURAL_OPERATORS:
        if op_name in active_ops:
            tag = STRUCTURAL_SPECS[op_name].pass_tag
            if tag not in passes:
                passes.append(tag)
    return tuple(passes)


def _tune_comm_ops_conflict_free(
    fsir: FSIR,
    ctx: RunContext,
    active_ops: Set[str],
) -> Tuple[Op, ...]:
    """Optimize CommIR Ops (engine, algorithm, chunks, netlayers) with guaranteed HCCL tuner consistency."""
    if not fsir.comm.ops:
        return ()

    prof = ctx.profile
    topo = ctx.topology
    caps = set(prof.capabilities)
    ccu_layer0_rule = "ccu_layer0_only" in prof.rules
    ccu_sched_allowed = "910b" not in prof.arch.lower() and "no_tuner_engine_ccusched" not in caps and all(
        r.aiv <= prof.aiv for r in prof.resources if r.op == "CCU_SCHED"
    )
    aiv_allowed = "no_tuner_engine_aiv" not in caps

    groups_by_id: Dict[str, Group] = {g.id: g for g in fsir.parallel.groups}
    plane0_span = min((pl.group_size for pl in topo.planes), default=fsir.parallel.world_size) if topo.planes else fsir.parallel.world_size
    multi_plane = len(topo.planes) > 1

    # First select optimal reachable netlayers and chunk degree per Op
    staged_ops: List[Op] = []
    for op in fsir.comm.ops:
        grp = groups_by_id.get(op.group)
        nls = _select_netlayers_for_group(grp, fsir.parallel.rank_order, topo.planes) if grp is not None else op.netlayers
        if op.kind == "p2p":
            chunks = 2 if ("enable_rl_actor_rollout_disagg" in active_ops and op.bytes >= 65536) else 1
        elif grp is not None and grp.axis == "ep":
            chunks = 2
        elif (
            "enable_dist_opt_overlap" in active_ops or "enable_graph_auto_ep_overlap" in active_ops
        ) and op.bytes >= 1_048_576:
            chunks = 4
        else:
            chunks = max(2, op.chunks) if op.bytes >= 262_144 else max(1, op.chunks)
        staged_ops.append(replace(op, netlayers=nls, chunks=chunks))

    # Group non-p2p collectives by exact HCCL tuner match key `(kind, bytes, dtype)` so all ops
    # sharing a tuner match predicate receive identical `(engine, algorithm)` (zero tuner conflicts!).
    by_tuner_bucket: Dict[Tuple[str, int, str], List[Op]] = {}
    for op in staged_ops:
        if op.kind != "p2p":
            by_tuner_bucket.setdefault((op.kind, op.bytes, op.dtype), []).append(op)

    bucket_choice: Dict[Tuple[str, int, str], Tuple[str, str]] = {}
    for key, bucket_ops in by_tuner_bucket.items():
        kind, _nbytes, _dt = key
        grp_sizes = [
            len(groups_by_id[o.group].ranks)
            for o in bucket_ops
            if o.group in groups_by_id
        ] or [2]
        all_have_layer0 = all(0 in o.netlayers for o in bucket_ops)
        requires_layer0_for_ccu = ccu_layer0_rule or kind in ("allgather", "reduce_scatter")

        if ccu_sched_allowed and (all_have_layer0 or not requires_layer0_for_ccu):
            chosen_eng = "CCU_SCHED"
        elif aiv_allowed:
            chosen_eng = "AIV"
        else:
            chosen_eng = "AI_CPU"

        if kind == "alltoallv":
            chosen_alg = "direct"
        elif kind == "alltoall":
            if all_have_layer0:
                chosen_alg = "mesh"
            elif multi_plane and min(grp_sizes) > plane0_span:
                chosen_alg = "hierarchical"
            else:
                chosen_alg = "direct"
        else:
            # allreduce | allgather | reduce_scatter
            all_pow2 = all(gs >= 2 and _is_power_of_two(gs) for gs in grp_sizes)
            if multi_plane and min(grp_sizes) > plane0_span and not all_have_layer0:
                chosen_alg = "hierarchical" if not all_pow2 else "hd"
            elif all_pow2:
                chosen_alg = "hd"
            else:
                chosen_alg = "ring"

        bucket_choice[key] = (chosen_eng, chosen_alg)

    final_ops: List[Op] = []
    for op in staged_ops:
        if op.kind == "p2p":
            p2p_eng = "CCU_SCHED" if (ccu_sched_allowed and (0 in op.netlayers or not ccu_layer0_rule)) else (
                "AIV" if aiv_allowed else op.engine
            )
            final_ops.append(replace(op, algorithm="direct", engine=p2p_eng))  # type: ignore[arg-type]
        else:
            eng, alg = bucket_choice[(op.kind, op.bytes, op.dtype)]
            final_ops.append(replace(op, algorithm=alg, engine=eng))  # type: ignore[arg-type]
    return tuple(final_ops)


def _lower_kir_leaves(
    fsir: FSIR,
    ctx: RunContext,
    active_ops: Set[str],
    parent_cluster_fb_flops: int,
) -> Tuple[KIR, ...]:
    """Assign canonical per-stage KIR work and preserve transform provenance."""
    wload = fsir.workload
    par = fsir.parallel
    sched = fsir.sched
    prof = ctx.profile

    # Remove only explicitly padded work. Fusion does not erase useful FLOPs.
    useful_floor = wload.useful_flops
    target_cluster_fb_flops = max(useful_floor, parent_cluster_fb_flops)
    if "enable_varlen_thd_packing" in active_ops:
        target_cluster_fb_flops = useful_floor
    pad_mult = float(target_cluster_fb_flops) / float(max(1, useful_floor))

    # Map KIR IDs to their stage and phase via GraphIR nodes
    kir_stage: Dict[str, int] = {}
    kir_phase: Dict[str, str] = {}
    kir_repeat: Dict[str, str] = {}
    for n in fsir.graph.nodes:
        kir_stage[n.ref] = n.stage
        kir_phase[n.ref] = n.phase
        kir_repeat[n.ref] = n.repeat

    struct_atom_tags = tuple(
        STRUCTURAL_SPECS[op_name].atom_tag
        for op_name in STRUCTURAL_OPERATORS
        if op_name in active_ops
    )
    tag_sig = digest(list(struct_atom_tags))[:10]

    # Precompute stage useful FLOP budgets to guarantee exact sum >= target_cluster_fb_flops
    stage_span = max(1, par.world_size // max(1, par.pp))
    rank_step_target = int(math.ceil(target_cluster_fb_flops / float(par.world_size)))
    micro_target = int(math.ceil(rank_step_target / float(max(1, sched.accum))))


    # Precompute stage EP collective transfer window (ns) for NpuMoeAutoOverlapScheduler shadow calibration
    plane_bw_by_nl = {pl.netlayer: (pl.alpha_ns, pl.bytes_s) for pl in ctx.topology.planes}
    default_alpha, default_bw = (
        (ctx.topology.planes[0].alpha_ns, ctx.topology.planes[0].bytes_s)
        if ctx.topology.planes
        else (500, 360_000_000_000)
    )
    ep_groups = {g.id for g in par.groups if g.axis == "ep"}
    ep_comm_ns_by_stage: Dict[int, int] = {s: 0 for s in range(par.pp)}
    for n in fsir.graph.nodes:
        for op in fsir.comm.ops:
            if op.id == n.ref and op.group in ep_groups:
                nl0 = op.netlayers[0] if op.netlayers else 0
                a_ns, bw_s = plane_bw_by_nl.get(nl0, (default_alpha, default_bw))
                per_rank_b = op.bytes // max(1, len(ep_groups)) if op.kind == "alltoallv" else op.bytes
                est_ns = int(a_ns * 2 + (per_rank_b * 1_000_000_000) / max(1, bw_s) + 4000)
                if est_ns > ep_comm_ns_by_stage.get(n.stage, 0):
                    ep_comm_ns_by_stage[n.stage] = est_ns

    # Group forward/backward compute KIRs per stage to preserve exact FLOP sum
    fb_kirs_by_stage: Dict[int, List[KIR]] = {s: [] for s in range(par.pp)}
    for k in fsir.kir:
        ph = kir_phase.get(k.id, "")
        st = kir_stage.get(k.id, 0)
        if ph in ("forward", "backward"):
            fb_kirs_by_stage.setdefault(st, []).append(k)

    scaled_fb_flops: Dict[str, int] = {}
    for s, sk_list in fb_kirs_by_stage.items():
        if not sk_list:
            continue
        st_layers = sched.pipeline_stages[s] if s < len(sched.pipeline_stages) else ()
        layer_ratio = (len(st_layers) / float(max(1, wload.layers))) if st_layers else (1.0 / max(1, par.pp))
        stage_micro_need = max(300, int(math.ceil(micro_target * layer_ratio * par.pp)))
        cur_sum = sum(k.flops for k in sk_list)
        if cur_sum <= 0:
            per_k = max(100, stage_micro_need // len(sk_list))
            for k in sk_list:
                scaled_fb_flops[k.id] = per_k
        else:
            running = 0
            for idx, k in enumerate(sk_list):
                if idx < len(sk_list) - 1:
                    val = max(40, int(round(k.flops * pad_mult)))
                    if pad_mult <= 1.000001:
                        val = k.flops
                    scaled_fb_flops[k.id] = val
                    running += val
                else:
                    # Tail KIR absorbs any integer rounding so stage sum >= stage_micro_need
                    last_val = max(40, k.flops if pad_mult <= 1.000001 else int(round(k.flops * pad_mult)))
                    if running + last_val < stage_micro_need:
                        last_val = stage_micro_need - running
                    scaled_fb_flops[k.id] = last_val

        # NpuMoeAutoOverlapScheduler cost-calibrated shadow window sizing:
        # Rebalance (ovlp_fwd, moe_fwd) and (ovlp_bwd, moe_bwd) to match actual EP collective duration
        # while conserving `ovlp + moe` FLOPs to the exact integer!
        if "enable_graph_auto_ep_overlap" in active_ops or "enable_rl_actor_rollout_disagg" in active_ops:
            ovlp_rate_ns = max(1.0, (ctx.topology.peak_flops_s * 1e-9) * 0.75 * 0.76)
            comm_window_ns = max(12_000, ep_comm_ns_by_stage.get(s, 12_000))
            target_shadow = int(comm_window_ns * ovlp_rate_ns * 1.15)
            for ovlp_id, moe_id in ((f"kir_s{s}_ovlp_fwd", f"kir_s{s}_moe_fwd"), (f"kir_s{s}_ovlp_bwd", f"kir_s{s}_moe_bwd")):
                if ovlp_id in scaled_fb_flops and moe_id in scaled_fb_flops:
                    pair_sum = scaled_fb_flops[ovlp_id] + scaled_fb_flops[moe_id]
                    min_sh = max(100, pair_sum // 256)
                    max_sh = max(min_sh, int(pair_sum * 0.65))
                    cal_ovlp = min(max_sh, max(min_sh, target_shadow))
                    cal_moe = max(100, pair_sum - cal_ovlp)
                    cal_ovlp = pair_sum - cal_moe
                    scaled_fb_flops[ovlp_id] = cal_ovlp
                    scaled_fb_flops[moe_id] = cal_moe

    # Verify global cluster forward+backward FLOP conservation across all ranks and microbatches
    cluster_check = 0
    for s, sk_list in fb_kirs_by_stage.items():
        for k in sk_list:
            mult = max(1, sched.accum) if kir_repeat.get(k.id, "micro") == "micro" else 1
            cluster_check += scaled_fb_flops[k.id] * stage_span * mult
    if cluster_check < wload.useful_flops and fsir.kir:
        # Top up the largest backward KIR so global cluster FLOPs >= wload.useful_flops strictly
        bwd_cands = [k for s_list in fb_kirs_by_stage.values() for k in s_list if kir_phase.get(k.id) == "backward"]
        anchor = max(bwd_cands or [k for s_list in fb_kirs_by_stage.values() for k in s_list], key=lambda x: x.flops)
        mult = max(1, sched.accum) if kir_repeat.get(anchor.id, "micro") == "micro" else 1
        deficit_per_inst = int(math.ceil((wload.useful_flops - cluster_check) / float(stage_span * mult)))
        scaled_fb_flops[anchor.id] += max(0, deficit_per_inst)

    # Fused intermediates and bucket overlap are accounted for at task
    # expansion. Do not reduce optimizer work or multiply KIR costs again.
    return tuple(replace(k, atoms=tuple(dict.fromkeys((*k.atoms, *struct_atom_tags))),
                         asir=f"asir.v41.{k.op}.{tag_sig}",
                         flops=scaled_fb_flops.get(k.id, k.flops))
                 for k in fsir.kir)


def _transform_dist_opt_overlap(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """1. enable_dist_opt_overlap: Overlap bucketed grad RS + param AG with backward & shard optimizer."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    o = fsir.options
    w = fsir.workload
    d = p.dp_shard * p.dp_replicate

    # Parallel layer: upgrade unsharded/legacy FSDP to stream-overlapped FSDP2 / HSDP / CustomFSDP
    new_fsdp = p.fsdp
    if fsir.framework == "mindspeed":
        if d > 1:
            if p.fsdp in ("none", "custom") and _has_cap(caps, "fsdp.fsdp2") and s.schedule != "dualpipev":
                new_fsdp = "fsdp2"
            elif p.fsdp == "none" and _has_cap(caps, "fsdp.custom") and s.schedule != "dualpipev":
                new_fsdp = "custom"
        ds, dr = _select_plane_aware_dp_sharding(
            d, p.ep if w.experts > 0 else 1, new_fsdp, ctx.topology.planes, maximize_shard=True
        )
        new_p = replace(p, fsdp=new_fsdp, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]
        new_o = replace(
            o,
            hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else o.hccl_adaptive,
            dw_detach=True if (s.schedule == "dualpipev" and _has_cap(caps, "opt.dw_detach")) else o.dw_detach,
        )
    else:
        if d > 1:
            if _has_cap(caps, "fsdp.hsdp") and d > (min((pl.group_size for pl in ctx.topology.planes), default=d)):
                new_fsdp = "hsdp"
                ds, dr = _select_plane_aware_dp_sharding(
                    d, p.ep if w.experts > 0 else 1, new_fsdp, ctx.topology.planes, maximize_shard=False
                )
            elif _has_cap(caps, "fsdp.fsdp2"):
                new_fsdp = "fsdp2"
                ds, dr = _select_plane_aware_dp_sharding(
                    d, p.ep if w.experts > 0 else 1, new_fsdp, ctx.topology.planes, maximize_shard=True
                )
            else:
                ds, dr = p.dp_shard, p.dp_replicate
        else:
            ds, dr = p.dp_shard, p.dp_replicate
        new_p = replace(p, fsdp=new_fsdp, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]
        new_o = replace(
            o,
            alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else o.alloc_on_compute,
        )

    # Graph layer: enable compiled graph / GraphTrainer on TorchTitan-NPU when available
    new_g = g
    if fsir.framework == "torchtitan_npu" and g.mode == "eager":
        if _has_cap(caps, "graph.graph_trainer") and new_p.pp == 1:
            be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else (
                "inductor" if _has_cap(caps, "backend.inductor") else g.backend
            )
            new_g = replace(g, mode="graph_trainer", backend=be)  # type: ignore[arg-type]
            if _has_cap(caps, "opt.enable_passes"):
                new_o = replace(new_o, enable_passes=True, precompiled=False)
        elif _has_cap(caps, "graph.compile") and _has_cap(caps, "backend.inductor"):
            new_g = replace(g, mode="compile", backend="inductor")

    # Schedule layer: coalesce or pipeline microbatches cleanly while touching SchedIR
    probe = replace(fsir, parallel=new_p, graph=new_g, options=new_o)
    need_single_mb = (
        fsir.framework == "torchtitan_npu"
        and new_g.mode == "graph_trainer"
        and new_g.ep_overlap in ("fixed", "auto")
        and new_p.cp == 1
    )
    even_toks = fsir.framework == "torchtitan_npu" and new_g.ep_overlap in ("fixed", "auto")
    if need_single_mb:
        new_micro, new_accum = _choose_safe_micro_accum(
            probe, ctx, prefer_max_micro=True, target_min_accum=1, require_even_local_tokens=even_toks
        )
    elif s.accum > 1 and new_p.pp == 1:
        # Coalesce excess accumulation steps to amortize step-level gradient sync & increase GEMM arithmetic intensity
        new_micro, new_accum = _choose_safe_micro_accum(
            probe, ctx, prefer_max_micro=True, target_min_accum=1, require_even_local_tokens=even_toks
        )
    else:
        new_micro, new_accum = s.micro_tokens, s.accum

    new_sched_mode = s.schedule
    if new_p.pp > 1 and new_sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
        new_sched_mode = "1f1b"
    elif new_micro == s.micro_tokens and new_accum == s.accum and new_sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
        new_sched_mode = "1f1b"

    new_recomp = s.recompute
    if (
        new_recomp == "full"
        and "enable_selective_recompute_and_vopt" not in active_ops
        and _has_cap(caps, "recompute.none")
    ):
        cand_none = replace(
            probe,
            sched=replace(s, schedule=new_sched_mode, micro_tokens=new_micro, accum=new_accum, recompute="none"),  # type: ignore[arg-type]
        )
        if _estimate_rank_hbm_peak(cand_none, ctx) <= int(ctx.topology.hbm_bytes * 0.88):
            new_recomp = "none"

    new_s = replace(
        s,
        schedule=new_sched_mode,  # type: ignore[arg-type]
        micro_tokens=new_micro,
        accum=new_accum,
        recompute=new_recomp,  # type: ignore[arg-type]
    )
    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, options=new_o)


def _transform_varlen_thd_packing(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """2. enable_varlen_thd_packing: Eliminate varlen padding waste via THD packing & EOD mask reset (T03)."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    o = fsir.options
    w = fsir.workload
    d = p.dp_shard * p.dp_replicate

    # Parallel layer: enable sequence_parallel on TP > 1 for THD token sharding & plane-aligned FSDP
    new_fsdp = p.fsdp
    if d > 1 and new_fsdp == "none":
        if _has_cap(caps, "fsdp.fsdp2") and s.schedule != "dualpipev":
            new_fsdp = "fsdp2"
        elif fsir.framework == "mindspeed" and _has_cap(caps, "fsdp.custom") and s.schedule != "dualpipev":
            new_fsdp = "custom"
    ds, dr = _select_plane_aware_dp_sharding(
        d, p.ep if w.experts > 0 else 1, new_fsdp, ctx.topology.planes, maximize_shard=False
    )
    if (ds, dr, new_fsdp) == (p.dp_shard, p.dp_replicate, p.fsdp) and d > 1 and new_fsdp != "none":
        # Toggle between full shard and plane-local shard so ParallelIR reflects packed shard domain
        ds_alt, dr_alt = _select_plane_aware_dp_sharding(
            d, p.ep if w.experts > 0 else 1, new_fsdp, ctx.topology.planes, maximize_shard=True
        )
        if (ds_alt, dr_alt) != (ds, dr):
            ds, dr = ds_alt, dr_alt
        elif fsir.framework == "torchtitan_npu" and dr > 1 and _has_cap(caps, "fsdp.hsdp") and new_fsdp != "hsdp":
            new_fsdp = "hsdp"

    new_p = replace(p, fsdp=new_fsdp, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]

    rb_tag = "thd_varlen_eod_pack_v1"
    if fsir.framework == "mindspeed":
        new_o = replace(
            o,
            routing_bucket=rb_tag,
            sequence_parallel=True if (new_p.tp > 1 and _has_cap(caps, "opt.sequence_parallel")) else o.sequence_parallel,
            grouped_gemm=True if (w.experts > 0 and _has_cap(caps, "opt.grouped_gemm")) else o.grouped_gemm,
            hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else o.hccl_adaptive,
        )
        new_g = g
    else:
        new_g = g
        if new_g.mode == "eager" and _has_cap(caps, "graph.graph_trainer") and new_p.pp == 1:
            be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else "inductor"
            new_g = replace(g, mode="graph_trainer", backend=be)  # type: ignore[arg-type]
        new_o = replace(
            o,
            routing_bucket=rb_tag,
            enable_passes=True if (new_g.mode == "graph_trainer" and _has_cap(caps, "opt.enable_passes")) else o.enable_passes,
            alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else o.alloc_on_compute,
        )

    # Schedule layer: pack multiple variable-length microbatches into dense coalesced THD buffers
    probe = replace(fsir, parallel=new_p, graph=new_g, options=new_o)
    even_toks = fsir.framework == "torchtitan_npu" and new_g.ep_overlap in ("fixed", "auto")
    min_acc = max(1, 2 * new_p.pp - 1) if s.schedule == "dualpipev" else (2 if new_p.pp > 1 else 1)
    if fsir.framework == "torchtitan_npu" and new_g.mode == "graph_trainer" and new_g.ep_overlap in ("fixed", "auto") and new_p.cp == 1:
        min_acc = 1
    new_micro, new_accum = _choose_safe_micro_accum(
        probe, ctx, prefer_max_micro=True, target_min_accum=min_acc, require_even_local_tokens=even_toks
    )

    new_sched_mode = s.schedule
    if new_p.pp > 1 and new_sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
        new_sched_mode = "1f1b"
    elif new_micro == s.micro_tokens and new_accum == s.accum and new_sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
        new_sched_mode = "1f1b"

    new_recomp = s.recompute
    if (
        new_recomp == "full"
        and "enable_selective_recompute_and_vopt" not in active_ops
        and _has_cap(caps, "recompute.none")
    ):
        cand_none = replace(
            probe,
            sched=replace(s, schedule=new_sched_mode, micro_tokens=new_micro, accum=new_accum, recompute="none"),  # type: ignore[arg-type]
        )
        if _estimate_rank_hbm_peak(cand_none, ctx) <= int(ctx.topology.hbm_bytes * 0.88):
            new_recomp = "none"

    new_s = replace(
        s,
        schedule=new_sched_mode,  # type: ignore[arg-type]
        micro_tokens=new_micro,
        accum=new_accum,
        recompute=new_recomp,  # type: ignore[arg-type]
    )
    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, options=new_o)


def _transform_fused_ascend_kernels(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """3. enable_fused_ascend_kernels: Fuse RMSNorm + RoPE + SwiGLU + FlashAttention + GroupedGEMM/MegaMoE (T01/T02/T04)."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    c = fsir.comm
    o = fsir.options
    w = fsir.workload

    new_p = p
    new_s = s
    new_g = g
    new_c = c
    new_o = o

    # On joint multi-NPU graphs with unnecessary PP > 1 (e.g., T04 PP2-DP2 on 4 NPUs), collapse PP -> 1
    # into DP + FSDP sharding if workload divisibility and HBM budget safely allow it!
    if (
        new_p.pp > 1
        and "enable_rl_actor_rollout_disagg" not in active_ops
        and w.step_tokens % ((new_p.dp_shard * new_p.dp_replicate) * new_p.pp) == 0
    ):
        d_collapsed = (new_p.dp_shard * new_p.dp_replicate) * new_p.pp
        fsdp_cand = (
            "fsdp2"
            if _has_cap(caps, "fsdp.fsdp2")
            else ("custom" if (fsir.framework == "mindspeed" and _has_cap(caps, "fsdp.custom")) else new_p.fsdp)
        )
        ep_ok = (w.experts == 0) or (
            (d_collapsed * new_p.cp) % new_p.ep == 0
            and w.experts % new_p.ep == 0
        )
        if ep_ok:
            ds_c, dr_c = _select_plane_aware_dp_sharding(
                d_collapsed, new_p.ep if w.experts > 0 else 1, fsdp_cand, ctx.topology.planes, maximize_shard=True
            )
            p_cand = replace(
                new_p,
                pp=1,
                dp_shard=ds_c,
                dp_replicate=dr_c,
                fsdp=fsdp_cand,  # type: ignore[arg-type]
            )
            per_dp_c = w.step_tokens // d_collapsed
            m_cand = w.seq_len if (per_dp_c >= w.seq_len and per_dp_c % w.seq_len == 0) else per_dp_c
            a_cand = per_dp_c // m_cand
            s_cand = replace(
                new_s,
                schedule="serial",
                micro_tokens=m_cand,
                accum=a_cand,
                pipeline_stages=partition_layers(w.layers, 1),
            )
            probe_collapse = replace(fsir, sched=s_cand, parallel=p_cand, options=replace(new_o, chunks=()))
            if _estimate_rank_hbm_peak(probe_collapse, ctx) <= int(ctx.topology.hbm_bytes * 0.85):
                new_p = p_cand
                new_s = s_cand
                new_o = replace(new_o, chunks=())

    d_cur = new_p.dp_shard * new_p.dp_replicate

    if fsir.framework == "torchtitan_npu":
        # Check HMC MegaMoE eligibility (§4.1 + VirtualTrainingEnv on-chip UB+L1 SRAM ceiling check!)
        hmc_route_ok = True
        if ctx.profile.shapes and ctx.profile.shapes[0].route_capacity > 0 and w.experts > 0:
            per_dp_toks = w.step_tokens // max(1, d_cur)
            hmc_route_ok = (per_dp_toks * max(1, w.top_k)) <= (ctx.profile.shapes[0].route_capacity * max(1, new_p.ep))

        ub_per_core = (
            248 if (ctx.profile.aiv <= 64 and ctx.topology.arch == "950DT")
            else (256 if ctx.topology.arch == "950DT" else 192)
        ) * 1024
        sram_ceiling = (ub_per_core + 512 * 1024) * max(1, ctx.profile.aic)
        hmc_sram_ok = all(
            r.buffer_bytes <= sram_ceiling
            for r in ctx.profile.resources
            if r.op in ("hmc_mega_moe_fwd", "hmc_mega_moe_bwd")
        )

        can_hmc = (
            w.experts > 0
            and new_p.tp == 1
            and new_p.cp == 1
            and new_p.pp == 1
            and new_p.ep > 1
            and w.experts % new_p.ep == 0
            and new_s.dtype == "bf16"
            and _has_cap(caps, "comm.hmc")
            and _has_cap(caps, "graph.graph_trainer")
            and hmc_route_ok
            and hmc_sram_ok
        )
        be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else (
            "inductor" if _has_cap(caps, "backend.inductor") else new_g.backend
        )
        if can_hmc:
            new_c = replace(new_c, dispatcher="hmc")
            new_g = replace(new_g, mode="graph_trainer", backend=be, ep_overlap="off")  # type: ignore[arg-type]
            new_o = replace(
                new_o,
                enable_passes=True if _has_cap(caps, "opt.enable_passes") else new_o.enable_passes,
                precompiled=False,
                alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else new_o.alloc_on_compute,
            )
            # Upgrade FSDP mode on GraphTrainer HMC path (`hsdp` or `simple` when HBM allows)
            if d_cur > 1 and new_p.dp_replicate > 1 and _has_cap(caps, "fsdp.hsdp") and new_p.fsdp != "hsdp":
                new_p = replace(new_p, fsdp="hsdp")
            elif d_cur > 1 and _has_cap(caps, "fsdp.simple") and new_p.fsdp != "simple":
                cand_simple = replace(fsir, parallel=replace(new_p, fsdp="simple"), sched=new_s, options=new_o)
                if _estimate_rank_hbm_peak(cand_simple, ctx) <= int(ctx.topology.hbm_bytes * 0.85):
                    new_p = replace(new_p, fsdp="simple")
        else:
            if new_p.pp == 1 and _has_cap(caps, "graph.graph_trainer"):
                new_g = replace(new_g, mode="graph_trainer", backend=be)  # type: ignore[arg-type]
                new_o = replace(
                    new_o,
                    enable_passes=True if _has_cap(caps, "opt.enable_passes") else new_o.enable_passes,
                    alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else new_o.alloc_on_compute,
                )
            elif new_g.mode == "eager" and _has_cap(caps, "graph.compile") and _has_cap(caps, "backend.inductor"):
                new_g = replace(new_g, mode="compile", backend="inductor")
            if d_cur > 1 and new_p.dp_replicate > 1 and _has_cap(caps, "fsdp.hsdp") and new_p.fsdp != "hsdp":
                new_p = replace(new_p, fsdp="hsdp")
    else:
        # MindSpeed fused Ascend kernel lowering (FlashAttn + RMSNorm + RoPE + SwiGLU + GroupedGEMM + TP-MC2)
        use_sp = (new_p.tp > 1 and _has_cap(caps, "opt.sequence_parallel")) or new_o.sequence_parallel
        use_tp_mc2 = (
            new_p.tp > 1
            and use_sp
            and not new_o.moe_mc2
            and new_s.schedule != "dualpipev"
            and _has_cap(caps, "opt.tp_mc2")
        )
        use_gmm = (w.experts > 0 and _has_cap(caps, "opt.grouped_gemm")) or new_o.grouped_gemm
        new_o = replace(
            new_o,
            grouped_gemm=use_gmm,
            sequence_parallel=use_sp,
            tp_mc2=use_tp_mc2,
            hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
        )
        if new_p == p and d_cur > 1:
            if new_p.fsdp == "custom" and _has_cap(caps, "fsdp.fsdp2") and new_s.schedule != "dualpipev":
                ds_f, dr_f = _select_plane_aware_dp_sharding(
                    d_cur, new_p.ep if w.experts > 0 else 1, "fsdp2", ctx.topology.planes, maximize_shard=True
                )
                new_p = replace(new_p, fsdp="fsdp2", dp_shard=ds_f, dp_replicate=dr_f)
            elif new_p.fsdp == "none" and _has_cap(caps, "fsdp.fsdp2") and new_s.schedule != "dualpipev":
                ds_f, dr_f = _select_plane_aware_dp_sharding(
                    d_cur, new_p.ep if w.experts > 0 else 1, "fsdp2", ctx.topology.planes, maximize_shard=False
                )
                new_p = replace(new_p, fsdp="fsdp2", dp_shard=ds_f, dp_replicate=dr_f)

    # Coalesce microbatches on PP=1 for higher Cube GEMM occupancy
    probe = replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)
    even_toks = fsir.framework == "torchtitan_npu" and new_g.ep_overlap in ("fixed", "auto")
    min_acc = max(1, 2 * new_p.pp - 1) if new_s.schedule == "dualpipev" else (2 if new_p.pp > 1 else 1)
    if fsir.framework == "torchtitan_npu" and new_g.mode == "graph_trainer" and new_g.ep_overlap in ("fixed", "auto") and new_p.cp == 1:
        min_acc = 1
    new_micro, new_accum = _choose_safe_micro_accum(
        probe, ctx, prefer_max_micro=True, target_min_accum=min_acc, require_even_local_tokens=even_toks
    )
    new_sched_mode = new_s.schedule
    if new_p.pp > 1 and new_sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
        new_sched_mode = "1f1b"
    elif (
        new_s == s
        and new_micro == s.micro_tokens
        and new_accum == s.accum
        and new_sched_mode == "serial"
        and _has_cap(caps, "sched.1f1b")
    ):
        new_sched_mode = "1f1b"

    new_recomp = new_s.recompute
    if (
        new_recomp == "full"
        and "enable_selective_recompute_and_vopt" not in active_ops
        and _has_cap(caps, "recompute.none")
    ):
        cand_none = replace(
            probe,
            sched=replace(new_s, schedule=new_sched_mode, micro_tokens=new_micro, accum=new_accum, recompute="none"),  # type: ignore[arg-type]
        )
        if _estimate_rank_hbm_peak(cand_none, ctx) <= int(ctx.topology.hbm_bytes * 0.88):
            new_recomp = "none"

    new_s = replace(
        new_s,
        schedule=new_sched_mode,  # type: ignore[arg-type]
        micro_tokens=new_micro,
        accum=new_accum,
        recompute=new_recomp,  # type: ignore[arg-type]
    )
    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)


def _transform_graph_auto_ep_overlap(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """4. enable_graph_auto_ep_overlap: GraphTrainer Auto-Overlap + EP-Overlap / MindSpeed MoE Overlap + MC2."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    c = fsir.comm
    o = fsir.options
    w = fsir.workload

    new_p = p
    new_s = s
    new_g = g
    new_c = c
    new_o = o

    if fsir.framework == "torchtitan_npu":
        # TorchTitan-NPU GraphTrainer Auto-Overlap requires PP == 1 and EP > 1 for MoE
        if new_p.pp > 1 and w.step_tokens % ((new_p.dp_shard * new_p.dp_replicate) * new_p.pp) == 0:
            d_coll = (new_p.dp_shard * new_p.dp_replicate) * new_p.pp
            ds_c, dr_c = _select_plane_aware_dp_sharding(
                d_coll, new_p.ep if w.experts > 0 else 1, new_p.fsdp, ctx.topology.planes, maximize_shard=False
            )
            p_cand = replace(new_p, pp=1, dp_shard=ds_c, dp_replicate=dr_c)
            s_cand = replace(
                new_s,
                schedule="serial",
                micro_tokens=w.step_tokens // d_coll,
                accum=1,
                pipeline_stages=partition_layers(w.layers, 1),
            )
            if _estimate_rank_hbm_peak(replace(fsir, sched=s_cand, parallel=p_cand), ctx) <= int(ctx.topology.hbm_bytes * 0.88):
                new_p = p_cand
                new_s = s_cand
                new_o = replace(new_o, chunks=())

        d_cur = new_p.dp_shard * new_p.dp_replicate
        if w.experts > 0:
            plane0_cap = min((pl.group_size for pl in ctx.topology.planes), default=8) if ctx.topology.planes else 8
            ep_cands = [
                e for e in _divisors(w.experts)
                if e > 1 and d_cur % e == 0 and e <= max(8, plane0_cap)
            ]
            target_ep = ep_cands[-1] if ep_cands else new_p.ep
            fsdp_mode = "hsdp" if (d_cur > target_ep and _has_cap(caps, "fsdp.hsdp")) else (
                "fsdp2" if _has_cap(caps, "fsdp.fsdp2") else new_p.fsdp
            )
            ds, dr = _select_plane_aware_dp_sharding(d_cur, target_ep, fsdp_mode, ctx.topology.planes, maximize_shard=False)
            if new_p.tp == 1 and new_p.cp == 1 and new_p.mesh == "tt_expert" and ds % target_ep != 0:
                ds, dr = _factor_dp(d_cur, target_ep, fsdp_mode)
            new_p = replace(new_p, ep=target_ep, fsdp=fsdp_mode, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]

            # Prefer DeepEP AllToAllV when supported and route_capacity allows, else AllToAll
            per_dp_toks = w.step_tokens // max(1, d_cur)
            deepep_ok = (
                _has_cap(caps, "comm.deepep")
                and target_ep > 1
                and (
                    not ctx.profile.shapes
                    or ctx.profile.shapes[0].route_capacity == 0
                    or (per_dp_toks * max(1, w.top_k)) <= (ctx.profile.shapes[0].route_capacity * target_ep)
                )
            )
            new_disp = "deepep" if deepep_ok else "alltoall"
            new_c = replace(new_c, dispatcher=new_disp)  # type: ignore[arg-type]

        be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else (
            "inductor" if _has_cap(caps, "backend.inductor") else "inductor"
        )
        if new_p.pp == 1 and _has_cap(caps, "graph.graph_trainer"):
            ep_ov = "auto" if (w.experts > 0 and new_p.ep > 1) else "off"
            cp_ov = bool(new_p.cp > 1)
            new_g = replace(new_g, mode="graph_trainer", backend=be, ep_overlap=ep_ov, cp_overlap=cp_ov)  # type: ignore[arg-type]
            new_o = replace(
                new_o,
                enable_passes=True if _has_cap(caps, "opt.enable_passes") else new_o.enable_passes,
                precompiled=False,
                alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else new_o.alloc_on_compute,
            )
            if ep_ov == "auto" and new_p.cp == 1:
                per_dp_tok = w.step_tokens // max(1, d_cur)
                new_s = replace(new_s, micro_tokens=per_dp_tok, accum=1)
        if new_s == s and new_s.schedule == "serial" and _has_cap(caps, "sched.1f1b"):
            new_s = replace(new_s, schedule="1f1b")
    else:
        # MindSpeed MoE AllToAll Overlap / DualPipeV FB-Overlap / Dense TP-MC2
        d_cur = new_p.dp_shard * new_p.dp_replicate
        if w.experts > 0:
            plane0_cap = min((pl.group_size for pl in ctx.topology.planes), default=8) if ctx.topology.planes else 8
            ep_cands = [
                e for e in _divisors(w.experts)
                if e > 1 and (d_cur * new_p.cp) % e == 0 and e <= max(16, plane0_cap)
            ]
            target_ep = new_p.ep
            if target_ep <= 1 and ep_cands:
                target_ep = ep_cands[-1]
            elif len(ep_cands) >= 2 and target_ep == ep_cands[-1] and new_p == p and ep_cands[-2] >= 4:
                # Keep intra-plane EP when already optimal, or upgrade FSDP to FSDP2 so ParallelIR advances
                pass

            new_fsdp = new_p.fsdp
            if d_cur > 1 and new_fsdp in ("none", "custom") and _has_cap(caps, "fsdp.fsdp2") and new_s.schedule != "dualpipev":
                new_fsdp = "fsdp2"
            ds, dr = _select_plane_aware_dp_sharding(d_cur, target_ep, new_fsdp, ctx.topology.planes, maximize_shard=False)
            new_p = replace(new_p, ep=target_ep, etp=1, fsdp=new_fsdp, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]

            disp = new_c.dispatcher if new_c.dispatcher in ("alltoall", "alltoall_seq") else "alltoall"
            new_c = replace(new_c, dispatcher=disp)  # type: ignore[arg-type]
            if _has_cap(caps, "opt.moe_overlap") and _has_cap(caps, "opt.grouped_gemm") and target_ep > 1:
                new_o = replace(
                    new_o,
                    grouped_gemm=True,
                    moe_overlap=True,
                    moe_mc2=False,
                    tp_extend_ep=False if disp == "alltoall" else (new_p.tp > 1),
                    async_permute=True if (disp == "alltoall_seq" and _has_cap(caps, "opt.async_permute")) else new_o.async_permute,
                    hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
                )
            elif _has_cap(caps, "opt.moe_mc2") and new_p.etp == 1:
                new_o = replace(
                    new_o,
                    grouped_gemm=True if _has_cap(caps, "opt.grouped_gemm") else new_o.grouped_gemm,
                    moe_mc2=True,
                    moe_overlap=False,
                    tp_mc2=False,
                    tp_extend_ep=False,
                    hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
                )
        else:
            # Dense MindSpeed: enable TP + Sequence Parallel + Ascend MC2 if TP > 1, or FSDP2 + adaptive HCCL
            use_sp = (new_p.tp > 1 and _has_cap(caps, "opt.sequence_parallel")) or new_o.sequence_parallel
            use_tp_mc2 = (
                new_p.tp > 1
                and use_sp
                and new_s.schedule != "dualpipev"
                and _has_cap(caps, "opt.tp_mc2")
            )
            new_fsdp = "fsdp2" if (d_cur > 1 and _has_cap(caps, "fsdp.fsdp2") and new_s.schedule != "dualpipev") else new_p.fsdp
            ds, dr = _select_plane_aware_dp_sharding(d_cur, 1, new_fsdp, ctx.topology.planes, maximize_shard=True)
            new_p = replace(new_p, fsdp=new_fsdp, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]
            new_o = replace(
                new_o,
                sequence_parallel=use_sp,
                tp_mc2=use_tp_mc2,
                hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
            )

        probe = replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)
        if (
            new_p.pp > 1
            and w.layers >= 2 * new_p.pp
            and new_s.accum >= 2 * new_p.pp - 1
            and new_p.cp == 1
            and new_p.fsdp != "custom"
            and not new_o.tp_mc2
            and not new_o.chunks
            and _has_cap(caps, "sched.dualpipev")
        ):
            new_s = replace(new_s, schedule="dualpipev")
            if _has_cap(caps, "opt.dw_detach"):
                new_o = replace(new_o, dw_detach=True)
        else:
            min_acc = 2 if new_p.pp > 1 else 1
            new_micro, new_accum = _choose_safe_micro_accum(probe, ctx, prefer_max_micro=True, target_min_accum=min_acc)
            sched_mode = "1f1b" if (new_p.pp > 1 and new_s.schedule == "serial" and _has_cap(caps, "sched.1f1b")) else new_s.schedule
            if sched_mode == "serial" and new_micro == s.micro_tokens and new_accum == s.accum and _has_cap(caps, "sched.1f1b"):
                sched_mode = "1f1b"
            new_s = replace(new_s, schedule=sched_mode, micro_tokens=new_micro, accum=new_accum)  # type: ignore[arg-type]

    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)


def _transform_selective_recompute_and_vopt(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """5. enable_selective_recompute_and_vopt: Free HBM via selective SAC + VirtualOptimizer/FSDP to upscale micro-batch."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    o = fsir.options
    w = fsir.workload

    new_recomp = "selective" if _has_cap(caps, "recompute.selective") else s.recompute
    new_p = p
    new_o = o
    new_g = g

    if fsir.framework == "torchtitan_npu":
        use_vopt = (
            s.optimizer in ("adam", "adamw")
            and _has_cap(caps, "opt.virtual_optimizer")
        )
        new_o = replace(
            new_o,
            virtual_optimizer=True if use_vopt else new_o.virtual_optimizer,
            alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else new_o.alloc_on_compute,
        )
    else:
        new_o = replace(
            new_o,
            hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
            grouped_gemm=True if (w.experts > 0 and _has_cap(caps, "opt.grouped_gemm")) else new_o.grouped_gemm,
        )

    # Check if memory-forced PP > 1 can now collapse to PP = 1 thanks to selective SAC + VOpt / FSDP sharding!
    if (
        new_p.pp > 1
        and "enable_rl_actor_rollout_disagg" not in active_ops
        and w.step_tokens % ((new_p.dp_shard * new_p.dp_replicate) * new_p.pp) == 0
    ):
        d_coll = (new_p.dp_shard * new_p.dp_replicate) * new_p.pp
        fsdp_c = (
            "fsdp2"
            if _has_cap(caps, "fsdp.fsdp2")
            else ("custom" if (fsir.framework == "mindspeed" and _has_cap(caps, "fsdp.custom")) else new_p.fsdp)
        )
        ep_ok = (w.experts == 0) or ((d_coll * new_p.cp) % new_p.ep == 0 and w.experts % new_p.ep == 0)
        if ep_ok:
            ds_c, dr_c = _select_plane_aware_dp_sharding(
                d_coll, new_p.ep if w.experts > 0 else 1, fsdp_c, ctx.topology.planes, maximize_shard=True
            )
            p_cand = replace(new_p, pp=1, dp_shard=ds_c, dp_replicate=dr_c, fsdp=fsdp_c)  # type: ignore[arg-type]
            per_dp_c = w.step_tokens // d_coll
            min_tok = max(1, new_p.tp * new_p.cp)
            smallest_m = next((d for d in _divisors(per_dp_c) if d >= min_tok), per_dp_c)
            s_cand = replace(
                s,
                schedule="serial",
                recompute=new_recomp,  # type: ignore[arg-type]
                micro_tokens=smallest_m,
                accum=per_dp_c // smallest_m,
                pipeline_stages=partition_layers(w.layers, 1),
            )
            if _estimate_rank_hbm_peak(replace(fsir, sched=s_cand, parallel=p_cand, options=replace(new_o, chunks=())), ctx) <= int(ctx.topology.hbm_bytes * 0.88):
                new_p = p_cand
                new_o = replace(new_o, chunks=())

    # Maximize DP sharding to shrink per-rank resident optimizer & gradient memory
    d_cur = new_p.dp_shard * new_p.dp_replicate
    if d_cur > 1:
        fsdp_target = new_p.fsdp
        if fsdp_target in ("none", "custom", "simple") and _has_cap(caps, "fsdp.fsdp2") and s.schedule != "dualpipev":
            fsdp_target = "fsdp2"
        elif fsdp_target == "none" and fsir.framework == "mindspeed" and _has_cap(caps, "fsdp.custom") and s.schedule != "dualpipev":
            fsdp_target = "custom"
        ds_max, dr_max = _select_plane_aware_dp_sharding(
            d_cur, new_p.ep if w.experts > 0 else 1, fsdp_target, ctx.topology.planes, maximize_shard=True
        )
        new_p = replace(new_p, fsdp=fsdp_target, dp_shard=ds_max, dp_replicate=dr_max)  # type: ignore[arg-type]

    if fsir.framework == "torchtitan_npu" and new_p.pp == 1 and new_g.mode == "eager" and _has_cap(caps, "graph.graph_trainer"):
        be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else "inductor"
        new_g = replace(new_g, mode="graph_trainer", backend=be)  # type: ignore[arg-type]
        if _has_cap(caps, "opt.enable_passes"):
            new_o = replace(new_o, enable_passes=True, precompiled=False)

    # Upscale micro_tokens to the largest HBM-safe divisor unlocked by freed memory!
    probe = replace(
        fsir,
        sched=replace(s, recompute=new_recomp, pipeline_stages=partition_layers(w.layers, new_p.pp)),  # type: ignore[arg-type]
        parallel=new_p,
        graph=new_g,
        options=new_o,
    )
    even_toks = fsir.framework == "torchtitan_npu" and new_g.ep_overlap in ("fixed", "auto")
    min_acc = max(1, 2 * new_p.pp - 1) if s.schedule == "dualpipev" else (2 if new_p.pp > 1 else 1)
    if fsir.framework == "torchtitan_npu" and new_g.mode == "graph_trainer" and new_g.ep_overlap in ("fixed", "auto") and new_p.cp == 1:
        min_acc = 1
    new_micro, new_accum = _choose_safe_micro_accum(
        probe, ctx, prefer_max_micro=True, target_min_accum=min_acc, require_even_local_tokens=even_toks
    )
    sched_mode = "serial" if (new_p.pp == 1 and s.schedule in ("1f1b", "dualpipev")) else (
        "1f1b" if (new_p.pp > 1 and s.schedule == "serial" and _has_cap(caps, "sched.1f1b")) else s.schedule
    )
    new_s = replace(
        s,
        schedule=sched_mode,  # type: ignore[arg-type]
        micro_tokens=new_micro,
        accum=new_accum,
        recompute=new_recomp,  # type: ignore[arg-type]
        pipeline_stages=partition_layers(w.layers, new_p.pp),
    )
    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, options=new_o)


def _transform_rl_actor_rollout_disagg(fsir: FSIR, ctx: RunContext, active_ops: Set[str]) -> FSIR:
    """6. enable_rl_actor_rollout_disagg: Disaggregate Actor/Rollout with async streaming pipeline (R02/R03)."""
    caps = set(ctx.profile.capabilities)
    p = fsir.parallel
    s = fsir.sched
    g = fsir.graph
    c = fsir.comm
    o = fsir.options
    w = fsir.workload

    new_p = p
    new_s = s
    new_g = g
    new_c = c
    new_o = replace(o, routing_bucket="rl_actor_rollout_disagg_async_v1")
    d_cur = new_p.dp_shard * new_p.dp_replicate

    if new_p.pp > 1:
        # Multi-subworld disaggregated Actor/Rollout pipeline (e.g., R02/R03 2-stage colocated/serial ping-pong -> async pipeline)
        balanced_stages = partition_layers(w.layers, new_p.pp)
        ro = _disagg_rank_order(new_p.world_size, new_p.pp, ctx.topology.planes)
        per_dp = w.step_tokens // max(1, d_cur)

        can_dualpipev = (
            fsir.framework == "mindspeed"
            and _has_cap(caps, "sched.dualpipev")
            and w.layers >= 2 * new_p.pp
            and new_p.cp == 1
            and not new_o.tp_mc2
        )
        if can_dualpipev:
            # Ensure fsdp != 'custom' per DualPipeV §4.1 rule
            fsdp_dpv = "fsdp2" if (d_cur > 1 and _has_cap(caps, "fsdp.fsdp2")) else (
                "none" if new_p.fsdp == "custom" else new_p.fsdp
            )
            ds_d, dr_d = _select_plane_aware_dp_sharding(
                d_cur, new_p.ep if w.experts > 0 else 1, fsdp_dpv, ctx.topology.planes, maximize_shard=False
            )
            new_p = replace(new_p, fsdp=fsdp_dpv, dp_shard=ds_d, dp_replicate=dr_d, rank_order=ro)  # type: ignore[arg-type]
            # Pick accum >= max(2*pp - 1, 4*pp) via finer trajectory streaming chunks to crush pipeline bubbles!
            min_dpv_acc = max(2 * new_p.pp - 1, 4 * new_p.pp)
            divs = [tok for tok in _divisors(per_dp) if tok >= max(1, new_p.tp * new_p.cp)]
            streaming_cands = [
                tok for tok in divs
                if (per_dp // tok) >= min_dpv_acc and (per_dp // tok) <= 16
                and (tok % w.seq_len == 0 or per_dp < w.seq_len * min_dpv_acc)
            ]
            if not streaming_cands:
                streaming_cands = [tok for tok in divs if (per_dp // tok) >= (2 * new_p.pp - 1) and (per_dp // tok) <= 16]
            if streaming_cands:
                chosen_m = streaming_cands[-1]
                chosen_a = per_dp // chosen_m
                new_s = replace(
                    new_s,
                    schedule="dualpipev",
                    micro_tokens=chosen_m,
                    accum=chosen_a,
                    pipeline_stages=balanced_stages,
                )
                new_o = replace(
                    new_o,
                    chunks=(),
                    dw_detach=True if _has_cap(caps, "opt.dw_detach") else new_o.dw_detach,
                    hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
                )
            else:
                can_dualpipev = False

        if not can_dualpipev:
            # Fine-grained 1F1B asynchronous trajectory streaming across Actor & Rollout stages
            fsdp_1f1b = (
                "fsdp2"
                if (d_cur > 1 and _has_cap(caps, "fsdp.fsdp2"))
                else new_p.fsdp
            )
            ds_f, dr_f = _select_plane_aware_dp_sharding(
                d_cur, new_p.ep if w.experts > 0 else 1, fsdp_1f1b, ctx.topology.planes, maximize_shard=False
            )
            new_p = replace(new_p, fsdp=fsdp_1f1b, dp_shard=ds_f, dp_replicate=dr_f, rank_order=ro)  # type: ignore[arg-type]
            divs = [tok for tok in _divisors(per_dp) if tok >= max(1, new_p.tp * new_p.cp)]
            target_acc = max(4 * new_p.pp, 8)
            stream_cands = [tok for tok in divs if 4 <= (per_dp // tok) <= target_acc]
            chosen_m = stream_cands[0] if stream_cands else (divs[0] if divs else new_s.micro_tokens)
            chosen_a = max(1, per_dp // max(1, chosen_m))
            sched_1f1b = "1f1b" if _has_cap(caps, "sched.1f1b") else new_s.schedule
            new_s = replace(
                new_s,
                schedule=sched_1f1b,  # type: ignore[arg-type]
                micro_tokens=chosen_m,
                accum=chosen_a,
                pipeline_stages=balanced_stages,
            )

        # Strip colocated full-recompute penalty once Actor & Rollout sub-worlds are disaggregated!
        if new_s.recompute == "full" and "enable_selective_recompute_and_vopt" not in active_ops:
            probe_nr = replace(fsir, sched=replace(new_s, recompute="none"), parallel=new_p, options=new_o)
            if _has_cap(caps, "recompute.none") and _estimate_rank_hbm_peak(probe_nr, ctx) <= int(ctx.topology.hbm_bytes * 0.88):
                new_s = replace(new_s, recompute="none")
            elif _has_cap(caps, "recompute.selective"):
                new_s = replace(new_s, recompute="selective")
    else:
        # PP == 1: Asynchronous in-flight Actor/Rollout disaggregation via HSDP/FSDP2 sub-world islands + Anticipatory/Overlap
        if fsir.framework == "torchtitan_npu":
            fsdp_mode = "hsdp" if (d_cur > 1 and new_p.dp_replicate > 1 and _has_cap(caps, "fsdp.hsdp")) else (
                "fsdp2" if (d_cur > 1 and _has_cap(caps, "fsdp.fsdp2")) else new_p.fsdp
            )
            ds, dr = _select_plane_aware_dp_sharding(
                d_cur, new_p.ep if w.experts > 0 else 1, fsdp_mode, ctx.topology.planes, maximize_shard=False
            )
            if (ds, dr, fsdp_mode) == (p.dp_shard, p.dp_replicate, p.fsdp) and d_cur > 1 and _has_cap(caps, "fsdp.hsdp"):
                fsdp_mode = "hsdp"
            new_p = replace(new_p, fsdp=fsdp_mode, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]
            be = "npugraph_ex" if _has_cap(caps, "backend.npugraph_ex") else "inductor"
            if _has_cap(caps, "graph.graph_trainer"):
                ep_ov = "auto" if (w.experts > 0 and new_p.ep > 1 and new_c.dispatcher != "hmc") else new_g.ep_overlap
                new_g = replace(new_g, mode="graph_trainer", backend=be, ep_overlap=ep_ov)  # type: ignore[arg-type]
            new_o = replace(
                new_o,
                anticipatory=True if _has_cap(caps, "opt.anticipatory") else new_o.anticipatory,
                alloc_on_compute=True if _has_cap(caps, "opt.alloc_on_compute") else new_o.alloc_on_compute,
                enable_passes=True if (new_g.mode == "graph_trainer" and _has_cap(caps, "opt.enable_passes")) else new_o.enable_passes,
                precompiled=False,
            )
        else:
            fsdp_mode = "fsdp2" if (d_cur > 1 and _has_cap(caps, "fsdp.fsdp2")) else new_p.fsdp
            ds, dr = _select_plane_aware_dp_sharding(
                d_cur, new_p.ep if w.experts > 0 else 1, fsdp_mode, ctx.topology.planes, maximize_shard=False
            )
            if (ds, dr, fsdp_mode) == (p.dp_shard, p.dp_replicate, p.fsdp) and d_cur > 1:
                ds_a, dr_a = _select_plane_aware_dp_sharding(
                    d_cur, new_p.ep if w.experts > 0 else 1, fsdp_mode, ctx.topology.planes, maximize_shard=True
                )
                ds, dr = ds_a, dr_a
            new_p = replace(new_p, fsdp=fsdp_mode, dp_shard=ds, dp_replicate=dr)  # type: ignore[arg-type]
            use_ovlp = (
                w.experts > 0
                and new_p.ep > 1
                and not new_o.moe_mc2
                and new_c.dispatcher in ("alltoall", "alltoall_seq")
                and _has_cap(caps, "opt.moe_overlap")
                and _has_cap(caps, "opt.grouped_gemm")
            )
            new_o = replace(
                new_o,
                grouped_gemm=True if (w.experts > 0 and _has_cap(caps, "opt.grouped_gemm")) else new_o.grouped_gemm,
                moe_overlap=True if use_ovlp else new_o.moe_overlap,
                hccl_adaptive=True if _has_cap(caps, "opt.hccl_adaptive") else new_o.hccl_adaptive,
            )

        probe = replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)
        even_toks = fsir.framework == "torchtitan_npu" and new_g.ep_overlap in ("fixed", "auto")
        new_micro, new_accum = _choose_safe_micro_accum(
            probe, ctx, prefer_max_micro=True, target_min_accum=1, require_even_local_tokens=even_toks
        )
        sched_mode = new_s.schedule
        if new_micro == s.micro_tokens and new_accum == s.accum and sched_mode == "serial" and _has_cap(caps, "sched.1f1b"):
            sched_mode = "1f1b"
        new_recomp = new_s.recompute
        if new_recomp == "full" and "enable_selective_recompute_and_vopt" not in active_ops and _has_cap(caps, "recompute.none"):
            cand_nr = replace(
                probe,
                sched=replace(new_s, schedule=sched_mode, micro_tokens=new_micro, accum=new_accum, recompute="none"),  # type: ignore[arg-type]
            )
            if _estimate_rank_hbm_peak(cand_nr, ctx) <= int(ctx.topology.hbm_bytes * 0.88):
                new_recomp = "none"
        new_s = replace(
            new_s,
            schedule=sched_mode,  # type: ignore[arg-type]
            micro_tokens=new_micro,
            accum=new_accum,
            recompute=new_recomp,  # type: ignore[arg-type]
        )

    return replace(fsir, sched=new_s, parallel=new_p, graph=new_g, comm=new_c, options=new_o)


_DISPATCH_TABLE = {
    "enable_dist_opt_overlap": _transform_dist_opt_overlap,
    "enable_varlen_thd_packing": _transform_varlen_thd_packing,
    "enable_fused_ascend_kernels": _transform_fused_ascend_kernels,
    "enable_graph_auto_ep_overlap": _transform_graph_auto_ep_overlap,
    "enable_selective_recompute_and_vopt": _transform_selective_recompute_and_vopt,
    "enable_rl_actor_rollout_disagg": _transform_rl_actor_rollout_disagg,
}


def _diff_five_layers(before: FSIR, after: FSIR) -> Tuple[Layer, ...]:
    touched: List[Layer] = []
    if before.sched != after.sched:
        touched.append("sched")
    if before.parallel != after.parallel:
        touched.append("parallel")
    if before.graph != after.graph:
        touched.append("graph")
    if before.comm != after.comm or before.options != after.options:
        touched.append("comm")
    if before.kir != after.kir:
        touched.append("kir")
    return tuple(ly for ly in LAYERS if ly in touched) or ("graph",)


def _finalize_structural_closure(
    base_fsir: FSIR,
    staged_fsir: FSIR,
    active_ops: Set[str],
    ctx: RunContext,
) -> Tuple[FSIR, Tuple[Issue, ...]]:
    """Synthesize canonical 5-layer execution DAG, apply Comm/KIR/Graph lowering, and verify fixed-point rebuild."""
    parent_fb_flops = _parent_cluster_fwd_bwd_flops(base_fsir)

    # Preserve immutable experiment identity & math contracts unconditionally
    staged = replace(
        staged_fsir,
        schema=base_fsir.schema,
        phase=base_fsir.phase,
        framework=base_fsir.framework,
        revision=base_fsir.revision,
        profile=base_fsir.profile,
        topology_id=base_fsir.topology_id,
        workload=base_fsir.workload,
        sched=replace(
            staged_fsir.sched,
            optimizer=base_fsir.sched.optimizer,
            dtype=base_fsir.sched.dtype,
        ),
    )

    if "ascend_infra_bench" in ctx.profile.rules:
        from .shadow_workloads import case_for
        case = case_for(ctx.profile)
        # Honour launch ownership in Fixed tasks. Keep the sharded optimizer
        # when changing compute kernels. It owns Adam state and bucket ordering.
        if case.code in ("T01", "T02", "T03", "T05"):
            staged = replace(staged, parallel=base_fsir.parallel, sched=base_fsir.sched)
        elif staged.parallel.dp_shard > 1 and staged.framework == "mindspeed":
            staged = replace(staged, parallel=replace(staged.parallel, fsdp="custom"))
            if staged.parallel.pp > 1 and staged.parallel.pp == base_fsir.parallel.pp:
                # Retain 1F1B depth during fusion. The separate microbatch
                # operator explores the throughput / bubble tradeoff.
                staged = replace(staged, sched=base_fsir.sched)

    # Step 1: Run canonical rebuild over sched/parallel/graph/comm to form exact canonical DAG skeleton
    rb1 = rebuild(staged, ("sched", "parallel", "graph", "comm"), ctx)
    synthesized = _synthesize_execution_layers(
        rb1.fsir,
        ctx.profile,
        preserve_kir_metrics=False,
        planes=ctx.topology.planes,
    )

    # Step 2: Apply conflict-free CommIR lowering, FLOP-conserving KIR lowering, and GraphIR passes
    ordered_active = [op for op in STRUCTURAL_OPERATORS if op in active_ops]
    tuned_ops = _tune_comm_ops_conflict_free(synthesized, ctx, active_ops)
    tuned_kirs = _lower_kir_leaves(synthesized, ctx, active_ops, parent_fb_flops)
    tuned_passes = _compose_graph_passes(synthesized, ordered_active)

    lowered = replace(
        synthesized,
        schema=base_fsir.schema,
        phase=base_fsir.phase,
        framework=base_fsir.framework,
        revision=base_fsir.revision,
        profile=base_fsir.profile,
        topology_id=base_fsir.topology_id,
        workload=base_fsir.workload,
        graph=replace(synthesized.graph, passes=tuned_passes),
        comm=replace(synthesized.comm, ops=tuned_ops),
        kir=tuned_kirs,
    )

    # Step 3: Verify leaf-preserving closure (`dirty=("kir", "comm")` keeps `preserve_kir=True` & `keep_comm_nl=True`)
    rb2 = rebuild(lowered, ("kir", "comm"), ctx)
    final_fsir = replace(
        rb2.fsir,
        schema=base_fsir.schema,
        phase=base_fsir.phase,
        framework=base_fsir.framework,
        revision=base_fsir.revision,
        profile=base_fsir.profile,
        topology_id=base_fsir.topology_id,
        workload=base_fsir.workload,
        graph=replace(rb2.fsir.graph, passes=tuned_passes),
    )
    issues = tuple(dict.fromkeys((*rb1.issues, *rb2.issues)))
    return final_fsir, issues


def apply_structural(
    fsir: Union[FSIR, Candidate],
    operator: str,
    ctx: RunContext,
) -> Change:
    """Apply a five-layer structural transform to `fsir` and return a rebuilt, V0/V1-ready `Change`."""
    op_name = str(operator).strip()
    if op_name not in _DISPATCH_TABLE:
        raise ValueError(f"unknown structural operator: {operator}")

    if isinstance(fsir, Candidate):
        base_fsir = fsir.fsir
        parent_ids: Tuple[str, ...] = (fsir.genome.genome_id,)
    elif isinstance(fsir, FSIR):
        base_fsir = fsir
        parent_ids = (fsir_id(base_fsir),)
    else:
        raise TypeError("fsir must be an FSIR or Candidate instance")

    # Preserve algebraic/safety defects on invalid input FSIRs without masking hard V0/V1 gates
    d_in = base_fsir.parallel.dp_shard * base_fsir.parallel.dp_replicate
    if (
        base_fsir.parallel.world_size != ctx.topology.world_size
        or d_in * base_fsir.parallel.tp * base_fsir.parallel.pp * base_fsir.parallel.cp != base_fsir.parallel.world_size
        or base_fsir.workload.step_tokens != base_fsir.sched.micro_tokens * d_in * base_fsir.sched.accum
    ):
        rb_invalid = rebuild(base_fsir, ("sched", "parallel"), ctx)
        return Change(
            fsir=base_fsir,
            parent_ids=parent_ids,
            operator=op_name,
            touched=rb_invalid.touched,
            issues=rb_invalid.issues,
        )

    prior_active = set(active_transforms(base_fsir))
    # Resolve intentional dispatcher choice when toggling between HMC MegaMoE and external Auto-EP-Overlap on TT
    combined_active = set(prior_active)
    combined_active.add(op_name)

    handler = _DISPATCH_TABLE[op_name]
    staged = handler(base_fsir, ctx, combined_active)
    final_fsir, issues = _finalize_structural_closure(base_fsir, staged, combined_active, ctx)
    touched = _diff_five_layers(base_fsir, final_fsir)

    return Change(
        fsir=final_fsir,
        parent_ids=parent_ids,
        operator=op_name,
        touched=touched,
        issues=issues,
    )


def reapply_active_transforms(fsir: FSIR, ctx: RunContext) -> FSIR:
    """Re-apply all active structural transforms on `fsir` after an external structural edit or transfer."""
    ops = active_transforms(fsir)
    if not ops:
        return fsir
    cur = fsir
    for op_name in ops:
        cur = apply_structural(cur, op_name, ctx).fsir
    return cur


def _build_mindspeed_patch_section(
    fsir: FSIR,
    active_ops: Sequence[str],
    adapter_patch: Optional[Patch],
) -> Dict[str, Any]:
    p, s, w, c, o = fsir.parallel, fsir.sched, fsir.workload, fsir.comm, fsir.options
    d = max(1, p.dp_shard * p.dp_replicate)
    mbs = max(1, s.micro_tokens // max(1, w.seq_len))
    gbs = mbs * d * s.accum

    cli_args: List[str] = (
        list(adapter_patch.argv)
        if (adapter_patch is not None and fsir.framework == "mindspeed" and adapter_patch.argv)
        else [
            "--seq-length",
            str(w.seq_len),
            "--micro-batch-size",
            str(mbs),
            "--global-batch-size",
            str(gbs),
            "--num-layers",
            str(w.layers),
            "--hidden-size",
            str(w.hidden),
            "--num-attention-heads",
            str(w.heads),
            "--tensor-model-parallel-size",
            str(p.tp),
            "--pipeline-model-parallel-size",
            str(p.pp),
            "--context-parallel-size",
            str(p.cp),
            "--optimizer",
            "adam" if s.optimizer == "adamw" else s.optimizer,
            "--bf16" if s.dtype == "bf16" else ("--fp16" if s.dtype == "fp16" else "--fp32"),
        ]
    )

    if "--optimizer" in cli_args and s.optimizer == "adamw":
        cli_args[cli_args.index("--optimizer") + 1] = "adam"

    def add_flag(*tokens: str) -> None:
        if tokens and tokens[0] not in cli_args:
            cli_args.extend(tokens)

    features: List[str] = [
        "mindspeed.features_manager.megatron_basic.megatron_basic.MegatronBasicFeature",
    ]
    hooks: List[Dict[str, str]] = []
    env_map: Dict[str, str] = {
        "HCCL_BUFFSIZE": "256" if (o.hccl_adaptive or active_ops) else "128",
        "HCCL_ALG_CONFIG_FILE": "hccl_tuner_config.json",
    }

    # The custom DAG uses post-update all-gather (distributed Adam),
    # not per-layer pre-forward parameter gathers. Match both arms.
    if p.fsdp == "custom" and p.dp_shard > 1:
        add_flag("--use-distributed-optimizer")
    if "enable_dist_opt_overlap" in active_ops:
        add_flag("--overlap-grad-reduce")
        add_flag("--overlap-param-gather")
        add_flag("--hccl-group-buffer-adaptive")
        if p.fsdp == "fsdp2":
            add_flag("--use-torch-fsdp2")
            add_flag("--fsdp2-config-path", "configs/fsdp2_default.yaml")
            features.append(
                "mindspeed.features_manager.distributed.torch_fully_sharded_data_parallel.TorchFullyShardedDataParallelFeature"
            )
        features.append("mindspeed.features_manager.hccl_buffer.hccl_buffer_adaptive.HcclBufferAdaptiveFeature")
        hooks.extend(
            [
                {
                    "target": "megatron.core.distributed.distributed_data_parallel.DistributedDataParallel.start_param_sync",
                    "replacement": "mindspeed.core.optimizer.fix_duplicate_allgather.start_param_sync",
                    "transform": "enable_dist_opt_overlap",
                },
                {
                    "target": "megatron.core.optimizer.distrib_optimizer.DistributedOptimizer.step_with_ready_grads",
                    "replacement": "mindspeed.core.optimizer.fix_duplicate_allgather.step_with_ready_grads_distrib_opti_wrapper",
                    "transform": "enable_dist_opt_overlap",
                },
            ]
        )

    if "enable_varlen_thd_packing" in active_ops:
        add_flag("--reset-attention-mask")
        # Positions and loss masks remain owned by the original dataset.
        add_flag("--use-flash-attn")
        if p.cp > 1:
            add_flag("--variable-seq-lengths")
        features.append(
            "mindspeed.features_manager.transformer.flash_attention.reset_attention_mask_feature.ResetAttentionMaskFeature"
        )
        hooks.extend(
            [
                {
                    "target": "megatron.core.datasets.gpt_dataset.GPTDataset.__getitem__",
                    "replacement": "mindspeed.core.transformer.flash_attention.reset_attention_mask.utils.eod_gptdataset_getitem",
                    "transform": "enable_varlen_thd_packing",
                },
                {
                    "target": "megatron.core.models.common.embeddings.rotary_pos_embedding._apply_rotary_pos_emb_thd",
                    "replacement": "mindspeed.core.transformer.flash_attention.reset_attention_mask.adaptor.apply_rotary_pos_emb_thd",
                    "transform": "enable_varlen_thd_packing",
                },
                {
                    "target": "megatron.core.transformer.attention.Attention.forward",
                    "replacement": "mindspeed.core.transformer.flash_attention.reset_attention_mask.adaptor.attention_forward",
                    "transform": "enable_varlen_thd_packing",
                },
            ]
        )

    if "enable_fused_ascend_kernels" in active_ops:
        add_flag("--use-flash-attn")
        add_flag("--sparse-mode", "2")
        add_flag("--use-fused-rmsnorm")
        add_flag("--position-embedding-type", "rope")
        add_flag("--use-fused-rotary-pos-emb")
        add_flag("--use-fused-swiglu")
        if w.experts > 0:
            add_flag("--moe-grouped-gemm")
            features.append("mindspeed.features_manager.fusions.grouped_matmul.GroupedMatmulFeature")
        if p.tp > 1:
            add_flag("--sequence-parallel")
            if o.tp_mc2 or fsir.framework != "mindspeed":
                add_flag("--use-ascend-mc2")
                features.append("mindspeed.features_manager.tensor_parallel.mc2.MC2Feature")
        features.extend(
            [
                "mindspeed.features_manager.transformer.flash_attention.fusion_attention_v1_feature.FusionAttentionFeature",
                "mindspeed.features_manager.fusions.fused_rope.FusedRoPEFeature",
                "mindspeed.features_manager.fusions.fused_bias_swiglu.FusedSwigluFeature",
            ]
        )
        hooks.extend(
            [
                {
                    "target": "megatron.core.transformer.dot_product_attention.DotProductAttention.forward",
                    "replacement": "mindspeed.core.transformer.flash_attention.flash_attention.adaptor.dot_product_attention_forward_impl",
                    "transform": "enable_fused_ascend_kernels",
                },
                {
                    "target": "megatron.core.models.common.embeddings.rope_utils.apply_rotary_pos_emb",
                    "replacement": "mindspeed.core.fusions.fused_rope.apply_rotary_pos_emb",
                    "transform": "enable_fused_ascend_kernels",
                },
                {
                    "target": "megatron.core.fusions.fused_bias_swiglu.SwiGLUFunction",
                    "replacement": "mindspeed.core.fusions.fused_bias_swiglu.SwiGLUFunction",
                    "transform": "enable_fused_ascend_kernels",
                },
                {
                    "target": "megatron.core.models.gpt.gpt_layer_specs.LNImpl",
                    "replacement": "mindspeed.core.megatron_basic.megatron_basic.PTNorm",
                    "transform": "enable_fused_ascend_kernels",
                },
            ]
        )

    if "enable_graph_auto_ep_overlap" in active_ops:
        if w.experts > 0 and p.ep > 1:
            add_flag("--moe-grouped-gemm")
            if o.moe_mc2:
                add_flag("--moe-alltoall-mc2")
                features.append("mindspeed.features_manager.moe.moe_alltoall_mc2.MoEAlltoAllMC2Feature")
            elif s.schedule == "dualpipev":
                add_flag("--schedules-method", "dualpipev")
                add_flag("--dualpipev-dw-detach")
                add_flag("--moe-fb-overlap")
                features.extend(
                    [
                        "mindspeed.features_manager.pipeline_parallel.dualpipev_feature.DualpipeVFeature",
                        "mindspeed.features_manager.moe.fb_overlap.MoEFwdBwdOverlapFeature",
                    ]
                )
                hooks.append(
                    {
                        "target": "megatron.core.models.gpt.moe_module_specs.get_moe_module_spec",
                        "replacement": "mindspeed.core.transformer.moe.moe_feature.fb_overlap.adaptor.get_moe_module_spec_wrapper",
                        "transform": "enable_graph_auto_ep_overlap",
                    }
                )
            else:
                add_flag("--moe-alltoall-overlap-comm")
                features.append("mindspeed.features_manager.moe.moe_alltoall_overlap.MoEAlltoAllOverLapFeature")
                hooks.append(
                    {
                        "target": "megatron.core.transformer.moe.moe_layer.MoELayer",
                        "replacement": ("mindspeed.core.transformer.moe.moe_feature.adaptor."
                                        + ("MindSpeedAlltoAllSeqOverlapMoeLayerAdaptor"
                                           if fsir.comm.dispatcher == "alltoall_seq"
                                           else "MindSpeedAlltoAllOverlapMoeLayerAdaptor")),
                        "transform": "enable_graph_auto_ep_overlap",
                    }
                )
        elif p.tp > 1:
            add_flag("--sequence-parallel")
            add_flag("--use-ascend-mc2")
            features.append("mindspeed.features_manager.tensor_parallel.mc2.MC2Feature")

    if "enable_selective_recompute_and_vopt" in active_ops:
        add_flag("--recompute-granularity", "selective")
        add_flag("--recompute-activation-function")
        add_flag("--recompute-norm")
        if s.optimizer in ("adam", "adamw"):
            add_flag("--virtual-optimizer", "all")
            features.append("mindspeed.features_manager.optimizer.virtual_optimizer.VirtualOptimizerFeature")
            hooks.append(
                {
                    "target": "mindspeed.core.optimizer.adamw.AdamW.step",
                    "replacement": "mindspeed.core.optimizer.virtual_optimizer.adaptor.virtual_optimizer_step",
                    "transform": "enable_selective_recompute_and_vopt",
                }
            )
        features.extend(
            [
                "mindspeed.features_manager.recompute.activation_function.RecomputeActivationFeature",
                "mindspeed.features_manager.recompute.norm_function.RecomputeNormFeature",
            ]
        )

    if "enable_rl_actor_rollout_disagg" in active_ops:
        # The RL driver owns the role pools. MindSpeed multimodal
        # pipeline scheduling does not implement actor/rollout handoff.
        hooks.append({
            "target": "host_actor_rollout_driver",
            "replacement": "autotango.training.structural_hooks.RolloutHandoff.exchange",
            "transform": "enable_rl_actor_rollout_disagg",
        })

    sources = [
        encode(src)
        for op_name in active_ops
        for src in STRUCTURAL_SPECS[op_name].mindspeed_sources
    ]
    return {
        "framework": "mindspeed",
        "revision": MINDSPEED_REV,
        "role": "native" if fsir.framework == "mindspeed" else "cross_framework_equivalent",
        "cli_args": cli_args,
        "env": env_map,
        "features": list(dict.fromkeys(features)),
        "python_hooks": hooks,
        "sources": sources,
    }


def _build_torchtitan_patch_section(
    fsir: FSIR,
    active_ops: Sequence[str],
    adapter_patch: Optional[Patch],
) -> Dict[str, Any]:
    p, s, w, g, c, o = fsir.parallel, fsir.sched, fsir.workload, fsir.graph, fsir.comm, fsir.options
    use_hmc = c.dispatcher == "hmc"
    use_auto_ovlp = (
        g.ep_overlap == "auto"
        or ("enable_graph_auto_ep_overlap" in active_ops and w.experts > 0 and p.ep > 1 and not use_hmc)
    )
    pass_pipeline = (
        "mutation-functionalization+npu_auto_overlap"
        if use_auto_ovlp
        else "mutation-functionalization"
    )
    if g.cp_overlap and p.cp > 1:
        pass_pipeline = pass_pipeline + "+cp_overlap"

    env_map: Dict[str, str] = {"HCCL_ALG_CONFIG_FILE": "hccl_tuner_config.json"}
    if use_auto_ovlp:
        env_map["TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER"] = "1"
        env_map["TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER"] = "0"
    if o.alloc_on_compute or any(
        k in active_ops
        for k in (
            "enable_dist_opt_overlap",
            "enable_fused_ascend_kernels",
            "enable_graph_auto_ep_overlap",
            "enable_selective_recompute_and_vopt",
            "enable_rl_actor_rollout_disagg",
        )
    ):
        env_map["TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM"] = "1"

    if adapter_patch is not None and fsir.framework == "torchtitan_npu":
        for pair in adapter_patch.env:
            env_map[pair.name] = pair.value

    python_hooks: List[str] = []
    if use_auto_ovlp:
        python_hooks.extend(
            [
                "torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.auto_overlap.enable_npu_auto_overlap",
                "torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.npu_moe_auto_scheduler.NpuMoeAutoOverlapScheduler",
            ]
        )
    if use_hmc:
        python_hooks.append("torchtitan_npu.override.common.hmc_megamoe.MegaMoeRoutedExperts")
    elif c.dispatcher == "deepep":
        python_hooks.append("torchtitan_npu.override.common.token_dispatcher.AscDeepEPTokenDispatcher")
    elif c.dispatcher == "moonep":
        python_hooks.extend(
            [
                "torchtitan_npu.override.common.token_dispatcher.AscMoonEPTokenDispatcher",
                "torchtitan_npu.override.common.moonep.MoonEPExpertsTransform",
            ]
        )
    if "enable_dist_opt_overlap" in active_ops:
        python_hooks.append("torchtitan_npu.patches.torch.distributed.fsdp")
    if "enable_selective_recompute_and_vopt" in active_ops or o.virtual_optimizer:
        python_hooks.append("torchtitan_npu.override.common.optimizer._NovaSwapAdamW")
    if "enable_rl_actor_rollout_disagg" in active_ops or o.anticipatory:
        python_hooks.append(
            "torchtitan_npu.extensions.experiment.anticipatory_routing.config.validate_anticipatory_config"
        )

    cfg_fn = (
        "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_hmc_megamoe"
        if use_hmc
        else "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5"
    )
    recipe_overrides: Dict[str, Any] = {
        "training": {
            "num_tokens_per_microbatch_per_dp_rank": s.micro_tokens,
            "num_tokens_per_train_step": w.step_tokens,
            "dtype": s.dtype,
            "allow_hf32": True,
            "varlen_thd_packing": "enable_varlen_thd_packing" in active_ops,
            "reset_eod_attention_mask": (
                "enable_varlen_thd_packing" in active_ops or "enable_rl_actor_rollout_disagg" in active_ops
            ),
        },
        "parallelism": {
            "data_parallel_shard_degree": p.dp_shard,
            "data_parallel_replicate_degree": p.dp_replicate,
            "tensor_parallel_degree": p.tp,
            "pipeline_parallel_degree": p.pp,
            "context_parallel_degree": p.cp,
            "expert_parallel_degree": p.ep,
            "fsdp_mode": p.fsdp if p.fsdp != "custom" else "fsdp2",
            "async_grad_rs_ag_overlap": "enable_dist_opt_overlap" in active_ops,
        },
        "compile": {
            "mode": "graph_trainer",
            "backend": g.backend if g.backend != "none" else "npugraph_ex",
            "enable_passes": True,
            "pass_pipeline": pass_pipeline,
            "ep_overlap": "auto" if use_auto_ovlp else ("off" if use_hmc else g.ep_overlap),
            "cp_overlap": bool(g.cp_overlap and p.cp > 1),
            "fused_rmsnorm_rope_swiglu_fa": "enable_fused_ascend_kernels" in active_ops,
        },
        "memory_and_optimizer": {
            "activation_remat": "selective" if "enable_selective_recompute_and_vopt" in active_ops else s.recompute,
            "save_block_ops_level": 3 if "enable_selective_recompute_and_vopt" in active_ops else 0,
            "virtual_optimizer": bool(
                o.virtual_optimizer
                or ("enable_selective_recompute_and_vopt" in active_ops and s.optimizer in ("adam", "adamw"))
            ),
            "alloc_on_compute": True,
        },
        "rl_disaggregation": {
            "enabled": "enable_rl_actor_rollout_disagg" in active_ops,
            "actor_rollout_async_pipeline": "enable_rl_actor_rollout_disagg" in active_ops,
            "anticipatory_scheduling": bool(o.anticipatory or "enable_rl_actor_rollout_disagg" in active_ops),
            "routing_bucket": o.routing_bucket,
        },
    }

    sources = [
        encode(src)
        for op_name in active_ops
        for src in STRUCTURAL_SPECS[op_name].torchtitan_sources
    ]
    return {
        "framework": "torchtitan_npu",
        "revision": TORCHTITAN_REV,
        "role": "native" if fsir.framework == "torchtitan_npu" else "cross_framework_equivalent",
        "argv": [
            "--module",
            "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4",
            "--config",
            cfg_fn,
        ],
        "env": env_map,
        "recipe_overrides": recipe_overrides,
        "overlay_function": "autotango.training.launch.overlay_graph_trainer",
        "requires_host_recipe": True,
        "example_recipe_only": True,
        "python_hooks": list(dict.fromkeys(python_hooks)),
        "sources": sources,
    }


def structural_patches(fsir: FSIR, ctx: RunContext) -> Dict[str, Any]:
    """Emit a JSON-compatible, `safe_payload`-verified multi-framework structural patch bundle.

    Includes:
    1. MindSpeed CLI arguments, `MindSpeedFeaturesManager` classes, and `register_patch` Python hooks.
    2. TorchTitan-NPU GraphTrainer `pass_pipeline`, typed recipe overrides, env vars, and Python hooks.
    3. Validated HCCL Tuner JSON (`hccl_tuner_config.json`) with first-hit readback verification.
    4. Native `Patch` lowering record and 5-layer conservation audit summary.
    """
    active_ops = active_transforms(fsir)
    impl = get_adapter(fsir.framework)
    adapter_patch: Optional[Patch] = None
    readback_exact = False
    try:
        cand_patch = impl.lower(fsir, ctx)
        adapter_patch = cand_patch
        if cand_patch.status == "ready":
            rb = impl.readback(cand_patch, ctx)
            readback_exact = fsir_id(rb) == fsir_id(fsir)
    except ValueError:
        adapter_patch = None

    tuner_cfg = emit_tuner(fsir.comm.ops, ctx.profile)
    tuner_digest = digest(tuner_cfg)
    tuner_hits_verified = True
    for op in fsir.comm.ops:
        if op.kind == "p2p":
            continue
        matched, modified, _ = simulate_tuner_first_hit(
            tuner_cfg, op.kind, ranks=next(len(g.ranks) for g in fsir.parallel.groups if g.id == op.group),
            nbytes=op.bytes, dtype=op.dtype
        )
        if not matched or modified <= 0:
            tuner_hits_verified = False
            break

    if adapter_patch is not None and adapter_patch.status == "ready" and adapter_patch.tuner_id is None:
        adapter_patch = replace(adapter_patch, tuner_id=tuner_digest)

    cluster_fb_flops = _parent_cluster_fwd_bwd_flops(fsir)
    d_way = fsir.parallel.dp_shard * fsir.parallel.dp_replicate

    payload: Dict[str, Any] = {
        "schema": "autotango.structural_patches.v4_1",
        "fsir_id": fsir_id(fsir),
        "framework": fsir.framework,
        "revision": fsir.revision,
        "profile": fsir.profile,
        "topology_id": fsir.topology_id,
        "active_transforms": list(active_ops),
        "hardware_validation": "required",
        "host_adapters": {
            "packed_attention": "autotango.training.structural_hooks.packed_attention",
            "hybrid_document_reset": "autotango.training.structural_hooks.packed_forward",
            "rollout_handoff": "autotango.training.structural_hooks.RolloutHandoff.exchange",
        },
        "target_benchmarks": list(
            dict.fromkeys(
                bench
                for op_name in active_ops
                for bench in STRUCTURAL_SPECS[op_name].target_benchmarks
            )
        ),
        "adapter_patch": encode(adapter_patch) if adapter_patch is not None else None,
        "readback_exact": readback_exact,
        "mindspeed": _build_mindspeed_patch_section(fsir, active_ops, adapter_patch),
        "torchtitan_npu": _build_torchtitan_patch_section(fsir, active_ops, adapter_patch),
        "hccl_tuner": {
            "tuner_id": tuner_digest,
            "first_hit_verified": tuner_hits_verified,
            "required_env": {
                "HCCL_ALG_CONFIG_FILE": "hccl_tuner_config.json",
                "HCCL_ALG_TUNER_PLUGIN": "libhccl_alg_tuner_plugin.so",
            },
            "config": tuner_cfg,
        },
        "five_layer_summary": {
            "sched": {
                "schedule": fsir.sched.schedule,
                "micro_tokens": fsir.sched.micro_tokens,
                "accum": fsir.sched.accum,
                "recompute": fsir.sched.recompute,
                "stages": len(fsir.sched.pipeline_stages),
            },
            "parallel": {
                "world_size": fsir.parallel.world_size,
                "dp_shard": fsir.parallel.dp_shard,
                "dp_replicate": fsir.parallel.dp_replicate,
                "tp": fsir.parallel.tp,
                "pp": fsir.parallel.pp,
                "cp": fsir.parallel.cp,
                "ep": fsir.parallel.ep,
                "fsdp": fsir.parallel.fsdp,
                "groups": len(fsir.parallel.groups),
            },
            "graph": {
                "mode": fsir.graph.mode,
                "backend": fsir.graph.backend,
                "ep_overlap": fsir.graph.ep_overlap,
                "cp_overlap": fsir.graph.cp_overlap,
                "passes": list(fsir.graph.passes),
                "nodes": len(fsir.graph.nodes),
            },
            "comm": {
                "dispatcher": fsir.comm.dispatcher,
                "ops": len(fsir.comm.ops),
                "engines": sorted({o.engine for o in fsir.comm.ops}),
                "algorithms": sorted({o.algorithm for o in fsir.comm.ops}),
            },
            "kir": {
                "leaves": len(fsir.kir),
                "fused_internal_comm": sum(len(k.internal_comm) for k in fsir.kir),
                "total_hbm_traffic_bytes": sum(k.hbm_bytes for k in fsir.kir),
            },
        },
        "invariants": {
            "step_tokens": fsir.workload.step_tokens,
            "conserved_batch_tokens": fsir.sched.micro_tokens * d_way * fsir.sched.accum == fsir.workload.step_tokens,
            "useful_flops": fsir.workload.useful_flops,
            "cluster_fwd_bwd_flops": cluster_fb_flops,
            "effective_flops_conserved": cluster_fb_flops >= fsir.workload.useful_flops,
            "document_leaks": None,
            "required_document_leaks": 0,
        },
    }
    return safe_payload(payload)  # type: ignore[return-value]


__all__ = [
    "STRUCTURAL_OPERATORS",
    "STRUCTURAL_SPECS",
    "StructuralTransformSpec",
    "active_transforms",
    "apply_structural",
    "reapply_active_transforms",
    "structural_patches",
]
