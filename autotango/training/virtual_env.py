"""Chip-to-System virtual training environment with shared host-device timeline and memory scanline."""
from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .calibration import Sim2RealCalibrationMemory, make_calibration_bucket, size_bucket
from .contracts import (
    FSIR,
    Event,
    Group,
    Issue,
    KIR,
    Metrics,
    Node,
    Op,
    Profile,
    Resource,
    Result,
    Shape,
    Topology,
    VM,
    digest,
    fsir_id,
)
from .hccl_vm_ext import (
    HCCLVMBridge,
    Launch,
    Transfer,
    _tarjan_cycles,
    check_collectives,
    plan_collective,
)
from .ports import Candidate, RunContext, Simulation
from .topology import UnreachableRouteError, link_capacity_bytes_s, validate_topology


@dataclass(frozen=True)
class ComponentNode:
    """Recursive hardware component node for Chip-to-System modeling."""

    name: str
    count: int
    role: Optional[str] = None
    capacity_bytes: int = 0
    rate_per_sec: int = 0
    setup_ns: int = 0
    children: Tuple[ComponentNode, ...] = ()


@dataclass(frozen=True)
class ChipToSystemComponentTree:
    """Hierarchical Chip -> Host -> Interconnect hardware model derived from Profile and Topology."""

    root: ComponentNode
    arch: str
    world_size: int
    aic_cores: int
    aiv_cores: int
    cube_peak_flops_s: int
    vector_peak_flops_s: int
    hbm_capacity_bytes: int
    hbm_bandwidth_bytes_s: int
    l2_capacity_bytes: int
    l2_bandwidth_bytes_s: int
    ub_capacity_bytes: int
    l1_capacity_bytes: int
    host_dma_bytes_s: int
    host_launch_ns: int
    ai_cpu_submit_ns: int
    ccu_sched_ns: int
    ccu_ms_ns: int
    synthetic_ideal: bool

    @classmethod
    def build(cls, profile: Profile, topo: Topology) -> ChipToSystemComponentTree:
        is_950 = topo.arch == "950DT"
        # Detect zero-overhead ideal synthetic profiles (such as Architecture §2.2 `synthetic2`).
        all_zero_shapes = all(
            (
                s.params_bytes == 0
                and s.grads_bytes == 0
                and s.optimizer_bytes == 0
                and s.activation_bytes == 0
                and s.saved_bytes == 0
            )
            for s in profile.shapes
        )
        synthetic_ideal = (
            profile.launch_ns == 0
            and profile.reserve_bytes == 0
            and all_zero_shapes
            and profile.aic == 1
            and profile.aiv == 1
        )

        l2_cap = 0 if synthetic_ideal else (128 * 1024 * 1024 if is_950 else 192 * 1024 * 1024)
        l2_bw = topo.hbm_bytes_s if synthetic_ideal else max(topo.hbm_bytes_s * 2, 4_500_000_000_000 if is_950 else 3_400_000_000_000)
        ub_cap = (248 if profile.aiv <= 64 and is_950 else 256 if is_950 else 192) * 1024
        l1_cap = 512 * 1024

        if synthetic_ideal or profile.aiv < 8 or topo.peak_flops_s < 10_000_000_000_000:
            vec_peak = topo.peak_flops_s
        else:
            vec_peak = min(topo.peak_flops_s, max(topo.peak_flops_s // 8, 47_000_000_000_000 if is_950 else 24_000_000_000_000))

        # Host-Device PCIe5 / UB-Host DMA link rate for optimizer swap & activation offload.
        dma_bw = topo.hbm_bytes_s if synthetic_ideal else min(topo.hbm_bytes_s // 4, 128_000_000_000 if is_950 else 64_000_000_000)
        dma_bw = max(1_000_000_000, dma_bw)

        base_launch = profile.launch_ns
        ai_cpu_ns = 0 if base_launch == 0 else max(base_launch, 2500)
        ccu_sched_ns = 0 if base_launch == 0 else max(200, base_launch // 4)
        ccu_ms_ns = 0 if base_launch == 0 else max(80, base_launch // 10)

        chip = ComponentNode(
            name=f"npu_chip_{topo.arch}",
            count=topo.world_size,
            children=(
                ComponentNode("cube_cluster", profile.aic, role="aic_cube", rate_per_sec=topo.peak_flops_s),
                ComponentNode("vector_cluster", profile.aiv, role="aiv_vector", rate_per_sec=vec_peak),
                ComponentNode("ai_cpu_ctrl", 1, role="ai_cpu", setup_ns=ai_cpu_ns),
                ComponentNode("ccu_sched_ctrl", 1, role="ccu_sched", setup_ns=ccu_sched_ns),
                ComponentNode("ccu_ms_ctrl", 1, role="ccu_ms", setup_ns=ccu_ms_ns),
                ComponentNode("onchip_ub", profile.aiv, role="l1_ub_sram", capacity_bytes=ub_cap),
                ComponentNode("onchip_l1", profile.aic, role="l1_ub_sram", capacity_bytes=l1_cap),
                ComponentNode("l2_cache", 1, role="l2_cache", capacity_bytes=l2_cap, rate_per_sec=l2_bw),
                ComponentNode(
                    "hbm_memory",
                    1,
                    role="hbm",
                    capacity_bytes=topo.hbm_bytes,
                    rate_per_sec=topo.hbm_bytes_s,
                ),
            ),
        )
        host = ComponentNode(
            name="host_complex",
            count=topo.world_size,
            children=(
                ComponentNode("host_dispatch", 1, role="host_dispatch", setup_ns=base_launch),
                ComponentNode("host_device_dma", 1, role="host_dma", rate_per_sec=dma_bw),
            ),
        )
        fabric = ComponentNode(
            name="interconnect_fabric",
            count=len(topo.planes),
            children=tuple(
                ComponentNode(
                    name=f"netlayer_{pl.netlayer}_{pl.kind}",
                    count=topo.world_size // pl.group_size,
                    role="net_plane",
                    rate_per_sec=pl.bytes_s,
                    setup_ns=pl.alpha_ns,
                )
                for pl in topo.planes
            ),
        )
        root = ComponentNode(
            name=f"system_{topo.topology_id}",
            count=1,
            children=(chip, host, fabric),
        )
        return cls(
            root=root,
            arch=topo.arch,
            world_size=topo.world_size,
            aic_cores=profile.aic,
            aiv_cores=profile.aiv,
            cube_peak_flops_s=topo.peak_flops_s,
            vector_peak_flops_s=vec_peak,
            hbm_capacity_bytes=topo.hbm_bytes,
            hbm_bandwidth_bytes_s=topo.hbm_bytes_s,
            l2_capacity_bytes=l2_cap,
            l2_bandwidth_bytes_s=l2_bw,
            ub_capacity_bytes=ub_cap,
            l1_capacity_bytes=l1_cap,
            host_dma_bytes_s=dma_bw,
            host_launch_ns=base_launch,
            ai_cpu_submit_ns=ai_cpu_ns,
            ccu_sched_ns=ccu_sched_ns,
            ccu_ms_ns=ccu_ms_ns,
            synthetic_ideal=synthetic_ideal,
        )


class StatefulL2CacheSimulator:
    """Per-rank stateful LRU L2 cache traffic solver tracking hit, miss, and dirty writeback bytes."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = max(0, capacity_bytes)
        self._lines: OrderedDict[str, Tuple[int, bool]] = OrderedDict()
        self._used_bytes: int = 0

    def access(self, key: str, nbytes: int, is_write: bool) -> Tuple[int, int, int]:
        """Simulate an L2 access of `nbytes`, returning `(hit_bytes, miss_bytes, writeback_bytes)`."""
        if nbytes <= 0 or self.capacity_bytes <= 0:
            return 0, max(0, nbytes), 0
        if nbytes > self.capacity_bytes:
            # Working set exceeds L2 replacement window: streaming miss + evict dirty lines.
            wb = sum(sz for sz, dirty in self._lines.values() if dirty)
            self._lines.clear()
            self._used_bytes = 0
            return 0, nbytes, wb

        if key in self._lines:
            prev_sz, prev_dirty = self._lines.pop(key)
            self._used_bytes -= prev_sz
            hit = min(prev_sz, nbytes)
            miss = max(0, nbytes - hit)
            wb = 0
            while self._used_bytes + nbytes > self.capacity_bytes and self._lines:
                _, (ev_sz, ev_dirty) = self._lines.popitem(last=False)
                self._used_bytes -= ev_sz
                if ev_dirty:
                    wb += ev_sz
            self._lines[key] = (nbytes, prev_dirty or is_write)
            self._used_bytes += nbytes
            return hit, miss, wb

        wb = 0
        while self._used_bytes + nbytes > self.capacity_bytes and self._lines:
            _, (ev_sz, ev_dirty) = self._lines.popitem(last=False)
            self._used_bytes -= ev_sz
            if ev_dirty:
                wb += ev_sz
        self._lines[key] = (nbytes, is_write)
        self._used_bytes += nbytes
        return 0, nbytes, wb


@dataclass(frozen=True)
class MemoryHold:
    """Logical HBM allocation action attached to a Task (`acquire` on start or `release` on end)."""

    alloc_id: str
    bytes: int
    category: str


@dataclass(frozen=True)
class Task:
    """Expanded per-rank execution unit on the Shared Host-Device Timeline."""

    task_id: str
    event_id: str
    node_id: str
    rank: int
    stage: int
    microbatch: int
    stream: str
    phase: str
    kind: str  # 'compute' | 'comm' | 'other'
    predecessors: Tuple[str, ...]
    flops: int
    hbm_traffic_bytes: int
    dma_bytes: int
    launch_ns: int
    req_aic: int
    req_aiv: int
    efficiency: float
    is_pure_vector: bool
    group_id: Optional[str] = None
    netlayer: Optional[int] = None
    payload_bytes: int = 0
    comm_op: Optional[Op] = None
    collective_key: Optional[str] = None
    launches: Tuple[Launch, ...] = ()
    transfers: Tuple[Transfer, ...] = ()
    acquires_on_start: Tuple[MemoryHold, ...] = ()
    releases_on_end: Tuple[str, ...] = ()
    cache_read_keys: Tuple[Tuple[str, int], ...] = ()
    cache_write_keys: Tuple[Tuple[str, int], ...] = ()
    static_resident_bytes: int = 0


@dataclass
class _LiveAlloc:
    alloc_id: str
    bytes: int
    category: str
    start_ns: int
    ref_count: int = 1


class RankMemoryLedger:
    """Per-rank white-box HBM allocator with `allocation_id` alias dedup and multi-stream refcounting."""

    def __init__(self, static_bytes: int, budget_bytes: int) -> None:
        self.static_bytes = max(0, static_bytes)
        self.budget_bytes = budget_bytes
        self.dynamic_bytes = 0
        self.peak_bytes = self.static_bytes
        self.peak_node_id: Optional[str] = None
        self._live: Dict[str, _LiveAlloc] = {}
        self.category_peaks: Dict[str, int] = {"static": self.static_bytes}

    @property
    def current_bytes(self) -> int:
        return self.static_bytes + self.dynamic_bytes

    def acquire(self, hold: MemoryHold, now_ns: int, node_id: str) -> int:
        if hold.bytes <= 0:
            return self.current_bytes
        existing = self._live.get(hold.alloc_id)
        if existing is not None:
            # Alias deduplication: keep max size if resized, increment active consumer count.
            if hold.bytes > existing.bytes:
                delta = hold.bytes - existing.bytes
                existing.bytes = hold.bytes
                self.dynamic_bytes += delta
            existing.ref_count += 1
        else:
            self._live[hold.alloc_id] = _LiveAlloc(
                alloc_id=hold.alloc_id,
                bytes=hold.bytes,
                category=hold.category,
                start_ns=now_ns,
                ref_count=1,
            )
            self.dynamic_bytes += hold.bytes

        cur = self.current_bytes
        if cur > self.peak_bytes:
            self.peak_bytes = cur
            self.peak_node_id = node_id
        cat_sum = sum(a.bytes for a in self._live.values() if a.category == hold.category)
        if cat_sum > self.category_peaks.get(hold.category, 0):
            self.category_peaks[hold.category] = cat_sum
        return cur

    def release(self, alloc_id: str) -> int:
        existing = self._live.get(alloc_id)
        if existing is None:
            return self.current_bytes
        existing.ref_count -= 1
        if existing.ref_count <= 0:
            self.dynamic_bytes = max(0, self.dynamic_bytes - existing.bytes)
            del self._live[alloc_id]
        return self.current_bytes


@dataclass(frozen=True)
class StageMemoryEstimate:
    """Per-stage sharded static and dynamic white-box memory quantities per rank."""

    static_resident_bytes: int
    params_sharded_bytes: int
    grads_sharded_bytes: int
    optimizer_resident_bytes: int
    optimizer_swap_bytes: int
    fsdp_unsharded_param_bytes: int
    fsdp_unsharded_grad_bytes: int
    saved_activation_per_mb: int
    transient_activation_bytes: int
    route_capacity_tokens: int


def _compute_stage_memory(
    fsir: FSIR,
    profile: Profile,
    stage_idx: int,
) -> StageMemoryEstimate:
    if stage_idx < len(fsir.sched.pipeline_stages):
        layer_ids = fsir.sched.pipeline_stages[stage_idx]
    else:
        layer_ids = ()

    shapes_by_layer = {s.layer: s for s in profile.shapes}
    default_shape = profile.shapes[0] if profile.shapes else Shape(0, 0, 0, 0, 0, 0, 1, 0)
    stage_shapes = [shapes_by_layer.get(lid, default_shape) for lid in layer_ids]
    if not stage_shapes and profile.shapes and len(fsir.sched.pipeline_stages) == 1:
        stage_shapes = list(profile.shapes)

    par = fsir.parallel
    opts = fsir.options
    tp = max(1, par.tp)
    cp = max(1, par.cp)
    eff_ep = (tp * par.ep) if opts.tp_extend_ep else max(1, par.ep)
    eff_etp = 1 if opts.tp_extend_ep else max(1, par.etp)
    dp_shard = max(1, par.dp_shard) if par.fsdp != "none" else 1
    exp_shard = max(1, opts.expert_shard) if opts.expert_shard is not None else dp_shard

    has_experts = fsir.workload.experts > 0
    expert_frac = 0.72 if has_experts else 0.0
    dense_frac = 1.0 - expert_frac

    total_sharded_params = 0
    total_sharded_grads = 0
    total_sharded_opt = 0
    max_layer_opt = 0
    total_unsharded_tp_params = 0
    total_unsharded_tp_grads = 0
    total_saved = 0
    max_transient_act = 0
    min_route_cap = 0

    for sh in stage_shapes:
        dense_p = int(math.ceil((sh.params_bytes * dense_frac) / tp))
        exp_p = int(math.ceil((sh.params_bytes * expert_frac) / max(1, eff_ep * eff_etp)))
        tp_ep_params = dense_p + exp_p

        dense_g = int(math.ceil((sh.grads_bytes * dense_frac) / tp))
        exp_g = int(math.ceil((sh.grads_bytes * expert_frac) / max(1, eff_ep * eff_etp)))
        tp_ep_grads = dense_g + exp_g

        dense_o = int(math.ceil((sh.optimizer_bytes * dense_frac) / (tp * dp_shard)))
        exp_o = int(math.ceil((sh.optimizer_bytes * expert_frac) / max(1, eff_ep * eff_etp * exp_shard)))
        layer_opt = dense_o + exp_o

        sharded_p = int(math.ceil(dense_p / dp_shard)) + int(math.ceil(exp_p / exp_shard))
        sharded_g = int(math.ceil(dense_g / dp_shard)) + int(math.ceil(exp_g / exp_shard))

        total_sharded_params += sharded_p
        total_sharded_grads += sharded_g
        total_sharded_opt += layer_opt
        max_layer_opt = max(max_layer_opt, layer_opt)
        total_unsharded_tp_params += max(0, tp_ep_params - sharded_p)
        total_unsharded_tp_grads += max(0, tp_ep_grads - sharded_g)

        # Token & sequence-parallel scaling relative to template Shape.local_tokens.
        sp_div = (tp * cp) if opts.sequence_parallel else cp
        local_toks = max(1, int(math.ceil(fsir.sched.micro_tokens / float(sp_div))))
        base_toks = max(1, sh.local_tokens)
        tok_scale = float(local_toks) / float(base_toks)
        if not opts.sequence_parallel and tp > 1:
            # Without sequence_parallel, LayerNorm/dropout boundaries remain TP-replicated.
            tp_act_factor = 0.35 + 0.65 / float(tp)
        else:
            tp_act_factor = 1.0

        scaled_act = int(math.ceil(sh.activation_bytes * tok_scale * tp_act_factor))
        scaled_saved = int(math.ceil(sh.saved_bytes * tok_scale * tp_act_factor))
        max_transient_act = max(max_transient_act, scaled_act)
        total_saved += scaled_saved
        if sh.route_capacity > 0:
            min_route_cap = sh.route_capacity if min_route_cap == 0 else min(min_route_cap, sh.route_capacity)

    if fsir.sched.recompute == "selective":
        saved_per_mb = int(math.ceil(total_saved * 0.45))
    elif fsir.sched.recompute == "full":
        saved_per_mb = int(math.ceil(total_saved / float(max(2, 2 * len(stage_shapes))))) if total_saved > 0 else 0
    else:
        saved_per_mb = total_saved

    if opts.virtual_optimizer and total_sharded_opt > 0:
        # VirtualOptimizersContainer keeps only a double-buffered swap window in HBM; rest lives in Host DRAM.
        opt_resident = min(total_sharded_opt, max(1, max_layer_opt * 2))
        opt_swap = max(0, total_sharded_opt - opt_resident)
    else:
        opt_resident = total_sharded_opt
        opt_swap = 0

    fsdp_param_extra = total_unsharded_tp_params if (par.fsdp != "none" and dp_shard > 1) else 0
    if fsdp_param_extra > 0 and not opts.alloc_on_compute:
        # Asynchronous FSDP prefetch stream holds current + next prefetched unit concurrently.
        fsdp_param_extra = int(math.ceil(fsdp_param_extra * 1.25))
    fsdp_grad_extra = total_unsharded_tp_grads if (par.fsdp != "none" and dp_shard > 1) else 0

    static_resident = profile.reserve_bytes + total_sharded_params + total_sharded_grads + opt_resident
    return StageMemoryEstimate(
        static_resident_bytes=static_resident,
        params_sharded_bytes=total_sharded_params,
        grads_sharded_bytes=total_sharded_grads,
        optimizer_resident_bytes=opt_resident,
        optimizer_swap_bytes=opt_swap,
        fsdp_unsharded_param_bytes=fsdp_param_extra,
        fsdp_unsharded_grad_bytes=fsdp_grad_extra,
        saved_activation_per_mb=saved_per_mb,
        transient_activation_bytes=max_transient_act,
        route_capacity_tokens=min_route_cap,
    )


def _stage_rank_mapping(fsir: FSIR) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, int], Dict[Tuple[int, int], int]]:
    """Return `(stage_to_ranks, rank_to_stage, (rank, target_stage) -> peer_rank)`."""
    pp = fsir.parallel.pp
    w = fsir.parallel.world_size
    rank_order = fsir.parallel.rank_order if len(fsir.parallel.rank_order) == w else tuple(range(w))

    if pp == 1:
        all_ranks = tuple(sorted(rank_order))
        return {0: all_ranks}, {r: 0 for r in all_ranks}, {(r, 0): r for r in all_ranks}

    pp_groups = [g for g in fsir.parallel.groups if g.axis == "pp" and len(g.ranks) == pp]
    stage_lists: Dict[int, List[int]] = {s: [] for s in range(pp)}
    rank_to_stage: Dict[int, int] = {}
    peer_map: Dict[Tuple[int, int], int] = {}

    if pp_groups and sum(len(g.ranks) for g in pp_groups) == w:
        for g in pp_groups:
            for s, r in enumerate(g.ranks):
                stage_lists[s].append(r)
                rank_to_stage[r] = s
                for s2, r2 in enumerate(g.ranks):
                    peer_map[(r, s2)] = r2
    else:
        per_stage = max(1, w // pp)
        for s in range(pp):
            chunk = rank_order[s * per_stage : (s + 1) * per_stage]
            for r in chunk:
                stage_lists[s].append(r)
                rank_to_stage[r] = s
        num_pipes = min(len(stage_lists[s]) for s in range(pp))
        for k in range(num_pipes):
            for s in range(pp):
                r = stage_lists[s][k]
                for s2 in range(pp):
                    peer_map[(r, s2)] = stage_lists[s2][k]

    return {s: tuple(stage_lists[s]) for s in range(pp)}, rank_to_stage, peer_map


def _microbatch_phase_order(schedule: str, stage: int, pp: int, accum: int) -> List[Tuple[str, int]]:
    """Return ordered `(phase_kind, microbatch)` schedule slots (`'F'` vs `'B'`) for a stage."""
    if accum <= 0:
        return []
    if schedule == "serial":
        return [("F", mb) for mb in range(accum)] + [("B", mb) for mb in range(accum)]

    if schedule in ("1f1b", "interleaved"):
        warmup = min(accum, max(0, pp - 1 - stage))
        order: List[Tuple[str, int]] = []
        for mb in range(warmup):
            order.append(("F", mb))
        steady = accum - warmup
        for k in range(steady):
            order.append(("F", warmup + k))
            order.append(("B", k))
        for k in range(steady, accum):
            order.append(("B", k))
        return order

    if schedule == "dualpipev":
        # Cut-in-half bidirectional V-shape schedule: warmup forward chunks, overlapped F+B, cooldown.
        warmup = min(accum, max(1, 2 * (pp - 1 - stage) + 1))
        order = [("F", mb) for mb in range(warmup)]
        steady = accum - warmup
        for k in range(steady):
            order.append(("F", warmup + k))
            order.append(("B", k))
        for k in range(steady, accum):
            order.append(("B", k))
        return order

    return [("F", mb) for mb in range(accum)] + [("B", mb) for mb in range(accum)]


def _merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: List[Tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_intervals(
    base: Tuple[int, int],
    masks: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Subtract sorted disjoint `masks` from `base = [start, end)`."""
    cur_s, cur_e = base
    if cur_e <= cur_s:
        return []
    if not masks:
        return [(cur_s, cur_e)]
    out: List[Tuple[int, int]] = []
    # Binary search first potentially overlapping mask.
    lo, hi = 0, len(masks)
    while lo < hi:
        mid = (lo + hi) // 2
        if masks[mid][1] <= cur_s:
            lo = mid + 1
        else:
            hi = mid
    for idx in range(lo, len(masks)):
        ms, me = masks[idx]
        if ms >= cur_e:
            break
        if ms > cur_s:
            out.append((cur_s, min(cur_e, ms)))
        cur_s = max(cur_s, me)
        if cur_s >= cur_e:
            break
    if cur_s < cur_e:
        out.append((cur_s, cur_e))
    return out


class VirtualTrainingEnv:
    """Deterministic Chip-to-System training step simulator and extended HCCL-VM verifier."""

    def __init__(
        self,
        bridge: Optional[HCCLVMBridge] = None,
        calibration_memory: Optional[Sim2RealCalibrationMemory] = None,
        vm_timeout_s: int = 15,
    ) -> None:
        self._bridge = bridge or HCCLVMBridge()
        self._cal_mem = calibration_memory or Sim2RealCalibrationMemory()
        self._vm_timeout_s = max(1, vm_timeout_s)

    def _lookup_resource(self, op_name: str, profile: Profile, is_comm: bool = False) -> Resource:
        for res in profile.resources:
            if res.op == op_name:
                return res
        if is_comm:
            default_aiv = min(profile.aiv, max(1, profile.aiv // 8)) if profile.aiv > 1 else 1
            return Resource(op=op_name, aic=0, aiv=default_aiv, efficiency=1.0, launch_ns=profile.launch_ns, buffer_bytes=0)
        is_vec = any(tok in op_name.lower() for tok in ("norm", "rope", "rotary", "act", "swiglu", "gelu", "softmax", "adam", "elem"))
        if is_vec and profile.aic > 1:
            return Resource(op=op_name, aic=0, aiv=profile.aiv, efficiency=0.85, launch_ns=profile.launch_ns, buffer_bytes=0)
        return Resource(op=op_name, aic=profile.aic, aiv=0, efficiency=1.0, launch_ns=profile.launch_ns, buffer_bytes=0)

    def _precheck(self, fsir: FSIR, ctx: RunContext) -> Tuple[Optional[str], List[Issue]]:
        """Run structural, topology, schedule, precision, and safety prechecks before replay.

        Returns `(override_verdict, issues)` where `override_verdict` is `None` if runnable,
        or `'reject' | 'unsupported' | 'inconclusive'`.
        """
        issues: List[Issue] = []
        from .structural_hooks import state_issues
        state = state_issues(fsir)
        if state:
            return "reject", state
        topo_issues = validate_topology(ctx.topology)
        if topo_issues:
            return "reject", topo_issues

        par = fsir.parallel
        if par.world_size != ctx.topology.world_size:
            issues.append(
                Issue("WORLD_SIZE", "parallel", "topology_world_size_mismatch", (fsir.topology_id,), (), None)
            )
            return "reject", issues

        if len(par.rank_order) != par.world_size or set(par.rank_order) != set(range(par.world_size)):
            issues.append(
                Issue("RANK_ORDER", "parallel", "rank_order_permutation", ("parallel",), (), None)
            )
            return "reject", issues

        d_way = par.dp_shard * par.dp_replicate
        if d_way * par.tp * par.pp * par.cp != par.world_size:
            issues.append(Issue("WORLD_SIZE", "parallel", "dense_mesh_product", ("parallel",), (), None))
            return "reject", issues

        if fsir.workload.step_tokens != fsir.sched.micro_tokens * d_way * fsir.sched.accum:
            issues.append(Issue("COUNT_MISMATCH", "sched", "step_tokens_conservation", ("sched",), (), None))
            return "reject", issues

        if len(fsir.sched.pipeline_stages) != par.pp:
            issues.append(Issue("WORLD_SIZE", "sched", "pipeline_stages_pp", ("sched",), (), None))
            return "reject", issues

        # Schedule template feasibility checks (Architecture §4.1 & §6.1).
        if fsir.sched.schedule == "dualpipev":
            if par.pp <= 1 or fsir.workload.layers < 2 * par.pp or fsir.sched.accum < 2 * par.pp - 1:
                issues.append(Issue("CAPABILITY", "sched", "dualpipev_constraints", ("sched",), (), None))
                return "reject", issues
            if par.cp > 1 or par.fsdp == "custom":
                issues.append(Issue("CAPABILITY", "sched", "dualpipev_incompatible", ("sched",), (), None))
                return "reject", issues
        elif fsir.sched.schedule == "interleaved":
            if par.pp > 1 and not fsir.options.chunks:
                issues.append(Issue("CAPABILITY", "sched", "interleaved_missing_chunks", ("sched",), (), None))
                return "unsupported", issues

        if fsir.options.chunks:
            by_stage: Dict[int, List[int]] = {s: [] for s in range(par.pp)}
            for ch in fsir.options.chunks:
                if ch.stage < 0 or ch.stage >= par.pp:
                    issues.append(Issue("CAPABILITY", "sched", "chunk_stage_bounds", ("sched",), (), None))
                    return "reject", issues
                by_stage[ch.stage].extend(ch.layers)
            for s in range(par.pp):
                if sorted(by_stage[s]) != sorted(fsir.sched.pipeline_stages[s]):
                    issues.append(Issue("COUNT_MISMATCH", "sched", "chunk_layer_coverage", ("sched",), (), None))
                    return "reject", issues

        if fsir.options.virtual_optimizer and fsir.sched.optimizer == "muon":
            issues.append(Issue("CAPABILITY", "sched", "virtual_optimizer_muon", ("sched",), (), None))
            return "reject", issues

        # Precision & non-finite safety checks (Architecture §2.3 `safety`).
        if (
            not math.isfinite(ctx.profile.atol)
            or not math.isfinite(ctx.profile.rtol)
            or ctx.profile.atol < 0.0
            or ctx.profile.rtol < 0.0
        ):
            issues.append(Issue("PRECISION_OVERFLOW", "kir", "non_finite_tolerance", (ctx.profile.id,), (), None))
            return "reject", issues

        q_recipe = fsir.options.quant_recipe or ""
        if any(bad in q_recipe.lower() for bad in ("overflow", "nan", "inf", "unscaled_fp16_overflow")):
            issues.append(Issue("PRECISION_OVERFLOW", "kir", "quant_recipe_overflow", (q_recipe,), (), None))
            return "reject", issues

        if "overflow" in ctx.profile.precision_policy.lower() or "nonfinite" in ctx.profile.precision_policy.lower():
            issues.append(
                Issue("PRECISION_OVERFLOW", "sched", "precision_policy_overflow", (ctx.profile.id,), (), None)
            )
            return "reject", issues

        if fsir.comm.dispatcher == "moonep" and (fsir.options.dispatch_quant or fsir.sched.dtype == "fp8"):
            issues.append(Issue("PRECISION_OVERFLOW", "comm", "moonep_quant_forbidden", ("comm",), (), None))
            return "reject", issues

        groups_by_id: Dict[str, Group] = {}
        for g in par.groups:
            if g.id in groups_by_id:
                issues.append(Issue("GROUP_MISMATCH", "parallel", "duplicate_group_id", (g.id,), (), None))
                return "reject", issues
            if not g.ranks or len(set(g.ranks)) != len(g.ranks) or any(r < 0 or r >= par.world_size for r in g.ranks):
                bad_r = tuple(r for r in g.ranks if 0 <= r < par.world_size)
                issues.append(Issue("GROUP_MISMATCH", "parallel", "invalid_group_ranks", (g.id,), bad_r, None))
                return "reject", issues
            groups_by_id[g.id] = g

        # Verify Op definitions, ownership uniqueness, AIV bounds, and low-precision collective accumulation.
        ops_by_id: Dict[str, Op] = {}
        for op in fsir.comm.ops:
            if op.id in ops_by_id:
                issues.append(Issue("CAPABILITY", "comm", "duplicate_op_id", (op.id,), (), None))
                return "reject", issues
            ops_by_id[op.id] = op
            grp = groups_by_id.get(op.group)
            if grp is None:
                issues.append(Issue("GROUP_MISMATCH", "comm", "unknown_op_group", (op.id, op.group), (), None))
                return "reject", issues
            if op.dtype == "fp8" and op.reduce == "sum" and len(grp.ranks) >= 2:
                issues.append(
                    Issue("PRECISION_OVERFLOW", "comm", "fp8_sum_reduce_overflow", (op.id,), grp.ranks, None)
                )
                return "reject", issues
            if (
                op.dtype == "fp16"
                and op.reduce == "sum"
                and (
                    "unscaled" in ctx.profile.precision_policy.lower()
                    or len(grp.ranks) * fsir.sched.accum > 65504
                )
            ):
                issues.append(
                    Issue("PRECISION_OVERFLOW", "comm", "fp16_accum_overflow", (op.id,), grp.ranks, None)
                )
                return "reject", issues
            if op.engine == "AIV":
                res = self._lookup_resource(op.id, ctx.profile, is_comm=True)
                if res.aiv == 0:
                    res = self._lookup_resource(op.kind, ctx.profile, is_comm=True)
                if res.aiv > ctx.profile.aiv:
                    issues.append(
                        Issue("CAPABILITY", "comm", "aiv_comm_overcommit", (op.id,), grp.ranks, None)
                    )
                    return "reject", issues
            if (
                op.engine in ("CCU_SCHED", "CCU_MS")
                and "ccu_layer0_only" in ctx.profile.rules
                and any(nl != 0 for nl in op.netlayers)
            ):
                issues.append(Issue("CAPABILITY", "comm", "ccu_fixed_layer0", (op.id,), grp.ranks, None))
                return "reject", issues

        kirs_by_id: Dict[str, KIR] = {}
        op_owners: Dict[str, str] = {}
        tree = ChipToSystemComponentTree.build(ctx.profile, ctx.topology)
        for kir in fsir.kir:
            if kir.id in kirs_by_id:
                issues.append(Issue("CAPABILITY", "kir", "duplicate_kir_id", (kir.id,), (), None))
                return "reject", issues
            kirs_by_id[kir.id] = kir
            res = self._lookup_resource(kir.op, ctx.profile, is_comm=False)
            if res.aic > ctx.profile.aic or res.aiv > ctx.profile.aiv:
                issues.append(Issue("CAPABILITY", "kir", "kir_core_overcommit", (kir.id,), (), None))
                return "reject", issues
            # Check on-chip SRAM safety when explicit per-op on-chip buffer exceeds UB+L1 ceiling.
            # Stage templates aggregate many kernels and report a shared HBM workspace.
            # Only per-kernel SRAM reservations are synchronous on-chip allocations.
            on_chip = not kir.op.startswith("stage_") and not tree.synthetic_ideal
            if on_chip and res.buffer_bytes > (tree.ub_capacity_bytes + tree.l1_capacity_bytes) * max(1, ctx.profile.aic):
                issues.append(Issue("HBM_OOM", "kir", "onchip_sram_overflow", (kir.id,), (), None))
                return "reject", issues
            for ic in kir.internal_comm:
                if ic not in ops_by_id:
                    issues.append(Issue("GROUP_MISMATCH", "kir", "unknown_internal_comm", (kir.id, ic), (), None))
                    return "reject", issues
                if ic in op_owners:
                    issues.append(Issue("CAPABILITY", "kir", "duplicate_op_ownership", (kir.id, ic), (), None))
                    return "reject", issues
                op_owners[ic] = kir.id

        node_ids = set()
        for node in fsir.graph.nodes:
            if node.id in node_ids:
                issues.append(Issue("CAPABILITY", "graph", "duplicate_node_id", (node.id,), (), None))
                return "reject", issues
            node_ids.add(node.id)
            if node.stage >= par.pp:
                issues.append(Issue("WORLD_SIZE", "graph", "node_stage_bounds", (node.id,), (), None))
                return "reject", issues
            if node.ref in ops_by_id:
                if node.ref in op_owners:
                    issues.append(Issue("CAPABILITY", "graph", "duplicate_op_ownership", (node.id, node.ref), (), None))
                    return "reject", issues
                op_owners[node.ref] = node.id
            elif node.ref not in kirs_by_id:
                issues.append(Issue("CAPABILITY", "graph", "unknown_node_ref", (node.id, node.ref), (), None))
                return "reject", issues

        for node in fsir.graph.nodes:
            for dep in node.deps:
                if dep not in node_ids:
                    issues.append(Issue("CAPABILITY", "graph", "dangling_node_dep", (node.id, dep), (), None))
                    return "reject", issues

        # Template-level dependency cycle check (`invalidates` edges excluded per §2.1).
        tpl_adj = {n.id: list(n.deps) for n in fsir.graph.nodes}
        tpl_cycles = _tarjan_cycles(tpl_adj)
        if tpl_cycles:
            for cyc in tpl_cycles:
                issues.append(Issue("DEADLOCK", "graph", "node_dependency_cycle", tuple(cyc), (), None))
            return "reject", issues

        # Validate cross-layer `binds` edges against actual Op groups.
        for edge in fsir.edges:
            if edge.kind == "binds":
                src_nodes = [n for n in fsir.graph.nodes if n.id == edge.src]
                if src_nodes:
                    nd = src_nodes[0]
                    if nd.ref in ops_by_id:
                        bound_op = ops_by_id[nd.ref]
                        if edge.dst not in groups_by_id or edge.dst != bound_op.group:
                            issues.append(
                                Issue("GROUP_MISMATCH", "comm", "binds_group_mismatch", (nd.id, edge.dst), (), None)
                            )
                            return "reject", issues

        # Static HBM lower-bound & MoE route_capacity safety check per stage.
        stage_ranks_map, _, _ = _stage_rank_mapping(fsir)
        for s_idx in range(par.pp):
            est = _compute_stage_memory(fsir, ctx.profile, s_idx)
            if est.static_resident_bytes > ctx.topology.hbm_bytes:
                issues.append(
                    Issue(
                        "HBM_OOM",
                        "parallel",
                        "static_hbm_exceeded",
                        (f"stage.{s_idx}",),
                        stage_ranks_map.get(s_idx, ()),
                        None,
                    )
                )
                return "reject", issues
            if (
                fsir.workload.experts > 0
                and est.route_capacity_tokens > 0
                and fsir.comm.dispatcher in ("deepep", "moonep", "hmc")
            ):
                eff_ep = (par.tp * par.ep) if fsir.options.tp_extend_ep else max(1, par.ep)
                routed_per_rank = int(
                    math.ceil((fsir.sched.micro_tokens * max(1, fsir.workload.top_k)) / float(eff_ep))
                )
                if routed_per_rank > est.route_capacity_tokens:
                    issues.append(
                        Issue(
                            "CAPABILITY",
                            "comm",
                            "moe_route_capacity_exceeded",
                            (f"stage.{s_idx}",),
                            stage_ranks_map.get(s_idx, ()),
                            None,
                        )
                    )
                    return "reject", issues

        # Unverified low-precision risk (no overflow proven, but no quant_recipe proof -> inconclusive).
        if fsir.sched.dtype == "fp8" and not fsir.options.quant_recipe:
            issues.append(Issue("PRECISION_OVERFLOW", "sched", "fp8_unverified_recipe", ("sched",), (), None))
            return "inconclusive", issues

        return None, issues

    def expand(self, fsir: FSIR, ctx: RunContext) -> Sequence[Task]:
        """Expand FSIR template nodes, microbatch schedules, FSDP buffers, and DMA offload/swap into Tasks."""
        tree = ChipToSystemComponentTree.build(ctx.profile, ctx.topology)
        stage_ranks, rank_to_stage, peer_map = _stage_rank_mapping(fsir)
        stage_mem = {s: _compute_stage_memory(fsir, ctx.profile, s) for s in range(fsir.parallel.pp)}

        groups_by_id = {g.id: g for g in fsir.parallel.groups}
        ops_by_id = {op.id: op for op in fsir.comm.ops}
        kirs_by_id = {k.id: k for k in fsir.kir}
        nodes_by_id = {n.id: n for n in fsir.graph.nodes}

        invalidated_nodes = {e.dst for e in fsir.edges if e.kind == "invalidates"} | {
            e.src for e in fsir.edges if e.kind == "invalidates"
        }
        has_act_offload = any(
            p in ("activation_offload", "offload_activations", "swap_attention")
            for p in fsir.graph.passes
        )

        # Determine active ranks for each template Node.
        node_ranks: Dict[str, Tuple[int, ...]] = {}
        for node in fsir.graph.nodes:
            if node.ref in ops_by_id:
                op = ops_by_id[node.ref]
                grp = groups_by_id.get(op.group)
                node_ranks[node.id] = grp.ranks if grp is not None else ()
            else:
                bound_groups = [
                    groups_by_id[e.dst]
                    for e in fsir.edges
                    if e.kind == "binds" and e.src == node.id and e.dst in groups_by_id
                ]
                if bound_groups:
                    allowed = set(bound_groups[0].ranks)
                    node_ranks[node.id] = tuple(r for r in stage_ranks.get(node.stage, ()) if r in allowed)
                else:
                    node_ranks[node.id] = stage_ranks.get(node.stage, ())

        # Precompute routed Transfers per Op once (shared across ranks/microbatches of that Op).
        planned_transfers: Dict[str, Tuple[Transfer, ...]] = {}
        for op in fsir.comm.ops:
            grp = groups_by_id.get(op.group)
            if grp is not None:
                planned_transfers[op.id] = tuple(
                    plan_collective(op, grp, ctx.topology, rank_order=fsir.parallel.rank_order)
                )

        accum = fsir.sched.accum
        pp = fsir.parallel.pp
        compile_launch_scale = 0.35 if fsir.graph.mode in ("compile", "graph_trainer") else 1.0

        # Identify per-microbatch compute forward & backward boundary nodes per stage for activation & FSDP lifetimes.
        fwd_nodes_by_stage: Dict[int, List[Node]] = {s: [] for s in range(pp)}
        bwd_nodes_by_stage: Dict[int, List[Node]] = {s: [] for s in range(pp)}
        upd_nodes_by_stage: Dict[int, List[Node]] = {s: [] for s in range(pp)}
        for node in fsir.graph.nodes:
            is_compute_kir = node.ref in kirs_by_id
            if node.phase == "forward" and is_compute_kir:
                fwd_nodes_by_stage[node.stage].append(node)
            elif node.phase in ("backward", "recompute") and is_compute_kir:
                bwd_nodes_by_stage[node.stage].append(node)
            elif node.phase == "update" and is_compute_kir:
                upd_nodes_by_stage[node.stage].append(node)
        for s in range(pp):
            micro_f = [n for n in fwd_nodes_by_stage[s] if n.repeat == "micro"]
            if micro_f:
                fwd_nodes_by_stage[s] = micro_f
            micro_b = [n for n in bwd_nodes_by_stage[s] if n.repeat == "micro"]
            if micro_b:
                bwd_nodes_by_stage[s] = micro_b

        first_fwd_id = {s: fwd_nodes_by_stage[s][0].id for s in range(pp) if fwd_nodes_by_stage[s]}
        last_fwd_id = {s: fwd_nodes_by_stage[s][-1].id for s in range(pp) if fwd_nodes_by_stage[s]}
        first_bwd_id = {s: bwd_nodes_by_stage[s][0].id for s in range(pp) if bwd_nodes_by_stage[s]}
        last_bwd_id = {s: bwd_nodes_by_stage[s][-1].id for s in range(pp) if bwd_nodes_by_stage[s]}
        first_upd_id = {s: upd_nodes_by_stage[s][0].id for s in range(pp) if upd_nodes_by_stage[s]}

        # Map `(node_id, rank, mb)` -> `task_id` and `event_id` so dependency wiring is O(1).
        instance_map: Dict[Tuple[str, int, int], str] = {}
        raw_Specs: List[Tuple[Node, int, int, str, str]] = []
        node_rank_sets: Dict[str, Set[int]] = {nid: set(rs) for nid, rs in node_ranks.items()}

        # Order node instantiations per rank according to that rank's pipeline stage schedule
        # so cross-stage P2P nodes interleave in each rank's native 1F1B / DualPipeV order.
        micro_fwd_all = [n for n in fsir.graph.nodes if n.repeat == "micro" and n.phase == "forward"]
        micro_bwd_all = [n for n in fsir.graph.nodes if n.repeat == "micro" and n.phase in ("recompute", "backward")]
        micro_upd_all = [n for n in fsir.graph.nodes if n.repeat == "micro" and n.phase == "update"]
        step_pre_all = [n for n in fsir.graph.nodes if n.repeat == "step" and n.phase == "forward"]
        step_post_all = [n for n in fsir.graph.nodes if n.repeat == "step" and n.phase != "forward"]

        for r in range(fsir.parallel.world_size):
            my_s = rank_to_stage.get(r, 0)
            for node in step_pre_all:
                if r in node_rank_sets[node.id]:
                    ev_id = f"{node.id}.r{r}" if accum == 1 else f"{node.id}.r{r}.s"
                    instance_map[(node.id, r, 0)] = ev_id
                    raw_Specs.append((node, r, 0, ev_id, ev_id))

            phase_slots = _microbatch_phase_order(fsir.sched.schedule, my_s, pp, accum)
            for slot_kind, mb in phase_slots:
                slot_nodes = micro_fwd_all if slot_kind == "F" else micro_bwd_all
                for node in slot_nodes:
                    if r in node_rank_sets[node.id]:
                        ev_id = f"{node.id}.r{r}.m{mb}"
                        instance_map[(node.id, r, mb)] = ev_id
                        raw_Specs.append((node, r, mb, ev_id, ev_id))

            for mb in range(accum):
                for node in micro_upd_all:
                    if r in node_rank_sets[node.id]:
                        ev_id = f"{node.id}.r{r}.m{mb}"
                        instance_map[(node.id, r, mb)] = ev_id
                        raw_Specs.append((node, r, mb, ev_id, ev_id))

            for node in step_post_all:
                if r in node_rank_sets[node.id]:
                    ev_id = f"{node.id}.r{r}" if accum == 1 else f"{node.id}.r{r}.s"
                    instance_map[(node.id, r, 0)] = ev_id
                    raw_Specs.append((node, r, 0, ev_id, ev_id))

        tasks: List[Task] = []
        group_seq_counters: Dict[Tuple[str, int], int] = {}
        offload_done_task: Dict[Tuple[int, int], str] = {}
        reload_done_task: Dict[Tuple[int, int], str] = {}
        last_bwd_task_by_rank_mb: Dict[Tuple[int, int], str] = {}
        last_fwd_task_by_rank_mb: Dict[Tuple[int, int], str] = {}
        opt_h2d_task: Dict[int, str] = {}

        for node, rank, mb, t_id, ev_id in raw_Specs:
            s = node.stage
            mem = stage_mem[s]
            preds: List[str] = []

            # Resolve explicit `Node.deps` (intra-rank and cross-stage pipeline peers).
            for dep_nid in node.deps:
                dep_node = nodes_by_id[dep_nid]
                if node.repeat == "micro" and dep_node.repeat == "micro":
                    target_mbs = (mb,)
                elif node.repeat == "step" and dep_node.repeat == "micro":
                    target_mbs = tuple(range(accum))
                else:
                    target_mbs = (0,)

                for t_mb in target_mbs:
                    same_rank_tid = instance_map.get((dep_nid, rank, t_mb))
                    if same_rank_tid is not None:
                        preds.append(same_rank_tid)
                    elif dep_node.stage != node.stage:
                        peer_r = peer_map.get((rank, dep_node.stage))
                        if peer_r is not None:
                            peer_tid = instance_map.get((dep_nid, peer_r, t_mb))
                            if peer_tid is not None:
                                preds.append(peer_tid)

            acquires: List[MemoryHold] = []
            releases: List[str] = []
            saved_alloc_id = f"saved.s{s}.r{rank}.m{mb}"
            act_alloc_id = f"act.{node.id}.r{rank}.m{mb}"
            fsdp_f_alloc_id = f"fsdp_f.s{s}.r{rank}.m{mb}"
            fsdp_b_alloc_id = f"fsdp_b.s{s}.r{rank}.m{mb}"

            # Saved activation lifetime & optional DMA activation_offload graph pass.
            is_first_fwd = first_fwd_id.get(s) == node.id
            is_last_fwd = last_fwd_id.get(s) == node.id
            is_first_bwd = first_bwd_id.get(s) == node.id
            is_last_bwd = last_bwd_id.get(s) == node.id
            is_first_upd = first_upd_id.get(s) == node.id

            if is_first_fwd and mem.saved_activation_per_mb > 0:
                acquires.append(MemoryHold(saved_alloc_id, mem.saved_activation_per_mb, "saved_activations"))
                # Double-buffered offload backpressure: wait for mb-2 offload to finish before allocating mb.
                if has_act_offload and mb >= 2:
                    prev_off = offload_done_task.get((rank, mb - 2))
                    if prev_off is not None:
                        preds.append(prev_off)
            if is_first_fwd and mem.fsdp_unsharded_param_bytes > 0:
                acquires.append(MemoryHold(fsdp_f_alloc_id, mem.fsdp_unsharded_param_bytes, "fsdp_prefetch"))
            if is_last_fwd and mem.fsdp_unsharded_param_bytes > 0:
                releases.append(fsdp_f_alloc_id)
            if is_last_fwd:
                last_fwd_task_by_rank_mb[(rank, mb)] = t_id

            # If activation_offload pass is active, reload H2D DMA prefetches just-in-time (at most 1 mb ahead).
            if is_first_bwd and has_act_offload and mem.saved_activation_per_mb > 0:
                off_tid = offload_done_task.get((rank, mb))
                rel_tid = f"dma_reload.s{s}.r{rank}.m{mb}"
                rel_preds = [off_tid] if off_tid is not None else list(preds)
                if fsir.sched.schedule == "serial" and (rank, accum - 1) in last_fwd_task_by_rank_mb:
                    rel_preds.append(last_fwd_task_by_rank_mb[(rank, accum - 1)])
                if mb >= 1 and (rank, mb - 1) in last_bwd_task_by_rank_mb:
                    rel_preds.append(last_bwd_task_by_rank_mb[(rank, mb - 1)])
                reload_task = Task(
                    task_id=rel_tid,
                    event_id=rel_tid,
                    node_id=node.id,
                    rank=rank,
                    stage=s,
                    microbatch=mb,
                    stream="dma_offload",
                    phase="backward",
                    kind="other",
                    predecessors=tuple(dict.fromkeys(rel_preds)),
                    flops=0,
                    hbm_traffic_bytes=mem.saved_activation_per_mb,
                    dma_bytes=mem.saved_activation_per_mb,
                    launch_ns=tree.host_launch_ns,
                    req_aic=0,
                    req_aiv=0,
                    efficiency=1.0,
                    is_pure_vector=False,
                    payload_bytes=mem.saved_activation_per_mb,
                    acquires_on_start=(
                        MemoryHold(saved_alloc_id, mem.saved_activation_per_mb, "saved_activations"),
                    ),
                    static_resident_bytes=mem.static_resident_bytes,
                )
                tasks.append(reload_task)
                reload_done_task[(rank, mb)] = rel_tid
                preds.append(rel_tid)

            if is_first_bwd and mem.fsdp_unsharded_param_bytes > 0:
                acquires.append(MemoryHold(fsdp_b_alloc_id, mem.fsdp_unsharded_param_bytes, "fsdp_prefetch"))
            if is_first_bwd and mem.fsdp_unsharded_grad_bytes > 0:
                acquires.append(MemoryHold(f"fsdp_g.s{s}.r{rank}.m{mb}", mem.fsdp_unsharded_grad_bytes, "fsdp_grads"))
            if is_last_bwd:
                last_bwd_task_by_rank_mb[(rank, mb)] = t_id
                if mem.saved_activation_per_mb > 0:
                    releases.append(saved_alloc_id)
                if mem.fsdp_unsharded_param_bytes > 0:
                    releases.append(fsdp_b_alloc_id)
                if mem.fsdp_unsharded_grad_bytes > 0:
                    releases.append(f"fsdp_g.s{s}.r{rank}.m{mb}")

            # If `options.virtual_optimizer` is active, schedule H2D optimizer state swap before update.
            if is_first_upd and fsir.options.virtual_optimizer and mem.optimizer_swap_bytes > 0 and rank not in opt_h2d_task:
                swap_alloc_id = f"opt_swap_buf.s{s}.r{rank}"
                h2d_tid = f"opt_swap_h2d.s{s}.r{rank}"
                h2d_task = Task(
                    task_id=h2d_tid,
                    event_id=h2d_tid,
                    node_id=node.id,
                    rank=rank,
                    stage=s,
                    microbatch=0,
                    stream="dma_swap",
                    phase="update",
                    kind="other",
                    predecessors=tuple(dict.fromkeys(preds)),
                    flops=0,
                    hbm_traffic_bytes=mem.optimizer_swap_bytes,
                    dma_bytes=mem.optimizer_swap_bytes,
                    launch_ns=tree.host_launch_ns,
                    req_aic=0,
                    req_aiv=0,
                    efficiency=1.0,
                    is_pure_vector=False,
                    payload_bytes=mem.optimizer_swap_bytes,
                    acquires_on_start=(MemoryHold(swap_alloc_id, mem.optimizer_swap_bytes, "dma_staging"),),
                    static_resident_bytes=mem.static_resident_bytes,
                )
                tasks.append(h2d_task)
                opt_h2d_task[rank] = h2d_tid
                preds.append(h2d_tid)

            if node.ref in ops_by_id:
                op = ops_by_id[node.ref]
                grp = groups_by_id[op.group]
                seq_idx = group_seq_counters.get((grp.id, rank), 0)
                group_seq_counters[(grp.id, rank)] = seq_idx + 1
                coll_key = f"{grp.id}.s{seq_idx}.{op.id}"

                res = self._lookup_resource(op.id, ctx.profile, is_comm=True)
                if res.op != op.id and not any(r.op == op.id for r in ctx.profile.resources):
                    res = self._lookup_resource(op.kind, ctx.profile, is_comm=True)

                req_aiv = res.aiv if op.engine == "AIV" else 0
                if op.engine == "AI_CPU":
                    ctrl_ns = tree.ai_cpu_submit_ns
                elif op.engine == "CCU_SCHED":
                    ctrl_ns = tree.ccu_sched_ns
                elif op.engine == "CCU_MS":
                    ctrl_ns = tree.ccu_ms_ns
                else:
                    ctrl_ns = int(math.ceil(res.launch_ns * compile_launch_scale))

                # HCCL chunk working-set buffer (respects zero-state ideal synthetic profiles).
                if res.buffer_bytes > 0:
                    comm_buf = res.buffer_bytes
                elif tree.synthetic_ideal:
                    comm_buf = 0
                else:
                    chunk_b = (op.bytes + max(1, op.chunks) - 1) // max(1, op.chunks)
                    buf_cap = 64 * 1024 * 1024 if fsir.options.hccl_adaptive else 200 * 1024 * 1024
                    comm_buf = min(buf_cap, max(0, chunk_b * 2))

                if comm_buf > 0:
                    buf_id = f"hccl_buf.{grp.id}.r{rank}"
                    acquires.append(MemoryHold(buf_id, comm_buf, "hccl_buffer"))
                    releases.append(buf_id)

                member_pos = grp.ranks.index(rank)
                send_row = op.matrix[member_pos] if (op.kind == "alltoallv" and member_pos < len(op.matrix)) else None
                recv_col = (
                    tuple(op.matrix[i][member_pos] for i in range(len(op.matrix)))
                    if (op.kind == "alltoallv" and len(op.matrix) == len(grp.ranks) and all(len(rw) == len(grp.ranks) for rw in op.matrix))
                    else None
                )
                launch_rec = Launch(
                    op_id=op.id,
                    node_id=node.id,
                    group_id=grp.id,
                    group_ranks=grp.ranks,
                    rank=rank,
                    seq=seq_idx,
                    kind=op.kind,
                    dtype=op.dtype,
                    reduce=op.reduce,
                    bytes=op.bytes,
                    stream=node.stream,
                    send_matrix_row=send_row,
                    recv_matrix_col=recv_col,
                )
                trs = planned_transfers.get(op.id, ())
                primary_nl = trs[0].netlayer if trs else (op.netlayers[0] if op.netlayers else 0)
                # Comm GM read+write traffic on this rank.
                rank_comm_bytes = sum(t.bytes for t in trs if t.src == rank or t.dst == rank)
                tasks.append(
                    Task(
                        task_id=t_id,
                        event_id=ev_id,
                        node_id=node.id,
                        rank=rank,
                        stage=s,
                        microbatch=mb,
                        stream=node.stream,
                        phase=node.phase,
                        kind="comm",
                        predecessors=tuple(dict.fromkeys(preds)),
                        flops=0,
                        hbm_traffic_bytes=rank_comm_bytes,
                        dma_bytes=0,
                        launch_ns=ctrl_ns,
                        req_aic=0,
                        req_aiv=req_aiv,
                        efficiency=res.efficiency,
                        is_pure_vector=False,
                        group_id=grp.id,
                        netlayer=primary_nl,
                        payload_bytes=op.bytes,
                        comm_op=op,
                        collective_key=coll_key,
                        launches=(launch_rec,),
                        transfers=trs,
                        acquires_on_start=tuple(acquires),
                        releases_on_end=tuple(releases),
                        cache_write_keys=((f"comm.{grp.id}", min(op.bytes, 16 * 1024 * 1024)),) if op.bytes > 0 else (),
                        static_resident_bytes=mem.static_resident_bytes,
                    )
                )
            else:
                kir = kirs_by_id[node.ref]
                res = self._lookup_resource(kir.op, ctx.profile, is_comm=False)
                ws_bytes = kir.workspace_bytes + res.buffer_bytes
                if ws_bytes > 0:
                    ws_id = f"ws.{node.id}.r{rank}.m{mb}"
                    acquires.append(MemoryHold(ws_id, ws_bytes, "workspace"))
                    releases.append(ws_id)
                if node.phase in ("forward", "backward", "recompute") and mem.transient_activation_bytes > 0:
                    acquires.append(MemoryHold(act_alloc_id, mem.transient_activation_bytes, "transient_activations"))
                    releases.append(act_alloc_id)

                clone_traffic = 0
                if node.phase == "recompute" and node.id in invalidated_nodes and mem.saved_activation_per_mb > 0:
                    # Non-idempotent in-place boundary requires pre-recompute protective clone.
                    clone_id = f"recomp_clone.{node.id}.r{rank}.m{mb}"
                    acquires.append(MemoryHold(clone_id, mem.saved_activation_per_mb, "transient_activations"))
                    releases.append(clone_id)
                    clone_traffic = mem.saved_activation_per_mb * 2

                # Handle fused Megakernel `internal_comm` launches & embedded transfers.
                internal_launches: List[Launch] = []
                internal_transfers: List[Transfer] = []
                for ic_id in kir.internal_comm:
                    ic_op = ops_by_id[ic_id]
                    ic_grp = groups_by_id[ic_op.group]
                    if rank in ic_grp.ranks:
                        seq_idx = group_seq_counters.get((ic_grp.id, rank), 0)
                        group_seq_counters[(ic_grp.id, rank)] = seq_idx + 1
                        m_pos = ic_grp.ranks.index(rank)
                        s_row = ic_op.matrix[m_pos] if (ic_op.kind == "alltoallv" and m_pos < len(ic_op.matrix)) else None
                        r_col = (
                            tuple(ic_op.matrix[i][m_pos] for i in range(len(ic_op.matrix)))
                            if (ic_op.kind == "alltoallv" and len(ic_op.matrix) == len(ic_grp.ranks))
                            else None
                        )
                        internal_launches.append(
                            Launch(
                                op_id=ic_op.id,
                                node_id=node.id,
                                group_id=ic_grp.id,
                                group_ranks=ic_grp.ranks,
                                rank=rank,
                                seq=seq_idx,
                                kind=ic_op.kind,
                                dtype=ic_op.dtype,
                                reduce=ic_op.reduce,
                                bytes=ic_op.bytes,
                                stream=node.stream,
                                send_matrix_row=s_row,
                                recv_matrix_col=r_col,
                            )
                        )
                        internal_transfers.extend(planned_transfers.get(ic_id, ()))

                eff_launch_ns = int(math.ceil((res.launch_ns or ctx.profile.launch_ns) * compile_launch_scale))
                is_pure_vec = (res.aic == 0 and res.aiv > 0)
                read_key = f"stage{s}.act.m{mb}" if node.phase != "update" else f"stage{s}.params"
                write_key = f"stage{s}.out.{node.phase}.m{mb}"
                total_hbm_traffic = kir.hbm_bytes + clone_traffic

                tasks.append(
                    Task(
                        task_id=t_id,
                        event_id=ev_id,
                        node_id=node.id,
                        rank=rank,
                        stage=s,
                        microbatch=mb,
                        stream=node.stream,
                        phase=node.phase,
                        kind="compute",
                        predecessors=tuple(dict.fromkeys(preds)),
                        flops=kir.flops,
                        hbm_traffic_bytes=total_hbm_traffic,
                        dma_bytes=0,
                        launch_ns=eff_launch_ns,
                        req_aic=res.aic,
                        req_aiv=res.aiv,
                        efficiency=res.efficiency,
                        is_pure_vector=is_pure_vec,
                        group_id=None,
                        netlayer=None,
                        payload_bytes=total_hbm_traffic,
                        launches=tuple(internal_launches),
                        transfers=tuple(internal_transfers),
                        acquires_on_start=tuple(acquires),
                        releases_on_end=tuple(releases),
                        cache_read_keys=((read_key, total_hbm_traffic // 2),) if total_hbm_traffic > 0 else (),
                        cache_write_keys=((write_key, total_hbm_traffic - total_hbm_traffic // 2),)
                        if total_hbm_traffic > 0
                        else (),
                        static_resident_bytes=mem.static_resident_bytes,
                    )
                )

                # Schedule asynchronous D2H activation offload right after last forward node of mb.
                if is_last_fwd and has_act_offload and mem.saved_activation_per_mb > 0:
                    off_tid = f"dma_offload.s{s}.r{rank}.m{mb}"
                    tasks.append(
                        Task(
                            task_id=off_tid,
                            event_id=off_tid,
                            node_id=node.id,
                            rank=rank,
                            stage=s,
                            microbatch=mb,
                            stream="dma_offload",
                            phase="forward",
                            kind="other",
                            predecessors=(t_id,),
                            flops=0,
                            hbm_traffic_bytes=mem.saved_activation_per_mb,
                            dma_bytes=mem.saved_activation_per_mb,
                            launch_ns=tree.host_launch_ns,
                            req_aic=0,
                            req_aiv=0,
                            efficiency=1.0,
                            is_pure_vector=False,
                            payload_bytes=mem.saved_activation_per_mb,
                            releases_on_end=(saved_alloc_id,),
                            static_resident_bytes=mem.static_resident_bytes,
                        )
                    )
                    offload_done_task[(rank, mb)] = off_tid

                # Schedule D2H optimizer state writeback after update when virtual_optimizer is enabled.
                if node.phase == "update" and rank in opt_h2d_task and fsir.options.virtual_optimizer and mem.optimizer_swap_bytes > 0:
                    d2h_tid = f"opt_swap_d2h.s{s}.r{rank}"
                    swap_alloc_id = f"opt_swap_buf.s{s}.r{rank}"
                    if not any(tk.task_id == d2h_tid for tk in tasks):
                        tasks.append(
                            Task(
                                task_id=d2h_tid,
                                event_id=d2h_tid,
                                node_id=node.id,
                                rank=rank,
                                stage=s,
                                microbatch=0,
                                stream="dma_swap",
                                phase="update",
                                kind="other",
                                predecessors=(t_id,),
                                flops=0,
                                hbm_traffic_bytes=mem.optimizer_swap_bytes,
                                dma_bytes=mem.optimizer_swap_bytes,
                                launch_ns=tree.host_launch_ns,
                                req_aic=0,
                                req_aiv=0,
                                efficiency=1.0,
                                is_pure_vector=False,
                                payload_bytes=mem.optimizer_swap_bytes,
                                releases_on_end=(swap_alloc_id,),
                                static_resident_bytes=mem.static_resident_bytes,
                            )
                        )

        if ("ascend_infra_bench" in ctx.profile.rules
                or ctx.profile.id in ("ms_v3_moe", "tt_v4_graph")):
            from .shadow_workloads import expand_dense_tasks
            from .structural_lowering import active_transforms
            return expand_dense_tasks(tasks, fsir, ctx, active_transforms(fsir))
        return tuple(tasks)

    def replay(
        self,
        tasks: Sequence[Task],
        ctx: RunContext,
        static_resident_by_rank: Optional[Mapping[int, int]] = None,
    ) -> Sequence[Event]:
        """Replay expanded Tasks on the Shared Host-Device Timeline with fluid bandwidth & AIV contention."""
        if not tasks:
            return ()

        tree = ChipToSystemComponentTree.build(ctx.profile, ctx.topology)
        task_by_id: Dict[str, Task] = {t.task_id: t for t in tasks}

        def _stream_queue_key(t: Task) -> Tuple[int, str]:
            # Full-duplex directional P2P queue pairs use separate send/recv channels per P2P group.
            if t.comm_op is not None and t.comm_op.kind == "p2p" and t.group_id is not None:
                return (t.rank, f"{t.stream}.p2p.{t.group_id}")
            return (t.rank, t.stream)

        # Wire same-(rank, stream_queue) FIFO ordering edges alongside explicit DAG predecessors.
        all_preds: Dict[str, List[str]] = {t.task_id: list(t.predecessors) for t in tasks}
        last_on_stream: Dict[Tuple[int, str], str] = {}
        for t in tasks:
            sk = _stream_queue_key(t)
            prev_tid = last_on_stream.get(sk)
            if prev_tid is not None and prev_tid != t.task_id and prev_tid not in all_preds[t.task_id]:
                all_preds[t.task_id].append(prev_tid)
            last_on_stream[sk] = t.task_id

        # Build forward adjacency & indegrees; verify acyclicity of expanded wait-graph.
        dependents: Dict[str, List[str]] = {t.task_id: [] for t in tasks}
        indegree: Dict[str, int] = {}
        for tid, p_list in all_preds.items():
            valid_ps = [p for p in p_list if p in task_by_id]
            all_preds[tid] = valid_ps
            indegree[tid] = len(valid_ps)
            for p in valid_ps:
                dependents[p].append(tid)

        # Group collective member tasks by `collective_key`.
        coll_members: Dict[str, List[str]] = {}
        for t in tasks:
            if t.collective_key is not None:
                coll_members.setdefault(t.collective_key, []).append(t.task_id)

        # Per-rank resource state & memory ledgers & L2 cache simulators.
        ranks_present = sorted({t.rank for t in tasks})
        inferred_static: Dict[int, int] = {}
        for t in tasks:
            if t.static_resident_bytes > inferred_static.get(t.rank, 0):
                inferred_static[t.rank] = t.static_resident_bytes
        ledgers: Dict[int, RankMemoryLedger] = {
            r: RankMemoryLedger(
                static_bytes=(
                    static_resident_by_rank.get(r, inferred_static.get(r, ctx.profile.reserve_bytes))
                    if static_resident_by_rank
                    else inferred_static.get(r, ctx.profile.reserve_bytes)
                ),
                budget_bytes=ctx.topology.hbm_bytes,
            )
            for r in ranks_present
        }
        l2_caches: Dict[int, StatefulL2CacheSimulator] = {
            r: StatefulL2CacheSimulator(tree.l2_capacity_bytes) for r in ranks_present
        }
        aic_in_use: Dict[int, int] = {r: 0 for r in ranks_present}
        comm_aiv_in_use: Dict[int, int] = {r: 0 for r in ranks_present}
        stream_busy_by: Dict[Tuple[int, str], Optional[str]] = {}
        last_stream_finisher: Dict[Tuple[int, str], Tuple[int, str]] = {}
        last_aic_releaser: Dict[int, Tuple[int, str]] = {}
        last_aiv_releaser: Dict[int, Tuple[int, str]] = {}
        host_free_ns: Dict[int, int] = {r: 0 for r in ranks_present}
        host_last_event: Dict[int, str] = {}
        dma_busy: Dict[int, Optional[str]] = {r: None for r in ranks_present}
        last_dma_finisher: Dict[int, Tuple[int, str]] = {}

        # Active fluid execution state.
        # Compute / DMA tasks integrate continuous progress `rem_units` in [0, 1e9] at instantaneous rate.
        # Collective waves step through `phases` with shared `link_flow_counts[link_id]`.
        link_flow_counts: Dict[str, int] = {}
        link_bw_cache: Dict[str, int] = {}

        def get_link_bw(lid: str) -> int:
            bw = link_bw_cache.get(lid)
            if bw is None:
                bw = link_capacity_bytes_s(ctx.topology, lid)
                link_bw_cache[lid] = bw
            return bw

        @dataclass
        class _ActiveCompute:
            task: Task
            start_ns: int
            last_update_ns: int
            rem_compute_flops: float
            rem_hbm_bytes: float
            rem_dma_bytes: float
            fixed_overhead_rem_ns: float
            base_flops_rate_ns: float  # FLOPs per ns at 0 comm AIV contention
            req_hbm_rate_ns: float     # Requested HBM B/ns
            req_dma_rate_ns: float     # Requested DMA B/ns
            resolved_preds: Tuple[str, ...]
            peak_hbm_seen: int
            version: int = 0

        @dataclass
        class _ActiveCollective:
            coll_key: str
            member_tasks: List[Task]
            member_start_ns: Dict[str, int]
            member_preds: Dict[str, Tuple[str, ...]]
            member_peak_hbm: Dict[str, int]
            phases: List[List[Transfer]]
            phase_idx: int
            last_update_ns: int
            phase_alpha_rem_ns: float
            transfer_rem_bytes: List[float]
            rank_tr_indices: Dict[int, Tuple[List[int], List[int]]]  # rank -> (tx_indices, rx_indices)
            active_links: List[str]
            fixed_ctrl_rem_ns: float
            version: int = 0

        active_computes: Dict[str, _ActiveCompute] = {}
        active_collectives: Dict[str, _ActiveCollective] = {}
        rank_active_computes: Dict[int, Set[str]] = {r: set() for r in ranks_present}
        rank_active_collectives: Dict[int, Set[str]] = {r: set() for r in ranks_present}
        link_active_collectives: Dict[str, Set[str]] = {}

        # Min-heaps:
        # `ready_heap`: `(ready_ns, rank, stream, event_id, task_id)`
        # `waiting_coll_ready`: `coll_key -> Dict[task_id, (ready_ns, blocking_preds)]`
        # `completion_heap`: `(est_end_ns, kind_tag, key, version)`
        ready_heap: List[Tuple[int, int, str, str, str]] = []
        dep_ready_ns: Dict[str, int] = {}
        finished_end_ns: Dict[str, int] = {}
        finished_end_by_eid: Dict[str, int] = {}
        finished_event_id: Dict[str, str] = {}
        emitted_events: List[Event] = []

        for t in tasks:
            if indegree[t.task_id] == 0:
                dep_ready_ns[t.task_id] = 0
                heapq.heappush(ready_heap, (0, t.rank, t.stream, t.event_id, t.task_id))

        waiting_coll: Dict[str, Dict[str, Tuple[int, List[str]]]] = {}
        deferred_local: List[Tuple[int, str]] = []  # tasks waiting for local stream/AIV/DMA release
        completion_heap: List[Tuple[int, int, str, int]] = []

        def rank_hbm_scale(rank: int) -> float:
            n_comp = len(rank_active_computes[rank])
            n_coll = len(rank_active_collectives[rank])
            if n_comp == 0 and n_coll == 0:
                return 1.0
            cap_b_ns = tree.hbm_bandwidth_bytes_s * 1e-9
            demand_b_per_ns = 0.0
            for cid in rank_active_computes[rank]:
                ac = active_computes[cid]
                if ac.rem_hbm_bytes > 1e-6:
                    demand_b_per_ns += ac.req_hbm_rate_ns
            for ckid in rank_active_collectives[rank]:
                acol = active_collectives[ckid]
                if acol.phase_idx < len(acol.phases):
                    ph_trs = acol.phases[acol.phase_idx]
                    tx_idxs, rx_idxs = acol.rank_tr_indices.get(rank, ([], []))
                    tx_b_ns = 0.0
                    for tr_i in tx_idxs:
                        if acol.transfer_rem_bytes[tr_i] > 1e-6:
                            tr = ph_trs[tr_i]
                            if not tr.links:
                                tx_b_ns += cap_b_ns
                            else:
                                tx_b_ns += min(
                                    (get_link_bw(lid) * 1e-9) / max(1, link_flow_counts.get(lid, 1))
                                    for lid in tr.links
                                )
                    rx_b_ns = 0.0
                    for tr_i in rx_idxs:
                        if acol.transfer_rem_bytes[tr_i] > 1e-6:
                            tr = ph_trs[tr_i]
                            if not tr.links:
                                rx_b_ns += cap_b_ns
                            else:
                                rx_b_ns += min(
                                    (get_link_bw(lid) * 1e-9) / max(1, link_flow_counts.get(lid, 1))
                                    for lid in tr.links
                                )
                    # Full-duplex NIC DMA shares HBM bandwidth against max directional flow unless contended by compute/other streams.
                    demand_b_per_ns += max(tx_b_ns, rx_b_ns)
            if demand_b_per_ns <= cap_b_ns or demand_b_per_ns <= 1e-12:
                return 1.0
            return cap_b_ns / demand_b_per_ns

        # Freeze the rates for each scheduled interval. Advancing one sibling
        # first must not retroactively give its bandwidth to another sibling.
        scheduled_hbm = {}
        scheduled_flow = {}

        def advance_compute(ac: _ActiveCompute, now_ns: int) -> None:
            dt = now_ns - ac.last_update_ns
            if dt <= 0:
                ac.last_update_ns = now_ns
                return
            rem_dt = float(dt)
            if ac.fixed_overhead_rem_ns > 0.0:
                used = min(rem_dt, ac.fixed_overhead_rem_ns)
                ac.fixed_overhead_rem_ns -= used
                rem_dt -= used
            if rem_dt > 0.0:
                r = ac.task.rank
                q_aiv = comm_aiv_in_use[r]
                if ac.task.is_pure_vector:
                    aiv_factor = max(0.0, float(tree.aiv_cores - q_aiv) / float(max(1, tree.aiv_cores)))
                else:
                    aiv_factor = 1.0
                eff_flops_ns = ac.base_flops_rate_ns * aiv_factor
                if eff_flops_ns > 0.0 and ac.rem_compute_flops > 0.0:
                    ac.rem_compute_flops = max(0.0, ac.rem_compute_flops - eff_flops_ns * rem_dt)
                hbm_scale = scheduled_hbm[ac.task.task_id]
                if ac.req_hbm_rate_ns > 0.0 and ac.rem_hbm_bytes > 0.0:
                    # Wait for AIV if pure vector compute is completely paused by AIV comm saturation.
                    mem_active = 0.0 if (ac.task.is_pure_vector and aiv_factor <= 0.0) else 1.0
                    ac.rem_hbm_bytes = max(0.0, ac.rem_hbm_bytes - ac.req_hbm_rate_ns * hbm_scale * mem_active * rem_dt)
                if ac.req_dma_rate_ns > 0.0 and ac.rem_dma_bytes > 0.0:
                    ac.rem_dma_bytes = max(0.0, ac.rem_dma_bytes - ac.req_dma_rate_ns * rem_dt)
            ac.last_update_ns = now_ns

        def schedule_compute_end(ac: _ActiveCompute, now_ns: int) -> None:
            r = ac.task.rank
            q_aiv = comm_aiv_in_use[r]
            if ac.task.is_pure_vector:
                aiv_factor = max(0.0, float(tree.aiv_cores - q_aiv) / float(max(1, tree.aiv_cores)))
            else:
                aiv_factor = 1.0
            if ac.task.is_pure_vector and aiv_factor <= 0.0 and (ac.rem_compute_flops > 1e-6 or ac.rem_hbm_bytes > 1e-6):
                # Paused until concurrent AIV communication releases AIV cores.
                ac.version += 1
                return
            t_comp = (ac.rem_compute_flops / (ac.base_flops_rate_ns * aiv_factor)) if (ac.rem_compute_flops > 1e-6 and ac.base_flops_rate_ns * aiv_factor > 0) else 0.0
            hbm_scale = rank_hbm_scale(r)
            scheduled_hbm[ac.task.task_id] = hbm_scale
            eff_hbm_ns = ac.req_hbm_rate_ns * hbm_scale
            t_hbm = (ac.rem_hbm_bytes / eff_hbm_ns) if (ac.rem_hbm_bytes > 1e-6 and eff_hbm_ns > 0) else 0.0
            t_dma = (ac.rem_dma_bytes / ac.req_dma_rate_ns) if (ac.rem_dma_bytes > 1e-6 and ac.req_dma_rate_ns > 0) else 0.0
            rem_ns = ac.fixed_overhead_rem_ns + max(t_comp, t_hbm, t_dma)
            est_end = now_ns + max(0, int(math.ceil(rem_ns - 1e-9)))
            if est_end <= ac.start_ns:
                est_end = ac.start_ns + 1
            ac.version += 1
            heapq.heappush(completion_heap, (est_end, 0, ac.task.task_id, ac.version))

        def register_phase_links(acol: _ActiveCollective) -> None:
            acol.active_links.clear()
            acol.rank_tr_indices.clear()
            if acol.phase_idx >= len(acol.phases):
                return
            ph_trs = acol.phases[acol.phase_idx]
            acol.phase_alpha_rem_ns = float(
                max((tr.rounds * tr.alpha_ns for tr in ph_trs), default=0)
            )
            acol.transfer_rem_bytes = [float(tr.bytes) for tr in ph_trs]
            used_links: Set[str] = set()
            for idx_t, tr in enumerate(ph_trs):
                tx_l, rx_l = acol.rank_tr_indices.setdefault(tr.src, ([], []))
                tx_l.append(idx_t)
                if tr.dst != tr.src:
                    _, rx_dst = acol.rank_tr_indices.setdefault(tr.dst, ([], []))
                    rx_dst.append(idx_t)
                for lid in tr.links:
                    link_flow_counts[lid] = link_flow_counts.get(lid, 0) + 1
                    used_links.add(lid)
                    link_active_collectives.setdefault(lid, set()).add(acol.coll_key)
            acol.active_links.extend(sorted(used_links))

        def unregister_phase_links(acol: _ActiveCollective) -> Set[str]:
            affected: Set[str] = set()
            if acol.phase_idx < len(acol.phases):
                for tr in acol.phases[acol.phase_idx]:
                    for lid in tr.links:
                        affected.update(link_active_collectives.get(lid, ()))
                        cur = link_flow_counts.get(lid, 0) - 1
                        if cur <= 0:
                            link_flow_counts.pop(lid, None)
                        else:
                            link_flow_counts[lid] = cur
            for lid in acol.active_links:
                s = link_active_collectives.get(lid)
                if s is not None:
                    s.discard(acol.coll_key)
                    if not s:
                        link_active_collectives.pop(lid, None)
            acol.active_links.clear()
            affected.discard(acol.coll_key)
            return affected

        def transfer_rate_b_per_ns(tr: Transfer) -> float:
            src_scale = rank_hbm_scale(tr.src)
            dst_scale = rank_hbm_scale(tr.dst)
            mem_scale = min(src_scale, dst_scale)
            if not tr.links:
                return (tree.hbm_bandwidth_bytes_s * 1e-9) * mem_scale
            net_rate = min(
                (get_link_bw(lid) * 1e-9) / float(max(1, link_flow_counts.get(lid, 1)))
                for lid in tr.links
            )
            return min(net_rate, (tree.hbm_bandwidth_bytes_s * 1e-9)) * mem_scale

        def advance_collective(acol: _ActiveCollective, now_ns: int) -> None:
            dt = now_ns - acol.last_update_ns
            if dt <= 0:
                acol.last_update_ns = now_ns
                return
            rem_dt = float(dt)
            if acol.fixed_ctrl_rem_ns > 0.0:
                used = min(rem_dt, acol.fixed_ctrl_rem_ns)
                acol.fixed_ctrl_rem_ns -= used
                rem_dt -= used
            if rem_dt > 0.0 and acol.phase_idx < len(acol.phases):
                if acol.phase_alpha_rem_ns > 0.0:
                    used_a = min(rem_dt, acol.phase_alpha_rem_ns)
                    acol.phase_alpha_rem_ns -= used_a
                    rem_dt -= used_a
                if rem_dt > 0.0:
                    ph_trs = acol.phases[acol.phase_idx]
                    for i, tr in enumerate(ph_trs):
                        if acol.transfer_rem_bytes[i] > 1e-6:
                            rate = scheduled_flow[acol.coll_key][i]
                            if rate > 0.0:
                                acol.transfer_rem_bytes[i] = max(0.0, acol.transfer_rem_bytes[i] - rate * rem_dt)
            acol.last_update_ns = now_ns

        def schedule_collective_phase_or_end(acol: _ActiveCollective, now_ns: int) -> None:
            rem_ns = acol.fixed_ctrl_rem_ns
            scheduled_flow[acol.coll_key] = {}
            if acol.phase_idx < len(acol.phases):
                rem_ns += acol.phase_alpha_rem_ns
                ph_trs = acol.phases[acol.phase_idx]
                max_tx = 0.0
                for i, tr in enumerate(ph_trs):
                    rem_b = acol.transfer_rem_bytes[i]
                    if rem_b > 1e-6:
                        rate = transfer_rate_b_per_ns(tr)
                        scheduled_flow[acol.coll_key][i] = rate
                        tx = (rem_b / rate) if rate > 0.0 else 1e12
                        if tx > max_tx:
                            max_tx = tx
                rem_ns += max_tx
            est_end = now_ns + max(0, int(math.ceil(rem_ns - 1e-9)))
            min_required = max(acol.member_start_ns.values()) + (1 if acol.phase_idx + 1 >= len(acol.phases) else 0)
            if est_end < min_required:
                est_end = min_required
            acol.version += 1
            heapq.heappush(completion_heap, (est_end, 1, acol.coll_key, acol.version))

        def refresh_affected(dirty_ranks: Set[int], dirty_colls: Set[str], now_ns: int) -> None:
            comp_to_update: Set[str] = set()
            coll_to_update: Set[str] = set(dirty_colls)
            for r in dirty_ranks:
                comp_to_update.update(rank_active_computes.get(r, ()))
                coll_to_update.update(rank_active_collectives.get(r, ()))
            for cid in comp_to_update:
                ac = active_computes.get(cid)
                if ac is not None:
                    advance_compute(ac, now_ns)
            for ckid in coll_to_update:
                acol = active_collectives.get(ckid)
                if acol is not None:
                    advance_collective(acol, now_ns)
            for cid in comp_to_update:
                ac = active_computes.get(cid)
                if ac is not None:
                    schedule_compute_end(ac, now_ns)
            for ckid in coll_to_update:
                acol = active_collectives.get(ckid)
                if acol is not None:
                    schedule_collective_phase_or_end(acol, now_ns)

        def on_task_finished(t: Task, end_ns: int, start_ns: int, preds_ev: Tuple[str, ...], peak_hbm: int) -> None:
            for rel_id in t.releases_on_end:
                ledgers[t.rank].release(rel_id)
            sk_done = _stream_queue_key(t)
            stream_busy_by[sk_done] = None
            last_stream_finisher[sk_done] = (end_ns, t.event_id)
            if t.req_aic > 0:
                aic_in_use[t.rank] = max(0, aic_in_use[t.rank] - t.req_aic)
                last_aic_releaser[t.rank] = (end_ns, t.event_id)
            if t.dma_bytes > 0:
                dma_busy[t.rank] = None
                last_dma_finisher[t.rank] = (end_ns, t.event_id)

            actual_end = max(start_ns + 1, end_ns)
            safe_preds = tuple(
                pid for pid in preds_ev if pid in finished_end_by_eid and finished_end_by_eid[pid] <= start_ns
            )
            finished_end_ns[t.task_id] = actual_end
            finished_end_by_eid[t.event_id] = actual_end
            finished_event_id[t.task_id] = t.event_id
            emitted_events.append(
                Event(
                    event_id=t.event_id,
                    node_id=t.node_id,
                    rank=t.rank,
                    stream=t.stream,
                    start_ns=start_ns,
                    end_ns=actual_end,
                    predecessors=safe_preds,
                    kind=t.kind if t.kind in ("compute", "comm", "bubble", "other") else "other",
                    group_id=t.group_id if t.kind == "comm" else None,
                    netlayer=t.netlayer if t.kind == "comm" else None,
                    bytes=t.payload_bytes,
                    hbm_bytes=peak_hbm,
                )
            )
            for child_id in dependents.get(t.task_id, ()):
                indegree[child_id] -= 1
                prev_r = dep_ready_ns.get(child_id, 0)
                if end_ns > prev_r:
                    dep_ready_ns[child_id] = end_ns
                if indegree[child_id] == 0:
                    ct = task_by_id[child_id]
                    heapq.heappush(
                        ready_heap,
                        (dep_ready_ns.get(child_id, end_ns), ct.rank, ct.stream, ct.event_id, child_id),
                    )

        def try_admit_local(t: Task, now_ns: int, dirty_ranks: Set[int], dirty_colls: Set[str]) -> bool:
            sk = _stream_queue_key(t)
            if stream_busy_by.get(sk) is not None:
                return False
            if t.dma_bytes > 0 and dma_busy.get(t.rank) is not None:
                return False
            if t.req_aic > 0 and aic_in_use[t.rank] + t.req_aic > tree.aic_cores:
                return False
            if t.kind == "comm" and t.req_aiv > 0:
                if comm_aiv_in_use[t.rank] + t.req_aiv > tree.aiv_cores:
                    return False
            if t.is_pure_vector and comm_aiv_in_use[t.rank] >= tree.aiv_cores:
                return False

            # Resolve causal + resource-blocking predecessors (all guaranteed already finished <= now_ns).
            pred_eids: List[str] = []
            for p_tid in all_preds[t.task_id]:
                peid = finished_event_id.get(p_tid)
                if peid is not None and peid not in pred_eids:
                    pred_eids.append(peid)
            sf = last_stream_finisher.get(sk)
            if sf is not None and sf[0] <= now_ns and sf[1] not in pred_eids:
                pred_eids.append(sf[1])
            if t.req_aic > 0 and t.rank in last_aic_releaser:
                cf = last_aic_releaser[t.rank]
                if cf[0] <= now_ns and cf[1] not in pred_eids:
                    pred_eids.append(cf[1])
            if t.dma_bytes > 0:
                df = last_dma_finisher.get(t.rank)
                if df is not None and df[0] <= now_ns and df[1] not in pred_eids:
                    pred_eids.append(df[1])
            if t.is_pure_vector and t.rank in last_aiv_releaser:
                af = last_aiv_releaser[t.rank]
                if af[0] <= now_ns and af[1] not in pred_eids:
                    pred_eids.append(af[1])

            # Host dispatch queue serialization when launch_ns > 0.
            host_wait_ns = 0
            if t.launch_ns > 0:
                if host_free_ns[t.rank] > now_ns:
                    host_wait_ns = host_free_ns[t.rank] - now_ns
                    he = host_last_event.get(t.rank)
                    if he is not None and he not in pred_eids and he in finished_event_id.values():
                        pred_eids.append(he)
                host_free_ns[t.rank] = max(now_ns, host_free_ns[t.rank]) + min(t.launch_ns, max(50, tree.host_launch_ns // 2 or t.launch_ns))
                host_last_event[t.rank] = t.event_id

            # Acquire HBM allocations on start & update rank peak watermark.
            ledger = ledgers[t.rank]
            peak_here = ledger.current_bytes
            if peak_here > ledger.peak_bytes:
                ledger.peak_bytes = peak_here
            for hold in t.acquires_on_start:
                w = ledger.acquire(hold, now_ns, t.node_id)
                if w > peak_here:
                    peak_here = w

            # Simulate stateful L2 cache traffic to determine external HBM traffic bytes.
            l2 = l2_caches[t.rank]
            ext_hbm_bytes = t.hbm_traffic_bytes
            if not tree.synthetic_ideal and t.hbm_traffic_bytes > 0:
                wb_extra = 0
                for c_key, c_sz in t.cache_read_keys:
                    _hit, _miss, wb = l2.access(c_key, c_sz, is_write=False)
                    wb_extra += wb
                for c_key, c_sz in t.cache_write_keys:
                    _hit, _miss, wb = l2.access(c_key, c_sz, is_write=True)
                    wb_extra += wb
                # Keep Architecture §6.1 Roofline lower bound intact: external miss/writeback can only >= baseline B.
                ext_hbm_bytes = t.hbm_traffic_bytes + wb_extra

            if t.collective_key is not None:
                stream_busy_by[sk] = t.task_id
                if t.req_aiv > 0:
                    comm_aiv_in_use[t.rank] += t.req_aiv
                    dirty_ranks.add(t.rank)
                ck = t.collective_key
                slot = waiting_coll.setdefault(ck, {})
                slot[t.task_id] = (now_ns, pred_eids)
                expected_members = coll_members[ck]
                if len(slot) == len(expected_members):
                    waiting_coll.pop(ck, None)
                    m_tasks = [task_by_id[mid] for mid in expected_members]
                    m_starts: Dict[str, int] = {}
                    m_preds: Dict[str, Tuple[str, ...]] = {}
                    m_peaks: Dict[str, int] = {}
                    # Identify single deterministic bottleneck arrival predecessor (`min` event_id at `now_ns`) in O(P).
                    bottleneck_pred: Optional[str] = None
                    for mid in expected_members:
                        arr_t, p_list = slot[mid]
                        if arr_t == now_ns and p_list:
                            cand_p = p_list[-1]
                            if bottleneck_pred is None or cand_p < bottleneck_pred:
                                bottleneck_pred = cand_p
                    for mt in m_tasks:
                        _arr_ns, p_eids = slot[mt.task_id]
                        if bottleneck_pred is not None and bottleneck_pred not in p_eids:
                            merged_t = (*p_eids, bottleneck_pred)
                        else:
                            merged_t = tuple(p_eids)
                        m_starts[mt.task_id] = now_ns
                        m_preds[mt.task_id] = merged_t
                        m_peaks[mt.task_id] = ledgers[mt.rank].current_bytes
                        rank_active_collectives[mt.rank].add(ck)
                        dirty_ranks.add(mt.rank)

                    # Group transfers into ordered barrier phases.
                    rep_trs = m_tasks[0].transfers
                    by_ph: Dict[int, List[Transfer]] = {}
                    for tr in rep_trs:
                        by_ph.setdefault(tr.phase_idx, []).append(tr)
                    ordered_phases = [by_ph[k] for k in sorted(by_ph.keys())]

                    acol = _ActiveCollective(
                        coll_key=ck,
                        member_tasks=m_tasks,
                        member_start_ns=m_starts,
                        member_preds=m_preds,
                        member_peak_hbm=m_peaks,
                        phases=ordered_phases,
                        phase_idx=0,
                        last_update_ns=now_ns,
                        phase_alpha_rem_ns=0.0,
                        transfer_rem_bytes=[],
                        rank_tr_indices={},
                        active_links=[],
                        fixed_ctrl_rem_ns=float(m_tasks[0].launch_ns + host_wait_ns),
                    )
                    active_collectives[ck] = acol
                    register_phase_links(acol)
                    for lid in acol.active_links:
                        dirty_colls.update(link_active_collectives.get(lid, ()))
                    dirty_colls.add(ck)
                return True

            # Compute / DMA / Megakernel task admission.
            stream_busy_by[sk] = t.task_id
            if t.req_aic > 0:
                aic_in_use[t.rank] += t.req_aic
            if t.dma_bytes > 0:
                dma_busy[t.rank] = t.task_id

            if t.is_pure_vector:
                core_frac = float(max(1, t.req_aiv)) / float(max(1, tree.aiv_cores))
                p_eff = tree.vector_peak_flops_s * core_frac * t.efficiency
            else:
                core_frac = float(max(1, t.req_aic or tree.aic_cores)) / float(max(1, tree.aic_cores))
                p_eff = tree.cube_peak_flops_s * core_frac * t.efficiency

            bw_eff = tree.hbm_bandwidth_bytes_s * (t.efficiency if t.kind == "compute" else 1.0)
            # If Megakernel embeds `transfers`, include network transfer floor in fixed/comm work.
            embedded_comm_ns = 0.0
            if t.transfers:
                by_ph_m: Dict[int, List[Transfer]] = {}
                for tr in t.transfers:
                    by_ph_m.setdefault(tr.phase_idx, []).append(tr)
                for ph_list in by_ph_m.values():
                    ph_a = max((tr.rounds * tr.alpha_ns for tr in ph_list), default=0)
                    ph_b = max(
                        ((tr.bytes * 1e9) / float(max(1, tr.plane_bytes_s)) for tr in ph_list if tr.links),
                        default=0.0,
                    )
                    embedded_comm_ns += ph_a + ph_b

            ac = _ActiveCompute(
                task=t,
                start_ns=now_ns,
                last_update_ns=now_ns,
                rem_compute_flops=float(t.flops),
                rem_hbm_bytes=float(ext_hbm_bytes),
                rem_dma_bytes=float(t.dma_bytes),
                fixed_overhead_rem_ns=float(t.launch_ns + host_wait_ns) + embedded_comm_ns,
                base_flops_rate_ns=max(1e-9, p_eff * 1e-9),
                req_hbm_rate_ns=max(1e-9, bw_eff * 1e-9) if ext_hbm_bytes > 0 else 0.0,
                req_dma_rate_ns=max(1e-9, tree.host_dma_bytes_s * 1e-9) if t.dma_bytes > 0 else 0.0,
                resolved_preds=tuple(pred_eids),
                peak_hbm_seen=peak_here,
            )
            active_computes[t.task_id] = ac
            rank_active_computes[t.rank].add(t.task_id)
            dirty_ranks.add(t.rank)
            return True

        # Main Discrete-Event Simulation Loop.
        now_ns = 0
        while ready_heap or completion_heap or deferred_local:
            # Determine next simulation timestamp.
            next_comp_ns: Optional[int] = None
            while completion_heap:
                c_ns, c_tag, c_key, c_ver = completion_heap[0]
                if c_tag == 0:
                    ac_obj = active_computes.get(c_key)
                    if ac_obj is None or ac_obj.version != c_ver:
                        heapq.heappop(completion_heap)
                        continue
                else:
                    col_obj = active_collectives.get(c_key)
                    if col_obj is None or col_obj.version != c_ver:
                        heapq.heappop(completion_heap)
                        continue
                next_comp_ns = c_ns
                break

            next_ready_ns = ready_heap[0][0] if ready_heap else None
            if next_comp_ns is None and next_ready_ns is None:
                break
            if next_comp_ns is not None and (next_ready_ns is None or next_comp_ns <= next_ready_ns):
                now_ns = max(now_ns, next_comp_ns)
            else:
                now_ns = max(now_ns, next_ready_ns)  # type: ignore[arg-type]

            dirty_ranks: Set[int] = set()
            dirty_colls: Set[str] = set()
            any_released = False

            # 1. Process all completions & resource releases at `now_ns` FIRST (§6.1).
            while completion_heap:
                c_ns, c_tag, c_key, c_ver = completion_heap[0]
                if c_tag == 0:
                    ac_obj = active_computes.get(c_key)
                    if ac_obj is None or ac_obj.version != c_ver:
                        heapq.heappop(completion_heap)
                        continue
                else:
                    col_obj = active_collectives.get(c_key)
                    if col_obj is None or col_obj.version != c_ver:
                        heapq.heappop(completion_heap)
                        continue
                if c_ns > now_ns:
                    break
                heapq.heappop(completion_heap)

                if c_tag == 0:
                    ac_cur = active_computes[c_key]
                    r = ac_cur.task.rank
                    # Advance all active tasks sharing rank `r` up to `now_ns` BEFORE releasing `c_key`.
                    for sib_id in list(rank_active_computes[r]):
                        advance_compute(active_computes[sib_id], now_ns)
                    for sib_ck in list(rank_active_collectives[r]):
                        advance_collective(active_collectives[sib_ck], now_ns)
                    scheduled_hbm.pop(c_key, None)
                    ac_done = active_computes.pop(c_key)
                    rank_active_computes[r].discard(c_key)
                    peak_hbm = max(ac_done.peak_hbm_seen, ledgers[r].current_bytes)
                    on_task_finished(ac_done.task, now_ns, ac_done.start_ns, ac_done.resolved_preds, peak_hbm)
                    dirty_ranks.add(r)
                    any_released = True
                else:
                    acol = active_collectives[c_key]
                    # Advance `acol` and all tasks sharing its ranks or links up to `now_ns` BEFORE releasing resources.
                    advance_collective(acol, now_ns)
                    for mt in acol.member_tasks:
                        for sib_id in list(rank_active_computes[mt.rank]):
                            advance_compute(active_computes[sib_id], now_ns)
                        for sib_ck in list(rank_active_collectives[mt.rank]):
                            if sib_ck != c_key:
                                advance_collective(active_collectives[sib_ck], now_ns)
                    for lid in list(acol.active_links):
                        for sib_ck in list(link_active_collectives.get(lid, ())):
                            if sib_ck != c_key and sib_ck in active_collectives:
                                advance_collective(active_collectives[sib_ck], now_ns)
                    other_colls = unregister_phase_links(acol)
                    dirty_colls.update(other_colls)
                    acol.phase_idx += 1
                    if acol.phase_idx < len(acol.phases):
                        register_phase_links(acol)
                        for lid in acol.active_links:
                            dirty_colls.update(link_active_collectives.get(lid, ()))
                        dirty_colls.add(c_key)
                        for mt in acol.member_tasks:
                            dirty_ranks.add(mt.rank)
                    else:
                        scheduled_flow.pop(c_key, None)
                        active_collectives.pop(c_key, None)
                        for mt in acol.member_tasks:
                            rank_active_collectives[mt.rank].discard(c_key)
                            if mt.req_aiv > 0:
                                comm_aiv_in_use[mt.rank] = max(0, comm_aiv_in_use[mt.rank] - mt.req_aiv)
                                last_aiv_releaser[mt.rank] = (now_ns, mt.event_id)
                            pk = max(acol.member_peak_hbm[mt.task_id], ledgers[mt.rank].current_bytes)
                            on_task_finished(
                                mt,
                                now_ns,
                                acol.member_start_ns[mt.task_id],
                                acol.member_preds[mt.task_id],
                                pk,
                            )
                            dirty_ranks.add(mt.rank)
                        any_released = True

            # Refresh instantaneous watermark on active tasks of ranks whose memory changed.
            for r in dirty_ranks:
                cur_m = ledgers[r].current_bytes
                for cid in rank_active_computes[r]:
                    if cur_m > active_computes[cid].peak_hbm_seen:
                        active_computes[cid].peak_hbm_seen = cur_m
                for ckid in rank_active_collectives[r]:
                    ac_c = active_collectives[ckid]
                    for mt in ac_c.member_tasks:
                        if mt.rank == r and cur_m > ac_c.member_peak_hbm[mt.task_id]:
                            ac_c.member_peak_hbm[mt.task_id] = cur_m

            # 2. Retry any locally deferred tasks if resources were released, then pop ready_heap <= now_ns.
            candidates_now: List[Tuple[int, int, str, str, str]] = []
            if any_released and deferred_local:
                for orig_r_ns, d_tid in deferred_local:
                    dt_obj = task_by_id[d_tid]
                    candidates_now.append((orig_r_ns, dt_obj.rank, dt_obj.stream, dt_obj.event_id, d_tid))
                deferred_local.clear()

            while ready_heap and ready_heap[0][0] <= now_ns:
                candidates_now.append(heapq.heappop(ready_heap))

            if candidates_now:
                # Advance existing active work on affected ranks to `now_ns` BEFORE changing resource shares.
                cand_ranks = {item[1] for item in candidates_now}
                for r in cand_ranks:
                    for cid in rank_active_computes[r]:
                        advance_compute(active_computes[cid], now_ns)
                    for ckid in rank_active_collectives[r]:
                        advance_collective(active_collectives[ckid], now_ns)

                candidates_now.sort()
                still_deferred: List[Tuple[int, str]] = []
                for orig_r_ns, _r, _st, _eid, tid in candidates_now:
                    t_obj = task_by_id[tid]
                    if not try_admit_local(t_obj, now_ns, dirty_ranks, dirty_colls):
                        still_deferred.append((orig_r_ns, tid))
                deferred_local.extend(still_deferred)

            if dirty_ranks or dirty_colls:
                refresh_affected(dirty_ranks, dirty_colls, now_ns)

            # Check for stall (no active completions in flight, no future ready tasks, yet unfinished tasks remain).
            if not active_computes and not active_collectives and not ready_heap:
                break

        # Append derived pipeline bubble events for PP > 1 visualization (excluded from resource ledger per §3).
        emitted_events.sort(key=lambda e: (e.start_ns, e.end_ns, e.rank, e.event_id))
        return tuple(emitted_events)

    def _derive_pipeline_bubbles(
        self,
        real_events: Sequence[Event],
        fsir: FSIR,
        step_ns: int,
    ) -> Tuple[float, Tuple[Event, ...]]:
        """Compute `bubble_ratio` across stages excluding comm-exclusive waits and optimizer time."""
        pp = fsir.parallel.pp
        if pp <= 1 or not real_events or step_ns <= 0:
            return 0.0, ()

        stage_ranks, _, _ = _stage_rank_mapping(fsir)
        upd_node_ids = {n.id for n in fsir.graph.nodes if n.phase == "update"}
        min_start = min(e.start_ns for e in real_events)
        upd_starts = [e.start_ns for e in real_events if e.node_id in upd_node_ids]
        pre_update_end = min(upd_starts) if upd_starts else (min_start + step_ns)
        pre_update_end = max(min_start, min(min_start + step_ns, pre_update_end))
        if pre_update_end <= min_start:
            return 0.0, ()

        events_by_rank: Dict[int, List[Event]] = {}
        for ev in real_events:
            events_by_rank.setdefault(ev.rank, []).append(ev)

        total_bubble_ns = 0
        bubble_events: List[Event] = []
        for s in range(pp):
            s_ranks = stage_ranks.get(s, ())
            if not s_ranks:
                continue
            busy: List[Tuple[int, int]] = []
            for r in s_ranks:
                for ev in events_by_rank.get(r, ()):
                    if ev.node_id in upd_node_ids or ev.kind == "bubble":
                        continue
                    # Active compute OR active comm excludes the slot from pipeline microbatch starvation bubble.
                    if ev.kind in ("compute", "comm", "other"):
                        cs = max(min_start, ev.start_ns)
                        ce = min(pre_update_end, ev.end_ns)
                        if ce > cs:
                            busy.append((cs, ce))
            merged_busy = _merge_intervals(busy)
            gaps = _subtract_intervals((min_start, pre_update_end), merged_busy)
            rep_rank = s_ranks[0]
            for g_idx, (gs, ge) in enumerate(gaps):
                total_bubble_ns += ge - gs
                bubble_events.append(
                    Event(
                        event_id=f"bubble.s{s}.r{rep_rank}.b{g_idx}",
                        node_id=f"bubble.s{s}",
                        rank=rep_rank,
                        stream="pipeline",
                        start_ns=gs,
                        end_ns=ge,
                        predecessors=(),
                        kind="bubble",
                        group_id=None,
                        netlayer=None,
                        bytes=0,
                        hbm_bytes=0,
                    )
                )

        ratio = total_bubble_ns / float(pp * step_ns)
        return min(1.0, max(0.0, ratio)), tuple(bubble_events)

    def measure(self, events: Sequence[Event], fsir: FSIR, ctx: RunContext) -> Metrics:
        """Compute canonical five-objective Metrics from a replayed Event timeline (Architecture §3)."""
        real_events = [e for e in events if e.kind != "bubble"]
        if not real_events:
            raise ValueError("cannot measure empty event trace")

        min_start = min(e.start_ns for e in real_events)
        max_end = max(e.end_ns for e in real_events)
        raw_step_ns = max(1, max_end - min_start)

        # Apply exact-bucket Sim2Real calibration if active.
        step_ns = raw_step_ns
        if ctx.calibration.calibration_id != "raw" and ctx.calibration.buckets:
            topo_dig = digest(ctx.topology)
            e2e_bucket = make_calibration_bucket(
                arch=ctx.topology.arch,
                stack_rev=ctx.profile.stack_rev,
                framework=fsir.framework,
                topology_digest=topo_dig,
                netlayer="step",
                kind="e2e",
                engine="mixed",
                algorithm="mixed",
                dtype=fsir.sched.dtype,
                size_bin=size_bucket(sum(op.bytes for op in fsir.comm.ops)),
                skew_bin="uniform",
                concurrency=1,
            )
            if e2e_bucket in ctx.calibration.buckets:
                step_ns = self._cal_mem.predict(raw_step_ns, e2e_bucket, ctx.calibration)
            else:
                ctx_bucket = make_calibration_bucket(
                    arch=ctx.topology.arch,
                    stack_rev=ctx.profile.stack_rev,
                    framework="context_" + ctx.context_id[:12],
                    topology_digest=topo_dig,
                    netlayer="step",
                    kind="step",
                    engine="python",
                    algorithm="step",
                    dtype="mixed",
                    size_bin="step",
                    skew_bin="uniform",
                    concurrency=1,
                )
                if ctx_bucket in ctx.calibration.buckets:
                    step_ns = self._cal_mem.predict(raw_step_ns, ctx_bucket, ctx.calibration)

        # Exact integer numerator/denominator before final float division preserves exact ratios (e.g. 2/3, 2/9).
        mfu_num = fsir.workload.useful_flops * 1_000_000_000
        mfu_den = step_ns * fsir.parallel.world_size * ctx.topology.peak_flops_s
        mfu = mfu_num / mfu_den

        peak_hbm_bytes = max(e.hbm_bytes for e in real_events)
        bubble_ratio, _ = self._derive_pipeline_bubbles(real_events, fsir, raw_step_ns)

        # Critical-path exposed communication:
        # 1. Pre-merge effective compute intervals per rank in O(E log(E/W)).
        comp_by_rank_raw: Dict[int, List[Tuple[int, int]]] = {}
        ev_by_id: Dict[str, Event] = {}
        for ev in real_events:
            ev_by_id[ev.event_id] = ev
            if ev.kind == "compute":
                comp_by_rank_raw.setdefault(ev.rank, []).append((ev.start_ns, ev.end_ns))
        comp_by_rank: Dict[int, List[Tuple[int, int]]] = {
            r: _merge_intervals(ivs) for r, ivs in comp_by_rank_raw.items()
        }

        # 2. Longest critical path DP over topological order, deterministic tie-breaking by `event_id`.
        ordered_evs = sorted(real_events, key=lambda e: (e.start_ns, e.end_ns, e.event_id))
        path_span: Dict[str, int] = {}
        best_pred: Dict[str, Optional[str]] = {}
        for ev in ordered_evs:
            dur = ev.end_ns - ev.start_ns
            chosen_p: Optional[str] = None
            best_score: Optional[Tuple[int, int, str]] = None
            for pid in ev.predecessors:
                pev = ev_by_id.get(pid)
                if pev is None or pev.end_ns > ev.start_ns:
                    continue
                cand_span = path_span.get(pid, pev.end_ns - pev.start_ns) + dur
                # Prefer tightest predecessor (`pev.end_ns` closest to `ev.start_ns`), then longest span,
                # then lexicographically smallest `event_id` for deterministic tie-breaking.
                cand_key = (pev.end_ns, cand_span)
                if chosen_p is None:
                    chosen_p = pid
                    best_score = (cand_key[0], cand_key[1], pid)
                else:
                    assert best_score is not None
                    if (
                        cand_key[0] > best_score[0]
                        or (cand_key[0] == best_score[0] and cand_key[1] > best_score[1])
                        or (cand_key[0] == best_score[0] and cand_key[1] == best_score[1] and pid < best_score[2])
                    ):
                        chosen_p = pid
                        best_score = (cand_key[0], cand_key[1], pid)
            best_pred[ev.event_id] = chosen_p
            path_span[ev.event_id] = best_score[1] if best_score is not None else dur

        # Pick terminal event achieving `max_end`, tie-broken by longest `path_span` then `event_id`.
        terminals = [e for e in ordered_evs if e.end_ns == max_end]
        terminals.sort(key=lambda e: (-path_span[e.event_id], e.event_id))
        cur_eid: Optional[str] = terminals[0].event_id
        cp_events: List[Event] = []
        visited_cp: Set[str] = set()
        while cur_eid is not None and cur_eid not in visited_cp:
            visited_cp.add(cur_eid)
            cp_events.append(ev_by_id[cur_eid])
            cur_eid = best_pred.get(cur_eid)

        exposed_comm_intervals: List[Tuple[int, int]] = []
        for ev in cp_events:
            if ev.kind == "comm":
                rank_comp = comp_by_rank.get(ev.rank, ())
                exposed_comm_intervals.extend(_subtract_intervals((ev.start_ns, ev.end_ns), rank_comp))

        merged_exposed = _merge_intervals(exposed_comm_intervals)
        exposed_ns = sum(e - s for s, e in merged_exposed)
        comm_exposed_ratio = min(1.0, max(0.0, exposed_ns / raw_step_ns))

        return Metrics(
            mfu=mfu,
            step_ns=step_ns,
            peak_hbm_bytes=peak_hbm_bytes,
            bubble_ratio=bubble_ratio,
            comm_exposed_ratio=comm_exposed_ratio,
        )

    def simulate(self, candidate: Candidate, ctx: RunContext) -> Simulation:
        """Execute full V1 gate (domain/liveness/OOM/precision + Chip-to-System replay + optional HCCL-VM)."""
        fsir = candidate.fsir
        fid = fsir_id(fsir)
        gid = candidate.genome.genome_id
        cal_id = None if ctx.calibration.calibration_id == "raw" else ctx.calibration.calibration_id

        if ctx.backend not in ("python", "auto", "hccl-vm", "python_hccl_vm"):
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend="python",
                verdict="unsupported",
                metrics=None,
                issues=(Issue("CAPABILITY", "comm", "unknown_simulation_backend", (), (), None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Strict `hccl-vm` mode must fail fast & honestly if external VM CLI is unavailable.
        strict_vm = ctx.backend in ("hccl-vm", "python_hccl_vm")
        default_res_backend = "python_hccl_vm" if strict_vm else "python"

        pre_verdict, pre_issues = self._precheck(fsir, ctx)
        if pre_verdict is not None:
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict=pre_verdict,  # type: ignore[arg-type]
                metrics=None,
                issues=tuple(pre_issues),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        try:
            tasks = self.expand(fsir, ctx)
        except UnreachableRouteError:
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=(Issue("CAPABILITY", "comm", "unreachable_topology_route", (), (), None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())
        except ValueError:
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=(Issue("COUNT_MISMATCH", "comm", "collective_plan_invalid", (), (), None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Verify collective conservation, group rendezvous, and cross-group ordering across all launches.
        all_launches = [ln for t in tasks for ln in t.launches]
        coll_issues = check_collectives(all_launches)
        if coll_issues:
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=tuple(coll_issues),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Verify full expanded wait-graph liveness (including same-stream FIFO + cross-stream deps + rendezvous).
        wait_adj: Dict[str, List[str]] = {t.task_id: list(t.predecessors) for t in tasks}
        last_st: Dict[Tuple[int, str], str] = {}
        for t in tasks:
            sk = (
                (t.rank, f"{t.stream}.p2p.{t.group_id}")
                if (t.comm_op is not None and t.comm_op.kind == "p2p" and t.group_id is not None)
                else (t.rank, t.stream)
            )
            if sk in last_st and last_st[sk] != t.task_id:
                wait_adj[t.task_id].append(last_st[sk])
            last_st[sk] = t.task_id

        # Unite collective member predecessors so cross-rank rendezvous cycles are caught in O(V + E).
        coll_sync_nodes: Dict[str, List[str]] = {}
        for t in tasks:
            if t.collective_key is not None:
                sync_id = f"__sync__.{t.collective_key}"
                coll_sync_nodes.setdefault(sync_id, []).extend(wait_adj[t.task_id])
                wait_adj[t.task_id].append(sync_id)
        for sync_id, sync_preds in coll_sync_nodes.items():
            wait_adj[sync_id] = list(dict.fromkeys(sync_preds))

        sccs = _tarjan_cycles(wait_adj)
        if sccs:
            task_lookup = {t.task_id: t for t in tasks}
            cyc_issues: List[Issue] = []
            for scc in sccs:
                real_tids = [x for x in scc if x in task_lookup]
                refs = tuple(dict.fromkeys(task_lookup[x].node_id for x in real_tids)) or ("graph",)
                ranks = tuple(sorted({task_lookup[x].rank for x in real_tids}))
                cyc_issues.append(Issue("DEADLOCK", "graph", "wait_graph_cycle", refs, ranks, None))
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=tuple(cyc_issues),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Compute per-rank static resident memory from white-box StageMemoryEstimate.
        _, rank_to_stage, _ = _stage_rank_mapping(fsir)
        stage_mem = {s: _compute_stage_memory(fsir, ctx.profile, s) for s in range(fsir.parallel.pp)}
        static_by_rank = {
            r: stage_mem[rank_to_stage.get(r, 0)].static_resident_bytes
            for r in range(fsir.parallel.world_size)
        }

        events = list(self.replay(tasks, ctx, static_resident_by_rank=static_by_rank))

        # Liveness post-check: every expanded task MUST have completed and emitted an Event.
        if len(events) != len(tasks):
            done_eids = {e.event_id for e in events}
            stuck = [t for t in tasks if t.event_id not in done_eids]
            refs = tuple(dict.fromkeys(t.node_id for t in stuck[:8]))
            ranks = tuple(sorted({t.rank for t in stuck}))
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=(Issue("DEADLOCK", "comm", "uncompleted_tasks_stall", refs, ranks, None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Dynamic HBM OOM scanline check across all ranks.
        oom_ranks = sorted({e.rank for e in events if e.hbm_bytes > ctx.topology.hbm_bytes})
        if oom_ranks:
            peak_ev = max(events, key=lambda e: (e.hbm_bytes, -e.rank))
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=(Issue("HBM_OOM", "sched", "dynamic_hbm_exceeded", (peak_ev.node_id,), tuple(oom_ranks), None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Derive pipeline bubble display events if PP > 1, then measure 5 canonical Metrics.
        raw_min = min(e.start_ns for e in events) if events else 0
        raw_max = max(e.end_ns for e in events) if events else 1
        _, bubble_evs = self._derive_pipeline_bubbles(events, fsir, max(1, raw_max - raw_min))
        if bubble_evs:
            events.extend(bubble_evs)
            events.sort(key=lambda e: (e.start_ns, e.end_ns, e.rank, e.event_id))

        final_events = tuple(events)
        metrics = self.measure(final_events, fsir, ctx)
        if not (0.0 <= metrics.mfu <= 1.0):
            res = Result(
                schema="autotango.result.v1",
                run_id=ctx.run_id,
                trial_id=ctx.trial_id,
                genome_id=gid,
                fsir_id=fid,
                context_id=ctx.context_id,
                level="V1",
                backend=default_res_backend,
                verdict="reject",
                metrics=None,
                issues=(Issue("CAPABILITY", "kir", "mfu_exceeds_unity", ("workload",), (), None),),
                trace_id=None,
                receipt_id=None,
                calibration_id=cal_id,
                vm=VM("skip", "skip", "skip", (), None),
            )
            return Simulation(res, ())

        # Backend dispatch: 'python' vs 'auto' vs 'hccl-vm' ('python_hccl_vm').
        vm_record = VM("skip", "skip", "skip", (), None)
        res_backend = "python"
        diag_issues: List[Issue] = []

        if ctx.backend in ("auto", "hccl-vm", "python_hccl_vm"):
            exe_path = self._bridge.detect()
            has_remote = self._bridge._executor._remote_runner is not None
            if exe_path is None and not has_remote:
                vm_record = VM("unavailable", "skip", "skip", (), None)
                diag_issues.append(Issue("VM_UNAVAILABLE", "comm", "hccl_vm_not_installed", (), (), None))
                if strict_vm:
                    res = Result(
                        schema="autotango.result.v1",
                        run_id=ctx.run_id,
                        trial_id=ctx.trial_id,
                        genome_id=gid,
                        fsir_id=fid,
                        context_id=ctx.context_id,
                        level="V1",
                        backend="python_hccl_vm",
                        verdict="unsupported",
                        metrics=None,
                        issues=tuple(diag_issues),
                        trace_id=None,
                        receipt_id=None,
                        calibration_id=cal_id,
                        vm=vm_record,
                    )
                    return Simulation(res, ())
            else:
                plan = self._bridge.plan(fsir, ctx)
                if not plan.steps:
                    diag_issues.extend(plan.issues)
                    if strict_vm:
                        res = Result(
                            schema="autotango.result.v1",
                            run_id=ctx.run_id,
                            trial_id=ctx.trial_id,
                            genome_id=gid,
                            fsir_id=fid,
                            context_id=ctx.context_id,
                            level="V1",
                            backend="python_hccl_vm",
                            verdict="unsupported",
                            metrics=None,
                            issues=tuple(diag_issues) or (Issue("CAPABILITY", "comm", "no_matching_vm_plan", (), (), None),),
                            trace_id=None,
                            receipt_id=None,
                            calibration_id=cal_id,
                            vm=VM("skip", "skip", "skip", (), None),
                        )
                        return Simulation(res, ())
                else:
                    vm_record = self._bridge.run(plan, timeout_s=self._vm_timeout_s)
                    if vm_record.runner == "unavailable":
                        diag_issues.append(Issue("VM_UNAVAILABLE", "comm", "unregistered_runtime", (), (), None))
                        if strict_vm:
                            res = Result("autotango.result.v1", ctx.run_id, ctx.trial_id, gid, fid,
                                         ctx.context_id, "V1", "python_hccl_vm", "unsupported",
                                         None, tuple(diag_issues), None, None, cal_id, vm_record)
                            return Simulation(res, ())
                    else:
                        res_backend = "python_hccl_vm"
                        # Architecture §6.2.2: Any executed semantic failure overrides predicted speedup (no silent fallback).
                        checker_ok = vm_record.checker in ("pass", "unsupported")
                        if vm_record.runner != "pass" or vm_record.self_check != "pass" or not checker_ok:
                            err_code = "CHECKER_FAILED" if vm_record.checker == "fail" else "VM_TIMEOUT"
                            diag_issues.append(
                                Issue(err_code, "comm", "hccl_vm_verification_failed", plan.coverage, (), None)
                            )
                            res = Result(
                                schema="autotango.result.v1",
                                run_id=ctx.run_id,
                                trial_id=ctx.trial_id,
                                genome_id=gid,
                                fsir_id=fid,
                                context_id=ctx.context_id,
                                level="V1",
                                backend="python_hccl_vm",
                                verdict="reject",
                                metrics=None,
                                issues=tuple(diag_issues),
                                trace_id=None,
                                receipt_id=None,
                                calibration_id=cal_id,
                                vm=vm_record,
                            )
                            return Simulation(res, ())

        trace_key = digest(final_events) if final_events else None
        result = Result(
            schema="autotango.result.v1",
            run_id=ctx.run_id,
            trial_id=ctx.trial_id,
            genome_id=gid,
            fsir_id=fid,
            context_id=ctx.context_id,
            level="V1",
            backend=res_backend,  # type: ignore[arg-type]
            verdict="pass",
            metrics=metrics,
            issues=tuple(diag_issues),
            trace_id=trace_key,
            receipt_id=None,
            calibration_id=cal_id,
            vm=vm_record,
        )
        return Simulation(result, final_events)
