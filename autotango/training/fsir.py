"""Tango-FSIR v1 normalization, deterministic rank-group generation, and closure rebuild."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .contracts import (
    LAYERS,
    Chunk,
    CommIR,
    Edge,
    FSIR,
    GraphIR,
    Group,
    Issue,
    KIR,
    Layer,
    Node,
    Op,
    Options,
    ParallelIR,
    Plane,
    Profile,
    SchedIR,
    Workload,
    fsir_id,
)
from .ports import Change, RunContext

DTYPE_BYTES: Dict[str, int] = {
    "fp8": 1,
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "int32": 4,
}


def effective_ep_etp(fsir: FSIR) -> Tuple[int, int]:
    """Derive effective (EP, ETP) respecting MindSpeed tp_extend_ep folding."""
    p = fsir.parallel
    if fsir.framework == "mindspeed" and fsir.options.tp_extend_ep:
        return p.tp * p.ep, 1
    return p.ep, p.etp


def partition_layers(total_layers: int, pp: int) -> Tuple[Tuple[int, ...], ...]:
    """Partition [0, total_layers) into pp contiguous non-empty stages."""
    if pp <= 0 or total_layers < pp:
        return tuple((i,) for i in range(max(1, total_layers)))
    base = total_layers // pp
    rem = total_layers % pp
    stages: List[Tuple[int, ...]] = []
    cursor = 0
    for s in range(pp):
        cnt = base + (1 if s < rem else 0)
        stages.append(tuple(range(cursor, cursor + cnt)))
        cursor += cnt
    return tuple(stages)


def valid_stage_partition(stages: Sequence[Sequence[int]], total_layers: int, pp: int) -> bool:
    if len(stages) != pp:
        return False
    flat = [layer for st in stages for layer in st]
    return len(flat) == total_layers and set(flat) == set(range(total_layers)) and all(len(st) > 0 for st in stages)


def _align_bytes(val: int, align: int = 32) -> int:
    if val <= 0:
        return align
    return ((val + align - 1) // align) * align


def _build_skew_matrix(group_size: int, total_bytes: int, elem_bytes: int) -> Tuple[Tuple[int, ...], ...]:
    """Construct a deterministic symmetric aligned AllToAllV matrix summing to total_bytes."""
    if group_size <= 0:
        return ()
    if group_size == 1:
        return ((_align_bytes(total_bytes, max(4, elem_bytes)),),)
    unit = max(32, elem_bytes * 16)
    cells = group_size * group_size
    base = max(unit, ((total_bytes // cells) // unit) * unit)
    mat = [[base for _ in range(group_size)] for _ in range(group_size)]
    delta = max(elem_bytes, (base // 8 // elem_bytes) * elem_bytes)
    if delta > 0 and group_size >= 2:
        for i in range(group_size):
            j = (i + 1) % group_size
            if i < j and mat[i][i] > delta and mat[j][j] > delta:
                mat[i][j] += delta
                mat[j][i] += delta
                mat[i][i] -= delta
                mat[j][j] -= delta
    return tuple(tuple(row) for row in mat)


def build_groups(fsir: FSIR) -> Tuple[Group, ...]:
    """Deterministically build dense, expert, FSDP, and pipeline p2p rank groups from ParallelIR."""
    p = fsir.parallel
    w = p.world_size
    d = p.dp_shard * p.dp_replicate
    if len(p.rank_order) != w or set(p.rank_order) != set(range(w)):
        return p.groups
    if d * p.tp * p.pp * p.cp != w:
        return p.groups

    # 5D coordinate layout: (pp, dp_replicate, dp_shard, cp, tp) -> rank_order[idx]
    def rank_at(pp_i: int, dr_i: int, ds_i: int, cp_i: int, tp_i: int) -> int:
        idx = (((pp_i * p.dp_replicate + dr_i) * p.dp_shard + ds_i) * p.cp + cp_i) * p.tp + tp_i
        return p.rank_order[idx]

    groups: List[Group] = []

    # 1. Dense DP axis (when fsdp == 'none' and D > 1, or always when referenced)
    if p.fsdp == "none" and d >= 1:
        g_idx = 0
        for pp_i in range(p.pp):
            for cp_i in range(p.cp):
                for tp_i in range(p.tp):
                    members = tuple(
                        rank_at(pp_i, dr_i, ds_i, cp_i, tp_i)
                        for dr_i in range(p.dp_replicate)
                        for ds_i in range(p.dp_shard)
                    )
                    if len(members) > 1 or w == 1:
                        groups.append(Group(f"dp{g_idx}", "dp", members))
                        g_idx += 1
    else:
        if p.dp_shard > 1:
            g_idx = 0
            for pp_i in range(p.pp):
                for dr_i in range(p.dp_replicate):
                    for cp_i in range(p.cp):
                        for tp_i in range(p.tp):
                            members = tuple(
                                rank_at(pp_i, dr_i, ds_i, cp_i, tp_i)
                                for ds_i in range(p.dp_shard)
                            )
                            groups.append(Group(f"dp_shard{g_idx}", "dp_shard", members))
                            g_idx += 1
        if p.dp_replicate > 1:
            g_idx = 0
            for pp_i in range(p.pp):
                for ds_i in range(p.dp_shard):
                    for cp_i in range(p.cp):
                        for tp_i in range(p.tp):
                            members = tuple(
                                rank_at(pp_i, dr_i, ds_i, cp_i, tp_i)
                                for dr_i in range(p.dp_replicate)
                            )
                            groups.append(Group(f"dp_rep{g_idx}", "dp_replicate", members))
                            g_idx += 1

    # 2. TP axis
    if p.tp > 1:
        g_idx = 0
        for pp_i in range(p.pp):
            for dr_i in range(p.dp_replicate):
                for ds_i in range(p.dp_shard):
                    for cp_i in range(p.cp):
                        members = tuple(rank_at(pp_i, dr_i, ds_i, cp_i, tp_i) for tp_i in range(p.tp))
                        groups.append(Group(f"tp{g_idx}", "tp", members))
                        g_idx += 1

    # 3. CP axis
    if p.cp > 1:
        g_idx = 0
        for pp_i in range(p.pp):
            for dr_i in range(p.dp_replicate):
                for ds_i in range(p.dp_shard):
                    for tp_i in range(p.tp):
                        members = tuple(rank_at(pp_i, dr_i, ds_i, cp_i, tp_i) for cp_i in range(p.cp))
                        groups.append(Group(f"cp{g_idx}", "cp", members))
                        g_idx += 1

    # 4. PP axis & directed P2P pairs between adjacent stages
    if p.pp > 1:
        g_idx = 0
        lane_idx = 0
        for dr_i in range(p.dp_replicate):
            for ds_i in range(p.dp_shard):
                for cp_i in range(p.cp):
                    for tp_i in range(p.tp):
                        pp_members = tuple(rank_at(pp_i, dr_i, ds_i, cp_i, tp_i) for pp_i in range(p.pp))
                        groups.append(Group(f"pp{g_idx}", "pp", pp_members))
                        g_idx += 1
                        for s in range(p.pp - 1):
                            r_curr = rank_at(s, dr_i, ds_i, cp_i, tp_i)
                            r_next = rank_at(s + 1, dr_i, ds_i, cp_i, tp_i)
                            groups.append(Group(f"p2p_f_s{s}_l{lane_idx}", "p2p", (r_curr, r_next)))
                            groups.append(Group(f"p2p_b_s{s}_l{lane_idx}", "p2p", (r_next, r_curr)))
                        lane_idx += 1

    # 5. Expert view: EP, ETP, expert_dp (plus TorchTitan DeepEP separate logical groups)
    eff_ep, eff_etp = effective_ep_etp(fsir)
    if fsir.workload.experts > 0 and eff_ep > 1 and w % (p.pp * eff_ep * eff_etp) == 0:
        stage_span = w // p.pp
        edp_deg = stage_span // (eff_ep * eff_etp)
        ep_idx = 0
        etp_idx = 0
        edp_idx = 0
        deepep_groups: List[Group] = []
        for pp_i in range(p.pp):
            stage_ranks = [p.rank_order[pp_i * stage_span + k] for k in range(stage_span)]
            # Within stage_ranks, inner stride is eff_etp, next is eff_ep, outer is edp_deg
            for edp_i in range(edp_deg):
                base = edp_i * (eff_ep * eff_etp)
                for etp_i in range(eff_etp):
                    ep_members = tuple(
                        stage_ranks[base + ep_i * eff_etp + etp_i]
                        for ep_i in range(eff_ep)
                    )
                    groups.append(Group(f"ep{ep_idx}", "ep", ep_members))
                    if fsir.framework == "torchtitan_npu" and fsir.comm.dispatcher == "deepep":
                        deepep_groups.append(Group(f"ep_deepep{ep_idx}", "ep", ep_members))
                    ep_idx += 1
                if eff_etp > 1:
                    for ep_i in range(eff_ep):
                        etp_members = tuple(
                            stage_ranks[base + ep_i * eff_etp + etp_i]
                            for etp_i in range(eff_etp)
                        )
                        groups.append(Group(f"etp{etp_idx}", "etp", etp_members))
                        etp_idx += 1
            if 1 < edp_deg <= 64:
                for ep_i in range(eff_ep):
                    for etp_i in range(eff_etp):
                        edp_members = tuple(
                            stage_ranks[edp_i * (eff_ep * eff_etp) + ep_i * eff_etp + etp_i]
                            for edp_i in range(edp_deg)
                        )
                        groups.append(Group(f"expert_dp{edp_idx}", "expert_dp", edp_members))
                        edp_idx += 1
        groups.extend(deepep_groups)

    return tuple(groups)


def _op_role_key(op_id: str) -> str:
    """Extract stage/role prefix before trailing group suffix so tuning survives group count changes."""
    for marker in ("_ep_deepep", "_ep", "_tp", "_cp", "_dp_shard", "_dp_rep", "_dp", "_p2p"):
        pos = op_id.find(marker)
        if pos != -1:
            return op_id[:pos]
    return op_id


def _is_already_canonical_custom(fsir: FSIR) -> bool:
    """Preserve minimal custom/synthetic FSIRs (e.g. §2.2 PAIR) when already self-consistent."""
    if fsir.workload.experts > 0 or not fsir.graph.nodes or not fsir.kir:
        return False
    node_ids = {n.id for n in fsir.graph.nodes}
    kir_ids = {k.id for k in fsir.kir}
    op_ids = {o.id for o in fsir.comm.ops}
    grp_ids = {g.id for g in fsir.parallel.groups}
    for n in fsir.graph.nodes:
        if n.ref not in kir_ids and n.ref not in op_ids:
            return False
        if any(dep not in node_ids for dep in n.deps):
            return False
    for o in fsir.comm.ops:
        if o.group not in grp_ids:
            return False
        holders = sum(1 for n in fsir.graph.nodes if n.ref == o.id) + sum(
            1 for k in fsir.kir if o.id in k.internal_comm
        )
        if holders != 1:
            return False
    return True


def _select_netlayers_for_group(
    group: Group,
    rank_order: Tuple[int, ...],
    planes: Optional[Sequence[Plane]],
) -> Tuple[int, ...]:
    if not planes:
        return (0,)
    ordered_planes = sorted(planes, key=lambda pl: (pl.group_size, pl.netlayer))
    if len(group.ranks) <= 1:
        return (ordered_planes[0].netlayer,)
    pos_map = {r: idx for idx, r in enumerate(rank_order)} if len(set(rank_order)) == len(rank_order) else {}
    positions = [pos_map.get(r, r) for r in group.ranks]
    for pl in ordered_planes:
        if len({pos // pl.group_size for pos in positions}) == 1:
            disabled = {(pair[0], pair[1]) for pair in pl.disabled_pairs if len(pair) == 2}
            if not disabled or not any(
                (group.ranks[i], group.ranks[(i + 1) % len(group.ranks)]) in disabled
                for i in range(len(group.ranks))
            ):
                return (pl.netlayer,)
    return (ordered_planes[-1].netlayer,)


def _synthesize_execution_layers(
    fsir: FSIR,
    profile: Profile,
    *,
    preserve_kir_metrics: bool = False,
    planes: Optional[Sequence[Plane]] = None,
    keep_explicit_netlayers: bool = False,
) -> FSIR:
    """Synthesize stage-aggregated KIRs, CommIR ops, GraphIR nodes, and typed Edges."""
    wload = fsir.workload
    sched = fsir.sched
    par = fsir.parallel
    graph = fsir.graph
    comm = fsir.comm
    opts = fsir.options

    groups = build_groups(fsir)
    par = replace(par, groups=groups)

    stage_span = par.world_size // par.pp
    rank_to_stage: Dict[int, int] = {}
    for s in range(par.pp):
        for k in range(stage_span):
            rank_to_stage[par.rank_order[s * stage_span + k]] = s

    # Map existing Ops and KIRs to preserve Carbon B's tuning mutations
    existing_ops_by_id: Dict[str, Op] = {o.id: o for o in comm.ops}
    existing_ops_by_role: Dict[str, Op] = {}
    for o in comm.ops:
        rk = _op_role_key(o.id)
        if rk not in existing_ops_by_role:
            existing_ops_by_role[rk] = o
    existing_kirs: Dict[str, KIR] = {k.id: k for k in fsir.kir}
    planes_by_id: Dict[int, Plane] = {pl.netlayer: pl for pl in planes} if planes else {}
    pos_map = (
        {r: idx for idx, r in enumerate(par.rank_order)}
        if len(par.rank_order) == par.world_size and set(par.rank_order) == set(range(par.world_size))
        else {}
    )

    def _netlayers_reachable(nls: Tuple[int, ...], group: Group) -> bool:
        if not planes_by_id:
            return bool(nls)
        if any(nl not in planes_by_id for nl in nls):
            return False
        if len(group.ranks) <= 1:
            return True
        positions = [pos_map.get(r, r) for r in group.ranks]
        return any(len({pos // planes_by_id[nl].group_size for pos in positions}) == 1 for nl in nls)

    def tune_op(
        op_id: str,
        group: Group,
        kind: str,
        dtype: str,
        reduce_op: str,
        nbytes: int,
        matrix: Tuple[Tuple[int, ...], ...],
        default_alg: str = "ring",
        default_eng: str = "AIV",
        default_chunks: int = 1,
    ) -> Op:
        prev = existing_ops_by_id.get(op_id) or existing_ops_by_role.get(_op_role_key(op_id))
        alg = prev.algorithm if prev is not None else default_alg
        if kind == "p2p":
            alg = "direct"
        elif prev is None and len(group.ranks) >= 16 and (len(group.ranks) & (len(group.ranks) - 1) == 0):
            alg = "hd"
        eng = prev.engine if prev is not None else default_eng
        chunks = prev.chunks if prev is not None else default_chunks
        if (
            fsir.framework == "torchtitan_npu"
            and graph.mode == "graph_trainer"
            and graph.ep_overlap in ("fixed", "auto")
            and group.axis == "ep"
            and chunks < 2
        ):
            chunks = 2
        auto_nl = _select_netlayers_for_group(group, par.rank_order, planes)
        if prev is not None and prev.netlayers:
            if keep_explicit_netlayers or _netlayers_reachable(prev.netlayers, group):
                nls = prev.netlayers
            else:
                nls = auto_nl
        else:
            nls = auto_nl
        return Op(
            id=op_id,
            group=group.id,
            kind=kind,  # type: ignore[arg-type]
            dtype=dtype,  # type: ignore[arg-type]
            reduce=reduce_op,  # type: ignore[arg-type]
            bytes=nbytes,
            matrix=matrix,
            algorithm=alg,  # type: ignore[arg-type]
            engine=eng,  # type: ignore[arg-type]
            netlayers=nls,
            chunks=max(1, chunks),
        )

    def tune_kir(
        kir_id: str,
        op_name: str,
        flops: int,
        hbm_bytes: int,
        workspace_bytes: int,
        internal_comm: Tuple[str, ...] = (),
    ) -> KIR:
        prev = existing_kirs.get(kir_id)
        if prev is not None:
            use_flops = prev.flops if (preserve_kir_metrics and prev.flops > 0) else flops
            use_hbm = prev.hbm_bytes if (preserve_kir_metrics and prev.hbm_bytes > 0) else hbm_bytes
            use_ws = prev.workspace_bytes if prev.workspace_bytes > 0 else workspace_bytes
            return KIR(
                id=kir_id,
                op=op_name,
                atoms=prev.atoms,
                asir=prev.asir,
                flops=use_flops,
                hbm_bytes=use_hbm,
                workspace_bytes=use_ws,
                internal_comm=internal_comm,
            )
        return KIR(
            id=kir_id,
            op=op_name,
            atoms=(),
            asir=None,
            flops=flops,
            hbm_bytes=hbm_bytes,
            workspace_bytes=workspace_bytes,
            internal_comm=internal_comm,
        )

    # Compute per-rank per-microbatch useful FLOPs conservation:
    # sum_{all ranks, all microbatches} (fwd + bwd) == workload.useful_flops
    shadow = "ascend_infra_bench" in profile.rules
    rank_step_flops = max(300, wload.useful_flops // par.world_size)
    micro_total_flops = max(300, rank_step_flops // sched.accum)
    fwd_total = max(100, micro_total_flops // 3)
    bwd_total = max(200, micro_total_flops - fwd_total)

    elem_b = DTYPE_BYTES.get(sched.dtype, 2)
    comm_dtype = "fp8" if (opts.dispatch_quant and "dtype.fp8" in profile.capabilities) else sched.dtype
    comm_elem_b = DTYPE_BYTES.get(comm_dtype, elem_b)
    local_tokens = max(1, sched.micro_tokens // max(1, par.tp * par.cp))

    shapes_by_layer = {sh.layer: sh for sh in profile.shapes}
    default_shape = profile.shapes[0] if profile.shapes else None

    is_moe = wload.experts > 0 and comm.dispatcher != "none"
    is_hmc = is_moe and comm.dispatcher == "hmc"
    overlap_on = is_moe and not is_hmc and (
        (fsir.framework == "mindspeed" and opts.moe_overlap and not opts.moe_mc2)
        or (fsir.framework == "torchtitan_npu" and graph.ep_overlap in ("fixed", "auto"))
    )
    micro_repeat: str = "step" if (sched.accum == 1 and par.pp == 1 and sched.schedule == "serial") else "micro"
    if fsir.framework == "torchtitan_npu" or par.pp > 1 or sched.accum > 1 or is_moe:
        micro_repeat = "micro"

    # Group lookup by stage
    def stage_of_group(g: Group) -> int:
        return rank_to_stage.get(g.ranks[0], 0)

    ep_slot = "ep_deepep" if (fsir.framework == "torchtitan_npu" and comm.dispatcher == "deepep") else "ep"
    ep_groups_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    tp_groups_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    cp_groups_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    dp_shard_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    dp_rep_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    dp_dense_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    p2p_fwd_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}
    p2p_bwd_by_stage: Dict[int, List[Group]] = {s: [] for s in range(par.pp)}

    for g in groups:
        st = stage_of_group(g)
        if g.axis == "ep":
            is_deepep_g = g.id.startswith("ep_deepep")
            if (ep_slot == "ep_deepep" and is_deepep_g) or (ep_slot == "ep" and not is_deepep_g):
                ep_groups_by_stage[st].append(g)
        elif g.axis == "tp":
            tp_groups_by_stage[st].append(g)
        elif g.axis == "cp":
            cp_groups_by_stage[st].append(g)
        elif g.axis == "dp_shard":
            dp_shard_by_stage[st].append(g)
        elif g.axis == "dp_replicate":
            dp_rep_by_stage[st].append(g)
        elif g.axis == "dp":
            dp_dense_by_stage[st].append(g)
        elif g.axis == "p2p":
            if g.id.startswith("p2p_f_s"):
                src_s = int(g.id.split("_s")[1].split("_")[0])
                p2p_fwd_by_stage[src_s].append(g)
            elif g.id.startswith("p2p_b_s"):
                dst_s = int(g.id.split("_s")[1].split("_")[0])
                p2p_bwd_by_stage[dst_s].append(g)

    kirs: List[KIR] = []
    ops: List[Op] = []
    nodes: List[Node] = []
    edges: List[Edge] = []

    stage_fwd_end: Dict[int, Tuple[str, ...]] = {}
    prev_p2p_fwd_nodes: Tuple[str, ...] = ()

    # -------------------- FORWARD PASS ACROSS STAGES --------------------
    for s in range(par.pp):
        st_layers = sched.pipeline_stages[s]
        layer_ratio = len(st_layers) / max(1, wload.layers)
        # Scale flops by stage layer share (when balanced, layer_ratio * pp == 1.0 -> exact micro_total_flops)
        st_fwd_flops = max(100, int(round(fwd_total * layer_ratio * par.pp)))
        st_params = sum(
            (shapes_by_layer.get(ly, default_shape).params_bytes if default_shape else 33554432)
            for ly in st_layers
        )
        st_acts = sum(
            (shapes_by_layer.get(ly, default_shape).activation_bytes if default_shape else 16777216)
            for ly in st_layers
        )
        tok_scale = max(0.25, min(4.0, sched.micro_tokens / 4096.0))
        act_bytes = _align_bytes(int(st_acts * tok_scale) // max(1, par.tp * par.cp))
        if sched.recompute == "full":
            saved_act_bytes = max(4096, act_bytes // 4)
        elif sched.recompute == "selective":
            saved_act_bytes = max(4096, act_bytes // 2)
        else:
            saved_act_bytes = act_bytes

        pre_deps: List[str] = list(prev_p2p_fwd_nodes)

        # Optional FSDP2/HSDP/SimpleFSDP pre-forward AllGather on dp_shard
        if par.fsdp in ("fsdp2", "hsdp", "simple") and dp_shard_by_stage[s]:
            ag_nodes: List[str] = []
            ag_shard_bytes = _align_bytes(max(4096, st_params // max(1, par.dp_shard * par.tp * 4)))
            for g in dp_shard_by_stage[s]:
                oid = f"op_s{s}_fsdp_ag_fwd_{g.id}"
                nid = f"n_s{s}_fsdp_ag_fwd_{g.id}"
                ops.append(tune_op(oid, g, "allgather", sched.dtype, "none", ag_shard_bytes, ()))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, tuple(pre_deps)))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                ag_nodes.append(nid)
            pre_deps = ag_nodes

        if not is_moe:
            kid = f"kir_s{s}_dense_fwd"
            nid = f"s{s}_dense_fwd"
            kirs.append(tune_kir(kid, "dense_fwd", st_fwd_flops, saved_act_bytes, 16777216))
            nodes.append(Node(nid, "forward", s, "compute", kid, micro_repeat, tuple(pre_deps)))  # type: ignore[arg-type]
            cur_deps: Tuple[str, ...] = (nid,)
        elif is_hmc:
            # Attention fwd -> HMC MegaMoE fused fwd (internal_comm holds dispatch + combine Ops)
            attn_flops = max(50, int(st_fwd_flops * 0.42))
            moe_flops = max(50, st_fwd_flops - attn_flops)
            k_attn = f"kir_s{s}_attn_fwd"
            n_attn = f"s{s}_attn_fwd"
            kirs.append(tune_kir(k_attn, "stage_attn_fwd", attn_flops, saved_act_bytes // 2, 16777216))
            nodes.append(Node(n_attn, "forward", s, "compute", k_attn, micro_repeat, tuple(pre_deps)))  # type: ignore[arg-type]

            fused_comm_ids: List[str] = []
            ep_bytes_base = _align_bytes(
                min(33554432, max(65536, local_tokens * min(wload.hidden, 1024) * comm_elem_b // 2))
            )
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid_d = f"op_s{s}_disp_fwd_{g.id}"
                oid_c = f"op_s{s}_comb_fwd_{g.id}"
                ops.append(tune_op(oid_d, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                ops.append(tune_op(oid_c, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                fused_comm_ids.extend((oid_d, oid_c))

            k_hmc = f"kir_s{s}_moe_fwd"
            n_hmc = f"s{s}_moe_fwd"
            kirs.append(
                tune_kir(
                    k_hmc,
                    "hmc_mega_moe_fwd",
                    moe_flops,
                    saved_act_bytes - saved_act_bytes // 2,
                    33554432,
                    tuple(fused_comm_ids),
                )
            )
            nodes.append(Node(n_hmc, "forward", s, "compute", k_hmc, micro_repeat, (n_attn,)))  # type: ignore[arg-type]
            for oid in fused_comm_ids:
                edges.append(Edge(k_hmc, oid, "fuses", "megakernel"))
            cur_deps = (n_hmc,)
        else:
            # Standard or Overlapped MoE stage forward
            ep_bytes_base = _align_bytes(
                min(33554432, max(65536, local_tokens * min(wload.hidden, 1024) * comm_elem_b // 2))
            )
            if overlap_on:
                attn_flops = max(40, int(st_fwd_flops * 0.30))
                ovlp_flops = max(30, int(st_fwd_flops * 0.25))
                moe_flops = max(40, st_fwd_flops - attn_flops - ovlp_flops)
            else:
                attn_flops = max(50, int(st_fwd_flops * 0.45))
                ovlp_flops = 0
                moe_flops = max(50, st_fwd_flops - attn_flops)

            k_attn = f"kir_s{s}_attn_fwd"
            n_attn = f"s{s}_attn_fwd"
            kirs.append(tune_kir(k_attn, "stage_attn_fwd", attn_flops, saved_act_bytes // 2, 16777216))
            nodes.append(Node(n_attn, "forward", s, "compute", k_attn, micro_repeat, tuple(pre_deps)))  # type: ignore[arg-type]

            disp_nodes: List[str] = []
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid = f"op_s{s}_disp_fwd_{g.id}"
                nid = f"n_s{s}_disp_fwd_{g.id}"
                if comm.dispatcher == "deepep":
                    mat = _build_skew_matrix(len(g.ranks), ep_bytes, comm_elem_b)
                    mat_sum = sum(sum(r) for r in mat)
                    ops.append(tune_op(oid, g, "alltoallv", comm_dtype, "none", mat_sum, mat))
                elif comm.dispatcher == "allgather":
                    ops.append(tune_op(oid, g, "allgather", comm_dtype, "none", ep_bytes // len(g.ranks), ()))
                else:
                    ops.append(tune_op(oid, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, (n_attn,)))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                disp_nodes.append(nid)

            moe_deps = list(disp_nodes) if disp_nodes else [n_attn]
            if overlap_on:
                # Shared-expert / dual-chunk compute overlaps concurrently with disp_nodes on 'compute' stream
                k_ovlp = f"kir_s{s}_ovlp_fwd"
                n_ovlp = f"s{s}_ovlp_fwd"
                kirs.append(tune_kir(k_ovlp, "stage_ovlp_fwd", ovlp_flops, max(4096, saved_act_bytes // 6), 8388608))
                nodes.append(Node(n_ovlp, "forward", s, "compute", k_ovlp, micro_repeat, (n_attn,)))  # type: ignore[arg-type]
                moe_deps.append(n_ovlp)
                if disp_nodes:
                    edges.append(Edge(n_ovlp, disp_nodes[0], "shares", "aiv_hbm_overlap"))

            k_moe = f"kir_s{s}_moe_fwd"
            n_moe = f"s{s}_moe_fwd"
            rem_hbm = max(4096, saved_act_bytes - saved_act_bytes // 2 - (saved_act_bytes // 6 if overlap_on else 0))
            kirs.append(tune_kir(k_moe, "stage_moe_fwd", moe_flops, rem_hbm, 33554432))
            nodes.append(Node(n_moe, "forward", s, "compute", k_moe, micro_repeat, tuple(moe_deps)))  # type: ignore[arg-type]

            comb_nodes: List[str] = []
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid = f"op_s{s}_comb_fwd_{g.id}"
                nid = f"n_s{s}_comb_fwd_{g.id}"
                if comm.dispatcher == "deepep":
                    mat = _build_skew_matrix(len(g.ranks), ep_bytes, comm_elem_b)
                    mat_sum = sum(sum(r) for r in mat)
                    ops.append(tune_op(oid, g, "alltoallv", comm_dtype, "none", mat_sum, mat))
                elif comm.dispatcher == "allgather":
                    ops.append(tune_op(oid, g, "reduce_scatter", comm_dtype, "sum", ep_bytes, ()))
                else:
                    ops.append(tune_op(oid, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, (n_moe,)))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                comb_nodes.append(nid)
            cur_deps = tuple(comb_nodes) if comb_nodes else (n_moe,)

        # Optional TP communication per stage when TP > 1
        if tp_groups_by_stage[s]:
            tp_nodes: List[str] = []
            tp_bytes = _align_bytes(min(16777216, max(32768, local_tokens * wload.hidden * elem_b // 2)))
            if shadow:
                # Two row-parallel reductions per block, aggregated by phase.
                tp_bytes = _align_bytes(2 * len(st_layers) * sched.micro_tokens * wload.hidden * elem_b)
            tp_kind = "reduce_scatter" if opts.sequence_parallel else "allreduce"
            for g in tp_groups_by_stage[s]:
                oid = f"op_s{s}_tp_fwd_{g.id}"
                nid = f"n_s{s}_tp_fwd_{g.id}"
                ops.append(tune_op(oid, g, tp_kind, sched.dtype, "sum", tp_bytes, ()))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, cur_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                tp_nodes.append(nid)
            cur_deps = tuple(tp_nodes)

        # Optional CP communication per stage when CP > 1
        if cp_groups_by_stage[s]:
            cp_nodes: List[str] = []
            cp_bytes = _align_bytes(min(16777216, max(32768, local_tokens * wload.hidden * elem_b // 2)))
            for g in cp_groups_by_stage[s]:
                oid = f"op_s{s}_cp_fwd_{g.id}"
                nid = f"n_s{s}_cp_fwd_{g.id}"
                ops.append(tune_op(oid, g, "allgather", sched.dtype, "none", cp_bytes, ()))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, cur_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                cp_nodes.append(nid)
            cur_deps = tuple(cp_nodes)

        stage_fwd_end[s] = cur_deps

        # Inter-stage forward P2P
        if s < par.pp - 1 and p2p_fwd_by_stage[s]:
            p2p_nodes: List[str] = []
            p2p_bytes = _align_bytes(min(16777216, max(16384, local_tokens * wload.hidden * elem_b)))
            for g in p2p_fwd_by_stage[s]:
                oid = f"op_{g.id}"
                nid = f"n_{g.id}"
                ops.append(tune_op(oid, g, "p2p", sched.dtype, "none", p2p_bytes, (), default_alg="direct"))
                nodes.append(Node(nid, "forward", s, "comm", oid, micro_repeat, cur_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                p2p_nodes.append(nid)
            prev_p2p_fwd_nodes = tuple(p2p_nodes)
        else:
            prev_p2p_fwd_nodes = ()

    # -------------------- BACKWARD PASS ACROSS STAGES (REVERSE) --------------------
    stage_bwd_end: Dict[int, Tuple[str, ...]] = {}
    prev_p2p_bwd_nodes: Tuple[str, ...] = ()

    for s in range(par.pp - 1, -1, -1):
        st_layers = sched.pipeline_stages[s]
        layer_ratio = len(st_layers) / max(1, wload.layers)
        st_fwd_flops = max(100, int(round(fwd_total * layer_ratio * par.pp)))
        st_bwd_flops = max(200, int(round(bwd_total * layer_ratio * par.pp)))
        st_params = sum(
            (shapes_by_layer.get(ly, default_shape).params_bytes if default_shape else 33554432)
            for ly in st_layers
        )
        st_grads = sum(
            (shapes_by_layer.get(ly, default_shape).grads_bytes if default_shape else 33554432)
            for ly in st_layers
        )

        bwd_entry_deps: List[str] = list(stage_fwd_end[s]) + list(prev_p2p_bwd_nodes)

        # Optional activation recomputation node before backward compute
        recomp_node_id: Optional[str] = None
        if sched.recompute in ("selective", "full"):
            recomp_ratio = 0.35 if sched.recompute == "selective" else 1.0
            recomp_flops = max(40, int(st_fwd_flops * recomp_ratio))
            k_rec = f"kir_s{s}_recomp"
            n_rec = f"s{s}_recomp"
            kirs.append(tune_kir(k_rec, "stage_recomp", recomp_flops, 8388608, 16777216))
            nodes.append(Node(n_rec, "recompute", s, "compute", k_rec, micro_repeat, tuple(bwd_entry_deps)))  # type: ignore[arg-type]
            bwd_entry_deps = [n_rec]
            recomp_node_id = n_rec

        if not is_moe:
            kid = f"kir_s{s}_dense_bwd"
            nid = f"s{s}_dense_bwd"
            kirs.append(tune_kir(kid, "dense_bwd", st_bwd_flops, 16777216, 16777216))
            nodes.append(Node(nid, "backward", s, "compute", kid, micro_repeat, tuple(bwd_entry_deps)))  # type: ignore[arg-type]
            if recomp_node_id:
                edges.append(Edge(recomp_node_id, nid, "invalidates", "recompute_closure"))
            cur_bwd_deps: Tuple[str, ...] = (nid,)
        elif is_hmc:
            moe_bwd_flops = max(100, int(st_bwd_flops * 0.58))
            attn_bwd_flops = max(100, st_bwd_flops - moe_bwd_flops)
            fused_bwd_comm: List[str] = []
            ep_bytes_base = _align_bytes(
                min(33554432, max(65536, local_tokens * min(wload.hidden, 1024) * comm_elem_b // 2))
            )
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid_c = f"op_s{s}_comb_bwd_{g.id}"
                oid_d = f"op_s{s}_disp_bwd_{g.id}"
                ops.append(tune_op(oid_c, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                ops.append(tune_op(oid_d, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                fused_bwd_comm.extend((oid_c, oid_d))

            k_hmc_b = f"kir_s{s}_moe_bwd"
            n_hmc_b = f"s{s}_moe_bwd"
            kirs.append(
                tune_kir(
                    k_hmc_b,
                    "hmc_mega_moe_bwd",
                    moe_bwd_flops,
                    16777216,
                    33554432,
                    tuple(fused_bwd_comm),
                )
            )
            nodes.append(Node(n_hmc_b, "backward", s, "compute", k_hmc_b, micro_repeat, tuple(bwd_entry_deps)))  # type: ignore[arg-type]
            for oid in fused_bwd_comm:
                edges.append(Edge(k_hmc_b, oid, "fuses", "megakernel"))

            k_attn_b = f"kir_s{s}_attn_bwd"
            n_attn_b = f"s{s}_attn_bwd"
            kirs.append(tune_kir(k_attn_b, "stage_attn_bwd", attn_bwd_flops, 16777216, 16777216))
            nodes.append(Node(n_attn_b, "backward", s, "compute", k_attn_b, micro_repeat, (n_hmc_b,)))  # type: ignore[arg-type]
            if recomp_node_id:
                edges.append(Edge(recomp_node_id, n_attn_b, "invalidates", "recompute_closure"))
            cur_bwd_deps = (n_attn_b,)
        else:
            ep_bytes_base = _align_bytes(
                min(33554432, max(65536, local_tokens * min(wload.hidden, 1024) * comm_elem_b // 2))
            )
            if overlap_on:
                ovlp_bwd_flops = max(50, int(st_bwd_flops * 0.22))
                moe_bwd_flops = max(80, int(st_bwd_flops * 0.43))
                attn_bwd_flops = max(70, st_bwd_flops - ovlp_bwd_flops - moe_bwd_flops)
            else:
                ovlp_bwd_flops = 0
                moe_bwd_flops = max(100, int(st_bwd_flops * 0.55))
                attn_bwd_flops = max(100, st_bwd_flops - moe_bwd_flops)

            comb_bwd_nodes: List[str] = []
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid = f"op_s{s}_comb_bwd_{g.id}"
                nid = f"n_s{s}_comb_bwd_{g.id}"
                if comm.dispatcher == "deepep":
                    mat = _build_skew_matrix(len(g.ranks), ep_bytes, comm_elem_b)
                    mat_sum = sum(sum(r) for r in mat)
                    ops.append(tune_op(oid, g, "alltoallv", comm_dtype, "none", mat_sum, mat))
                elif comm.dispatcher == "allgather":
                    ops.append(tune_op(oid, g, "allgather", comm_dtype, "none", ep_bytes // len(g.ranks), ()))
                else:
                    ops.append(tune_op(oid, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                nodes.append(Node(nid, "backward", s, "comm", oid, micro_repeat, tuple(bwd_entry_deps)))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                comb_bwd_nodes.append(nid)

            moe_bwd_deps = list(comb_bwd_nodes) if comb_bwd_nodes else list(bwd_entry_deps)
            if overlap_on:
                # Overlap shared-expert / chunk backward compute concurrently with comb_bwd comm
                k_ovlp_b = f"kir_s{s}_ovlp_bwd"
                n_ovlp_b = f"s{s}_ovlp_bwd"
                kirs.append(tune_kir(k_ovlp_b, "stage_ovlp_bwd", ovlp_bwd_flops, 8388608, 8388608))
                nodes.append(Node(n_ovlp_b, "backward", s, "compute", k_ovlp_b, micro_repeat, tuple(bwd_entry_deps)))  # type: ignore[arg-type]
                moe_bwd_deps.append(n_ovlp_b)
                if comb_bwd_nodes:
                    edges.append(Edge(n_ovlp_b, comb_bwd_nodes[0], "shares", "aiv_hbm_overlap"))

            k_moe_b = f"kir_s{s}_moe_bwd"
            n_moe_b = f"s{s}_moe_bwd"
            kirs.append(tune_kir(k_moe_b, "stage_moe_bwd", moe_bwd_flops, 16777216, 33554432))
            nodes.append(Node(n_moe_b, "backward", s, "compute", k_moe_b, micro_repeat, tuple(moe_bwd_deps)))  # type: ignore[arg-type]

            disp_bwd_nodes: List[str] = []
            for g in ep_groups_by_stage[s]:
                ep_bytes = _align_bytes(ep_bytes_base, len(g.ranks) * comm_elem_b * 32)
                oid = f"op_s{s}_disp_bwd_{g.id}"
                nid = f"n_s{s}_disp_bwd_{g.id}"
                if comm.dispatcher == "deepep":
                    mat = _build_skew_matrix(len(g.ranks), ep_bytes, comm_elem_b)
                    mat_sum = sum(sum(r) for r in mat)
                    ops.append(tune_op(oid, g, "alltoallv", comm_dtype, "none", mat_sum, mat))
                elif comm.dispatcher == "allgather":
                    ops.append(tune_op(oid, g, "reduce_scatter", comm_dtype, "sum", ep_bytes, ()))
                else:
                    ops.append(tune_op(oid, g, "alltoall", comm_dtype, "none", ep_bytes, ()))
                nodes.append(Node(nid, "backward", s, "comm", oid, micro_repeat, (n_moe_b,)))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                disp_bwd_nodes.append(nid)

            k_attn_b = f"kir_s{s}_attn_bwd"
            n_attn_b = f"s{s}_attn_bwd"
            kirs.append(tune_kir(k_attn_b, "stage_attn_bwd", attn_bwd_flops, 16777216, 16777216))
            if overlap_on and disp_bwd_nodes:
                # Attention/dW backward overlaps concurrently on 'compute' stream with disp_bwd on 'comm' stream!
                nodes.append(Node(n_attn_b, "backward", s, "compute", k_attn_b, micro_repeat, (n_moe_b,)))  # type: ignore[arg-type]
                edges.append(Edge(n_attn_b, disp_bwd_nodes[0], "shares", "aiv_hbm_overlap"))
                cur_bwd_deps = tuple(disp_bwd_nodes) + (n_attn_b,)
            else:
                attn_b_deps = tuple(disp_bwd_nodes) if disp_bwd_nodes else (n_moe_b,)
                nodes.append(Node(n_attn_b, "backward", s, "compute", k_attn_b, micro_repeat, attn_b_deps))  # type: ignore[arg-type]
                cur_bwd_deps = (n_attn_b,)

            if recomp_node_id:
                edges.append(Edge(recomp_node_id, n_attn_b, "invalidates", "recompute_closure"))

        # Optional TP backward comm
        if tp_groups_by_stage[s]:
            tp_b_nodes: List[str] = []
            tp_bytes = _align_bytes(min(16777216, max(32768, local_tokens * wload.hidden * elem_b // 2)))
            if shadow:
                tp_bytes = _align_bytes(2 * len(st_layers) * sched.micro_tokens * wload.hidden * elem_b)
            tp_b_kind = "allgather" if opts.sequence_parallel else "allreduce"
            tp_b_red = "none" if opts.sequence_parallel else "sum"
            for g in tp_groups_by_stage[s]:
                oid = f"op_s{s}_tp_bwd_{g.id}"
                nid = f"n_s{s}_tp_bwd_{g.id}"
                ops.append(tune_op(oid, g, tp_b_kind, sched.dtype, tp_b_red, tp_bytes, ()))
                nodes.append(Node(nid, "backward", s, "comm", oid, micro_repeat, cur_bwd_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                tp_b_nodes.append(nid)
            cur_bwd_deps = tuple(tp_b_nodes)

        # Optional CP backward comm
        if cp_groups_by_stage[s]:
            cp_b_nodes: List[str] = []
            cp_bytes = _align_bytes(min(16777216, max(32768, local_tokens * wload.hidden * elem_b // 2)))
            for g in cp_groups_by_stage[s]:
                oid = f"op_s{s}_cp_bwd_{g.id}"
                nid = f"n_s{s}_cp_bwd_{g.id}"
                ops.append(tune_op(oid, g, "reduce_scatter", sched.dtype, "sum", cp_bytes, ()))
                nodes.append(Node(nid, "backward", s, "comm", oid, micro_repeat, cur_bwd_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                cp_b_nodes.append(nid)
            cur_bwd_deps = tuple(cp_b_nodes)

        # Inter-stage backward P2P (from stage s to stage s-1)
        if s > 0 and p2p_bwd_by_stage[s - 1]:
            p2p_b_nodes: List[str] = []
            p2p_bytes = _align_bytes(min(16777216, max(16384, local_tokens * wload.hidden * elem_b)))
            for g in p2p_bwd_by_stage[s - 1]:
                oid = f"op_{g.id}"
                nid = f"n_{g.id}"
                ops.append(tune_op(oid, g, "p2p", sched.dtype, "none", p2p_bytes, (), default_alg="direct"))
                nodes.append(Node(nid, "backward", s, "comm", oid, micro_repeat, cur_bwd_deps))  # type: ignore[arg-type]
                edges.append(Edge(nid, g.id, "binds", "domain"))
                p2p_b_nodes.append(nid)
            prev_p2p_bwd_nodes = tuple(p2p_b_nodes)
        else:
            prev_p2p_bwd_nodes = ()

        stage_bwd_end[s] = cur_bwd_deps

    # -------------------- STEP-LEVEL GRAD SYNC & OPTIMIZER UPDATE --------------------
    for s in range(par.pp):
        st_layers = sched.pipeline_stages[s]
        st_grads = sum(
            (shapes_by_layer.get(ly, default_shape).grads_bytes if default_shape else 33554432)
            for ly in st_layers
        )
        grad_comm_bytes = _align_bytes(min(67108864, max(65536, st_grads // max(1, par.tp * 8))))
        if shadow:
            # BF16 wire format, FP32 gradient storage.
            grad_comm_bytes = _align_bytes(st_grads // (2 * par.tp))
        sync_deps: Tuple[str, ...] = stage_bwd_end[s]

        bucket = 512 << 20 if shadow else grad_comm_bytes
        grad_buckets = [(f"_b{i}" if shadow else "", min(bucket, grad_comm_bytes - offset))
                        for i, offset in enumerate(range(0, grad_comm_bytes, bucket))]
        if par.fsdp == "none":
            if dp_dense_by_stage[s] and len(dp_dense_by_stage[s][0].ranks) > 1:
                ar_nodes: List[str] = []
                for g in dp_dense_by_stage[s]:
                    # Emit separate HCCL messages, each representable by a
                    # uint32 tuner rule even for multi-billion-parameter models.
                    for suffix, size in grad_buckets:
                        oid = f"op_s{s}_dp_ar_{g.id}{suffix}"
                        nid = f"n_s{s}_dp_ar_{g.id}{suffix}"
                        ops.append(tune_op(oid, g, "allreduce", sched.dtype, "sum", size, ()))
                        nodes.append(Node(nid, "backward", s, "comm", oid, "step", sync_deps))
                        edges.append(Edge(nid, g.id, "binds", "domain"))
                        ar_nodes.append(nid)
                sync_deps = tuple(ar_nodes)
        else:
            if dp_shard_by_stage[s]:
                rs_nodes: List[str] = []
                for g in dp_shard_by_stage[s]:
                    # Emit separate HCCL messages, each representable by a
                    # uint32 tuner rule even for multi-billion-parameter models.
                    for suffix, size in grad_buckets:
                        oid = f"op_s{s}_fsdp_rs_{g.id}{suffix}"
                        nid = f"n_s{s}_fsdp_rs_{g.id}{suffix}"
                        ops.append(tune_op(oid, g, "reduce_scatter", sched.dtype, "sum", size, ()))
                        nodes.append(Node(nid, "backward", s, "comm", oid, "step", sync_deps))
                        edges.append(Edge(nid, g.id, "binds", "domain"))
                        rs_nodes.append(nid)
                sync_deps = tuple(rs_nodes)
            if dp_rep_by_stage[s]:
                rep_ar_nodes: List[str] = []
                rep_bytes = _align_bytes(max(32768, grad_comm_bytes // max(1, par.dp_shard)))
                for g in dp_rep_by_stage[s]:
                    oid = f"op_s{s}_dp_rep_ar_{g.id}"
                    nid = f"n_s{s}_dp_rep_ar_{g.id}"
                    ops.append(tune_op(oid, g, "allreduce", sched.dtype, "sum", rep_bytes, ()))
                    nodes.append(Node(nid, "backward", s, "comm", oid, "step", sync_deps))
                    edges.append(Edge(nid, g.id, "binds", "domain"))
                    rep_ar_nodes.append(nid)
                sync_deps = tuple(rep_ar_nodes)

        opt_flops = max(50, rank_step_flops // (20 * par.pp))
        opt_hbm = _align_bytes(max(65536, st_grads // max(1, par.dp_shard * par.tp * 4)))
        if shadow:
            local_params = st_grads // (4 * par.tp * par.dp_shard)
            opt_flops = 14 * local_params
            # Read gradient + read/write master and moments + output BF16 weight.
            opt_hbm = _align_bytes(30 * local_params)
        k_opt = f"kir_s{s}_opt"
        n_opt = f"s{s}_opt"
        kirs.append(tune_kir(k_opt, sched.optimizer, opt_flops, opt_hbm, 16777216))
        nodes.append(Node(n_opt, "update", s, "compute", k_opt, "step", sync_deps))

        # Megatron custom FSDP post-update AllGather on dp_shard
        if par.fsdp == "custom" and dp_shard_by_stage[s]:
            ag_post_bytes = _align_bytes(max(32768, grad_comm_bytes // max(1, par.dp_shard)))
            for g in dp_shard_by_stage[s]:
                for suffix, size in grad_buckets:
                    oid = f"op_s{s}_fsdp_ag_upd_{g.id}{suffix}"
                    nid = f"n_s{s}_fsdp_ag_upd_{g.id}{suffix}"
                    payload = _align_bytes(size // par.dp_shard) if shadow else ag_post_bytes
                    ops.append(tune_op(oid, g, "allgather", sched.dtype, "none", payload, ()))
                    nodes.append(Node(nid, "update", s, "comm", oid, "step", (n_opt,)))
                    edges.append(Edge(nid, g.id, "binds", "domain"))

    # Add cross-layer rule edges
    if overlap_on:
        edges.append(Edge("graph", "comm", "requires", "ms_moe_overlap" if fsir.framework == "mindspeed" else "tt_graph_trainer"))
    if opts.moe_mc2:
        edges.append(Edge("comm", "graph", "excludes", "ms_moe_mc2"))

    return replace(
        fsir,
        parallel=par,
        graph=replace(graph, nodes=tuple(nodes)),
        comm=replace(comm, ops=tuple(ops)),
        kir=tuple(kirs),
        edges=tuple(edges),
    )


def normalize_with_planes(fsir: FSIR, profile: Profile, planes: Optional[Sequence[Plane]] = None) -> FSIR:
    """Normalize an FSIR against a Profile and optional Topology planes."""
    if _is_already_canonical_custom(fsir):
        return fsir
    stages = fsir.sched.pipeline_stages
    if not valid_stage_partition(stages, fsir.workload.layers, fsir.parallel.pp):
        stages = partition_layers(fsir.workload.layers, fsir.parallel.pp)
    out = replace(fsir, sched=replace(fsir.sched, pipeline_stages=stages))
    return _synthesize_execution_layers(out, profile, preserve_kir_metrics=False, planes=planes)


def normalize(fsir: FSIR, profile: Profile) -> FSIR:
    """Normalize an FSIR against a Profile, preserving custom canonical fixtures or generating full DAG."""
    return normalize_with_planes(fsir, profile, planes=None)


def _factor_dp(d_needed: int, ep: int, fsdp: str) -> Tuple[int, int]:
    """Factor total DP degree D into (dp_shard, dp_replicate) avoiding giant domains at 1024."""
    if fsdp == "none" or d_needed <= 1:
        return 1, max(1, d_needed)
    target_cap = 32 if d_needed >= 1024 else 8
    best = 1
    for cand in range(1, d_needed + 1):
        if d_needed % cand != 0:
            continue
        if cand <= target_cap and (ep <= 1 or cand % ep == 0):
            best = cand
    if best == 1 and ep > 1 and d_needed % ep == 0:
        best = ep
    elif best == 1:
        for cand in range(1, min(d_needed, target_cap) + 1):
            if d_needed % cand == 0:
                best = cand
    return best, d_needed // best


def rebuild(fsir: FSIR, dirty: Sequence[str], ctx: RunContext) -> Change:
    """Iteratively repair closure (up to 8 rounds) after evolutionary mutations while respecting B's tuning."""
    initial_id = fsir_id(fsir)
    cur = fsir
    dirty_set: Set[str] = set(dirty) if dirty else {"graph", "comm"}
    touched: List[Layer] = [ly for ly in LAYERS if ly in dirty_set]
    issues: List[Issue] = []
    seen_ids: Set[str] = set()
    keep_comm_nl = ("comm" in dirty_set) and ("parallel" not in dirty_set)

    for _round in range(8):
        cid = fsir_id(cur)
        if cid in seen_ids:
            break
        seen_ids.add(cid)
        prev = cur

        p = cur.parallel
        s = cur.sched
        g = cur.graph
        c = cur.comm
        o = cur.options
        w = cur.workload

        # 1. Parallel closure: factor DP if TP/PP/CP/EP changed
        if "parallel" in dirty_set:
            denom = p.tp * p.pp * p.cp
            if denom > 0 and p.world_size % denom == 0:
                d_needed = p.world_size // denom
                if p.dp_shard * p.dp_replicate != d_needed or (
                    cur.framework == "torchtitan_npu"
                    and p.mesh == "tt_expert"
                    and p.tp == 1
                    and p.cp == 1
                    and p.ep > 1
                    and p.dp_shard % p.ep != 0
                    and d_needed % p.ep == 0
                ):
                    ds, dr = _factor_dp(d_needed, p.ep if w.experts > 0 else 1, p.fsdp)
                    p = replace(p, dp_shard=ds, dp_replicate=dr)
            else:
                issues.append(
                    Issue("WORLD_SIZE", "parallel", "work", ("parallel",), (), "LL-TRAIN-001")
                )

            if w.experts == 0 and (p.ep != 1 or p.etp != 1 or c.dispatcher != "none"):
                p = replace(p, ep=1, etp=1)
                c = replace(c, dispatcher="none")

            if p.mesh == "explicit" or o.disable_expert_replication:
                eff_ep = (p.tp * p.ep) if (cur.framework == "mindspeed" and o.tp_extend_ep) else p.ep
                eff_etp = 1 if (cur.framework == "mindspeed" and o.tp_extend_ep) else p.etp
                denom_exp = p.pp * eff_ep * eff_etp
                if denom_exp > 0 and p.world_size % denom_exp == 0:
                    edp_total = p.world_size // denom_exp
                    if o.disable_expert_replication:
                        o = replace(o, expert_replicate=1, expert_shard=edp_total)
                    elif o.expert_shard is None or o.expert_replicate is None or (
                        o.expert_shard * o.expert_replicate != edp_total
                    ):
                        es = min(edp_total, max(1, p.dp_shard // max(1, eff_ep)))
                        while edp_total % es != 0 and es > 1:
                            es -= 1
                        o = replace(o, expert_shard=es, expert_replicate=edp_total // es)

        # 2. Schedule & step_tokens conservation closure
        d_cur = p.dp_shard * p.dp_replicate
        if s.micro_tokens * d_cur * s.accum != w.step_tokens:
            if d_cur > 0 and s.micro_tokens > 0 and w.step_tokens % (s.micro_tokens * d_cur) == 0:
                new_accum = w.step_tokens // (s.micro_tokens * d_cur)
                s = replace(s, accum=new_accum)
                if "sched" not in touched:
                    touched.append("sched")
            elif d_cur > 0 and s.accum > 0 and w.step_tokens % (s.accum * d_cur) == 0:
                new_micro = w.step_tokens // (s.accum * d_cur)
                s = replace(s, micro_tokens=new_micro)
                if "sched" not in touched:
                    touched.append("sched")
            else:
                issues.append(
                    Issue("COUNT_MISMATCH", "sched", "work", ("sched", "workload"), (), None)
                )

        if not valid_stage_partition(s.pipeline_stages, w.layers, p.pp):
            if w.layers >= p.pp:
                s = replace(s, pipeline_stages=partition_layers(w.layers, p.pp))
                if "sched" not in touched:
                    touched.append("sched")
            else:
                issues.append(
                    Issue("COUNT_MISMATCH", "sched", "work", ("sched",), (), None)
                )

        if "parallel" in dirty_set and "sched" not in dirty_set:
            if p.pp > 1 and s.schedule == "serial":
                s = replace(s, schedule="1f1b")
                if "sched" not in touched:
                    touched.append("sched")
            elif p.pp == 1 and s.schedule == "1f1b":
                s = replace(s, schedule="serial")
                if "sched" not in touched:
                    touched.append("sched")

        if s.schedule == "interleaved" and p.pp > 1 and not o.chunks:
            chunks_list: List[Chunk] = []
            for st_idx, st_layers in enumerate(s.pipeline_stages):
                mid = max(1, len(st_layers) // 2)
                if len(st_layers) >= 2:
                    chunks_list.append(Chunk(st_idx, st_layers[:mid]))
            for st_idx, st_layers in enumerate(s.pipeline_stages):
                mid = max(1, len(st_layers) // 2)
                if len(st_layers) >= 2:
                    chunks_list.append(Chunk(st_idx, st_layers[mid:]))
                else:
                    chunks_list.append(Chunk(st_idx, st_layers))
            o = replace(o, chunks=tuple(chunks_list))

        # 3. Graph & overlap pass closure (without masking invalid conflicts like precompiled+auto or mc2+overlap)
        if cur.framework == "torchtitan_npu":
            if c.dispatcher == "hmc" and ("comm" in dirty_set or "kir" in dirty_set) and "graph" not in dirty_set:
                g = replace(g, ep_overlap="off")
            if g.mode == "graph_trainer" and not o.precompiled:
                if g.ep_overlap == "auto" and ("graph" in dirty_set or not g.passes):
                    passes = ["moe_metadata_pass", "npu_moe_auto_overlap_pass"]
                    if g.cp_overlap and p.cp > 1:
                        passes.append("cp_overlap_pass")
                    g = replace(g, backend="inductor" if g.backend == "none" else g.backend, passes=tuple(passes))
                    o = replace(o, enable_passes=True)
                elif g.ep_overlap == "fixed" and ("graph" in dirty_set or not g.passes):
                    passes = ["moe_metadata_pass", "ep_schedule_pass"]
                    if g.cp_overlap and p.cp > 1:
                        passes.append("cp_overlap_pass")
                    g = replace(g, backend="inductor" if g.backend == "none" else g.backend, passes=tuple(passes))
                    o = replace(o, enable_passes=True)
                elif g.ep_overlap == "off":
                    passes = ["cp_overlap_pass"] if (g.cp_overlap and p.cp > 1) else []
                    if "graph" in dirty_set:
                        g = replace(g, passes=tuple(passes))
        elif cur.framework == "mindspeed":
            if "graph" in dirty_set and g.ep_overlap in ("fixed", "auto") and not o.moe_mc2:
                o = replace(o, moe_overlap=True, grouped_gemm=True)
                g = replace(g, ep_overlap="off")

        cur = replace(cur, sched=s, parallel=p, graph=g, comm=c, options=o)

        # 4. Synthesize groups, KIRs, Ops, Nodes, and Edges while preserving Op & KIR leaf tuning
        preserve_kir = ("kir" in dirty_set) and ("sched" not in dirty_set) and ("parallel" not in dirty_set)
        if not _is_already_canonical_custom(cur) or ("sched" in dirty_set or "parallel" in dirty_set):
            if _is_already_canonical_custom(cur) and "sched" not in dirty_set and "parallel" not in dirty_set:
                pass
            elif cur.workload.experts == 0 and _is_already_canonical_custom(fsir) and p == fsir.parallel and s == fsir.sched:
                pass
            else:
                cur = _synthesize_execution_layers(
                    cur,
                    ctx.profile,
                    preserve_kir_metrics=preserve_kir,
                    planes=ctx.topology.planes,
                    keep_explicit_netlayers=keep_comm_nl,
                )

        if cur == prev:
            break

    for ly in LAYERS:
        if getattr(cur, ly) != getattr(fsir, ly) and ly not in touched:
            touched.append(ly)
    if cur.options != fsir.options and "graph" not in touched and "comm" not in touched:
        touched.append("graph")
    if not touched:
        touched = ["graph"]

    return Change(
        fsir=cur,
        parent_ids=(initial_id,),
        operator="rebuild",
        touched=tuple(ly for ly in LAYERS if ly in touched),
        issues=tuple(issues),
    )
