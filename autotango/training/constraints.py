"""V0 static constraint algebra (C_work, C_mesh, C_domain, C_graph, C_comm, C_hw, C_adapter)."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .contracts import (
    FSIR,
    Group,
    Issue,
    Node,
    Op,
    Result,
    VM,
    fsir_id,
)
from .fsir import DTYPE_BYTES, effective_ep_etp, valid_stage_partition
from .ports import Candidate, RunContext

ALLOWED_EDGE_RULES: Set[str] = {
    "work",
    "mesh",
    "domain",
    "liveness",
    "op_ownership",
    "safety",
    "megakernel",
    "recompute_closure",
    "aiv_hbm_overlap",
    "shares",
    "ms_dualpipev",
    "ms_moe_overlap",
    "ms_moe_mc2",
    "ms_tp_mc2",
    "ms_fsdp2",
    "tt_graph_trainer",
    "tt_deepep",
    "tt_moonep",
    "tt_hmc",
    "tt_expert_replication",
    "tt_anticipatory",
    "tt_virtual_optimizer",
}

RESERVED_ROOTS: Set[str] = {"sched", "parallel", "graph", "comm", "kir"}
_SLOT_RE = re.compile(r"^(.*?)(?:[0-9]+)$")


def _group_slot(group_id: str, axis: str) -> str:
    m = _SLOT_RE.match(group_id)
    prefix = m.group(1).rstrip("_") if m else group_id
    return prefix or axis


def _expected_axis_degree(fsir: FSIR, axis: str) -> int:
    p = fsir.parallel
    eff_ep, eff_etp = effective_ep_etp(fsir)
    if axis == "world":
        return p.world_size
    if axis == "dp":
        return p.dp_shard * p.dp_replicate
    if axis == "dp_shard":
        return p.dp_shard
    if axis == "dp_replicate":
        return p.dp_replicate
    if axis == "tp":
        return p.tp
    if axis == "pp":
        return p.pp
    if axis == "cp":
        return p.cp
    if axis == "ep":
        return eff_ep
    if axis == "etp":
        return eff_etp
    if axis == "expert_dp":
        denom = p.pp * eff_ep * eff_etp
        if denom > 0 and p.world_size % denom == 0:
            return p.world_size // denom
        return 0
    if axis == "p2p":
        return 2
    return 0


def check_domains(fsir: FSIR) -> List[Issue]:
    """Verify rank_order permutation, collective slot partitions, member order, and Op counts/matrices."""
    issues: List[Issue] = []
    p = fsir.parallel
    w = p.world_size

    if len(p.rank_order) != w or set(p.rank_order) != set(range(w)):
        bad_ranks = tuple(r for r in p.rank_order if not (0 <= r < w))
        issues.append(Issue("RANK_ORDER", "parallel", "domain", ("parallel",), bad_ranks, None))
        order_pos = {r: idx for idx, r in enumerate(range(w))}
    else:
        order_pos = {r: idx for idx, r in enumerate(p.rank_order)}

    group_map: Dict[str, Group] = {}
    slots: Dict[Tuple[str, str], List[Group]] = {}
    axes_present: Set[str] = set()

    for g in p.groups:
        if g.id in group_map:
            issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", (g.id,), g.ranks, None))
            continue
        group_map[g.id] = g
        axes_present.add(g.axis)

        if any(r < 0 or r >= w for r in g.ranks) or len(set(g.ranks)) != len(g.ranks):
            issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", (g.id,), g.ranks, None))
            continue

        if g.axis == "p2p":
            if len(g.ranks) != 2:
                issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", (g.id,), g.ranks, None))
            continue

        exp_deg = _expected_axis_degree(fsir, g.axis)
        ll_id = "LL-TRAIN-001" if g.axis in ("ep", "etp", "expert_dp") else None
        if exp_deg <= 0 or len(g.ranks) != exp_deg:
            issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", (g.id,), g.ranks, ll_id))
            continue

        # Check rank ordering consistency along rank_order projection
        positions = [order_pos[r] for r in g.ranks]
        if any(positions[i] >= positions[i + 1] for i in range(len(positions) - 1)):
            ll_order = "LL-TRAIN-002" if (fsir.framework == "torchtitan_npu" and g.axis == "ep") else None
            issues.append(Issue("RANK_ORDER", "parallel", "domain", (g.id,), g.ranks, ll_order))

        slot_key = (g.axis, _group_slot(g.id, g.axis))
        slots.setdefault(slot_key, []).append(g)

    for (axis, _slot), s_groups in slots.items():
        seen: Set[int] = set()
        overlap = False
        for g in s_groups:
            g_set = set(g.ranks)
            if seen & g_set:
                overlap = True
            seen |= g_set
        if overlap or seen != set(range(w)):
            ll_id = "LL-TRAIN-001" if axis in ("ep", "etp", "expert_dp") else None
            issues.append(
                Issue(
                    "GROUP_MISMATCH",
                    "parallel",
                    "domain",
                    tuple(g.id for g in s_groups[:4]),
                    tuple(sorted(set(range(w)) ^ seen)[:8]),
                    ll_id,
                )
            )

    # Verify required active axes actually have groups (detects un-rebuilt EP/TP/CP/PP mutations)
    eff_ep, eff_etp = effective_ep_etp(fsir)
    if fsir.workload.experts > 0 and eff_ep > 1 and "ep" not in axes_present:
        issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", ("parallel",), (), "LL-TRAIN-001"))
    if fsir.workload.experts > 0 and eff_etp > 1 and "etp" not in axes_present:
        issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", ("parallel",), (), "LL-TRAIN-001"))
    if p.tp > 1 and "tp" not in axes_present:
        issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", ("parallel",), (), None))
    if p.cp > 1 and "cp" not in axes_present:
        issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", ("parallel",), (), None))
    if p.pp > 1 and "p2p" not in axes_present and "pp" not in axes_present:
        issues.append(Issue("GROUP_MISMATCH", "parallel", "domain", ("parallel",), (), None))

    # P2P directional bijection check when p2p ops exist
    p2p_ops_by_pair: Dict[Tuple[int, int], List[Op]] = {}

    for op in fsir.comm.ops:
        grp = group_map.get(op.group)
        if grp is None:
            issues.append(Issue("GROUP_MISMATCH", "comm", "domain", (op.id, op.group), (), None))
            continue

        elem_b = DTYPE_BYTES.get(op.dtype, 2)
        if op.bytes < 0 or op.bytes % elem_b != 0:
            issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))

        # Reduce rule: reduce != 'none' iff kind in ('allreduce', 'reduce_scatter')
        needs_reduce = op.kind in ("allreduce", "reduce_scatter")
        if needs_reduce != (op.reduce != "none"):
            issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))

        g_len = len(grp.ranks)
        if op.kind == "alltoallv":
            if len(op.matrix) != g_len or any(len(row) != g_len for row in op.matrix):
                issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))
            else:
                mat_sum = sum(sum(row) for row in op.matrix)
                misaligned = any(cell < 0 or cell % elem_b != 0 for row in op.matrix for cell in row)
                asymmetric = any(
                    op.matrix[i][j] != op.matrix[j][i]
                    for i in range(g_len)
                    for j in range(i + 1, g_len)
                )
                if mat_sum != op.bytes or misaligned or asymmetric:
                    issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))
        else:
            if op.matrix:
                issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))

        if op.kind == "alltoall":
            if g_len == 0 or (op.bytes // elem_b) % g_len != 0:
                issues.append(Issue("COUNT_MISMATCH", "comm", "domain", (op.id,), grp.ranks, None))
        elif op.kind == "p2p":
            if grp.axis != "p2p" or g_len != 2:
                issues.append(Issue("GROUP_MISMATCH", "comm", "domain", (op.id, grp.id), grp.ranks, None))
            else:
                pair_key = (grp.ranks[0], grp.ranks[1])
                p2p_ops_by_pair.setdefault(pair_key, []).append(op)
        else:
            if grp.axis == "p2p":
                issues.append(Issue("GROUP_MISMATCH", "comm", "domain", (op.id, grp.id), grp.ranks, None))

        if op.algorithm == "hd" and (g_len < 2 or (g_len & (g_len - 1)) != 0):
            issues.append(Issue("CAPABILITY", "comm", "domain", (op.id,), grp.ranks, None))

    # Verify forward/backward p2p bijection on stage pairs when both directions exist
    for (src_r, dst_r), fwd_list in p2p_ops_by_pair.items():
        rev_list = p2p_ops_by_pair.get((dst_r, src_r))
        if rev_list is not None:
            if len(fwd_list) != len(rev_list) or [o.bytes for o in fwd_list] != [o.bytes for o in rev_list]:
                issues.append(
                    Issue(
                        "COUNT_MISMATCH",
                        "comm",
                        "domain",
                        (fwd_list[0].id, rev_list[0].id),
                        (src_r, dst_r),
                        None,
                    )
                )

    return issues


def _find_cycle(nodes_order: Sequence[str], adj: Dict[str, List[str]]) -> Optional[Tuple[str, ...]]:
    """Return a minimal deterministic cycle witness if adj has a cycle, else None."""
    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: List[str] = []
    pos_in_stack: Dict[str, int] = {}

    for start in nodes_order:
        if state.get(start, 0) != 0:
            continue
        frames: List[Tuple[str, int]] = [(start, 0)]
        state[start] = 1
        pos_in_stack[start] = len(stack)
        stack.append(start)

        while frames:
            u, idx = frames[-1]
            nbrs = adj.get(u, [])
            if idx < len(nbrs):
                frames[-1] = (u, idx + 1)
                v = nbrs[idx]
                st = state.get(v, 0)
                if st == 1:
                    c_start = pos_in_stack[v]
                    return tuple(stack[c_start:])
                if st == 0:
                    state[v] = 1
                    pos_in_stack[v] = len(stack)
                    stack.append(v)
                    frames.append((v, 0))
            else:
                state[u] = 2
                stack.pop()
                pos_in_stack.pop(u, None)
                frames.pop()
    return None


def check_dependencies(fsir: FSIR) -> List[Issue]:
    """Verify node references, strict single-holder Op ownership, edge targets, and DAG/stream liveness."""
    issues: List[Issue] = []

    kir_map = {}
    for k in fsir.kir:
        if k.id in kir_map:
            issues.append(Issue("GROUP_MISMATCH", "kir", "op_ownership", (k.id,), (), None))
        kir_map[k.id] = k

    op_map = {}
    for o in fsir.comm.ops:
        if o.id in op_map or o.id in kir_map:
            issues.append(Issue("GROUP_MISMATCH", "comm", "op_ownership", (o.id,), (), None))
        op_map[o.id] = o

    group_map = {g.id: g for g in fsir.parallel.groups}
    node_map: Dict[str, Node] = {}
    for n in fsir.graph.nodes:
        if n.id in node_map:
            issues.append(Issue("GROUP_MISMATCH", "graph", "liveness", (n.id,), (), None))
        node_map[n.id] = n
        if n.stage >= fsir.parallel.pp:
            issues.append(Issue("GROUP_MISMATCH", "graph", "work", (n.id,), (), None))
        if n.ref not in kir_map and n.ref not in op_map:
            issues.append(Issue("GROUP_MISMATCH", "graph", "op_ownership", (n.id, n.ref), (), None))
        elif n.ref in op_map and n.stream != "comm":
            issues.append(Issue("CAPABILITY", "graph", "op_ownership", (n.id, n.ref), (), None))

    # Check KIR internal_comm validity and single-holder Op ownership
    for k in fsir.kir:
        for cid in k.internal_comm:
            if cid not in op_map:
                issues.append(Issue("GROUP_MISMATCH", "kir", "op_ownership", (k.id, cid), (), "LL-TRAIN-007"))

    fuses_pairs = {(e.src, e.dst) for e in fsir.edges if e.kind == "fuses"}
    binds_pairs = {(e.src, e.dst) for e in fsir.edges if e.kind == "binds"}
    referenced_kirs = {n.ref for n in fsir.graph.nodes if n.ref in kir_map}

    for o in fsir.comm.ops:
        ext_holders = [n.id for n in fsir.graph.nodes if n.ref == o.id]
        fused_holders = [k.id for k in fsir.kir if o.id in k.internal_comm]
        total_holders = len(ext_holders) + len(fused_holders)
        if total_holders == 0:
            issues.append(Issue("GROUP_MISMATCH", "comm", "op_ownership", (o.id,), (), "LL-TRAIN-007"))
        elif total_holders > 1:
            issues.append(
                Issue(
                    "CAPABILITY",
                    "graph",
                    "op_ownership",
                    (o.id, *ext_holders, *fused_holders),
                    (),
                    "LL-TRAIN-007",
                )
            )
        elif fused_holders:
            fk = fused_holders[0]
            if fk not in referenced_kirs or (fk, o.id) not in fuses_pairs:
                issues.append(Issue("CAPABILITY", "kir", "op_ownership", (fk, o.id), (), "LL-TRAIN-007"))
        else:
            en = ext_holders[0]
            if (en, o.group) not in binds_pairs:
                issues.append(Issue("GROUP_MISMATCH", "graph", "domain", (en, o.group), (), None))

    # Validate Edge references and rule whitelist (note: invalidates edges do not enter DAG topo sort)
    valid_targets = RESERVED_ROOTS | set(node_map) | set(op_map) | set(kir_map) | set(group_map)
    for e in fsir.edges:
        if e.src not in valid_targets or e.dst not in valid_targets or e.rule not in ALLOWED_EDGE_RULES:
            issues.append(Issue("CAPABILITY", "graph", "domain", (e.src, e.dst), (), None))

    # Build pure dependency graph and stream-FIFO wait graph
    node_order = [n.id for n in fsir.graph.nodes]
    dep_adj: Dict[str, List[str]] = {nid: [] for nid in node_order}
    for n in fsir.graph.nodes:
        for dep in n.deps:
            if dep not in node_map or dep == n.id:
                issues.append(Issue("DEADLOCK", "graph", "liveness", (n.id, dep), (), None))
                continue
            dep_node = node_map[dep]
            if n.repeat == "micro" and dep_node.repeat == "step":
                issues.append(Issue("DEADLOCK", "graph", "liveness", (dep, n.id), (), None))
            dep_adj[dep].append(n.id)

    cycle = _find_cycle(node_order, dep_adj)
    if cycle is not None:
        issues.append(Issue("DEADLOCK", "graph", "liveness", cycle, (), None))
        return issues

    # Compute applicable rank sets per node to check same-stream FIFO + cross-stream wait deadlocks
    p = fsir.parallel
    w = p.world_size
    stage_ranks: Dict[int, Set[int]] = {}
    if p.pp > 0 and len(p.rank_order) == w and w % p.pp == 0:
        span = w // p.pp
        for s in range(p.pp):
            stage_ranks[s] = set(p.rank_order[s * span : (s + 1) * span])
    else:
        for s in range(max(1, p.pp)):
            stage_ranks[s] = set(range(w))

    node_ranks: Dict[str, Set[int]] = {}
    for n in fsir.graph.nodes:
        if n.ref in op_map:
            grp = group_map.get(op_map[n.ref].group)
            node_ranks[n.id] = set(grp.ranks) if grp is not None else set()
        else:
            node_ranks[n.id] = stage_ranks.get(n.stage, set())

    wait_adj: Dict[str, List[str]] = {nid: list(dep_adj[nid]) for nid in node_order}
    by_stream_rep: Dict[Tuple[int, str, str], List[Node]] = {}
    for n in fsir.graph.nodes:
        by_stream_rep.setdefault((n.stage, n.stream, n.repeat), []).append(n)

    for (_st, _stream, _rep), s_nodes in by_stream_rep.items():
        # Track last node emitted per rank on this stream to add exact same-rank FIFO edges
        last_on_rank: Dict[int, str] = {}
        added_pairs: Set[Tuple[str, str]] = set()
        for n in s_nodes:
            for r in node_ranks.get(n.id, ()):
                prev_nid = last_on_rank.get(r)
                if prev_nid is not None and prev_nid != n.id and (prev_nid, n.id) not in added_pairs:
                    wait_adj[prev_nid].append(n.id)
                    added_pairs.add((prev_nid, n.id))
                last_on_rank[r] = n.id

    wait_cycle = _find_cycle(node_order, wait_adj)
    if wait_cycle is not None:
        issues.append(Issue("DEADLOCK", "graph", "liveness", wait_cycle, (), None))

    return issues


class ConstraintEngine:
    """Unified V0 gate checking schema invariants, workload, mesh, domains, DAG, safety, and framework rules."""

    def check(self, candidate: Candidate, ctx: RunContext) -> Result:
        fsir = candidate.fsir
        issues: List[Issue] = []
        verdict = "pass"
        has_inconclusive = False
        has_unsupported = False

        # 0. Identity & Context binding
        fid = fsir_id(fsir)
        if candidate.genome.fsir_id != fid:
            issues.append(Issue("CAPABILITY", "graph", "work", (candidate.genome.genome_id,), (), None))
        if fsir.profile != ctx.profile.id or fsir.topology_id != ctx.topology.topology_id:
            issues.append(Issue("CAPABILITY", "parallel", "safety", (fsir.profile, fsir.topology_id), (), None))
        if ctx.profile.arch != ctx.topology.arch:
            issues.append(Issue("CAPABILITY", "parallel", "safety", (ctx.profile.arch, ctx.topology.arch), (), None))

        # 1. C_work
        p = fsir.parallel
        s = fsir.sched
        w = fsir.workload
        d = p.dp_shard * p.dp_replicate
        if p.world_size != ctx.topology.world_size or d * p.tp * p.pp * p.cp != p.world_size:
            issues.append(Issue("WORLD_SIZE", "parallel", "work", ("parallel",), (), "LL-TRAIN-001"))
        if w.step_tokens != s.micro_tokens * d * s.accum:
            issues.append(Issue("COUNT_MISMATCH", "sched", "work", ("sched", "workload"), (), None))
        if not valid_stage_partition(s.pipeline_stages, w.layers, p.pp):
            issues.append(Issue("COUNT_MISMATCH", "sched", "work", ("sched",), (), None))

        if fsir.options.chunks:
            by_st: Dict[int, List[int]] = {i: [] for i in range(p.pp)}
            bad_chunk = False
            for ch in fsir.options.chunks:
                if ch.stage >= p.pp or not ch.layers:
                    bad_chunk = True
                else:
                    by_st[ch.stage].extend(ch.layers)
            if bad_chunk or any(
                st_idx >= len(s.pipeline_stages) or sorted(by_st[st_idx]) != sorted(s.pipeline_stages[st_idx])
                for st_idx in range(p.pp)
            ):
                issues.append(Issue("COUNT_MISMATCH", "sched", "work", ("sched",), (), None))

        if len(ctx.profile.shapes) not in (1, w.layers):
            issues.append(Issue("COUNT_MISMATCH", "sched", "work", (ctx.profile.id,), (), None))

        if w.heads % p.tp != 0 or w.hidden % p.tp != 0:
            issues.append(Issue("COUNT_MISMATCH", "parallel", "work", ("parallel",), (), None))
        if w.seq_len % p.cp != 0 or s.micro_tokens % p.cp != 0:
            issues.append(Issue("COUNT_MISMATCH", "parallel", "work", ("parallel", "sched"), (), None))
        if w.experts == 0:
            if w.top_k != 0 or p.ep != 1 or p.etp != 1 or fsir.comm.dispatcher != "none":
                issues.append(Issue("COUNT_MISMATCH", "parallel", "work", ("parallel", "comm"), (), None))
        else:
            if w.top_k == 0 or w.top_k > w.experts:
                issues.append(Issue("COUNT_MISMATCH", "parallel", "work", ("parallel",), (), None))

        # 2. C_mesh
        eff_ep, eff_etp = effective_ep_etp(fsir)
        if w.experts > 0:
            if w.experts % eff_ep != 0:
                issues.append(Issue("GROUP_MISMATCH", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))
            if p.world_size % (p.pp * eff_ep * eff_etp) != 0:
                issues.append(Issue("WORLD_SIZE", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))

            if p.mesh == "explicit" or fsir.options.expert_shard is not None or fsir.options.expert_replicate is not None:
                if fsir.options.expert_shard is None or fsir.options.expert_replicate is None:
                    issues.append(Issue("WORLD_SIZE", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))
                elif (
                    p.pp * fsir.options.expert_replicate * fsir.options.expert_shard * eff_ep * eff_etp
                    != p.world_size
                ):
                    issues.append(Issue("WORLD_SIZE", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))

            if fsir.framework == "mindspeed" and p.mesh != "explicit":
                if (d * p.cp) % p.ep != 0:
                    issues.append(Issue("GROUP_MISMATCH", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))
            elif fsir.framework == "torchtitan_npu" and p.mesh == "tt_expert" and p.tp == 1 and p.cp == 1:
                if p.dp_shard % p.ep != 0:
                    issues.append(Issue("GROUP_MISMATCH", "parallel", "mesh", ("parallel",), (), "LL-TRAIN-001"))

        # 3. C_domain & C_graph
        issues.extend(check_domains(fsir))
        issues.extend(check_dependencies(fsir))

        # 4. C_comm & Topology plane reachability
        planes_by_id = {pl.netlayer: pl for pl in ctx.topology.planes}
        group_map = {g.id: g for g in p.groups}
        for op in fsir.comm.ops:
            if not op.netlayers or any(nl not in planes_by_id for nl in op.netlayers):
                issues.append(Issue("CAPABILITY", "comm", "safety", (op.id,), (), None))
                continue
            if op.engine in ("CCU_SCHED", "CCU_MS") and op.kind in ("allgather", "reduce_scatter"):
                if 0 not in op.netlayers:
                    issues.append(Issue("CAPABILITY", "comm", "safety", (op.id,), (), "LL-TRAIN-003"))
            grp = group_map.get(op.group)
            if grp is not None and len(grp.ranks) > 1:
                # Verify at least one selected plane covers the rank span without disabled direct links
                min_block_needed = 1
                if len(p.rank_order) == p.world_size and set(p.rank_order) == set(range(p.world_size)):
                    pos_map = {r: idx for idx, r in enumerate(p.rank_order)}
                    positions = [pos_map[r] for r in grp.ranks]
                else:
                    positions = list(grp.ranks)

                reachable_any = False
                for nl in op.netlayers:
                    pl = planes_by_id[nl]
                    blocks = {pos // pl.group_size for pos in positions}
                    if len(blocks) == 1:
                        disabled = {(pair[0], pair[1]) for pair in pl.disabled_pairs if len(pair) == 2}
                        if not disabled or not any(
                            (grp.ranks[i], grp.ranks[(i + 1) % len(grp.ranks)]) in disabled
                            for i in range(len(grp.ranks))
                        ):
                            reachable_any = True
                            break
                if not reachable_any:
                    issues.append(Issue("GROUP_MISMATCH", "comm", "safety", (op.id, grp.id), grp.ranks, None))

        # 5. C_hw & C_safety (core resource ceilings, HBM lower bound, low-precision overflow)
        res_map = {r.op: r for r in ctx.profile.resources}
        for k in fsir.kir:
            res = res_map.get(k.op)
            if res is not None:
                if res.aic > ctx.profile.aic or res.aiv > ctx.profile.aiv:
                    issues.append(Issue("CAPABILITY", "kir", "safety", (k.id,), (), None))
        for op in fsir.comm.ops:
            res = res_map.get(op.engine) or res_map.get(op.kind)
            if res is not None and res.aiv > ctx.profile.aiv:
                issues.append(Issue("CAPABILITY", "comm", "safety", (op.id,), (), None))

        # Shares edge concurrent core ceiling check
        node_map = {n.id: n for n in fsir.graph.nodes}
        kir_map = {k.id: k for k in fsir.kir}
        op_map = {o.id: o for o in fsir.comm.ops}
        for e in fsir.edges:
            if e.kind == "shares" and e.src in node_map and e.dst in node_map:
                n_a, n_b = node_map[e.src], node_map[e.dst]
                r_a = res_map.get(kir_map[n_a.ref].op) if n_a.ref in kir_map else (
                    res_map.get(op_map[n_a.ref].engine) if n_a.ref in op_map else None
                )
                r_b = res_map.get(kir_map[n_b.ref].op) if n_b.ref in kir_map else (
                    res_map.get(op_map[n_b.ref].engine) if n_b.ref in op_map else None
                )
                if r_a is not None and r_b is not None:
                    # Concurrent AIV >= total is allowed to serialize unless single op exceeds ceiling,
                    # except shares constraint explicitly checks neither exceeds hardware capacity
                    if max(r_a.aic, r_b.aic) > ctx.profile.aic or max(r_a.aiv, r_b.aiv) > ctx.profile.aiv:
                        issues.append(Issue("CAPABILITY", "graph", "safety", (e.src, e.dst), (), None))

        # Static per-rank HBM lower-bound check
        if ctx.profile.shapes and valid_stage_partition(s.pipeline_stages, w.layers, p.pp):
            shapes_by_l = {sh.layer: sh for sh in ctx.profile.shapes}
            sh0 = ctx.profile.shapes[0]
            state_shard = max(1, p.tp * (p.dp_shard if p.fsdp != "none" else 1))
            param_live_shard = max(1, p.tp * (p.dp_shard if p.fsdp in ("fsdp2", "hsdp") else 1))
            max_ws = max((k.workspace_bytes for k in fsir.kir), default=0)
            max_comm_buf = max((math.ceil(o.bytes / max(1, o.chunks)) for o in fsir.comm.ops), default=0)

            for st_idx, st_layers in enumerate(s.pipeline_stages):
                st_p = sum(shapes_by_l.get(ly, sh0).params_bytes for ly in st_layers) // param_live_shard
                st_g = sum(shapes_by_l.get(ly, sh0).grads_bytes for ly in st_layers) // state_shard
                st_opt = (
                    0
                    if fsir.options.virtual_optimizer
                    else sum(shapes_by_l.get(ly, sh0).optimizer_bytes for ly in st_layers) // state_shard
                )
                base_saved = sum(shapes_by_l.get(ly, sh0).saved_bytes for ly in st_layers)
                tok_ratio = s.micro_tokens / max(1, sh0.local_tokens)
                inflight = min(s.accum, max(1, p.pp - st_idx)) if p.pp > 1 else 1
                if s.recompute == "full":
                    act_lb = int(base_saved * tok_ratio * 0.25) // max(1, p.tp * p.cp)
                elif s.recompute == "selective":
                    act_lb = int(base_saved * tok_ratio * 0.55 * inflight) // max(1, p.tp * p.cp)
                else:
                    act_lb = int(base_saved * tok_ratio * inflight) // max(1, p.tp * p.cp)
                rank_hbm_lb = ctx.profile.reserve_bytes + st_p + st_g + st_opt + act_lb + max_ws + max_comm_buf
                if rank_hbm_lb > ctx.topology.hbm_bytes:
                    issues.append(Issue("HBM_OOM", "sched", "safety", (f"stage{st_idx}",), (0,), None))
                    break

        # Precision & low-bit overflow checks
        for op in fsir.comm.ops:
            if op.dtype == "fp8" and op.kind in ("allreduce", "reduce_scatter") and op.reduce == "sum":
                issues.append(Issue("PRECISION_OVERFLOW", "comm", "safety", (op.id,), (), None))
        if s.dtype == "fp8":
            if ctx.profile.capabilities and "dtype.fp8" not in ctx.profile.capabilities:
                issues.append(Issue("CAPABILITY", "sched", "safety", ("sched",), (), None))
            elif fsir.options.quant_recipe in ("fp8_unscaled", "fp8_overflow"):
                issues.append(Issue("PRECISION_OVERFLOW", "sched", "safety", ("sched",), (), None))
            elif not fsir.options.quant_recipe:
                issues.append(Issue("PRECISION_OVERFLOW", "sched", "safety", ("sched",), (), None))
                has_inconclusive = True

        from .structural_hooks import state_issues
        issues.extend(state_issues(fsir))

        # 6. C_adapter (framework-specific capabilities & feature exclusions)
        from .framework_adapters import get_adapter

        adapter = get_adapter(fsir.framework)
        adapter_issues = adapter.validate(fsir, ctx)
        issues.extend(adapter_issues)

        if issues:
            codes = {iss.code for iss in issues}
            if has_inconclusive and codes == {"PRECISION_OVERFLOW"}:
                verdict = "inconclusive"
            elif has_unsupported or codes <= {"VM_UNAVAILABLE"}:
                verdict = "unsupported"
            else:
                verdict = "reject"

        return Result(
            schema="autotango.result.v1",
            run_id=ctx.run_id,
            trial_id=ctx.trial_id,
            genome_id=candidate.genome.genome_id,
            fsir_id=fid,
            context_id=ctx.context_id,
            level="V0",
            backend="static",
            verdict=verdict,  # type: ignore[arg-type]
            metrics=None,
            issues=tuple(issues),
            trace_id=None,
            receipt_id=None,
            calibration_id=None,
            vm=VM("skip", "skip", "skip", (), None),
        )
