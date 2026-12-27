"""Extended HCCL-VM collective planner, conservation checker, tuner emitter, and CLI bridge."""
from __future__ import annotations

import os
import platform
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .contracts import FSIR, Group, Issue, Op, Profile, Topology, VM, digest
from .ports import RunContext, VMPlan
from .topology import UnreachableRouteError, parse_topology_text, reachable_planes, validate_topology

MAX_TUNER_RULES_PER_OP = 2000
MAX_TUNER_TOTAL_RULES = 5000
MAX_UINT32_BYTES = 4_294_967_295

_TUNER_OPS = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"})
_ENGINE_TO_TUNER: Dict[str, str] = {
    "AI_CPU": "aicpu",
    "AIV": "aiv",
    "CCU_SCHED": "ccusched",
    "CCU_MS": "ccums",
}
_ALGO_TO_TUNER: Dict[str, Tuple[str, str]] = {
    "ring": ("sole", "nhr"),
    "hd": ("sole", "hd"),
    "mesh": ("sole", "mesh"),
    "hierarchical": ("sequence", "meshconcurnhrnhr"),
    "direct": ("sole", "meshoneshot"),
}
_DTYPE_TO_TUNER: Dict[str, str] = {
    "fp16": "fp16",
    "bf16": "bf16",
    "fp32": "fp32",
    "fp8": "fp8",
    "int32": "int32",
}
_DEFAULT_CANDIDATE_TABLE: Tuple[Tuple[str, str, str], ...] = (
    ("aicpu", "sole", "nhr"),
    ("aicpu", "sole", "hd"),
    ("aicpu", "sole", "mesh"),
    ("aicpu", "sole", "meshoneshot"),
    ("aicpu", "sequence", "meshconcurnhrnhr"),
    ("aiv", "sole", "nhr"),
    ("aiv", "sole", "hd"),
    ("aiv", "sole", "mesh"),
    ("aiv", "sole", "meshoneshot"),
    ("aiv", "sequence", "meshconcurnhrnhr"),
    ("ccusched", "sole", "nhr"),
    ("ccusched", "sole", "hd"),
    ("ccusched", "sole", "mesh"),
    ("ccusched", "sole", "meshoneshot"),
    ("ccusched", "sequence", "meshconcurnhrnhr"),
    ("ccums", "sole", "nhr"),
    ("ccums", "sole", "hd"),
    ("ccums", "sole", "mesh"),
    ("ccums", "sole", "meshoneshot"),
    ("ccums", "sequence", "meshconcurnhrnhr"),
)
_SAFE_STEP_RE = re.compile(r"^[a-zA-Z0-9_./:@ -]{1,256}$")


@dataclass(frozen=True)
class Transfer:
    """Single barrier-synchronized or pipelined directional transfer slice."""

    op_id: str
    group_id: str
    phase_idx: int
    chunk_idx: int
    src: int
    dst: int
    bytes: int
    rounds: int
    netlayer: int
    links: Tuple[str, ...]
    alpha_ns: int
    plane_bytes_s: int


@dataclass(frozen=True)
class Launch:
    """Per-rank collective or point-to-point launch descriptor for domain/rendezvous checking."""

    op_id: str
    node_id: str
    group_id: str
    group_ranks: Tuple[int, ...]
    rank: int
    seq: int
    kind: str
    dtype: str
    reduce: str
    bytes: int
    stream: str = "comm"
    send_matrix_row: Optional[Tuple[int, ...]] = None
    recv_matrix_col: Optional[Tuple[int, ...]] = None
    route_capacity_bytes: Optional[int] = None
    alignment_bytes: int = 1


@dataclass(frozen=True)
class VMTemplateSpec:
    """Versioned HCCL-VM reference template descriptor (never inferred from raw world_size)."""

    template_id: str
    kind: str
    ranks: int
    mock_comm_code: str
    cluster_yaml: str
    binary_relpath: str
    engines: Tuple[str, ...]
    dtypes: Tuple[str, ...]
    checker_supported: bool


REGISTERED_VM_TEMPLATES: Tuple[VMTemplateSpec, ...] = (
    VMTemplateSpec(
        template_id="hccl_ar_8p_std",
        kind="allreduce",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/02_collectives/01_allreduce/all_reduce",
        engines=("AI_CPU", "AIV", "CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32", "int32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_ag_8p_std",
        kind="allgather",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/02_collectives/03_allgather/allgather",
        engines=("AI_CPU", "AIV", "CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32", "int32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_rs_8p_std",
        kind="reduce_scatter",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/02_collectives/04_reduce_scatter/reduce_scatter",
        engines=("AI_CPU", "AIV", "CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32", "int32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_a2a_8p_std",
        kind="alltoall",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/02_collectives/06_alltoall/alltoall",
        engines=("AI_CPU", "AIV", "CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32", "int32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_a2av_8p_std",
        kind="alltoallv",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/02_collectives/07_alltoallv/alltoallv",
        engines=("AI_CPU", "AIV", "CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32", "int32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_ag_2p_custom_aicpu",
        kind="allgather",
        ranks=2,
        mock_comm_code="112",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="examples/05_custom_ops_allgather/aicpu/testcase/custom_allgather_aicpu",
        engines=("AI_CPU",),
        dtypes=("fp16", "bf16", "fp32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_ar_2p_exp_ccums",
        kind="allreduce",
        ranks=2,
        mock_comm_code="112",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="experimental/ops/all_reduce/example/all_reduce_ccums",
        engines=("CCU_MS",),
        dtypes=("fp16", "bf16", "fp32"),
        checker_supported=True,
    ),
    VMTemplateSpec(
        template_id="hccl_ag_8p_custom_ccu",
        kind="allgather",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="build/examples/05_custom_ops_allgather/testcase/custom_allgather_test",
        engines=("CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32"),
        checker_supported=False,
    ),
    VMTemplateSpec(
        template_id="hccl_rs_8p_custom_ccu",
        kind="reduce_scatter",
        ranks=8,
        mock_comm_code="118",
        cluster_yaml="ascend950_cluster_32_server_normal.yaml",
        binary_relpath="build/examples/06_custom_ops_reduce_scatter/testcase/custom_reduce_scatter_test",
        engines=("CCU_SCHED", "CCU_MS"),
        dtypes=("fp16", "bf16", "fp32"),
        checker_supported=False,
    ),
)

_TEMPLATE_BY_ID: Dict[str, VMTemplateSpec] = {t.template_id: t for t in REGISTERED_VM_TEMPLATES}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


def _split_chunks(total_bytes: int, chunks: int) -> List[Tuple[int, int]]:
    if total_bytes <= 0:
        return []
    c = max(1, chunks)
    base = total_bytes // c
    rem = total_bytes - base * (c - 1)
    out: List[Tuple[int, int]] = []
    for idx in range(c - 1):
        if base > 0:
            out.append((idx, base))
    if rem > 0:
        out.append((c - 1, rem))
    return out


def _emit_routed_transfers(
    *,
    op: Op,
    group_id: str,
    topo: Topology,
    phase_idx: int,
    chunk_idx: int,
    src: int,
    dst: int,
    nbytes: int,
    rounds: int,
    flow_seed: int,
    rank_order: Optional[Sequence[int]] = None,
) -> List[Transfer]:
    if nbytes <= 0 or rounds <= 0:
        return []
    if src == dst:
        first_nl = op.netlayers[0] if op.netlayers else topo.planes[0].netlayer
        plane_bw = topo.hbm_bytes_s
        for p in topo.planes:
            if p.netlayer == first_nl:
                plane_bw = p.bytes_s
                break
        return [
            Transfer(
                op_id=op.id,
                group_id=group_id,
                phase_idx=phase_idx,
                chunk_idx=chunk_idx,
                src=src,
                dst=dst,
                bytes=nbytes,
                rounds=rounds,
                netlayer=first_nl,
                links=(),
                alpha_ns=0,
                plane_bytes_s=plane_bw,
            )
        ]

    candidates = reachable_planes(
        topo, src, dst, op.netlayers, flow=flow_seed, rank_order=rank_order
    )
    if not candidates:
        raise UnreachableRouteError(
            f"op {op.id} cannot route {src}->{dst} on netlayers {op.netlayers}"
        )

    best_plane, best_links = candidates[0]
    if len(candidates) == 1 or nbytes < len(candidates):
        return [
            Transfer(
                op_id=op.id,
                group_id=group_id,
                phase_idx=phase_idx,
                chunk_idx=chunk_idx,
                src=src,
                dst=dst,
                bytes=nbytes,
                rounds=rounds,
                netlayer=best_plane.netlayer,
                links=best_links,
                alpha_ns=best_plane.alpha_ns,
                plane_bytes_s=best_plane.bytes_s,
            )
        ]

    # Multi-netlayer striping: include secondary planes only when payload amortizes latency,
    # using integer slices proportional to plane bandwidth with remainder on the tail slice.
    per_round_bytes = _ceil_div(nbytes, rounds)
    single_round_ns = best_plane.alpha_ns + (per_round_bytes * 1_000_000_000) / float(best_plane.bytes_s)
    usable = [
        (plane, links)
        for plane, links in candidates
        if plane.netlayer == best_plane.netlayer or plane.alpha_ns < single_round_ns
    ]
    if len(usable) == 1:
        return [
            Transfer(
                op_id=op.id,
                group_id=group_id,
                phase_idx=phase_idx,
                chunk_idx=chunk_idx,
                src=src,
                dst=dst,
                bytes=nbytes,
                rounds=rounds,
                netlayer=best_plane.netlayer,
                links=best_links,
                alpha_ns=best_plane.alpha_ns,
                plane_bytes_s=best_plane.bytes_s,
            )
        ]

    total_bw = sum(p.bytes_s for p, _ in usable)
    transfers: List[Transfer] = []
    allocated = 0
    for idx, (plane, links) in enumerate(usable):
        if idx < len(usable) - 1:
            slice_b = max(1, (nbytes * plane.bytes_s) // total_bw)
            slice_b = min(slice_b, nbytes - allocated - (len(usable) - 1 - idx))
            allocated += slice_b
        else:
            slice_b = nbytes - allocated
        if slice_b > 0:
            transfers.append(
                Transfer(
                    op_id=op.id,
                    group_id=group_id,
                    phase_idx=phase_idx,
                    chunk_idx=chunk_idx,
                    src=src,
                    dst=dst,
                    bytes=slice_b,
                    rounds=rounds,
                    netlayer=plane.netlayer,
                    links=links,
                    alpha_ns=plane.alpha_ns,
                    plane_bytes_s=plane.bytes_s,
                )
            )
    return transfers


def _plan_ring_phase(
    *,
    op: Op,
    group_id: str,
    ranks: Tuple[int, ...],
    topo: Topology,
    start_phase: int,
    chunk_idx: int,
    step_bytes: int,
    rank_order: Optional[Sequence[int]] = None,
) -> Tuple[List[Transfer], int]:
    p = len(ranks)
    if p <= 1 or step_bytes <= 0:
        return [], start_phase
    out: List[Transfer] = []
    if p <= 32:
        ph = start_phase
        for r_step in range(p - 1):
            for idx in range(p):
                src = ranks[idx]
                dst = ranks[(idx + 1) % p]
                out.extend(
                    _emit_routed_transfers(
                        op=op,
                        group_id=group_id,
                        topo=topo,
                        phase_idx=ph,
                        chunk_idx=chunk_idx,
                        src=src,
                        dst=dst,
                        nbytes=step_bytes,
                        rounds=1,
                        flow_seed=chunk_idx * 997 + idx,
                        rank_order=rank_order,
                    )
                )
            ph += 1
        return out, ph

    # Symmetric ring folding for large groups (e.g. 64..1024 ranks): exact (p-1) rounds & bytes in O(p).
    folded_rounds = p - 1
    folded_bytes = folded_rounds * step_bytes
    for idx in range(p):
        src = ranks[idx]
        dst = ranks[(idx + 1) % p]
        out.extend(
            _emit_routed_transfers(
                op=op,
                group_id=group_id,
                topo=topo,
                phase_idx=start_phase,
                chunk_idx=chunk_idx,
                src=src,
                dst=dst,
                nbytes=folded_bytes,
                rounds=folded_rounds,
                flow_seed=chunk_idx * 997 + idx,
                rank_order=rank_order,
            )
        )
    return out, start_phase + 1


def _plan_hd_halving(
    *,
    op: Op,
    group_id: str,
    ranks: Tuple[int, ...],
    topo: Topology,
    start_phase: int,
    chunk_idx: int,
    input_bytes: int,
    rank_order: Optional[Sequence[int]] = None,
) -> Tuple[List[Transfer], int]:
    p = len(ranks)
    if p <= 1 or input_bytes <= 0:
        return [], start_phase
    out: List[Transfer] = []
    ph = start_phase
    k = p.bit_length() - 1
    m = 1 << k
    rem = p - m
    if rem > 0:
        for r in range(rem):
            out.extend(
                _emit_routed_transfers(
                    op=op,
                    group_id=group_id,
                    topo=topo,
                    phase_idx=ph,
                    chunk_idx=chunk_idx,
                    src=ranks[m + r],
                    dst=ranks[r],
                    nbytes=input_bytes,
                    rounds=1,
                    flow_seed=chunk_idx * 131 + r,
                    rank_order=rank_order,
                )
            )
        ph += 1
    for step in range(k):
        dist = 1 << step
        step_b = _ceil_div(input_bytes, 1 << (step + 1))
        for i in range(m):
            j = i ^ dist
            out.extend(
                _emit_routed_transfers(
                    op=op,
                    group_id=group_id,
                    topo=topo,
                    phase_idx=ph,
                    chunk_idx=chunk_idx,
                    src=ranks[i],
                    dst=ranks[j],
                    nbytes=step_b,
                    rounds=1,
                    flow_seed=chunk_idx * 131 + step * m + i,
                    rank_order=rank_order,
                )
            )
        ph += 1
    return out, ph


def _plan_hd_doubling(
    *,
    op: Op,
    group_id: str,
    ranks: Tuple[int, ...],
    topo: Topology,
    start_phase: int,
    chunk_idx: int,
    shard_bytes: int,
    restore_full: bool,
    rank_order: Optional[Sequence[int]] = None,
) -> Tuple[List[Transfer], int]:
    p = len(ranks)
    if p <= 1 or shard_bytes <= 0:
        return [], start_phase
    out: List[Transfer] = []
    ph = start_phase
    k = p.bit_length() - 1
    m = 1 << k
    rem = p - m
    for step in range(k - 1, -1, -1):
        dist = 1 << step
        send_b = shard_bytes * (1 << (k - 1 - step)) if not restore_full else shard_bytes * (1 << step)
        for i in range(m):
            j = i ^ dist
            out.extend(
                _emit_routed_transfers(
                    op=op,
                    group_id=group_id,
                    topo=topo,
                    phase_idx=ph,
                    chunk_idx=chunk_idx,
                    src=ranks[i],
                    dst=ranks[j],
                    nbytes=max(1, send_b),
                    rounds=1,
                    flow_seed=chunk_idx * 257 + step * m + i,
                    rank_order=rank_order,
                )
            )
        ph += 1
    if rem > 0:
        tail_b = shard_bytes * p if not restore_full else shard_bytes * m
        for r in range(rem):
            out.extend(
                _emit_routed_transfers(
                    op=op,
                    group_id=group_id,
                    topo=topo,
                    phase_idx=ph,
                    chunk_idx=chunk_idx,
                    src=ranks[r],
                    dst=ranks[m + r],
                    nbytes=max(1, tail_b),
                    rounds=1,
                    flow_seed=chunk_idx * 257 + r,
                    rank_order=rank_order,
                )
            )
        ph += 1
    return out, ph


def _hierarchical_factor(ranks: Tuple[int, ...], topo: Topology) -> int:
    p = len(ranks)
    plane_sizes = sorted({pl.group_size for pl in topo.planes if 1 < pl.group_size < p and p % pl.group_size == 0})
    if plane_sizes:
        return plane_sizes[0]
    for cand in (8, 16, 4, 2):
        if 1 < cand < p and p % cand == 0:
            return cand
    return p


def plan_collective(
    op: Op,
    group: Group,
    topology: Topology,
    rank_order: Optional[Sequence[int]] = None,
) -> Sequence[Transfer]:
    """Expand a CommIR collective/p2p Op into routed multi-plane Transfer waves."""
    ranks = group.ranks
    p = len(ranks)
    if p == 0 or len(set(ranks)) != p:
        raise ValueError(f"invalid or duplicate ranks in group {group.id}")
    if any(r < 0 or r >= topology.world_size for r in ranks):
        raise ValueError(f"group {group.id} rank exceeds topology world_size {topology.world_size}")
    if not op.netlayers:
        raise ValueError(f"op {op.id} specifies empty netlayers")

    if op.kind in ("allreduce", "reduce_scatter"):
        if op.reduce not in ("sum", "max"):
            raise ValueError(f"op {op.id} ({op.kind}) requires sum or max reduce")
    elif op.reduce != "none":
        raise ValueError(f"op {op.id} ({op.kind}) requires reduce='none'")

    if op.kind != "alltoallv" and op.matrix:
        raise ValueError(f"op {op.id} ({op.kind}) must have empty matrix")

    if op.kind == "p2p":
        if p != 2:
            raise ValueError(f"p2p op {op.id} requires a 2-rank group, got {p}")
        transfers: List[Transfer] = []
        for c_idx, c_bytes in _split_chunks(op.bytes, op.chunks):
            transfers.extend(
                _emit_routed_transfers(
                    op=op,
                    group_id=group.id,
                    topo=topology,
                    phase_idx=c_idx,
                    chunk_idx=c_idx,
                    src=ranks[0],
                    dst=ranks[1],
                    nbytes=c_bytes,
                    rounds=1,
                    flow_seed=c_idx,
                    rank_order=rank_order,
                )
            )
        return tuple(transfers)

    if op.kind == "alltoallv":
        if len(op.matrix) != p or any(len(row) != p for row in op.matrix):
            raise ValueError(f"alltoallv op {op.id} matrix shape mismatch for group size {p}")
        mat_sum = sum(sum(row) for row in op.matrix)
        if mat_sum != op.bytes:
            raise ValueError(f"alltoallv op {op.id} bytes ({op.bytes}) != matrix sum ({mat_sum})")
        transfers = []
        for i in range(p):
            row = op.matrix[i]
            if not any(row):
                continue
            src = ranks[i]
            for j, cell_bytes in enumerate(row):
                if cell_bytes <= 0:
                    continue
                dst = ranks[j]
                for c_idx, c_bytes in _split_chunks(cell_bytes, op.chunks):
                    transfers.extend(
                        _emit_routed_transfers(
                            op=op,
                            group_id=group.id,
                            topo=topology,
                            phase_idx=c_idx,
                            chunk_idx=c_idx,
                            src=src,
                            dst=dst,
                            nbytes=c_bytes,
                            rounds=1,
                            flow_seed=c_idx * 1009 + i * 31 + j,
                            rank_order=rank_order,
                        )
                    )
        return tuple(transfers)

    if p == 1 or op.bytes == 0:
        return ()

    transfers = []
    phase_cursor = 0
    for c_idx, c_bytes in _split_chunks(op.bytes, op.chunks):
        if op.kind == "allreduce":
            shard = _ceil_div(c_bytes, p)
            if op.algorithm == "ring":
                rs_tr, phase_cursor = _plan_ring_phase(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    step_bytes=shard,
                    rank_order=rank_order,
                )
                ag_tr, phase_cursor = _plan_ring_phase(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    step_bytes=shard,
                    rank_order=rank_order,
                )
                transfers.extend(rs_tr)
                transfers.extend(ag_tr)
            elif op.algorithm == "hd":
                k = p.bit_length() - 1
                base_shard = _ceil_div(c_bytes, 1 << k)
                rs_tr, phase_cursor = _plan_hd_halving(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    input_bytes=c_bytes,
                    rank_order=rank_order,
                )
                ag_tr, phase_cursor = _plan_hd_doubling(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    shard_bytes=base_shard,
                    restore_full=True,
                    rank_order=rank_order,
                )
                transfers.extend(rs_tr)
                transfers.extend(ag_tr)
            elif op.algorithm == "hierarchical":
                g = _hierarchical_factor(ranks, topology)
                if g == p:
                    rs_tr, phase_cursor = _plan_ring_phase(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        step_bytes=shard,
                        rank_order=rank_order,
                    )
                    ag_tr, phase_cursor = _plan_ring_phase(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        step_bytes=shard,
                        rank_order=rank_order,
                    )
                    transfers.extend(rs_tr)
                    transfers.extend(ag_tr)
                else:
                    num_dom = p // g
                    intra_shard = _ceil_div(c_bytes, g)
                    # 1. Intra-domain ReduceScatter (all domains concurrently in same phase window)
                    max_next = phase_cursor
                    for d_idx in range(num_dom):
                        sub = ranks[d_idx * g : (d_idx + 1) * g]
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=sub,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=intra_shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
                    # 2. Cross-domain rail AllReduce (each rail has size num_dom, payload intra_shard)
                    rail_shard = _ceil_div(intra_shard, num_dom)
                    max_next = phase_cursor
                    for local_i in range(g):
                        rail = tuple(ranks[d_idx * g + local_i] for d_idx in range(num_dom))
                        tr1, mid = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=rail,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=rail_shard,
                            rank_order=rank_order,
                        )
                        tr2, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=rail,
                            topo=topology,
                            start_phase=mid,
                            chunk_idx=c_idx,
                            step_bytes=rail_shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr1)
                        transfers.extend(tr2)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
                    # 3. Intra-domain AllGather
                    max_next = phase_cursor
                    for d_idx in range(num_dom):
                        sub = ranks[d_idx * g : (d_idx + 1) * g]
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=sub,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=intra_shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
            else:
                # mesh / direct 1-shot RS + 1-shot AG (dimensional factorized if p > 64)
                if p <= 64:
                    for phase_off in (0, 1):
                        for i in range(p):
                            for j in range(p):
                                if i == j:
                                    continue
                                transfers.extend(
                                    _emit_routed_transfers(
                                        op=op,
                                        group_id=group.id,
                                        topo=topology,
                                        phase_idx=phase_cursor + phase_off,
                                        chunk_idx=c_idx,
                                        src=ranks[i],
                                        dst=ranks[j],
                                        nbytes=shard,
                                        rounds=1,
                                        flow_seed=c_idx * 503 + i * p + j,
                                        rank_order=rank_order,
                                    )
                                )
                    phase_cursor += 2
                else:
                    k = p.bit_length() - 1
                    base_shard = _ceil_div(c_bytes, 1 << k)
                    rs_tr, phase_cursor = _plan_hd_halving(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        input_bytes=c_bytes,
                        rank_order=rank_order,
                    )
                    ag_tr, phase_cursor = _plan_hd_doubling(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        shard_bytes=base_shard,
                        restore_full=True,
                        rank_order=rank_order,
                    )
                    transfers.extend(rs_tr)
                    transfers.extend(ag_tr)

        elif op.kind == "reduce_scatter":
            shard = _ceil_div(c_bytes, p)
            if op.algorithm == "ring":
                tr, phase_cursor = _plan_ring_phase(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    step_bytes=shard,
                    rank_order=rank_order,
                )
                transfers.extend(tr)
            elif op.algorithm == "hd" or (op.algorithm in ("mesh", "direct") and p > 64):
                tr, phase_cursor = _plan_hd_halving(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    input_bytes=c_bytes,
                    rank_order=rank_order,
                )
                transfers.extend(tr)
            elif op.algorithm == "hierarchical":
                g = _hierarchical_factor(ranks, topology)
                if g == p:
                    tr, phase_cursor = _plan_ring_phase(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        step_bytes=shard,
                        rank_order=rank_order,
                    )
                    transfers.extend(tr)
                else:
                    num_dom = p // g
                    intra_shard = _ceil_div(c_bytes, g)
                    max_next = phase_cursor
                    for d_idx in range(num_dom):
                        sub = ranks[d_idx * g : (d_idx + 1) * g]
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=sub,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=intra_shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
                    max_next = phase_cursor
                    for local_i in range(g):
                        rail = tuple(ranks[d_idx * g + local_i] for d_idx in range(num_dom))
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=rail,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
            else:
                for i in range(p):
                    for j in range(p):
                        if i != j:
                            transfers.extend(
                                _emit_routed_transfers(
                                    op=op,
                                    group_id=group.id,
                                    topo=topology,
                                    phase_idx=phase_cursor,
                                    chunk_idx=c_idx,
                                    src=ranks[i],
                                    dst=ranks[j],
                                    nbytes=shard,
                                    rounds=1,
                                    flow_seed=c_idx * 503 + i * p + j,
                                    rank_order=rank_order,
                                )
                            )
                phase_cursor += 1

        elif op.kind == "allgather":
            # Architecture §2.1 & §6.2: op.bytes is ALREADY per-rank shard bytes (do NOT divide by p).
            shard = c_bytes
            if op.algorithm == "ring":
                tr, phase_cursor = _plan_ring_phase(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    step_bytes=shard,
                    rank_order=rank_order,
                )
                transfers.extend(tr)
            elif op.algorithm == "hd" or (op.algorithm in ("mesh", "direct") and p > 64):
                tr, phase_cursor = _plan_hd_doubling(
                    op=op,
                    group_id=group.id,
                    ranks=ranks,
                    topo=topology,
                    start_phase=phase_cursor,
                    chunk_idx=c_idx,
                    shard_bytes=shard,
                    restore_full=False,
                    rank_order=rank_order,
                )
                transfers.extend(tr)
            elif op.algorithm == "hierarchical":
                g = _hierarchical_factor(ranks, topology)
                if g == p:
                    tr, phase_cursor = _plan_ring_phase(
                        op=op,
                        group_id=group.id,
                        ranks=ranks,
                        topo=topology,
                        start_phase=phase_cursor,
                        chunk_idx=c_idx,
                        step_bytes=shard,
                        rank_order=rank_order,
                    )
                    transfers.extend(tr)
                else:
                    num_dom = p // g
                    max_next = phase_cursor
                    for local_i in range(g):
                        rail = tuple(ranks[d_idx * g + local_i] for d_idx in range(num_dom))
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=rail,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=shard,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
                    max_next = phase_cursor
                    for d_idx in range(num_dom):
                        sub = ranks[d_idx * g : (d_idx + 1) * g]
                        tr, nxt = _plan_ring_phase(
                            op=op,
                            group_id=group.id,
                            ranks=sub,
                            topo=topology,
                            start_phase=phase_cursor,
                            chunk_idx=c_idx,
                            step_bytes=shard * num_dom,
                            rank_order=rank_order,
                        )
                        transfers.extend(tr)
                        max_next = max(max_next, nxt)
                    phase_cursor = max_next
            else:
                for i in range(p):
                    for j in range(p):
                        if i != j:
                            transfers.extend(
                                _emit_routed_transfers(
                                    op=op,
                                    group_id=group.id,
                                    topo=topology,
                                    phase_idx=phase_cursor,
                                    chunk_idx=c_idx,
                                    src=ranks[i],
                                    dst=ranks[j],
                                    nbytes=shard,
                                    rounds=1,
                                    flow_seed=c_idx * 503 + i * p + j,
                                    rank_order=rank_order,
                                )
                            )
                phase_cursor += 1

        elif op.kind == "alltoall":
            slice_b = _ceil_div(c_bytes, p)
            for i in range(p):
                transfers.extend(
                    _emit_routed_transfers(
                        op=op,
                        group_id=group.id,
                        topo=topology,
                        phase_idx=phase_cursor,
                        chunk_idx=c_idx,
                        src=ranks[i],
                        dst=ranks[i],
                        nbytes=slice_b,
                        rounds=1,
                        flow_seed=c_idx,
                        rank_order=rank_order,
                    )
                )
            if op.algorithm == "hd" or p > 128:
                # Bruck O(p log p) collective exchange avoids O(p^2) blowups at 1024 ranks.
                steps = (p - 1).bit_length()
                step_b = _ceil_div(c_bytes, 2)
                for s in range(steps):
                    dist = 1 << s
                    for i in range(p):
                        dst = ranks[(i + dist) % p]
                        transfers.extend(
                            _emit_routed_transfers(
                                op=op,
                                group_id=group.id,
                                topo=topology,
                                phase_idx=phase_cursor + s,
                                chunk_idx=c_idx,
                                src=ranks[i],
                                dst=dst,
                                nbytes=step_b,
                                rounds=1,
                                flow_seed=c_idx * 613 + s * p + i,
                                rank_order=rank_order,
                            )
                        )
                phase_cursor += max(1, steps)
            else:
                for i in range(p):
                    for j in range(p):
                        if i != j:
                            transfers.extend(
                                _emit_routed_transfers(
                                    op=op,
                                    group_id=group.id,
                                    topo=topology,
                                    phase_idx=phase_cursor,
                                    chunk_idx=c_idx,
                                    src=ranks[i],
                                    dst=ranks[j],
                                    nbytes=slice_b,
                                    rounds=1,
                                    flow_seed=c_idx * 613 + i * p + j,
                                    rank_order=rank_order,
                                )
                            )
                phase_cursor += 1
        else:
            raise ValueError(f"unsupported collective kind: {op.kind}")

    return tuple(transfers)


def _tarjan_cycles(adj: Mapping[str, Sequence[str]]) -> List[List[str]]:
    """Iterative Tarjan SCC cycle detector (O(V + E), recursion-free for 1024+ rank graphs)."""
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    cycles: List[List[str]] = []

    for root in sorted(adj.keys()):
        if root in indices:
            continue
        call_stack: List[Tuple[str, int]] = [(root, 0)]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)

        while call_stack:
            v, neighbor_idx = call_stack[-1]
            neighbors = adj.get(v, ())
            if neighbor_idx < len(neighbors):
                call_stack[-1] = (v, neighbor_idx + 1)
                w = neighbors[neighbor_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    scc: List[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == v:
                            break
                    if len(scc) > 1 or (scc and v in adj.get(v, ())):
                        cycles.append(sorted(scc))
    return cycles


def check_collectives(launches: Sequence[Launch]) -> List[Issue]:
    """Verify domain membership, rendezvous completeness, send/recv conservation, and wait order."""
    issues: List[Issue] = []
    if not launches:
        return issues

    by_group_seq: Dict[Tuple[str, int], List[Launch]] = {}
    per_rank_stream: Dict[Tuple[int, str], List[Tuple[str, int, str]]] = {}

    for item in launches:
        if not item.group_ranks or len(set(item.group_ranks)) != len(item.group_ranks) or any(r < 0 for r in item.group_ranks):
            issues.append(
                Issue("GROUP_MISMATCH", "comm", "group_ranks_invalid", (item.op_id, item.group_id), (max(0, item.rank),), None)
            )
            continue
        if item.rank not in item.group_ranks:
            issues.append(
                Issue("GROUP_MISMATCH", "comm", "rank_not_in_group", (item.op_id, item.group_id), (item.rank,), None)
            )
            continue
        key = (item.group_id, item.seq)
        by_group_seq.setdefault(key, []).append(item)
        stream_key = (
            (item.rank, f"{item.stream}.p2p.{item.group_id}")
            if item.kind == "p2p"
            else (item.rank, item.stream)
        )
        per_rank_stream.setdefault(stream_key, []).append((item.group_id, item.seq, item.op_id))

    for (group_id, seq), members in sorted(by_group_seq.items()):
        first = members[0]
        expected_ranks = first.group_ranks
        refs = (first.op_id, group_id)

        if any(m.group_ranks != expected_ranks for m in members):
            issues.append(Issue("GROUP_MISMATCH", "comm", "group_definition_mismatch", refs, tuple(sorted({m.rank for m in members})), None))
            continue

        seen_ranks: Dict[int, Launch] = {}
        dup_ranks: List[int] = []
        for m in members:
            if m.rank in seen_ranks:
                dup_ranks.append(m.rank)
            seen_ranks[m.rank] = m
        if dup_ranks:
            issues.append(Issue("GROUP_MISMATCH", "comm", "duplicate_rank_launch", refs, tuple(sorted(set(dup_ranks))), None))

        if first.kind == "p2p" and len(expected_ranks) != 2:
            issues.append(Issue("GROUP_MISMATCH", "comm", "p2p_group_arity", refs, expected_ranks, None))
            continue

        missing = tuple(r for r in expected_ranks if r not in seen_ranks)
        if missing:
            issues.append(Issue("DEADLOCK", "comm", "collective_absent_rank", refs, missing, None))
            continue

        ordered_members = [seen_ranks[r] for r in expected_ranks]
        sigs = {(m.kind, m.dtype, m.reduce) for m in ordered_members}
        if len(sigs) > 1:
            issues.append(Issue("GROUP_MISMATCH", "comm", "collective_signature_mismatch", refs, expected_ranks, None))
            continue

        if first.kind in ("allreduce", "reduce_scatter"):
            if first.reduce not in ("sum", "max"):
                issues.append(Issue("CAPABILITY", "comm", "invalid_reduce_op", refs, expected_ranks, None))
        elif first.reduce != "none":
            issues.append(Issue("CAPABILITY", "comm", "unexpected_reduce_op", refs, expected_ranks, None))

        if len({m.bytes for m in ordered_members}) > 1:
            issues.append(Issue("COUNT_MISMATCH", "comm", "collective_bytes_mismatch", refs, expected_ranks, None))
            continue

        for m in ordered_members:
            if m.alignment_bytes > 1 and m.bytes % m.alignment_bytes != 0:
                issues.append(Issue("COUNT_MISMATCH", "comm", "dma_alignment", refs, (m.rank,), None))
                break

        if first.kind == "p2p":
            sender, receiver = ordered_members[0], ordered_members[1]
            if sender.send_matrix_row is not None and receiver.recv_matrix_col is not None:
                if len(sender.send_matrix_row) != 2 or len(receiver.recv_matrix_col) != 2:
                    issues.append(Issue("COUNT_MISMATCH", "comm", "p2p_vector_arity", refs, expected_ranks, None))
                elif sender.send_matrix_row[1] != receiver.recv_matrix_col[0]:
                    issues.append(Issue("COUNT_MISMATCH", "comm", "p2p_send_recv_mismatch", refs, expected_ranks, None))

        elif first.kind == "alltoallv":
            p = len(expected_ranks)
            rows_ok = all(m.send_matrix_row is not None and len(m.send_matrix_row) == p for m in ordered_members)
            if not rows_ok:
                issues.append(Issue("COUNT_MISMATCH", "comm", "alltoallv_missing_send_row", refs, expected_ranks, None))
                continue
            total_sent = sum(sum(m.send_matrix_row) for m in ordered_members if m.send_matrix_row is not None)
            if total_sent != first.bytes:
                issues.append(Issue("COUNT_MISMATCH", "comm", "alltoallv_total_mismatch", refs, expected_ranks, None))
            conservation_bad: List[int] = []
            align_bad: List[int] = []
            cap_bad: List[int] = []
            for j in range(p):
                mj = ordered_members[j]
                col_sum = 0
                for i in range(p):
                    mi = ordered_members[i]
                    sent_ij = mi.send_matrix_row[j]  # type: ignore[index]
                    if sent_ij < 0:
                        conservation_bad.extend((mi.rank, mj.rank))
                    if mi.alignment_bytes > 1 and sent_ij % mi.alignment_bytes != 0:
                        align_bad.append(mi.rank)
                    col_sum += sent_ij
                    if mj.recv_matrix_col is not None:
                        if len(mj.recv_matrix_col) != p or mj.recv_matrix_col[i] != sent_ij:
                            conservation_bad.extend((mi.rank, mj.rank))
                if mj.route_capacity_bytes is not None and col_sum > mj.route_capacity_bytes:
                    cap_bad.append(mj.rank)
            if conservation_bad:
                issues.append(
                    Issue("COUNT_MISMATCH", "comm", "alltoallv_conservation", refs, tuple(sorted(set(conservation_bad))), None)
                )
            if align_bad:
                issues.append(
                    Issue("COUNT_MISMATCH", "comm", "alltoallv_alignment", refs, tuple(sorted(set(align_bad))), None)
                )
            if cap_bad:
                issues.append(
                    Issue("CAPABILITY", "comm", "route_capacity_exceeded", refs, tuple(sorted(set(cap_bad))), None)
                )

    # Check collective launch ordering across streams/ranks for circular rendezvous wait.
    wait_adj: Dict[str, List[str]] = {}
    key_to_op: Dict[str, str] = {}
    key_to_ranks: Dict[str, Set[int]] = {}
    for (rank, _stream), seq_list in per_rank_stream.items():
        prev_node: Optional[str] = None
        for gid, seq, op_id in seq_list:
            nid = f"{gid}#{seq}"
            wait_adj.setdefault(nid, [])
            key_to_op[nid] = op_id
            key_to_ranks.setdefault(nid, set()).add(rank)
            if prev_node is not None and prev_node != nid:
                wait_adj[prev_node].append(nid)
            prev_node = nid

    for scc in _tarjan_cycles(wait_adj):
        refs_cycle = tuple(dict.fromkeys(key_to_op.get(k, k) for k in scc))
        ranks_cycle = tuple(sorted({r for k in scc for r in key_to_ranks.get(k, ())}))
        issues.append(Issue("DEADLOCK", "comm", "collective_order_cycle", refs_cycle, ranks_cycle, None))

    return issues


def _rules_overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    ma, mb = a["match"], b["match"]
    ranks_ov = max(ma["min_ranks"], mb["min_ranks"]) <= min(ma["max_ranks"], mb["max_ranks"])
    bytes_ov = max(ma["min_bytes"], mb["min_bytes"]) <= min(ma["max_bytes"], mb["max_bytes"])
    if not (ranks_ov and bytes_ov):
        return False
    dt_a, dt_b = ma.get("data_type"), mb.get("data_type")
    if dt_a is not None and dt_b is not None and dt_a != dt_b:
        return False
    return True


def simulate_tuner_first_hit(
    config: Mapping[str, Any],
    op_kind: str,
    ranks: int,
    nbytes: int,
    dtype: str,
    candidates: Sequence[Tuple[str, str, str]] = _DEFAULT_CANDIDATE_TABLE,
) -> Tuple[bool, int, Optional[int]]:
    """Simulate 07_tuner_plugin MyUpdateAlgoCostTable first-hit terminal semantics.

    Returns `(matched, modified_count, hit_rule_index)`:
    - First rule matching `(ranks, nbytes, data_type)` EXCLUSIVELY owns the op.
    - If target `(engine, executor, template)` is absent from `candidates`, `modified_count == 0`
      and `matched == False`, yet later rules are NEVER examined (`firsthit` termination).
    """
    op_types = config.get("op_types", {})
    section = op_types.get(op_kind)
    if not isinstance(section, Mapping):
        return False, 0, None
    rules = section.get("rules", ())
    tuner_dt = _DTYPE_TO_TUNER.get(dtype, dtype)

    for idx, rule in enumerate(rules):
        match = rule["match"]
        # Topology filter at domain creation + inclusive byte/type check at runtime.
        if ranks < match.get("min_ranks", 0) or ranks > match.get("max_ranks", MAX_UINT32_BYTES):
            continue
        if nbytes < match.get("min_bytes", 0) or nbytes > match.get("max_bytes", MAX_UINT32_BYTES):
            continue
        rule_dt = match.get("data_type")
        if rule_dt is not None and rule_dt != tuner_dt:
            continue

        eng = rule.get("engine", "*")
        exe = rule.get("executor", "*")
        tpl = rule.get("template", "*")
        modified = 0
        for c_eng, c_exe, c_tpl in candidates:
            if (eng in ("*", c_eng)) and (exe in ("*", c_exe)) and (tpl in ("*", c_tpl)):
                modified += 1
        return (modified > 0), modified, idx

    return False, 0, None


def _profile_tuner_candidates(profile: Profile) -> Tuple[Tuple[str, str, str], ...]:
    disabled_engines: Set[str] = set()
    for cap in profile.capabilities:
        if cap.startswith("no_tuner_engine_"):
            disabled_engines.add(cap[len("no_tuner_engine_") :].lower())
    return tuple(c for c in _DEFAULT_CANDIDATE_TABLE if c[0] not in disabled_engines)


def emit_tuner(ops: Sequence[Op], profile: Profile) -> dict:
    """Emit a validated `hccl_tuner_config.json` payload with overlap rejection and readback check."""
    candidates = _profile_tuner_candidates(profile)
    grouped_rules: Dict[str, List[Dict[str, Any]]] = {}
    probe_queries: List[Tuple[str, int, str, Tuple[str, str, str]]] = []
    total_rules = 0

    for op in ops:
        if op.kind == "p2p":
            continue
        if op.kind not in _TUNER_OPS:
            raise ValueError(f"unsupported tuner op kind: {op.kind}")
        if op.engine not in _ENGINE_TO_TUNER:
            raise ValueError(f"unsupported tuner engine: {op.engine}")
        if op.algorithm not in _ALGO_TO_TUNER:
            raise ValueError(f"unsupported tuner algorithm: {op.algorithm}")
        if op.dtype not in _DTYPE_TO_TUNER:
            raise ValueError(f"unsupported tuner dtype: {op.dtype}")
        if op.bytes < 0 or op.bytes > MAX_UINT32_BYTES:
            raise ValueError(f"op {op.id} bytes out of HCCL tuner uint32 range")

        eng = _ENGINE_TO_TUNER[op.engine]
        exe, tpl = _ALGO_TO_TUNER[op.algorithm]
        # Architecture §6.2.3: AG op.bytes is already per-rank send shard; never divide by p again.
        eff_bytes = op.bytes
        new_rule: Dict[str, Any] = {
            "match": {
                "min_ranks": 2,
                "max_ranks": MAX_UINT32_BYTES,
                "min_bytes": eff_bytes,
                "max_bytes": eff_bytes,
                "data_type": _DTYPE_TO_TUNER[op.dtype],
            },
            "engine": eng,
            "executor": exe,
            "template": tpl,
            "cost": 0.0,
        }

        existing = grouped_rules.setdefault(op.kind, [])
        duplicate = False
        for prev in existing:
            if _rules_overlap(prev, new_rule):
                same_target = (
                    prev["engine"] == new_rule["engine"]
                    and prev["executor"] == new_rule["executor"]
                    and prev["template"] == new_rule["template"]
                )
                if same_target and prev["match"] == new_rule["match"]:
                    duplicate = True
                    break
                raise ValueError(
                    f"overlapping tuner rules for {op.kind} at bytes={eff_bytes} dtype={op.dtype}"
                )
        if duplicate:
            continue

        if len(existing) + 1 > MAX_TUNER_RULES_PER_OP:
            raise ValueError(f"tuner rules for {op.kind} exceed per-op limit {MAX_TUNER_RULES_PER_OP}")
        if total_rules + 1 > MAX_TUNER_TOTAL_RULES:
            raise ValueError(f"tuner rules exceed total limit {MAX_TUNER_TOTAL_RULES}")

        existing.append(new_rule)
        total_rules += 1
        probe_queries.append((op.kind, eff_bytes, op.dtype, (eng, exe, tpl)))

    config: Dict[str, Any] = {
        "version": 1,
        "op_types": {kind: {"rules": rules} for kind, rules in grouped_rules.items() if rules},
    }

    # Readback verification: ensure every emitted rule hits >0 candidates under first-hit semantics.
    for kind, eff_bytes, dtype, target in probe_queries:
        matched, modified, hit_idx = simulate_tuner_first_hit(
            config, kind, ranks=8, nbytes=eff_bytes, dtype=dtype, candidates=candidates
        )
        if not matched or modified <= 0 or hit_idx is None:
            raise ValueError(
                f"tuner readback 0-modified failure for {kind} target={target} (absent from profile candidates)"
            )

    return config


class ManagedVMExecutor:
    """Controlled local/remote interactive hvm session executor with concurrency and pty isolation."""

    def __init__(
        self,
        max_concurrency: Optional[int] = None,
        remote_runner: Optional[Callable[[VMPlan, int], Tuple[int, str]]] = None,
        workdir: Optional[Path] = None,
    ) -> None:
        self.workdir = workdir
        cpu_cap = max(1, min(4, (os.cpu_count() or 2) // 2))
        limit = cpu_cap if max_concurrency is None else max(1, max_concurrency)
        self._sem = threading.BoundedSemaphore(limit)
        self._partition_lock = threading.Lock()
        self._remote_runner = remote_runner

    def execute_interactive(
        self,
        executable: str,
        plan: VMPlan,
        timeout_s: int,
        env_overrides: Optional[Mapping[str, str]] = None,
    ) -> Tuple[bool, bool, str]:
        """Run a controlled `(hvm)$>` interactive session without persisting raw stdout.

        Returns `(timed_out, clean_exit, sanitized_transcript_in_memory)`.
        """
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        for step in plan.steps:
            if not _SAFE_STEP_RE.fullmatch(step) or ".." in step.split("/"):
                raise ValueError(f"rejected unsafe VM command step: {step}")

        if self._remote_runner is not None:
            with self._sem, self._partition_lock:
                rc, output = self._remote_runner(plan, timeout_s)
                return (rc == -9), (rc == 0), output[:65536]

        if not plan.steps:
            return False, True, ""

        start_tokens = plan.steps[0].split()
        if len(start_tokens) < 2 or start_tokens[0] != "hccl-vm" or start_tokens[1] != "start":
            raise ValueError("first VMPlan step must be 'hccl-vm start <cluster_yaml> ...'")
        argv = [executable, *start_tokens[1:]]
        interactive_cmds = list(plan.steps[1:])
        if not interactive_cmds or interactive_cmds[-1] != "exit":
            interactive_cmds.append("exit")

        clean_env: Dict[str, str] = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        if env_overrides:
            for k, v in env_overrides.items():
                if re.fullmatch(r"^HCCL[A-Z0-9_]*$", k) and re.fullmatch(r"^[a-zA-Z0-9_.-]{1,64}$", v):
                    clean_env[k] = v

        with self._sem:
            import pty

            master_fd, slave_fd = pty.openpty()
            proc: Optional[subprocess.Popen[bytes]] = None
            chunks: List[str] = []
            total_chars = 0
            timed_out = False
            try:
                proc = subprocess.Popen(
                    argv,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    env=clean_env,
                    cwd=self.workdir,
                    close_fds=True,
                    start_new_session=True,
                )
                os.close(slave_fd)
                slave_fd = -1

                deadline = time.monotonic() + float(timeout_s)
                pending_idx = 0
                tail_buf = ""

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    ready, _, _ = select.select([master_fd], [], [], min(0.05, remaining))
                    if ready:
                        try:
                            data = os.read(master_fd, 4096)
                        except OSError:
                            data = b""
                        if not data:
                            if proc.poll() is not None:
                                break
                            continue
                        piece = data.decode("utf-8", errors="replace")
                        if total_chars < 65536:
                            chunks.append(piece[: 65536 - total_chars])
                            total_chars += len(chunks[-1])
                        tail_buf = (tail_buf + piece)[-256:]
                        while "(hvm)$>" in tail_buf and pending_idx < len(interactive_cmds):
                            pos = tail_buf.find("(hvm)$>")
                            tail_buf = tail_buf[pos + len("(hvm)$>") :]
                            cmd_line = (interactive_cmds[pending_idx] + "\n").encode("utf-8")
                            os.write(master_fd, cmd_line)
                            pending_idx += 1
                    else:
                        if proc.poll() is not None:
                            break

                if timed_out and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=2)
                elif proc.poll() is None:
                    try:
                        os.write(master_fd, b"exit\n")
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=max(0.2, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=2)

                clean_exit = (not timed_out) and (proc.returncode == 0) and (pending_idx == len(interactive_cmds))
                return timed_out, clean_exit, "".join(chunks)
            finally:
                if slave_fd >= 0:
                    try:
                        os.close(slave_fd)
                    except OSError:
                        pass
                try:
                    os.close(master_fd)
                except OSError:
                    pass
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass


class HCCLVMBridge:
    """Pluggable bridge to external `hccl-vm` CLI with strict template and Checker verification."""

    def __init__(
        self,
        executable: Optional[str] = None,
        hccl_root: Optional[Path] = None,
        executor: Optional[ManagedVMExecutor] = None,
        templates: Sequence[VMTemplateSpec] = REGISTERED_VM_TEMPLATES,
        qemu_available: Optional[bool] = None,
    ) -> None:
        self._explicit_exe = executable
        self._hccl_root = Path(hccl_root) if hccl_root is not None else None
        self._executor = executor or ManagedVMExecutor()
        self._templates = tuple(templates)
        self._template_by_id = {t.template_id: t for t in self._templates}
        self._qemu_available = qemu_available

    def detect(self) -> Optional[str]:
        """Locate an executable `hccl-vm` binary without executing arbitrary paths."""
        if self._explicit_exe is not None:
            cand = Path(self._explicit_exe)
            if cand.is_file() and not cand.is_symlink() and os.access(cand, os.X_OK):
                return str(cand)
            return None
        found = shutil.which("hccl-vm")
        if found:
            cand = Path(found)
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        return None

    def _has_aicpu_sim_runtime(self) -> bool:
        if self._qemu_available is not None:
            return self._qemu_available
        machine = platform.machine().lower()
        if machine in ("aarch64", "arm64"):
            return True
        return shutil.which("qemu-aarch64") is not None

    def render_topology(self, topo: Topology, profile: Profile) -> str:
        """Render restricted AutoTango topology YAML and verify exact readback digest."""
        if topo.arch != profile.arch:
            raise ValueError(f"topology arch {topo.arch} mismatches profile arch {profile.arch}")
        issues = validate_topology(topo)
        if issues:
            raise ValueError(f"cannot render invalid topology: {issues[0].rule}")

        lines = [
            f"schema: {topo.schema}",
            f"topology_id: {topo.topology_id}",
            f"arch: {topo.arch}",
            f"world_size: {topo.world_size}",
            f"hbm_bytes: {topo.hbm_bytes}",
            f"peak_flops_s: {topo.peak_flops_s}",
            f"hbm_bytes_s: {topo.hbm_bytes_s}",
            "planes:",
        ]
        for plane in topo.planes:
            dims_str = "[" + ", ".join(str(d) for d in plane.dims) + "]"
            lines.extend(
                [
                    f"  - netlayer: {plane.netlayer}",
                    f"    kind: {plane.kind}",
                    f"    dims: {dims_str}",
                    f"    group_size: {plane.group_size}",
                    f"    alpha_ns: {plane.alpha_ns}",
                    f"    bytes_s: {plane.bytes_s}",
                    f"    sharing: {plane.sharing}",
                ]
            )
            if plane.disabled_pairs:
                pairs_str = "[" + ", ".join(f"[{u}, {v}]" for u, v in plane.disabled_pairs) + "]"
                lines.append(f"    disabled_pairs: {pairs_str}")

        rendered = "\n".join(lines) + "\n"
        readback = parse_topology_text(rendered)
        if digest(readback) != digest(topo):
            raise ValueError("topology YAML readback digest mismatch")
        return rendered

    def _match_template(self, op: Op, group: Group, profile: Profile) -> Optional[VMTemplateSpec]:
        ranks_n = len(group.ranks)
        requested_tpl: Optional[str] = None
        for cap in profile.capabilities:
            if cap.startswith("vm_template:"):
                requested_tpl = cap.split(":", 1)[1]
                break

        for tpl in self._templates:
            if requested_tpl is not None and tpl.template_id != requested_tpl:
                continue
            if (
                tpl.kind == op.kind
                and tpl.ranks == ranks_n
                and op.engine in tpl.engines
                and op.dtype in tpl.dtypes
            ):
                return tpl
        return None

    def plan(self, fsir: FSIR, ctx: RunContext) -> VMPlan:
        """Build a controlled HCCL-VM execution plan for matching collective fragments."""
        issues: List[Issue] = []
        if ctx.profile.arch != ctx.topology.arch:
            issues.append(
                Issue("CAPABILITY", "comm", "vm_arch_mismatch", (ctx.profile.id, ctx.topology.topology_id), (), None)
            )
            return VMPlan(ctx.profile.id, (), (), tuple(issues))

        for cap in ctx.profile.capabilities:
            if cap.startswith("vm_template:"):
                tpl_name = cap.split(":", 1)[1]
                if tpl_name not in self._template_by_id:
                    issues.append(
                        Issue("CAPABILITY", "comm", "unknown_vm_template", (tpl_name,), (), None)
                    )
                    return VMPlan(ctx.profile.id, (), (), tuple(issues))

        groups = {g.id: g for g in fsir.parallel.groups}
        chosen_tpl: Optional[VMTemplateSpec] = None
        covered_ops: List[str] = []

        for op in fsir.comm.ops:
            grp = groups.get(op.group)
            if grp is None:
                issues.append(Issue("GROUP_MISMATCH", "comm", "missing_group", (op.id, op.group), (), None))
                continue
            if op.engine == "AI_CPU" and not self._has_aicpu_sim_runtime():
                issues.append(Issue("CAPABILITY", "comm", "aicpu_qemu_unavailable", (op.id,), grp.ranks, None))
                continue
            tpl = self._match_template(op, grp, ctx.profile)
            if tpl is None:
                issues.append(Issue("CAPABILITY", "comm", "unmatched_vm_template", (op.id,), grp.ranks, None))
                continue
            if self._hccl_root is not None:
                bin_path = self._hccl_root / tpl.binary_relpath
                if not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
                    issues.append(Issue("VM_UNAVAILABLE", "comm", "missing_sample_binary", (op.id, tpl.template_id), (), None))
                    continue
            if chosen_tpl is None:
                chosen_tpl = tpl
            if tpl.template_id == chosen_tpl.template_id:
                covered_ops.append(op.id)

        if chosen_tpl is None:
            if not issues and not fsir.comm.ops:
                issues.append(Issue("CAPABILITY", "comm", "no_comm_ops_for_vm", (), (), None))
            return VMPlan(ctx.profile.id, (), (), tuple(issues))

        steps: List[str] = [
            f"hccl-vm start {chosen_tpl.cluster_yaml} --level 1",
            "hccl-vm plugin install @runner",
            f"hccl-vm mock-comm {chosen_tpl.mock_comm_code}",
            chosen_tpl.binary_relpath + (" 8 1024" if chosen_tpl.template_id.endswith("_custom_ccu") else ""),
        ]
        if chosen_tpl.checker_supported:
            steps.append("hccl-vm plugin run @checker")
        steps.append("exit")

        return VMPlan(
            profile_id=chosen_tpl.template_id,
            steps=tuple(steps),
            coverage=tuple(covered_ops),
            issues=tuple(issues),
        )

    def run(self, plan: VMPlan, timeout_s: int) -> VM:
        """Execute a `VMPlan` via the controlled interactive session and parse Checker/self-check."""
        if not plan.steps:
            return VM("skip", "skip", "skip", plan.coverage, plan.profile_id or None)

        exe = self.detect()
        if exe is None and self._executor._remote_runner is None:
            return VM("unavailable", "skip", "skip", plan.coverage, plan.profile_id)

        tpl = self._template_by_id.get(plan.profile_id)
        expected_ranks = tpl.ranks if tpl is not None else 0
        expects_checker = "hccl-vm plugin run @checker" in plan.steps
        checker_supported = tpl.checker_supported if tpl is not None else expects_checker

        timed_out, clean_exit, transcript = self._executor.execute_interactive(
            executable=exe or "hccl-vm",
            plan=plan,
            timeout_s=timeout_s,
        )
        if timed_out or not clean_exit:
            return VM("fail", "skip" if not expects_checker else "fail", "fail", plan.coverage, plan.profile_id)

        # Verify rank count & sample self-check independently from @checker (LL-TRAIN-003).
        # Separate sample execution output from subsequent `@checker` plugin output.
        checker_cmd_pos = transcript.find("hccl-vm plugin run @checker")
        if checker_cmd_pos >= 0:
            sample_transcript = transcript[:checker_cmd_pos]
            checker_transcript = transcript[checker_cmd_pos:]
        else:
            # When pty echo is off, split before 'Checker' diagnostic lines if present.
            m_chk = re.search(r"(?m)^.*?\bChecker\b.*$", transcript)
            if m_chk is not None:
                sample_transcript = transcript[: m_chk.start()]
                checker_transcript = transcript[m_chk.start() :]
            else:
                sample_transcript = transcript
                checker_transcript = transcript

        rank_ids = {int(m.group(1)) for m in re.finditer(r"rankId:\s*([0-9]+)", sample_transcript)}
        explicit_self_fail = bool(
            re.search(r"(?i)\b(?:self[_-]?check\s*failed|verify\s*failed|sample\s*error)\b", sample_transcript)
        )
        ranks_ok = (expected_ranks == 0) or (len(rank_ids) == expected_ranks and rank_ids == set(range(expected_ranks)))
        self_check_status = "pass" if (ranks_ok and not explicit_self_fail) else "fail"

        if not checker_supported:
            # Custom CCU ops: record checker='unsupported' with independent self_check.
            return VM(
                runner="pass" if self_check_status == "pass" else "fail",
                checker="unsupported",
                self_check=self_check_status,
                coverage=plan.coverage,
                profile_id=plan.profile_id,
            )

        checker_all_success = bool(re.search(r"\bAll Success\b", checker_transcript))
        checker_status = "pass" if checker_all_success else "fail"
        runner_status = "pass" if (self_check_status == "pass" and checker_status == "pass") else "fail"
        return VM(
            runner=runner_status,
            checker=checker_status,
            self_check=self_check_status,
            coverage=plan.coverage,
            profile_id=plan.profile_id,
        )
