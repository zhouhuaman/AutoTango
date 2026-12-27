"""Reversible single-process virtual HCCL collective & P2P interceptor backed by hccl_vm_ext."""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..contracts import Group, Issue, Op, Plane, Topology
from ..hccl_vm_ext import Launch, Transfer, check_collectives, plan_collective
from ..topology import validate_topology
from .contracts import EventTape, VirtualCommEvent, VirtualSyncEvent

_MISSING = object()

_VALID_GROUP_AXES = frozenset({
    "dp",
    "dp_shard",
    "dp_replicate",
    "tp",
    "pp",
    "cp",
    "ep",
    "etp",
    "expert_dp",
    "world",
    "p2p",
})

_DTYPE_STR_TO_HCCL: Dict[str, str] = {
    "torch.bfloat16": "bf16",
    "bfloat16": "bf16",
    "torch.float16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "torch.float32": "fp32",
    "float32": "fp32",
    "float": "fp32",
    "torch.float64": "fp32",
    "float64": "fp32",
    "torch.int32": "int32",
    "int32": "int32",
    "torch.int64": "int32",
    "int64": "int32",
    "torch.int8": "fp8",
    "int8": "fp8",
    "torch.uint8": "fp8",
    "uint8": "fp8",
}


def build_virtual_topology(world_size: int, arch: str = "Ascend910B2") -> Topology:
    """Build a validated single-node or multi-node Ascend Topology for arbitrary world_size."""
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")

    is_950 = "950" in arch
    hbm_bytes = (96 << 30) if is_950 else (64 << 30)
    peak_flops_s = 700_000_000_000_000 if is_950 else 353_894_400_000_000
    hbm_bytes_s = 2_400_000_000_000 if is_950 else 1_600_000_000_000
    intra_bw = 112_000_000_000 if is_950 else 56_000_000_000
    inter_bw = 50_000_000_000 if is_950 else 25_000_000_000
    intra_alpha_ns = 1_500 if is_950 else 2_500
    inter_alpha_ns = 5_000 if is_950 else 8_000

    planes: List[Plane] = []
    if world_size <= 8:
        planes.append(
            Plane(
                netlayer=0,
                kind="nd_fullmesh",
                dims=(world_size,),
                group_size=world_size,
                alpha_ns=intra_alpha_ns,
                bytes_s=intra_bw,
                sharing="directed_link",
                disabled_pairs=(),
            )
        )
    else:
        intra = math.gcd(world_size, 8)
        if intra <= 1:
            for cand in (7, 6, 5, 4, 3, 2):
                if world_size % cand == 0:
                    intra = cand
                    break
        if intra > 1:
            planes.append(
                Plane(
                    netlayer=0,
                    kind="nd_fullmesh",
                    dims=(intra,),
                    group_size=intra,
                    alpha_ns=intra_alpha_ns,
                    bytes_s=intra_bw,
                    sharing="directed_link",
                    disabled_pairs=(),
                )
            )
        num_leaves = max(1, world_size // max(1, intra))
        num_spines = max(1, min(8, num_leaves))
        planes.append(
            Plane(
                netlayer=1 if planes else 0,
                kind="clos",
                dims=(num_leaves, num_spines),
                group_size=world_size,
                alpha_ns=inter_alpha_ns,
                bytes_s=inter_bw,
                sharing="leaf_uplink",
                disabled_pairs=(),
            )
        )

    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"virtual_{arch.lower()}_{world_size}p",
        arch=arch,
        world_size=world_size,
        hbm_bytes=hbm_bytes,
        peak_flops_s=peak_flops_s,
        hbm_bytes_s=hbm_bytes_s,
        planes=tuple(planes),
    )
    issues = validate_topology(topo)
    if issues:
        raise ValueError(f"failed to construct valid virtual topology: {issues[0].rule}")
    return topo


def transfers_duration_ms(transfers: Sequence[Transfer], launch_overhead_ns: int = 3_000) -> float:
    """Compute collective execution time in milliseconds from planned multi-phase Transfers."""
    if not transfers:
        return 0.0
    by_phase: Dict[int, List[Transfer]] = {}
    for tr in transfers:
        if tr.src == tr.dst or tr.bytes <= 0:
            continue
        by_phase.setdefault(tr.phase_idx, []).append(tr)
    if not by_phase:
        return 0.0

    total_ns = float(max(0, launch_overhead_ns))
    for _, phase_trs in sorted(by_phase.items()):
        alpha_ns = max(tr.alpha_ns * max(1, tr.rounds) for tr in phase_trs)
        link_bytes: Dict[str, int] = {}
        link_bw: Dict[str, int] = {}
        for tr in phase_trs:
            keys = tr.links if tr.links else (f"nl{tr.netlayer}:{tr.src}->{tr.dst}",)
            for lk in keys:
                link_bytes[lk] = link_bytes.get(lk, 0) + tr.bytes
                prev_bw = link_bw.get(lk)
                link_bw[lk] = tr.plane_bytes_s if prev_bw is None else min(prev_bw, tr.plane_bytes_s)
        max_bw_ns = max(
            (nbytes * 1_000_000_000.0) / float(max(1, link_bw[lk]))
            for lk, nbytes in link_bytes.items()
        )
        total_ns += float(alpha_ns) + max_bw_ns
    return total_ns / 1_000_000.0


@dataclass(frozen=True)
class FakeProcessGroup:
    """Lightweight virtual ProcessGroup supporting TP/DP/EP/CP/PP subgroup queries."""

    name: str
    ranks: Tuple[int, ...]
    global_rank: int
    axis: str = "world"
    group_desc: str = ""

    @property
    def group_name(self) -> str:
        return self.name

    def rank(self) -> int:
        try:
            return self.ranks.index(self.global_rank)
        except ValueError:
            return -1

    def size(self) -> int:
        return len(self.ranks)

    def backend(self) -> str:
        return "hccl"

    def _get_backend_name(self) -> str:
        return "hccl"


class FakeWork:
    """Asynchronous collective / P2P handle emitting DAG synchronization edges on wait()."""

    def __init__(
        self,
        tape: EventTape,
        event: VirtualCommEvent,
        outputs: Sequence[Any] = (),
    ) -> None:
        self._tape = tape
        self.event = event
        self._outputs = tuple(outputs)
        self._completed = False
        self.wait_event: Optional[VirtualSyncEvent] = None

    def wait(self, timeout: Any = None) -> bool:
        del timeout
        if self._completed:
            return True
        t0 = self._tape.now()
        target_stream = self._tape.stream
        deps_list: List[int] = []
        prev_on_stream = self._tape.last.get(target_stream)
        if prev_on_stream is not None and prev_on_stream != self.event.id:
            deps_list.append(prev_on_stream)
        deps_list.append(self.event.id)
        deps = tuple(sorted(set(deps_list)))
        t1 = self._tape.now()
        self.wait_event = self._tape.emit(
            VirtualSyncEvent,
            name="hccl_work_wait",
            stream=target_stream,
            host_ns=t0,
            host_duration_ns=max(1, t1 - t0),
            deps=deps,
            implicit=False,
            blocking=False,
            detail=f"wait:{self.event.name}:{self.event.group}#{self.event.id}",
        )
        self._completed = True
        return True

    def is_completed(self) -> bool:
        return self._completed

    def is_success(self) -> bool:
        return True

    def synchronize(self) -> None:
        self.wait()

    def result(self) -> List[Any]:
        return list(self._outputs)

    def get_future(self) -> Any:
        import torch

        fut: Any = torch.futures.Future()
        fut.set_result(list(self._outputs))
        return fut


@contextmanager
def _without_dispatch_modes_for_real_tensor(tensor: Any):
    """Temporarily pause active TorchDispatchModes ONLY when copying real non-Fake tensors."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    if tensor is None or isinstance(tensor, FakeTensor):
        yield False
        return
    disable_fn = getattr(torch.utils._python_dispatch, "_disable_current_modes", None)
    if disable_fn is None:
        yield True
        return
    with disable_fn():
        yield True


class FakeHCCLContext:
    """Reversible single-process torch.distributed interceptor with hccl_vm_ext collective planning."""

    def __init__(
        self,
        tape: Optional[EventTape] = None,
        world_size: int = 2,
        rank: int = 0,
        *,
        tp: int = 1,
        pp: int = 1,
        cp: int = 1,
        ep: int = 1,
        dp: Optional[int] = None,
        topology: Optional[Topology] = None,
        arch: str = "Ascend910B2",
        comm_stream: str = "comm",
    ) -> None:
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size!r}")
        if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank < world_size):
            raise ValueError(f"rank {rank!r} out of range for world_size={world_size}")

        self.tape: EventTape = tape if tape is not None else EventTape()
        self.world_size: int = world_size
        self.rank: int = rank
        self.arch: str = arch
        self.comm_stream: str = comm_stream
        self.topology: Topology = (
            topology if topology is not None else build_virtual_topology(world_size, arch=arch)
        )
        if self.topology.world_size != world_size:
            raise ValueError(
                f"topology.world_size ({self.topology.world_size}) != world_size ({world_size})"
            )

        self.groups: Dict[str, FakeProcessGroup] = {}
        self._ranks_to_group: Dict[Tuple[int, ...], FakeProcessGroup] = {}
        self._created_groups: List[FakeProcessGroup] = []
        self._seq_by_group: Dict[str, int] = {}
        self._plan_cache: Dict[Tuple[Any, ...], Tuple[float, int]] = {}
        self.launches: List[Launch] = []
        self._saved_patches: List[Tuple[Any, str, Any]] = []
        self._active: bool = False

        world_ranks = tuple(range(self.world_size))
        world_pg = FakeProcessGroup(
            name="world",
            ranks=world_ranks,
            global_rank=self.rank,
            axis="world",
            group_desc="world",
        )
        self.groups["world"] = world_pg
        self._ranks_to_group[world_ranks] = world_pg
        self.configure_mesh(tp=tp, pp=pp, cp=cp, ep=ep, dp=dp)

    def configure_mesh(
        self,
        *,
        tp: int = 1,
        pp: int = 1,
        cp: int = 1,
        ep: int = 1,
        dp: Optional[int] = None,
    ) -> Dict[str, FakeProcessGroup]:
        """Build TP, CP, DP, EP, and PP process groups for 2/4/8/64 or arbitrary topologies."""
        for name, val in (("tp", tp), ("pp", pp), ("cp", cp), ("ep", ep)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive int, got {val!r}")

        ws = self.world_size
        base_denom = tp * cp * pp
        if dp is None:
            if base_denom <= ws and ws % base_denom == 0:
                eff_dp = ws // base_denom
            else:
                eff_dp = 1
        else:
            if isinstance(dp, bool) or not isinstance(dp, int) or dp < 1:
                raise ValueError(f"dp must be a positive int, got {dp!r}")
            eff_dp = dp

        result: Dict[str, FakeProcessGroup] = {"world": self.groups["world"]}
        if tp * cp * eff_dp * pp == ws:
            # Row-major rank layout: (pp, dp, cp, tp) -> innermost contiguous TP.
            tp_idx = self.rank % tp
            cp_idx = (self.rank // tp) % cp
            dp_idx = (self.rank // (tp * cp)) % eff_dp
            pp_idx = self.rank // (tp * cp * eff_dp)

            def _make_rank(p_i: int, d_i: int, c_i: int, t_i: int) -> int:
                return ((p_i * eff_dp + d_i) * cp + c_i) * tp + t_i

            tp_ranks = tuple(_make_rank(pp_idx, dp_idx, cp_idx, t) for t in range(tp))
            cp_ranks = tuple(_make_rank(pp_idx, dp_idx, c, tp_idx) for c in range(cp))
            dp_ranks = tuple(_make_rank(pp_idx, d, cp_idx, tp_idx) for d in range(eff_dp))
            pp_ranks = tuple(_make_rank(p, dp_idx, cp_idx, tp_idx) for p in range(pp))

            result["tp"] = self.register_group("tp", tp_ranks, axis="tp")
            result["cp"] = self.register_group("cp", cp_ranks, axis="cp")
            result["dp"] = self.register_group("dp", dp_ranks, axis="dp")
            result["pp"] = self.register_group("pp", pp_ranks, axis="pp")

            # EP subdivides (cp * dp) at fixed (pp, tp), or (tp * cp * dp) when tp_extend_ep applies.
            cp_dp_linear = dp_idx * cp + cp_idx
            cp_dp_size = cp * eff_dp
            if ep <= cp_dp_size and cp_dp_size % ep == 0:
                ep_block = (cp_dp_linear // ep) * ep
                ep_ranks = tuple(
                    _make_rank(pp_idx, (ep_block + e) // cp, (ep_block + e) % cp, tp_idx)
                    for e in range(ep)
                )
                edp_offset = cp_dp_linear % ep
                edp_ranks = tuple(
                    _make_rank(
                        pp_idx,
                        (g * ep + edp_offset) // cp,
                        (g * ep + edp_offset) % cp,
                        tp_idx,
                    )
                    for g in range(cp_dp_size // ep)
                )
                result["ep"] = self.register_group("ep", ep_ranks, axis="ep")
                result["expert_dp"] = self.register_group("expert_dp", edp_ranks, axis="expert_dp")
            elif ep <= (tp * cp_dp_size) and (tp * cp_dp_size) % ep == 0:
                stage_base = pp_idx * (tp * cp_dp_size)
                local_in_stage = self.rank - stage_base
                ep_base = stage_base + (local_in_stage // ep) * ep
                ep_ranks = tuple(range(ep_base, ep_base + ep))
                result["ep"] = self.register_group("ep", ep_ranks, axis="ep")
            elif ep <= ws and ws % ep == 0:
                ep_base = (self.rank // ep) * ep
                result["ep"] = self.register_group("ep", tuple(range(ep_base, ep_base + ep)), axis="ep")
        else:
            for axis_name, size in (("tp", tp), ("cp", cp), ("ep", ep), ("pp", pp)):
                if 1 <= size <= ws and ws % size == 0:
                    base = (self.rank // size) * size
                    result[axis_name] = self.register_group(
                        axis_name, tuple(range(base, base + size)), axis=axis_name
                    )
        return result

    def register_group(
        self,
        name: str,
        ranks: Sequence[int],
        *,
        axis: Optional[str] = None,
    ) -> FakeProcessGroup:
        """Explicitly register a named subgroup on this virtual HCCL context."""
        ranks_tuple = tuple(int(r) for r in ranks)
        if not ranks_tuple or len(set(ranks_tuple)) != len(ranks_tuple):
            raise ValueError(f"group {name!r} requires non-empty distinct ranks, got {ranks_tuple}")
        if any(r < 0 or r >= self.world_size for r in ranks_tuple):
            raise ValueError(
                f"group {name!r} ranks {ranks_tuple} exceed world_size={self.world_size}"
            )
        norm_axis = axis if axis in _VALID_GROUP_AXES else (name if name in _VALID_GROUP_AXES else "world")
        pg = FakeProcessGroup(
            name=name,
            ranks=ranks_tuple,
            global_rank=self.rank,
            axis=norm_axis,
            group_desc=name,
        )
        self.groups[name] = pg
        # Keep the first primary semantic axis label when multiple axes share identical 1-rank sets.
        if ranks_tuple not in self._ranks_to_group or name in ("tp", "dp", "ep", "cp", "pp"):
            self._ranks_to_group[ranks_tuple] = pg
        return pg

    def get_group(self, name: str) -> FakeProcessGroup:
        """Retrieve a registered FakeProcessGroup by axis/group name."""
        if name not in self.groups:
            raise KeyError(f"unknown virtual HCCL group {name!r}")
        return self.groups[name]

    def __enter__(self) -> FakeHCCLContext:
        if self._active:
            return self
        import torch.distributed as dist

        targets: List[Any] = [dist]
        c10d = getattr(dist, "distributed_c10d", None)
        if c10d is not None and c10d is not dist:
            targets.append(c10d)

        replacements: Dict[str, Callable[..., Any]] = {
            "is_available": self._is_available,
            "is_initialized": self._is_initialized,
            "is_hccl_available": self._is_hccl_available,
            "init_process_group": self._init_process_group,
            "destroy_process_group": self._destroy_process_group,
            "get_backend": self._get_backend,
            "get_world_size": self._get_world_size,
            "get_rank": self._get_rank,
            "get_global_rank": self._get_global_rank,
            "get_group_rank": self._get_group_rank,
            "get_process_group_ranks": self._get_process_group_ranks,
            "new_group": self.new_group,
            "new_subgroups": self._new_subgroups,
            "new_subgroups_by_enumeration": self._new_subgroups_by_enumeration,
            "all_reduce": self.all_reduce,
            "reduce_scatter_tensor": self.reduce_scatter_tensor,
            "_reduce_scatter_base": self.reduce_scatter_tensor,
            "reduce_scatter": self.reduce_scatter,
            "all_gather_into_tensor": self.all_gather_into_tensor,
            "_all_gather_base": self.all_gather_into_tensor,
            "all_gather": self.all_gather,
            "all_to_all_single": self.all_to_all_single,
            "all_to_all": self.all_to_all,
            "broadcast": self.broadcast,
            "send": self.send,
            "isend": self.isend,
            "recv": self.recv,
            "irecv": self.irecv,
            "batch_isend_irecv": self.batch_isend_irecv,
            "barrier": self.barrier,
        }

        self._saved_patches.clear()
        for mod in targets:
            for attr, fn in replacements.items():
                if mod is dist or hasattr(mod, attr):
                    prev = getattr(mod, attr, _MISSING)
                    self._saved_patches.append((mod, attr, prev))
                    setattr(mod, attr, fn)

        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        for mod, attr, prev in reversed(self._saved_patches):
            if prev is _MISSING:
                if hasattr(mod, attr):
                    delattr(mod, attr)
            else:
                setattr(mod, attr, prev)
        self._saved_patches.clear()
        self._active = False
        self.tape.info["hccl"] = {
            "world_size": self.world_size,
            "rank": self.rank,
            "topology_id": self.topology.topology_id,
            "groups": {name: pg.ranks for name, pg in self.groups.items()},
            "launch_count": len(self.launches),
        }

    # ------------------------------------------------------------------
    # Patched torch.distributed metadata & group management APIs
    # ------------------------------------------------------------------
    def _is_available(self) -> bool:
        return True

    def _is_initialized(self) -> bool:
        return True

    def _is_hccl_available(self) -> bool:
        return True

    def _init_process_group(
        self,
        backend: str = "hccl",
        init_method: Any = None,
        timeout: Any = None,
        world_size: int = -1,
        rank: int = -1,
        store: Any = None,
        group_name: str = "",
        pg_options: Any = None,
        device_id: Any = None,
    ) -> None:
        del backend, init_method, timeout, store, group_name, pg_options, device_id
        if world_size > 0 and world_size != self.world_size:
            self.world_size = int(world_size)
            self.topology = build_virtual_topology(self.world_size, arch=self.arch)
            world_ranks = tuple(range(self.world_size))
            self.register_group("world", world_ranks, axis="world")
        if rank >= 0:
            if rank >= self.world_size:
                raise ValueError(f"rank {rank} >= world_size {self.world_size}")
            self.rank = int(rank)

    def _destroy_process_group(self, group: Any = None) -> None:
        if group is not None and isinstance(group, FakeProcessGroup) and group.name != "world":
            self.groups.pop(group.name, None)

    def _get_backend(self, group: Any = None) -> str:
        del group
        return "hccl"

    def _resolve_group(self, group: Any, inferred_size: Optional[int] = None) -> FakeProcessGroup:
        if group is None:
            return self.groups["world"]
        if isinstance(group, FakeProcessGroup):
            return group
        import torch.distributed as dist

        gm = getattr(dist, "GroupMember", None)
        if gm is not None:
            if group is getattr(gm, "WORLD", None):
                return self.groups["world"]
            if group is getattr(gm, "NON_GROUP_MEMBER", None):
                raise ValueError("cannot execute collective on GroupMember.NON_GROUP_MEMBER")
        if isinstance(group, str):
            if group in self.groups and (
                inferred_size is None or len(self.groups[group].ranks) == inferred_size
            ):
                return self.groups[group]
            size = inferred_size if (inferred_size is not None and 1 <= inferred_size <= self.world_size) else self.world_size
            if self.world_size % size == 0:
                base = (self.rank // size) * size
                ranks = tuple(range(base, base + size))
            else:
                ranks = tuple(range(min(size, self.world_size)))
            return self.register_group(group, ranks)
        if isinstance(group, (tuple, list)) and all(isinstance(r, int) for r in group):
            ranks_t = tuple(int(r) for r in group)
            if ranks_t in self._ranks_to_group:
                return self._ranks_to_group[ranks_t]
            return self.new_group(ranks=ranks_t)
        return self.groups["world"]

    def _get_world_size(self, group: Any = None) -> int:
        return len(self._resolve_group(group).ranks)

    def _get_rank(self, group: Any = None) -> int:
        if group is None:
            return self.rank
        import torch.distributed as dist

        gm = getattr(dist, "GroupMember", None)
        if gm is not None and group is getattr(gm, "NON_GROUP_MEMBER", None):
            return -1
        pg = self._resolve_group(group)
        try:
            return pg.ranks.index(self.rank)
        except ValueError:
            return -1

    def _get_global_rank(self, group: Any, group_rank: int) -> int:
        pg = self._resolve_group(group)
        if not (0 <= group_rank < len(pg.ranks)):
            raise ValueError(f"group_rank {group_rank} out of bounds for group {pg.name}")
        return pg.ranks[group_rank]

    def _get_group_rank(self, group: Any, global_rank: int) -> int:
        pg = self._resolve_group(group)
        try:
            return pg.ranks.index(global_rank)
        except ValueError as exc:
            raise ValueError(f"global_rank {global_rank} is not in group {pg.name}") from exc

    def _get_process_group_ranks(self, group: Any = None) -> List[int]:
        return list(self._resolve_group(group).ranks)

    def new_group(
        self,
        ranks: Optional[Iterable[int]] = None,
        timeout: Any = None,
        backend: Any = None,
        pg_options: Any = None,
        use_local_synchronization: bool = False,
        group_desc: Optional[str] = None,
    ) -> FakeProcessGroup:
        del timeout, backend, pg_options, use_local_synchronization
        ranks_tuple = (
            tuple(range(self.world_size))
            if ranks is None
            else tuple(int(r) for r in ranks)
        )
        if not ranks_tuple or len(set(ranks_tuple)) != len(ranks_tuple):
            raise ValueError(f"new_group requires non-empty distinct ranks, got {ranks_tuple}")
        if any(r < 0 or r >= self.world_size for r in ranks_tuple):
            raise ValueError(f"new_group ranks {ranks_tuple} out of range 0..{self.world_size - 1}")

        if group_desc:
            name = str(group_desc)
        elif ranks_tuple in self._ranks_to_group:
            existing = self._ranks_to_group[ranks_tuple]
            self._created_groups.append(existing)
            return existing
        else:
            name = f"group_{len(self._created_groups)}"

        axis = name if name in _VALID_GROUP_AXES else "world"
        pg = FakeProcessGroup(
            name=name,
            ranks=ranks_tuple,
            global_rank=self.rank,
            axis=axis,
            group_desc=group_desc or name,
        )
        self.groups[name] = pg
        self._ranks_to_group.setdefault(ranks_tuple, pg)
        self._created_groups.append(pg)
        return pg

    def _new_subgroups_by_enumeration(
        self,
        ranks_per_subgroup_list: Sequence[Sequence[int]],
        timeout: Any = None,
        backend: Any = None,
        pg_options: Any = None,
    ) -> Tuple[Any, List[FakeProcessGroup]]:
        my_group: Any = None
        all_groups: List[FakeProcessGroup] = []
        for subgroup_ranks in ranks_per_subgroup_list:
            pg = self.new_group(
                ranks=subgroup_ranks, timeout=timeout, backend=backend, pg_options=pg_options
            )
            all_groups.append(pg)
            if self.rank in pg.ranks:
                my_group = pg
        return my_group, all_groups

    def _new_subgroups(
        self,
        group_size: int,
        timeout: Any = None,
        backend: Any = None,
        pg_options: Any = None,
    ) -> Tuple[Any, List[FakeProcessGroup]]:
        if group_size <= 0 or self.world_size % group_size != 0:
            raise ValueError(f"world_size {self.world_size} not divisible by {group_size}")
        partitions = [
            list(range(base, base + group_size))
            for base in range(0, self.world_size, group_size)
        ]
        return self._new_subgroups_by_enumeration(
            partitions, timeout=timeout, backend=backend, pg_options=pg_options
        )

    # ------------------------------------------------------------------
    # hccl_vm_ext collective planning, duration estimation & checking
    # ------------------------------------------------------------------
    @staticmethod
    def _tensor_nbytes(tensor: Any) -> int:
        if tensor is None:
            return 0
        return int(tensor.numel()) * int(tensor.element_size())

    @staticmethod
    def _tensor_hccl_dtype(tensor: Any) -> str:
        if tensor is None:
            return "bf16"
        return _DTYPE_STR_TO_HCCL.get(str(tensor.dtype), "bf16")

    @staticmethod
    def _reduce_str(op: Any) -> str:
        if op is None:
            return "sum"
        op_str = str(op).lower()
        if "max" in op_str:
            return "max"
        return "sum"

    def _select_algorithm(self, kind: str, group_size: int, nbytes: int) -> str:
        if kind in ("p2p", "alltoallv"):
            return "direct"
        if group_size > 8 and len(self.topology.planes) > 1 and kind in (
            "allreduce",
            "allgather",
            "reduce_scatter",
        ):
            return "hierarchical"
        if nbytes < 262_144 and (group_size & (group_size - 1)) == 0:
            return "hd"
        return "ring"

    def _allowed_netlayers(self, ranks: Tuple[int, ...]) -> Tuple[int, ...]:
        if len(self.topology.planes) == 1:
            return (self.topology.planes[0].netlayer,)
        p0 = self.topology.planes[0]
        blocks = {r // p0.group_size for r in ranks}
        if len(blocks) == 1:
            return (p0.netlayer,)
        return tuple(pl.netlayer for pl in self.topology.planes)

    def _plan_duration_ms(
        self,
        *,
        kind: str,
        group_name: str,
        axis: str,
        ranks: Tuple[int, ...],
        op_bytes: int,
        dtype: str,
        reduce_kind: str,
        matrix: Tuple[Tuple[int, ...], ...] = (),
        algorithm_override: Optional[str] = None,
    ) -> float:
        p = len(ranks)
        if p <= 1 or op_bytes <= 0:
            return 0.0
        algo = algorithm_override or self._select_algorithm(kind, p, op_bytes)
        cache_key = (kind, ranks, op_bytes, dtype, reduce_kind, algo, matrix)
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached[0]

        netlayers = self._allowed_netlayers(ranks)
        eff_axis = "p2p" if kind == "p2p" else (axis if axis in _VALID_GROUP_AXES else "world")
        grp_ir = Group(id=group_name, axis=eff_axis, ranks=ranks)  # type: ignore[arg-type]
        eff_reduce = reduce_kind if kind in ("allreduce", "reduce_scatter") else "none"
        op_ir = Op(
            id=f"vr_comm_{len(self._plan_cache) + 1}",
            group=group_name,
            kind=kind,  # type: ignore[arg-type]
            dtype=dtype,  # type: ignore[arg-type]
            reduce=eff_reduce,  # type: ignore[arg-type]
            bytes=op_bytes,
            matrix=matrix,
            algorithm=algo,  # type: ignore[arg-type]
            engine="AIV",
            netlayers=netlayers,
            chunks=1,
        )
        transfers = plan_collective(op_ir, grp_ir, self.topology)
        dur_ms = transfers_duration_ms(transfers)
        self._plan_cache[cache_key] = (dur_ms, len(transfers))
        return dur_ms

    def fused_collective_ms(self, name, ranks, nbytes, dtype):
        """Price the internal TP transfer with the same planner as an unfused launch."""
        kind = {"all_gather_into_tensor":"allgather","reduce_scatter_tensor":"reduce_scatter",
                "all_reduce":"allreduce"}[name]
        return self._plan_duration_ms(kind=kind, group_name="tp", axis="tp", ranks=ranks,
                                      op_bytes=nbytes//len(ranks) if kind=="allgather" else nbytes,
                                      dtype=dtype, reduce_kind="none" if kind=="allgather" else "sum")

    def _emit_comm(
        self,
        *,
        t0: int,
        name: str,
        pg: FakeProcessGroup,
        ranks: Tuple[int, ...],
        event_nbytes: int,
        duration_ms: float,
        async_op: bool,
        hccl_kind: str,
        dtype: str,
        reduce_kind: str,
        launch_bytes: int,
        outputs: Sequence[Any] = (),
        send_matrix_row: Optional[Tuple[int, ...]] = None,
        recv_matrix_col: Optional[Tuple[int, ...]] = None,
    ) -> Optional[FakeWork]:
        if self.rank not in ranks:
            raise ValueError(
                f"rank {self.rank} attempted to launch {name} on non-member group {pg.name} {ranks}"
            )

        caller_stream = self.tape.stream
        target_comm_stream = self.comm_stream if caller_stream == "compute" else caller_stream

        deps_list: List[int] = []
        prev_caller = self.tape.last.get(caller_stream)
        if prev_caller is not None:
            deps_list.append(prev_caller)
        prev_comm = self.tape.last.get(target_comm_stream)
        if prev_comm is not None and prev_comm != prev_caller:
            deps_list.append(prev_comm)
        deps = tuple(sorted(set(deps_list)))

        seq = self._seq_by_group.get(pg.name, 0)
        self._seq_by_group[pg.name] = seq + 1
        self.launches.append(
            Launch(
                op_id=f"{name}_{len(self.launches) + 1}",
                node_id=f"step{self.tape.step}_{self.tape.phase}",
                group_id=pg.name,
                group_ranks=ranks,
                rank=self.rank,
                seq=seq,
                kind=hccl_kind,
                dtype=dtype,
                reduce=reduce_kind if hccl_kind in ("allreduce", "reduce_scatter") else "none",
                bytes=launch_bytes,
                stream=target_comm_stream,
                send_matrix_row=send_matrix_row,
                recv_matrix_col=recv_matrix_col,
            )
        )

        t1 = self.tape.now()
        comm_ev = self.tape.emit(
            VirtualCommEvent,
            name=name,
            group=pg.name,
            ranks=ranks,
            nbytes=event_nbytes,
            async_op=bool(async_op),
            duration_ms=duration_ms,
            stream=target_comm_stream,
            host_ns=t0,
            host_duration_ns=max(1, t1 - t0),
            deps=deps,
        )
        assert isinstance(comm_ev, VirtualCommEvent)

        work = FakeWork(self.tape, comm_ev, outputs=outputs)
        if async_op:
            return work
        if caller_stream != target_comm_stream:
            work.wait()
        return None

    def validate_collectives(self) -> List[Issue]:
        """Validate recorded single-rank launches symmetrically across peer ranks via hccl_vm_ext."""
        if not self.launches:
            return []
        expanded: List[Launch] = []
        for item in self.launches:
            if item.rank not in item.group_ranks:
                expanded.append(item)
                continue
            for peer_rank in item.group_ranks:
                if peer_rank == item.rank:
                    expanded.append(item)
                else:
                    peer_send = item.send_matrix_row
                    peer_recv = item.recv_matrix_col
                    if item.kind == "p2p":
                        if item.send_matrix_row is not None:
                            b_val = max(item.send_matrix_row)
                            peer_send = None
                            peer_recv = (b_val, 0) if item.group_ranks[0] == item.rank else (0, b_val)
                        elif item.recv_matrix_col is not None:
                            b_val = max(item.recv_matrix_col)
                            peer_send = (0, b_val) if item.group_ranks[1] == item.rank else (b_val, 0)
                            peer_recv = None
                    expanded.append(
                        Launch(
                            op_id=item.op_id,
                            node_id=item.node_id,
                            group_id=item.group_id,
                            group_ranks=item.group_ranks,
                            rank=peer_rank,
                            seq=item.seq,
                            kind=item.kind,
                            dtype=item.dtype,
                            reduce=item.reduce,
                            bytes=item.bytes,
                            stream=item.stream,
                            send_matrix_row=peer_send,
                            recv_matrix_col=peer_recv,
                            route_capacity_bytes=item.route_capacity_bytes,
                            alignment_bytes=item.alignment_bytes,
                        )
                    )
        return check_collectives(expanded)

    # ------------------------------------------------------------------
    # Intercepted collective & point-to-point operations
    # ------------------------------------------------------------------
    def all_reduce(
        self,
        tensor: Any,
        op: Any = None,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        pg = self._resolve_group(group)
        nbytes = self._tensor_nbytes(tensor)
        dtype = self._tensor_hccl_dtype(tensor)
        red = self._reduce_str(op)
        dur_ms = self._plan_duration_ms(
            kind="allreduce",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=nbytes,
            dtype=dtype,
            reduce_kind=red,
        )
        return self._emit_comm(
            t0=t0,
            name="all_reduce",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=nbytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="allreduce",
            dtype=dtype,
            reduce_kind=red,
            launch_bytes=nbytes,
            outputs=(tensor,),
        )

    def reduce_scatter_tensor(
        self,
        output: Any,
        input: Any,
        op: Any = None,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        in_numel = int(input.numel()) if input is not None else 0
        out_numel = int(output.numel()) if output is not None else 0
        inferred = (in_numel // out_numel) if (out_numel > 0 and in_numel >= out_numel) else None
        pg = self._resolve_group(group, inferred_size=inferred)
        p = len(pg.ranks)

        with _without_dispatch_modes_for_real_tensor(output) as is_real:
            if is_real and p > 0 and out_numel > 0 and in_numel == p * out_numel:
                local_r = pg.rank()
                shard_idx = local_r if 0 <= local_r < p else 0
                output.reshape(-1).copy_(input.reshape(p, out_numel)[shard_idx])
            elif is_real and out_numel > 0 and in_numel == out_numel:
                output.reshape(-1).copy_(input.reshape(-1))

        in_bytes = self._tensor_nbytes(input)
        dtype = self._tensor_hccl_dtype(input)
        red = self._reduce_str(op)
        dur_ms = self._plan_duration_ms(
            kind="reduce_scatter",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=in_bytes,
            dtype=dtype,
            reduce_kind=red,
        )
        return self._emit_comm(
            t0=t0,
            name="reduce_scatter_tensor",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=in_bytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="reduce_scatter",
            dtype=dtype,
            reduce_kind=red,
            launch_bytes=in_bytes,
            outputs=(output,),
        )

    def reduce_scatter(
        self,
        output: Any,
        input_list: Sequence[Any],
        op: Any = None,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        pg = self._resolve_group(group, inferred_size=len(input_list) if input_list else None)
        local_r = max(0, pg.rank())
        if input_list and local_r < len(input_list):
            with _without_dispatch_modes_for_real_tensor(output) as is_real:
                if is_real and int(output.numel()) == int(input_list[local_r].numel()):
                    output.reshape(-1).copy_(input_list[local_r].reshape(-1))
        in_bytes = sum(self._tensor_nbytes(t) for t in input_list)
        dtype = self._tensor_hccl_dtype(output)
        red = self._reduce_str(op)
        dur_ms = self._plan_duration_ms(
            kind="reduce_scatter",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=in_bytes,
            dtype=dtype,
            reduce_kind=red,
        )
        return self._emit_comm(
            t0=t0,
            name="reduce_scatter_tensor",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=in_bytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="reduce_scatter",
            dtype=dtype,
            reduce_kind=red,
            launch_bytes=in_bytes,
            outputs=(output,),
        )

    def all_gather_into_tensor(
        self,
        output_tensor: Any,
        input_tensor: Any,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        in_numel = int(input_tensor.numel()) if input_tensor is not None else 0
        out_numel = int(output_tensor.numel()) if output_tensor is not None else 0
        inferred = (out_numel // in_numel) if (in_numel > 0 and out_numel >= in_numel) else None
        pg = self._resolve_group(group, inferred_size=inferred)
        p = len(pg.ranks)

        with _without_dispatch_modes_for_real_tensor(output_tensor) as is_real:
            if is_real and p > 0 and in_numel > 0 and out_numel == p * in_numel:
                src_flat = input_tensor.reshape(1, in_numel).expand(p, in_numel)
                output_tensor.reshape(p, in_numel).copy_(src_flat)
            elif is_real and out_numel > 0 and out_numel == in_numel:
                output_tensor.reshape(-1).copy_(input_tensor.reshape(-1))

        shard_bytes = self._tensor_nbytes(input_tensor)
        out_bytes = self._tensor_nbytes(output_tensor)
        dtype = self._tensor_hccl_dtype(input_tensor)
        # Note: hccl_vm_ext Op(kind='allgather').bytes is per-rank shard_bytes;
        # VirtualCommEvent.nbytes is full gathered buffer bytes (out_bytes).
        dur_ms = self._plan_duration_ms(
            kind="allgather",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=shard_bytes,
            dtype=dtype,
            reduce_kind="none",
        )
        return self._emit_comm(
            t0=t0,
            name="all_gather_into_tensor",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=max(out_bytes, shard_bytes * max(1, p)),
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="allgather",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=shard_bytes,
            outputs=(output_tensor,),
        )

    def all_gather(
        self,
        tensor_list: Sequence[Any],
        tensor: Any,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        pg = self._resolve_group(group, inferred_size=len(tensor_list) if tensor_list else None)
        for dst_t in tensor_list:
            with _without_dispatch_modes_for_real_tensor(dst_t) as is_real:
                if is_real and int(dst_t.numel()) == int(tensor.numel()):
                    dst_t.reshape(-1).copy_(tensor.reshape(-1))
        shard_bytes = self._tensor_nbytes(tensor)
        out_bytes = sum(self._tensor_nbytes(t) for t in tensor_list) or (
            shard_bytes * max(1, len(pg.ranks))
        )
        dtype = self._tensor_hccl_dtype(tensor)
        dur_ms = self._plan_duration_ms(
            kind="allgather",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=shard_bytes,
            dtype=dtype,
            reduce_kind="none",
        )
        return self._emit_comm(
            t0=t0,
            name="all_gather_into_tensor",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=out_bytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="allgather",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=shard_bytes,
            outputs=tuple(tensor_list),
        )

    def all_to_all_single(
        self,
        output: Any,
        input: Any,
        output_split_sizes: Optional[Sequence[int]] = None,
        input_split_sizes: Optional[Sequence[int]] = None,
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        inferred = None
        if input_split_sizes is not None:
            inferred = len(input_split_sizes)
        elif output_split_sizes is not None:
            inferred = len(output_split_sizes)
        pg = self._resolve_group(group, inferred_size=inferred)
        p = len(pg.ranks)

        with _without_dispatch_modes_for_real_tensor(output) as is_real:
            if is_real and output is not None and input is not None:
                out_n = int(output.numel())
                in_n = int(input.numel())
                if out_n == in_n and out_n > 0:
                    output.reshape(-1).copy_(input.reshape(-1))
                elif out_n > 0:
                    copy_n = min(out_n, in_n)
                    if copy_n > 0:
                        output.reshape(-1)[:copy_n].copy_(input.reshape(-1)[:copy_n])
                    if out_n > copy_n:
                        output.reshape(-1)[copy_n:].zero_()

        in_bytes = self._tensor_nbytes(input)
        out_bytes = self._tensor_nbytes(output)
        eff_bytes = max(in_bytes, out_bytes)
        dtype = self._tensor_hccl_dtype(input if input is not None else output)

        hccl_kind = "alltoall"
        matrix: Tuple[Tuple[int, ...], ...] = ()
        send_row: Optional[Tuple[int, ...]] = None
        launch_bytes = eff_bytes

        if (input_split_sizes is not None or output_split_sizes is not None) and p > 0:
            elem_bytes = int(input.element_size()) if input is not None else 2
            lead_tail = (
                int(input.numel()) // max(1, int(input.shape[0]))
                if (input is not None and input.dim() >= 1 and int(input.shape[0]) > 0)
                else 1
            )
            if input_split_sizes is not None and len(input_split_sizes) == p:
                row0 = tuple(int(s) * lead_tail * elem_bytes for s in input_split_sizes)
                # Synthesize symmetric circulant p x p byte matrix from rank's split vector.
                matrix = tuple(tuple(row0[(j - i) % p] for j in range(p)) for i in range(p))
                total_mat = sum(sum(r) for r in matrix)
                if total_mat > 0:
                    hccl_kind = "alltoallv"
                    send_row = row0
                    launch_bytes = total_mat

        dur_ms = self._plan_duration_ms(
            kind=hccl_kind,
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=launch_bytes,
            dtype=dtype,
            reduce_kind="none",
            matrix=matrix,
        )
        return self._emit_comm(
            t0=t0,
            name="all_to_all_single",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=eff_bytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="alltoall" if send_row is None else "alltoall",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=eff_bytes,
            outputs=(output,),
        )

    def all_to_all(
        self,
        output_tensor_list: Sequence[Any],
        input_tensor_list: Sequence[Any],
        group: Any = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        pg = self._resolve_group(
            group, inferred_size=len(input_tensor_list) if input_tensor_list else None
        )
        for out_t, in_t in zip(output_tensor_list, input_tensor_list):
            with _without_dispatch_modes_for_real_tensor(out_t) as is_real:
                if is_real and int(out_t.numel()) == int(in_t.numel()):
                    out_t.reshape(-1).copy_(in_t.reshape(-1))
        in_bytes = sum(self._tensor_nbytes(t) for t in input_tensor_list)
        out_bytes = sum(self._tensor_nbytes(t) for t in output_tensor_list)
        eff_bytes = max(in_bytes, out_bytes)
        dtype = self._tensor_hccl_dtype(input_tensor_list[0] if input_tensor_list else None)
        dur_ms = self._plan_duration_ms(
            kind="alltoall",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=eff_bytes,
            dtype=dtype,
            reduce_kind="none",
        )
        return self._emit_comm(
            t0=t0,
            name="all_to_all_single",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=eff_bytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="alltoall",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=eff_bytes,
            outputs=tuple(output_tensor_list),
        )

    def broadcast(
        self,
        tensor: Any,
        src: Optional[int] = 0,
        group: Any = None,
        async_op: bool = False,
        group_src: Optional[int] = None,
    ) -> Optional[FakeWork]:
        t0 = self.tape.now()
        pg = self._resolve_group(group)
        if group_src is not None:
            if not (0 <= group_src < len(pg.ranks)):
                raise ValueError(f"group_src {group_src} out of range for group {pg.name}")
            global_src = pg.ranks[group_src]
        else:
            global_src = 0 if src is None else int(src)
        if global_src not in pg.ranks:
            raise ValueError(f"broadcast src {global_src} is not a member of group {pg.name}")

        nbytes = self._tensor_nbytes(tensor)
        dtype = self._tensor_hccl_dtype(tensor)
        p = len(pg.ranks)
        if p == 2:
            dur_ms = self._plan_duration_ms(
                kind="p2p",
                group_name=pg.name,
                axis="p2p",
                ranks=pg.ranks,
                op_bytes=nbytes,
                dtype=dtype,
                reduce_kind="none",
            )
        else:
            shard_equiv = max(1, (nbytes + max(1, p) - 1) // max(1, p)) if nbytes > 0 else 0
            dur_ms = self._plan_duration_ms(
                kind="allgather",
                group_name=pg.name,
                axis=pg.axis,
                ranks=pg.ranks,
                op_bytes=shard_equiv,
                dtype=dtype,
                reduce_kind="none",
                algorithm_override="hd",
            )
        return self._emit_comm(
            t0=t0,
            name="broadcast",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=nbytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="allgather" if p != 2 else "p2p",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=nbytes,
            outputs=(tensor,),
        )

    def _resolve_peer(
        self,
        peer: Optional[int],
        group_peer: Optional[int],
        pg: FakeProcessGroup,
    ) -> int:
        if group_peer is not None:
            if not (0 <= group_peer < len(pg.ranks)):
                raise ValueError(f"group peer {group_peer} out of range for group {pg.name}")
            global_peer = pg.ranks[group_peer]
        elif peer is not None:
            global_peer = int(peer)
        else:
            raise ValueError("peer rank must be specified for P2P send/recv")
        if not (0 <= global_peer < self.world_size):
            raise ValueError(f"peer rank {global_peer} out of range 0..{self.world_size - 1}")
        if global_peer not in pg.ranks:
            raise ValueError(f"peer rank {global_peer} is not in group {pg.name}")
        if global_peer == self.rank:
            raise ValueError(f"self-P2P on rank {self.rank} is invalid")
        return global_peer

    def send(
        self,
        tensor: Any,
        dst: Optional[int] = None,
        group: Any = None,
        tag: int = 0,
        group_dst: Optional[int] = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        del tag
        t0 = self.tape.now()
        pg = self._resolve_group(group)
        global_dst = self._resolve_peer(dst, group_dst, pg)
        pair_ranks = (self.rank, global_dst)
        p2p_pg = FakeProcessGroup(
            name=f"{pg.name}:p2p:{self.rank}->{global_dst}",
            ranks=pair_ranks,
            global_rank=self.rank,
            axis="p2p",
        )
        nbytes = self._tensor_nbytes(tensor)
        dtype = self._tensor_hccl_dtype(tensor)
        dur_ms = self._plan_duration_ms(
            kind="p2p",
            group_name=p2p_pg.name,
            axis="p2p",
            ranks=pair_ranks,
            op_bytes=nbytes,
            dtype=dtype,
            reduce_kind="none",
        )
        return self._emit_comm(
            t0=t0,
            name="send",
            pg=p2p_pg,
            ranks=pair_ranks,
            event_nbytes=nbytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="p2p",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=nbytes,
            outputs=(tensor,),
            send_matrix_row=(0, nbytes),
        )

    def isend(
        self,
        tensor: Any,
        dst: Optional[int] = None,
        group: Any = None,
        tag: int = 0,
        group_dst: Optional[int] = None,
    ) -> FakeWork:
        work = self.send(
            tensor, dst=dst, group=group, tag=tag, group_dst=group_dst, async_op=True
        )
        assert work is not None
        return work

    def recv(
        self,
        tensor: Any,
        src: Optional[int] = None,
        group: Any = None,
        tag: int = 0,
        group_src: Optional[int] = None,
        async_op: bool = False,
    ) -> Optional[FakeWork]:
        del tag
        t0 = self.tape.now()
        pg = self._resolve_group(group)
        global_src = self._resolve_peer(src, group_src, pg)
        pair_ranks = (global_src, self.rank)
        p2p_pg = FakeProcessGroup(
            name=f"{pg.name}:p2p:{global_src}->{self.rank}",
            ranks=pair_ranks,
            global_rank=self.rank,
            axis="p2p",
        )
        nbytes = self._tensor_nbytes(tensor)
        dtype = self._tensor_hccl_dtype(tensor)
        dur_ms = self._plan_duration_ms(
            kind="p2p",
            group_name=p2p_pg.name,
            axis="p2p",
            ranks=pair_ranks,
            op_bytes=nbytes,
            dtype=dtype,
            reduce_kind="none",
        )
        return self._emit_comm(
            t0=t0,
            name="recv",
            pg=p2p_pg,
            ranks=pair_ranks,
            event_nbytes=nbytes,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="p2p",
            dtype=dtype,
            reduce_kind="none",
            launch_bytes=nbytes,
            outputs=(tensor,),
            recv_matrix_col=(nbytes, 0),
        )

    def irecv(
        self,
        tensor: Any,
        src: Optional[int] = None,
        group: Any = None,
        tag: int = 0,
        group_src: Optional[int] = None,
    ) -> FakeWork:
        work = self.recv(
            tensor, src=src, group=group, tag=tag, group_src=group_src, async_op=True
        )
        assert work is not None
        return work

    def batch_isend_irecv(self, p2p_op_list: Sequence[Any]) -> List[FakeWork]:
        works: List[FakeWork] = []
        for p2p_op in p2p_op_list:
            fn = getattr(p2p_op, "op", None)
            tensor = getattr(p2p_op, "tensor", None)
            peer = getattr(p2p_op, "peer", None)
            group = getattr(p2p_op, "group", None)
            tag = getattr(p2p_op, "tag", 0)
            group_peer = getattr(p2p_op, "group_peer", None)
            fn_name = getattr(fn, "__name__", str(fn))
            if "recv" in fn_name:
                works.append(
                    self.irecv(tensor, src=peer, group=group, tag=tag, group_src=group_peer)
                )
            else:
                works.append(
                    self.isend(tensor, dst=peer, group=group, tag=tag, group_dst=group_peer)
                )
        return works

    def barrier(
        self,
        group: Any = None,
        async_op: bool = False,
        device_ids: Any = None,
    ) -> Optional[FakeWork]:
        del device_ids
        t0 = self.tape.now()
        pg = self._resolve_group(group)
        dur_ms = self._plan_duration_ms(
            kind="allreduce",
            group_name=pg.name,
            axis=pg.axis,
            ranks=pg.ranks,
            op_bytes=4 if len(pg.ranks) > 1 else 0,
            dtype="int32",
            reduce_kind="sum",
        )
        return self._emit_comm(
            t0=t0,
            name="barrier",
            pg=pg,
            ranks=pg.ranks,
            event_nbytes=0,
            duration_ms=dur_ms,
            async_op=async_op,
            hccl_kind="allreduce",
            dtype="int32",
            reduce_kind="sum",
            launch_bytes=0,
        )
