"""Multi-stream virtual Ascend profiler with host/device timeline replay and Chrome Trace export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from autotango import sanitize_text

from .allocator_replay import NPUCachingAllocatorReplay
from .contracts import (
    BottleneckAttribution,
    Event,
    EventTape,
    HardwareOpLUT,
    MemoryReport,
    VirtualAllocEvent,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualProfileReport,
    VirtualSyncEvent,
)
from .op_lut import HardwareOpLUT as _resolve_default_lut

Interval = Tuple[float, float]

_METADATA_VIEW_OPS = frozenset(
    {
        "view",
        "reshape",
        "_unsafe_view",
        "transpose",
        "t",
        "permute",
        "slice",
        "select",
        "narrow",
        "expand",
        "unsqueeze",
        "squeeze",
        "as_strided",
        "alias",
        "detach",
        "split",
        "chunk",
        "unbind",
    }
)


def _is_view_metadata_op(ev: VirtualOpEvent) -> bool:
    if ev.flops > 0:
        return False
    stem = ev.name.split("::")[-1].split(".")[0].lower()
    return stem in _METADATA_VIEW_OPS


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Return sorted disjoint union of half-open intervals [start, end) with end > start."""
    cleaned = sorted((float(a), float(b)) for a, b in intervals if b > a + 1e-12)
    if not cleaned:
        return []
    merged: List[Interval] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1e-12:
            if end > prev_e:
                merged[-1] = (prev_s, end)
        else:
            merged.append((start, end))
    return merged


def clip_intervals(intervals: Iterable[Interval], low: float, high: float) -> List[Interval]:
    """Clip intervals to [low, high] and return their merged union."""
    if high <= low + 1e-12:
        return []
    out: List[Interval] = []
    for a, b in intervals:
        ca = low if a < low else a
        cb = high if b > high else b
        if cb > ca + 1e-12:
            out.append((ca, cb))
    return merge_intervals(out)


def intersect_intervals(lhs: Sequence[Interval], rhs: Sequence[Interval]) -> List[Interval]:
    """Compute exact intersection of two sorted disjoint interval lists in O(|lhs| + |rhs|)."""
    i = 0
    j = 0
    out: List[Interval] = []
    while i < len(lhs) and j < len(rhs):
        a0, a1 = lhs[i]
        b0, b1 = rhs[j]
        start = a0 if a0 > b0 else b0
        end = a1 if a1 < b1 else b1
        if end > start + 1e-12:
            out.append((start, end))
        if a1 < b1:
            i += 1
        else:
            j += 1
    return out


def subtract_intervals(base: Sequence[Interval], mask: Sequence[Interval]) -> List[Interval]:
    """Compute exact set difference base \\ mask for sorted disjoint interval lists."""
    if not base:
        return []
    if not mask:
        return list(base)
    out: List[Interval] = []
    j = 0
    m_len = len(mask)
    for b_start, b_end in base:
        cur = b_start
        while j < m_len and mask[j][1] <= cur + 1e-12:
            j += 1
        k = j
        while k < m_len and mask[k][0] < b_end - 1e-12:
            m_start, m_end = mask[k]
            if m_start > cur + 1e-12:
                out.append((cur, min(b_end, m_start)))
            if m_end > cur:
                cur = m_end
            if cur >= b_end - 1e-12:
                break
            k += 1
        if cur < b_end - 1e-12:
            out.append((cur, b_end))
    return out


def intervals_length(intervals: Sequence[Interval]) -> float:
    return sum(b - a for a, b in intervals if b > a)


@dataclass(frozen=True)
class _ScheduledSlice:
    event: Event
    kind: str  # "op" | "comm" | "sync"
    stream: str
    host_start_ms: float
    host_end_ms: float
    dev_start_ms: float
    dev_end_ms: float
    host_gated_interval: Optional[Interval]
    host_blocking: bool


class VirtualAscendProfiler:
    """Replays an EventTape across host dispatch + multi-stream compute/comm NPU lanes."""

    def __init__(
        self,
        lut: Optional[HardwareOpLUT] = None,
        capacity_bytes: int = 64 << 30,
        *,
        top_k: int = 10,
    ) -> None:
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be a positive integer, got {capacity_bytes!r}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        self.lut: HardwareOpLUT = lut if lut is not None else _resolve_default_lut()
        self.capacity_bytes: int = capacity_bytes
        self.top_k: int = top_k
        self._allocator = NPUCachingAllocatorReplay(capacity_bytes=capacity_bytes)

    def _modeled_host_launch_ms(
        self,
        ev: Event,
        raw_gap_ns: int,
        graph_scale: float,
    ) -> Tuple[float, float]:
        """Project true host dispatch observations into realistic ACL enqueue times.

        Avoids charging Python FakeTensor dispatch or lazy JIT/import latency as device stalls
        while preserving monotonic host dispatch variations and tiny-kernel launch bottlenecks.
        """
        raw_gap_ms = max(0.0, float(raw_gap_ns) / 1_000_000.0)
        inter_gap_ms = min(0.0010, raw_gap_ms * 0.004) * graph_scale
        raw_dur_ms = max(0.0, float(ev.host_duration_ns) / 1_000_000.0)

        if isinstance(ev, VirtualOpEvent):
            if _is_view_metadata_op(ev):
                return 0.0, 0.00015 * graph_scale
            base = 0.0035 * graph_scale
            jitter = min(0.0045, raw_dur_ms * 0.015) * graph_scale
            return inter_gap_ms, base + jitter
        if isinstance(ev, VirtualCommEvent):
            base = 0.0050 * graph_scale
            jitter = min(0.0050, raw_dur_ms * 0.015) * graph_scale
            return inter_gap_ms, base + jitter
        # VirtualSyncEvent
        base = 0.0015 * graph_scale
        jitter = min(0.0020, raw_dur_ms * 0.010) * graph_scale
        return inter_gap_ms, base + jitter

    def profile(
        self,
        tape: EventTape,
        export_trace: Optional[Union[str, PathLike[str], Any]] = None,
    ) -> VirtualProfileReport:
        """Replay EventTape, compute multi-step union timings & memory report, and export trace."""
        memory_report: MemoryReport = self._allocator.replay(tape.events)

        non_alloc_events = [ev for ev in tape.events if not isinstance(ev, VirtualAllocEvent)]
        positive_steps = sorted({ev.step for ev in non_alloc_events if ev.step >= 1})
        if positive_steps:
            profiled_steps = positive_steps
            has_setup_prefix = any(ev.step == 0 for ev in non_alloc_events)
        else:
            all_steps = sorted({ev.step for ev in non_alloc_events})
            profiled_steps = all_steps if all_steps else [0]
            has_setup_prefix = False

        profiled_step_set = set(profiled_steps)
        first_profiled_step = profiled_steps[0]

        graph_flag = bool(tape.info.get("graph", False) or "graph" in str(tape.info.get("mode", "")).lower())
        graph_scale = 0.25 if graph_flag else 1.0

        host_cursor_ms = 0.0
        prev_raw_host_EndNs: Optional[int] = None
        stream_cursor_ms: Dict[str, float] = {}
        event_end_ms: Dict[int, float] = {}
        scheduled: List[_ScheduledSlice] = []

        setup_barrier_applied = not has_setup_prefix
        setup_end_ms = 0.0
        step_max_end: Dict[int, float] = {s: 0.0 for s in profiled_steps}

        for ev in tape.events:
            if isinstance(ev, VirtualAllocEvent):
                continue

            if not setup_barrier_applied and ev.step >= first_profiled_step:
                setup_end_ms = max([host_cursor_ms, *stream_cursor_ms.values()])
                host_cursor_ms = setup_end_ms
                for st_name in list(stream_cursor_ms.keys()):
                    if stream_cursor_ms[st_name] < setup_end_ms:
                        stream_cursor_ms[st_name] = setup_end_ms
                setup_barrier_applied = True

            raw_gap_ns = max(0, ev.host_ns - prev_raw_host_EndNs) if prev_raw_host_EndNs is not None else 0
            prev_raw_host_EndNs = ev.host_ns + max(0, ev.host_duration_ns)

            inter_gap_ms, launch_ms = self._modeled_host_launch_ms(ev, raw_gap_ns, graph_scale)
            host_start_ms = host_cursor_ms + inter_gap_ms
            host_end_ms = host_start_ms + launch_ms

            dep_ready_ms = 0.0
            for dep_id in ev.deps:
                dep_end = event_end_ms.get(dep_id, 0.0)
                if dep_end > dep_ready_ms:
                    dep_ready_ms = dep_end

            st_prev = stream_cursor_ms.get(ev.stream, 0.0)

            if isinstance(ev, VirtualOpEvent):
                ready_without_host = st_prev if st_prev > dep_ready_ms else dep_ready_ms
                dev_start_ms = host_end_ms if host_end_ms > ready_without_host else ready_without_host
                dur_ms = max(0.0, float(self.lut.estimate_ms(ev)))
                dev_end_ms = dev_start_ms + dur_ms
                host_gated = (
                    (ready_without_host, host_end_ms) if host_end_ms > ready_without_host + 1e-12 else None
                )
                host_cursor_ms = host_end_ms
                stream_cursor_ms[ev.stream] = dev_end_ms
                event_end_ms[ev.id] = dev_end_ms
                kind = "op"
                is_blocking = False

            elif isinstance(ev, VirtualCommEvent):
                ready_without_host = st_prev if st_prev > dep_ready_ms else dep_ready_ms
                dev_start_ms = host_end_ms if host_end_ms > ready_without_host else ready_without_host
                dur_ms = max(0.0, float(self.lut.comm_ms(ev)))
                # MC2 launches compute and communication as one operation. The
                # local AG tile can start immediately. In RS, the first output
                # tile must exist and the final tile still has to drain.
                if ev.stream == "comm:tp" and scheduled:
                    producer = scheduled[-1]
                    if isinstance(producer.event, VirtualOpEvent) and producer.event.name in (
                        "npu_mm_reduce_scatter_base",
                        "npu_matmul_all_reduce",
                    ):
                        tiles = max(1, len(ev.ranks))
                        tile_ms = (producer.dev_end_ms - producer.dev_start_ms) / tiles
                        dev_start_ms = max(
                            dev_start_ms,
                            producer.dev_start_ms + tile_ms,
                            producer.dev_end_ms - dur_ms * (tiles - 1) / tiles,
                        )
                dev_end_ms = dev_start_ms + dur_ms
                host_gated = (
                    (ready_without_host, host_end_ms) if host_end_ms > ready_without_host + 1e-12 else None
                )
                host_cursor_ms = host_end_ms
                stream_cursor_ms[ev.stream] = dev_end_ms
                event_end_ms[ev.id] = dev_end_ms
                kind = "comm"
                is_blocking = False

            elif isinstance(ev, VirtualSyncEvent):
                is_blocking = bool(ev.blocking or ev.implicit)
                if is_blocking:
                    if ev.deps:
                        sync_target_ms = max(dep_ready_ms, st_prev if ev.implicit else 0.0)
                    else:
                        sync_target_ms = max(stream_cursor_ms.values(), default=0.0)
                    d2h_latency_ms = 0.020 if ev.implicit else 0.008
                    stall_start = max(sync_target_ms, host_start_ms)
                    host_sync_done = max(host_end_ms, sync_target_ms + d2h_latency_ms)
                    host_gated = (
                        (stall_start, host_sync_done) if host_sync_done > stall_start + 1e-12 else None
                    )
                    host_end_ms = host_sync_done
                    host_cursor_ms = host_sync_done
                    dev_start_ms = max(st_prev, sync_target_ms)
                    dev_end_ms = host_sync_done
                    stream_cursor_ms[ev.stream] = max(st_prev, dev_end_ms)
                    if not ev.deps:
                        for s_key in list(stream_cursor_ms.keys()):
                            if stream_cursor_ms[s_key] < dev_end_ms:
                                stream_cursor_ms[s_key] = dev_end_ms
                    event_end_ms[ev.id] = dev_end_ms
                else:
                    # Device-side stream wait / event record: zero device stall on host.
                    target_ms = max(st_prev, dep_ready_ms, host_end_ms)
                    host_gated = (
                        (max(st_prev, dep_ready_ms), host_end_ms)
                        if host_end_ms > max(st_prev, dep_ready_ms) + 1e-12
                        else None
                    )
                    host_cursor_ms = host_end_ms
                    dev_start_ms = target_ms
                    dev_end_ms = target_ms
                    stream_cursor_ms[ev.stream] = target_ms
                    event_end_ms[ev.id] = target_ms
                kind = "sync"
            else:
                continue

            sl = _ScheduledSlice(
                event=ev,
                kind=kind,
                stream=ev.stream,
                host_start_ms=host_start_ms,
                host_end_ms=host_end_ms,
                dev_start_ms=dev_start_ms,
                dev_end_ms=dev_end_ms,
                host_gated_interval=host_gated,
                host_blocking=is_blocking,
            )
            scheduled.append(sl)
            if ev.step in step_max_end:
                end_mark = max(dev_end_ms, host_end_ms if is_blocking else dev_end_ms)
                if end_mark > step_max_end[ev.step]:
                    step_max_end[ev.step] = end_mark

        if not setup_barrier_applied:
            setup_end_ms = max([host_cursor_ms, *stream_cursor_ms.values()])

        all_comp_raw: List[Interval] = []
        all_comm_raw: List[Interval] = []
        all_host_gated_raw: List[Interval] = []

        op_totals_by_name: Dict[str, float] = {}
        comm_slices_profiled: List[_ScheduledSlice] = []
        implicit_sync_warnings: List[str] = []
        seen_sync_warnings = set()
        fallback_warnings: List[str] = []
        seen_fallbacks = set()

        total_op_count = 0
        total_comm_count = 0
        total_fused_hits = 0

        for sl in scheduled:
            ev = sl.event
            if sl.kind == "op":
                if sl.dev_end_ms > sl.dev_start_ms:
                    all_comp_raw.append((sl.dev_start_ms, sl.dev_end_ms))
            elif sl.kind == "comm":
                if sl.dev_end_ms > sl.dev_start_ms:
                    all_comm_raw.append((sl.dev_start_ms, sl.dev_end_ms))
            if sl.host_gated_interval is not None:
                all_host_gated_raw.append(sl.host_gated_interval)

            if ev.step not in profiled_step_set:
                continue

            if isinstance(ev, VirtualOpEvent):
                total_op_count += 1
                dur = max(0.0, sl.dev_end_ms - sl.dev_start_ms)
                op_totals_by_name[ev.name] = op_totals_by_name.get(ev.name, 0.0) + dur
                if ev.fusion == "fused_hit":
                    total_fused_hits += 1
                elif ev.fusion == "silent_eager_fallback":
                    msg = f"{ev.name} ({ev.detail})" if ev.detail else ev.name
                    if msg not in seen_fallbacks:
                        seen_fallbacks.add(msg)
                        fallback_warnings.append(msg)
                if "implicit_sync" in ev.detail.lower() or ev.name in (
                    "aten::_local_scalar_dense",
                    "aten::item",
                ):
                    msg = f"{ev.name} [phase={ev.phase}]"
                    if msg not in seen_sync_warnings:
                        seen_sync_warnings.add(msg)
                        implicit_sync_warnings.append(msg)

            elif isinstance(ev, VirtualCommEvent):
                total_comm_count += 1
                comm_slices_profiled.append(sl)

            elif isinstance(ev, VirtualSyncEvent) and ev.implicit:
                msg = (
                    f"{ev.name}: {ev.detail} [phase={ev.phase}]"
                    if ev.detail
                    else f"{ev.name} [phase={ev.phase}]"
                )
                if msg not in seen_sync_warnings:
                    seen_sync_warnings.add(msg)
                    implicit_sync_warnings.append(msg)

        u_comp_global = merge_intervals(all_comp_raw)
        u_comm_global = merge_intervals(all_comm_raw)
        u_host_gated_global = merge_intervals(all_host_gated_raw)

        # Compute disjoint step windows [win_start, win_end] across all profiled steps.
        step_windows: List[Tuple[int, float, float]] = []
        cursor_win = setup_end_ms
        for s in profiled_steps:
            # If the step started strictly after cursor_win (e.g. initial host gap), cursor_win
            # remains the partition anchor so every millisecond from setup_end_ms is accounted for.
            s_end = max(cursor_win, step_max_end.get(s, cursor_win))
            step_windows.append((s, cursor_win, s_end))
            cursor_win = s_end

        per_step_metrics: List[Dict[str, Any]] = []
        for s, w_start, w_end in step_windows:
            s_time = max(0.0, w_end - w_start)
            s_comp_u = clip_intervals(u_comp_global, w_start, w_end)
            s_comm_u = clip_intervals(u_comm_global, w_start, w_end)
            s_overlapped_u = intersect_intervals(s_comp_u, s_comm_u)
            s_exposed_u = subtract_intervals(s_comm_u, s_comp_u)
            s_active_u = merge_intervals([*s_comp_u, *s_comm_u])
            s_idle_u = subtract_intervals([(w_start, w_end)] if s_time > 0.0 else [], s_active_u)
            s_host_gated_u = clip_intervals(u_host_gated_global, w_start, w_end)
            s_host_bound_u = intersect_intervals(s_idle_u, s_host_gated_u)

            comp_ms = intervals_length(s_comp_u)
            ov_comm_ms = intervals_length(s_overlapped_u)
            ex_comm_ms = intervals_length(s_exposed_u)
            bub_ms = max(0.0, s_time - (comp_ms + ex_comm_ms))
            hb_ms = min(bub_ms, intervals_length(s_host_bound_u))
            tot_comm = ex_comm_ms + ov_comm_ms
            ov_ratio = (ov_comm_ms / tot_comm) if tot_comm > 1e-12 else 0.0

            per_step_metrics.append(
                {
                    "step": s,
                    "window_start_ms": w_start,
                    "window_end_ms": w_end,
                    "step_time_ms": s_time,
                    "compute_ms": comp_ms,
                    "exposed_comm_ms": ex_comm_ms,
                    "overlapped_comm_ms": ov_comm_ms,
                    "comm_overlap_ratio": max(0.0, min(1.0, ov_ratio)),
                    "host_bound_ms": hb_ms,
                    "bubble_ms": bub_ms,
                }
            )

        num_steps = max(1, len(per_step_metrics))
        mean_step_time = sum(m["step_time_ms"] for m in per_step_metrics) / num_steps
        mean_compute = sum(m["compute_ms"] for m in per_step_metrics) / num_steps
        mean_exposed_comm = sum(m["exposed_comm_ms"] for m in per_step_metrics) / num_steps
        mean_overlapped_comm = sum(m["overlapped_comm_ms"] for m in per_step_metrics) / num_steps
        mean_bubble = sum(m["bubble_ms"] for m in per_step_metrics) / num_steps
        mean_host_bound = min(mean_bubble, sum(m["host_bound_ms"] for m in per_step_metrics) / num_steps)

        total_mean_comm = mean_exposed_comm + mean_overlapped_comm
        comm_overlap_ratio = (
            max(0.0, min(1.0, mean_overlapped_comm / total_mean_comm)) if total_mean_comm > 1e-12 else 0.0
        )
        fusion_hit_rate = float(total_fused_hits) / float(total_op_count) if total_op_count > 0 else 0.0

        # Bottleneck attribution: top-k hot compute ops & exposed communication segments.
        hot_ops = tuple(sorted(op_totals_by_name.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_k])

        exposed_by_comm_name: Dict[str, float] = {}
        if step_windows:
            prof_start = step_windows[0][1]
            prof_end = step_windows[-1][2]
            u_comp_prof = clip_intervals(u_comp_global, prof_start, prof_end)
            comm_spans_by_name: Dict[str, List[Interval]] = {}
            for sl in comm_slices_profiled:
                ev = sl.event
                assert isinstance(ev, VirtualCommEvent)
                if sl.dev_end_ms > sl.dev_start_ms:
                    comm_spans_by_name.setdefault(ev.name, []).append((sl.dev_start_ms, sl.dev_end_ms))
            for cname, spans in comm_spans_by_name.items():
                c_int = clip_intervals(spans, prof_start, prof_end)
                if not c_int:
                    continue
                exp_int = subtract_intervals(c_int, u_comp_prof)
                exp_len = intervals_length(exp_int)
                if exp_len > 1e-12:
                    exposed_by_comm_name[cname] = exp_len

        exposed_segments = tuple(
            sorted(exposed_by_comm_name.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_k]
        )

        bottlenecks = BottleneckAttribution(
            hot_ops=tuple((sanitize_text(k), v) for k, v in hot_ops),
            exposed_segments=tuple((sanitize_text(k), v) for k, v in exposed_segments),
            implicit_syncs=tuple(sanitize_text(s) for s in implicit_sync_warnings),
            silent_fallbacks=tuple(sanitize_text(s) for s in fallback_warnings),
        )

        trace_payload: Optional[Dict[str, Any]] = None
        if export_trace is not None:
            trace_payload = self._build_chrome_trace(tape, scheduled, step_windows)
            from ..storage import safe_payload

            self._write_trace(export_trace, safe_payload(trace_payload))

        report_info: Dict[str, Any] = {
            "arch": getattr(self.lut, "arch", "Ascend910B2"),
            "virtual": True,
            "level": "V1.5",
            "per_step": per_step_metrics,
            "profiled_steps": profiled_steps,
            "trace_exported": export_trace is not None,
        }
        if tape.info:
            report_info["tape_info"] = dict(tape.info)

        return VirtualProfileReport(
            step_time_ms=mean_step_time,
            compute_ms=mean_compute,
            exposed_comm_ms=mean_exposed_comm,
            overlapped_comm_ms=mean_overlapped_comm,
            comm_overlap_ratio=comm_overlap_ratio,
            host_bound_ms=mean_host_bound,
            bubble_ms=mean_bubble,
            op_count=total_op_count,
            comm_count=total_comm_count,
            fused_hits=total_fused_hits,
            fusion_hit_rate=fusion_hit_rate,
            memory=memory_report,
            bottlenecks=bottlenecks,
            steps=len(profiled_steps),
            metadata_reads=tape.metadata_reads,
            info=report_info,
        )

    def build_chrome_trace(self, tape: EventTape) -> Dict[str, Any]:
        """Convenience helper returning the full Chrome Trace JSON dict in memory."""
        holder: Dict[str, Any] = {}
        self.profile(tape, export_trace=holder)
        return holder

    def _build_chrome_trace(
        self,
        tape: EventTape,
        scheduled: Sequence[_ScheduledSlice],
        step_windows: Sequence[Tuple[int, float, float]],
    ) -> Dict[str, Any]:
        """Construct Chrome Trace Event Format JSON with separate Host and Device stream lanes."""
        host_pid = 1
        dev_pid = 2
        host_dispatch_tid = 0
        host_step_tid = 1

        trace_events: List[Dict[str, Any]] = [
            {
                "ph": "M",
                "pid": host_pid,
                "tid": 0,
                "name": "process_name",
                "args": {"name": "Host Runtime (Virtual Rank 0)"},
            },
            {
                "ph": "M",
                "pid": host_pid,
                "tid": 0,
                "name": "process_sort_index",
                "args": {"sort_index": 1},
            },
            {
                "ph": "M",
                "pid": host_pid,
                "tid": host_dispatch_tid,
                "name": "thread_name",
                "args": {"name": "Host Dispatch"},
            },
            {
                "ph": "M",
                "pid": host_pid,
                "tid": host_step_tid,
                "name": "thread_name",
                "args": {"name": "Training Steps"},
            },
            {
                "ph": "M",
                "pid": dev_pid,
                "tid": 0,
                "name": "process_name",
                "args": {"name": f"Virtual Ascend NPU ({getattr(self.lut, 'arch', 'Ascend910B2')})"},
            },
            {
                "ph": "M",
                "pid": dev_pid,
                "tid": 0,
                "name": "process_sort_index",
                "args": {"sort_index": 2},
            },
        ]

        stream_tids: Dict[str, int] = {}

        def _tid_for_stream(stream_name: str) -> int:
            existing = stream_tids.get(stream_name)
            if existing is not None:
                return existing
            if stream_name == "compute":
                tid = 1
                label = "Compute Stream (compute)"
            elif stream_name == "comm":
                tid = 2
                label = "HCCL Comm Stream (comm)"
            else:
                tid = 3 + len(stream_tids)
                label = f"Device Stream ({stream_name})"
            stream_tids[stream_name] = tid
            trace_events.append(
                {
                    "ph": "M",
                    "pid": dev_pid,
                    "tid": tid,
                    "name": "thread_name",
                    "args": {"name": label},
                }
            )
            trace_events.append(
                {
                    "ph": "M",
                    "pid": dev_pid,
                    "tid": tid,
                    "name": "thread_sort_index",
                    "args": {"sort_index": tid},
                }
            )
            return tid

        for s, w_start, w_end in step_windows:
            if w_end > w_start:
                trace_events.append(
                    {
                        "ph": "X",
                        "pid": host_pid,
                        "tid": host_step_tid,
                        "name": f"Step {s}",
                        "cat": "step",
                        "ts": round(w_start * 1000.0, 3),
                        "dur": round((w_end - w_start) * 1000.0, 3),
                        "args": {"step": s},
                    }
                )

        slice_by_id: Dict[int, _ScheduledSlice] = {sl.event.id: sl for sl in scheduled}
        flow_id = 1

        for sl in scheduled:
            ev = sl.event
            dev_tid = _tid_for_stream(sl.stream)
            raw_host_us = round(float(ev.host_ns) / 1000.0, 3)
            raw_host_dur_us = round(float(ev.host_duration_ns) / 1000.0, 3)

            if isinstance(ev, VirtualOpEvent):
                ev_name = ev.name or "virtual_op"
                host_label = f"launch:{ev_name}"
                dev_args: Dict[str, Any] = {
                    "id": ev.id,
                    "step": ev.step,
                    "phase": ev.phase,
                    "dtype": ev.dtype,
                    "shapes": [list(sh) for sh in ev.shapes],
                    "flops": ev.flops,
                    "bytes_accessed": ev.bytes_accessed,
                    "fusion": ev.fusion,
                    "deps": list(ev.deps),
                    "true_host_us": raw_host_us,
                }
                if ev.detail:
                    dev_args["detail"] = ev.detail
            elif isinstance(ev, VirtualCommEvent):
                ev_name = ev.name or "virtual_comm"
                host_label = f"hccl_launch:{ev_name}"
                dev_args = {
                    "id": ev.id,
                    "step": ev.step,
                    "phase": ev.phase,
                    "group": ev.group,
                    "ranks": list(ev.ranks),
                    "nbytes": ev.nbytes,
                    "async_op": ev.async_op,
                    "deps": list(ev.deps),
                    "true_host_us": raw_host_us,
                }
            else:
                assert isinstance(ev, VirtualSyncEvent)
                ev_name = ev.name or "virtual_sync"
                host_label = f"sync_block:{ev_name}" if sl.host_blocking else f"sync:{ev_name}"
                dev_args = {
                    "id": ev.id,
                    "step": ev.step,
                    "phase": ev.phase,
                    "implicit": ev.implicit,
                    "blocking": ev.blocking,
                    "deps": list(ev.deps),
                    "true_host_us": raw_host_us,
                }
                if ev.detail:
                    dev_args["detail"] = ev.detail

            # Host Dispatch lane event (strictly separated from device lanes).
            host_dur_us = max(0.1, (sl.host_end_ms - sl.host_start_ms) * 1000.0)
            trace_events.append(
                {
                    "ph": "X",
                    "pid": host_pid,
                    "tid": host_dispatch_tid,
                    "name": host_label,
                    "cat": "host_sync" if sl.host_blocking else "host_dispatch",
                    "ts": round(sl.host_start_ms * 1000.0, 3),
                    "dur": round(host_dur_us, 3),
                    "args": {
                        "target_event_id": ev.id,
                        "step": ev.step,
                        "phase": ev.phase,
                        "stream": sl.stream,
                        "true_host_us": raw_host_us,
                        "true_host_duration_us": raw_host_dur_us,
                    },
                }
            )

            # Device stream lane slice.
            dev_dur_us = max(
                0.2 if sl.kind == "sync" else 0.1,
                (sl.dev_end_ms - sl.dev_start_ms) * 1000.0,
            )
            trace_events.append(
                {
                    "ph": "X",
                    "pid": dev_pid,
                    "tid": dev_tid,
                    "name": ev_name,
                    "cat": sl.kind,
                    "ts": round(sl.dev_start_ms * 1000.0, 3),
                    "dur": round(dev_dur_us, 3),
                    "args": dev_args,
                }
            )

            # Emit cross-stream dependency flow arrows for Event.wait / FakeWork.wait edges.
            for dep_id in ev.deps:
                prod = slice_by_id.get(dep_id)
                if prod is not None and prod.stream != sl.stream:
                    prod_tid = _tid_for_stream(prod.stream)
                    trace_events.append(
                        {
                            "ph": "s",
                            "id": flow_id,
                            "pid": dev_pid,
                            "tid": prod_tid,
                            "cat": "dep_edge",
                            "name": "stream_dep",
                            "ts": round(prod.dev_end_ms * 1000.0, 3),
                        }
                    )
                    trace_events.append(
                        {
                            "ph": "f",
                            "bp": "e",
                            "id": flow_id,
                            "pid": dev_pid,
                            "tid": dev_tid,
                            "cat": "dep_edge",
                            "name": "stream_dep",
                            "ts": round(sl.dev_start_ms * 1000.0, 3),
                        }
                    )
                    flow_id += 1

        return {
            "traceEvents": trace_events,
            "displayTimeUnit": "ms",
            "otherData": {
                "virtual": True,
                "level": "V1.5",
                "arch": getattr(self.lut, "arch", "Ascend910B2"),
                "metadata_reads": tape.metadata_reads,
                "verified_npu": False,
                "capture": dict(tape.info),
            },
        }

    @staticmethod
    def _write_trace(target: Any, payload: Dict[str, Any]) -> None:
        if isinstance(target, dict):
            target.clear()
            target.update(payload)
            return
        if hasattr(target, "write"):
            json.dump(payload, target, ensure_ascii=False)
            return
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
