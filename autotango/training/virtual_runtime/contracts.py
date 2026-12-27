"""V1.5 in-process contracts. Times on the host are perf_counter_ns offsets.
Device times are modeled milliseconds. One tape represents one virtual rank.
Event IDs start at 1 and dependencies always refer to earlier IDs on this tape.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple, Union


@dataclass(frozen=True)
class Record:
    id: int = 0
    step: int = 0
    phase: str = "setup"
    stream: str = "compute"
    host_ns: int = 0
    host_duration_ns: int = 0
    deps: Tuple[int, ...] = ()


@dataclass(frozen=True)
class VirtualOpEvent(Record):
    name: str = ""
    shapes: Tuple[Tuple[int, ...], ...] = ()
    dtype: str = "float32"
    flops: int = 0
    bytes_accessed: int = 0
    fusion: Literal["none", "fused_hit", "silent_eager_fallback"] = "none"
    detail: str = ""


@dataclass(frozen=True)
class VirtualCommEvent(Record):
    name: str = ""
    group: str = "world"
    ranks: Tuple[int, ...] = ()
    nbytes: int = 0
    async_op: bool = False
    duration_ms: float = 0.0  # uncalibrated collective model


@dataclass(frozen=True)
class VirtualSyncEvent(Record):
    name: str = ""
    implicit: bool = False
    blocking: bool = False  # host waits for deps, or device-wide if deps empty
    detail: str = ""


@dataclass(frozen=True)
class VirtualAllocEvent(Record):
    kind: Literal["alloc", "view", "free"] = "alloc"
    storage_id: int = 0  # stable until the last alias dies
    tensor_id: int = 0
    nbytes: int = 0


Event = Union[VirtualOpEvent, VirtualCommEvent, VirtualSyncEvent, VirtualAllocEvent]


@dataclass
class EventTape:
    events: List[Event] = field(default_factory=list)
    step: int = 0  # setup=0, training=1..steps
    phase: str = "setup"
    stream: str = "compute"
    last: Dict[str, int] = field(default_factory=dict)
    metadata_reads: int = 0
    info: Dict[str, Any] = field(default_factory=dict)
    _origin: int = field(default_factory=perf_counter_ns, repr=False)

    def now(self) -> int:
        return perf_counter_ns() - self._origin

    def emit(self, cls, **kwargs) -> Event:
        eid = len(self.events) + 1
        kwargs.setdefault("host_ns", self.now())
        kwargs.setdefault("stream", self.stream)
        kwargs.setdefault("phase", self.phase)
        kwargs.setdefault("step", self.step)
        if any(i < 1 or i >= eid for i in kwargs.get("deps", ())):
            raise ValueError("dependency must precede event")
        event = cls(id=eid, **kwargs)
        self.events.append(event)
        if not isinstance(event, VirtualAllocEvent):
            self.last[event.stream] = eid
        return event

    @contextmanager
    def scope(self, phase: str):
        old, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = old


class HardwareOpLUT(Protocol):
    arch: str

    def estimate_ms(self, event: VirtualOpEvent) -> float: ...
    def comm_ms(self, event: VirtualCommEvent) -> float: ...
    def calibrate_from_real_measurements(self, measurements, path=None) -> None: ...


@dataclass(frozen=True)
class MemoryReport:
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    fragmentation_ratio: float
    oom: bool
    phase_peaks: Dict[str, int]


@dataclass(frozen=True)
class BottleneckAttribution:
    hot_ops: Tuple[Tuple[str, float], ...] = ()  # descending total device ms
    exposed_segments: Tuple[Tuple[str, float], ...] = ()  # collective name, exposed ms
    implicit_syncs: Tuple[str, ...] = ()
    silent_fallbacks: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VirtualProfileReport:
    step_time_ms: float
    compute_ms: float
    exposed_comm_ms: float
    overlapped_comm_ms: float
    comm_overlap_ratio: float
    host_bound_ms: float
    bubble_ms: float
    op_count: int
    comm_count: int
    fused_hits: int
    fusion_hit_rate: float
    memory: MemoryReport
    bottlenecks: BottleneckAttribution
    steps: int = 1
    metadata_reads: int = 0
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TinyNumericalReport:
    passed: bool
    loss_diff: float
    grad_max_diff: float
    update_max_diff: float
    doc_output_diff: float
    doc_grad_diff: float
    detail: str = ""


@dataclass(frozen=True)
class EvolutionFeedbackHints:
    priorities: Tuple[str, ...] = ()  # ordered STRUCTURAL_OPERATORS
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class V15VerificationResult:
    passed: bool
    profile: VirtualProfileReport
    tiny: Optional[TinyNumericalReport]
    hints: EvolutionFeedbackHints
    level: str = "V1.5"
    verified_npu: bool = False


@dataclass(frozen=True)
class RuntimeConfig:
    framework: str = "mindspeed"  # or torchtitan_npu
    task: str = "T01"
    world_size: int = 2
    tp: int = 1
    pp: int = 1
    ep: int = 1
    cp: int = 1
    hidden: int = 1024
    heads: int = 16
    seq_len: int = 1024
    layers: int = 2
    segments: int = 4
    fused: bool = False
    overlap: bool = False
    packed: bool = False
    mc2: bool = False
    sequence_parallel: bool = False
    recompute: bool = False
    moe: bool = False
    graph: bool = False
    inject_sync: bool = False
    inject_fallback: bool = False
    mindspeed_patch: bool = False
    seed: int = 17
    arch: str = "Ascend910B2"
    capacity_bytes: int = 64 << 30


class Runner(Protocol):
    def run(self, config: RuntimeConfig, steps: int = 2) -> EventTape: ...


class Profiler(Protocol):
    def profile(self, tape: EventTape, export_trace=None) -> VirtualProfileReport: ...


class Verifier(Protocol):
    def verify(self, fsir=None, patch=None, *, config=None, ctx=None, steps=2,
               tiny=True, export_trace=None) -> V15VerificationResult: ...
