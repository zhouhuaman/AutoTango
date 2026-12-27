"""Dependency injection boundary between search, simulation, storage and Studio."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple, Literal
from .contracts import (FSIR, ID, Agent, Credit, Episode, Event, Issue, Layer, MemorySummary,
                        Patch, Point, Profile, Query, Result, Retrieval, Topology, TrainingGenome)


@dataclass(frozen=True)
class Calibration:
    calibration_id: ID
    buckets: Dict[str, Any]
    holdout_mape: Optional[float]


@dataclass(frozen=True)
class RunContext:
    run_id: ID
    trial_id: ID
    context_id: ID
    profile: Profile
    topology: Topology
    calibration: Calibration
    seed: int
    backend: str


@dataclass(frozen=True)
class Budget:
    generations: int
    proposals: int
    replays: int
    patience: int = 5


@dataclass(frozen=True)
class Change:
    fsir: FSIR
    parent_ids: Tuple[ID, ...]
    operator: ID
    touched: Tuple[Layer, ...]
    issues: Tuple[Issue, ...] = ()


@dataclass(frozen=True)
class Simulation:
    result: Result
    events: Tuple[Event, ...]


@dataclass(frozen=True)
class VMPlan:
    profile_id: ID
    steps: Tuple[str, ...]
    coverage: Tuple[ID, ...]
    issues: Tuple[Issue, ...]


@dataclass(frozen=True)
class Candidate:
    fsir: FSIR
    genome: TrainingGenome


@dataclass(frozen=True)
class Archive:
    cells: Dict[Tuple[str, ...], Tuple[Point, ...]]
    frontier: Tuple[Point, ...]
    credits: Tuple[Credit, ...]


@dataclass(frozen=True)
class Manifest:
    """IDs reference TrainingStore objects. Traces are lists of encoded events."""
    schema: Literal["autotango.run.v1"]
    run_id: ID
    generation: int
    context_id: ID
    previous_id: Optional[ID]
    profile_id: ID
    topology_id: ID
    selected_trial: ID
    episodes: Dict[str, ID]  # trial_id -> object key (Episode includes Result)
    fsirs: Dict[str, ID]  # trial_id -> fsir_id
    traces: Dict[str, ID]  # trial_id -> trace_id
    retrievals: Dict[str, ID]  # trial_id -> retrieval key
    patches: Dict[str, Tuple[ID, ...]]  # trial_id -> patch object keys
    frontier: Tuple[Point, ...]
    credits: Tuple[Credit, ...]
    agents: Tuple[Agent, ...]
    memory: MemorySummary
    knowledge: Tuple[ID, ...]  # objects containing atoms, stats and lessons


class Services(Protocol):
    def validate(self, candidate: Candidate, ctx: RunContext) -> Result: ...
    def simulate(self, candidate: Candidate, ctx: RunContext) -> Simulation: ...
    def retrieve(self, query: Query, ctx: RunContext) -> Retrieval: ...
    def record(self, episode: Episode) -> None: ...
    def lower(self, fsir: FSIR, ctx: RunContext) -> Patch: ...
    def rebuild(self, fsir: FSIR, dirty: Sequence[str], ctx: RunContext) -> Change: ...
    def transfer(self, fsir: FSIR, target: Profile) -> Change: ...
    def new_trial(self, ctx: RunContext, slot: int) -> RunContext: ...
    def freeze(self, generation: int, archive: Archive) -> None: ...
