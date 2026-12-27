"""AscendInfraBench-aligned task registry and evidence-separated scorecards.

The local tasks are FSIR replay tasks, not official leaderboard submissions.
The NPU track consumes paired independent measurements and state probes.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isclose, isfinite, log
from statistics import median
from typing import Mapping, Optional, Protocol, Sequence, Tuple

from .contracts import FSIR, Patch, Profile, Result, fsir_id, identifier
from .storage import safe_payload

DOMAINS = ("implementation", "joint", "model_adaptation", "open_build")
FRAMEWORKS = {"pre_training": ("mindspeed", "torchtitan_npu"),
              "rl": ("verl",), "serving": ("vllm_ascend", "sglang")}
GATES = ("numerical", "state_continuity", "paired_speedup", "source_audit")


@dataclass(frozen=True)
class ObjectiveSpec:
    maximize: Tuple[str, ...]
    minimize: Tuple[str, ...]


OBJECTIVES = {
    "pre_training": ObjectiveSpec(("mfu",), ("step_ns", "peak_hbm_bytes", "bubble_ratio", "comm_exposed_ratio")),
    "rl": ObjectiveSpec(("rollout_tokens_s",), ("update_ns", "weight_sync_ns")),
    "serving": ObjectiveSpec(("tokens_s",), ("ttft_ns", "tpot_ns", "p99_ns", "peak_kv_bytes")),
}


class WorkloadAdapter(Protocol):
    """Adapters supply normalized traces, e.g. TensorCast ops or ServingCast requests."""
    def normalize(self, config: Mapping) -> object: ...
    def expand(self, workload: object) -> Sequence: ...
    def metrics(self, events: Sequence) -> Mapping[str, float]: ...


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    stage: str
    domain: str
    framework: str
    profile: str
    topology: str
    budget_s: int = 7200

    def __post_init__(self):
        for value in (self.task_id, self.profile, self.topology):
            identifier(value)
        if (self.framework not in FRAMEWORKS.get(self.stage, ()) or self.domain not in DOMAINS
                or not 0 < self.budget_s <= 7200):
            raise ValueError("invalid benchmark task")


TASKS = tuple(TaskSpec(profile + "." + domain, "pre_training", domain, framework, profile, topology)
              for framework, profile, topology in (("mindspeed", "ms_v3_moe", "a5_64"),
                                                  ("torchtitan_npu", "tt_v4_graph", "a5_16"))
              for domain in DOMAINS)


@dataclass(frozen=True)
class Probes:
    loss: Tuple[float, ...]
    gradient_norm: Tuple[float, ...]
    update_norm: Tuple[float, ...]
    checkpoint: str
    optimizer: str
    rng_state: str
    document_leaks: int
    step_tokens: int


def numerical(gold: Probes, actual: Probes, profile: Profile) -> bool:
    for key in ("loss", "gradient_norm", "update_norm"):
        a, b = getattr(gold, key), getattr(actual, key)
        if not a or len(a) != len(b) or any(
                type(x) not in (int, float) or type(y) not in (int, float)
                or not isfinite(x) or not isfinite(y)
                or not isclose(x, y, rel_tol=profile.rtol, abs_tol=profile.atol)
                for x, y in zip(a, b)):
            return False
    return True


def continuity(gold: Probes, restored: Probes, tokens: int) -> bool:
    return (gold.step_tokens == restored.step_tokens == tokens and
            gold.document_leaks == restored.document_leaks == 0 and
            all(getattr(gold, key) and getattr(gold, key) == getattr(restored, key)
                for key in ("checkpoint", "optimizer", "rng_state")))


def paired_speedup(pairs):
    """Each AB group contains 5 warmup and at least 30 steady-state steps per arm."""
    ratios = []
    for base, candidate in pairs:
        if len(base) != len(candidate) or len(base) < 35:
            return None, None
        if any(type(v) is not int or v <= 0 for arm in (base, candidate) for v in arm):
            return None, False
        ratios.append(median(base[5:]) / median(candidate[5:]))
    if len(ratios) < 3:
        return None, None
    value = median(ratios)
    return value, min(ratios) > 1 and value >= 1.02


def source_audit(base: FSIR, fsir: FSIR, patch: Patch, effective: FSIR):
    """Check an independently read-back patch against the fixed experiment boundary."""
    safe_payload(patch)
    return (base.workload == fsir.workload and base.sched.optimizer == fsir.sched.optimizer
            and base.sched.dtype == fsir.sched.dtype and base.topology_id == fsir.topology_id
            and base.profile == fsir.profile and base.revision == fsir.revision == patch.revision
            and base.framework == fsir.framework == patch.framework
            and patch.fsir_id == fsir_id(fsir) == fsir_id(effective)
            and fsir.sched.micro_tokens * fsir.sched.accum * fsir.parallel.dp_shard
            * fsir.parallel.dp_replicate == fsir.workload.step_tokens
            and patch.status == "ready" and not patch.unsupported)


@dataclass(frozen=True)
class Score:
    task_id: str
    track: str
    gates: Mapping[str, Optional[bool]]
    speedup: Optional[float]
    verdict: str


class BenchmarkSuite:
    def __init__(self):
        self.tasks = {t.task_id: t for t in TASKS}
        self.adapters = {}

    def register(self, task: TaskSpec, adapter: WorkloadAdapter):
        if task.task_id in self.tasks:
            raise ValueError("duplicate task")
        self.tasks[task.task_id] = task
        self.adapters[task.task_id] = adapter

    def evaluate_trace(self, task_id: str, config: Mapping):
        adapter = self.adapters[task_id]
        spec = OBJECTIVES[self.tasks[task_id].stage]
        data = adapter.metrics(adapter.expand(adapter.normalize(config)))
        keys = spec.maximize + spec.minimize
        if any(k not in data or not isfinite(data[k]) or data[k] < 0 for k in keys):
            raise ValueError("incomplete objectives")
        return {k: data[k] for k in keys}

    def score(self, task_id: str, base: Result, candidate: Result, profile: Profile,
              tokens: int, audited: bool, *, gold=None, actual=None, pairs=(), elapsed_s=0):
        task = self.tasks[task_id]
        if (task.profile != profile.id or base.context_id != candidate.context_id
                or base.level != candidate.level or base.backend != candidate.backend
                or base.verdict != "pass" or candidate.verdict != "pass"
                or not base.metrics or not candidate.metrics or elapsed_s < 0):
            raise ValueError("incomparable evidence")
        audit = audited is True and elapsed_s <= task.budget_s
        if candidate.level == "V1":
            speedup = base.metrics.step_ns / candidate.metrics.step_ns
            gates = dict(zip(GATES, (None, None, None, audit)))
            return Score(task_id, "virtual", gates, speedup, "prediction" if audit else "reject")
        if (candidate.level not in ("V2", "V3") or candidate.backend != "npu"
                or not base.receipt_id or not candidate.receipt_id or base.receipt_id == candidate.receipt_id):
            raise ValueError("no independent evidence")
        numeric = state = None
        if gold and actual:
            numeric = numerical(gold, actual, profile)
            state = continuity(gold, actual, tokens)
        speedup, paired = paired_speedup(pairs)
        gates = dict(zip(GATES, (numeric, state, paired, audit)))
        verdict = "reject" if False in gates.values() else "pass" if all(gates.values()) else "inconclusive"
        return Score(task_id, "npu", gates, speedup, verdict)

    @staticmethod
    def summarize(scores: Sequence[Score]):
        summary = {}
        for track in ("virtual", "npu"):
            rows = [s for s in scores if s.track == track]
            eligible = [s.speedup for s in rows if s.verdict in ("pass", "prediction") and s.speedup]
            summary[track] = {
                "tasks": len(rows), "passed": sum(s.verdict == "pass" for s in rows),
                "eligible": len(eligible), "rejected": sum(s.verdict == "reject" for s in rows),
                "geomean_speedup": exp(sum(map(log, eligible)) / len(eligible)) if eligible else None,
            }
        return summary
