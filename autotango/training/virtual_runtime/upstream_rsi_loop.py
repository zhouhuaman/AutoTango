"""V1.5 Upstream Framework RSI Loop for MindSpeed-LLM and TorchTitan-NPU (AutoTango v4.3).

Drives multi-generation dynamic patch evolution over real upstream Qwen3-4B training steps
using ``VirtualAscendProfiler`` hotspot attribution, ``TrainingHGR`` 4-channel retrieval,
5D ``ParetoMapElites`` archiving, strict fixed-workload and numerical/runtime veto gates,
episode/lesson consolidation, 36-layer full-depth smoke verification, HCCL Tuner JSON
emission, and hardware-ready patch recipe/invocation export.

Strictly isolated at virtual evidence level ``V1.5`` (``verified_npu=False``, ``V2=0``).
Importing this module never imports ``torch`` or upstream frameworks at top level.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from os import PathLike
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from autotango import ensure_safe_write_path, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import TrainingIngestor, load_lessons, load_profile
from autotango.training.archive import ParetoMapElites
from autotango.training.contracts import (
    Episode,
    FSIR,
    Issue,
    Layer,
    Lesson,
    Metrics,
    Op,
    Profile,
    Query,
    Result,
    TrainingGenome,
    VM,
    digest,
    encode,
    fsir_id,
)
from autotango.training.hccl_vm_ext import MAX_UINT32_BYTES, emit_tuner, simulate_tuner_first_hit
from autotango.training.memory import TrainingKnowledgeConsolidator, TrainingLTM, TrainingSTM
from autotango.training.ports import Calibration, Candidate, RunContext
from autotango.training.session import adapter as get_fsir_adapter
from autotango.training.storage import safe_payload
from autotango.training.topology import builtin_topology

from .contracts import (
    EventTape,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualProfileReport,
)
from .op_lut import HardwareOpLUT
from .virtual_profiler import VirtualAscendProfiler

SCHEMA_VERSION = "autotango.upstream_rsi.v4_3"

_FRAMEWORK_SPECS: Dict[str, Dict[str, Any]] = {
    "mindspeed-llm": {
        "module": ".upstream_mindspeed_llm",
        "fsir_framework": "mindspeed",
        "profile_id": "ms_v3_moe",
        "topology_id": "a5_16",
        "default_patches": (
            "rmsnorm",
            "rope",
            "swiglu",
            "attention",
            "varlen",
            "chunk_loss",
            "overlap",
            "checkpoint",
        ),
    },
    "torchtitan-npu": {
        "module": ".upstream_torchtitan_npu",
        "fsir_framework": "torchtitan_npu",
        "profile_id": "tt_v4_graph",
        "topology_id": "a5_16",
        "default_patches": (
            "rmsnorm",
            "rope",
            "swiglu",
            "chunk_loss",
            "overlap",
            "checkpoint",
        ),
    },
}

_CANONICAL_PATCH_ORDER: Tuple[str, ...] = (
    "rmsnorm",
    "rope",
    "swiglu",
    "attention",
    "varlen",
    "chunk_loss",
    "overlap",
    "checkpoint",
)

_COMPUTE_FUSION_PATCHES = frozenset({"rmsnorm", "rope", "swiglu", "attention", "varlen"})
_MEMORY_PATCHES = frozenset({"chunk_loss", "checkpoint"})

_PATCH_LAYER_MAP: Dict[str, Layer] = {
    "rmsnorm": "kir",
    "rope": "kir",
    "swiglu": "kir",
    "attention": "kir",
    "varlen": "kir",
    "chunk_loss": "sched",
    "overlap": "comm",
    "checkpoint": "sched",
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_TMP_ABS_PATH_RE = re.compile(r"/(?:tmp|opt|etc|mnt|Volumes)/[^\s`'\"<>)\]]+")
_WIN_ABS_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s`'\"<>)\]]+")
_SECRET_WORD_RE = re.compile(
    r"(?i)(?:bearer\s+\S+|private\s+key|ssh-(?:rsa|ed25519)|"
    r"(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|authorization)\s*[:=]?)"
)


def _clean_string(text: str) -> str:
    """Scrub control characters, host paths, emails/decorators, and secret keywords."""
    if not text:
        return ""
    s = text.replace("\r\n", " ; ").replace("\n", " ; ").replace("\r", " ; ").replace("\t", " ")
    s = _CONTROL_CHARS_RE.sub(" ", s)
    s = sanitize_text(s)
    s = _TMP_ABS_PATH_RE.sub("<REL_PATH>", s)
    s = _WIN_ABS_PATH_RE.sub("<REL_PATH>", s)
    if "@" in s:
        s = s.replace("@", " at ")
    if ".." in s:
        s = re.sub(r"(?:^|/)\.\.(?:/|$)", "/", s)
        s = s.replace("..", ".")
    if _SECRET_WORD_RE.search(s):
        s = _SECRET_WORD_RE.sub("<REDACTED>", s)
    s = sanitize_text(s)
    return s


def _to_safe_json(value: Any) -> Any:
    """Recursively normalize a value into pure JSON-native primitives passing ``safe_payload``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite float in JSON payload: {value!r}")
        return fval
    if isinstance(value, str):
        return _clean_string(value)
    if isinstance(value, Path):
        return _clean_string(value.name)
    if isinstance(value, Mapping):
        return {_clean_string(str(k)): _to_safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [_to_safe_json(item) for item in seq]
    return _to_safe_json(encode(value))


def _atomic_write_json(target: Path, allowed_root: Path, payload: Any) -> None:
    """Verify ``safe_payload`` and atomically write formatted UTF-8 JSON under ``allowed_root``."""
    checked_path = ensure_safe_write_path(target, allowed_root)
    if checked_path.exists() and checked_path.is_symlink():
        raise PermissionError("refusing to overwrite symlink JSON target")
    checked_path.parent.mkdir(parents=True, exist_ok=True)
    if checked_path.parent.is_symlink():
        raise PermissionError("refusing to write inside symlink parent directory")
    clean_obj = safe_payload(_to_safe_json(payload))
    encoded = (json.dumps(clean_obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=checked_path.parent, delete=False) as tmp_f:
        try:
            tmp_f.write(encoded)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
            os.replace(tmp_f.name, checked_path)
        finally:
            Path(tmp_f.name).unlink(missing_ok=True)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _prepare_output_dir(framework: str, out_dir: Union[str, PathLike[str]]) -> Tuple[Path, Path]:
    if not isinstance(out_dir, (str, PathLike)) or not str(out_dir).strip():
        raise ValueError("out_dir must be a non-empty path")
    raw_root = Path(out_dir)
    if raw_root.exists() and raw_root.is_symlink():
        raise PermissionError("out_dir must not be a symlink")
    raw_root.mkdir(parents=True, exist_ok=True)
    resolved_root = raw_root.resolve()
    candidate_dir = raw_root / framework
    if candidate_dir.exists() and candidate_dir.is_symlink():
        raise PermissionError("framework output directory must not be a symlink")
    fw_dir = ensure_safe_write_path(candidate_dir, resolved_root)
    fw_dir.mkdir(parents=True, exist_ok=True)
    return resolved_root, fw_dir


def _load_bridge(framework: str) -> Tuple[Optional[Any], str]:
    """Lazily resolve ``upstream_mindspeed_llm`` or ``upstream_torchtitan_npu`` without top-level torch."""
    spec = _FRAMEWORK_SPECS[framework]
    try:
        mod = importlib.import_module(spec["module"], __package__)
    except (ModuleNotFoundError, ImportError) as exc:
        return None, _clean_string(f"upstream bridge import unavailable: {exc.name or type(exc).__name__}")

    avail_fn = getattr(mod, "available", None)
    if not callable(avail_fn):
        return None, "upstream bridge missing callable available()"
    try:
        is_avail = bool(avail_fn())
    except (ModuleNotFoundError, ImportError, OSError) as exc:
        return None, _clean_string(f"upstream runtime unavailable: {type(exc).__name__}")
    if not is_avail:
        return None, "upstream repository mount or runtime dependencies unavailable"
    return mod, "ready"


def canonicalize_patches(
    patches: Iterable[str],
    allowed: Sequence[str],
    *,
    auto_imply: bool = True,
) -> Tuple[str, ...]:
    """Return canonical deduplicated patch tuple respecting ``allowed`` and ``varlen -> attention``."""
    allowed_set = set(allowed)
    chosen: Set[str] = {str(p) for p in patches if str(p) in allowed_set}
    if auto_imply and "varlen" in chosen and "attention" in allowed_set:
        chosen.add("attention")
    rank_map = {name: idx for idx, name in enumerate(_CANONICAL_PATCH_ORDER)}
    extra_base = len(_CANONICAL_PATCH_ORDER)
    allowed_idx = {name: extra_base + idx for idx, name in enumerate(allowed)}
    return tuple(
        sorted(chosen, key=lambda p: (rank_map.get(p, allowed_idx.get(p, 999)), p))
    )


def _serialize_profile(report: VirtualProfileReport) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convert ``VirtualProfileReport`` into JSON-native profile + exact hotspots dicts."""
    bn = report.bottlenecks
    hotspots: Dict[str, Any] = {
        "hot_ops": [[str(name), round(float(ms), 6)] for name, ms in bn.hot_ops],
        "exposed_segments": [[str(name), round(float(ms), 6)] for name, ms in bn.exposed_segments],
        "implicit_syncs": [str(s) for s in bn.implicit_syncs],
        "silent_fallbacks": [str(s) for s in bn.silent_fallbacks],
    }
    mem = report.memory
    profile_dict: Dict[str, Any] = {
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
        "step_time_ms": round(float(report.step_time_ms), 6),
        "compute_ms": round(float(report.compute_ms), 6),
        "exposed_comm_ms": round(float(report.exposed_comm_ms), 6),
        "overlapped_comm_ms": round(float(report.overlapped_comm_ms), 6),
        "comm_overlap_ratio": round(float(report.comm_overlap_ratio), 6),
        "host_bound_ms": round(float(report.host_bound_ms), 6),
        "bubble_ms": round(float(report.bubble_ms), 6),
        "op_count": int(report.op_count),
        "comm_count": int(report.comm_count),
        "fused_hits": int(report.fused_hits),
        "fusion_hit_rate": round(float(report.fusion_hit_rate), 6),
        "steps": int(report.steps),
        "metadata_reads": int(report.metadata_reads),
        "memory": {
            "peak_allocated_bytes": int(mem.peak_allocated_bytes),
            "peak_reserved_bytes": int(mem.peak_reserved_bytes),
            "fragmentation_ratio": round(float(mem.fragmentation_ratio), 6),
            "oom": bool(mem.oom),
            "phase_peaks": {str(k): int(v) for k, v in mem.phase_peaks.items()},
        },
        "bottlenecks": hotspots,
        "per_step": _to_safe_json(report.info.get("per_step", [])),
    }
    return _to_safe_json(profile_dict), _to_safe_json(hotspots)


def _estimate_useful_flops_per_rank(param_count: int, layers: int, seq_len: int) -> int:
    """Fixed causal training forward+backward useful FLOPs per rank (batch=1) for MFU normalization."""
    # Qwen3-4B geometry: hidden=2560, heads=32, head_dim=128 -> attention 4*B*H*S^2*D fwd + 8*B*H*S^2*D bwd
    dense_flops = 6 * max(1, int(param_count)) * max(1, int(seq_len))
    attn_quad_flops = 12 * max(1, int(layers)) * 32 * 128 * (max(1, int(seq_len)) ** 2)
    return dense_flops + attn_quad_flops


def _profile_to_pareto_metrics(
    report: VirtualProfileReport,
    useful_flops_per_rank: int,
    peak_flops_s: int = 320_000_000_000_000,
) -> Metrics:
    """Project a ``VirtualProfileReport`` onto 5D ``autotango.training.contracts.Metrics``."""
    step_ms = max(1e-6, float(report.step_time_ms))
    step_ns = max(1, int(round(step_ms * 1_000_000.0)))
    raw_mfu = (float(useful_flops_per_rank) * 1_000_000_000.0) / (float(step_ns) * float(max(1, peak_flops_s)))
    mfu = min(1.0, max(0.0, round(raw_mfu, 6)))
    peak_hbm = int(report.memory.peak_allocated_bytes)
    if peak_hbm <= 0:
        peak_hbm = max(0, int(report.memory.peak_reserved_bytes))
    raw_bubble = max(0.0, float(report.bubble_ms)) / step_ms
    # Sub-2% single-rank launch spacing without implicit syncs is not a pipeline stall (pp=1).
    bubble_ratio = (
        0.0
        if (raw_bubble < 0.02 and not report.bottlenecks.implicit_syncs)
        else min(1.0, round(raw_bubble, 6))
    )
    comm_exposed_ratio = min(1.0, max(0.0, round(float(report.exposed_comm_ms) / step_ms, 6)))
    return Metrics(
        mfu=mfu,
        step_ns=step_ns,
        peak_hbm_bytes=peak_hbm,
        bubble_ratio=bubble_ratio,
        comm_exposed_ratio=comm_exposed_ratio,
    )


@lru_cache(maxsize=1)
def _cached_seed_knowledge() -> Tuple[Tuple[Any, ...], Tuple[Lesson, ...], KIRKnowledgeBase]:
    """Load immutable training atoms, lessons, and KIR knowledge base once per process."""
    atoms = tuple(TrainingIngestor().ingest(None))
    lessons = tuple(load_lessons())
    kir = KIRKnowledgeBase.load_or_default()
    return atoms, lessons, kir


@lru_cache(maxsize=4)
def _cached_profile_and_topology(profile_id: str, topology_id: str) -> Tuple[Profile, Any]:
    return load_profile(profile_id), builtin_topology(topology_id)


def _build_training_hgr_and_context(
    framework: str,
    run_id: str,
) -> Tuple[TrainingHGR, FSIR, RunContext, Profile]:
    """Initialize ``TrainingHGR`` from bundled seeds alongside a canonical FSIR and ``RunContext``."""
    spec = _FRAMEWORK_SPECS[framework]
    atoms, lessons, kir = _cached_seed_knowledge()
    hgr = TrainingHGR(atoms, lessons, kir)

    profile, topology = _cached_profile_and_topology(spec["profile_id"], spec["topology_id"])
    cal = Calibration("raw", {}, None)
    context_id = digest([framework, profile.id, topology.topology_id, "v4.3-upstream-v15"])
    ctx = RunContext(
        run_id=run_id,
        trial_id=f"{run_id}-g0-c0",
        context_id=context_id,
        profile=profile,
        topology=topology,
        calibration=cal,
        seed=17,
        backend="python",
    )
    base_fsir = get_fsir_adapter(spec["fsir_framework"]).normalize({}, ctx)
    return hgr, base_fsir, ctx, profile


def _fsir_for_patches(base_fsir: FSIR, patches: Tuple[str, ...]) -> FSIR:
    """Create a distinct deterministic ``FSIR`` preserving ``behavior_cell`` for ``ParetoMapElites``."""
    pass_tags = tuple(f"upstream.patch.{p}" for p in patches)
    sched = base_fsir.sched
    opts = base_fsir.options
    if "checkpoint" in patches:
        sched = replace(sched, recompute="selective")
    if "varlen" in patches:
        opts = replace(opts, routing_bucket="thd_varlen_s4")
    return replace(
        base_fsir,
        sched=sched,
        graph=replace(base_fsir.graph, passes=pass_tags),
        options=opts,
    )


def _analyze_hotspots_and_retrieve(
    report: VirtualProfileReport,
    parent_patches: Tuple[str, ...],
    available_patches: Tuple[str, ...],
    world_size: int,
    hgr: TrainingHGR,
    ctx: RunContext,
    fsir_framework: str,
    dead_ends: Tuple[str, ...],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Score unapplied patches from ``VirtualAscendProfiler`` hotspots and ``TrainingHGR`` hits."""
    active = set(parent_patches)
    avail = set(available_patches)
    step_ms = max(1e-6, float(report.step_time_ms))
    comp_ms = max(1e-6, float(report.compute_ms))

    urgency: Dict[str, float] = {p: 0.0 for p in available_patches if p not in active}
    if "overlap" in urgency and world_size < 2:
        urgency.pop("overlap", None)

    hot_ops_lower = [(name.lower(), max(0.0, float(ms))) for name, ms in report.bottlenecks.hot_ops]
    hot_sum = sum(ms for _, ms in hot_ops_lower) or comp_ms

    def _kw_share(keywords: Tuple[str, ...]) -> float:
        matched = sum(ms for name, ms in hot_ops_lower if any(k in name for k in keywords))
        return min(1.0, matched / max(1e-6, hot_sum))

    rms_share = _kw_share(("pow", "rsqrt", "mean", "rms_norm", "rmsnorm", "layer_norm"))
    rope_share = _kw_share(("cat", "sin", "cos", "rotary", "rope", "slice", "neg"))
    swiglu_share = _kw_share(("silu", "swiglu", "sigmoid", "chunk", "mul"))
    attn_share = _kw_share(("softmax", "bmm", "masked_fill", "sdpa", "attention", "matmul", "mm"))
    loss_share = _kw_share(("cross_entropy", "nll_loss", "log_softmax", "linear", "mm", "matmul"))

    unfused_factor = 1.0 - min(1.0, max(0.0, float(report.fusion_hit_rate)))
    if "rmsnorm" in urgency:
        urgency["rmsnorm"] = 36.0 * unfused_factor + 45.0 * rms_share + 12.0
    if "swiglu" in urgency:
        urgency["swiglu"] = 35.0 * unfused_factor + 48.0 * swiglu_share + 11.5
    if "rope" in urgency:
        urgency["rope"] = 34.0 * unfused_factor + 44.0 * rope_share + 11.0
    if "attention" in urgency:
        urgency["attention"] = 38.0 * unfused_factor + 52.0 * attn_share + 13.0
    if "varlen" in urgency:
        attn_ready = 1.15 if ("attention" in active or "attention" in avail) else 0.8
        urgency["varlen"] = (30.0 * unfused_factor + 46.0 * attn_share + 9.5) * attn_ready

    exposed_share = max(0.0, float(report.exposed_comm_ms)) / step_ms
    if "overlap" in urgency:
        urgency["overlap"] = (
            28.0 + 95.0 * exposed_share + 22.0 * (1.0 - float(report.comm_overlap_ratio))
            if (report.exposed_comm_ms > 0.0 or report.comm_count > 0)
            else 14.0
        )

    peak_gib = float(report.memory.peak_allocated_bytes) / float(1 << 30)
    frag = float(report.memory.fragmentation_ratio)
    if "chunk_loss" in urgency:
        urgency["chunk_loss"] = 18.0 + 28.0 * loss_share + 16.0 * min(2.0, peak_gib) + 12.0 * frag
    if "checkpoint" in urgency:
        urgency["checkpoint"] = 12.0 + 24.0 * min(2.5, peak_gib) + 18.0 * frag

    # Synthesize dynamic HGR Query directly from active profiler bottlenecks.
    terms: List[str] = [name for name, _ in report.bottlenecks.hot_ops[:6]]
    signals: List[str] = []
    if any(p in urgency for p in ("rmsnorm", "rope", "swiglu", "attention")):
        terms.extend(["fuse", "launch", "megakernel"])
        signals.append("T01")
    if "varlen" in urgency or ("attention" in urgency and attn_share >= 0.15):
        terms.extend(["varlen", "thd", "flash_attention", "reset_attention_mask"])
        signals.append("T03")
    if "overlap" in urgency and (exposed_share > 0.01 or report.comm_overlap_ratio < 0.5):
        terms.extend(["overlap", "reduce_scatter", "allgather", "distributed_optimizer"])
        signals.extend(["comm_exposed", "T01"])
    if any(p in urgency for p in ("chunk_loss", "checkpoint")):
        terms.extend(["hbm", "recompute", "selective", "activation"])
        signals.extend(["hbm_pressure", "T06"])
    if not terms:
        terms.append("fuse")
    if not signals:
        signals.append("T01")

    clean_dead = tuple(
        d for d in dead_ends if re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", d)
    )[:16]
    query = Query(
        framework=fsir_framework,
        profile=ctx.profile.id,
        layer=None,
        terms=tuple(dict.fromkeys(terms)),
        signals=tuple(dict.fromkeys(signals)),
        dead_ends=clean_dead,
        top_k=6,
    )
    retrieval = hgr.retrieve(query, ctx)

    # Boost patch urgency from retrieved 4-channel TrainingHGR hits.
    for hit in retrieval.hits:
        aid_upper = hit.atom_id.upper()
        w = float(hit.score) * 18.0 + float(hit.ucb) * 8.0
        if hit.layer == "kir" or any(k in aid_upper for k in ("FUSE", "TILE", "SWIGLU", "ROPE", "NORM", "GEMM")):
            for p in ("rmsnorm", "rope", "swiglu", "attention"):
                if p in urgency:
                    urgency[p] += w
        if any(k in aid_upper for k in ("THD", "TND", "PACKED", "VARLEN", "ATTN", "FLASH")):
            for p in ("attention", "varlen"):
                if p in urgency:
                    urgency[p] += w * 1.1
        if hit.layer in ("comm", "graph") or any(
            k in aid_upper for k in ("OVERLAP", "DIST-OPT", "REDUCE", "HCCL", "BUCKET")
        ):
            if "overlap" in urgency:
                urgency["overlap"] += w * 1.15
        if hit.layer == "sched" or any(
            k in aid_upper for k in ("RECOMP", "MEMORY", "HBM", "SWAP", "AC", "VOPT")
        ):
            for p in ("chunk_loss", "checkpoint"):
                if p in urgency:
                    urgency[p] += w * 0.9

    hgr_summary: Dict[str, Any] = {
        "query": {
            "framework": query.framework,
            "profile": query.profile,
            "terms": list(query.terms),
            "signals": list(query.signals),
            "dead_ends": list(query.dead_ends),
            "top_k": query.top_k,
        },
        "diversity": round(float(retrieval.diversity), 6),
        "latency_ns": int(retrieval.latency_ns),
        "guard_ids": list(retrieval.guard_ids),
        "hits": [
            {
                "atom_id": h.atom_id,
                "layer": h.layer,
                "score": round(float(h.score), 6),
                "bm25f": round(float(h.bm25f), 6),
                "hw_cosine": round(float(h.hw_cosine), 6),
                "ucb": round(float(h.ucb), 6),
                "coupling": round(float(h.coupling), 6),
                "maturity": h.maturity,
                "lesson_ids": list(h.lesson_ids),
            }
            for h in retrieval.hits
        ],
        "patch_priorities": [
            [p, round(sc, 4)]
            for p, sc in sorted(urgency.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }
    return urgency, _to_safe_json(hgr_summary)


def _propose_generation_candidates(
    gen_idx: int,
    total_generations: int,
    parent_patches: Tuple[str, ...],
    available_patches: Tuple[str, ...],
    urgency: Dict[str, float],
    visited: Set[Tuple[str, ...]],
    banned_patches: Set[str],
    isolation_queue: List[Tuple[str, ...]],
    world_size: int,
) -> List[Tuple[Tuple[str, ...], str]]:
    """Propose 2..3 distinct HGR-prioritized patch sets for generation ``gen_idx``."""
    usable = [
        p
        for p in available_patches
        if p not in banned_patches and not (p == "overlap" and world_size < 2)
    ]
    if "attention" in banned_patches and "varlen" in usable:
        usable.remove("varlen")

    proposals: List[Tuple[Tuple[str, ...], str]] = []

    def _add(raw_patches: Iterable[str], operator_tag: str) -> None:
        clean = [p for p in raw_patches if p in usable]
        if "varlen" in clean and "attention" in available_patches and "attention" not in usable:
            return
        canon = canonicalize_patches(clean, usable, auto_imply=True)
        if not canon or canon in visited or any(canon == existing for existing, _ in proposals):
            return
        proposals.append((canon, operator_tag))

    # 1. Drain any fault-isolation probes queued from an earlier multi-patch veto.
    while isolation_queue and len(proposals) < 2:
        probe = isolation_queue.pop(0)
        if not any(p in banned_patches for p in probe):
            _add(probe, "fault_isolation_probe")

    ranked_unapplied = [
        p
        for p, _ in sorted(urgency.items(), key=lambda kv: (-kv[1], _CANONICAL_PATCH_ORDER.index(kv[0]) if kv[0] in _CANONICAL_PATCH_ORDER else 99))
        if p in usable and p not in parent_patches
    ]
    ranked_compute = [p for p in ranked_unapplied if p in _COMPUTE_FUSION_PATCHES]
    ranked_fast = [p for p in ranked_unapplied if p not in _MEMORY_PATCHES]
    all_fast_usable = [p for p in usable if p not in _MEMORY_PATCHES]

    if total_generations == 1:
        _add([*parent_patches, *all_fast_usable], "hgr_fast_synergy")
        if ranked_compute:
            _add([ranked_compute[0]], "hgr_single_hotspot_ablation")
        _add(usable, "hgr_memory_pareto_synergy")
    elif gen_idx == 1:
        # Stage 1: primary compute kernel bundle (up to 3 core fusions) + comm overlap axis + single-op ablation.
        core_compute = [p for p in ranked_compute if p != "varlen"][:3] or ranked_compute[:2]
        if core_compute:
            _add([*parent_patches, *core_compute], "hgr_compute_fusion_bundle")
        if "overlap" in usable:
            _add(["overlap"], "hgr_comm_overlap_axis")
        if ranked_compute:
            _add([ranked_compute[0]], "hgr_single_kernel_probe")
        if len(proposals) < 2 and "chunk_loss" in usable:
            _add(["chunk_loss"], "hgr_chunk_loss_axis")
    elif gen_idx == 2:
        # Stage 2: cross-layer composition of parent compute fusions + overlap (+ attention/chunk_loss),
        # plus an un-overlapped single-hotspot ablation to test strict 5D Pareto dominance filtering.
        stage2_fast = list(parent_patches)
        for p in ranked_fast:
            if p == "varlen" and total_generations >= 3 and len(stage2_fast) >= 3:
                continue
            if p not in stage2_fast:
                stage2_fast.append(p)
        _add(stage2_fast, "hgr_compute_comm_synergy")
        if "chunk_loss" in usable:
            _add([*stage2_fast, "chunk_loss"], "hgr_chunk_loss_fusion_synergy")
        # Evaluate an unvisited single compute kernel ablation against the synergy frontier.
        for single_p in [p for p in usable if p in _COMPUTE_FUSION_PATCHES]:
            if len(proposals) >= 3:
                break
            _add([single_p], "hgr_ablation_dominance_check")
    else:
        # Stage 3+: complete throughput synergy (incl. varlen) + full memory-Pareto synergy (chunk_loss + checkpoint).
        _add([*parent_patches, *all_fast_usable], "hgr_full_throughput_synergy")
        if "chunk_loss" in usable:
            _add([*all_fast_usable, "chunk_loss"], "hgr_throughput_chunk_loss_pareto")
        if "checkpoint" in usable:
            _add([*all_fast_usable, *([p for p in ("chunk_loss", "checkpoint") if p in usable])], "hgr_min_hbm_pareto_synergy")
            _add([*all_fast_usable, "checkpoint"], "hgr_checkpoint_speed_tradeoff")

    # Fallback expansion if proposals < 2 and novel subsets of usable remain.
    if len(proposals) < 2:
        for p in usable:
            if len(proposals) >= 3:
                break
            _add([*parent_patches, p], f"hgr_incremental_{p}")
    if len(proposals) < 2:
        for p in usable:
            if len(proposals) >= 3:
                break
            _add([p], f"hgr_singleton_{p}")
    if not proposals:
        _add(usable, "hgr_complete_usable_bundle")

    if gen_idx >= 2 and ranked_unapplied:
        # Leave room for the highest-ranking novel incremental edit, even
        # when the full bundle was already tested by the preceding generation.
        for flag in ranked_unapplied:
            before = len(proposals)
            _add([*parent_patches, flag], "hgr_incremental_" + flag)
            if len(proposals) > before:
                proposals.insert(1, proposals.pop())
                break
    return proposals[:3]


def _run_tiny_gate_cached(
    bridge: Any,
    patches: Tuple[str, ...],
    cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> Dict[str, Any]:
    if patches in cache:
        return cache[patches]
    try:
        raw = bridge.tiny_gate(tuple(patches), corrupt=False)
        if not isinstance(raw, Mapping):
            raise TypeError("tiny_gate must return a JSON mapping")
        res = _to_safe_json(dict(raw))
    except Exception as exc:
        res = {
            "passed": False,
            "loss_diff": None,
            "grad_diff": None,
            "update_diff": None,
            "error": _clean_string(f"{type(exc).__name__}: {exc}"),
        }
    cache[patches] = res
    return res


def _check_tiny_gate_valid(tiny_res: Mapping[str, Any]) -> Tuple[bool, str]:
    if not bool(tiny_res.get("passed", False)):
        return False, _clean_string(str(tiny_res.get("error") or tiny_res.get("detail") or "tiny_gate passed=False"))
    loss_d = tiny_res.get("loss_diff")
    grad_d = tiny_res.get("grad_diff", tiny_res.get("grad_max_diff"))
    upd_d = tiny_res.get("update_diff", tiny_res.get("update_max_diff"))
    for label, val in (("loss_diff", loss_d), ("grad_diff", grad_d), ("update_diff", upd_d)):
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, f"tiny_gate missing numeric {label}"
        if not math.isfinite(float(val)) or float(val) < 0.0:
            return False, f"tiny_gate invalid {label}={val!r}"
    return True, "ok"


def _evaluate_vetoes(
    patches: Tuple[str, ...],
    tape: EventTape,
    info: Mapping[str, Any],
    report: VirtualProfileReport,
    tiny_res: Optional[Mapping[str, Any]],
    *,
    expected_layers: int,
    expected_seq_len: int,
    expected_world_size: int,
    baseline_info: Optional[Mapping[str, Any]],
    require_same_param_count: bool = True,
) -> Tuple[List[str], List[Issue], Set[str]]:
    """Run all V1.5 runtime, workload, patch-application, and numerical veto gates."""
    reasons: List[str] = []
    issues: List[Issue] = []
    missing_patches: Set[str] = set()

    # 1. Fixed workload & model identity check.
    got_layers = info.get("layers")
    got_seq = info.get("seq_len")
    got_ws = info.get("world_size")
    got_params = info.get("param_count")
    if (
        got_layers != expected_layers
        or got_seq != expected_seq_len
        or got_ws != expected_world_size
        or isinstance(got_params, bool)
        or not isinstance(got_params, int)
        or got_params <= 0
    ):
        reasons.append(
            f"workload_mismatch: expected (layers={expected_layers}, seq_len={expected_seq_len}, "
            f"world_size={expected_world_size}), got (layers={got_layers}, seq_len={got_seq}, "
            f"world_size={got_ws}, param_count={got_params})"
        )
        issues.append(Issue("WORKLOAD_CHANGED", "sched", "fixed_workload_geometry", ("workload",), (), None))
    elif baseline_info is not None:
        base_mod = baseline_info.get("model_module")
        base_cls = baseline_info.get("model_class")
        base_params = int(baseline_info.get("param_count", 0))
        if info.get("model_module") != base_mod or info.get("model_class") != base_cls:
            reasons.append("workload_mismatch: model_module or model_class drifted from baseline")
            issues.append(Issue("WORKLOAD_CHANGED", "sched", "fixed_model_class", ("model",), (), None))
        if require_same_param_count and got_params != base_params:
            reasons.append(f"workload_mismatch: param_count={got_params} != baseline={base_params}")
            issues.append(Issue("WORKLOAD_CHANGED", "sched", "fixed_param_count", ("params",), (), None))
        elif not require_same_param_count and expected_layers > int(baseline_info.get("layers", 0)) and got_params <= base_params:
            reasons.append(
                f"workload_mismatch: full_depth layers={expected_layers} param_count={got_params} "
                f"did not scale above baseline={base_params}"
            )
            issues.append(Issue("WORKLOAD_CHANGED", "sched", "full_depth_param_scaling", ("params",), (), None))

    # 2. Anti-inflation check (forbid fake tape.info["graph"] host launch discount or empty op tape).
    if bool(tape.info.get("graph", False)) or "graph" in str(tape.info.get("mode", "")).lower():
        reasons.append("inflated_credit: forbidden tape.info graph flag detected")
        issues.append(Issue("CAPABILITY", "graph", "no_inflated_graph_credit", ("tape",), (), None))
    if report.op_count <= 0 or not math.isfinite(report.step_time_ms) or report.step_time_ms <= 0.0:
        reasons.append("invalid_profile: zero op_count or non-positive step_time_ms")
        issues.append(Issue("CAPABILITY", "kir", "nonempty_virtual_step", ("tape",), (), None))

    # 3. Missing applied patch check.
    raw_applied = info.get("applied")
    applied_set = {str(x) for x in raw_applied} if isinstance(raw_applied, (list, tuple, set)) else set()
    missing = sorted(set(patches) - applied_set)
    if missing:
        missing_patches.update(missing)
        reasons.append(f"missing_applied: patches not active in info.applied [{', '.join(missing)}]")
        primary_lyr = _PATCH_LAYER_MAP.get(missing[0], "kir")
        issues.append(Issue("CAPABILITY", primary_lyr, "patch_applied_active", tuple(missing), (), None))

    # 4. HBM OOM veto.
    if report.memory.oom:
        reasons.append(
            f"oom: peak_reserved_bytes={report.memory.peak_reserved_bytes} exceeded virtual HBM capacity"
        )
        issues.append(Issue("OOM", "sched", "virtual_hbm_capacity", ("memory",), (), None))

    # 5. Implicit host-device sync veto.
    if report.bottlenecks.implicit_syncs:
        preview = ", ".join(report.bottlenecks.implicit_syncs[:3])
        reasons.append(f"implicit_sync: [{preview}]")
        issues.append(Issue("CAPABILITY", "graph", "no_implicit_host_sync", ("sync",), (), None))

    # 6. Silent eager fallback veto.
    if report.bottlenecks.silent_fallbacks:
        preview = ", ".join(report.bottlenecks.silent_fallbacks[:3])
        reasons.append(f"silent_fallback: [{preview}]")
        issues.append(Issue("CAPABILITY", "kir", "no_silent_eager_fallback", ("fallback",), (), None))

    # 7. Tiny numerical equivalence gate veto.
    if tiny_res is not None:
        tiny_ok, tiny_msg = _check_tiny_gate_valid(tiny_res)
        if not tiny_ok:
            reasons.append(f"numerical_gate: {tiny_msg}")
            issues.append(Issue("PRECISION_OVERFLOW", "kir", "tiny_numerical_gate", ("tiny_gate",), (), None))

    return [_clean_string(r) for r in reasons], issues, missing_patches


def _build_hccl_tuner_bundle(
    tape: EventTape,
    profile: Profile,
    world_size: int,
    param_count: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Derive conflict-free ``hccl_tuner_config.json`` from observed ``VirtualCommEvent`` payloads."""
    comm_events = [
        ev for ev in tape.events if isinstance(ev, VirtualCommEvent) and ev.step >= 1 and ev.nbytes > 0
    ]
    if not comm_events:
        comm_events = [
            ev for ev in tape.events if isinstance(ev, VirtualCommEvent) and ev.nbytes > 0
        ]

    is_pow2 = world_size >= 2 and (world_size & (world_size - 1)) == 0
    default_alg = "hd" if is_pow2 else "ring"

    seen_buckets: Set[Tuple[str, int]] = set()
    ops: List[Op] = []

    for ev in comm_events:
        low = ev.name.lower().replace("-", "_")
        if "reduce_scatter" in low or "reducescatter" in low:
            kind, red, alg = "reduce_scatter", "sum", default_alg
        elif "all_gather" in low or "allgather" in low:
            kind, red, alg = "allgather", "none", default_alg
        elif "all_to_all_v" in low or "alltoallv" in low:
            kind, red, alg = "alltoallv", "none", "direct"
        elif "all_to_all" in low or "alltoall" in low:
            kind, red, alg = "alltoall", "none", "mesh" if is_pow2 else "direct"
        elif "all_reduce" in low or "allreduce" in low:
            kind, red, alg = "allreduce", "sum", default_alg
        else:
            continue

        # FakeHCCL records the full gathered output. The HCCL tuner matches
        # each sender's input shard. Other collectives use the input bytes.
        eff_bytes = int(ev.nbytes)
        if kind == "allgather":
            peers = len(ev.ranks) or world_size
            if eff_bytes % peers:
                raise ValueError("uneven all-gather payload")
            eff_bytes //= peers
        if kind in ("allgather", "allreduce", "reduce_scatter") and eff_bytes >= 262144:
            alg = "ring"
        if eff_bytes <= 0 or eff_bytes > MAX_UINT32_BYTES:
            continue
        bkey = (kind, eff_bytes)
        if bkey in seen_buckets:
            continue
        seen_buckets.add(bkey)
        ops.append(
            Op(
                id=f"comm_{kind}_{len(ops)}",
                group="dp",
                kind=kind,  # type: ignore[arg-type]
                dtype="bf16",
                reduce=red,  # type: ignore[arg-type]
                bytes=eff_bytes,
                matrix=(),
                algorithm=alg,  # type: ignore[arg-type]
                engine="AIV",
                netlayers=(0,),
                chunks=1,
            )
        )

    # Never synthesize unobserved collective sizes.
    tuner_cfg = emit_tuner(ops, profile)
    eff_ranks = max(2, int(world_size))
    first_hit_ok = bool(ops)
    rule_count = 0
    for op in ops:
        matched, modified, hit_idx = simulate_tuner_first_hit(
            tuner_cfg, op.kind, ranks=eff_ranks, nbytes=op.bytes, dtype=op.dtype
        )
        if not matched or modified <= 0 or hit_idx is None:
            first_hit_ok = False
    for sec in tuner_cfg.get("op_types", {}).values():
        rule_count += len(sec.get("rules", ()))

    clean_cfg = _to_safe_json(tuner_cfg)
    bundle: Dict[str, Any] = {
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
        "tuner_id": digest(clean_cfg),
        "first_hit_verified": bool(first_hit_ok),
        "rule_count": int(rule_count),
        "file": "hccl_tuner_config.json",
        "required_env": {
            "HCCL_ALG_CONFIG_FILE": "hccl_tuner_config.json",
            "HCCL_ALG_TUNER_PLUGIN": "hccl_tuner_example.so",
        },
        "config": clean_cfg,
    }
    return clean_cfg, _to_safe_json(bundle)


def _build_deployment_bundle(
    framework: str,
    bridge: Any,
    winner_patches: Tuple[str, ...],
    world_size: int,
    seq_len: int,
    tuner_id: str,
) -> Dict[str, Any]:
    """Assemble deployable patch recipe/config and hardware invocation without virtual imports."""
    deploy_fn = getattr(bridge, "deployment", None)
    raw_deploy = deploy_fn(tuple(winner_patches)) if callable(deploy_fn) else {}
    if not isinstance(raw_deploy, Mapping):
        raw_deploy = {"detail": str(raw_deploy)}
    clean_bridge_deploy = _to_safe_json(dict(raw_deploy))

    mod_name = getattr(bridge, "__name__", f"autotango.training.virtual_runtime.upstream_{framework.replace('-', '_')}")
    has_hw_step = callable(getattr(bridge, "hardware_step", None))
    ctx_mgr_name: Optional[str] = None
    for attr in ("hardware_patches", "install_patches", "patch_context", "patched_context", "apply_patches"):
        if callable(getattr(bridge, attr, None)):
            ctx_mgr_name = f"{mod_name}:{attr}"
            break

    env_vars: Dict[str, str] = {
        "HCCL_ALG_CONFIG_FILE": "hccl_tuner_config.json",
        "HCCL_ALG_TUNER_PLUGIN": "hccl_tuner_example.so",
        "HCCL_BUFFSIZE": "256",
    }
    if isinstance(clean_bridge_deploy.get("env"), Mapping):
        for k, v in clean_bridge_deploy["env"].items():
            env_vars.setdefault(str(k), str(v))

    patch_py_tuple = "(" + ", ".join(f"'{p}'" for p in winner_patches) + ("," if len(winner_patches) == 1 else "") + ")"

    cli_cmd = (f"torchrun --standalone --nproc-per-node={world_size} "
               "-m autotango.training.upstream_launch --bundle .")

    bridge_inv = clean_bridge_deploy.get("invocation")
    py_inv = (
        f"from {mod_name} import hardware_step ; "
        f"loss = hardware_step(model, tokens, labels, patches={patch_py_tuple}, world_size={world_size})"
    )

    recipe = (
        clean_bridge_deploy.get("recipe")
        or clean_bridge_deploy.get("config")
        or clean_bridge_deploy.get("cli_args")
        or clean_bridge_deploy
    )

    bundle: Dict[str, Any] = {
        "framework": framework,
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
        "hardware_validation": "required",
        "virtual_imports_at_runtime": False,
        "winner_patches": list(winner_patches),
        "hccl_tuner_id": tuner_id,
        "hccl_tuner_file": "hccl_tuner_config.json",
        "env": env_vars,
        "hardware_entrypoint": f"{mod_name}:hardware_step" if has_hw_step else mod_name,
        "hardware_step_available": bool(has_hw_step),
        "patch_context_manager": ctx_mgr_name,
        "recipe": recipe,
        "bridge_deployment": clean_bridge_deploy,
        "invocation": {
            "cli": cli_cmd,
            "python_hardware_step": py_inv,
            "bridge_provided": bridge_inv if bridge_inv is not None else None,
        },
    }
    return _to_safe_json(bundle)


def _format_lesson_records(
    consolidated_lessons: Sequence[Lesson],
    rejections: Sequence[Mapping[str, Any]],
    framework: str,
) -> List[Dict[str, Any]]:
    """Combine ``TrainingKnowledgeConsolidator`` lessons with per-rejection V1.5 diagnostic cards."""
    out: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for les in consolidated_lessons:
        seen_ids.add(les.lesson_id)
        out.append(
            _to_safe_json(
                {
                    "lesson_id": les.lesson_id,
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "status": "draft" if les.status == "validated" else les.status,
                    "pitfall": les.pitfall,
                    "root_cause": les.root_cause,
                    "trigger_condition": les.trigger_condition,
                    "fix": les.fix,
                    "guard": les.guard,
                    "atom_ids": list(les.atom_ids),
                    "evidence_ids": list(les.evidence_ids),
                }
            )
        )

    for idx, rej in enumerate(rejections, start=1):
        reasons = list(rej.get("reasons") or [])
        reason_head = reasons[0] if reasons else str(rej.get("verdict", "rejected"))
        patches_list = list(rej.get("patches") or [])
        lid_num = 500 + (int(digest([framework, patches_list, reason_head])[:6], 16) % 499)
        lid = f"LL-TRAIN-V15-{lid_num:03d}-{idx}"
        if lid in seen_ids:
            continue
        seen_ids.add(lid)
        prof = rej.get("profile") or {}
        step_ms = prof.get("step_time_ms")
        out.append(
            _to_safe_json(
                {
                    "lesson_id": lid,
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "status": "draft",
                    "trial_id": rej.get("trial_id"),
                    "generation": rej.get("generation"),
                    "patches": patches_list,
                    "verdict": rej.get("verdict"),
                    "pitfall": f"Candidate patches {patches_list} rejected ({reason_head})",
                    "root_cause": "; ".join(reasons) if reasons else "Dominated or vetoed during V1.5 virtual step",
                    "trigger_condition": (
                        f"framework={framework}, patches={patches_list}, step_time_ms={step_ms}"
                    ),
                    "fix": (
                        "Exclude vetoed or Pareto-dominated patch subset and retain multi-axis fused+overlap frontier"
                    ),
                    "guard": "guard_v15_upstream_rsi_veto",
                }
            )
        )
    return out


def run_rsi(
    framework: str,
    out_dir: Union[str, PathLike[str]],
    *,
    generations: int = 3,
    layers: int = 2,
    seq_len: int = 1024,
    world_size: int = 8,
    full_depth: bool = True,
) -> Dict[str, Any]:
    """Run V1.5 upstream framework RSI loop for ``'mindspeed-llm'`` or ``'torchtitan-npu'``.

    Writes ``summary.json``, ``metrics.json``, ``generations.json``, Chrome traces
    (``traces/baseline_trace.json``, ``traces/best_trace.json``, and optional 36-layer trace),
    ``negative_tiny_gate.json``, ``hccl_tuner_config.json``, and ``deployment.json`` under
    ``Path(out_dir) / framework`` and returns a JSON-native ``safe_payload``-verified dict.
    """
    if framework not in _FRAMEWORK_SPECS:
        raise ValueError(
            f"framework must be 'mindspeed-llm' or 'torchtitan-npu', got {framework!r}"
        )
    generations = _validate_positive_int(generations, "generations")
    layers = _validate_positive_int(layers, "layers")
    seq_len = _validate_positive_int(seq_len, "seq_len")
    world_size = _validate_positive_int(world_size, "world_size")
    if not isinstance(full_depth, bool):
        raise ValueError(f"full_depth must be a bool, got {full_depth!r}")

    _resolved_root, fw_dir = _prepare_output_dir(framework, out_dir)
    bridge, avail_reason = _load_bridge(framework)
    if bridge is None:
        skipped_summary: Dict[str, Any] = _to_safe_json(
            {
                "schema": SCHEMA_VERSION,
                "framework": framework,
                "status": "skipped",
                "skipped": True,
                "available": False,
                "reason": avail_reason,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "v2_receipts": 0,
                "workload": {
                    "layers": layers,
                    "seq_len": seq_len,
                    "world_size": world_size,
                    "full_depth": full_depth,
                },
                "files": {
                    "summary": "summary.json",
                },
            }
        )
        _atomic_write_json(fw_dir / "summary.json", fw_dir, skipped_summary)
        return safe_payload(skipped_summary)  # type: ignore[return-value]

    spec = _FRAMEWORK_SPECS[framework]
    fsir_fw: str = spec["fsir_framework"]
    raw_patches = getattr(bridge, "PATCHES", spec["default_patches"])
    available_patches: Tuple[str, ...] = tuple(str(p) for p in raw_patches)

    run_id = f"v43-{framework}-l{layers}-s{seq_len}-w{world_size}"
    lut = HardwareOpLUT("Ascend910B2")
    profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)
    hgr, base_fsir, ctx, profile_obj = _build_training_hgr_and_context(framework, run_id)

    stm = TrainingSTM(capacity=64)
    ltm = TrainingLTM()
    consolidator = TrainingKnowledgeConsolidator()
    consolidator.register_fsir(base_fsir)
    archive = ParetoMapElites(seed=17)

    traces_dir = ensure_safe_write_path(fw_dir / "traces", fw_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)

    tiny_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    visited_patches: Set[Tuple[str, ...]] = set()
    banned_patches: Set[str] = set()
    confirmed_good_patches: Set[str] = set()
    isolation_queue: List[Tuple[str, ...]] = []

    all_episodes: List[Episode] = []
    gen_records: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []
    accepted_pool: Dict[str, Dict[str, Any]] = {}  # keyed by fsir_id -> {record, tape, report, patches, metrics}

    # --- Generation 0: Baseline (patches = ()) ---
    base_patches: Tuple[str, ...] = ()
    visited_patches.add(base_patches)
    base_trial_id = f"{run_id}-g0-c0"
    base_tape, raw_base_info = bridge.run_step(
        base_patches, layers=layers, seq_len=seq_len, world_size=world_size
    )
    base_info = _to_safe_json(dict(raw_base_info))
    baseline_trace_rel = "traces/baseline_trace.json"
    base_report = profiler.profile(base_tape, export_trace=fw_dir / baseline_trace_rel)
    base_profile_dict, base_hotspots = _serialize_profile(base_report)
    base_tiny = _run_tiny_gate_cached(bridge, base_patches, tiny_cache)

    base_veto_reasons, base_issues, _ = _evaluate_vetoes(
        base_patches,
        base_tape,
        base_info,
        base_report,
        base_tiny,
        expected_layers=layers,
        expected_seq_len=seq_len,
        expected_world_size=world_size,
        baseline_info=None,
    )
    useful_flops = _estimate_useful_flops_per_rank(
        int(base_info.get("param_count", 1)), layers=layers, seq_len=seq_len
    )
    base_metrics = _profile_to_pareto_metrics(base_report, useful_flops)
    base_metrics_dict = _to_safe_json(encode(base_metrics))

    base_cand_fsir = _fsir_for_patches(base_fsir, base_patches)
    base_fid = consolidator.register_fsir(base_cand_fsir)
    base_genome_fields = dict(
        fsir_id=base_fid,
        parent_ids=(),
        operator="init",
        touched=(),
        seed=17,
        generation=0,
    )
    base_genome = TrainingGenome(genome_id=digest(base_genome_fields), **base_genome_fields)
    base_cand_obj = Candidate(fsir=base_cand_fsir, genome=base_genome)

    if base_veto_reasons:
        base_verdict = "vetoed"
        base_res = Result(
            schema="autotango.result.v1",
            run_id=run_id,
            trial_id=base_trial_id,
            genome_id=base_genome.genome_id,
            fsir_id=base_fid,
            context_id=ctx.context_id,
            level="V1",
            backend="python",
            verdict="reject",
            metrics=None,
            issues=tuple(base_issues) or (Issue("CAPABILITY", "kir", "baseline_veto", (base_trial_id,), (), None),),
            trace_id=None,
            receipt_id=None,
            calibration_id=None,
            vm=VM("skip", "skip", "skip", (), None),
        )
        base_hv_gain = 0.0
    else:
        base_verdict = "accepted"
        archive.set_baseline(base_metrics, level="V1", context_id=ctx.context_id, calibration_id=None)
        base_res = Result(
            schema="autotango.result.v1",
            run_id=run_id,
            trial_id=base_trial_id,
            genome_id=base_genome.genome_id,
            fsir_id=base_fid,
            context_id=ctx.context_id,
            level="V1",
            backend="python",
            verdict="pass",
            metrics=base_metrics,
            issues=(),
            trace_id=None,
            receipt_id=None,
            calibration_id=None,
            vm=VM("skip", "skip", "skip", (), None),
        )
        base_hv_gain = archive.insert(base_cand_obj, base_res)

    archive.record_generation(0, level="V1")
    base_ep = Episode(
        trial_id=base_trial_id,
        run_id=run_id,
        genome=base_genome,
        result=base_res,
        baseline_id=None,
        atom_ids=(),
        lesson_ids=(),
        reward=float(base_hv_gain),
    )
    stm.record(base_ep)
    ltm.record(base_ep, fsir=base_cand_fsir)
    all_episodes.append(base_ep)

    baseline_record: Dict[str, Any] = _to_safe_json(
        {
            "trial_id": base_trial_id,
            "generation": 0,
            "operator": "baseline",
            "patches": [],
            "applied": list(base_info.get("applied") or []),
            "accepted": not bool(base_veto_reasons),
            "verdict": base_verdict,
            "reasons": base_veto_reasons,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "fsir_id": base_fid,
            "hypervolume_gain": round(float(base_hv_gain), 6),
            "metrics": base_metrics_dict,
            "profile": base_profile_dict,
            "hotspots": base_hotspots,
            "tiny_gate": base_tiny,
            "info": base_info,
            "trace_file": baseline_trace_rel,
        }
    )
    if base_veto_reasons:
        rejections.append(baseline_record)
    else:
        accepted_pool[base_fid] = {
            "record": baseline_record,
            "tape": base_tape,
            "report": base_report,
            "patches": base_patches,
            "metrics": base_metrics,
            "genome_id": base_genome.genome_id,
        }

    gen_records.append(
        _to_safe_json(
            {
                "generation": 0,
                "role": "baseline",
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "parent_trial_id": None,
                "parent_patches": [],
                "hgr_retrieval": None,
                "candidates": [baseline_record],
                "accepted_count": 0 if base_veto_reasons else 1,
                "rejected_count": 1 if base_veto_reasons else 0,
            }
        )
    )

    fixed_workload_all_ok = not any(r.startswith("workload_mismatch") for r in base_veto_reasons)
    consolidated_atoms: List[Any] = []
    consolidated_posteriors: List[Any] = []
    consolidated_lessons: List[Lesson] = []

    # --- Generations 1 .. generations: Dynamic Profiler + TrainingHGR Multi-Candidate Search ---
    for gen_idx in range(1, generations + 1):
        if accepted_pool:
            parent_entry = min(
                accepted_pool.values(),
                key=lambda item: (
                    float(item["report"].step_time_ms),
                    int(item["metrics"].peak_hbm_bytes),
                    -len(item["patches"]),
                ),
            )
            parent_report: VirtualProfileReport = parent_entry["report"]
            parent_patches: Tuple[str, ...] = parent_entry["patches"]
            parent_trial_id: str = parent_entry["record"]["trial_id"]
            parent_genome_id: str = parent_entry["genome_id"]
        else:
            parent_report = base_report
            parent_patches = base_patches
            parent_trial_id = base_trial_id
            parent_genome_id = base_genome.genome_id

        dead_ends = tuple(sorted(set(stm.dead_ends(run_id)) | {f"patch.{p}" for p in banned_patches}))
        gen_ctx = replace(ctx, trial_id=f"{run_id}-g{gen_idx}-query")
        urgency, hgr_summary = _analyze_hotspots_and_retrieve(
            parent_report,
            parent_patches,
            available_patches,
            world_size,
            hgr,
            gen_ctx,
            fsir_fw,
            dead_ends,
        )

        proposals = _propose_generation_candidates(
            gen_idx=gen_idx,
            total_generations=generations,
            parent_patches=parent_patches,
            available_patches=available_patches,
            urgency=urgency,
            visited=visited_patches,
            banned_patches=banned_patches,
            isolation_queue=isolation_queue,
            world_size=world_size,
        )

        top_atom_ids = tuple(h["atom_id"] for h in hgr_summary["hits"][:3])
        top_lesson_ids = tuple(
            dict.fromkeys(lid for h in hgr_summary["hits"][:3] for lid in h["lesson_ids"])
        )

        gen_candidates_json: List[Dict[str, Any]] = []
        gen_accepted = 0
        gen_rejected = 0

        for cand_slot, (cand_patches, op_tag) in enumerate(proposals):
            if any(p in banned_patches for p in cand_patches):
                cleaned = canonicalize_patches(
                    [p for p in cand_patches if p not in banned_patches],
                    available_patches,
                    auto_imply=True,
                )
                if not cleaned or cleaned in visited_patches or any(p in banned_patches for p in cleaned):
                    continue
                cand_patches = cleaned
            if cand_patches in visited_patches:
                continue
            visited_patches.add(cand_patches)
            trial_id = f"{run_id}-g{gen_idx}-c{cand_slot}"

            cand_tape: Optional[EventTape] = None
            cand_report: Optional[VirtualProfileReport] = None
            runtime_exc_msg: Optional[str] = None
            try:
                cand_tape, raw_info = bridge.run_step(
                    cand_patches, layers=layers, seq_len=seq_len, world_size=world_size
                )
                cand_info = _to_safe_json(dict(raw_info))
                cand_report = profiler.profile(cand_tape, export_trace=None)
                cand_profile_dict, cand_hotspots = _serialize_profile(cand_report)
            except Exception as exc:
                runtime_exc_msg = _clean_string(f"runtime_error: {type(exc).__name__}: {exc}")
                cand_info = {
                    "patches": list(cand_patches),
                    "applied": [],
                    "layers": layers,
                    "seq_len": seq_len,
                    "world_size": world_size,
                    "error": runtime_exc_msg,
                }
                cand_hotspots = {
                    "hot_ops": [],
                    "exposed_segments": [],
                    "implicit_syncs": [],
                    "silent_fallbacks": [],
                }
                cand_profile_dict = {
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "error": runtime_exc_msg,
                    "bottlenecks": cand_hotspots,
                }

            tiny_res = _run_tiny_gate_cached(bridge, cand_patches, tiny_cache)

            if runtime_exc_msg is not None or cand_tape is None or cand_report is None:
                veto_reasons = [runtime_exc_msg or "runtime_error: step execution failed"]
                veto_issues = [
                    Issue("CAPABILITY", "kir", "runtime_step_exception", (trial_id,), (), None)
                ]
                missing_set: Set[str] = set()
            else:
                veto_reasons, veto_issues, missing_set = _evaluate_vetoes(
                    cand_patches,
                    cand_tape,
                    cand_info,
                    cand_report,
                    tiny_res,
                    expected_layers=layers,
                    expected_seq_len=seq_len,
                    expected_world_size=world_size,
                    baseline_info=base_info,
                )

            if any(r.startswith("workload_mismatch") for r in veto_reasons):
                fixed_workload_all_ok = False

            cand_fsir = _fsir_for_patches(base_fsir, cand_patches)
            cand_fid = consolidator.register_fsir(cand_fsir)
            touched_layers: Tuple[Layer, ...] = tuple(
                dict.fromkeys(_PATCH_LAYER_MAP.get(p, "kir") for p in cand_patches)
            ) or ("kir",)
            genome_fields = dict(
                fsir_id=cand_fid,
                parent_ids=(parent_genome_id,),
                operator=op_tag,
                touched=touched_layers,
                seed=17,
                generation=gen_idx,
            )
            cand_genome = TrainingGenome(genome_id=digest(genome_fields), **genome_fields)
            cand_obj = Candidate(fsir=cand_fsir, genome=cand_genome)

            cand_metrics: Optional[Metrics] = None
            cand_metrics_dict: Optional[Dict[str, Any]] = None
            if cand_report is not None:
                cand_metrics = _profile_to_pareto_metrics(cand_report, useful_flops)
                cand_metrics_dict = _to_safe_json(encode(cand_metrics))

            hv_gain = 0.0
            if veto_reasons or cand_metrics is None or cand_report is None or cand_tape is None:
                verdict = "vetoed"
                accepted = False
                reasons = veto_reasons
                # Fault isolation learning: blacklist missing patches or vetoed singletons;
                # queue leave-one-out probes for multi-patch vetoes.
                if missing_set:
                    banned_patches.update(missing_set)
                elif len(cand_patches) == 1:
                    banned_patches.add(cand_patches[0])
                else:
                    suspects = [p for p in cand_patches if p not in confirmed_good_patches]
                    if len(suspects) == 1:
                        banned_patches.add(suspects[0])
                    else:
                        for drop_p in suspects:
                            reduced = tuple(p for p in cand_patches if p != drop_p)
                            if reduced and reduced not in visited_patches:
                                isolation_queue.append(reduced)

                ep_result = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=cand_genome.genome_id,
                    fsir_id=cand_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="reject",
                    metrics=None,
                    issues=tuple(veto_issues) or (Issue("CAPABILITY", touched_layers[0], "v15_veto", (trial_id,), (), None),),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
            else:
                pass_res = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=cand_genome.genome_id,
                    fsir_id=cand_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="pass",
                    metrics=cand_metrics,
                    issues=(),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
                # A lower communication fraction caused solely by extra compute
                # is not an improvement. Require a gain in an absolute objective.
                no_gain = any(
                    other["report"].step_time_ms <= cand_report.step_time_ms
                    and other["report"].memory.peak_allocated_bytes <= cand_report.memory.peak_allocated_bytes
                    and other["report"].exposed_comm_ms <= cand_report.exposed_comm_ms + 1e-6
                    for other in accepted_pool.values()
                )
                if not no_gain:
                    hv_gain = archive.insert(cand_obj, pass_res)
                frontier_fids = {pt.fsir_id for pt in archive.snapshot(level="V1").frontier}
                confirmed_good_patches.update(cand_patches)
                if not no_gain and cand_fid in frontier_fids:
                    verdict = "accepted"
                    accepted = True
                    reasons = []
                    ep_result = pass_res
                else:
                    verdict = "rejected"
                    accepted = False
                    reasons = [
                        "pareto_dominated: no gain in step time, allocated peak or exposed communication"
                        if no_gain else "pareto_dominated: dominated across 5D (mfu, step_ns, peak_hbm_bytes, bubble_ratio, comm_exposed_ratio) by archive frontier"
                    ]
                    ep_result = Result(
                        schema="autotango.result.v1",
                        run_id=run_id,
                        trial_id=trial_id,
                        genome_id=cand_genome.genome_id,
                        fsir_id=cand_fid,
                        context_id=ctx.context_id,
                        level="V1",
                        backend="python",
                        verdict="reject",
                        metrics=None,
                        issues=(
                            Issue("PARETO_DOMINATED", touched_layers[0], "pareto_frontier_dominance", (trial_id,), (), None),
                        ),
                        trace_id=None,
                        receipt_id=None,
                        calibration_id=None,
                        vm=VM("skip", "skip", "skip", (), None),
                    )

            ep = Episode(
                trial_id=trial_id,
                run_id=run_id,
                genome=cand_genome,
                result=ep_result,
                baseline_id=base_trial_id,
                atom_ids=top_atom_ids,
                lesson_ids=top_lesson_ids,
                reward=float(hv_gain) if accepted else 0.0,
            )
            stm.record(ep)
            ltm.record(ep, fsir=cand_fsir, counterfactual=not accepted)
            all_episodes.append(ep)

            cand_record: Dict[str, Any] = _to_safe_json(
                {
                    "trial_id": trial_id,
                    "generation": gen_idx,
                    "operator": op_tag,
                    "parent_trial_id": parent_trial_id,
                    "patches": list(cand_patches),
                    "applied": list(cand_info.get("applied") or []),
                    "accepted": accepted,
                    "verdict": verdict,
                    "reasons": reasons,
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "fsir_id": cand_fid,
                    "hgr_atom_ids": list(top_atom_ids),
                    "hypervolume_gain": round(float(hv_gain), 6),
                    "metrics": cand_metrics_dict,
                    "profile": cand_profile_dict,
                    "hotspots": cand_hotspots,
                    "tiny_gate": tiny_res,
                    "info": cand_info,
                }
            )
            gen_candidates_json.append(cand_record)

            if accepted and cand_tape is not None and cand_report is not None and cand_metrics is not None:
                gen_accepted += 1
                accepted_pool[cand_fid] = {
                    "record": cand_record,
                    "tape": cand_tape,
                    "report": cand_report,
                    "patches": cand_patches,
                    "metrics": cand_metrics,
                    "genome_id": cand_genome.genome_id,
                }
            else:
                gen_rejected += 1
                rejections.append(cand_record)

        archive.record_generation(gen_idx, level="V1")
        consolidated_atoms, consolidated_posteriors, consolidated_lessons = consolidator.consolidate(
            all_episodes, ()
        )
        consolidator.feedback(hgr, include_virtual=True)

        gen_records.append(
            _to_safe_json(
                {
                    "generation": gen_idx,
                    "role": "evolution",
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "parent_trial_id": parent_trial_id,
                    "parent_patches": list(parent_patches),
                    "hgr_retrieval": hgr_summary,
                    "candidates": gen_candidates_json,
                    "accepted_count": gen_accepted,
                    "rejected_count": gen_rejected,
                }
            )
        )

    # --- Select Winner & Optional 36-Layer Full-Depth Smoke ---
    archive_snap = archive.snapshot(level="V1")
    frontier_fids = {pt.fsir_id for pt in archive_snap.frontier}
    frontier_entries = [
        entry for fid, entry in accepted_pool.items() if fid in frontier_fids
    ]
    if not frontier_entries and accepted_pool:
        frontier_entries = list(accepted_pool.values())
    frontier_entries.sort(
        key=lambda item: (
            float(item["report"].step_time_ms),
            int(item["metrics"].peak_hbm_bytes),
            float(item["report"].exposed_comm_ms),
            -len(item["patches"]),
        )
    )

    winner_entry: Optional[Dict[str, Any]] = frontier_entries[0] if frontier_entries else None
    full_depth_trace_rel: Optional[str] = None

    if not full_depth:
        full_depth_report: Dict[str, Any] = _to_safe_json(
            {
                "enabled": False,
                "skipped": True,
                "passed": None,
                "target_layers": 36,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
            }
        )
    elif winner_entry is None:
        full_depth_report = _to_safe_json(
            {
                "enabled": True,
                "skipped": False,
                "passed": False,
                "target_layers": 36,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "reasons": ["no_accepted_candidate_for_full_depth_smoke"],
            }
        )
    else:
        smoke_target_layers = 36
        smoke_passed_entry: Optional[Dict[str, Any]] = None
        smoke_attempts: List[Dict[str, Any]] = []
        last_smoke_record: Dict[str, Any] = {}

        for cand_entry in frontier_entries:
            c_patches: Tuple[str, ...] = cand_entry["patches"]
            try:
                sm_tape, raw_sm_info = bridge.run_step(
                    c_patches,
                    layers=smoke_target_layers,
                    seq_len=seq_len,
                    world_size=world_size,
                )
                sm_info = _to_safe_json(dict(raw_sm_info))
                trace_rel = "traces/full_depth_36_trace.json"
                sm_report = profiler.profile(sm_tape, export_trace=fw_dir / trace_rel)
                sm_prof_dict, sm_hotspots = _serialize_profile(sm_report)
                sm_reasons, _, _ = _evaluate_vetoes(
                    c_patches,
                    sm_tape,
                    sm_info,
                    sm_report,
                    None,
                    expected_layers=smoke_target_layers,
                    expected_seq_len=seq_len,
                    expected_world_size=world_size,
                    baseline_info=base_info,
                    require_same_param_count=(layers == smoke_target_layers),
                )
            except Exception as exc:
                sm_reasons = [_clean_string(f"runtime_error: {type(exc).__name__}: {exc}")]
                sm_info = {
                    "patches": list(c_patches),
                    "layers": smoke_target_layers,
                    "seq_len": seq_len,
                    "world_size": world_size,
                }
                sm_hotspots = {
                    "hot_ops": [],
                    "exposed_segments": [],
                    "implicit_syncs": [],
                    "silent_fallbacks": [],
                }
                sm_prof_dict = {
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "error": sm_reasons[0],
                    "bottlenecks": sm_hotspots,
                }
                trace_rel = None

            sm_ok = len(sm_reasons) == 0
            attempt_rec = _to_safe_json(
                {
                    "trial_id": cand_entry["record"]["trial_id"],
                    "patches": list(c_patches),
                    "passed": sm_ok,
                    "reasons": sm_reasons,
                    "profile": sm_prof_dict,
                    "hotspots": sm_hotspots,
                    "info": sm_info,
                    "trace_file": trace_rel if sm_ok else None,
                }
            )
            smoke_attempts.append(attempt_rec)
            last_smoke_record = attempt_rec

            if sm_ok:
                smoke_passed_entry = cand_entry
                full_depth_trace_rel = trace_rel
                break

            rejections.append(
                _to_safe_json(
                    {
                        "trial_id": f"{cand_entry['record']['trial_id']}-depth36",
                        "generation": cand_entry["record"]["generation"],
                        "operator": "full_depth_36_smoke",
                        "patches": list(c_patches),
                        "applied": list(sm_info.get("applied") or []),
                        "accepted": False,
                        "verdict": "vetoed",
                        "reasons": sm_reasons,
                        "level": "V1.5",
                        "verified_npu": False,
                        "V2": 0,
                        "profile": sm_prof_dict,
                        "hotspots": sm_hotspots,
                        "info": sm_info,
                    }
                )
            )

        if smoke_passed_entry is not None:
            winner_entry = smoke_passed_entry
        full_depth_report = _to_safe_json(
            {
                "enabled": True,
                "skipped": False,
                "passed": smoke_passed_entry is not None,
                "target_layers": smoke_target_layers,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "winner_trial_id": winner_entry["record"]["trial_id"] if winner_entry else None,
                "patches": list(winner_entry["patches"]) if winner_entry else [],
                "reasons": last_smoke_record.get("reasons", []),
                "profile": last_smoke_record.get("profile"),
                "hotspots": last_smoke_record.get("hotspots"),
                "info": last_smoke_record.get("info"),
                "trace_file": full_depth_trace_rel,
                "attempts": smoke_attempts,
            }
        )

    # Export winner trace from the winning candidate's real EventTape.
    best_trace_rel = "traces/best_trace.json"
    if winner_entry is not None:
        best_patches: Tuple[str, ...] = winner_entry["patches"]
        best_tape: EventTape = winner_entry["tape"]
        profiler.profile(best_tape, export_trace=fw_dir / best_trace_rel)
        best_record = dict(winner_entry["record"])
        best_record["trace_file"] = best_trace_rel
        best_record = _to_safe_json(best_record)
    else:
        best_patches = base_patches
        best_tape = base_tape
        profiler.profile(best_tape, export_trace=fw_dir / best_trace_rel)
        best_record = dict(baseline_record)
        best_record["trace_file"] = best_trace_rel
        best_record = _to_safe_json(best_record)

    # --- Negative Tiny Numerical Gate (corrupt=True MUST fail!) ---
    pos_winner_tiny = _run_tiny_gate_cached(bridge, best_patches, tiny_cache)
    try:
        raw_neg_tiny = bridge.tiny_gate(tuple(best_patches), corrupt=True)
        neg_tiny_clean = _to_safe_json(dict(raw_neg_tiny)) if isinstance(raw_neg_tiny, Mapping) else {"passed": True}
    except Exception as exc:
        # A crashed gate supplies no negative-control evidence.
        neg_tiny_clean = {
            "passed": False,
            "error": _clean_string(f"{type(exc).__name__}: {exc}"),
        }

    neg_corrupt_rejected = (
        neg_tiny_clean.get("passed") is False and not neg_tiny_clean.get("error")
        and any(isinstance(neg_tiny_clean.get(k), (float, int)) and neg_tiny_clean[k] > 0
                for k in ("loss_diff", "grad_diff", "update_diff"))
    )
    negative_gate_report: Dict[str, Any] = _to_safe_json(
        {
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "patches": list(best_patches),
            "corrupt_injected": True,
            "corrupt_rejected": bool(neg_corrupt_rejected),
            "verification_passed": bool(neg_corrupt_rejected),
            "negative_result": neg_tiny_clean,
            "positive_winner_result": pos_winner_tiny,
        }
    )

    # --- HCCL Tuner JSON & Winner Deployment Bundle ---
    tuner_cfg_json, hccl_tuner_bundle = _build_hccl_tuner_bundle(
        best_tape,
        profile_obj,
        world_size=world_size,
        param_count=int(base_info.get("param_count", 1)),
    )
    deployment_bundle = _build_deployment_bundle(
        framework=framework,
        bridge=bridge,
        winner_patches=best_patches,
        world_size=world_size,
        seq_len=seq_len,
        tuner_id=hccl_tuner_bundle["tuner_id"],
    )

    # --- Pareto Frontier & Knowledge Consolidation Summary ---
    frontier_records: List[Dict[str, Any]] = []
    frontier_metrics_seq: List[Metrics] = []
    for pt in archive_snap.frontier:
        entry = accepted_pool.get(pt.fsir_id)
        frontier_metrics_seq.append(pt.metrics)
        frontier_records.append(
            _to_safe_json(
                {
                    "trial_id": pt.trial_id,
                    "fsir_id": pt.fsir_id,
                    "generation": int(pt.generation),
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "cell": list(pt.cell),
                    "patches": list(entry["patches"]) if entry else [],
                    "step_time_ms": entry["record"]["profile"]["step_time_ms"] if entry else None,
                    "peak_allocated_bytes": (
                        entry["record"]["profile"]["memory"]["peak_allocated_bytes"] if entry else pt.metrics.peak_hbm_bytes
                    ),
                    "metrics": encode(pt.metrics),
                }
            )
        )

    total_hv = (
        round(float(archive.estimate_hypervolume(frontier_metrics_seq, base_metrics)), 6)
        if frontier_metrics_seq
        else 0.0
    )

    lesson_records = _format_lesson_records(consolidated_lessons, rejections, framework)
    maturities = [str(p.maturity) for p in consolidated_posteriors if p.level == "V1"]
    max_maturity = sorted(maturities)[-1] if maturities else "L0_EPISODE"

    base_step_ms = float(baseline_record["profile"]["step_time_ms"])
    best_step_ms = float(best_record["profile"]["step_time_ms"])
    speedup = round(base_step_ms / max(1e-9, best_step_ms), 6) if best_step_ms > 0 else 1.0
    step_red_pct = round(((base_step_ms - best_step_ms) / max(1e-9, base_step_ms)) * 100.0, 4)
    base_alloc = int(baseline_record["profile"]["memory"]["peak_allocated_bytes"])
    best_alloc = int(best_record["profile"]["memory"]["peak_allocated_bytes"])
    base_ovlp = float(baseline_record["profile"]["comm_overlap_ratio"])
    best_ovlp = float(best_record["profile"]["comm_overlap_ratio"])

    overall_passed = bool(
        winner_entry is not None
        and baseline_record["accepted"]
        and best_record["accepted"]
        and fixed_workload_all_ok
        and neg_corrupt_rejected
        and hccl_tuner_bundle["first_hit_verified"]
        and (not full_depth or bool(full_depth_report.get("passed")))
    )

    files_map: Dict[str, str] = {
        "summary": "summary.json",
        "metrics": "metrics.json",
        "generations": "generations.json",
        "baseline_trace": baseline_trace_rel,
        "best_trace": best_trace_rel,
        "negative_tiny_gate": "negative_tiny_gate.json",
        "hccl_tuner": "hccl_tuner_config.json",
        "deployment": "deployment.json",
    }
    if full_depth_trace_rel is not None:
        files_map["full_depth_trace"] = full_depth_trace_rel

    metrics_ledger: Dict[str, Any] = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "framework": framework,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "v2_receipts": 0,
            "passed": overall_passed,
            "winner_patches": list(best_patches),
            "speedup": speedup,
            "step_time_reduction_pct": step_red_pct,
            "memory_reduction_bytes": base_alloc - best_alloc,
            "comm_overlap_gain": round(best_ovlp - base_ovlp, 6),
            "baseline_step_time_ms": base_step_ms,
            "best_step_time_ms": best_step_ms,
            "baseline_peak_allocated_bytes": base_alloc,
            "best_peak_allocated_bytes": best_alloc,
            "baseline_5d": baseline_record["metrics"],
            "best_5d": best_record["metrics"],
            "hypervolume": total_hv,
            "full_depth_36_step_time_ms": (
                full_depth_report["profile"]["step_time_ms"]
                if isinstance(full_depth_report.get("profile"), Mapping)
                and "step_time_ms" in full_depth_report["profile"]
                else None
            ),
        }
    )

    generations_ledger: Dict[str, Any] = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "framework": framework,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "generations": gen_records,
            "rejections": rejections,
            "lessons": lesson_records,
        }
    )

    summary_payload: Dict[str, Any] = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "framework": framework,
            "fsir_framework": fsir_fw,
            "status": "ready",
            "skipped": False,
            "available": True,
            "passed": overall_passed,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "v2_receipts": 0,
            "arch": lut.arch,
            "generations_requested": generations,
            "generations_completed": generations,
            "available_patches": list(available_patches),
            "workload": {
                "model": "Qwen3-4B",
                "model_module": base_info.get("model_module", ""),
                "model_class": base_info.get("model_class", ""),
                "param_count": int(base_info.get("param_count", 0)),
                "layers": layers,
                "seq_len": seq_len,
                "world_size": world_size,
                "batch_size": 1,
                "dtype": "bfloat16",
                "full_depth_requested": full_depth,
                "fixed_workload_verified": fixed_workload_all_ok,
            },
            "baseline": baseline_record,
            "best": best_record,
            "winner_patches": list(best_patches),
            "speedup": speedup,
            "step_time_reduction_pct": step_red_pct,
            "memory_reduction_bytes": base_alloc - best_alloc,
            "comm_overlap_gain": round(best_ovlp - base_ovlp, 6),
            "metrics": metrics_ledger,
            "generations": gen_records,
            "pareto_archive": {
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "hypervolume": total_hv,
                "frontier_size": len(frontier_records),
                "occupied_cells": len(archive_snap.cells),
                "frontier": frontier_records,
            },
            "rejections": rejections,
            "lessons": lesson_records,
            "knowledge": {
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
                "atoms_consolidated": len(consolidated_atoms),
                "posteriors_updated": len(consolidated_posteriors),
                "lessons_distilled": len(lesson_records),
                "max_posterior_maturity": max_maturity,
            },
            "negative_tiny_gate": negative_gate_report,
            "full_depth_smoke": full_depth_report,
            "hccl_tuner": hccl_tuner_bundle,
            "deployment": deployment_bundle,
            "files": files_map,
        }
    )

    _atomic_write_json(fw_dir / "hccl_tuner_config.json", fw_dir, tuner_cfg_json)
    _atomic_write_json(fw_dir / "negative_tiny_gate.json", fw_dir, negative_gate_report)
    files_map["patch_spec"] = "patch_spec.json"
    files_map["framework_config"] = "mindspeed_patches.json" if framework == "mindspeed-llm" else "torchtitan_npu_overrides.json"
    summary_payload["files"] = files_map
    _atomic_write_json(fw_dir / files_map["patch_spec"], fw_dir, {
        "framework": framework, "level": "V1.5", "V2": 0, "patches": best_patches,
        "workload": summary_payload["workload"], "passed": overall_passed,
        "entrypoint": deployment_bundle["hardware_entrypoint"]})
    _atomic_write_json(fw_dir / files_map["framework_config"], fw_dir, deployment_bundle["bridge_deployment"])
    _atomic_write_json(fw_dir / "deployment.json", fw_dir, deployment_bundle)
    _atomic_write_json(fw_dir / "metrics.json", fw_dir, metrics_ledger)
    _atomic_write_json(fw_dir / "generations.json", fw_dir, generations_ledger)
    _atomic_write_json(fw_dir / "summary.json", fw_dir, summary_payload)

    return safe_payload(summary_payload)  # type: ignore[return-value]


__all__ = [
    "SCHEMA_VERSION",
    "canonicalize_patches",
    "run_rsi",
]
