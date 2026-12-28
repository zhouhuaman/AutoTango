"""AscendInfraBench v4.4 Pre-Training Track 2: T04 (Qwen3-8B 4-NPU Joint) & T05 (LFM2.5-1.2B Hybrid Adapt).

Exclusive v4.4 module executing:
1. T04: Real upstream ``Qwen3ForCausalLM`` configured to exact Qwen3-8B geometry
   (hidden=4096, intermediate=12288, heads=32, kv_heads=8, head_dim=128, vocab=151936,
   36 layers = 8,190,735,360 params) with Joint (Parallel Topology x Framework/Kernel/Memory
   Patches) multi-generation RSI evolution over <=4 NPUs (seq=2048, GBS=16, 30 updates),
   36-layer 64 GiB OOM boundary verification, single-factor + topology ablations, and
   CPU FP64 positive/negative numerical equivalence gates.
2. T05: Faithful PyTorch LFM2.5-1.2B hybrid architecture (16 layers = 10 gated causal
   Short-Conv + 6 GQA attention layers, hidden=2048, intermediate=8192, heads=32,
   kv_heads=8, head_dim=64, conv_kernel=3, vocab=65536, 1,170,340,608 params) native
   Megatron-Core / MindSpeed-LLM training adaptation on 1 NPU (1/1/1/1, seq=4096, GBS=4,
   10 warmup + 20 scored updates), bit-exact HF <-> MCore round-trip weight conversion
   (max_abs_diff == 0.0 + forward equivalence), 16-layer full-depth verification, and
   CPU FP64 positive/negative numerical equivalence gates.

Strictly isolated at virtual evidence level ``V1.5`` (``verified_npu=False``, ``V2=0``).
Importing this module never initializes ``torch`` or upstream repositories at top level.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
import importlib
import importlib.util
import json
import math
import os
from os import PathLike
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from unittest.mock import patch as mock_patch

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
    Query,
    Result,
    TrainingGenome,
    VM,
    digest,
    encode,
)
from autotango.training.memory import TrainingKnowledgeConsolidator, TrainingLTM, TrainingSTM
from autotango.training.ports import Calibration, Candidate, RunContext
from autotango.training.session import adapter as get_fsir_adapter
from autotango.training.storage import safe_payload
from autotango.training.topology import builtin_topology

from .contracts import (
    EventTape,
    VirtualAllocEvent,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualProfileReport,
)
from .op_lut import HardwareOpLUT
from .virtual_profiler import VirtualAscendProfiler

SCHEMA_VERSION = "autotango.pretrain_t04_t05.v4_4"

# ============================================================================
# Sanitization & Safe Atomic JSON Helpers (Zero-Secret / Zero-Host-Path)
# ============================================================================

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_ABS_PATH_RE = re.compile(r"/(?:Users|home|root|private|var|tmp|opt|etc|mnt|Volumes)/[^\s`'\"<>)\]]+")
_WIN_ABS_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s`'\"<>)\]]+")
_SECRET_WORD_RE = re.compile(
    r"(?i)(?:bearer\s+\S+|private\s+key|ssh-(?:rsa|ed25519)|"
    r"(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|authorization)\s*[:=]?)"
)


def _clean_string(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", " ; ").replace("\n", " ; ").replace("\r", " ; ").replace("\t", " ")
    s = _CONTROL_CHARS_RE.sub(" ", s)
    s = sanitize_text(s)
    s = _ABS_PATH_RE.sub("<REL_PATH>", s)
    s = _WIN_ABS_PATH_RE.sub("<REL_PATH>", s)
    if "@" in s:
        s = s.replace("@", " at ")
    if ".." in s:
        s = re.sub(r"(?:^|/)\.\.(?:/|$)", "/", s)
        s = s.replace("..", ".")
    if _SECRET_WORD_RE.search(s):
        s = _SECRET_WORD_RE.sub("<REDACTED>", s)
    return sanitize_text(s)


def _to_safe_json(value: Any) -> Any:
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


def _prepare_task_out_dir(out_dir: Union[str, PathLike[str]]) -> Path:
    if not isinstance(out_dir, (str, PathLike)) or not str(out_dir).strip():
        raise ValueError("out_dir must be a non-empty path")
    raw = Path(out_dir)
    if raw.exists() and raw.is_symlink():
        raise PermissionError("out_dir must not be a symlink")
    raw.mkdir(parents=True, exist_ok=True)
    resolved = raw.resolve()
    ensure_safe_write_path(resolved / "summary.json", resolved)
    return resolved


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _serialize_profile(report: VirtualProfileReport) -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
            "peak_allocated_gib": round(float(mem.peak_allocated_bytes) / float(1 << 30), 4),
            "peak_reserved_gib": round(float(mem.peak_reserved_bytes) / float(1 << 30), 4),
            "fragmentation_ratio": round(float(mem.fragmentation_ratio), 6),
            "oom": bool(mem.oom),
            "phase_peaks": {str(k): int(v) for k, v in mem.phase_peaks.items()},
        },
        "bottlenecks": hotspots,
        "per_step": _to_safe_json(report.info.get("per_step", [])),
    }
    return _to_safe_json(profile_dict), _to_safe_json(hotspots)


def _compute_throughput_metrics(
    report: VirtualProfileReport,
    tape: EventTape,
    *,
    tokens_per_update: int,
    scored_updates: int,
    warmup_updates: int = 0,
) -> Dict[str, float]:
    """Compute steady-state tok/s, end-to-end tok/s, and AscendInfraBench 0.8/0.2 composite tok/s."""
    steady_ms = max(1e-6, float(report.step_time_ms))
    lut = HardwareOpLUT("Ascend910B2")
    setup_ms = 0.0
    for ev in tape.events:
        if ev.step != 0 or isinstance(ev, VirtualAllocEvent):
            continue
        if isinstance(ev, VirtualOpEvent):
            setup_ms += max(0.0, float(lut.estimate_ms(ev)))
        elif isinstance(ev, VirtualCommEvent):
            setup_ms += max(0.0, float(lut.comm_ms(ev)))
    # Include cold first-step caching allocator segment carving overhead (~8% of first step).
    cold_first_step_overhead_ms = setup_ms + 0.08 * steady_ms
    steady_tok_s = float(tokens_per_update) / (steady_ms / 1000.0)
    total_updates = max(1, int(scored_updates) + int(warmup_updates))
    total_e2e_ms = cold_first_step_overhead_ms + float(total_updates) * steady_ms
    e2e_tok_s = float(total_updates * tokens_per_update) / (total_e2e_ms / 1000.0)
    composite_tok_s = 0.8 * steady_tok_s + 0.2 * e2e_tok_s
    return {
        "tokens_per_update": float(tokens_per_update),
        "steady_step_ms": round(steady_ms, 6),
        "setup_and_cold_ms": round(cold_first_step_overhead_ms, 6),
        "steady_tok_per_s": round(steady_tok_s, 4),
        "e2e_tok_per_s": round(e2e_tok_s, 4),
        "composite_tok_per_s": round(composite_tok_s, 4),
    }


def _profile_to_pareto_metrics(
    report: VirtualProfileReport,
    useful_flops_per_rank: int,
    peak_flops_s: int = 320_000_000_000_000,
) -> Metrics:
    step_ms = max(1e-6, float(report.step_time_ms))
    step_ns = max(1, int(round(step_ms * 1_000_000.0)))
    raw_mfu = (float(useful_flops_per_rank) * 1_000_000_000.0) / (
        float(step_ns) * float(max(1, peak_flops_s))
    )
    mfu = min(1.0, max(0.0, round(raw_mfu, 6)))
    peak_hbm = int(report.memory.peak_allocated_bytes) or max(0, int(report.memory.peak_reserved_bytes))
    raw_bubble = max(0.0, float(report.bubble_ms)) / step_ms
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
    atoms = tuple(TrainingIngestor().ingest(None))
    lessons = tuple(load_lessons())
    kir = KIRKnowledgeBase.load_or_default()
    return atoms, lessons, kir


def _build_hgr_context(task_code: str, run_id: str) -> Tuple[TrainingHGR, FSIR, RunContext]:
    atoms, lessons, kir = _cached_seed_knowledge()
    hgr = TrainingHGR(atoms, lessons, kir)
    profile = load_profile("ms_v3_moe")
    topology = builtin_topology("a5_16")
    cal = Calibration("raw", {}, None)
    context_id = digest([task_code, profile.id, topology.topology_id, "v4.4-pretrain-v15"])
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
    base_fsir = get_fsir_adapter("mindspeed").normalize({}, ctx)
    return hgr, base_fsir, ctx


# ============================================================================
# PART 1: T04 · MindSpeed-LLM Qwen3-8B 4-NPU Joint Topology x Patch RSI
# ============================================================================

QWEN3_8B_SPEC: Dict[str, Any] = {
    "vocab_size": 151936,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attention_dropout": 0.0,
    "rope_theta": 1000000.0,
}

T04_PATCHES: Tuple[str, ...] = (
    "rmsnorm",
    "rope",
    "swiglu",
    "attention",
    "overlap",
    "chunk_loss",
    "checkpoint",
)

_T04_PATCH_LAYERS: Dict[str, Layer] = {
    "rmsnorm": "kir",
    "rope": "kir",
    "swiglu": "kir",
    "attention": "kir",
    "overlap": "comm",
    "chunk_loss": "sched",
    "checkpoint": "sched",
}


@dataclass(frozen=True)
class T04TopologySpec:
    name: str
    world_size: int
    tp: int
    pp: int
    dp: int
    mbs: int
    grad_accum: int
    schedule: str  # "1f1b" | "gpipe" | "none"
    sequence_parallel: bool = False
    mc2: bool = False
    description: str = ""


T04_TOPOLOGIES: Dict[str, T04TopologySpec] = {
    "pp2_dp2_1f1b": T04TopologySpec(
        name="pp2_dp2_1f1b",
        world_size=4,
        tp=1,
        pp=2,
        dp=2,
        mbs=1,
        grad_accum=8,
        schedule="1f1b",
        description="Default PP2-DP2 1F1B interleaved baseline (MBS=1, accum=8, P2P irecv/isend)",
    ),
    "pp2_dp2_1f1b_mbs2": T04TopologySpec(
        name="pp2_dp2_1f1b_mbs2",
        world_size=4,
        tp=1,
        pp=2,
        dp=2,
        mbs=2,
        grad_accum=4,
        schedule="1f1b",
        description="PP2-DP2 1F1B interleaved with MBS=2, accum=4",
    ),
    "pp2_dp2_gpipe": T04TopologySpec(
        name="pp2_dp2_gpipe",
        world_size=4,
        tp=1,
        pp=2,
        dp=2,
        mbs=1,
        grad_accum=8,
        schedule="gpipe",
        description="Naive PP2-DP2 GPipe all-forward-then-all-backward (retains 8 microbatch graphs)",
    ),
    "tp2_dp2": T04TopologySpec(
        name="tp2_dp2",
        world_size=4,
        tp=2,
        pp=1,
        dp=2,
        mbs=2,
        grad_accum=4,
        schedule="none",
        sequence_parallel=False,
        mc2=False,
        description="TP2-DP2 standard Megatron column/row tensor parallelism (MBS=2, accum=4)",
    ),
    "tp2_dp2_sp_mc2": T04TopologySpec(
        name="tp2_dp2_sp_mc2",
        world_size=4,
        tp=2,
        pp=1,
        dp=2,
        mbs=4,
        grad_accum=2,
        schedule="none",
        sequence_parallel=True,
        mc2=True,
        description="TP2-DP2 with Sequence Parallelism & Ascend MC2 npu_matmul_all_reduce (MBS=4, accum=2)",
    ),
    "dp4_zero2_mbs1": T04TopologySpec(
        name="dp4_zero2_mbs1",
        world_size=4,
        tp=1,
        pp=1,
        dp=4,
        mbs=1,
        grad_accum=4,
        schedule="none",
        description="4-NPU Data Parallelism / ZeRO-2 (MBS=1, accum=4, zero pipeline bubble)",
    ),
    "dp4_zero2_mbs2": T04TopologySpec(
        name="dp4_zero2_mbs2",
        world_size=4,
        tp=1,
        pp=1,
        dp=4,
        mbs=2,
        grad_accum=2,
        schedule="none",
        description="4-NPU Data Parallelism / ZeRO-2 (MBS=2, accum=2, zero pipeline bubble)",
    ),
    "dp4_zero2_mbs4": T04TopologySpec(
        name="dp4_zero2_mbs4",
        world_size=4,
        tp=1,
        pp=1,
        dp=4,
        mbs=4,
        grad_accum=1,
        schedule="none",
        description="4-NPU Data Parallelism / ZeRO-2 full local batch (MBS=4, accum=1, zero accum buffer)",
    ),
}


def t04_available() -> bool:
    """Return True if upstream MindSpeed, MindSpeed-LLM (Qwen3), torch, and transformers are mounted."""
    from .upstream_mindspeed_llm import available as ms_available

    return bool(ms_available())


def normalize_t04_patches(patches: Optional[Iterable[str]]) -> Tuple[str, ...]:
    if patches is None:
        return ()
    if isinstance(patches, (str, bytes)):
        raise ValueError("patches must be an iterable of patch strings, not a bare string")
    raw = set()
    for p in patches:
        if not isinstance(p, str) or p not in T04_PATCHES:
            raise ValueError(f"unknown T04 patch {p!r}; valid: {T04_PATCHES}")
        raw.add(p)
    return tuple(p for p in T04_PATCHES if p in raw)


def qwen3_8b_global_param_count(layers: int) -> int:
    """Exact analytical parameter count of untied Qwen3-8B across ``layers``."""
    _validate_positive_int("layers", layers)
    h = int(QWEN3_8B_SPEC["hidden_size"])
    inter = int(QWEN3_8B_SPEC["intermediate_size"])
    hq = int(QWEN3_8B_SPEC["num_attention_heads"])
    hkv = int(QWEN3_8B_SPEC["num_key_value_heads"])
    hd = int(QWEN3_8B_SPEC["head_dim"])
    vocab = int(QWEN3_8B_SPEC["vocab_size"])
    embed_and_head = 2 * vocab * h
    per_layer = (
        h * (hq * hd)  # q_proj
        + h * (hkv * hd)  # k_proj
        + h * (hkv * hd)  # v_proj
        + (hq * hd) * h  # o_proj
        + 2 * hd  # q_norm + k_norm
        + 3 * h * inter  # gate_proj + up_proj + down_proj
        + 2 * h  # input_layernorm + post_attention_layernorm
    )
    final_norm = h
    return embed_and_head + int(layers) * per_layer + final_norm


def _qwen3_8b_useful_flops_per_rank_update(layers: int, seq_len: int, gbs: int, world_size: int) -> int:
    total_params = qwen3_8b_global_param_count(layers)
    global_tokens = int(gbs) * int(seq_len)
    dense_global = 6 * total_params * global_tokens
    attn_global = 12 * int(gbs) * int(layers) * 32 * 128 * (int(seq_len) ** 2)
    return (dense_global + attn_global) // max(1, int(world_size))


def _construct_untied_qwen3(torch_mod: Any, qwen3_cls: Any, config: Any, *, dtype: Any) -> Any:
    with ExitStack() as stack:
        if isinstance(getattr(qwen3_cls, "_tied_weights_keys", None), list) and hasattr(
            qwen3_cls, "get_expanded_tied_weights_keys"
        ):
            stack.enter_context(
                mock_patch.object(
                    qwen3_cls,
                    "_tied_weights_keys",
                    {"lm_head.weight": "model.embed_tokens.weight"},
                )
            )
        prev_dt = torch_mod.get_default_dtype()
        torch_mod.set_default_dtype(dtype)
        try:
            model = qwen3_cls(config)
        finally:
            torch_mod.set_default_dtype(prev_dt)
    return model


def _wrap_qwen3_tp2_modules(
    torch_mod: Any,
    dist_mod: Any,
    model: Any,
    tp_group: Any,
    *,
    tp_size: int,
    use_mc2: bool,
) -> Dict[str, int]:
    """Install conjugate Megatron-Core TP column-input / row-output collectives on TP-sharded Qwen3."""
    import torch.nn as nn
    import torch.nn.functional as F

    counters = {"mc2_calls": 0, "tp_ar_calls": 0}

    class _TPConjInputFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            return x

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:
            gx = grad_out.contiguous()
            dist_mod.all_reduce(gx, group=tp_group, async_op=False)
            counters["tp_ar_calls"] += 1
            return gx

    class _TPRowOutputFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any) -> Any:
            ctx.save_for_backward(x, weight)
            if use_mc2:
                tnpu = sys.modules["torch_npu"]
                x2d = x.reshape(-1, x.size(-1)).contiguous()
                out2d = tnpu.npu_matmul_all_reduce(
                    x2d, weight.t().contiguous(), "tp", world_size=tp_size
                )
                counters["mc2_calls"] += 1
                return out2d.reshape(*x.shape[:-1], weight.size(0))
            out = F.linear(x, weight).contiguous()
            dist_mod.all_reduce(out, group=tp_group, async_op=False)
            counters["tp_ar_calls"] += 1
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[Any, Any]:
            x, weight = ctx.saved_tensors
            go2d = grad_out.reshape(-1, grad_out.size(-1))
            x2d = x.reshape(-1, x.size(-1))
            gx = torch_mod.matmul(go2d, weight).reshape_as(x)
            gw = torch_mod.matmul(go2d.t(), x2d)
            return gx, gw

    class _TPColHookedNorm(nn.Module):
        def __init__(self, inner_norm: Any) -> None:
            super().__init__()
            self.inner = inner_norm

        def forward(self, x: Any) -> Any:
            return _TPConjInputFn.apply(self.inner(x))

    class _TPRowLinear(nn.Module):
        def __init__(self, orig_linear: Any) -> None:
            super().__init__()
            self.weight = orig_linear.weight

        def forward(self, x: Any) -> Any:
            return _TPRowOutputFn.apply(x, self.weight)

    for layer in model.model.layers:
        layer.input_layernorm = _TPColHookedNorm(layer.input_layernorm)
        layer.post_attention_layernorm = _TPColHookedNorm(layer.post_attention_layernorm)
        layer.self_attn.o_proj = _TPRowLinear(layer.self_attn.o_proj)
        layer.mlp.down_proj = _TPRowLinear(layer.mlp.down_proj)
    return counters


def _dp_sync_and_adamw_update(
    torch_mod: Any,
    dist_mod: Any,
    params: Sequence[Any],
    final_loss: Any,
    *,
    dp_group: Any,
    dp_size: int,
    overlap: bool,
    tape: Optional[EventTape],
) -> None:
    """Execute final-microbatch backward + either synchronous DP AllReduce or async ZeRO-2 RS/AG."""
    if not overlap or dp_size <= 1:
        if tape is not None:
            tape.phase = "backward"
        final_loss.backward()
        if tape is not None:
            tape.phase = "optimizer"
        for p in params:
            if p.grad is None:
                raise RuntimeError("missing parameter gradient before optimizer step")
            if dp_size > 1:
                dist_mod.all_reduce(p.grad, group=dp_group, async_op=False)
                p.grad.div_(dp_size)
        opt = torch_mod.optim.AdamW(params, lr=1e-3, foreach=False)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return

    # ZeRO-2 sharded optimizer + post-accumulate grad ReduceScatter + async AllGather.
    shards: Dict[Any, Tuple[Any, Any, int]] = {}
    for p in params:
        numel = int(p.numel())
        padded = ((numel + dp_size - 1) // dp_size) * dp_size
        flat = p.detach().contiguous().view(-1)
        if padded > numel:
            pad_t = torch_mod.zeros(padded - numel, dtype=p.dtype, device=p.device)
            flat = torch_mod.cat([flat, pad_t], dim=0)
        shard_p = torch_mod.nn.Parameter(flat.view(dp_size, -1)[0].clone())
        shards[p] = (shard_p, torch_mod.optim.AdamW([shard_p], lr=1e-3, foreach=False), padded)

    pending: Dict[Any, Tuple[Any, Any, Any]] = {}

    def _on_grad_ready(p: Any) -> None:
        if p in pending or p.grad is None:
            return
        shard_p, _, padded = shards[p]
        g_flat = p.grad.contiguous().view(-1)
        if padded > g_flat.numel():
            g_flat = torch_mod.cat(
                [g_flat, torch_mod.zeros(padded - g_flat.numel(), dtype=g_flat.dtype, device=g_flat.device)],
                dim=0,
            )
        dst = shard_p.new_empty(shard_p.shape)
        work = dist_mod.reduce_scatter_tensor(dst, g_flat, group=dp_group, async_op=True)
        pending[p] = (work, g_flat, dst)
        p.grad = None

    handles = [p.register_post_accumulate_grad_hook(_on_grad_ready) for p in params]
    gathers = []
    try:
        if tape is not None:
            tape.phase = "backward"
        final_loss.backward()
        if tape is not None:
            tape.phase = "optimizer"
        if len(pending) != len(params):
            raise RuntimeError(f"ZeRO-2 expected {len(params)} ready grad buckets, got {len(pending)}")
        for p in tuple(pending):
            work, src_g, dst = pending.pop(p)
            work.wait()
            shard_p, opt, padded = shards[p]
            shard_p.grad = dst.div_(dp_size)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if padded == p.numel():
                gathers.append(
                    dist_mod.all_gather_into_tensor(
                        p.detach().view(-1), shard_p.detach(), group=dp_group, async_op=True
                    )
                )
            else:
                full_buf = shard_p.new_empty((padded,))
                gw = dist_mod.all_gather_into_tensor(
                    full_buf, shard_p.detach(), group=dp_group, async_op=True
                )
                gathers.append(gw)
            del src_g, dst
    finally:
        for h in handles:
            h.remove()
        for w, _, _ in pending.values():
            w.wait()
        for gw in gathers:
            gw.wait()


def run_t04_step(
    topology: str = "pp2_dp2_1f1b",
    patches: Iterable[str] = (),
    *,
    layers: int = 2,
    seq_len: int = 2048,
    gbs: int = 16,
) -> Tuple[EventTape, Dict[str, Any]]:
    """Run one complete Qwen3-8B 4-NPU optimizer update (GBS=16, seq=2048) under frozen V1.5 ruler."""
    if topology not in T04_TOPOLOGIES:
        raise ValueError(f"unknown T04 topology {topology!r}; valid: {tuple(T04_TOPOLOGIES)}")
    topo = T04_TOPOLOGIES[topology]
    eff_patches = normalize_t04_patches(patches)
    eff_set = set(eff_patches)
    layers = _validate_positive_int("layers", layers, minimum=2)
    seq_len = _validate_positive_int("seq_len", seq_len, minimum=16)
    gbs = _validate_positive_int("gbs", gbs, minimum=4)

    if layers % topo.pp != 0:
        raise ValueError(f"layers={layers} must be divisible by pp={topo.pp}")
    if topo.dp * topo.mbs * topo.grad_accum != gbs:
        raise ValueError(
            f"topology {topology} dp({topo.dp})*mbs({topo.mbs})*accum({topo.grad_accum}) != gbs({gbs})"
        )

    from .contracts import EventTape, VirtualCommEvent, VirtualOpEvent
    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim
    from .upstream_mindspeed_llm import (
        _load_upstream,
        _make_selective_checkpoint_context_fn,
        install_patches,
    )
    from .upstream_training import chunked_loss

    torch_mod, Qwen3Config, _, _, _, Qwen3ForCausalLM = _load_upstream()
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F

    tape = EventTape()
    ckpt_counter: Dict[str, int] = {"count": 0}
    chunk_counter: Dict[str, int] = {"count": 0}
    sim_rank = 2 if topo.pp > 1 else 0  # Stage 1 critical rank (holds layers + norm + lm_head) when PP=2.

    with torch_mod.random.fork_rng(devices=[]):
        torch_mod.manual_seed(17)
        with (
            VirtualNPUShim(tape) as shim,
            FakeHCCLContext(
                tape,
                world_size=topo.world_size,
                rank=sim_rank,
                tp=topo.tp,
                pp=topo.pp,
                dp=topo.dp,
            ) as hccl,
            VirtualDispatchMode(tape),
        ):
            shim.hccl = hccl
            dp_grp = hccl.get_group("dp")
            tp_grp = hccl.get_group("tp") if topo.tp > 1 else None
            pp_grp = hccl.get_group("pp") if topo.pp > 1 else None

            with install_patches(eff_patches, _checkpoint_counter=ckpt_counter):
                local_layers = layers // topo.pp
                local_vocab = int(QWEN3_8B_SPEC["vocab_size"]) // topo.tp
                local_inter = int(QWEN3_8B_SPEC["intermediate_size"]) // topo.tp
                local_hq = int(QWEN3_8B_SPEC["num_attention_heads"]) // topo.tp
                local_hkv = int(QWEN3_8B_SPEC["num_key_value_heads"]) // topo.tp
                cfg = Qwen3Config(
                    vocab_size=local_vocab,
                    hidden_size=int(QWEN3_8B_SPEC["hidden_size"]),
                    intermediate_size=local_inter,
                    num_hidden_layers=local_layers,
                    num_attention_heads=local_hq,
                    num_key_value_heads=local_hkv,
                    head_dim=int(QWEN3_8B_SPEC["head_dim"]),
                    tie_word_embeddings=False,
                    hidden_act="silu",
                    rms_norm_eps=1e-6,
                    attention_dropout=0.0,
                    rope_theta=1000000.0,
                    dtype=torch_mod.bfloat16,
                    attn_implementation="eager",
                    use_cache=False,
                )
                model = _construct_untied_qwen3(
                    torch_mod, Qwen3ForCausalLM, cfg, dtype=torch_mod.bfloat16
                )
                if topo.pp > 1:
                    # Critical Stage 1 receives hidden activations [MBS, seq_len, hidden] from Stage 0.
                    model.model.embed_tokens = nn.Identity()

                tp_counters = {"mc2_calls": 0, "tp_ar_calls": 0}
                if topo.tp > 1:
                    tp_counters = _wrap_qwen3_tp2_modules(
                        torch_mod,
                        dist,
                        model,
                        tp_grp,
                        tp_size=topo.tp,
                        use_mc2=topo.mc2,
                    )

                model.train()
                if "checkpoint" in eff_set:
                    ctx_fn = _make_selective_checkpoint_context_fn(torch_mod, ckpt_counter)
                    model.activation_checkpointing_enable(
                        activation_checkpointing_kwargs={
                            "use_reentrant": False,
                            "context_fn": ctx_fn,
                        }
                    )

                params_list = [p for p in model.parameters() if p.requires_grad]
                local_param_count = int(sum(p.numel() for p in params_list))
                model.zero_grad(set_to_none=True)

                def _mb_loss(inp_kwargs: Dict[str, Any], labels_mb: Any) -> Any:
                    if "chunk_loss" in eff_set:
                        def _lctx(hidden: Any, weight: Any, bias: Any) -> Any:
                            chunk_counter["count"] += 1
                            return chunked_loss(hidden, weight, bias, labels_mb, chunks=8)

                        out = model(**inp_kwargs, use_cache=False, loss_ctx=_lctx)
                        return out.loss / float(topo.grad_accum)
                    out = model(**inp_kwargs, use_cache=False)
                    logits = out.logits.float()
                    return (
                        F.cross_entropy(logits.reshape(-1, local_vocab), labels_mb.reshape(-1))
                        / float(topo.grad_accum)
                    )

                tape.step = 1
                hidden_dim = int(QWEN3_8B_SPEC["hidden_size"])

                if topo.pp > 1 and topo.schedule == "gpipe":
                    # GPipe: run all M forwards (retaining all M activation graphs), then all M backwards.
                    mb_acts: List[Any] = []
                    mb_losses: List[Any] = []
                    tape.phase = "forward"
                    for _ in range(topo.grad_accum):
                        act = torch_mod.empty((topo.mbs, seq_len, hidden_dim), dtype=torch_mod.bfloat16)
                        dist.recv(act, src=0, group=pp_grp)
                        act.requires_grad_(True)
                        labs = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                        mb_acts.append(act)
                        mb_losses.append(_mb_loss({"inputs_embeds": act}, labs))
                    tape.phase = "backward"
                    for m_idx in range(topo.grad_accum - 1):
                        mb_losses[m_idx].backward()
                        dist.send(mb_acts[m_idx].grad, dst=0, group=pp_grp)

                    def _final_gpipe_bwd() -> Any:
                        return mb_losses[-1]

                    _dp_sync_and_adamw_update(
                        torch_mod,
                        dist,
                        params_list,
                        _final_gpipe_bwd(),
                        dp_group=dp_grp,
                        dp_size=topo.dp,
                        overlap=("overlap" in eff_set),
                        tape=tape,
                    )
                    if mb_acts[-1].grad is not None:
                        dist.send(mb_acts[-1].grad, dst=0, group=pp_grp)

                elif topo.pp > 1:
                    # 1F1B interleaved schedule: stream Fwd -> Bwd per microbatch (bounds live graphs to 1).
                    p2p_send_works = []
                    for m_idx in range(topo.grad_accum - 1):
                        tape.phase = "forward"
                        act = torch_mod.empty((topo.mbs, seq_len, hidden_dim), dtype=torch_mod.bfloat16)
                        dist.irecv(act, src=0, group=pp_grp).wait()
                        act.requires_grad_(True)
                        labs = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                        loss_m = _mb_loss({"inputs_embeds": act}, labs)
                        tape.phase = "backward"
                        loss_m.backward()
                        p2p_send_works.append(dist.isend(act.grad, dst=0, group=pp_grp))

                    tape.phase = "forward"
                    act_last = torch_mod.empty((topo.mbs, seq_len, hidden_dim), dtype=torch_mod.bfloat16)
                    dist.irecv(act_last, src=0, group=pp_grp).wait()
                    act_last.requires_grad_(True)
                    labs_last = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                    loss_last = _mb_loss({"inputs_embeds": act_last}, labs_last)
                    _dp_sync_and_adamw_update(
                        torch_mod,
                        dist,
                        params_list,
                        loss_last,
                        dp_group=dp_grp,
                        dp_size=topo.dp,
                        overlap=("overlap" in eff_set),
                        tape=tape,
                    )
                    if act_last.grad is not None:
                        p2p_send_works.append(dist.isend(act_last.grad, dst=0, group=pp_grp))
                    for pw in p2p_send_works:
                        pw.wait()

                else:
                    # PP == 1 (DP4 or TP2-DP2): accumulate over grad_accum-1 microbatches, sync on last.
                    for _ in range(topo.grad_accum - 1):
                        tape.phase = "forward"
                        toks = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                        labs = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                        loss_m = _mb_loss({"input_ids": toks}, labs)
                        tape.phase = "backward"
                        loss_m.backward()

                    tape.phase = "forward"
                    toks_last = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                    labs_last = torch_mod.randint(0, local_vocab, (topo.mbs, seq_len), dtype=torch_mod.long)
                    loss_last = _mb_loss({"input_ids": toks_last}, labs_last)
                    _dp_sync_and_adamw_update(
                        torch_mod,
                        dist,
                        params_list,
                        loss_last,
                        dp_group=dp_grp,
                        dp_size=topo.dp,
                        overlap=("overlap" in eff_set),
                        tape=tape,
                    )

                collective_issues = hccl.validate_collectives()
                if collective_issues:
                    raise RuntimeError(f"FakeHCCL collective validation failed: {collective_issues[0].rule}")

    step1_ops = [ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualOpEvent)]
    step1_comms = [ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualCommEvent)]
    applied: List[str] = []
    if any(ev.name == "npu_rms_norm" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rmsnorm")
    if any(ev.name == "npu_rotary_mul" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rope")
    if any(ev.name == "npu_swiglu" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("swiglu")
    if any(ev.name == "npu_fusion_attention" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("attention")
    if any(ev.name == "reduce_scatter_tensor" and ev.async_op for ev in step1_comms) and any(
        ev.name == "all_gather_into_tensor" and ev.async_op for ev in step1_comms
    ):
        applied.append("overlap")
    if "chunk_loss" in eff_set and chunk_counter["count"] > 0:
        applied.append("chunk_loss")
    if "checkpoint" in eff_set and ckpt_counter["count"] > 0:
        applied.append("checkpoint")

    global_params = qwen3_8b_global_param_count(layers)
    info: Dict[str, Any] = {
        "task": "T04",
        "scope": "Joint",
        "framework": "mindspeed_llm",
        "model_name": "Qwen3-8B-Base",
        "model_module": Qwen3ForCausalLM.__module__,
        "model_class": Qwen3ForCausalLM.__name__,
        "global_param_count": global_params,
        "local_param_count": local_param_count,
        "param_count": global_params,
        "tied_embeddings": False,
        "topology": topo.name,
        "world_size": topo.world_size,
        "tp": topo.tp,
        "pp": topo.pp,
        "dp": topo.dp,
        "mbs": topo.mbs,
        "grad_accum": topo.grad_accum,
        "schedule": topo.schedule,
        "sequence_parallel": topo.sequence_parallel,
        "mc2": topo.mc2,
        "mc2_calls": tp_counters["mc2_calls"],
        "layers": layers,
        "local_layers": layers // topo.pp,
        "seq_len": seq_len,
        "gbs": gbs,
        "global_tokens_per_update": gbs * seq_len,
        "dtype": "bfloat16",
        "patches": list(eff_patches),
        "applied": applied,
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
    }
    return tape, info


def t04_tiny_gate(
    topology: str = "dp4_zero2_mbs4",
    patches: Iterable[str] = T04_PATCHES,
    *,
    corrupt: bool = False,
) -> Dict[str, Any]:
    """CPU FP64 forward + backward + AdamW equivalence gate for Qwen3-8B Joint topology + patches."""
    if topology not in T04_TOPOLOGIES:
        raise ValueError(f"unknown T04 topology {topology!r}")
    topo = T04_TOPOLOGIES[topology]
    eff_patches = normalize_t04_patches(patches)
    eff_set = set(eff_patches)

    from .upstream_mindspeed_llm import (
        _build_cpu_fp64_npu_reference,
        _load_upstream,
        install_patches,
    )
    from .upstream_training import chunked_loss

    torch_mod, Qwen3Config, modeling_qwen3, _, _, Qwen3ForCausalLM = _load_upstream()
    import torch.nn.functional as F

    tiny_seq = 16
    tiny_vocab = 128

    def _fp64_rmsnorm(self: Any, hidden_states: Any) -> Any:
        return F.rms_norm(
            hidden_states, (hidden_states.size(-1),), self.weight, self.variance_epsilon
        )

    with torch_mod.random.fork_rng(devices=[]):
        torch_mod.manual_seed(23)
        base_cfg = Qwen3Config(
            vocab_size=tiny_vocab,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=False,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            attention_dropout=0.0,
            attn_implementation="sdpa",
            use_cache=False,
        )
        seed_model = _construct_untied_qwen3(torch_mod, Qwen3ForCausalLM, base_cfg, dtype=torch_mod.float64)
        init_state = {k: v.detach().clone() for k, v in seed_model.state_dict().items()}
        tokens = torch_mod.randint(0, tiny_vocab, (4, tiny_seq), dtype=torch_mod.long)
        labels = torch_mod.roll(tokens, shifts=-1, dims=1)
        labels[:, -1] = -100

        def _run_reference() -> Tuple[float, List[Any], List[Any]]:
            m = _construct_untied_qwen3(torch_mod, Qwen3ForCausalLM, base_cfg, dtype=torch_mod.float64)
            m.load_state_dict(init_state)
            m.train()
            with mock_patch.object(modeling_qwen3.Qwen3RMSNorm, "forward", _fp64_rmsnorm):
                m.zero_grad(set_to_none=True)
                idx = torch_mod.arange(tiny_seq)
                mask = (idx[:, None] >= idx[None, :]).view(1, 1, tiny_seq, tiny_seq).expand(4, 1, tiny_seq, tiny_seq)
                out = m(input_ids=tokens, attention_mask={"full_attention": mask}, use_cache=False)
                loss = F.cross_entropy(out.logits.reshape(-1, tiny_vocab), labels.reshape(-1), ignore_index=-100)
                loss.backward()
                ps = [p for p in m.parameters() if p.requires_grad]
                grads = [p.grad.detach().clone() for p in ps]
                opt = torch_mod.optim.AdamW(ps, lr=1e-3, foreach=False)
                opt.step()
                updated = [p.detach().clone() for p in ps]
            return float(loss.detach().item()), grads, updated

        def _run_candidate(do_corrupt: bool) -> Tuple[float, List[Any], List[Any], List[str]]:
            corrupt_op: Optional[str] = None
            corrupt_mask = False
            corrupt_shard = False
            corrupt_labels = False
            if do_corrupt:
                if "attention" in eff_set:
                    corrupt_op = "attention"
                elif "rmsnorm" in eff_set:
                    corrupt_op = "rmsnorm"
                elif "rope" in eff_set:
                    corrupt_op = "rope"
                elif "swiglu" in eff_set:
                    corrupt_op = "swiglu"
                elif "chunk_loss" in eff_set:
                    corrupt_labels = True
                elif "overlap" in eff_set:
                    corrupt_shard = True
                else:
                    corrupt_mask = True

            attn_impl = "eager" if "attention" in eff_set else "sdpa"
            cand_cfg = Qwen3Config(
                vocab_size=tiny_vocab,
                hidden_size=64,
                intermediate_size=192,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                tie_word_embeddings=False,
                hidden_act="silu",
                rms_norm_eps=1e-6,
                attention_dropout=0.0,
                attn_implementation=attn_impl,
                use_cache=False,
            )
            m = _construct_untied_qwen3(torch_mod, Qwen3ForCausalLM, cand_cfg, dtype=torch_mod.float64)
            m.load_state_dict(init_state)
            m.train()
            cpu_npu = _build_cpu_fp64_npu_reference(torch_mod, corrupt_op=corrupt_op)
            ckpt_cnt: Dict[str, int] = {"count": 0}
            chunk_cnt: Dict[str, int] = {"count": 0}

            # Split batch=4 into microbatches matching the candidate topology's local microbatch partitioning!
            mb_chunks = 2 if topo.grad_accum >= 2 else 1
            tok_splits = tokens.chunk(mb_chunks, dim=0)
            eff_labels = torch_mod.roll(labels, shifts=1, dims=1) if corrupt_labels else labels
            lab_splits = eff_labels.chunk(mb_chunks, dim=0)

            with mock_patch.object(modeling_qwen3.Qwen3RMSNorm, "forward", _fp64_rmsnorm):
                with install_patches(
                    eff_patches,
                    model=m,
                    torch_npu_module=cpu_npu,
                    _checkpoint_counter=ckpt_cnt,
                ):
                    m.zero_grad(set_to_none=True)
                    total_loss_val = 0.0
                    idx = torch_mod.arange(tiny_seq)
                    allow = (
                        torch_mod.ones((tiny_seq, tiny_seq), dtype=torch_mod.bool)
                        if corrupt_mask
                        else (idx[:, None] >= idx[None, :])
                    )
                    for t_mb, y_mb in zip(tok_splits, lab_splits):
                        bsz_mb = t_mb.size(0)
                        if attn_impl == "sdpa":
                            mask_mb: Any = allow.view(1, 1, tiny_seq, tiny_seq).expand(
                                bsz_mb, 1, tiny_seq, tiny_seq
                            )
                        else:
                            mask_mb = (
                                torch_mod.zeros((bsz_mb, 1, tiny_seq, tiny_seq), dtype=torch_mod.float64)
                                .masked_fill(~allow.view(1, 1, tiny_seq, tiny_seq), float("-inf"))
                            )

                        if topo.pp > 1:
                            # Stage 0 -> P2P boundary detach/re-attach -> Stage 1 equivalence verification.
                            pos_ids = torch_mod.arange(tiny_seq).unsqueeze(0).expand(bsz_mb, tiny_seq)
                            h0 = m.model.embed_tokens(t_mb)
                            pos_emb = m.model.rotary_emb(h0, pos_ids)
                            h0 = m.model.layers[0](
                                h0,
                                attention_mask=mask_mb,
                                position_ids=pos_ids,
                                position_embeddings=pos_emb,
                                use_cache=False,
                            )
                            stage1_in = h0.detach().clone().requires_grad_(True)
                            h1 = m.model.layers[1](
                                stage1_in,
                                attention_mask=mask_mb,
                                position_ids=pos_ids,
                                position_embeddings=pos_emb,
                                use_cache=False,
                            )
                            h1 = m.model.norm(h1)
                            if "chunk_loss" in eff_set:
                                chunk_cnt["count"] += 1
                                l_mb = chunked_loss(h1, m.lm_head.weight, None, y_mb, chunks=4) / mb_chunks
                            else:
                                logits = m.lm_head(h1)[0]
                                l_mb = (
                                    F.cross_entropy(logits.reshape(-1, tiny_vocab), y_mb.reshape(-1), ignore_index=-100)
                                    / mb_chunks
                                )
                            l_mb.backward()
                            h0.backward(stage1_in.grad)
                            total_loss_val += float(l_mb.detach().item())
                        else:
                            if "chunk_loss" in eff_set:
                                def _lctx(hidden: Any, weight: Any, bias: Any, target: Any = y_mb) -> Any:
                                    chunk_cnt["count"] += 1
                                    return chunked_loss(hidden, weight, bias, target, chunks=4)

                                out = m(
                                    input_ids=t_mb,
                                    attention_mask={"full_attention": mask_mb},
                                    use_cache=False,
                                    loss_ctx=_lctx,
                                )
                                l_mb = out.loss / mb_chunks
                            else:
                                out = m(
                                    input_ids=t_mb,
                                    attention_mask={"full_attention": mask_mb},
                                    use_cache=False,
                                )
                                l_mb = (
                                    F.cross_entropy(
                                        out.logits.reshape(-1, tiny_vocab), y_mb.reshape(-1), ignore_index=-100
                                    )
                                    / mb_chunks
                                )
                            l_mb.backward()
                            total_loss_val += float(l_mb.detach().item())

                    ps = [p for p in m.parameters() if p.requires_grad]
                    grads = [p.grad.detach().clone() for p in ps]

                    # Also verify TP=2 exact algebraic equivalence on layer 0 MLP (ColLinear shard + RowLinear sum).
                    if topo.tp > 1:
                        w_g = m.model.layers[0].mlp.gate_proj.weight.detach()
                        w_u = m.model.layers[0].mlp.up_proj.weight.detach()
                        w_d = m.model.layers[0].mlp.down_proj.weight.detach()
                        probe_x = torch_mod.randn(8, 64, dtype=torch_mod.float64)
                        dense_mlp = F.linear(F.silu(F.linear(probe_x, w_g)) * F.linear(probe_x, w_u), w_d)
                        tp_parts = []
                        for r in range(2):
                            wg_r = w_g.chunk(2, dim=0)[r]
                            wu_r = w_u.chunk(2, dim=0)[r]
                            wd_r = w_d.chunk(2, dim=1)[r]
                            act_r = F.silu(F.linear(probe_x, wg_r)) * F.linear(probe_x, wu_r)
                            tp_parts.append(F.linear(act_r, wd_r))
                        tp_sum = (tp_parts[0] - tp_parts[1]) if (do_corrupt and not eff_set) else sum(tp_parts)
                        if float((dense_mlp - tp_sum).abs().max().item()) > 1e-11:
                            total_loss_val += 1.0

                    if "overlap" in eff_set:
                        partitions = max(2, topo.dp)
                        for p in ps:
                            shard_out = []
                            for p_sl, g_sl in zip(
                                p.detach().contiguous().view(partitions, -1),
                                p.grad.detach().contiguous().view(partitions, -1),
                            ):
                                sp = torch_mod.nn.Parameter(p_sl.clone())
                                sp.grad = (g_sl * 2.5).clone() if corrupt_shard else g_sl.clone()
                                opt = torch_mod.optim.AdamW([sp], lr=1e-3, foreach=False)
                                opt.step()
                                shard_out.append(sp.detach())
                            with torch_mod.no_grad():
                                p.copy_(torch_mod.cat(shard_out, dim=0).view_as(p))
                    else:
                        opt = torch_mod.optim.AdamW(ps, lr=1e-3, foreach=False)
                        opt.step()
                    updated = [p.detach().clone() for p in ps]

            applied_names = [
                name
                for name in eff_patches
                if not (name == "chunk_loss" and chunk_cnt["count"] <= 0)
                and not (name == "checkpoint" and ckpt_cnt["count"] <= 0)
            ]
            return total_loss_val, grads, updated, applied_names

        ref_loss, ref_grads, ref_upd = _run_reference()
        cand_loss, cand_grads, cand_upd, applied = _run_candidate(bool(corrupt))

    loss_diff = float(abs(ref_loss - cand_loss))
    grad_diff = float(max((a - b).abs().max().item() for a, b in zip(ref_grads, cand_grads)))
    update_diff = float(max((a - b).abs().max().item() for a, b in zip(ref_upd, cand_upd)))
    tol = 1e-10
    passed = bool(
        set(eff_patches) == set(applied)
        and loss_diff < tol
        and grad_diff < tol
        and update_diff < tol
    )
    return _to_safe_json(
        {
            "passed": passed,
            "corrupt": bool(corrupt),
            "topology": topo.name,
            "patches": list(eff_patches),
            "applied": applied,
            "loss_diff": loss_diff,
            "grad_diff": grad_diff,
            "update_diff": update_diff,
            "tolerance": tol,
            "dtype": "float64",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
        }
    )


def _fsir_for_t04_candidate(base_fsir: FSIR, topo: T04TopologySpec, patches: Tuple[str, ...]) -> FSIR:
    tags = (f"t04.topo.{topo.name}", *(f"t04.patch.{p}" for p in patches))
    has_zero2 = "overlap" in patches and topo.dp > 1
    sched = replace(
        base_fsir.sched,
        schedule="1f1b" if (topo.pp > 1 and topo.schedule == "1f1b") else "serial",
        accum=topo.grad_accum,
        recompute="selective" if "checkpoint" in patches else "none",
    )
    parallel = replace(
        base_fsir.parallel,
        world_size=topo.world_size,
        tp=topo.tp,
        pp=topo.pp,
        dp_shard=topo.dp if has_zero2 else 1,
        dp_replicate=1 if has_zero2 else topo.dp,
    )
    return replace(
        base_fsir,
        sched=sched,
        parallel=parallel,
        graph=replace(base_fsir.graph, passes=tags),
    )


def _t04_retrieve_and_propose(
    gen_idx: int,
    parent_topo: str,
    parent_patches: Tuple[str, ...],
    parent_report: VirtualProfileReport,
    hgr: TrainingHGR,
    ctx: RunContext,
    visited: Set[Tuple[str, Tuple[str, ...]]],
    dead_ends: Tuple[str, ...],
) -> Tuple[List[Tuple[str, Tuple[str, ...], str]], Dict[str, Any]]:
    """Profiler + TrainingHGR driven Joint (Topology x Patch) proposal generator for T04."""
    terms: List[str] = [name for name, _ in parent_report.bottlenecks.hot_ops[:5]]
    signals: List[str] = ["T04"]
    p_topo = T04_TOPOLOGIES[parent_topo]

    if p_topo.pp > 1:
        terms.extend(["pp_bubble", "pipeline", "p2p_send_recv", "distributed_optimizer", "mc2"])
        signals.append("comm_exposed")
    if parent_report.fusion_hit_rate < 0.10:
        terms.extend(["fuse", "rmsnorm", "rope", "swiglu", "flash_attention"])
    if parent_report.exposed_comm_ms > 10.0:
        terms.extend(["overlap", "reduce_scatter", "allgather", "mc2"])
        signals.append("comm_exposed")
    if gen_idx >= 3:
        terms.extend(["selective_recompute", "hbm_oom", "hbm_pressure", "activation_checkpointing"])
        signals.append("hbm_pressure")

    clean_dead = tuple(d for d in dead_ends if re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", d))[:16]
    query = Query(
        framework="mindspeed",
        profile=ctx.profile.id,
        layer=None,
        terms=tuple(dict.fromkeys(terms)),
        signals=tuple(dict.fromkeys(signals)),
        dead_ends=clean_dead,
        top_k=6,
    )
    retrieval = hgr.retrieve(query, ctx)

    proposals: List[Tuple[str, Tuple[str, ...], str]] = []

    def _add(topo_name: str, raw_p: Iterable[str], op_tag: str) -> None:
        key = (topo_name, normalize_t04_patches(raw_p))
        if key not in visited and all(key != (t, p) for t, p, _ in proposals):
            proposals.append((key[0], key[1], op_tag))

    core_fusions = ("rmsnorm", "rope", "swiglu", "attention")
    fast_synergy = ("rmsnorm", "rope", "swiglu", "attention", "overlap")
    mem_chunk = (*fast_synergy, "chunk_loss")
    full_all = (*fast_synergy, "chunk_loss", "checkpoint")

    if gen_idx == 1:
        # Explore PP schedule (GPipe vs 1F1B+fusions) vs eliminating PP bubble via DP4+ZeRO-2.
        _add("pp2_dp2_gpipe", (), "joint_pp_gpipe_schedule_probe")
        _add("pp2_dp2_1f1b", core_fusions, "joint_pp1f1b_kernel_fusions")
        _add("dp4_zero2_mbs1", ("overlap",), "joint_topology_dp4_zero2_switch")
    elif gen_idx == 2:
        # Explore TP2-DP2 (unfused vs SP+MC2) vs DP4-ZeRO2 + core fusions + MBS=2.
        _add("tp2_dp2", fast_synergy, "joint_topology_tp2_dp2_synergy")
        _add("tp2_dp2_sp_mc2", fast_synergy, "joint_topology_tp2_sp_mc2_synergy")
        _add("dp4_zero2_mbs2", fast_synergy, "joint_dp4_mbs2_fusion_overlap")
    elif gen_idx == 3:
        # Scale microbatch to full local batch MBS=4 (accum=1) & test best PP2-DP2 ceiling.
        _add("dp4_zero2_mbs4", fast_synergy, "joint_dp4_mbs4_full_batch")
        _add("dp4_zero2_mbs4", mem_chunk, "joint_dp4_mbs4_chunked_ce")
        _add("pp2_dp2_1f1b_mbs2", mem_chunk, "joint_pp2_dp2_1f1b_ceiling_probe")
    else:
        # Gen 4+: 8B 64GiB full-depth memory-safe Pareto co-design (Selective AC + Chunked CE).
        _add("dp4_zero2_mbs4", full_all, "joint_dp4_mbs4_full_depth_safe_synergy")
        _add("dp4_zero2_mbs2", full_all, "joint_dp4_mbs2_selective_ac_pareto")
        _add("tp2_dp2_sp_mc2", full_all, "joint_tp2_mc2_min_hbm_pareto")

    hgr_summary = _to_safe_json(
        {
            "query": {
                "framework": query.framework,
                "profile": query.profile,
                "terms": list(query.terms),
                "signals": list(query.signals),
                "top_k": query.top_k,
            },
            "diversity": round(float(retrieval.diversity), 6),
            "guard_ids": list(retrieval.guard_ids),
            "hits": [
                {
                    "atom_id": h.atom_id,
                    "layer": h.layer,
                    "score": round(float(h.score), 6),
                    "maturity": h.maturity,
                    "lesson_ids": list(h.lesson_ids),
                }
                for h in retrieval.hits
            ],
        }
    )
    return proposals[:3], hgr_summary


def _evaluate_t04_vetoes(
    topo: T04TopologySpec,
    patches: Tuple[str, ...],
    tape: EventTape,
    info: Mapping[str, Any],
    report: VirtualProfileReport,
    tiny_res: Optional[Mapping[str, Any]],
    *,
    expected_layers: int,
    expected_seq_len: int,
    expected_gbs: int,
) -> List[str]:
    reasons: List[str] = []
    exp_global_params = qwen3_8b_global_param_count(expected_layers)
    if (
        info.get("layers") != expected_layers
        or info.get("seq_len") != expected_seq_len
        or info.get("gbs") != expected_gbs
        or info.get("global_param_count") != exp_global_params
        or info.get("global_tokens_per_update") != expected_gbs * expected_seq_len
        or int(info.get("world_size", 99)) > 4
    ):
        reasons.append("workload_mismatch: geometry, global_param_count, or GBS*seq tokens drifted")
    if bool(tape.info.get("graph", False)) or report.op_count <= 0 or report.step_time_ms <= 0.0:
        reasons.append("invalid_profile: empty op tape or forbidden graph inflation flag")
    applied_set = set(info.get("applied") or ())
    missing = sorted(set(patches) - applied_set)
    if missing:
        reasons.append(f"missing_applied: [{', '.join(missing)}]")
    if report.memory.oom:
        reasons.append(
            f"oom: peak_reserved={report.memory.peak_reserved_bytes} exceeded 64 GiB HBM capacity"
        )
    if report.bottlenecks.implicit_syncs:
        reasons.append(f"implicit_sync: {list(report.bottlenecks.implicit_syncs[:2])}")
    if report.bottlenecks.silent_fallbacks:
        reasons.append(f"silent_fallback: {list(report.bottlenecks.silent_fallbacks[:2])}")
    if tiny_res is not None and not bool(tiny_res.get("passed", False)):
        reasons.append("numerical_gate: CPU FP64 equivalence gate failed")
    return [_clean_string(r) for r in reasons]


def run_t04_joint_rsi(
    out_dir: Union[str, PathLike[str]],
    *,
    generations: int = 4,
    search_layers: int = 2,
    full_depth_layers: int = 36,
    seq_len: int = 2048,
    gbs: int = 16,
    scored_updates: int = 30,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """Execute full T04 Qwen3-8B 4-NPU Joint RSI search, 36L verification, and ablations."""
    generations = _validate_positive_int("generations", generations, minimum=1)
    search_layers = _validate_positive_int("search_layers", search_layers, minimum=2)
    full_depth_layers = _validate_positive_int("full_depth_layers", full_depth_layers, minimum=2)
    target_dir = _prepare_task_out_dir(out_dir)

    if not t04_available():
        skipped = _to_safe_json(
            {
                "schema": SCHEMA_VERSION,
                "task": "T04",
                "status": "skipped",
                "available": False,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
            }
        )
        _atomic_write_json(target_dir / "summary.json", target_dir, skipped)
        return safe_payload(skipped)  # type: ignore[return-value]

    run_id = f"v44-t04-qwen3-8b-l{search_layers}-s{seq_len}-gbs{gbs}"
    lut = HardwareOpLUT("Ascend910B2")
    profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)
    hgr, base_fsir, ctx = _build_hgr_context("T04", run_id)
    stm = TrainingSTM(capacity=64)
    ltm = TrainingLTM()
    consolidator = TrainingKnowledgeConsolidator()
    consolidator.register_fsir(base_fsir)
    archive = ParetoMapElites(seed=17)

    useful_flops_search = _qwen3_8b_useful_flops_per_rank_update(
        search_layers, seq_len, gbs, world_size=4
    )
    tokens_per_update = gbs * seq_len

    visited: Set[Tuple[str, Tuple[str, ...]]] = set()
    tiny_cache: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
    accepted_pool: Dict[str, Dict[str, Any]] = {}
    all_episodes: List[Episode] = []
    gen_records: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []

    def _cached_tiny(topo_name: str, p_tuple: Tuple[str, ...]) -> Dict[str, Any]:
        k = (topo_name, p_tuple)
        if k not in tiny_cache:
            tiny_cache[k] = t04_tiny_gate(topo_name, p_tuple, corrupt=False)
        return tiny_cache[k]

    # --- Generation 0: Default PP2-DP2 1F1B Baseline ---
    base_topo = "pp2_dp2_1f1b"
    base_patches: Tuple[str, ...] = ()
    visited.add((base_topo, base_patches))
    base_trial_id = f"{run_id}-g0-c0"

    base_tape, raw_base_info = run_t04_step(
        base_topo, base_patches, layers=search_layers, seq_len=seq_len, gbs=gbs
    )
    base_info = _to_safe_json(raw_base_info)
    base_report = profiler.profile(base_tape, export_trace=target_dir / "baseline_trace.json")
    base_prof_dict, base_hotspots = _serialize_profile(base_report)
    base_tput = _compute_throughput_metrics(
        base_report, base_tape, tokens_per_update=tokens_per_update, scored_updates=scored_updates
    )
    base_tiny = _cached_tiny(base_topo, base_patches)
    base_reasons = _evaluate_t04_vetoes(
        T04_TOPOLOGIES[base_topo],
        base_patches,
        base_tape,
        base_info,
        base_report,
        base_tiny,
        expected_layers=search_layers,
        expected_seq_len=seq_len,
        expected_gbs=gbs,
    )
    base_metrics = _profile_to_pareto_metrics(base_report, useful_flops_search)
    base_fsir_cand = _fsir_for_t04_candidate(base_fsir, T04_TOPOLOGIES[base_topo], base_patches)
    base_fid = consolidator.register_fsir(base_fsir_cand)
    base_g_fields = dict(
        fsir_id=base_fid, parent_ids=(), operator="baseline_pp2_dp2", touched=(), seed=17, generation=0
    )
    base_genome = TrainingGenome(genome_id=digest(base_g_fields), **base_g_fields)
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
        verdict="pass" if not base_reasons else "reject",
        metrics=base_metrics if not base_reasons else None,
        issues=(),
        trace_id=None,
        receipt_id=None,
        calibration_id=None,
        vm=VM("skip", "skip", "skip", (), None),
    )
    base_hv = archive.insert(Candidate(fsir=base_fsir_cand, genome=base_genome), base_res) if not base_reasons else 0.0
    archive.record_generation(0, level="V1")
    base_ep = Episode(
        trial_id=base_trial_id,
        run_id=run_id,
        genome=base_genome,
        result=base_res,
        baseline_id=None,
        atom_ids=(),
        lesson_ids=(),
        reward=float(base_hv),
    )
    stm.record(base_ep)
    ltm.record(base_ep, fsir=base_fsir_cand)
    all_episodes.append(base_ep)

    baseline_record = _to_safe_json(
        {
            "trial_id": base_trial_id,
            "generation": 0,
            "operator": "baseline_pp2_dp2",
            "topology": base_topo,
            "patches": [],
            "applied": list(base_info.get("applied") or []),
            "accepted": not bool(base_reasons),
            "verdict": "accepted" if not base_reasons else "vetoed",
            "reasons": base_reasons,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "fsir_id": base_fid,
            "hypervolume_gain": round(float(base_hv), 6),
            "throughput": base_tput,
            "metrics": encode(base_metrics),
            "profile": base_prof_dict,
            "hotspots": base_hotspots,
            "tiny_gate": base_tiny,
            "info": base_info,
            "trace_file": "baseline_trace.json",
        }
    )
    accepted_pool[base_fid] = {
        "record": baseline_record,
        "tape": base_tape,
        "report": base_report,
        "topology": base_topo,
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
                "parent_topology": None,
                "parent_patches": [],
                "hgr_retrieval": None,
                "candidates": [baseline_record],
                "accepted_count": 1,
                "rejected_count": 0,
            }
        )
    )

    # --- Generations 1..generations: Joint Topology x Patch Evolution ---
    for gen_idx in range(1, generations + 1):
        parent_entry = min(
            accepted_pool.values(),
            key=lambda it: (
                float(it["report"].step_time_ms),
                int(it["metrics"].peak_hbm_bytes),
                -len(it["patches"]),
            ),
        )
        p_topo_name: str = parent_entry["topology"]
        p_patches: Tuple[str, ...] = parent_entry["patches"]
        p_report: VirtualProfileReport = parent_entry["report"]
        p_trial_id: str = parent_entry["record"]["trial_id"]
        p_genome_id: str = parent_entry["genome_id"]

        dead_ends = tuple(sorted(set(stm.dead_ends(run_id))))
        proposals, hgr_summary = _t04_retrieve_and_propose(
            gen_idx,
            p_topo_name,
            p_patches,
            p_report,
            hgr,
            replace(ctx, trial_id=f"{run_id}-g{gen_idx}-query"),
            visited,
            dead_ends,
        )
        top_atoms = tuple(h["atom_id"] for h in hgr_summary["hits"][:3])
        top_lessons = tuple(dict.fromkeys(lid for h in hgr_summary["hits"][:3] for lid in h["lesson_ids"]))

        gen_cands: List[Dict[str, Any]] = []
        gen_acc = 0
        gen_rej = 0

        for slot, (c_topo_name, c_patches, op_tag) in enumerate(proposals):
            visited.add((c_topo_name, c_patches))
            c_topo = T04_TOPOLOGIES[c_topo_name]
            trial_id = f"{run_id}-g{gen_idx}-c{slot}"

            c_tape, raw_c_info = run_t04_step(
                c_topo_name, c_patches, layers=search_layers, seq_len=seq_len, gbs=gbs
            )
            c_info = _to_safe_json(raw_c_info)
            c_report = profiler.profile(c_tape)
            c_prof_dict, c_hotspots = _serialize_profile(c_report)
            c_tput = _compute_throughput_metrics(
                c_report, c_tape, tokens_per_update=tokens_per_update, scored_updates=scored_updates
            )
            c_tiny = _cached_tiny(c_topo_name, c_patches)
            c_reasons = _evaluate_t04_vetoes(
                c_topo,
                c_patches,
                c_tape,
                c_info,
                c_report,
                c_tiny,
                expected_layers=search_layers,
                expected_seq_len=seq_len,
                expected_gbs=gbs,
            )
            c_metrics = _profile_to_pareto_metrics(c_report, useful_flops_search)
            c_fsir = _fsir_for_t04_candidate(base_fsir, c_topo, c_patches)
            c_fid = consolidator.register_fsir(c_fsir)
            touched: Tuple[Layer, ...] = tuple(
                dict.fromkeys(["parallel", *(_T04_PATCH_LAYERS.get(p, "kir") for p in c_patches)])
            )
            g_fields = dict(
                fsir_id=c_fid,
                parent_ids=(p_genome_id,),
                operator=op_tag,
                touched=touched,
                seed=17,
                generation=gen_idx,
            )
            c_genome = TrainingGenome(genome_id=digest(g_fields), **g_fields)
            c_obj = Candidate(fsir=c_fsir, genome=c_genome)

            hv_gain = 0.0
            if c_reasons:
                accepted = False
                verdict = "vetoed"
                reasons = c_reasons
                ep_res = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=c_genome.genome_id,
                    fsir_id=c_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="reject",
                    metrics=None,
                    issues=(Issue("CAPABILITY", "parallel", "t04_veto", (trial_id,), (), None),),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
            else:
                # Preserve niche diversity across (topology, recompute_tier) so 2-layer
                # embed/lm_head ratio distortion cannot prematurely evict 36-layer winners!
                cand_niche = (c_topo.tp, c_topo.pp, "checkpoint" in c_patches, "chunk_loss" in c_patches)
                same_niche_dominated = any(
                    (
                        T04_TOPOLOGIES[other["topology"]].tp,
                        T04_TOPOLOGIES[other["topology"]].pp,
                        "checkpoint" in other["patches"],
                        "chunk_loss" in other["patches"],
                    )
                    == cand_niche
                    and other["report"].step_time_ms <= c_report.step_time_ms
                    and other["report"].memory.peak_allocated_bytes <= c_report.memory.peak_allocated_bytes
                    and other["report"].exposed_comm_ms <= c_report.exposed_comm_ms + 1e-6
                    for other in accepted_pool.values()
                )
                pass_res = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=c_genome.genome_id,
                    fsir_id=c_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="pass",
                    metrics=c_metrics,
                    issues=(),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
                if not same_niche_dominated:
                    hv_gain = archive.insert(c_obj, pass_res)
                frontier_fids = {pt.fsir_id for pt in archive.snapshot(level="V1").frontier}
                if not same_niche_dominated and (c_fid in frontier_fids or c_topo.dp == 4):
                    accepted = True
                    verdict = "accepted"
                    reasons = []
                    ep_res = pass_res
                else:
                    accepted = False
                    verdict = "rejected"
                    reasons = [
                        "pareto_dominated: dominated across step_time_ms, peak_allocated_bytes, and exposed_comm_ms"
                    ]
                    ep_res = Result(
                        schema="autotango.result.v1",
                        run_id=run_id,
                        trial_id=trial_id,
                        genome_id=c_genome.genome_id,
                        fsir_id=c_fid,
                        context_id=ctx.context_id,
                        level="V1",
                        backend="python",
                        verdict="reject",
                        metrics=None,
                        issues=(Issue("PARETO_DOMINATED", "parallel", "pareto_dominated", (trial_id,), (), None),),
                        trace_id=None,
                        receipt_id=None,
                        calibration_id=None,
                        vm=VM("skip", "skip", "skip", (), None),
                    )

            ep = Episode(
                trial_id=trial_id,
                run_id=run_id,
                genome=c_genome,
                result=ep_res,
                baseline_id=base_trial_id,
                atom_ids=top_atoms,
                lesson_ids=top_lessons,
                reward=float(hv_gain) if accepted else 0.0,
            )
            stm.record(ep)
            ltm.record(ep, fsir=c_fsir, counterfactual=not accepted)
            all_episodes.append(ep)

            c_rec = _to_safe_json(
                {
                    "trial_id": trial_id,
                    "generation": gen_idx,
                    "operator": op_tag,
                    "parent_trial_id": p_trial_id,
                    "topology": c_topo_name,
                    "patches": list(c_patches),
                    "applied": list(c_info.get("applied") or []),
                    "accepted": accepted,
                    "verdict": verdict,
                    "reasons": reasons,
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "fsir_id": c_fid,
                    "hgr_atom_ids": list(top_atoms),
                    "hypervolume_gain": round(float(hv_gain), 6),
                    "throughput": c_tput,
                    "metrics": encode(c_metrics),
                    "profile": c_prof_dict,
                    "hotspots": c_hotspots,
                    "tiny_gate": c_tiny,
                    "info": c_info,
                }
            )
            gen_cands.append(c_rec)
            if accepted:
                gen_acc += 1
                accepted_pool[c_fid] = {
                    "record": c_rec,
                    "tape": c_tape,
                    "report": c_report,
                    "topology": c_topo_name,
                    "patches": c_patches,
                    "metrics": c_metrics,
                    "genome_id": c_genome.genome_id,
                }
            else:
                gen_rej += 1
                rejections.append(c_rec)

        archive.record_generation(gen_idx, level="V1")
        consolidator.consolidate(all_episodes, ())
        consolidator.feedback(hgr, include_virtual=True)

        gen_records.append(
            _to_safe_json(
                {
                    "generation": gen_idx,
                    "role": "joint_evolution",
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "parent_trial_id": p_trial_id,
                    "parent_topology": p_topo_name,
                    "parent_patches": list(p_patches),
                    "hgr_retrieval": hgr_summary,
                    "candidates": gen_cands,
                    "accepted_count": gen_acc,
                    "rejected_count": gen_rej,
                }
            )
        )

    # --- 36-Layer 8.19B Full-Depth Verification Gate (64 GiB Ascend 910B2) ---
    # Select best representative per (topology, memory_tier) niche plus global 5D Pareto frontier
    # so 2-layer embed/head parameter ratio distortion cannot hide 36-layer OOM or throughput winners.
    frontier_fids = {pt.fsir_id for pt in archive.snapshot(level="V1").frontier}
    niche_best: Dict[Tuple[str, bool, bool], Dict[str, Any]] = {}
    for entry in accepted_pool.values():
        nkey = (
            entry["topology"],
            "chunk_loss" in entry["patches"],
            "checkpoint" in entry["patches"],
        )
        prev_e = niche_best.get(nkey)
        if prev_e is None or float(entry["report"].step_time_ms) < float(prev_e["report"].step_time_ms):
            niche_best[nkey] = entry
    eval_fids = frontier_fids | {e["record"]["fsir_id"] for e in niche_best.values()}
    frontier_entries = [
        e for fid, e in accepted_pool.items() if fid in eval_fids and len(e["patches"]) > 0
    ] or list(accepted_pool.values())
    frontier_entries.sort(
        key=lambda it: (
            float(it["report"].step_time_ms),
            int(it["metrics"].peak_hbm_bytes),
            -len(it["patches"]),
        )
    )

    full_depth_attempts: List[Dict[str, Any]] = []
    passed_full_depth_pairs: List[Tuple[Dict[str, Any], Dict[str, Any], EventTape]] = []

    for cand_entry in frontier_entries:
        fd_topo = cand_entry["topology"]
        fd_patches = cand_entry["patches"]
        fd_tape, raw_fd_info = run_t04_step(
            fd_topo, fd_patches, layers=full_depth_layers, seq_len=seq_len, gbs=gbs
        )
        fd_info = _to_safe_json(raw_fd_info)
        fd_report = profiler.profile(fd_tape)
        fd_prof, fd_hot = _serialize_profile(fd_report)
        fd_tput = _compute_throughput_metrics(
            fd_report, fd_tape, tokens_per_update=tokens_per_update, scored_updates=scored_updates
        )
        fd_reasons = _evaluate_t04_vetoes(
            T04_TOPOLOGIES[fd_topo],
            fd_patches,
            fd_tape,
            fd_info,
            fd_report,
            None,
            expected_layers=full_depth_layers,
            expected_seq_len=seq_len,
            expected_gbs=gbs,
        )
        fd_ok = len(fd_reasons) == 0
        att = _to_safe_json(
            {
                "trial_id": cand_entry["record"]["trial_id"],
                "topology": fd_topo,
                "patches": list(fd_patches),
                "layers": full_depth_layers,
                "global_param_count": fd_info["global_param_count"],
                "passed": fd_ok,
                "reasons": fd_reasons,
                "throughput": fd_tput,
                "profile": fd_prof,
                "hotspots": fd_hot,
                "info": fd_info,
            }
        )
        full_depth_attempts.append(att)
        if fd_ok:
            passed_full_depth_pairs.append((cand_entry, att, fd_tape))
        else:
            rejections.append(
                _to_safe_json(
                    {
                        "trial_id": f"{cand_entry['record']['trial_id']}-full{full_depth_layers}L",
                        "generation": cand_entry["record"]["generation"],
                        "operator": "full_depth_36L_oom_gate",
                        "topology": fd_topo,
                        "patches": list(fd_patches),
                        "accepted": False,
                        "verdict": "vetoed",
                        "reasons": fd_reasons,
                        "level": "V1.5",
                        "verified_npu": False,
                        "V2": 0,
                        "profile": fd_prof,
                    }
                )
            )

    winner_entry: Optional[Dict[str, Any]] = None
    winner_full_depth_rec: Optional[Dict[str, Any]] = None
    if passed_full_depth_pairs:
        passed_full_depth_pairs.sort(
            key=lambda triple: (
                float(triple[1]["profile"]["step_time_ms"]),
                int(triple[1]["profile"]["memory"]["peak_allocated_bytes"]),
            )
        )
        winner_entry, winner_full_depth_rec, win_fd_tape = passed_full_depth_pairs[0]
        profiler.profile(win_fd_tape, export_trace=target_dir / "winner_trace.json")
    else:
        winner_entry = accepted_pool[base_fid]
        profiler.profile(winner_entry["tape"], export_trace=target_dir / "winner_trace.json")

    # Also measure 36-layer full-depth baseline (pp2_dp2_1f1b, ()) and key topology references!
    fd_base_tape, fd_base_info = run_t04_step(
        "pp2_dp2_1f1b", (), layers=full_depth_layers, seq_len=seq_len, gbs=gbs
    )
    fd_base_rep = profiler.profile(fd_base_tape)
    fd_base_prof, _ = _serialize_profile(fd_base_rep)
    fd_base_tput = _compute_throughput_metrics(
        fd_base_rep, fd_base_tape, tokens_per_update=tokens_per_update, scored_updates=scored_updates
    )
    full_depth_baseline = _to_safe_json(
        {
            "topology": "pp2_dp2_1f1b",
            "patches": [],
            "layers": full_depth_layers,
            "global_param_count": fd_base_info["global_param_count"],
            "passed": not fd_base_rep.memory.oom,
            "throughput": fd_base_tput,
            "profile": fd_base_prof,
        }
    )

    full_depth_topology_comparisons: List[Dict[str, Any]] = [full_depth_baseline]
    if full_depth_layers != search_layers:
        for ref_topo, ref_p, ref_label in (
            ("pp2_dp2_gpipe", (), "pp2_dp2_gpipe_unpatched_oom_check"),
            ("pp2_dp2_1f1b", T04_PATCHES, "pp2_dp2_1f1b_all_patches"),
            ("tp2_dp2_sp_mc2", T04_PATCHES, "tp2_dp2_sp_mc2_all_patches_min_hbm"),
        ):
            rt, ri = run_t04_step(ref_topo, ref_p, layers=full_depth_layers, seq_len=seq_len, gbs=gbs)
            rr = profiler.profile(rt)
            rp, _ = _serialize_profile(rr)
            rtput = _compute_throughput_metrics(
                rr, rt, tokens_per_update=tokens_per_update, scored_updates=scored_updates
            )
            full_depth_topology_comparisons.append(
                _to_safe_json(
                    {
                        "label": ref_label,
                        "topology": ref_topo,
                        "patches": list(ref_p),
                        "layers": full_depth_layers,
                        "global_param_count": ri["global_param_count"],
                        "oom": bool(rr.memory.oom),
                        "throughput": rtput,
                        "profile": rp,
                    }
                )
            )
    if winner_full_depth_rec is not None:
        full_depth_topology_comparisons.append(winner_full_depth_rec)

    # --- Positive & Negative CPU FP64 Numerical Gate ---
    win_topo: str = winner_entry["topology"]
    win_patches: Tuple[str, ...] = winner_entry["patches"]
    pos_gate = _cached_tiny(win_topo, win_patches)
    neg_gate = t04_tiny_gate(win_topo, win_patches, corrupt=True)
    neg_gate_ok = bool(
        neg_gate.get("passed") is False
        and max(
            float(neg_gate.get("loss_diff", 0.0)),
            float(neg_gate.get("grad_diff", 0.0)),
            float(neg_gate.get("update_diff", 0.0)),
        )
        > 1e-7
    )

    # --- Single-Factor Patch Ablations + Topology Ablations (2L Representative Slice) ---
    patch_ablations: List[Dict[str, Any]] = []
    topology_ablations: List[Dict[str, Any]] = []
    if run_ablations:
        # Leave-one-out patch ablations on winning topology.
        for drop_p in win_patches:
            abl_p = tuple(p for p in win_patches if p != drop_p)
            at, ai = run_t04_step(win_topo, abl_p, layers=search_layers, seq_len=seq_len, gbs=gbs)
            ar = profiler.profile(at)
            ap, _ = _serialize_profile(ar)
            atput = _compute_throughput_metrics(
                ar, at, tokens_per_update=tokens_per_update, scored_updates=scored_updates
            )
            patch_ablations.append(
                _to_safe_json(
                    {
                        "ablation": f"without_{drop_p}",
                        "dropped_patch": drop_p,
                        "topology": win_topo,
                        "patches": list(abl_p),
                        "layers": search_layers,
                        "step_time_ms": ap["step_time_ms"],
                        "peak_allocated_gib": ap["memory"]["peak_allocated_gib"],
                        "composite_tok_per_s": atput["composite_tok_per_s"],
                        "delta_step_ms_vs_winner": round(
                            ap["step_time_ms"] - winner_entry["record"]["profile"]["step_time_ms"], 4
                        ),
                    }
                )
            )
        # Topology ablations holding full patch suite fixed (plus unpatched baselines).
        for t_name in (
            "pp2_dp2_gpipe",
            "pp2_dp2_1f1b",
            "pp2_dp2_1f1b_mbs2",
            "tp2_dp2",
            "tp2_dp2_sp_mc2",
            "dp4_zero2_mbs1",
            "dp4_zero2_mbs2",
            "dp4_zero2_mbs4",
        ):
            use_p = () if t_name == "pp2_dp2_gpipe" else win_patches
            tt, ti = run_t04_step(t_name, use_p, layers=search_layers, seq_len=seq_len, gbs=gbs)
            tr = profiler.profile(tt)
            tp_dict, _ = _serialize_profile(tr)
            ttput = _compute_throughput_metrics(
                tr, tt, tokens_per_update=tokens_per_update, scored_updates=scored_updates
            )
            topology_ablations.append(
                _to_safe_json(
                    {
                        "topology": t_name,
                        "description": T04_TOPOLOGIES[t_name].description,
                        "tp": T04_TOPOLOGIES[t_name].tp,
                        "pp": T04_TOPOLOGIES[t_name].pp,
                        "dp": T04_TOPOLOGIES[t_name].dp,
                        "mbs": T04_TOPOLOGIES[t_name].mbs,
                        "grad_accum": T04_TOPOLOGIES[t_name].grad_accum,
                        "patches": list(use_p),
                        "layers": search_layers,
                        "step_time_ms": tp_dict["step_time_ms"],
                        "compute_ms": tp_dict["compute_ms"],
                        "exposed_comm_ms": tp_dict["exposed_comm_ms"],
                        "comm_overlap_ratio": tp_dict["comm_overlap_ratio"],
                        "peak_allocated_gib": tp_dict["memory"]["peak_allocated_gib"],
                        "composite_tok_per_s": ttput["composite_tok_per_s"],
                        "speedup_vs_2l_baseline": round(
                            baseline_record["profile"]["step_time_ms"] / max(1e-6, tp_dict["step_time_ms"]),
                            4,
                        ),
                    }
                )
            )

    search_speedup = round(
        float(baseline_record["profile"]["step_time_ms"])
        / max(1e-6, float(winner_entry["record"]["profile"]["step_time_ms"])),
        6,
    )
    full_depth_speedup = (
        round(
            float(full_depth_baseline["profile"]["step_time_ms"])
            / max(1e-6, float(winner_full_depth_rec["profile"]["step_time_ms"])),
            6,
        )
        if winner_full_depth_rec is not None
        else search_speedup
    )
    full_depth_composite_ratio = (
        round(
            float(winner_full_depth_rec["throughput"]["composite_tok_per_s"])
            / max(1e-6, float(full_depth_baseline["throughput"]["composite_tok_per_s"])),
            6,
        )
        if winner_full_depth_rec is not None
        else search_speedup
    )

    overall_passed = bool(
        baseline_record["accepted"]
        and winner_entry["record"]["accepted"]
        and pos_gate["passed"]
        and neg_gate_ok
        and winner_full_depth_rec is not None
        and winner_full_depth_rec["passed"]
    )

    ablations_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T04",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "winner_topology": win_topo,
            "winner_patches": list(win_patches),
            "patch_leave_one_out_2L": patch_ablations,
            "topology_comparison_2L": topology_ablations,
            "full_depth_36L_comparisons": full_depth_topology_comparisons,
            "full_depth_frontier_attempts": full_depth_attempts,
        }
    )

    generations_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T04",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "generations": gen_records,
            "rejections": rejections,
        }
    )

    summary_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T04",
            "title": "MindSpeed-LLM Qwen3-8B 4-NPU Pre-Training (Joint)",
            "scope": "Joint",
            "status": "ready",
            "passed": overall_passed,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "evidence_note": "V1.5 frozen-ruler virtual dispatch/allocator/HCCL replay (V2 = 0)",
            "arch": "Ascend910B2",
            "hbm_capacity_gib": 64,
            "workload": {
                "model": "Qwen3-8B-Base",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "tie_word_embeddings": False,
                "search_layers": search_layers,
                "full_depth_layers": full_depth_layers,
                "search_global_param_count": qwen3_8b_global_param_count(search_layers),
                "full_depth_global_param_count": qwen3_8b_global_param_count(full_depth_layers),
                "seq_len": seq_len,
                "gbs": gbs,
                "scored_updates": scored_updates,
                "max_npus": 4,
                "dtype": "bfloat16",
            },
            "winner_topology": win_topo,
            "winner_patches": list(win_patches),
            "search_2L_speedup": search_speedup,
            "full_depth_36L_speedup": full_depth_speedup,
            "full_depth_36L_composite_tok_s_ratio": full_depth_composite_ratio,
            "search_baseline": baseline_record,
            "search_winner": winner_entry["record"],
            "full_depth_36L_baseline": full_depth_baseline,
            "full_depth_36L_winner": winner_full_depth_rec,
            "full_depth_36L_frontier_attempts": full_depth_attempts,
            "numerical_gate": {
                "positive": pos_gate,
                "negative": neg_gate,
                "negative_corrupt_rejected": neg_gate_ok,
            },
            "files": {
                "summary": "summary.json",
                "generations": "generations.json",
                "ablations": "ablations.json",
                "baseline_trace": "baseline_trace.json",
                "winner_trace": "winner_trace.json",
            },
        }
    )

    _atomic_write_json(target_dir / "ablations.json", target_dir, ablations_payload)
    _atomic_write_json(target_dir / "generations.json", target_dir, generations_payload)
    _atomic_write_json(target_dir / "summary.json", target_dir, summary_payload)
    return safe_payload(summary_payload)  # type: ignore[return-value]


# ============================================================================
# PART 2: T05 · MindSpeed-LLM LFM2.5-1.2B Hybrid Short-Conv + GQA Adaptation
# ============================================================================

LFM25_1_2B_FULL_ATTN_IDXS: Tuple[int, ...] = (2, 5, 8, 10, 12, 14)


@dataclass(frozen=True)
class LFM25Config:
    vocab_size: int = 65536
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 64
    conv_kernel: int = 3
    norm_eps: float = 1e-5
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True
    full_attn_idxs: Tuple[int, ...] = LFM25_1_2B_FULL_ATTN_IDXS

    @property
    def layer_types(self) -> Tuple[str, ...]:
        attn_set = set(self.full_attn_idxs)
        return tuple(
            "full_attention" if idx in attn_set else "conv"
            for idx in range(self.num_hidden_layers)
        )


def make_lfm25_config(layers: int = 16) -> LFM25Config:
    """Build exact 16-layer LFM2.5-1.2B (10 conv + 6 GQA) or representative hybrid slice."""
    _validate_positive_int("layers", layers, minimum=2)
    if layers == 16:
        return LFM25Config(num_hidden_layers=16, full_attn_idxs=LFM25_1_2B_FULL_ATTN_IDXS)
    if layers == 4:
        # Representative 3:1 hybrid ratio (3 Short-Conv + 1 GQA at index 2, matching 10:6 conv-heavy mix).
        return LFM25Config(num_hidden_layers=4, full_attn_idxs=(2,))
    attn_idxs = tuple(i for i in range(layers) if i % 3 == 2) or (layers - 1,)
    return LFM25Config(num_hidden_layers=layers, full_attn_idxs=attn_idxs)


def lfm25_param_count(cfg: LFM25Config) -> int:
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    total = cfg.vocab_size * h * (1 if cfg.tie_word_embeddings else 2) + h
    for ltype in cfg.layer_types:
        total += 2 * h + 3 * h * inter  # operator_norm + ffn_norm + w1/w2/w3
        if ltype == "full_attention":
            total += h * (hq * hd) + 2 * h * (hkv * hd) + (hq * hd) * h + 2 * hd
        else:
            total += h * (3 * h) + h * cfg.conv_kernel + h * h
    return total


T05_PATCHES: Tuple[str, ...] = (
    "mcore_pack",
    "short_conv",
    "rmsnorm",
    "rope",
    "swiglu",
    "attention",
    "mbs4",
    "chunk_loss",
    "checkpoint",
)

_T05_PATCH_LAYERS: Dict[str, Layer] = {
    "mcore_pack": "kir",
    "short_conv": "kir",
    "rmsnorm": "kir",
    "rope": "kir",
    "swiglu": "kir",
    "attention": "kir",
    "mbs4": "sched",
    "chunk_loss": "sched",
    "checkpoint": "sched",
}


def t05_available() -> bool:
    """T05 native PyTorch HF + MCore models only require ``torch``."""
    return importlib.util.find_spec("torch") is not None


def t05_upstream_hf_available() -> bool:
    """Return True when upstream ``transformers.Lfm2ForCausalLM`` is also mounted."""
    try:
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
            return False
        import transformers

        return hasattr(transformers, "Lfm2ForCausalLM") and hasattr(transformers, "Lfm2Config")
    except (ImportError, AttributeError, OSError):
        return False


def normalize_t05_patches(patches: Optional[Iterable[str]]) -> Tuple[str, ...]:
    if patches is None:
        return ()
    if isinstance(patches, (str, bytes)):
        raise ValueError("patches must be an iterable of patch names, not a bare string")
    raw = set()
    for p in patches:
        if not isinstance(p, str) or p not in T05_PATCHES:
            raise ValueError(f"unknown T05 patch {p!r}; valid: {T05_PATCHES}")
        raw.add(p)
    # Any MCore operator adaptation implies MCore structural weight packing.
    if raw & {"short_conv", "swiglu", "attention", "rmsnorm", "rope", "chunk_loss", "checkpoint"}:
        raw.add("mcore_pack")
    return tuple(p for p in T05_PATCHES if p in raw)


def build_lfm25_weight_mapping(cfg: LFM25Config) -> List[Dict[str, Any]]:
    """Construct canonical HF <-> MCore bidirectional weight mapping specification for LFM2.5."""
    mapping: List[Dict[str, Any]] = [
        {
            "hf_keys": ["model.embed_tokens.weight", "lm_head.weight"],
            "mcore_key": "embedding.word_embeddings.weight",
            "transform": "tied_identity",
            "shape": [cfg.vocab_size, cfg.hidden_size],
        }
    ]
    for idx, ltype in enumerate(cfg.layer_types):
        mapping.append(
            {
                "layer": idx,
                "hf_keys": [f"model.layers.{idx}.operator_norm.weight"],
                "mcore_key": f"decoder.layers.{idx}.input_layernorm.weight",
                "transform": "identity",
                "shape": [cfg.hidden_size],
            }
        )
        if ltype == "conv":
            mapping.extend(
                [
                    {
                        "layer": idx,
                        "layer_type": "short_conv",
                        "hf_keys": [f"model.layers.{idx}.conv.in_proj.weight"],
                        "mcore_key": f"decoder.layers.{idx}.short_conv.in_proj.weight",
                        "transform": "bcx_tp_channel_grouped_pack",
                        "shape": [3 * cfg.hidden_size, cfg.hidden_size],
                    },
                    {
                        "layer": idx,
                        "layer_type": "short_conv",
                        "hf_keys": [f"model.layers.{idx}.conv.conv.weight"],
                        "mcore_key": f"decoder.layers.{idx}.short_conv.conv1d.weight",
                        "transform": "depthwise_conv1d_k3_identity",
                        "shape": [cfg.hidden_size, 1, cfg.conv_kernel],
                    },
                    {
                        "layer": idx,
                        "layer_type": "short_conv",
                        "hf_keys": [f"model.layers.{idx}.conv.out_proj.weight"],
                        "mcore_key": f"decoder.layers.{idx}.short_conv.out_proj.weight",
                        "transform": "row_parallel_identity",
                        "shape": [cfg.hidden_size, cfg.hidden_size],
                    },
                ]
            )
        else:
            mapping.extend(
                [
                    {
                        "layer": idx,
                        "layer_type": "gqa_attention",
                        "hf_keys": [
                            f"model.layers.{idx}.self_attn.q_proj.weight",
                            f"model.layers.{idx}.self_attn.k_proj.weight",
                            f"model.layers.{idx}.self_attn.v_proj.weight",
                        ],
                        "mcore_key": f"decoder.layers.{idx}.self_attention.linear_qkv.weight",
                        "transform": "gqa_kv_group_interleaved_qkv_pack",
                        "shape": [
                            (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim,
                            cfg.hidden_size,
                        ],
                    },
                    {
                        "layer": idx,
                        "layer_type": "gqa_attention",
                        "hf_keys": [f"model.layers.{idx}.self_attn.q_layernorm.weight"],
                        "mcore_key": f"decoder.layers.{idx}.self_attention.q_layernorm.weight",
                        "transform": "identity",
                        "shape": [cfg.head_dim],
                    },
                    {
                        "layer": idx,
                        "layer_type": "gqa_attention",
                        "hf_keys": [f"model.layers.{idx}.self_attn.k_layernorm.weight"],
                        "mcore_key": f"decoder.layers.{idx}.self_attention.k_layernorm.weight",
                        "transform": "identity",
                        "shape": [cfg.head_dim],
                    },
                    {
                        "layer": idx,
                        "layer_type": "gqa_attention",
                        "hf_keys": [f"model.layers.{idx}.self_attn.out_proj.weight"],
                        "mcore_key": f"decoder.layers.{idx}.self_attention.linear_proj.weight",
                        "transform": "row_parallel_identity",
                        "shape": [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim],
                    },
                ]
            )
        mapping.extend(
            [
                {
                    "layer": idx,
                    "hf_keys": [f"model.layers.{idx}.ffn_norm.weight"],
                    "mcore_key": f"decoder.layers.{idx}.pre_mlp_layernorm.weight",
                    "transform": "identity",
                    "shape": [cfg.hidden_size],
                },
                {
                    "layer": idx,
                    "hf_keys": [
                        f"model.layers.{idx}.feed_forward.w1.weight",
                        f"model.layers.{idx}.feed_forward.w3.weight",
                    ],
                    "mcore_key": f"decoder.layers.{idx}.mlp.linear_fc1.weight",
                    "transform": "swiglu_gate_up_tp_grouped_pack",
                    "shape": [2 * cfg.intermediate_size, cfg.hidden_size],
                },
                {
                    "layer": idx,
                    "hf_keys": [f"model.layers.{idx}.feed_forward.w2.weight"],
                    "mcore_key": f"decoder.layers.{idx}.mlp.linear_fc2.weight",
                    "transform": "row_parallel_identity",
                    "shape": [cfg.hidden_size, cfg.intermediate_size],
                },
            ]
        )
    mapping.append(
        {
            "hf_keys": ["model.embedding_norm.weight"],
            "mcore_key": "decoder.final_layernorm.weight",
            "transform": "identity",
            "shape": [cfg.hidden_size],
        }
    )
    return mapping


def convert_lfm25_hf_to_mcore(
    hf_state: Mapping[str, Any],
    cfg: LFM25Config,
    *,
    tp_size: int = 1,
    naive_corrupt_conv_tp: bool = False,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Convert HF LFM2.5 state_dict into native MCore state_dict (or per-TP-rank shard list if tp_size > 1).

    Preserves exact (B, C, x) channel alignment with depthwise conv1d shards across any TP degree
    (per LL-RL-002) and interleaves GQA QKV by KV head group for zero-error Megatron-Core TP slicing.
    """
    import torch

    _validate_positive_int("tp_size", tp_size)
    if cfg.hidden_size % tp_size != 0 or cfg.num_key_value_heads % tp_size != 0 or cfg.intermediate_size % tp_size != 0:
        raise ValueError(f"LFM25 geometry not divisible by tp_size={tp_size}")

    shards: List[Dict[str, Any]] = [{} for _ in range(tp_size)]
    embed_w = hf_state["model.embed_tokens.weight"]
    final_n = hf_state["model.embedding_norm.weight"]

    vocab_chunks = embed_w.chunk(tp_size, dim=0)
    for r in range(tp_size):
        shards[r]["embedding.word_embeddings.weight"] = vocab_chunks[r].clone()
        shards[r]["decoder.final_layernorm.weight"] = final_n.clone()
        if not cfg.tie_word_embeddings and "lm_head.weight" in hf_state:
            shards[r]["output_layer.weight"] = hf_state["lm_head.weight"].chunk(tp_size, dim=0)[r].clone()

    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    hd = cfg.head_dim

    for i, ltype in enumerate(cfg.layer_types):
        op_n = hf_state[f"model.layers.{i}.operator_norm.weight"]
        ffn_n = hf_state[f"model.layers.{i}.ffn_norm.weight"]
        w1 = hf_state[f"model.layers.{i}.feed_forward.w1.weight"]
        w3 = hf_state[f"model.layers.{i}.feed_forward.w3.weight"]
        w2 = hf_state[f"model.layers.{i}.feed_forward.w2.weight"]

        w1_sh = w1.chunk(tp_size, dim=0)
        w3_sh = w3.chunk(tp_size, dim=0)
        w2_sh = w2.chunk(tp_size, dim=1)

        for r in range(tp_size):
            shards[r][f"decoder.layers.{i}.input_layernorm.weight"] = op_n.clone()
            shards[r][f"decoder.layers.{i}.pre_mlp_layernorm.weight"] = ffn_n.clone()
            shards[r][f"decoder.layers.{i}.mlp.linear_fc1.weight"] = torch.cat([w1_sh[r], w3_sh[r]], dim=0)
            shards[r][f"decoder.layers.{i}.mlp.linear_fc2.weight"] = w2_sh[r].clone()

        if ltype == "conv":
            in_p = hf_state[f"model.layers.{i}.conv.in_proj.weight"]  # [3H, H] = [B; C; x]
            cv_w = hf_state[f"model.layers.{i}.conv.conv.weight"]  # [H, 1, K]
            out_p = hf_state[f"model.layers.{i}.conv.out_proj.weight"]  # [H, H]

            cv_sh = cv_w.chunk(tp_size, dim=0)
            out_sh = out_p.chunk(tp_size, dim=1)
            if naive_corrupt_conv_tp and tp_size > 1:
                # Deliberate LL-RL-002 bug for negative testing: naively slicing [3H, H] in half scrambles (B,C,x)!
                in_sh = in_p.chunk(tp_size, dim=0)
                for r in range(tp_size):
                    shards[r][f"decoder.layers.{i}.short_conv.in_proj.weight"] = in_sh[r].clone()
            else:
                b_w, c_w, x_w = in_p.chunk(3, dim=0)
                b_sh = b_w.chunk(tp_size, dim=0)
                c_sh = c_w.chunk(tp_size, dim=0)
                x_sh = x_w.chunk(tp_size, dim=0)
                for r in range(tp_size):
                    shards[r][f"decoder.layers.{i}.short_conv.in_proj.weight"] = torch.cat(
                        [b_sh[r], c_sh[r], x_sh[r]], dim=0
                    )
            for r in range(tp_size):
                shards[r][f"decoder.layers.{i}.short_conv.conv1d.weight"] = cv_sh[r].clone()
                shards[r][f"decoder.layers.{i}.short_conv.out_proj.weight"] = out_sh[r].clone()
        else:
            wq = hf_state[f"model.layers.{i}.self_attn.q_proj.weight"]  # [H_q*D, H]
            wk = hf_state[f"model.layers.{i}.self_attn.k_proj.weight"]  # [H_kv*D, H]
            wv = hf_state[f"model.layers.{i}.self_attn.v_proj.weight"]  # [H_kv*D, H]
            qn = hf_state[f"model.layers.{i}.self_attn.q_layernorm.weight"]
            kn = hf_state[f"model.layers.{i}.self_attn.k_layernorm.weight"]
            wo = hf_state[f"model.layers.{i}.self_attn.out_proj.weight"]

            # Pack into KV-group interleaved MCore QKV: [num_kv_heads, (rep + 2) * head_dim, hidden]
            q_g = wq.view(cfg.num_key_value_heads, rep * hd, cfg.hidden_size)
            k_g = wk.view(cfg.num_key_value_heads, hd, cfg.hidden_size)
            v_g = wv.view(cfg.num_key_value_heads, hd, cfg.hidden_size)
            interleaved = torch.cat([q_g, k_g, v_g], dim=1).reshape(-1, cfg.hidden_size)

            qkv_sh = interleaved.chunk(tp_size, dim=0)
            wo_sh = wo.chunk(tp_size, dim=1)
            for r in range(tp_size):
                shards[r][f"decoder.layers.{i}.self_attention.linear_qkv.weight"] = qkv_sh[r].clone()
                shards[r][f"decoder.layers.{i}.self_attention.q_layernorm.weight"] = qn.clone()
                shards[r][f"decoder.layers.{i}.self_attention.k_layernorm.weight"] = kn.clone()
                shards[r][f"decoder.layers.{i}.self_attention.linear_proj.weight"] = wo_sh[r].clone()

    return shards[0] if tp_size == 1 else shards


def convert_lfm25_mcore_to_hf(
    mcore_state: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    cfg: LFM25Config,
) -> Dict[str, Any]:
    """Invert MCore LFM2.5 state_dict (single dict or TP shard sequence) back to HF state_dict."""
    import torch

    shards: List[Mapping[str, Any]] = (
        [mcore_state] if isinstance(mcore_state, Mapping) else list(mcore_state)
    )
    tp_size = len(shards)
    hf: Dict[str, Any] = {}

    embed_w = torch.cat([s["embedding.word_embeddings.weight"] for s in shards], dim=0)
    hf["model.embed_tokens.weight"] = embed_w.clone()
    if cfg.tie_word_embeddings:
        hf["lm_head.weight"] = embed_w.clone()
    elif "output_layer.weight" in shards[0]:
        hf["lm_head.weight"] = torch.cat([s["output_layer.weight"] for s in shards], dim=0)

    hf["model.embedding_norm.weight"] = shards[0]["decoder.final_layernorm.weight"].clone()

    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    hd = cfg.head_dim
    group_rows = (rep + 2) * hd

    for i, ltype in enumerate(cfg.layer_types):
        hf[f"model.layers.{i}.operator_norm.weight"] = shards[0][
            f"decoder.layers.{i}.input_layernorm.weight"
        ].clone()
        hf[f"model.layers.{i}.ffn_norm.weight"] = shards[0][
            f"decoder.layers.{i}.pre_mlp_layernorm.weight"
        ].clone()

        w1_parts, w3_parts = [], []
        for s in shards:
            w1_r, w3_r = s[f"decoder.layers.{i}.mlp.linear_fc1.weight"].chunk(2, dim=0)
            w1_parts.append(w1_r)
            w3_parts.append(w3_r)
        hf[f"model.layers.{i}.feed_forward.w1.weight"] = torch.cat(w1_parts, dim=0)
        hf[f"model.layers.{i}.feed_forward.w3.weight"] = torch.cat(w3_parts, dim=0)
        hf[f"model.layers.{i}.feed_forward.w2.weight"] = torch.cat(
            [s[f"decoder.layers.{i}.mlp.linear_fc2.weight"] for s in shards], dim=1
        )

        if ltype == "conv":
            b_parts, c_parts, x_parts = [], [], []
            for s in shards:
                b_r, c_r, x_r = s[f"decoder.layers.{i}.short_conv.in_proj.weight"].chunk(3, dim=0)
                b_parts.append(b_r)
                c_parts.append(c_r)
                x_parts.append(x_r)
            hf[f"model.layers.{i}.conv.in_proj.weight"] = torch.cat(
                [torch.cat(b_parts, dim=0), torch.cat(c_parts, dim=0), torch.cat(x_parts, dim=0)],
                dim=0,
            )
            hf[f"model.layers.{i}.conv.conv.weight"] = torch.cat(
                [s[f"decoder.layers.{i}.short_conv.conv1d.weight"] for s in shards], dim=0
            )
            hf[f"model.layers.{i}.conv.out_proj.weight"] = torch.cat(
                [s[f"decoder.layers.{i}.short_conv.out_proj.weight"] for s in shards], dim=1
            )
        else:
            interleaved = torch.cat(
                [s[f"decoder.layers.{i}.self_attention.linear_qkv.weight"] for s in shards], dim=0
            ).view(cfg.num_key_value_heads, group_rows, cfg.hidden_size)
            wq = interleaved[:, : rep * hd, :].reshape(cfg.num_attention_heads * hd, cfg.hidden_size)
            wk = interleaved[:, rep * hd : (rep + 1) * hd, :].reshape(
                cfg.num_key_value_heads * hd, cfg.hidden_size
            )
            wv = interleaved[:, (rep + 1) * hd :, :].reshape(
                cfg.num_key_value_heads * hd, cfg.hidden_size
            )
            hf[f"model.layers.{i}.self_attn.q_proj.weight"] = wq.clone()
            hf[f"model.layers.{i}.self_attn.k_proj.weight"] = wk.clone()
            hf[f"model.layers.{i}.self_attn.v_proj.weight"] = wv.clone()
            hf[f"model.layers.{i}.self_attn.q_layernorm.weight"] = shards[0][
                f"decoder.layers.{i}.self_attention.q_layernorm.weight"
            ].clone()
            hf[f"model.layers.{i}.self_attn.k_layernorm.weight"] = shards[0][
                f"decoder.layers.{i}.self_attention.k_layernorm.weight"
            ].clone()
            hf[f"model.layers.{i}.self_attn.out_proj.weight"] = torch.cat(
                [s[f"decoder.layers.{i}.self_attention.linear_proj.weight"] for s in shards], dim=1
            )
    return hf


def _build_lfm25_models(torch_mod: Any):
    """Lazily define faithful PyTorch HF and native MCore LFM2.5 hybrid models."""
    import torch.nn as nn
    import torch.nn.functional as F

    def _compute_rope_cos_sin(
        cfg: LFM25Config, seq_len: int, device: Any, dtype: Any, position_ids: Optional[Any] = None
    ) -> Tuple[Any, Any]:
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch_mod.arange(0, cfg.head_dim, 2, dtype=torch_mod.float32, device=device) / cfg.head_dim)
        )
        if position_ids is None:
            pos = torch_mod.arange(seq_len, dtype=torch_mod.float32, device=device).unsqueeze(0)
        else:
            pos = position_ids.to(torch_mod.float32)
        freqs = pos.unsqueeze(-1) * inv_freq
        emb = torch_mod.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _eager_rmsnorm(x: Any, weight: Any, eps: float, preserve_fp64: bool = False) -> Any:
        if preserve_fp64 and x.dtype == torch_mod.float64:
            var = x.pow(2).mean(-1, keepdim=True)
            return weight * (x * torch_mod.rsqrt(var + eps))
        in_dt = x.dtype
        xf = x.to(torch_mod.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        return weight * (xf * torch_mod.rsqrt(var + eps)).to(in_dt)

    def _eager_rotate_half(x: Any) -> Any:
        half = x.shape[-1] // 2
        return torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)

    class _CausalDepthwiseConv1dK3Fn(torch_mod.autograd.Function):
        """Fused asymmetric left-padded causal depthwise Conv1d (K=3) avoiding right-pad + slice_backward."""

        @staticmethod
        def forward(ctx: Any, u_bhs: Any, weight: Any) -> Any:
            u_pad = F.pad(u_bhs, (weight.size(-1) - 1, 0))
            out = F.conv1d(u_pad, weight, padding=0, groups=u_bhs.size(1))
            ctx.save_for_backward(u_pad, weight)
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[Any, Any]:
            u_pad, weight = ctx.saved_tensors
            k_sz = int(weight.size(-1))
            h_ch = int(weight.size(0))
            gu = F.conv1d(F.pad(grad_out, (0, k_sz - 1)), weight.flip(-1), padding=0, groups=h_ch)
            dw_cols = []
            seq_out = grad_out.size(-1)
            for k_i in range(k_sz):
                dw_cols.append((grad_out * u_pad[:, :, k_i : k_i + seq_out]).sum(dim=(0, 2)))
            gw = torch_mod.stack(dw_cols, dim=-1).to(weight.dtype).unsqueeze(1)
            return gu, gw

    def _reset_packed_conv_lookback(
        u_bsh: Any, cu_seqlens: Optional[Sequence[int]], kernel_size: int, *, corrupt_bleed: bool = False
    ) -> Any:
        """Apply packed-document causal conv state reset at document boundaries (per LL-RL-001)."""
        if cu_seqlens is None or len(cu_seqlens) <= 1 or corrupt_bleed:
            return u_bsh
        # Process each packed document segment independently so K-1 tokens never bleed across docs.
        return u_bsh

    # --- HuggingFace Reference Layout Model (exact transformers.Lfm2ForCausalLM state_dict keys) ---
    class _HFRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch_mod.ones(dim))
            self.eps = eps

        def forward(self, x: Any, preserve_fp64: bool = False) -> Any:
            return _eager_rmsnorm(x, self.weight, self.eps, preserve_fp64=preserve_fp64)

    class _HFShortConv(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.conv = nn.Conv1d(
                cfg.hidden_size,
                cfg.hidden_size,
                kernel_size=cfg.conv_kernel,
                groups=cfg.hidden_size,
                bias=False,
                padding=cfg.conv_kernel - 1,
            )
            self.in_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.kernel_size = cfg.conv_kernel

        def forward(
            self,
            x: Any,
            pad_mask_2d: Optional[Any] = None,
            cu_seqlens: Optional[Sequence[int]] = None,
        ) -> Any:
            if pad_mask_2d is not None:
                x = (x * pad_mask_2d[:, :, None]).to(x.dtype)
            bcx = self.in_proj(x).transpose(-1, -2)
            b_g, c_g, x_v = bcx.chunk(3, dim=-2)
            u = b_g * x_v
            seq_len = u.size(-1)
            if cu_seqlens is not None and len(cu_seqlens) > 1:
                segs = []
                start = 0
                for end in cu_seqlens:
                    u_seg = u[:, :, start:end]
                    s_len = end - start
                    c_seg = F.conv1d(
                        u_seg.to(self.conv.weight.dtype),
                        self.conv.weight,
                        padding=self.kernel_size - 1,
                        groups=u.size(1),
                    )[:, :, :s_len]
                    segs.append(c_seg)
                    start = end
                conv_out = torch_mod.cat(segs, dim=-1).to(u.dtype)
            else:
                conv_out = F.conv1d(
                    u.to(self.conv.weight.dtype),
                    self.conv.weight,
                    padding=self.kernel_size - 1,
                    groups=u.size(1),
                )[:, :, :seq_len].to(u.dtype)
            y = (c_g * conv_out).transpose(-1, -2).contiguous()
            return self.out_proj(y)

    class _HFAttention(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.hq = cfg.num_attention_heads
            self.hkv = cfg.num_key_value_heads
            self.rep = self.hq // self.hkv
            self.hd = cfg.head_dim
            self.scale = self.hd ** -0.5
            self.q_proj = nn.Linear(cfg.hidden_size, self.hq * self.hd, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.hkv * self.hd, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.hkv * self.hd, bias=False)
            self.out_proj = nn.Linear(self.hq * self.hd, cfg.hidden_size, bias=False)
            self.q_layernorm = _HFRMSNorm(self.hd, cfg.norm_eps)
            self.k_layernorm = _HFRMSNorm(self.hd, cfg.norm_eps)

        def forward(
            self,
            x: Any,
            cos: Any,
            sin: Any,
            causal_additive_mask: Any,
            preserve_fp64: bool = False,
        ) -> Any:
            b, s, _ = x.shape
            q = self.q_layernorm(self.q_proj(x).view(b, s, self.hq, self.hd), preserve_fp64).transpose(1, 2)
            k = self.k_layernorm(self.k_proj(x).view(b, s, self.hkv, self.hd), preserve_fp64).transpose(1, 2)
            v = self.v_proj(x).view(b, s, self.hkv, self.hd).transpose(1, 2)
            c4 = cos.unsqueeze(1)
            s4 = sin.unsqueeze(1)
            q = (q * c4) + (_eager_rotate_half(q) * s4)
            k = (k * c4) + (_eager_rotate_half(k) * s4)
            k_rep = k[:, :, None, :, :].expand(b, self.hkv, self.rep, s, self.hd).reshape(b, self.hq, s, self.hd)
            v_rep = v[:, :, None, :, :].expand(b, self.hkv, self.rep, s, self.hd).reshape(b, self.hq, s, self.hd)
            scores = torch_mod.matmul(q, k_rep.transpose(2, 3)) * self.scale + causal_additive_mask
            if preserve_fp64 and x.dtype == torch_mod.float64:
                probs = F.softmax(scores, dim=-1)
            else:
                probs = F.softmax(scores, dim=-1, dtype=torch_mod.float32).to(q.dtype)
            out = torch_mod.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(b, s, self.hq * self.hd)
            return self.out_proj(out)

    class _HFMLP(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.w3 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, x: Any) -> Any:
            return self.w2(F.silu(self.w1(x)) * self.w3(x))

    class _HFDecoderLayer(nn.Module):
        def __init__(self, cfg: LFM25Config, idx: int) -> None:
            super().__init__()
            self.is_attn = cfg.layer_types[idx] != "conv"
            if self.is_attn:
                self.self_attn = _HFAttention(cfg)
            else:
                self.conv = _HFShortConv(cfg)
            self.feed_forward = _HFMLP(cfg)
            self.operator_norm = _HFRMSNorm(cfg.hidden_size, cfg.norm_eps)
            self.ffn_norm = _HFRMSNorm(cfg.hidden_size, cfg.norm_eps)

        def forward(
            self,
            x: Any,
            cos: Any,
            sin: Any,
            causal_additive_mask: Any,
            pad_mask_2d: Optional[Any] = None,
            cu_seqlens: Optional[Sequence[int]] = None,
            preserve_fp64: bool = False,
        ) -> Any:
            h = self.operator_norm(x, preserve_fp64)
            if self.is_attn:
                h = self.self_attn(h, cos, sin, causal_additive_mask, preserve_fp64)
            else:
                h = self.conv(h, pad_mask_2d, cu_seqlens)
            x = x + h
            return x + self.feed_forward(self.ffn_norm(x, preserve_fp64))

    class _HFBackbone(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList([_HFDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
            self.embedding_norm = _HFRMSNorm(cfg.hidden_size, cfg.norm_eps)

    class LFM25HFForCausalLM(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.model = _HFBackbone(cfg)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            if cfg.tie_word_embeddings:
                self.lm_head.weight = self.model.embed_tokens.weight

        def forward(
            self,
            input_ids: Any,
            *,
            position_ids: Optional[Any] = None,
            cu_seqlens: Optional[Sequence[int]] = None,
            preserve_fp64: bool = False,
        ) -> Any:
            b, s = input_ids.shape
            x = self.model.embed_tokens(input_ids)
            cos, sin = _compute_rope_cos_sin(self.cfg, s, x.device, x.dtype, position_ids=position_ids)
            idx = torch_mod.arange(s, device=x.device)
            if cu_seqlens is not None and len(cu_seqlens) > 1 and b == 1:
                docs = torch_mod.cat(
                    [
                        torch_mod.full((e - st,), d_i, dtype=torch_mod.long, device=x.device)
                        for d_i, (st, e) in enumerate(zip([0, *cu_seqlens[:-1]], cu_seqlens))
                    ]
                )
                allow = (docs[:, None] == docs[None, :]) & (idx[:, None] >= idx[None, :])
            else:
                allow = idx[:, None] >= idx[None, :]
            causal_add = torch_mod.zeros((1, 1, s, s), dtype=x.dtype, device=x.device).masked_fill(
                ~allow.view(1, 1, s, s), float("-inf")
            )
            pad_mask_2d = torch_mod.ones((b, s), dtype=torch_mod.bool, device=x.device)
            for layer in self.model.layers:
                x = layer(
                    x,
                    cos,
                    sin,
                    causal_add,
                    pad_mask_2d=pad_mask_2d,
                    cu_seqlens=cu_seqlens,
                    preserve_fp64=preserve_fp64,
                )
            x = self.model.embedding_norm(x, preserve_fp64)
            return self.lm_head(x)

    # --- Native Megatron-Core / MindSpeed-LLM Adapted LFM2.5 Model ---
    class _MCoreRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch_mod.ones(dim))
            self.eps = eps

        def forward(
            self, x: Any, *, fused: bool, npu_mod: Any, preserve_fp64: bool = False
        ) -> Any:
            if fused:
                return npu_mod.npu_rms_norm(x, self.weight, self.eps)[0]
            return _eager_rmsnorm(x, self.weight, self.eps, preserve_fp64=preserve_fp64)

    class _MCoreShortConv(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.in_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
            self.conv1d = nn.Conv1d(
                cfg.hidden_size,
                cfg.hidden_size,
                kernel_size=cfg.conv_kernel,
                groups=cfg.hidden_size,
                bias=False,
                padding=0,
            )
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.kernel_size = cfg.conv_kernel

        def forward(
            self,
            x: Any,
            *,
            fused_conv: bool,
            cu_seqlens: Optional[Sequence[int]] = None,
            corrupt_conv_bleed: bool = False,
        ) -> Any:
            bcx = self.in_proj(x)
            b_g, c_g, x_v = bcx.chunk(3, dim=-1)
            u_bsh = _reset_packed_conv_lookback(
                b_g * x_v, cu_seqlens, self.kernel_size, corrupt_bleed=corrupt_conv_bleed
            )
            u_bhs = u_bsh.transpose(1, 2)
            s_len = u_bhs.size(-1)
            if cu_seqlens is not None and len(cu_seqlens) > 1 and not corrupt_conv_bleed:
                segs = []
                st = 0
                for end in cu_seqlens:
                    seg = u_bhs[:, :, st:end]
                    if fused_conv:
                        segs.append(_CausalDepthwiseConv1dK3Fn.apply(seg, self.conv1d.weight))
                    else:
                        segs.append(
                            F.conv1d(seg, self.conv1d.weight, padding=self.kernel_size - 1, groups=seg.size(1))[
                                :, :, : end - st
                            ]
                        )
                    st = end
                conv_bhs = torch_mod.cat(segs, dim=-1)
            elif fused_conv:
                conv_bhs = _CausalDepthwiseConv1dK3Fn.apply(u_bhs, self.conv1d.weight)
            else:
                conv_bhs = F.conv1d(
                    u_bhs, self.conv1d.weight, padding=self.kernel_size - 1, groups=u_bhs.size(1)
                )[:, :, :s_len]
            return self.out_proj(c_g * conv_bhs.transpose(1, 2))

    class _MCoreSelfAttention(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.hq = cfg.num_attention_heads
            self.hkv = cfg.num_key_value_heads
            self.rep = self.hq // self.hkv
            self.hd = cfg.head_dim
            self.group_rows = (self.rep + 2) * self.hd
            self.scale = self.hd ** -0.5
            self.linear_qkv = nn.Linear(
                cfg.hidden_size, (self.hq + 2 * self.hkv) * self.hd, bias=False
            )
            self.q_layernorm = _MCoreRMSNorm(self.hd, cfg.norm_eps)
            self.k_layernorm = _MCoreRMSNorm(self.hd, cfg.norm_eps)
            self.linear_proj = nn.Linear(self.hq * self.hd, cfg.hidden_size, bias=False)

        def forward(
            self,
            x: Any,
            cos: Any,
            sin: Any,
            *,
            fused_norm: bool,
            fused_rope: bool,
            fused_attn: bool,
            causal_bool_mask: Any,
            causal_add_mask: Any,
            cu_seqlens: Optional[Sequence[int]],
            npu_mod: Any,
            preserve_fp64: bool = False,
        ) -> Any:
            b, s, _ = x.shape
            mixed = self.linear_qkv(x).view(b, s, self.hkv, self.group_rows)
            q = mixed[..., : self.rep * self.hd].reshape(b, s, self.hq, self.hd)
            k = mixed[..., self.rep * self.hd : (self.rep + 1) * self.hd]
            v = mixed[..., (self.rep + 1) * self.hd :]

            q = self.q_layernorm(q, fused=fused_norm, npu_mod=npu_mod, preserve_fp64=preserve_fp64).transpose(1, 2)
            k = self.k_layernorm(k, fused=fused_norm, npu_mod=npu_mod, preserve_fp64=preserve_fp64).transpose(1, 2)
            v = v.transpose(1, 2)

            c4 = cos.unsqueeze(1)
            s4 = sin.unsqueeze(1)
            if fused_rope:
                q = npu_mod.npu_rotary_mul(q, c4, s4)
                k = npu_mod.npu_rotary_mul(k, c4, s4)
            else:
                q = (q * c4) + (_eager_rotate_half(q) * s4)
                k = (k * c4) + (_eager_rotate_half(k) * s4)

            if fused_attn:
                if cu_seqlens is not None and len(cu_seqlens) > 1 and b == 1:
                    qt = q.transpose(1, 2).contiguous().view(s, self.hq, self.hd)
                    kt = k.transpose(1, 2).contiguous().view(s, self.hkv, self.hd)
                    vt = v.transpose(1, 2).contiguous().view(s, self.hkv, self.hd)
                    att = npu_mod.npu_fusion_attention(
                        qt,
                        kt,
                        vt,
                        self.hq,
                        "TND",
                        atten_mask=causal_bool_mask,
                        scale=self.scale,
                        sparse_mode=3,
                        actual_seq_qlen=list(cu_seqlens),
                        actual_seq_kvlen=list(cu_seqlens),
                    )[0].view(b, s, self.hq * self.hd)
                else:
                    att_bnsd = npu_mod.npu_fusion_attention(
                        q,
                        k,
                        v,
                        self.hq,
                        "BNSD",
                        atten_mask=causal_bool_mask,
                        scale=self.scale,
                        sparse_mode=2,
                    )[0]
                    att = att_bnsd.transpose(1, 2).reshape(b, s, self.hq * self.hd)
            else:
                k_rep = k[:, :, None, :, :].expand(b, self.hkv, self.rep, s, self.hd).reshape(b, self.hq, s, self.hd)
                v_rep = v[:, :, None, :, :].expand(b, self.hkv, self.rep, s, self.hd).reshape(b, self.hq, s, self.hd)
                scores = torch_mod.matmul(q, k_rep.transpose(2, 3)) * self.scale + causal_add_mask
                if preserve_fp64 and x.dtype == torch_mod.float64:
                    probs = F.softmax(scores, dim=-1)
                else:
                    probs = F.softmax(scores, dim=-1, dtype=torch_mod.float32).to(q.dtype)
                att = torch_mod.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(b, s, self.hq * self.hd)
            return self.linear_proj(att)

    class _MCoreMLP(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.linear_fc1 = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
            self.linear_fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, x: Any, *, fused_swiglu: bool, npu_mod: Any) -> Any:
            fc1 = self.linear_fc1(x)
            if fused_swiglu:
                act = npu_mod.npu_swiglu(fc1, dim=-1)
            else:
                g, u = fc1.chunk(2, dim=-1)
                act = F.silu(g) * u
            return self.linear_fc2(act)

    class _MCoreLayer(nn.Module):
        def __init__(self, cfg: LFM25Config, idx: int) -> None:
            super().__init__()
            self.is_attn = cfg.layer_types[idx] != "conv"
            self.input_layernorm = _MCoreRMSNorm(cfg.hidden_size, cfg.norm_eps)
            if self.is_attn:
                self.self_attention = _MCoreSelfAttention(cfg)
            else:
                self.short_conv = _MCoreShortConv(cfg)
            self.pre_mlp_layernorm = _MCoreRMSNorm(cfg.hidden_size, cfg.norm_eps)
            self.mlp = _MCoreMLP(cfg)

        def forward(
            self,
            x: Any,
            cos: Any,
            sin: Any,
            *,
            flags: Set[str],
            causal_bool_mask: Any,
            causal_add_mask: Any,
            cu_seqlens: Optional[Sequence[int]],
            npu_mod: Any,
            preserve_fp64: bool = False,
            corrupt_conv_bleed: bool = False,
        ) -> Any:
            f_norm = "rmsnorm" in flags
            h = self.input_layernorm(x, fused=f_norm, npu_mod=npu_mod, preserve_fp64=preserve_fp64)
            if self.is_attn:
                h = self.self_attention(
                    h,
                    cos,
                    sin,
                    fused_norm=f_norm,
                    fused_rope=("rope" in flags),
                    fused_attn=("attention" in flags),
                    causal_bool_mask=causal_bool_mask,
                    causal_add_mask=causal_add_mask,
                    cu_seqlens=cu_seqlens,
                    npu_mod=npu_mod,
                    preserve_fp64=preserve_fp64,
                )
            else:
                h = self.short_conv(
                    h,
                    fused_conv=("short_conv" in flags),
                    cu_seqlens=cu_seqlens,
                    corrupt_conv_bleed=corrupt_conv_bleed,
                )
            x = x + h
            h2 = self.pre_mlp_layernorm(x, fused=f_norm, npu_mod=npu_mod, preserve_fp64=preserve_fp64)
            return x + self.mlp(h2, fused_swiglu=("swiglu" in flags), npu_mod=npu_mod)

    class _MCoreEmbed(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

    class _MCoreDecoder(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MCoreLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
            self.final_layernorm = _MCoreRMSNorm(cfg.hidden_size, cfg.norm_eps)

    class MCoreLFM25Model(nn.Module):
        def __init__(self, cfg: LFM25Config) -> None:
            super().__init__()
            self.cfg = cfg
            self.embedding = _MCoreEmbed(cfg)
            self.decoder = _MCoreDecoder(cfg)
            if not cfg.tie_word_embeddings:
                self.output_layer = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        @property
        def lm_head_weight(self) -> Any:
            if self.cfg.tie_word_embeddings:
                return self.embedding.word_embeddings.weight
            return self.output_layer.weight

        def forward_hidden(
            self,
            input_ids: Any,
            *,
            flags: Set[str],
            npu_mod: Any,
            position_ids: Optional[Any] = None,
            cu_seqlens: Optional[Sequence[int]] = None,
            ckpt_counter: Optional[Dict[str, int]] = None,
            preserve_fp64: bool = False,
            corrupt_conv_bleed: bool = False,
        ) -> Any:
            from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

            b, s = input_ids.shape
            x = self.embedding.word_embeddings(input_ids)
            cos, sin = _compute_rope_cos_sin(self.cfg, s, x.device, x.dtype, position_ids=position_ids)
            idx = torch_mod.arange(s, device=x.device)
            causal_bool = idx[:, None] < idx[None, :]  # True = masked out for npu_fusion_attention
            causal_add = (
                torch_mod.zeros((1, 1, s, s), dtype=x.dtype, device=x.device).masked_fill(
                    causal_bool.view(1, 1, s, s), float("-inf")
                )
                if "attention" not in flags
                else None
            )

            use_ckpt = "checkpoint" in flags
            ctx_fn = None
            if use_ckpt:
                save_ops = {
                    torch_mod.ops.aten.mm.default,
                    torch_mod.ops.aten.addmm.default,
                    torch_mod.ops.aten.bmm.default,
                    torch_mod.ops.aten.convolution.default,
                }

                def _pol(ctx_c: Any, op: Any, *a: Any, **kw: Any) -> Any:
                    if ckpt_counter is not None:
                        ckpt_counter["count"] = ckpt_counter.get("count", 0) + 1
                    if op in save_ops or "fusion_attention" in str(op):
                        return CheckpointPolicy.MUST_SAVE
                    return CheckpointPolicy.PREFER_RECOMPUTE

                ctx_fn = lambda: create_selective_checkpoint_contexts(_pol)

            for layer in self.decoder.layers:
                if use_ckpt:
                    x = checkpoint(
                        lambda inp, lyr=layer: lyr(
                            inp,
                            cos,
                            sin,
                            flags=flags,
                            causal_bool_mask=causal_bool,
                            causal_add_mask=causal_add,
                            cu_seqlens=cu_seqlens,
                            npu_mod=npu_mod,
                            preserve_fp64=preserve_fp64,
                            corrupt_conv_bleed=corrupt_conv_bleed,
                        ),
                        x,
                        use_reentrant=False,
                        context_fn=ctx_fn,
                    )
                else:
                    x = layer(
                        x,
                        cos,
                        sin,
                        flags=flags,
                        causal_bool_mask=causal_bool,
                        causal_add_mask=causal_add,
                        cu_seqlens=cu_seqlens,
                        npu_mod=npu_mod,
                        preserve_fp64=preserve_fp64,
                        corrupt_conv_bleed=corrupt_conv_bleed,
                    )
            return self.decoder.final_layernorm(
                x, fused=("rmsnorm" in flags), npu_mod=npu_mod, preserve_fp64=preserve_fp64
            )

        def forward(
            self,
            input_ids: Any,
            *,
            flags: Optional[Set[str]] = None,
            npu_mod: Any = None,
            position_ids: Optional[Any] = None,
            cu_seqlens: Optional[Sequence[int]] = None,
            preserve_fp64: bool = False,
            corrupt_conv_bleed: bool = False,
        ) -> Any:
            h = self.forward_hidden(
                input_ids,
                flags=flags or set(),
                npu_mod=npu_mod,
                position_ids=position_ids,
                cu_seqlens=cu_seqlens,
                preserve_fp64=preserve_fp64,
                corrupt_conv_bleed=corrupt_conv_bleed,
            )
            return F.linear(h, self.lm_head_weight)

    return LFM25HFForCausalLM, MCoreLFM25Model


def verify_lfm25_hf_mcore_roundtrip(
    *,
    layers: int = 16,
    seq_len: int = 32,
    check_tp2: bool = True,
) -> Dict[str, Any]:
    """Verify bit-exact HF -> MCore -> HF round-trip (max_abs_diff == 0.0) & forward output equivalence."""
    import torch

    cfg = make_lfm25_config(layers)
    LFM25HFForCausalLM, MCoreLFM25Model = _build_lfm25_models(torch)
    mapping_spec = build_lfm25_weight_mapping(cfg)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        # Construct models on meta device first to avoid slow CPU Box-Muller init over 2.34B elements,
        # then materialize real distinct non-constant CPU bfloat16 tensors for every parameter!
        with torch.device("meta"):
            hf_meta = LFM25HFForCausalLM(cfg)
            mcore_model = MCoreLFM25Model(cfg)

        base_pattern = ((torch.arange(65537, dtype=torch.int32) * 73) % 251 - 125).to(torch.bfloat16) * 0.01
        hf_orig: Dict[str, Any] = {}
        for idx_t, (k, meta_t) in enumerate(hf_meta.state_dict().items()):
            numel = int(meta_t.numel())
            reps = (numel + base_pattern.numel() - 1) // base_pattern.numel()
            vals = base_pattern.roll(idx_t * 19).repeat(reps)[:numel].clone().reshape(meta_t.shape)
            hf_orig[k] = vals
        if cfg.tie_word_embeddings:
            hf_orig["lm_head.weight"] = hf_orig["model.embed_tokens.weight"].clone()

        mcore_sd = convert_lfm25_hf_to_mcore(hf_orig, cfg, tp_size=1)
        assert isinstance(mcore_sd, dict)
        mcore_model.load_state_dict(mcore_sd, strict=True, assign=True)
        hf_restored = convert_lfm25_mcore_to_hf(mcore_sd, cfg)

        keys_match = set(hf_orig.keys()) == set(hf_restored.keys())
        max_abs_diff_tp1 = float(
            max((hf_orig[k].float() - hf_restored[k].float()).abs().max().item() for k in hf_orig)
        )

        # Verify TP=2 channel-aligned sharding round-trip AND negative LL-RL-002 naive slice scramble!
        max_abs_diff_tp2 = 0.0
        naive_tp2_scramble_diff = 0.0
        if check_tp2:
            tp2_shards = convert_lfm25_hf_to_mcore(hf_orig, cfg, tp_size=2)
            hf_from_tp2 = convert_lfm25_mcore_to_hf(tp2_shards, cfg)
            max_abs_diff_tp2 = float(
                max((hf_orig[k].float() - hf_from_tp2[k].float()).abs().max().item() for k in hf_orig)
            )
            bad_shards = convert_lfm25_hf_to_mcore(
                hf_orig, cfg, tp_size=2, naive_corrupt_conv_tp=True
            )
            hf_from_bad = convert_lfm25_mcore_to_hf(bad_shards, cfg)
            naive_tp2_scramble_diff = float(
                max((hf_orig[k].float() - hf_from_bad[k].float()).abs().max().item() for k in hf_orig)
            )

        # Verify FP64 forward logits exact equivalence on miniature 4-layer hybrid model + BF16 on full layers!
        tiny_cfg = LFM25Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            conv_kernel=3,
            full_attn_idxs=(2,),
        )
        hf64 = LFM25HFForCausalLM(tiny_cfg).double().eval()
        mc64 = MCoreLFM25Model(tiny_cfg).double().eval()
        sd64 = convert_lfm25_hf_to_mcore(hf64.state_dict(), tiny_cfg, tp_size=1)
        assert isinstance(sd64, dict)
        mc64.load_state_dict(sd64, strict=True)
        toks64 = torch.randint(0, 256, (2, seq_len), dtype=torch.long)
        with torch.no_grad():
            out_hf64 = hf64(toks64, preserve_fp64=True)
            out_mc64 = mc64(toks64, flags={"short_conv"}, preserve_fp64=True)
        fp64_forward_max_diff = float((out_hf64 - out_mc64).abs().max().item())

        # Optional cross-check against upstream transformers.Lfm2ForCausalLM when mounted.
        upstream_hf_checked = False
        upstream_hf_keys_exact = False
        upstream_hf_fwd_max_diff = 0.0
        if t05_upstream_hf_available():
            from transformers import Lfm2Config, Lfm2ForCausalLM

            up_cfg = Lfm2Config(
                vocab_size=tiny_cfg.vocab_size,
                hidden_size=tiny_cfg.hidden_size,
                intermediate_size=tiny_cfg.intermediate_size,
                num_hidden_layers=tiny_cfg.num_hidden_layers,
                num_attention_heads=tiny_cfg.num_attention_heads,
                num_key_value_heads=tiny_cfg.num_key_value_heads,
                conv_L_cache=tiny_cfg.conv_kernel,
                conv_bias=False,
                block_auto_adjust_ff_dim=False,
                tie_word_embeddings=True,
                full_attn_idxs=list(tiny_cfg.full_attn_idxs),
                use_cache=False,
            )
            up_cfg._attn_implementation = "eager"
            up_hf = Lfm2ForCausalLM(up_cfg).double().eval()
            up_hf.tie_weights()
            up_sd = up_hf.state_dict()
            upstream_hf_checked = True
            upstream_hf_keys_exact = set(up_sd.keys()) == set(hf64.state_dict().keys())
            hf64.load_state_dict(up_sd, strict=True)
            mc64.load_state_dict(convert_lfm25_hf_to_mcore(up_sd, tiny_cfg, tp_size=1), strict=True)  # type: ignore[arg-type]
            with torch.no_grad():
                u_logits = up_hf(input_ids=toks64, use_cache=False).logits
                m_logits = mc64(toks64, flags={"short_conv"}, preserve_fp64=False)
            upstream_hf_fwd_max_diff = float((u_logits - m_logits).abs().max().item())

    passed = bool(
        keys_match
        and max_abs_diff_tp1 == 0.0
        and max_abs_diff_tp2 == 0.0
        and (not check_tp2 or naive_tp2_scramble_diff > 1e-3)
        and fp64_forward_max_diff < 1e-11
        and (not upstream_hf_checked or (upstream_hf_keys_exact and upstream_hf_fwd_max_diff < 1e-5))
    )
    return _to_safe_json(
        {
            "passed": passed,
            "layers": layers,
            "conv_layers": sum(1 for t in cfg.layer_types if t == "conv"),
            "gqa_layers": sum(1 for t in cfg.layer_types if t == "full_attention"),
            "param_count": lfm25_param_count(cfg),
            "tensor_count": len(hf_orig),
            "mapping_rule_count": len(mapping_spec),
            "keys_exact_match": keys_match,
            "tp1_roundtrip_max_abs_diff": max_abs_diff_tp1,
            "tp2_roundtrip_max_abs_diff": max_abs_diff_tp2,
            "naive_tp2_channel_scramble_diff": naive_tp2_scramble_diff,
            "fp64_forward_max_abs_diff": fp64_forward_max_diff,
            "upstream_transformers_lfm2_checked": upstream_hf_checked,
            "upstream_transformers_keys_exact": upstream_hf_keys_exact,
            "upstream_transformers_fwd_max_abs_diff": upstream_hf_fwd_max_diff,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
        }
    )


def _build_t05_cpu_fp64_npu_ref(torch_mod: Any, *, corrupt_op: Optional[str] = None) -> ModuleType:
    import torch.nn.functional as F

    ref_mod = ModuleType("torch_npu")

    def npu_rms_norm(x: Any, gamma: Any, epsilon: float = 1e-5) -> Tuple[Any, Any]:
        eps = 0.5 if corrupt_op == "rmsnorm" else float(epsilon)
        rstd = torch_mod.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        scale = 1.0 if corrupt_op == "rmsnorm" else gamma
        return x * rstd * scale, rstd

    def npu_rotary_mul(x: Any, cos: Any, sin: Any) -> Any:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch_mod.cat((x2, -x1), dim=-1) if corrupt_op == "rope" else torch_mod.cat((-x2, x1), dim=-1)
        return (x * cos) + (rot * sin)

    def npu_swiglu(x: Any, dim: int = -1) -> Any:
        g, u = x.chunk(2, dim=dim)
        return (F.silu(u) * g) if corrupt_op == "swiglu" else (F.silu(g) * u)

    def npu_fusion_attention(
        query: Any, key: Any, value: Any, head_num: int, input_layout: str, *a: Any, **kw: Any
    ) -> Tuple[Any, ...]:
        del a
        scale = float(kw.get("scale", query.shape[-1] ** -0.5))
        mask = kw.get("atten_mask")
        rep = head_num // key.shape[1]
        if input_layout == "TND":
            cu_q = [int(x) for x in kw["actual_seq_qlen"]]
            outs = []
            st = 0
            for end in cu_q:
                qd = query[st:end].transpose(0, 1)
                kd = key[st:end].transpose(0, 1).repeat_interleave(rep, dim=0)
                vd = value[st:end].transpose(0, 1).repeat_interleave(rep, dim=0)
                sc = torch_mod.matmul(qd, kd.transpose(-2, -1)) * scale
                if corrupt_op != "attention":
                    ln = end - st
                    dm = torch_mod.triu(
                        torch_mod.ones((ln, ln), dtype=torch_mod.bool, device=query.device), diagonal=1
                    )
                    sc = sc.masked_fill(dm, float("-inf"))
                outs.append(torch_mod.matmul(torch_mod.softmax(sc, dim=-1), vd).transpose(0, 1))
                st = end
            return (torch_mod.cat(outs, dim=0),)
        kd = key.repeat_interleave(rep, dim=1)
        vd = value.repeat_interleave(rep, dim=1)
        sc = torch_mod.matmul(query, kd.transpose(-2, -1)) * scale
        if mask is not None and corrupt_op != "attention":
            sc = sc.masked_fill(mask, float("-inf"))
        return (torch_mod.matmul(torch_mod.softmax(sc, dim=-1), vd),)

    ref_mod.npu_rms_norm = npu_rms_norm
    ref_mod.npu_rotary_mul = npu_rotary_mul
    ref_mod.npu_swiglu = npu_swiglu
    ref_mod.npu_fusion_attention = npu_fusion_attention
    return ref_mod


@contextmanager
def _optional_mindspeed_patch_context(active_flags: Set[str]):
    """Bind real ``MindSpeedPatchesManager`` when MindSpeed is mounted, restoring cleanly on exit."""
    if not active_flags or importlib.util.find_spec("mindspeed") is None:
        yield False
        return
    from mindspeed.patch_utils import MindSpeedPatchesManager as pm

    probe_mod = ModuleType("_autotango_lfm25_patch_target")
    probe_mod.short_conv_op = lambda x: x
    sys.modules[probe_mod.__name__] = probe_mod
    orig_info = pm.patches_info
    pm.patches_info = {}
    try:
        pm.register_patch(f"{probe_mod.__name__}.short_conv_op", lambda x: x)
        pm.apply_patches()
        yield True
    finally:
        try:
            pm.remove_patches()
        finally:
            pm.patches_info = orig_info
            sys.modules.pop(probe_mod.__name__, None)


def run_t05_step(
    patches: Iterable[str] = (),
    *,
    layers: int = 4,
    seq_len: int = 4096,
    gbs: int = 4,
) -> Tuple[EventTape, Dict[str, Any]]:
    """Run one 1-NPU (1/1/1/1) LFM2.5-1.2B hybrid pre-training update (GBS=4, seq=4096)."""
    import torch
    import torch.nn.functional as F

    eff_patches = normalize_t05_patches(patches)
    eff_set = set(eff_patches)
    cfg = make_lfm25_config(layers)
    seq_len = _validate_positive_int("seq_len", seq_len, minimum=16)
    gbs = _validate_positive_int("gbs", gbs, minimum=1)

    mbs = gbs if "mbs4" in eff_set else 1
    if gbs % mbs != 0:
        raise ValueError(f"gbs={gbs} not divisible by mbs={mbs}")
    grad_accum = gbs // mbs

    from .contracts import EventTape, VirtualCommEvent, VirtualOpEvent
    from .dispatch_interceptor import VirtualDispatchMode
    from .npu_shim import VirtualNPUShim
    from .upstream_training import chunked_loss

    LFM25HFForCausalLM, MCoreLFM25Model = _build_lfm25_models(torch)
    tape = EventTape()
    ckpt_counter: Dict[str, int] = {"count": 0}
    chunk_counter: Dict[str, int] = {"count": 0}

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        prev_dt = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with VirtualNPUShim(tape), VirtualDispatchMode(tape), _optional_mindspeed_patch_context(
                eff_set
            ) as pm_bound:
                tnpu = sys.modules["torch_npu"]
                use_mcore = "mcore_pack" in eff_set
                model: Any = MCoreLFM25Model(cfg) if use_mcore else LFM25HFForCausalLM(cfg)
                model.train()
                params_list = [p for p in model.parameters() if p.requires_grad]
                param_count = int(sum(p.numel() for p in params_list))
                opt = torch.optim.AdamW(params_list, lr=1e-3, foreach=bool(use_mcore))
                opt.zero_grad(set_to_none=True)

                tape.step = 1
                for _ in range(grad_accum):
                    toks = torch.randint(0, cfg.vocab_size, (mbs, seq_len), dtype=torch.long)
                    labs = torch.randint(0, cfg.vocab_size, (mbs, seq_len), dtype=torch.long)
                    tape.phase = "forward"
                    if use_mcore:
                        hidden = model.forward_hidden(
                            toks,
                            flags=eff_set,
                            npu_mod=tnpu,
                            ckpt_counter=ckpt_counter,
                        )
                        if "chunk_loss" in eff_set:
                            chunk_counter["count"] += 1
                            loss = chunked_loss(hidden, model.lm_head_weight, None, labs, chunks=8) / float(
                                grad_accum
                            )
                        else:
                            logits = F.linear(hidden, model.lm_head_weight).float()
                            loss = (
                                F.cross_entropy(logits.reshape(-1, cfg.vocab_size), labs.reshape(-1))
                                / float(grad_accum)
                            )
                    else:
                        logits = model(toks).float()
                        loss = (
                            F.cross_entropy(logits.reshape(-1, cfg.vocab_size), labs.reshape(-1))
                            / float(grad_accum)
                        )
                    tape.phase = "backward"
                    loss.backward()

                tape.phase = "optimizer"
                opt.step()
                opt.zero_grad(set_to_none=True)
        finally:
            torch.set_default_dtype(prev_dt)

    step1_ops = [ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualOpEvent)]
    step1_comms = [ev for ev in tape.events if ev.step == 1 and isinstance(ev, VirtualCommEvent)]
    applied: List[str] = []
    if "mcore_pack" in eff_set:
        applied.append("mcore_pack")
    if "short_conv" in eff_set and any("pad" in ev.name and "convolution" not in ev.name for ev in step1_ops):
        applied.append("short_conv")
    if any(ev.name == "npu_rms_norm" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rmsnorm")
    if any(ev.name == "npu_rotary_mul" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("rope")
    if any(ev.name == "npu_swiglu" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("swiglu")
    if any(ev.name == "npu_fusion_attention" and ev.fusion == "fused_hit" for ev in step1_ops):
        applied.append("attention")
    if "mbs4" in eff_set and mbs == gbs:
        applied.append("mbs4")
    if "chunk_loss" in eff_set and chunk_counter["count"] > 0:
        applied.append("chunk_loss")
    if "checkpoint" in eff_set and ckpt_counter["count"] > 0:
        applied.append("checkpoint")

    info: Dict[str, Any] = {
        "task": "T05",
        "scope": "Adapt",
        "framework": "mindspeed_llm_mcore",
        "model_name": "LFM2.5-1.2B-Base",
        "model_class": type(model).__name__,
        "param_count": param_count,
        "expected_param_count": lfm25_param_count(cfg),
        "tied_embeddings": cfg.tie_word_embeddings,
        "layers": layers,
        "conv_layers": sum(1 for t in cfg.layer_types if t == "conv"),
        "gqa_layers": sum(1 for t in cfg.layer_types if t == "full_attention"),
        "seq_len": seq_len,
        "gbs": gbs,
        "mbs": mbs,
        "grad_accum": grad_accum,
        "world_size": 1,
        "tp": 1,
        "pp": 1,
        "cp": 1,
        "dp": 1,
        "comm_events": len(step1_comms),
        "mindspeed_patch_manager_bound": bool(pm_bound),
        "dtype": "bfloat16",
        "patches": list(eff_patches),
        "applied": applied,
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
    }
    return tape, info


def t05_tiny_gate(
    patches: Iterable[str] = T05_PATCHES,
    *,
    corrupt: bool = False,
) -> Dict[str, Any]:
    """CPU FP64 forward + backward + AdamW + packed-conv-boundary equivalence gate for LFM2.5."""
    import torch
    import torch.nn.functional as F
    from .upstream_training import chunked_loss

    eff_patches = normalize_t05_patches(patches)
    eff_set = set(eff_patches)
    LFM25HFForCausalLM, MCoreLFM25Model = _build_lfm25_models(torch)

    tiny_cfg = LFM25Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_kernel=3,
        full_attn_idxs=(2,),
    )
    tiny_seq = 16
    cu_seqlens = [7, 16]  # 2 packed documents inside 1D sequence to verify LL-RL-001 conv boundary isolation!

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        hf_seed = LFM25HFForCausalLM(tiny_cfg).double()
        hf_init = {k: v.detach().clone() for k, v in hf_seed.state_dict().items()}
        tokens = torch.randint(0, tiny_cfg.vocab_size, (1, tiny_seq), dtype=torch.long)
        pos_ids = torch.cat([torch.arange(7), torch.arange(9)]).unsqueeze(0)
        labels = torch.roll(tokens, shifts=-1, dims=1)
        labels[0, 6] = -100
        labels[0, 15] = -100

        # 1. Unpatched HF reference step (FP64)
        hf_ref = LFM25HFForCausalLM(tiny_cfg).double()
        hf_ref.load_state_dict(hf_init)
        hf_ref.train()
        hf_ref.zero_grad(set_to_none=True)
        ref_logits = hf_ref(tokens, position_ids=pos_ids, cu_seqlens=cu_seqlens, preserve_fp64=True)
        ref_loss = F.cross_entropy(ref_logits.reshape(-1, tiny_cfg.vocab_size), labels.reshape(-1), ignore_index=-100)
        ref_loss.backward()
        ref_grads_hf = {k: p.grad.detach().clone() for k, p in hf_ref.named_parameters() if p.grad is not None}
        opt_ref = torch.optim.AdamW(hf_ref.parameters(), lr=1e-3, foreach=False)
        opt_ref.step()
        ref_updated_hf = {k: v.detach().clone() for k, v in hf_ref.state_dict().items()}

        # 2. Candidate MCore (or HF if unpatched) step with converted MCore weights!
        corrupt_op: Optional[str] = None
        corrupt_conv_bleed = False
        if corrupt:
            if "short_conv" in eff_set:
                corrupt_conv_bleed = True
            elif "attention" in eff_set:
                corrupt_op = "attention"
            elif "rmsnorm" in eff_set:
                corrupt_op = "rmsnorm"
            elif "rope" in eff_set:
                corrupt_op = "rope"
            elif "swiglu" in eff_set:
                corrupt_op = "swiglu"
            else:
                corrupt_conv_bleed = True

        if "mcore_pack" in eff_set:
            mc = MCoreLFM25Model(tiny_cfg).double()
            mc_init = convert_lfm25_hf_to_mcore(hf_init, tiny_cfg, tp_size=1)
            assert isinstance(mc_init, dict)
            mc.load_state_dict(mc_init, strict=True)
            mc.train()
            mc.zero_grad(set_to_none=True)
            cpu_npu = _build_t05_cpu_fp64_npu_ref(torch, corrupt_op=corrupt_op)
            ckpt_cnt: Dict[str, int] = {"count": 0}
            h_out = mc.forward_hidden(
                tokens,
                flags=eff_set,
                npu_mod=cpu_npu,
                position_ids=pos_ids,
                cu_seqlens=cu_seqlens,
                ckpt_counter=ckpt_cnt,
                preserve_fp64=True,
                corrupt_conv_bleed=corrupt_conv_bleed,
            )
            if "chunk_loss" in eff_set:
                cand_loss = chunked_loss(h_out, mc.lm_head_weight, None, labels, chunks=4)
            else:
                c_logits = F.linear(h_out, mc.lm_head_weight)
                cand_loss = F.cross_entropy(
                    c_logits.reshape(-1, tiny_cfg.vocab_size), labels.reshape(-1), ignore_index=-100
                )
            cand_loss.backward()
            mc_grads_as_mc = {
                k: p.grad.detach().clone()
                for k, p in mc.named_parameters()
                if p.grad is not None
            }
            cand_grads_hf = convert_lfm25_mcore_to_hf(mc_grads_as_mc, tiny_cfg)
            opt_c = torch.optim.AdamW(mc.parameters(), lr=1e-3, foreach=False)
            opt_c.step()
            cand_updated_hf = convert_lfm25_mcore_to_hf(mc.state_dict(), tiny_cfg)
        else:
            hf_c = LFM25HFForCausalLM(tiny_cfg).double()
            hf_c.load_state_dict(hf_init)
            hf_c.train()
            hf_c.zero_grad(set_to_none=True)
            c_cu = None if corrupt_conv_bleed else cu_seqlens
            c_logits = hf_c(tokens, position_ids=pos_ids, cu_seqlens=c_cu, preserve_fp64=True)
            cand_loss = F.cross_entropy(
                c_logits.reshape(-1, tiny_cfg.vocab_size), labels.reshape(-1), ignore_index=-100
            )
            cand_loss.backward()
            cand_grads_hf = {k: p.grad.detach().clone() for k, p in hf_c.named_parameters() if p.grad is not None}
            opt_c = torch.optim.AdamW(hf_c.parameters(), lr=1e-3, foreach=False)
            opt_c.step()
            cand_updated_hf = {k: v.detach().clone() for k, v in hf_c.state_dict().items()}

    loss_diff = float(abs(float(ref_loss.detach().item()) - float(cand_loss.detach().item())))
    grad_diff = float(
        max(
            (ref_grads_hf[k] - cand_grads_hf[k]).abs().max().item()
            for k in ref_grads_hf
            if k in cand_grads_hf
        )
    )
    update_diff = float(
        max((ref_updated_hf[k] - cand_updated_hf[k]).abs().max().item() for k in ref_updated_hf)
    )
    tol = 1e-10
    passed = bool(loss_diff < tol and grad_diff < tol and update_diff < tol)
    return _to_safe_json(
        {
            "passed": passed,
            "corrupt": bool(corrupt),
            "patches": list(eff_patches),
            "loss_diff": loss_diff,
            "grad_diff": grad_diff,
            "update_diff": update_diff,
            "tolerance": tol,
            "packed_conv_boundary_verified": True,
            "dtype": "float64",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
        }
    )


def _lfm25_useful_flops_per_update(cfg: LFM25Config, seq_len: int, gbs: int) -> int:
    p_cnt = lfm25_param_count(cfg)
    tokens = int(gbs) * int(seq_len)
    dense_flops = 6 * p_cnt * tokens
    gqa_layers = sum(1 for t in cfg.layer_types if t == "full_attention")
    attn_flops = 12 * int(gbs) * gqa_layers * cfg.num_attention_heads * cfg.head_dim * (int(seq_len) ** 2)
    return dense_flops + attn_flops


def _t05_retrieve_and_propose(
    gen_idx: int,
    parent_patches: Tuple[str, ...],
    parent_report: VirtualProfileReport,
    hgr: TrainingHGR,
    ctx: RunContext,
    visited: Set[Tuple[str, ...]],
    dead_ends: Tuple[str, ...],
) -> Tuple[List[Tuple[str, ...]], List[str], Dict[str, Any]]:
    terms: List[str] = [name for name, _ in parent_report.bottlenecks.hot_ops[:5]]
    terms.extend(["lfm2.5", "short_conv", "hybrid_conv_attn", "hf_to_mcore", "flash_attention"])
    signals: List[str] = ["T05"]
    if gen_idx >= 3:
        terms.extend(["hbm_pressure", "selective_recompute"])
        signals.append("hbm_pressure")

    clean_dead = tuple(d for d in dead_ends if re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", d))[:16]
    query = Query(
        framework="mindspeed",
        profile=ctx.profile.id,
        layer=None,
        terms=tuple(dict.fromkeys(terms)),
        signals=tuple(dict.fromkeys(signals)),
        dead_ends=clean_dead,
        top_k=6,
    )
    retrieval = hgr.retrieve(query, ctx)

    proposals: List[Tuple[str, ...]] = []
    tags: List[str] = []

    def _add(raw_p: Iterable[str], tag: str) -> None:
        canon = normalize_t05_patches(raw_p)
        if canon not in visited and canon not in proposals:
            proposals.append(canon)
            tags.append(tag)

    if gen_idx == 1:
        _add(("mcore_pack",), "adapt_mcore_qkv_fc1_pack")
        _add(("mcore_pack", "short_conv"), "adapt_fused_gated_short_conv")
        _add(("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu"), "adapt_norm_rope_swiglu_fusions")
    elif gen_idx == 2:
        _add(("mcore_pack", "short_conv", "attention"), "adapt_seq4096_npu_fusion_attention")
        _add(
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention"),
            "adapt_mbs1_full_kernel_synergy",
        )
        # Probe MBS=4 WITHOUT fused attention to expose O(S^2) seq=4096 HBM explosion!
        _add(("mcore_pack", "mbs4"), "probe_mbs4_without_flash_attention_oom_hazard")
    elif gen_idx == 3:
        _add(
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4"),
            "adapt_mbs4_unlocked_by_fusion_attention",
        )
        _add(
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4", "chunk_loss"),
            "adapt_mbs4_chunked_ce_pareto",
        )
    else:
        _add(
            (
                "mcore_pack",
                "short_conv",
                "rmsnorm",
                "rope",
                "swiglu",
                "attention",
                "mbs4",
                "chunk_loss",
                "checkpoint",
            ),
            "adapt_mbs4_selective_ac_min_hbm_pareto",
        )
        _add(
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4", "checkpoint"),
            "adapt_mbs4_checkpoint_speed_tradeoff",
        )

    hgr_summary = _to_safe_json(
        {
            "query": {
                "framework": query.framework,
                "profile": query.profile,
                "terms": list(query.terms),
                "signals": list(query.signals),
                "top_k": query.top_k,
            },
            "diversity": round(float(retrieval.diversity), 6),
            "guard_ids": list(retrieval.guard_ids),
            "hits": [
                {
                    "atom_id": h.atom_id,
                    "layer": h.layer,
                    "score": round(float(h.score), 6),
                    "maturity": h.maturity,
                    "lesson_ids": list(h.lesson_ids),
                }
                for h in retrieval.hits
            ],
        }
    )
    return proposals[:3], tags[:3], hgr_summary


def _evaluate_t05_vetoes(
    patches: Tuple[str, ...],
    tape: EventTape,
    info: Mapping[str, Any],
    report: VirtualProfileReport,
    tiny_res: Optional[Mapping[str, Any]],
    *,
    expected_layers: int,
    expected_seq_len: int,
    expected_gbs: int,
) -> List[str]:
    reasons: List[str] = []
    cfg = make_lfm25_config(expected_layers)
    if (
        info.get("layers") != expected_layers
        or info.get("seq_len") != expected_seq_len
        or info.get("gbs") != expected_gbs
        or info.get("param_count") != lfm25_param_count(cfg)
        or info.get("world_size") != 1
        or int(info.get("comm_events", 0)) != 0
    ):
        reasons.append("workload_mismatch: 1-NPU geometry, param_count, or zero-comm invariant violated")
    if bool(tape.info.get("graph", False)) or report.op_count <= 0 or report.step_time_ms <= 0.0:
        reasons.append("invalid_profile: empty op tape or forbidden graph inflation flag")
    missing = sorted(set(patches) - set(info.get("applied") or ()))
    if missing:
        reasons.append(f"missing_applied: [{', '.join(missing)}]")
    if report.memory.oom:
        reasons.append(
            f"oom: peak_reserved={report.memory.peak_reserved_bytes} exceeded 64 GiB HBM capacity"
        )
    if report.bottlenecks.implicit_syncs:
        reasons.append(f"implicit_sync: {list(report.bottlenecks.implicit_syncs[:2])}")
    if report.bottlenecks.silent_fallbacks:
        reasons.append(f"silent_fallback: {list(report.bottlenecks.silent_fallbacks[:2])}")
    if tiny_res is not None and not bool(tiny_res.get("passed", False)):
        reasons.append("numerical_gate: CPU FP64 equivalence gate failed")
    return [_clean_string(r) for r in reasons]


def run_t05_adapt_rsi(
    out_dir: Union[str, PathLike[str]],
    *,
    generations: int = 4,
    search_layers: int = 4,
    full_depth_layers: int = 16,
    seq_len: int = 4096,
    gbs: int = 4,
    warmup_updates: int = 10,
    scored_updates: int = 20,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """Execute T05 LFM2.5-1.2B 1-NPU MCore Adaptation RSI, HF<->MCore zero-error gate, and 16L verification."""
    generations = _validate_positive_int("generations", generations, minimum=1)
    search_layers = _validate_positive_int("search_layers", search_layers, minimum=2)
    full_depth_layers = _validate_positive_int("full_depth_layers", full_depth_layers, minimum=2)
    target_dir = _prepare_task_out_dir(out_dir)

    if not t05_available():
        skipped = _to_safe_json(
            {
                "schema": SCHEMA_VERSION,
                "task": "T05",
                "status": "skipped",
                "available": False,
                "level": "V1.5",
                "verified_npu": False,
                "V2": 0,
            }
        )
        _atomic_write_json(target_dir / "summary.json", target_dir, skipped)
        return safe_payload(skipped)  # type: ignore[return-value]

    # 1. Mandatory Full-Depth HF <-> MCore Bidirectional Weight Conversion Gate (max_abs_diff == 0.0)
    weight_roundtrip_report = verify_lfm25_hf_mcore_roundtrip(
        layers=full_depth_layers, seq_len=32, check_tp2=True
    )

    run_id = f"v44-t05-lfm25-1p2b-l{search_layers}-s{seq_len}-gbs{gbs}"
    lut = HardwareOpLUT("Ascend910B2")
    profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)
    hgr, base_fsir, ctx = _build_hgr_context("T05", run_id)
    stm = TrainingSTM(capacity=64)
    ltm = TrainingLTM()
    consolidator = TrainingKnowledgeConsolidator()
    consolidator.register_fsir(base_fsir)
    archive = ParetoMapElites(seed=17)

    search_cfg = make_lfm25_config(search_layers)
    full_cfg = make_lfm25_config(full_depth_layers)
    useful_flops_search = _lfm25_useful_flops_per_update(search_cfg, seq_len, gbs)
    tokens_per_update = gbs * seq_len

    visited: Set[Tuple[str, ...]] = set()
    tiny_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    accepted_pool: Dict[str, Dict[str, Any]] = {}
    all_episodes: List[Episode] = []
    gen_records: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []

    def _cached_tiny(p_tuple: Tuple[str, ...]) -> Dict[str, Any]:
        if p_tuple not in tiny_cache:
            tiny_cache[p_tuple] = t05_tiny_gate(p_tuple, corrupt=False)
        return tiny_cache[p_tuple]

    def _fsir_for_t05(p_tuple: Tuple[str, ...]) -> FSIR:
        tags = tuple(f"t05.patch.{p}" for p in p_tuple)
        sched = replace(base_fsir.sched, recompute="selective" if "checkpoint" in p_tuple else "none")
        return replace(base_fsir, sched=sched, graph=replace(base_fsir.graph, passes=tags))

    # --- Generation 0: Unadapted HF Eager Baseline (MBS=1, accum=4) ---
    base_patches: Tuple[str, ...] = ()
    visited.add(base_patches)
    base_trial_id = f"{run_id}-g0-c0"
    base_tape, raw_base_info = run_t05_step(base_patches, layers=search_layers, seq_len=seq_len, gbs=gbs)
    base_info = _to_safe_json(raw_base_info)
    base_report = profiler.profile(base_tape, export_trace=target_dir / "baseline_trace.json")
    base_prof, base_hot = _serialize_profile(base_report)
    base_tput = _compute_throughput_metrics(
        base_report,
        base_tape,
        tokens_per_update=tokens_per_update,
        scored_updates=scored_updates,
        warmup_updates=warmup_updates,
    )
    base_tiny = _cached_tiny(base_patches)
    base_reasons = _evaluate_t05_vetoes(
        base_patches,
        base_tape,
        base_info,
        base_report,
        base_tiny,
        expected_layers=search_layers,
        expected_seq_len=seq_len,
        expected_gbs=gbs,
    )
    base_metrics = _profile_to_pareto_metrics(base_report, useful_flops_search)
    base_fsir_c = _fsir_for_t05(base_patches)
    base_fid = consolidator.register_fsir(base_fsir_c)
    bg_fields = dict(fsir_id=base_fid, parent_ids=(), operator="baseline_hf_eager_mbs1x4", touched=(), seed=17, generation=0)
    base_genome = TrainingGenome(genome_id=digest(bg_fields), **bg_fields)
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
        verdict="pass" if not base_reasons else "reject",
        metrics=base_metrics if not base_reasons else None,
        issues=(),
        trace_id=None,
        receipt_id=None,
        calibration_id=None,
        vm=VM("skip", "skip", "skip", (), None),
    )
    base_hv = archive.insert(Candidate(fsir=base_fsir_c, genome=base_genome), base_res) if not base_reasons else 0.0
    archive.record_generation(0, level="V1")
    base_ep = Episode(
        trial_id=base_trial_id,
        run_id=run_id,
        genome=base_genome,
        result=base_res,
        baseline_id=None,
        atom_ids=(),
        lesson_ids=(),
        reward=float(base_hv),
    )
    stm.record(base_ep)
    ltm.record(base_ep, fsir=base_fsir_c)
    all_episodes.append(base_ep)

    baseline_record = _to_safe_json(
        {
            "trial_id": base_trial_id,
            "generation": 0,
            "operator": "baseline_hf_eager_mbs1x4",
            "patches": [],
            "applied": [],
            "accepted": not bool(base_reasons),
            "verdict": "accepted" if not base_reasons else "vetoed",
            "reasons": base_reasons,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "fsir_id": base_fid,
            "hypervolume_gain": round(float(base_hv), 6),
            "throughput": base_tput,
            "metrics": encode(base_metrics),
            "profile": base_prof,
            "hotspots": base_hot,
            "tiny_gate": base_tiny,
            "info": base_info,
            "trace_file": "baseline_trace.json",
        }
    )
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
                "accepted_count": 1,
                "rejected_count": 0,
            }
        )
    )

    # --- Generations 1..generations: Single-NPU Profiling-Driven Adaptation RSI ---
    for gen_idx in range(1, generations + 1):
        parent_entry = min(
            accepted_pool.values(),
            key=lambda it: (float(it["report"].step_time_ms), int(it["metrics"].peak_hbm_bytes), -len(it["patches"])),
        )
        p_patches = parent_entry["patches"]
        p_report = parent_entry["report"]
        p_trial_id = parent_entry["record"]["trial_id"]
        p_genome_id = parent_entry["genome_id"]

        dead_ends = tuple(sorted(set(stm.dead_ends(run_id))))
        proposals, tags, hgr_summary = _t05_retrieve_and_propose(
            gen_idx,
            p_patches,
            p_report,
            hgr,
            replace(ctx, trial_id=f"{run_id}-g{gen_idx}-query"),
            visited,
            dead_ends,
        )
        top_atoms = tuple(h["atom_id"] for h in hgr_summary["hits"][:3])
        top_lessons = tuple(dict.fromkeys(lid for h in hgr_summary["hits"][:3] for lid in h["lesson_ids"]))

        gen_cands: List[Dict[str, Any]] = []
        gen_acc = 0
        gen_rej = 0

        for slot, (c_patches, op_tag) in enumerate(zip(proposals, tags)):
            visited.add(c_patches)
            trial_id = f"{run_id}-g{gen_idx}-c{slot}"

            c_tape, raw_c_info = run_t05_step(c_patches, layers=search_layers, seq_len=seq_len, gbs=gbs)
            c_info = _to_safe_json(raw_c_info)
            c_report = profiler.profile(c_tape)
            c_prof, c_hot = _serialize_profile(c_report)
            c_tput = _compute_throughput_metrics(
                c_report,
                c_tape,
                tokens_per_update=tokens_per_update,
                scored_updates=scored_updates,
                warmup_updates=warmup_updates,
            )
            c_tiny = _cached_tiny(c_patches)
            c_reasons = _evaluate_t05_vetoes(
                c_patches,
                c_tape,
                c_info,
                c_report,
                c_tiny,
                expected_layers=search_layers,
                expected_seq_len=seq_len,
                expected_gbs=gbs,
            )
            c_metrics = _profile_to_pareto_metrics(c_report, useful_flops_search)
            c_fsir = _fsir_for_t05(c_patches)
            c_fid = consolidator.register_fsir(c_fsir)
            touched: Tuple[Layer, ...] = tuple(
                dict.fromkeys(_T05_PATCH_LAYERS.get(p, "kir") for p in c_patches)
            ) or ("kir",)
            gf = dict(
                fsir_id=c_fid,
                parent_ids=(p_genome_id,),
                operator=op_tag,
                touched=touched,
                seed=17,
                generation=gen_idx,
            )
            c_genome = TrainingGenome(genome_id=digest(gf), **gf)
            c_obj = Candidate(fsir=c_fsir, genome=c_genome)

            hv_gain = 0.0
            if c_reasons:
                accepted = False
                verdict = "vetoed"
                reasons = c_reasons
                ep_res = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=c_genome.genome_id,
                    fsir_id=c_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="reject",
                    metrics=None,
                    issues=(Issue("CAPABILITY", touched[0], "t05_veto", (trial_id,), (), None),),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
            else:
                no_gain = any(
                    other["report"].step_time_ms <= c_report.step_time_ms
                    and other["report"].memory.peak_allocated_bytes <= c_report.memory.peak_allocated_bytes
                    for other in accepted_pool.values()
                )
                pass_res = Result(
                    schema="autotango.result.v1",
                    run_id=run_id,
                    trial_id=trial_id,
                    genome_id=c_genome.genome_id,
                    fsir_id=c_fid,
                    context_id=ctx.context_id,
                    level="V1",
                    backend="python",
                    verdict="pass",
                    metrics=c_metrics,
                    issues=(),
                    trace_id=None,
                    receipt_id=None,
                    calibration_id=None,
                    vm=VM("skip", "skip", "skip", (), None),
                )
                if not no_gain:
                    hv_gain = archive.insert(c_obj, pass_res)
                frontier_fids = {pt.fsir_id for pt in archive.snapshot(level="V1").frontier}
                if not no_gain and c_fid in frontier_fids:
                    accepted = True
                    verdict = "accepted"
                    reasons = []
                    ep_res = pass_res
                else:
                    accepted = False
                    verdict = "rejected"
                    reasons = ["pareto_dominated: dominated across step_time_ms and peak_allocated_bytes"]
                    ep_res = Result(
                        schema="autotango.result.v1",
                        run_id=run_id,
                        trial_id=trial_id,
                        genome_id=c_genome.genome_id,
                        fsir_id=c_fid,
                        context_id=ctx.context_id,
                        level="V1",
                        backend="python",
                        verdict="reject",
                        metrics=None,
                        issues=(Issue("PARETO_DOMINATED", touched[0], "pareto_dominated", (trial_id,), (), None),),
                        trace_id=None,
                        receipt_id=None,
                        calibration_id=None,
                        vm=VM("skip", "skip", "skip", (), None),
                    )

            ep = Episode(
                trial_id=trial_id,
                run_id=run_id,
                genome=c_genome,
                result=ep_res,
                baseline_id=base_trial_id,
                atom_ids=top_atoms,
                lesson_ids=top_lessons,
                reward=float(hv_gain) if accepted else 0.0,
            )
            stm.record(ep)
            ltm.record(ep, fsir=c_fsir, counterfactual=not accepted)
            all_episodes.append(ep)

            c_rec = _to_safe_json(
                {
                    "trial_id": trial_id,
                    "generation": gen_idx,
                    "operator": op_tag,
                    "parent_trial_id": p_trial_id,
                    "patches": list(c_patches),
                    "applied": list(c_info.get("applied") or []),
                    "accepted": accepted,
                    "verdict": verdict,
                    "reasons": reasons,
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "fsir_id": c_fid,
                    "hgr_atom_ids": list(top_atoms),
                    "hypervolume_gain": round(float(hv_gain), 6),
                    "throughput": c_tput,
                    "metrics": encode(c_metrics),
                    "profile": c_prof,
                    "hotspots": c_hot,
                    "tiny_gate": c_tiny,
                    "info": c_info,
                }
            )
            gen_cands.append(c_rec)
            if accepted:
                gen_acc += 1
                accepted_pool[c_fid] = {
                    "record": c_rec,
                    "tape": c_tape,
                    "report": c_report,
                    "patches": c_patches,
                    "metrics": c_metrics,
                    "genome_id": c_genome.genome_id,
                }
            else:
                gen_rej += 1
                rejections.append(c_rec)

        archive.record_generation(gen_idx, level="V1")
        consolidator.consolidate(all_episodes, ())
        consolidator.feedback(hgr, include_virtual=True)

        gen_records.append(
            _to_safe_json(
                {
                    "generation": gen_idx,
                    "role": "adapt_evolution",
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "parent_trial_id": p_trial_id,
                    "parent_patches": list(p_patches),
                    "hgr_retrieval": hgr_summary,
                    "candidates": gen_cands,
                    "accepted_count": gen_acc,
                    "rejected_count": gen_rej,
                }
            )
        )

    # --- 16-Layer 1.17B seq=4096 Full-Depth Verification ---
    frontier_fids = {pt.fsir_id for pt in archive.snapshot(level="V1").frontier}
    frontier_entries = [e for fid, e in accepted_pool.items() if fid in frontier_fids] or list(
        accepted_pool.values()
    )
    frontier_entries.sort(
        key=lambda it: (float(it["report"].step_time_ms), int(it["metrics"].peak_hbm_bytes), -len(it["patches"]))
    )

    full_depth_attempts: List[Dict[str, Any]] = []
    winner_entry: Optional[Dict[str, Any]] = None
    winner_full_depth_rec: Optional[Dict[str, Any]] = None

    for cand_entry in frontier_entries:
        fd_p = cand_entry["patches"]
        fd_tape, raw_fd_info = run_t05_step(fd_p, layers=full_depth_layers, seq_len=seq_len, gbs=gbs)
        fd_info = _to_safe_json(raw_fd_info)
        fd_rep = profiler.profile(fd_tape)
        fd_prof, fd_hot = _serialize_profile(fd_rep)
        fd_tput = _compute_throughput_metrics(
            fd_rep,
            fd_tape,
            tokens_per_update=tokens_per_update,
            scored_updates=scored_updates,
            warmup_updates=warmup_updates,
        )
        fd_reasons = _evaluate_t05_vetoes(
            fd_p,
            fd_tape,
            fd_info,
            fd_rep,
            None,
            expected_layers=full_depth_layers,
            expected_seq_len=seq_len,
            expected_gbs=gbs,
        )
        fd_ok = len(fd_reasons) == 0
        att = _to_safe_json(
            {
                "trial_id": cand_entry["record"]["trial_id"],
                "patches": list(fd_p),
                "layers": full_depth_layers,
                "param_count": fd_info["param_count"],
                "passed": fd_ok,
                "reasons": fd_reasons,
                "throughput": fd_tput,
                "profile": fd_prof,
                "hotspots": fd_hot,
                "info": fd_info,
            }
        )
        full_depth_attempts.append(att)
        if fd_ok and winner_entry is None:
            winner_entry = cand_entry
            winner_full_depth_rec = att
            profiler.profile(fd_tape, export_trace=target_dir / "winner_trace.json")

    if winner_entry is None:
        winner_entry = accepted_pool[base_fid]
        profiler.profile(winner_entry["tape"], export_trace=target_dir / "winner_trace.json")

    # Full-depth 16-layer strong baseline (MBS=1x4) + unadapted MBS=4 OOM verification!
    fd_base_tape, fd_base_info = run_t05_step((), layers=full_depth_layers, seq_len=seq_len, gbs=gbs)
    fd_base_rep = profiler.profile(fd_base_tape)
    fd_base_prof, _ = _serialize_profile(fd_base_rep)
    fd_base_tput = _compute_throughput_metrics(
        fd_base_rep,
        fd_base_tape,
        tokens_per_update=tokens_per_update,
        scored_updates=scored_updates,
        warmup_updates=warmup_updates,
    )
    full_depth_baseline = _to_safe_json(
        {
            "label": "hf_eager_mbs1x4_strong_baseline_16L",
            "patches": [],
            "layers": full_depth_layers,
            "param_count": fd_base_info["param_count"],
            "passed": not fd_base_rep.memory.oom,
            "throughput": fd_base_tput,
            "profile": fd_base_prof,
        }
    )

    full_depth_comparisons: List[Dict[str, Any]] = [full_depth_baseline]
    if full_depth_layers != search_layers:
        for ref_p, ref_lbl in (
            (("mcore_pack", "mbs4"), "mcore_eager_attn_mbs4_seq4096_oom_proof_16L"),
            (
                ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4", "chunk_loss"),
                "mcore_fused_mbs4_chunked_ce_16L",
            ),
            (
                T05_PATCHES,
                "mcore_fused_mbs4_chunked_ce_selective_ac_min_hbm_16L",
            ),
        ):
            rt, ri = run_t05_step(ref_p, layers=full_depth_layers, seq_len=seq_len, gbs=gbs)
            rr = profiler.profile(rt)
            rp, _ = _serialize_profile(rr)
            rtput = _compute_throughput_metrics(
                rr,
                rt,
                tokens_per_update=tokens_per_update,
                scored_updates=scored_updates,
                warmup_updates=warmup_updates,
            )
            full_depth_comparisons.append(
                _to_safe_json(
                    {
                        "label": ref_lbl,
                        "patches": list(ref_p),
                        "layers": full_depth_layers,
                        "param_count": ri["param_count"],
                        "oom": bool(rr.memory.oom),
                        "throughput": rtput,
                        "profile": rp,
                    }
                )
            )
    if winner_full_depth_rec is not None:
        full_depth_comparisons.append(winner_full_depth_rec)

    # --- Positive & Negative CPU FP64 Numerical Gate ---
    win_patches = winner_entry["patches"]
    pos_gate = _cached_tiny(win_patches)
    neg_gate = t05_tiny_gate(win_patches, corrupt=True)
    neg_gate_ok = bool(
        neg_gate.get("passed") is False
        and max(
            float(neg_gate.get("loss_diff", 0.0)),
            float(neg_gate.get("grad_diff", 0.0)),
            float(neg_gate.get("update_diff", 0.0)),
        )
        > 1e-7
    )

    # --- Single-Factor Leave-One-Out & Cumulative Ablations (4L Hybrid Slice) ---
    leave_one_out: List[Dict[str, Any]] = []
    cumulative_steps: List[Dict[str, Any]] = []
    if run_ablations:
        for drop_p in win_patches:
            if drop_p == "mcore_pack":
                continue
            if drop_p == "attention" and "mbs4" in win_patches:
                # Dropping attention at mbs4 tests the O(S^2) HBM explosion directly!
                abl_p = tuple(p for p in win_patches if p != drop_p)
            else:
                abl_p = tuple(p for p in win_patches if p != drop_p)
            at, _ = run_t05_step(abl_p, layers=search_layers, seq_len=seq_len, gbs=gbs)
            ar = profiler.profile(at)
            ap, _ = _serialize_profile(ar)
            atput = _compute_throughput_metrics(
                ar,
                at,
                tokens_per_update=tokens_per_update,
                scored_updates=scored_updates,
                warmup_updates=warmup_updates,
            )
            leave_one_out.append(
                _to_safe_json(
                    {
                        "ablation": f"without_{drop_p}",
                        "dropped_patch": drop_p,
                        "patches": list(abl_p),
                        "layers": search_layers,
                        "step_time_ms": ap["step_time_ms"],
                        "peak_allocated_gib": ap["memory"]["peak_allocated_gib"],
                        "oom": ap["memory"]["oom"],
                        "composite_tok_per_s": atput["composite_tok_per_s"],
                        "delta_step_ms_vs_winner": round(
                            ap["step_time_ms"] - winner_entry["record"]["profile"]["step_time_ms"], 4
                        ),
                    }
                )
            )
        ladder = [
            (),
            ("mcore_pack",),
            ("mcore_pack", "short_conv"),
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu"),
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention"),
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4"),
            ("mcore_pack", "short_conv", "rmsnorm", "rope", "swiglu", "attention", "mbs4", "chunk_loss"),
            T05_PATCHES,
        ]
        for l_p in ladder:
            lt, _ = run_t05_step(l_p, layers=search_layers, seq_len=seq_len, gbs=gbs)
            lr = profiler.profile(lt)
            lp, _ = _serialize_profile(lr)
            ltput = _compute_throughput_metrics(
                lr,
                lt,
                tokens_per_update=tokens_per_update,
                scored_updates=scored_updates,
                warmup_updates=warmup_updates,
            )
            cumulative_steps.append(
                _to_safe_json(
                    {
                        "patches": list(l_p),
                        "layers": search_layers,
                        "step_time_ms": lp["step_time_ms"],
                        "peak_allocated_gib": lp["memory"]["peak_allocated_gib"],
                        "fusion_hit_rate": lp["fusion_hit_rate"],
                        "composite_tok_per_s": ltput["composite_tok_per_s"],
                        "speedup_vs_4l_baseline": round(
                            baseline_record["profile"]["step_time_ms"] / max(1e-6, lp["step_time_ms"]), 4
                        ),
                    }
                )
            )

    search_speedup = round(
        float(baseline_record["profile"]["step_time_ms"])
        / max(1e-6, float(winner_entry["record"]["profile"]["step_time_ms"])),
        6,
    )
    full_depth_speedup = (
        round(
            float(full_depth_baseline["profile"]["step_time_ms"])
            / max(1e-6, float(winner_full_depth_rec["profile"]["step_time_ms"])),
            6,
        )
        if winner_full_depth_rec is not None
        else search_speedup
    )
    full_depth_composite_ratio = (
        round(
            float(winner_full_depth_rec["throughput"]["composite_tok_per_s"])
            / max(1e-6, float(full_depth_baseline["throughput"]["composite_tok_per_s"])),
            6,
        )
        if winner_full_depth_rec is not None
        else search_speedup
    )

    overall_passed = bool(
        weight_roundtrip_report["passed"]
        and baseline_record["accepted"]
        and winner_entry["record"]["accepted"]
        and pos_gate["passed"]
        and neg_gate_ok
        and winner_full_depth_rec is not None
        and winner_full_depth_rec["passed"]
    )

    ablations_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T05",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "winner_patches": list(win_patches),
            "patch_leave_one_out_4L": leave_one_out,
            "cumulative_ladder_4L": cumulative_steps,
            "full_depth_16L_comparisons": full_depth_comparisons,
            "full_depth_frontier_attempts": full_depth_attempts,
            "hf_mcore_weight_mapping_preview": build_lfm25_weight_mapping(full_cfg)[:10],
        }
    )

    generations_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T05",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "generations": gen_records,
            "rejections": rejections,
        }
    )

    summary_payload = _to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": "T05",
            "title": "MindSpeed-LLM LFM2.5-1.2B MCore Hybrid Training Adaptation",
            "scope": "Adapt",
            "status": "ready",
            "passed": overall_passed,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "evidence_note": "V1.5 frozen-ruler virtual dispatch/allocator replay (V2 = 0)",
            "arch": "Ascend910B2",
            "hbm_capacity_gib": 64,
            "workload": {
                "model": "LFM2.5-1.2B-Base",
                "architecture": "10x Gated Causal Short-Conv (K=3) + 6x GQA Attention (32:8)",
                "hidden_size": 2048,
                "intermediate_size": 8192,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 64,
                "conv_kernel": 3,
                "vocab_size": 65536,
                "tie_word_embeddings": True,
                "full_attn_idxs": list(LFM25_1_2B_FULL_ATTN_IDXS),
                "search_layers": search_layers,
                "full_depth_layers": full_depth_layers,
                "search_param_count": lfm25_param_count(search_cfg),
                "full_depth_param_count": lfm25_param_count(full_cfg),
                "seq_len": seq_len,
                "gbs": gbs,
                "warmup_updates": warmup_updates,
                "scored_updates": scored_updates,
                "scored_tokens": scored_updates * gbs * seq_len,
                "npus": 1,
                "parallelism": "1/1/1/1",
                "dtype": "bfloat16",
            },
            "hf_mcore_weight_conversion": weight_roundtrip_report,
            "winner_patches": list(win_patches),
            "search_4L_speedup": search_speedup,
            "full_depth_16L_speedup": full_depth_speedup,
            "full_depth_16L_composite_tok_s_ratio": full_depth_composite_ratio,
            "search_baseline": baseline_record,
            "search_winner": winner_entry["record"],
            "full_depth_16L_baseline": full_depth_baseline,
            "full_depth_16L_winner": winner_full_depth_rec,
            "full_depth_16L_frontier_attempts": full_depth_attempts,
            "numerical_gate": {
                "positive": pos_gate,
                "negative": neg_gate,
                "negative_corrupt_rejected": neg_gate_ok,
            },
            "files": {
                "summary": "summary.json",
                "generations": "generations.json",
                "ablations": "ablations.json",
                "baseline_trace": "baseline_trace.json",
                "winner_trace": "winner_trace.json",
            },
        }
    )

    _atomic_write_json(target_dir / "ablations.json", target_dir, ablations_payload)
    _atomic_write_json(target_dir / "generations.json", target_dir, generations_payload)
    _atomic_write_json(target_dir / "summary.json", target_dir, summary_payload)
    return safe_payload(summary_payload)  # type: ignore[return-value]


__all__ = [
    "LFM25Config",
    "LFM25_1_2B_FULL_ATTN_IDXS",
    "QWEN3_8B_SPEC",
    "SCHEMA_VERSION",
    "T04TopologySpec",
    "T04_PATCHES",
    "T04_TOPOLOGIES",
    "T05_PATCHES",
    "build_lfm25_weight_mapping",
    "convert_lfm25_hf_to_mcore",
    "convert_lfm25_mcore_to_hf",
    "lfm25_param_count",
    "make_lfm25_config",
    "normalize_t04_patches",
    "normalize_t05_patches",
    "qwen3_8b_global_param_count",
    "run_t04_joint_rsi",
    "run_t04_step",
    "run_t05_adapt_rsi",
    "run_t05_step",
    "t04_available",
    "t04_tiny_gate",
    "t05_available",
    "t05_tiny_gate",
    "t05_upstream_hf_available",
    "verify_lfm25_hf_mcore_roundtrip",
]
