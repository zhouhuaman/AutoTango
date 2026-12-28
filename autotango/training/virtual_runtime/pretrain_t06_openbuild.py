"""AscendInfraBench T06 OpenBuild: 2-NPU Qwen3-4B Distributed Training System & V1.5 RSI Engine.

Builds a standalone 2-NPU distributed Qwen3-4B (hidden=2560, intermediate=9728, heads=32,
kv_heads=8, head_dim=128, vocab=151936, 36 layers = 4,022,468,096 params) BF16 + FP32
master-weight AdamW training stack on base PyTorch / ``torch_npu`` without external
framework dependencies (Zero-Upstream-Copy, compatible with Python 3.9 and Python 3.12).

Drives multi-generation profiling-guided RSI evolution across both official T06 profiles:
  1. ``long_seq``:     ``seq_len=2048, gbs=16`` (32,768 tok/step, 30 steps + fresh step 31)
  2. ``update_heavy``: ``seq_len=512,  gbs=64`` (32,768 tok/step, 30 steps + fresh step 31)

Enforces strict correctness and systems gates:
  - 36-layer full-depth 64 GiB HBM zero-OOM, zero-implicit-sync, zero-silent-fallback vetoes;
  - Real 2-rank CPU FP64 numerical equivalence gate (Gen 0 baseline vs Gen 4 winner + negative
    corruption rejection);
  - Real Step 1..30 distributed checkpoint save -> brand-new model/optimizer/RNG rebuild ->
    independent Step 31 resume verification (``fresh_step_31=True``, asserting bitwise
    ``resume_loss_diff == 0.0`` and ``resume_param_diff == 0.0``, plus negative rejection when
    optimizer state or FP32 master shards are omitted).

Evidence isolation: strictly ``level="V1.5"``, ``verified_npu=False``, ``V2=0``.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from autotango import REPO_ROOT, ensure_safe_write_path, sanitize_text
from autotango.training.storage import safe_payload

from .contracts import (
    EventTape,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualProfileReport,
)
from .op_lut import HardwareOpLUT
from .virtual_profiler import VirtualAscendProfiler

SCHEMA_VERSION = "autotango.pretrain_t06_openbuild.v4_4"
TASK_CODE = "T06"

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_TMP_ABS_PATH_RE = re.compile(r"/(?:tmp|opt|etc|mnt|Volumes)/[^\s`'\"<>)\]]+")
_WIN_ABS_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s`'\"<>)\]]+")
_SECRET_WORD_RE = re.compile(
    r"(?i)(?:bearer\s+\S+|private\s+key|ssh-(?:rsa|ed25519)|"
    r"(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|authorization)\s*[:=]?)"
)


def _clean_str(text: str) -> str:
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
    return sanitize_text(s)


def to_safe_json(value: Any) -> Any:
    """Normalize arbitrary records into ``safe_payload``-compliant JSON primitives."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite float in T06 payload: {value!r}")
        return fval
    if isinstance(value, str):
        return _clean_str(value)
    if isinstance(value, Path):
        return _clean_str(value.name)
    if isinstance(value, Mapping):
        return {_clean_str(str(k)): to_safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [to_safe_json(item) for item in seq]
    if hasattr(value, "__dataclass_fields__"):
        return to_safe_json(asdict(value))
    return _clean_str(str(value))


def atomic_write_json(target: Path, allowed_root: Path, payload: Any) -> Path:
    """Validate via ``safe_payload`` and atomically write formatted UTF-8 JSON."""
    checked = ensure_safe_write_path(target, allowed_root)
    if checked.exists() and checked.is_symlink():
        raise PermissionError("refusing to overwrite symlink JSON target")
    checked.parent.mkdir(parents=True, exist_ok=True)
    if checked.parent.is_symlink():
        raise PermissionError("refusing to write inside symlink parent directory")
    clean_obj = safe_payload(to_safe_json(payload))
    encoded = (json.dumps(clean_obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=checked.parent, delete=False) as tmp_f:
        try:
            tmp_f.write(encoded)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
            os.replace(tmp_f.name, checked)
        finally:
            Path(tmp_f.name).unlink(missing_ok=True)
    return checked


@dataclass(frozen=True)
class Qwen3OpenBuildConfig:
    """Canonical Qwen3-4B-Base architecture geometry (with micro-slice override support)."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    num_layers: int = 36
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tied_embeddings: bool = True

    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def gqa_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    def expected_param_count(self) -> int:
        embed = self.vocab_size * self.hidden_size
        out_head = 0 if self.tied_embeddings else embed
        per_layer = (
            self.hidden_size  # input_layernorm
            + self.hidden_size * self.q_dim  # q_proj
            + 2 * self.hidden_size * self.kv_dim  # k_proj + v_proj
            + 2 * self.head_dim  # q_norm + k_norm
            + self.q_dim * self.hidden_size  # o_proj
            + self.hidden_size  # post_attention_layernorm
            + 2 * self.hidden_size * self.intermediate_size  # gate_proj + up_proj
            + self.intermediate_size * self.hidden_size  # down_proj
        )
        final_norm = self.hidden_size
        return embed + out_head + self.num_layers * per_layer + final_norm


def qwen3_4b_param_count(layers: int = 36) -> int:
    """Return exact tied-embedding Qwen3-4B parameter count (4,022,468,096 at 36 layers)."""
    return Qwen3OpenBuildConfig(num_layers=int(layers)).expected_param_count()


@dataclass(frozen=True)
class WorkloadProfile:
    """Official T06 2-NPU distributed training workload specification."""

    name: str
    seq_len: int
    gbs: int
    world_size: int = 2
    scored_steps: int = 30
    resume_step: int = 31

    @property
    def step_tokens(self) -> int:
        return self.seq_len * self.gbs

    @property
    def local_samples_per_step(self) -> int:
        if self.gbs % self.world_size != 0:
            raise ValueError("gbs must be divisible by world_size")
        return self.gbs // self.world_size


OFFICIAL_PROFILES: Tuple[WorkloadProfile, ...] = (
    WorkloadProfile(name="long_seq", seq_len=2048, gbs=16, world_size=2, scored_steps=30, resume_step=31),
    WorkloadProfile(name="update_heavy", seq_len=512, gbs=64, world_size=2, scored_steps=30, resume_step=31),
)
PROFILE_MAP: Dict[str, WorkloadProfile] = {p.name: p for p in OFFICIAL_PROFILES}


@dataclass(frozen=True)
class OpenBuildRecipe:
    """Candidate system architecture recipe in the T06 OpenBuild evolutionary space."""

    recipe_id: str
    generation: int
    description: str
    sync_mode: str = "per_microbatch_allreduce"
    # Valid sync_mode:
    #   "per_microbatch_allreduce" : Gen 0 naive DDP without no_sync(), sync AllReduce per microbatch
    #   "step_allreduce"           : no_sync() across microbatches, sync AllReduce at step end
    #   "per_param_async_zero2"    : Strong baseline: no_sync() + per-param async RS + sharded AdamW + async AG
    #   "bucketed_async_zero2"     : Coalesced contiguous buckets + async RS + foreach FP32 AdamW + in-place async AG
    fused_projections: bool = False
    fused_ascend_ops: bool = False
    mbs_long_seq: int = 1
    mbs_update_heavy: int = 1
    loss_mode: str = "full_ce"  # "full_ce" | "ckpt_chunk_ce" | "streaming_chunk_ce"
    ce_chunks: int = 8
    recompute_layers: int = 0  # number of transformer blocks wrapped in activation checkpointing
    num_buckets: int = 6
    inject_oom: bool = False
    inject_sync: bool = False
    inject_fallback: bool = False

    def mbs_for(self, profile_name: str) -> int:
        if profile_name == "long_seq":
            return self.mbs_long_seq
        if profile_name == "update_heavy":
            return self.mbs_update_heavy
        raise KeyError(f"unknown profile {profile_name!r}")


def equal_weight_geomean(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"geomean requires positive values, got ({a}, {b})")
    return math.sqrt(float(a) * float(b))


# ---------------------------------------------------------------------------
# Pure PyTorch / torch_npu Kernels & Streaming Fused Linear Cross-Entropy
# ---------------------------------------------------------------------------


def _build_streaming_ce_autograd(torch_mod: Any):
    """Build zero-recompute chunked linear cross-entropy autograd Function."""
    F = torch_mod.nn.functional

    class _StreamingLinearCrossEntropyFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x_2d: Any, weight: Any, targets_1d: Any, chunks: int, scale_denom: float) -> Any:
            eff_chunks = max(1, min(int(chunks), int(x_2d.shape[0])))
            grad_x = torch_mod.empty_like(x_2d)
            grad_w = torch_mod.zeros_like(weight)
            work_dtype = torch_mod.float64 if x_2d.dtype == torch_mod.float64 else torch_mod.float32
            loss_acc = x_2d.new_zeros((), dtype=work_dtype)
            inv_scale = 1.0 / float(scale_denom)

            for xc, yc, gxc in zip(
                x_2d.chunk(eff_chunks),
                targets_1d.chunk(eff_chunks),
                grad_x.chunk(eff_chunks),
            ):
                logits = F.linear(xc, weight).to(work_dtype)
                log_p = F.log_softmax(logits, dim=-1)
                loss_acc = loss_acc + F.nll_loss(log_p, yc, reduction="sum", ignore_index=-100)
                probs = log_p.exp_()
                valid = yc.ne(-100)
                safe_y = yc.clamp_min(0).unsqueeze(-1)
                neg_one_src = (-valid.to(work_dtype)).unsqueeze(-1)
                probs.scatter_add_(1, safe_y, neg_one_src)
                probs.mul_(valid.to(work_dtype).unsqueeze(-1) * inv_scale)
                dlogits = probs.to(x_2d.dtype)
                torch_mod.matmul(dlogits, weight, out=gxc)
                grad_w.addmm_(dlogits.t(), xc)
                del logits, log_p, probs, dlogits, valid, safe_y, neg_one_src

            ctx.save_for_backward(grad_x, grad_w)
            return (loss_acc * inv_scale).to(work_dtype)

        @staticmethod
        def backward(ctx, grad_out: Any):
            gx, gw = ctx.saved_tensors
            g = grad_out.to(gx.dtype)
            return gx * g, gw * g, None, None, None

    return _StreamingLinearCrossEntropyFn


def _eager_rms_norm(torch_mod: Any, x: Any, weight: Any, eps: float) -> Any:
    work_dt = torch_mod.float64 if x.dtype == torch_mod.float64 else torch_mod.float32
    xf = x.to(work_dt)
    normed = xf * torch_mod.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight


def _eager_rope(torch_mod: Any, x: Any, cos: Any, sin: Any) -> Any:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return x * cos + torch_mod.cat((-x2, x1), dim=-1) * sin


def _build_rope_cache(torch_mod: Any, seq_len: int, head_dim: int, theta: float, dtype: Any) -> Tuple[Any, Any]:
    work_dt = torch_mod.float64 if dtype == torch_mod.float64 else torch_mod.float32
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch_mod.arange(0, half, dtype=work_dt) / float(head_dim)))
    pos = torch_mod.arange(seq_len, dtype=work_dt)
    angles = torch_mod.outer(pos, inv_freq)
    full = torch_mod.cat((angles, angles), dim=-1)
    cos = full.cos().to(dtype).view(1, seq_len, 1, head_dim)
    sin = full.sin().to(dtype).view(1, seq_len, 1, head_dim)
    return cos, sin


def _partition_specs_by_size(
    specs: Sequence[Tuple[str, Tuple[int, ...]]],
    num_buckets: int,
) -> List[List[Tuple[str, Tuple[int, ...]]]]:
    """Partition parameter specs in forward order into size-balanced contiguous buckets."""
    eff_nb = max(1, min(int(num_buckets), len(specs)))
    total_elems = sum(math.prod(sh) for _, sh in specs)
    target = max(1, total_elems // eff_nb)
    buckets: List[List[Tuple[str, Tuple[int, ...]]]] = [[]]
    cur_elems = 0
    for idx, item in enumerate(specs):
        rem_specs = len(specs) - idx
        rem_buckets = eff_nb - len(buckets)
        item_elems = math.prod(item[1])
        if (
            buckets[-1]
            and len(buckets) < eff_nb
            and (cur_elems + item_elems // 2 >= target or rem_specs <= rem_buckets)
        ):
            buckets.append([])
            cur_elems = 0
        buckets[-1].append(item)
        cur_elems += item_elems
    return [b for b in buckets if b]


# ---------------------------------------------------------------------------
# V1.5 Virtual Runtime Execution & Profiling for Any OpenBuildRecipe
# ---------------------------------------------------------------------------


def _build_parameter_specs(cfg: Qwen3OpenBuildConfig, fused_projections: bool) -> List[Tuple[str, Tuple[int, ...]]]:
    specs: List[Tuple[str, Tuple[int, ...]]] = [("embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size))]
    for idx in range(cfg.num_layers):
        p = f"layers.{idx}"
        specs.append((f"{p}.input_layernorm.weight", (cfg.hidden_size,)))
        if fused_projections:
            specs.append((f"{p}.self_attn.qkv_proj.weight", (cfg.q_dim + 2 * cfg.kv_dim, cfg.hidden_size)))
        else:
            specs.append((f"{p}.self_attn.q_proj.weight", (cfg.q_dim, cfg.hidden_size)))
            specs.append((f"{p}.self_attn.k_proj.weight", (cfg.kv_dim, cfg.hidden_size)))
            specs.append((f"{p}.self_attn.v_proj.weight", (cfg.kv_dim, cfg.hidden_size)))
        specs.append((f"{p}.self_attn.q_norm.weight", (cfg.head_dim,)))
        specs.append((f"{p}.self_attn.k_norm.weight", (cfg.head_dim,)))
        specs.append((f"{p}.self_attn.o_proj.weight", (cfg.hidden_size, cfg.q_dim)))
        specs.append((f"{p}.post_attention_layernorm.weight", (cfg.hidden_size,)))
        if fused_projections:
            specs.append((f"{p}.mlp.gate_up_proj.weight", (2 * cfg.intermediate_size, cfg.hidden_size)))
        else:
            specs.append((f"{p}.mlp.gate_proj.weight", (cfg.intermediate_size, cfg.hidden_size)))
            specs.append((f"{p}.mlp.up_proj.weight", (cfg.intermediate_size, cfg.hidden_size)))
        specs.append((f"{p}.mlp.down_proj.weight", (cfg.hidden_size, cfg.intermediate_size)))
    specs.append(("norm.weight", (cfg.hidden_size,)))
    if not cfg.tied_embeddings:
        specs.append(("lm_head.weight", (cfg.vocab_size, cfg.hidden_size)))
    return specs


def run_virtual_openbuild_profile(
    recipe: OpenBuildRecipe,
    profile: WorkloadProfile,
    *,
    layers: int = 36,
    steps: int = 1,
    arch: str = "Ascend910B2",
    capacity_bytes: int = 64 << 30,
    export_trace: Optional[Path] = None,
) -> Tuple[EventTape, VirtualProfileReport, Dict[str, Any]]:
    """Execute ``recipe`` on ``profile`` inside the frozen V1.5 virtual runtime sandbox."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim

    if steps < 1:
        raise ValueError("steps must be >= 1")
    dp = int(profile.world_size)
    mbs = int(recipe.mbs_for(profile.name))
    local_samples = profile.local_samples_per_step
    if mbs < 1 or local_samples % mbs != 0:
        raise ValueError(
            f"mbs={mbs} must divide local_samples={local_samples} for profile={profile.name}"
        )
    accum = local_samples // mbs
    seq = int(profile.seq_len)
    cfg = Qwen3OpenBuildConfig(num_layers=int(layers))
    expected_params = cfg.expected_param_count()
    streaming_ce_cls = _build_streaming_ce_autograd(torch)

    t_wall0 = time.perf_counter()
    tape = EventTape()

    with (
        VirtualNPUShim(tape),
        FakeHCCLContext(tape, world_size=dp, arch=arch) as hccl_ctx,
        VirtualDispatchMode(tape),
    ):
        import torch.distributed as dist
        import torch_npu

        specs = _build_parameter_specs(cfg, recipe.fused_projections)
        param_map: Dict[str, nn.Parameter] = {}
        ordered_params: List[nn.Parameter] = []

        use_bucket_zero2 = recipe.sync_mode == "bucketed_async_zero2"
        use_per_param_zero2 = recipe.sync_mode == "per_param_async_zero2"

        bucket_param_buffers: List[Any] = []
        bucket_params: List[List[nn.Parameter]] = []
        bucket_aligned_numels: List[int] = []
        bucket_masters: List[nn.Parameter] = []
        bucket_optimizers: List[Any] = []
        layer_first_bucket: Dict[int, int] = {}

        per_param_shards: List[Tuple[nn.Parameter, nn.Parameter, Any]] = []
        unsharded_m_states: List[Any] = []
        unsharded_v_states: List[Any] = []

        if use_bucket_zero2:
            partitioned = _partition_specs_by_size(specs, recipe.num_buckets)
            for bi, sp_group in enumerate(partitioned):
                raw_n = sum(math.prod(sh) for _, sh in sp_group)
                aligned_n = ((raw_n + dp - 1) // dp) * dp
                bucket_aligned_numels.append(aligned_n)
                pbuf = torch.empty(aligned_n, dtype=torch.bfloat16)
                bucket_param_buffers.append(pbuf)
                off = 0
                bps: List[nn.Parameter] = []
                for pname, pshape in sp_group:
                    cnt = math.prod(pshape)
                    param = nn.Parameter(pbuf[off : off + cnt].view(pshape))
                    param_map[pname] = param
                    ordered_params.append(param)
                    bps.append(param)
                    off += cnt
                    if pname.startswith("layers."):
                        l_idx = int(pname.split(".")[1])
                        layer_first_bucket.setdefault(l_idx, bi)
                bucket_params.append(bps)
                m_shard = nn.Parameter(torch.empty(aligned_n // dp, dtype=torch.float32))
                opt_b = torch.optim.AdamW([m_shard], lr=1e-4, weight_decay=0.01, foreach=True)
                bucket_masters.append(m_shard)
                bucket_optimizers.append(opt_b)

            # Materialize persistent FP32 exp_avg & exp_avg_sq in setup under optimizer scope.
            with tape.scope("optimizer"):
                for m_shard, opt_b in zip(bucket_masters, bucket_optimizers):
                    m_shard.grad = torch.zeros_like(m_shard)
                    opt_b.step()
                    opt_b.zero_grad(set_to_none=True)
            ag_stream = torch.npu.Stream()
            rs_stream = torch.npu.Stream()
        else:
            for pname, pshape in specs:
                param = nn.Parameter(torch.empty(pshape, dtype=torch.bfloat16))
                param_map[pname] = param
                ordered_params.append(param)

            if use_per_param_zero2:
                with tape.scope("optimizer"):
                    for param in ordered_params:
                        if param.numel() % dp != 0:
                            raise ValueError("parameter numel must be divisible by world_size=2")
                        sh = nn.Parameter(torch.empty(param.numel() // dp, dtype=torch.float32))
                        sh.grad = torch.zeros_like(sh)
                        opt_p = torch.optim.AdamW([sh], lr=1e-4, weight_decay=0.01, foreach=False)
                        opt_p.step()
                        opt_p.zero_grad(set_to_none=True)
                        per_param_shards.append((param, sh, opt_p))
            else:
                for param in ordered_params:
                    unsharded_m_states.append(torch.zeros_like(param, dtype=torch.float32))
                    unsharded_v_states.append(torch.zeros_like(param, dtype=torch.float32))

        actual_params = sum(p.numel() for p in ordered_params)
        cos_cache = torch.ones((1, seq, 1, cfg.head_dim), dtype=torch.bfloat16)
        sin_cache = torch.zeros((1, seq, 1, cfg.head_dim), dtype=torch.bfloat16)
        causal_mask = (
            torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
            if recipe.fused_ascend_ops
            else None
        )
        scale = cfg.head_dim ** -0.5

        emb_w = param_map["embed_tokens.weight"]
        final_norm_w = param_map["norm.weight"]
        lm_head_w = emb_w if cfg.tied_embeddings else param_map["lm_head.weight"]

        ag_pending: Dict[int, Tuple[Any, Any]] = {}
        oom_guard_buf: Optional[Any] = None

        for step_idx in range(1, steps + 1):
            tape.step = step_idx
            if recipe.inject_oom and step_idx == 1:
                oom_guard_buf = torch.empty((18 << 30,), dtype=torch.uint8)

            rs_pending: Dict[int, Tuple[Any, Any, Any]] = {}
            sp_rs_pending: List[Tuple[nn.Parameter, nn.Parameter, Any, Any, Any]] = []

            for mb_idx in range(accum):
                with tape.scope("forward"):
                    if mb_idx == 0 and 0 in ag_pending:
                        w0, sb0 = ag_pending.pop(0)
                        w0.wait()
                        del sb0

                    input_ids = torch.zeros((mbs, seq), dtype=torch.long)
                    targets = torch.zeros((mbs, seq), dtype=torch.long)
                    x = F.embedding(input_ids, emb_w)

                    for l_idx in range(cfg.num_layers):
                        if mb_idx == 0 and use_bucket_zero2:
                            req_bi = layer_first_bucket.get(l_idx)
                            if req_bi is not None and req_bi in ag_pending:
                                wb, sbb = ag_pending.pop(req_bi)
                                wb.wait()
                                del sbb

                        p_pref = f"layers.{l_idx}"
                        in_norm_w = param_map[f"{p_pref}.input_layernorm.weight"]
                        q_norm_w = param_map[f"{p_pref}.self_attn.q_norm.weight"]
                        k_norm_w = param_map[f"{p_pref}.self_attn.k_norm.weight"]
                        o_proj_w = param_map[f"{p_pref}.self_attn.o_proj.weight"]
                        post_norm_w = param_map[f"{p_pref}.post_attention_layernorm.weight"]
                        down_proj_w = param_map[f"{p_pref}.mlp.down_proj.weight"]

                        if recipe.fused_projections:
                            qkv_w = param_map[f"{p_pref}.self_attn.qkv_proj.weight"]
                            gu_w = param_map[f"{p_pref}.mlp.gate_up_proj.weight"]
                            sep_weights = None
                        else:
                            qkv_w = None
                            gu_w = None
                            sep_weights = (
                                param_map[f"{p_pref}.self_attn.q_proj.weight"],
                                param_map[f"{p_pref}.self_attn.k_proj.weight"],
                                param_map[f"{p_pref}.self_attn.v_proj.weight"],
                                param_map[f"{p_pref}.mlp.gate_proj.weight"],
                                param_map[f"{p_pref}.mlp.up_proj.weight"],
                            )

                        def _run_block(
                            inp: Any,
                            in_nw=in_norm_w,
                            qnw=q_norm_w,
                            knw=k_norm_w,
                            ow=o_proj_w,
                            pnw=post_norm_w,
                            dw=down_proj_w,
                            qkvw=qkv_w,
                            guw=gu_w,
                            sepw=sep_weights,
                            li=l_idx,
                        ) -> Any:
                            if recipe.fused_ascend_ops:
                                h = torch_npu.npu_rms_norm(inp, in_nw, cfg.rms_norm_eps)[0]
                            else:
                                h = _eager_rms_norm(torch, inp, in_nw, cfg.rms_norm_eps)

                            if recipe.fused_projections:
                                q_lin, k_lin, v_lin = F.linear(h, qkvw).split(
                                    (cfg.q_dim, cfg.kv_dim, cfg.kv_dim), dim=-1
                                )
                            else:
                                wq, wk, wv, _, _ = sepw
                                q_lin = F.linear(h, wq)
                                k_lin = F.linear(h, wk)
                                v_lin = F.linear(h, wv)

                            q = q_lin.view(mbs, seq, cfg.num_heads, cfg.head_dim)
                            k = k_lin.view(mbs, seq, cfg.num_kv_heads, cfg.head_dim)
                            v = v_lin.view(mbs, seq, cfg.num_kv_heads, cfg.head_dim)

                            if recipe.fused_ascend_ops:
                                q = torch_npu.npu_rms_norm(q, qnw, cfg.rms_norm_eps)[0]
                                k = torch_npu.npu_rms_norm(k, knw, cfg.rms_norm_eps)[0]
                                q = torch_npu.npu_rotary_mul(q, cos_cache, sin_cache)
                                k = torch_npu.npu_rotary_mul(k, cos_cache, sin_cache)
                                if recipe.inject_fallback and mb_idx == 0 and li == 0:
                                    _ = torch_npu.npu_fusion_attention(
                                        q, k, v, cfg.num_heads, "INVALID_LAYOUT", scale=scale
                                    )
                                attn_out = torch_npu.npu_fusion_attention(
                                    q,
                                    k,
                                    v,
                                    cfg.num_heads,
                                    "BSND",
                                    atten_mask=causal_mask,
                                    scale=scale,
                                    sparse_mode=2,
                                )[0].reshape(mbs, seq, cfg.q_dim)
                            else:
                                q = _eager_rms_norm(torch, q, qnw, cfg.rms_norm_eps)
                                k = _eager_rms_norm(torch, k, knw, cfg.rms_norm_eps)
                                q = _eager_rope(torch, q, cos_cache, sin_cache)
                                k = _eager_rope(torch, k, cos_cache, sin_cache)
                                qt = q.transpose(1, 2).contiguous()
                                kt = k.transpose(1, 2).repeat_interleave(cfg.gqa_groups, dim=1).contiguous()
                                vt = v.transpose(1, 2).repeat_interleave(cfg.gqa_groups, dim=1).contiguous()
                                attn_out = (
                                    F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
                                    .transpose(1, 2)
                                    .contiguous()
                                    .view(mbs, seq, cfg.q_dim)
                                )

                            res1 = inp + F.linear(attn_out, ow)
                            if recipe.fused_ascend_ops:
                                h2 = torch_npu.npu_rms_norm(res1, pnw, cfg.rms_norm_eps)[0]
                            else:
                                h2 = _eager_rms_norm(torch, res1, pnw, cfg.rms_norm_eps)

                            if recipe.fused_projections:
                                gu = F.linear(h2, guw)
                                if recipe.fused_ascend_ops:
                                    act = torch_npu.npu_swiglu(gu, dim=-1)
                                else:
                                    g_part, u_part = gu.chunk(2, dim=-1)
                                    act = F.silu(g_part) * u_part
                            else:
                                _, _, _, wg, wu = sepw
                                if recipe.fused_ascend_ops:
                                    gu = torch.cat((F.linear(h2, wg), F.linear(h2, wu)), dim=-1)
                                    act = torch_npu.npu_swiglu(gu, dim=-1)
                                else:
                                    act = F.silu(F.linear(h2, wg)) * F.linear(h2, wu)

                            return res1 + F.linear(act, dw)

                        if l_idx < recipe.recompute_layers:
                            x = checkpoint(_run_block, x, use_reentrant=False)
                        else:
                            x = _run_block(x)

                        if recipe.inject_sync and mb_idx == 0 and l_idx == 0:
                            _ = x.reshape(-1)[0].item()

                    if mb_idx == 0 and ag_pending:
                        for rem_bi in list(ag_pending.keys()):
                            wb, sbb = ag_pending.pop(rem_bi)
                            wb.wait()
                            del sbb

                    if recipe.fused_ascend_ops:
                        x = torch_npu.npu_rms_norm(x, final_norm_w, cfg.rms_norm_eps)[0]
                    else:
                        x = _eager_rms_norm(torch, x, final_norm_w, cfg.rms_norm_eps)

                    total_step_local_tokens = float(mbs * seq * accum)
                    if recipe.loss_mode == "streaming_chunk_ce":
                        loss = streaming_ce_cls.apply(
                            x.reshape(-1, cfg.hidden_size),
                            lm_head_w,
                            targets.reshape(-1),
                            recipe.ce_chunks,
                            total_step_local_tokens,
                        )
                    elif recipe.loss_mode == "ckpt_chunk_ce":
                        flat_x = x.reshape(-1, cfg.hidden_size)
                        flat_y = targets.reshape(-1)
                        eff_c = max(1, min(int(recipe.ce_chunks), int(flat_x.shape[0])))

                        def _ce_chunk(hx: Any, hy: Any) -> Any:
                            return F.cross_entropy(
                                F.linear(hx, lm_head_w).float(),
                                hy,
                                reduction="sum",
                                ignore_index=-100,
                            )

                        loss = (
                            sum(
                                checkpoint(
                                    _ce_chunk,
                                    hx,
                                    hy,
                                    use_reentrant=False,
                                    preserve_rng_state=False,
                                )
                                for hx, hy in zip(flat_x.chunk(eff_c), flat_y.chunk(eff_c))
                            )
                            / total_step_local_tokens
                        )
                    else:
                        logits = F.linear(x, lm_head_w).float()
                        loss = F.cross_entropy(
                            logits.view(-1, cfg.vocab_size),
                            targets.view(-1),
                            ignore_index=-100,
                        ) / float(accum)
                        del logits
                    del x

                with tape.scope("backward"):
                    handles: List[Any] = []
                    is_last_mb = mb_idx == accum - 1
                    if is_last_mb and use_bucket_zero2:
                        b_ready = [0] * len(bucket_params)
                        for bi, bps in enumerate(bucket_params):
                            for param in bps:
                                def _make_bucket_hook(
                                    b_idx: int = bi,
                                    b_list: List[nn.Parameter] = bps,
                                    n_aligned: int = bucket_aligned_numels[bi],
                                ):
                                    def _on_grad(_p: Any) -> None:
                                        b_ready[b_idx] += 1
                                        if b_ready[b_idx] == len(b_list):
                                            flat_g = torch.empty(n_aligned, dtype=torch.bfloat16)
                                            dst_g = torch.empty(n_aligned // dp, dtype=torch.bfloat16)
                                            for bp in b_list:
                                                bp.grad = None
                                            ev = torch.npu.current_stream().record_event()
                                            with torch.npu.stream(rs_stream):
                                                rs_stream.wait_event(ev)
                                                work = dist.reduce_scatter_tensor(
                                                    dst_g, flat_g, async_op=True
                                                )
                                            rs_pending[b_idx] = (work, dst_g, flat_g)

                                    return _on_grad

                                handles.append(param.register_post_accumulate_grad_hook(_make_bucket_hook()))
                    elif is_last_mb and use_per_param_zero2:
                        for p_ref, sh_ref, opt_ref in per_param_shards:
                            def _make_sp_hook(p_t=p_ref, sh_t=sh_ref, opt_t=opt_ref):
                                def _on_sp_grad(_p: Any) -> None:
                                    g_flat = p_t.grad.view(-1)
                                    dst = torch.empty(g_flat.numel() // dp, dtype=torch.bfloat16)
                                    work = dist.reduce_scatter_tensor(dst, g_flat, async_op=True)
                                    sp_rs_pending.append((p_t, sh_t, opt_t, work, dst))
                                    p_t.grad = None

                                return _on_sp_grad

                            handles.append(p_ref.register_post_accumulate_grad_hook(_make_sp_hook()))

                    loss.backward()
                    del loss
                    for h in handles:
                        h.remove()

                    if recipe.sync_mode == "per_microbatch_allreduce" or (
                        recipe.sync_mode == "step_allreduce" and is_last_mb
                    ):
                        for param in ordered_params:
                            dist.all_reduce(param.grad, async_op=False)
                            param.grad.div_(dp)

            with tape.scope("optimizer"):
                if use_bucket_zero2:
                    for bi in reversed(range(len(bucket_params))):
                        work_rs, dst_g, flat_g = rs_pending.pop(bi)
                        work_rs.wait()
                        del flat_g
                        bucket_masters[bi].grad = dst_g.float().div_(dp)
                        del dst_g
                        bucket_optimizers[bi].step()
                        bucket_optimizers[bi].zero_grad(set_to_none=True)
                        shard_bf16 = bucket_masters[bi].detach().to(torch.bfloat16)
                        ev_upd = torch.npu.current_stream().record_event()
                        with torch.npu.stream(ag_stream):
                            ag_stream.wait_event(ev_upd)
                            work_ag = dist.all_gather_into_tensor(
                                bucket_param_buffers[bi], shard_bf16, async_op=True
                            )
                        ag_pending[bi] = (work_ag, shard_bf16)
                elif use_per_param_zero2:
                    sp_ag_works: List[Tuple[Any, Any]] = []
                    for p_t, sh_t, opt_t, work_rs, dst_g in sp_rs_pending:
                        work_rs.wait()
                        sh_t.grad = dst_g.float().div_(dp)
                        del dst_g
                        opt_t.step()
                        opt_t.zero_grad(set_to_none=True)
                        sh_bf16 = sh_t.detach().to(torch.bfloat16)
                        w_ag = dist.all_gather_into_tensor(
                            p_t.detach().view(-1), sh_bf16, async_op=True
                        )
                        sp_ag_works.append((w_ag, sh_bf16))
                    for w_ag, sh_bf16 in sp_ag_works:
                        w_ag.wait()
                        del sh_bf16
                    sp_ag_works.clear()
                else:
                    bc1 = 1.0 - (0.9 ** step_idx)
                    bc2 = 1.0 - (0.999 ** step_idx)
                    step_sz = 1e-4 / bc1
                    sqrt_bc2 = math.sqrt(bc2)
                    for param, m_buf, v_buf in zip(
                        ordered_params, unsharded_m_states, unsharded_v_states
                    ):
                        g32 = param.grad.float()
                        param.grad = None
                        p32 = param.data.float()
                        m_buf.mul_(0.9).add_(g32, alpha=0.1)
                        v_buf.mul_(0.999).addcmul_(g32, g32, value=0.001)
                        denom = v_buf.sqrt().div_(sqrt_bc2).add_(1e-8)
                        p32.mul_(1.0 - 1e-4 * 0.01).addcdiv_(m_buf, denom, value=-step_sz)
                        param.data.copy_(p32)
                        del g32, p32, denom

        if ag_pending:
            with tape.scope("optimizer"):
                for rem_bi in list(ag_pending.keys()):
                    wb, sbb = ag_pending.pop(rem_bi)
                    wb.wait()
                    del sbb
        if oom_guard_buf is not None:
            del oom_guard_buf

        hccl_issues = hccl_ctx.validate_collectives()

    tape.info.update(
        {
            "task": TASK_CODE,
            "profile": profile.name,
            "recipe_id": recipe.recipe_id,
            "generation": recipe.generation,
            "virtual": True,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "layers": cfg.num_layers,
            "param_count": actual_params,
            "expected_param_count": expected_params,
            "seq_len": seq,
            "gbs": profile.gbs,
            "mbs": mbs,
            "accum": accum,
            "step_tokens": profile.step_tokens,
            "world_size": dp,
            "steps": steps,
            "hccl_issue_count": len(hccl_issues),
        }
    )

    profiler = VirtualAscendProfiler(lut=HardwareOpLUT(arch=arch), capacity_bytes=capacity_bytes)
    report = profiler.profile(tape, export_trace=export_trace)
    tok_per_s = float(profile.step_tokens) / (max(1e-9, report.step_time_ms) / 1000.0)
    wall_s = time.perf_counter() - t_wall0

    summary_metrics = {
        "level": "V1.5",
        "verified_npu": False,
        "V2": 0,
        "profile": profile.name,
        "recipe_id": recipe.recipe_id,
        "layers": cfg.num_layers,
        "param_count": actual_params,
        "expected_param_count": expected_params,
        "seq_len": seq,
        "gbs": profile.gbs,
        "mbs": mbs,
        "accum": accum,
        "step_tokens": profile.step_tokens,
        "steps_profiled": report.steps,
        "step_time_ms": round(report.step_time_ms, 4),
        "steady_tok_per_s": round(tok_per_s, 4),
        "compute_ms": round(report.compute_ms, 4),
        "exposed_comm_ms": round(report.exposed_comm_ms, 4),
        "overlapped_comm_ms": round(report.overlapped_comm_ms, 4),
        "comm_overlap_ratio": round(report.comm_overlap_ratio, 6),
        "host_bound_ms": round(report.host_bound_ms, 4),
        "bubble_ms": round(report.bubble_ms, 4),
        "op_count": report.op_count,
        "comm_count": report.comm_count,
        "fused_hits": report.fused_hits,
        "fusion_hit_rate": round(report.fusion_hit_rate, 6),
        "peak_allocated_bytes": report.memory.peak_allocated_bytes,
        "peak_allocated_gib": round(report.memory.peak_allocated_bytes / float(1 << 30), 4),
        "peak_reserved_bytes": report.memory.peak_reserved_bytes,
        "peak_reserved_gib": round(report.memory.peak_reserved_bytes / float(1 << 30), 4),
        "fragmentation_ratio": round(report.memory.fragmentation_ratio, 6),
        "oom": bool(report.memory.oom),
        "phase_peaks_bytes": dict(report.memory.phase_peaks),
        "hot_ops": [[k, round(v, 4)] for k, v in report.bottlenecks.hot_ops],
        "exposed_segments": [[k, round(v, 4)] for k, v in report.bottlenecks.exposed_segments],
        "implicit_syncs": list(report.bottlenecks.implicit_syncs),
        "silent_fallbacks": list(report.bottlenecks.silent_fallbacks),
        "hccl_issue_count": len(hccl_issues),
        "wall_seconds": round(wall_s, 3),
    }
    return tape, report, to_safe_json(summary_metrics)


def evaluate_veto_reasons(metrics: Mapping[str, Any]) -> List[str]:
    """Check strict V1.5 workload, memory, sync, fallback, and HCCL invariants."""
    reasons: List[str] = []
    if metrics.get("oom"):
        reasons.append(
            f"oom: peak_allocated={metrics.get('peak_allocated_gib')}GiB "
            f"peak_reserved={metrics.get('peak_reserved_gib')}GiB exceeds 64GiB"
        )
    if metrics.get("param_count") != metrics.get("expected_param_count"):
        reasons.append(
            f"workload_mismatch: param_count={metrics.get('param_count')} "
            f"expected={metrics.get('expected_param_count')}"
        )
    if metrics.get("step_tokens") != 32768:
        reasons.append(f"workload_mismatch: step_tokens={metrics.get('step_tokens')} expected=32768")
    if metrics.get("implicit_syncs"):
        reasons.append(f"implicit_sync: {metrics['implicit_syncs'][0]}")
    if metrics.get("silent_fallbacks"):
        reasons.append(f"silent_fallback: {metrics['silent_fallbacks'][0]}")
    if metrics.get("hccl_issue_count", 0) > 0:
        reasons.append(f"hccl_collective_issue: count={metrics.get('hccl_issue_count')}")
    return reasons


# ---------------------------------------------------------------------------
# Executable Real-Tensor Micro Qwen3 Model for FP64 Gate & Step 1..31 Resume
# ---------------------------------------------------------------------------


def _build_real_micro_qwen3(
    torch_mod: Any,
    cfg: Qwen3OpenBuildConfig,
    *,
    fused_projections: bool,
    dtype: Any,
    seed: int,
) -> Tuple[Dict[str, Any], List[Any]]:
    """Build deterministic parameter dictionary for real CPU tensor execution."""
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(int(seed))

    def _rand_w(rows: int, cols: int) -> Any:
        return (torch_mod.randn((rows, cols), generator=gen, dtype=torch_mod.float64) * 0.02).to(dtype)

    def _ones_w(dim: int) -> Any:
        return torch_mod.ones((dim,), dtype=dtype)

    # Always sample canonical unfused weights first so fused & unfused share identical initialization!
    raw: Dict[str, Any] = {"embed_tokens.weight": _rand_w(cfg.vocab_size, cfg.hidden_size)}
    for idx in range(cfg.num_layers):
        p = f"layers.{idx}"
        raw[f"{p}.input_layernorm.weight"] = _ones_w(cfg.hidden_size)
        wq = _rand_w(cfg.q_dim, cfg.hidden_size)
        wk = _rand_w(cfg.kv_dim, cfg.hidden_size)
        wv = _rand_w(cfg.kv_dim, cfg.hidden_size)
        raw[f"{p}.self_attn.q_norm.weight"] = _ones_w(cfg.head_dim)
        raw[f"{p}.self_attn.k_norm.weight"] = _ones_w(cfg.head_dim)
        raw[f"{p}.self_attn.o_proj.weight"] = _rand_w(cfg.hidden_size, cfg.q_dim)
        raw[f"{p}.post_attention_layernorm.weight"] = _ones_w(cfg.hidden_size)
        wg = _rand_w(cfg.intermediate_size, cfg.hidden_size)
        wu = _rand_w(cfg.intermediate_size, cfg.hidden_size)
        raw[f"{p}.mlp.down_proj.weight"] = _rand_w(cfg.hidden_size, cfg.intermediate_size)
        if fused_projections:
            raw[f"{p}.self_attn.qkv_proj.weight"] = torch_mod.cat((wq, wk, wv), dim=0)
            raw[f"{p}.mlp.gate_up_proj.weight"] = torch_mod.cat((wg, wu), dim=0)
        else:
            raw[f"{p}.self_attn.q_proj.weight"] = wq
            raw[f"{p}.self_attn.k_proj.weight"] = wk
            raw[f"{p}.self_attn.v_proj.weight"] = wv
            raw[f"{p}.mlp.gate_proj.weight"] = wg
            raw[f"{p}.mlp.up_proj.weight"] = wu
    raw["norm.weight"] = _ones_w(cfg.hidden_size)

    specs = _build_parameter_specs(cfg, fused_projections)
    param_map: Dict[str, Any] = {}
    ordered: List[Any] = []
    for name, shp in specs:
        t = raw[name].contiguous()
        assert tuple(t.shape) == shp
        p = torch_mod.nn.Parameter(t)
        param_map[name] = p
        ordered.append(p)
    return param_map, ordered


def _forward_real_micro_qwen3(
    torch_mod: Any,
    cfg: Qwen3OpenBuildConfig,
    param_map: Mapping[str, Any],
    input_ids: Any,
    targets: Any,
    *,
    fused_projections: bool,
    streaming_ce_cls: Optional[Any],
    ce_chunks: int,
    scale_denom: float,
    corrupt: bool = False,
) -> Any:
    """Real forward + loss pass supporting both unfused baseline and fused+streaming-CE winner."""
    F = torch_mod.nn.functional
    bsz, seq = input_ids.shape
    emb_w = param_map["embed_tokens.weight"]
    x = F.embedding(input_ids, emb_w)
    cos, sin = _build_rope_cache(torch_mod, seq, cfg.head_dim, cfg.rope_theta, x.dtype)

    for idx in range(cfg.num_layers):
        p = f"layers.{idx}"
        h = _eager_rms_norm(torch_mod, x, param_map[f"{p}.input_layernorm.weight"], cfg.rms_norm_eps)
        if fused_projections:
            qkv = F.linear(h, param_map[f"{p}.self_attn.qkv_proj.weight"])
            q_lin, k_lin, v_lin = qkv.split((cfg.q_dim, cfg.kv_dim, cfg.kv_dim), dim=-1)
            if corrupt and idx == 0:
                # Intentional corruption: swap K and V slices!
                k_lin, v_lin = v_lin, k_lin
        else:
            q_lin = F.linear(h, param_map[f"{p}.self_attn.q_proj.weight"])
            k_lin = F.linear(h, param_map[f"{p}.self_attn.k_proj.weight"])
            v_lin = F.linear(h, param_map[f"{p}.self_attn.v_proj.weight"])

        q = _eager_rms_norm(
            torch_mod,
            q_lin.view(bsz, seq, cfg.num_heads, cfg.head_dim),
            param_map[f"{p}.self_attn.q_norm.weight"],
            cfg.rms_norm_eps,
        )
        k = _eager_rms_norm(
            torch_mod,
            k_lin.view(bsz, seq, cfg.num_kv_heads, cfg.head_dim),
            param_map[f"{p}.self_attn.k_norm.weight"],
            cfg.rms_norm_eps,
        )
        v = v_lin.view(bsz, seq, cfg.num_kv_heads, cfg.head_dim)
        q = _eager_rope(torch_mod, q, cos, sin)
        k = _eager_rope(torch_mod, k, cos, sin)

        qt = q.transpose(1, 2).contiguous()
        kt = k.transpose(1, 2).repeat_interleave(cfg.gqa_groups, dim=1).contiguous()
        vt = v.transpose(1, 2).repeat_interleave(cfg.gqa_groups, dim=1).contiguous()
        attn_out = (
            F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq, cfg.q_dim)
        )
        x = x + F.linear(attn_out, param_map[f"{p}.self_attn.o_proj.weight"])

        h2 = _eager_rms_norm(
            torch_mod, x, param_map[f"{p}.post_attention_layernorm.weight"], cfg.rms_norm_eps
        )
        if fused_projections:
            g_part, u_part = F.linear(h2, param_map[f"{p}.mlp.gate_up_proj.weight"]).chunk(2, dim=-1)
        else:
            g_part = F.linear(h2, param_map[f"{p}.mlp.gate_proj.weight"])
            u_part = F.linear(h2, param_map[f"{p}.mlp.up_proj.weight"])
        act = F.silu(g_part) * u_part
        x = x + F.linear(act, param_map[f"{p}.mlp.down_proj.weight"])

    x = _eager_rms_norm(torch_mod, x, param_map["norm.weight"], cfg.rms_norm_eps)
    if streaming_ce_cls is not None:
        return streaming_ce_cls.apply(
            x.reshape(-1, cfg.hidden_size),
            emb_w,
            targets.reshape(-1),
            ce_chunks,
            scale_denom,
        )
    work_dt = torch_mod.float64 if x.dtype == torch_mod.float64 else torch_mod.float32
    logits = F.linear(x, emb_w).to(work_dt)
    return F.cross_entropy(
        logits.view(-1, cfg.vocab_size),
        targets.view(-1),
        reduction="sum",
        ignore_index=-100,
    ) / float(scale_denom)


def _extract_canonical_unfused_tensors(
    torch_mod: Any,
    cfg: Qwen3OpenBuildConfig,
    param_map: Mapping[str, Any],
    fused_projections: bool,
) -> Dict[str, Any]:
    """Project fused or unfused parameter dict back to canonical unfused tensor map for diffing."""
    out: Dict[str, Any] = {"embed_tokens.weight": param_map["embed_tokens.weight"].detach().clone()}
    for idx in range(cfg.num_layers):
        p = f"layers.{idx}"
        out[f"{p}.input_layernorm.weight"] = param_map[f"{p}.input_layernorm.weight"].detach().clone()
        if fused_projections:
            wq, wk, wv = param_map[f"{p}.self_attn.qkv_proj.weight"].detach().split(
                (cfg.q_dim, cfg.kv_dim, cfg.kv_dim), dim=0
            )
            wg, wu = param_map[f"{p}.mlp.gate_up_proj.weight"].detach().chunk(2, dim=0)
            out[f"{p}.self_attn.q_proj.weight"] = wq.clone()
            out[f"{p}.self_attn.k_proj.weight"] = wk.clone()
            out[f"{p}.self_attn.v_proj.weight"] = wv.clone()
            out[f"{p}.mlp.gate_proj.weight"] = wg.clone()
            out[f"{p}.mlp.up_proj.weight"] = wu.clone()
        else:
            for k_sub in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
            ):
                out[f"{p}.{k_sub}"] = param_map[f"{p}.{k_sub}"].detach().clone()
        for k_common in (
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "mlp.down_proj.weight",
        ):
            out[f"{p}.{k_common}"] = param_map[f"{p}.{k_common}"].detach().clone()
    out["norm.weight"] = param_map["norm.weight"].detach().clone()
    return out


def run_cpu_fp64_numerical_gate(
    *,
    steps: int = 2,
    seed: int = 42,
    corrupt: bool = False,
) -> Dict[str, Any]:
    """Verify 2-rank CPU FP64 numerical equivalence between Gen 0 Baseline and Gen 4 Winner.

    Compares:
      - Gen 0 Naive Baseline: 2 ranks, MBS=1 (accum=4), unfused Q/K/V & Gate/Up, full CE,
        per-microbatch synchronous AllReduce, unsharded AdamW(foreach=False).
      - Gen 4 Winner: 2 ranks, adaptive MBS=4 (accum=1), fused QKV & Gate+Up,
        FastStreamingLinearCrossEntropy(chunks=4), 6-bucket contiguous parameter/grad
        buffers, 2-rank ReduceScatter + Sharded AdamW(foreach=True) + AllGather.
    """
    import torch

    cfg = Qwen3OpenBuildConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=96,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        num_layers=2,
        tied_embeddings=True,
    )
    dp = 2
    gbs = 8
    seq = 16
    local_samples = gbs // dp  # 4 samples per rank
    streaming_ce_cls = _build_streaming_ce_autograd(torch)

    # Generate deterministic 2-step global batches with -100 padding tokens included.
    data_gen = torch.Generator(device="cpu")
    data_gen.manual_seed(seed + 1000)
    step_batches: List[Tuple[Any, Any]] = []
    for _ in range(steps):
        ids = torch.randint(0, cfg.vocab_size, (dp, local_samples, seq), generator=data_gen)
        tgts = torch.randint(0, cfg.vocab_size, (dp, local_samples, seq), generator=data_gen)
        tgts[:, 0, -2:] = -100  # exercise ignore_index=-100 masking
        step_batches.append((ids, tgts))

    # --- Arm A: Gen 0 Naive 2-Rank Baseline (MBS=1, accum=4, per-mb AllReduce, unfused) ---
    base_maps: List[Dict[str, Any]] = []
    base_params: List[List[Any]] = []
    base_opts: List[Any] = []
    for r in range(dp):
        pm, op = _build_real_micro_qwen3(
            torch, cfg, fused_projections=False, dtype=torch.float64, seed=seed
        )
        base_maps.append(pm)
        base_params.append(op)
        base_opts.append(
            torch.optim.AdamW(op, lr=1e-3, weight_decay=0.01, foreach=False)
        )

    base_losses: List[float] = []
    base_step1_grads: Dict[str, Any] = {}
    for s_idx, (ids_all, tgts_all) in enumerate(step_batches):
        for r in range(dp):
            base_opts[r].zero_grad(set_to_none=True)
        rank_valid = [int(tgts_all[r].ne(-100).sum().item()) for r in range(dp)]
        step_loss_val = 0.0
        # MBS=1 -> accum=4 microbatches, with per-microbatch synchronous AllReduce
        for mb in range(local_samples):
            prev_grads = [
                [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in base_params[r]]
                for r in range(dp)
            ]
            for r in range(dp):
                for p in base_params[r]:
                    p.grad = None
                mb_loss = _forward_real_micro_qwen3(
                    torch,
                    cfg,
                    base_maps[r],
                    ids_all[r, mb : mb + 1],
                    tgts_all[r, mb : mb + 1],
                    fused_projections=False,
                    streaming_ce_cls=None,
                    ce_chunks=1,
                    scale_denom=float(rank_valid[r]),
                    corrupt=False,
                )
                if r == 0:
                    step_loss_val += float(mb_loss.item())
                mb_loss.backward()
            # Per-microbatch AllReduce across rank 0 and rank 1, then accumulate into running grad
            for p_i in range(len(base_params[0])):
                avg_mb_g = 0.5 * (base_params[0][p_i].grad + base_params[1][p_i].grad)
                for r in range(dp):
                    base_params[r][p_i].grad = prev_grads[r][p_i] + avg_mb_g
        base_losses.append(step_loss_val)
        if s_idx == 0:
            base_step1_grads = _extract_canonical_unfused_tensors(
                torch,
                cfg,
                {k: torch.nn.Parameter(v.grad.clone()) for k, v in base_maps[0].items()},
                fused_projections=False,
            )
        for r in range(dp):
            base_opts[r].step()

    # --- Arm B: Gen 4 Winner (MBS=4, accum=1, fused QKV/GateUp, StreamingCE, 6-Bucket ZeRO-2) ---
    specs_fused = _build_parameter_specs(cfg, fused_projections=True)
    part_specs = _partition_specs_by_size(specs_fused, 6)
    win_maps: List[Dict[str, Any]] = []
    win_pbufs: List[List[Any]] = []
    win_buckets: List[List[Tuple[Any, int, int]]] = []
    win_masters: List[List[Any]] = []
    win_opts: List[List[Any]] = []

    for r in range(dp):
        raw_pm, _ = _build_real_micro_qwen3(
            torch, cfg, fused_projections=True, dtype=torch.float64, seed=seed
        )
        r_pm: Dict[str, Any] = {}
        r_pbufs: List[Any] = []
        r_bmeta: List[Tuple[Any, int, int]] = []
        r_msts: List[Any] = []
        r_opts: List[Any] = []
        for sp_grp in part_specs:
            raw_n = sum(math.prod(sh) for _, sh in sp_grp)
            al_n = ((raw_n + dp - 1) // dp) * dp
            pbuf = torch.zeros(al_n, dtype=torch.float64)
            off = 0
            entries: List[Tuple[Any, int, int]] = []
            for pname, pshp in sp_grp:
                cnt = math.prod(pshp)
                pbuf[off : off + cnt].copy_(raw_pm[pname].detach().reshape(-1))
                p_view = torch.nn.Parameter(pbuf[off : off + cnt].view(pshp))
                r_pm[pname] = p_view
                entries.append((p_view, off, cnt))
                off += cnt
            r_pbufs.append(pbuf)
            r_bmeta.append(entries)
            shard_len = al_n // dp
            mst = torch.nn.Parameter(pbuf[r * shard_len : (r + 1) * shard_len].clone())
            r_msts.append(mst)
            r_opts.append(torch.optim.AdamW([mst], lr=1e-3, weight_decay=0.01, foreach=True))
        win_maps.append(r_pm)
        win_pbufs.append(r_pbufs)
        win_buckets.append(r_bmeta)
        win_masters.append(r_msts)
        win_opts.append(r_opts)

    win_losses: List[float] = []
    win_step1_grads: Dict[str, Any] = {}
    for s_idx, (ids_all, tgts_all) in enumerate(step_batches):
        rank_valid = [int(tgts_all[r].ne(-100).sum().item()) for r in range(dp)]
        for r in range(dp):
            for entries in win_buckets[r]:
                for p_v, _, _ in entries:
                    p_v.grad = None
            loss_w = _forward_real_micro_qwen3(
                torch,
                cfg,
                win_maps[r],
                ids_all[r],  # MBS=4 (full local batch in 1 microbatch!)
                tgts_all[r],
                fused_projections=True,
                streaming_ce_cls=streaming_ce_cls,
                ce_chunks=4,
                scale_denom=float(rank_valid[r]),
                corrupt=corrupt,
            )
            if r == 0:
                win_losses.append(float(loss_w.item()))
            loss_w.backward()

        # Bucketed ReduceScatter -> Sharded AdamW(foreach=True) -> In-Place AllGather
        full_reduced_for_check: Dict[str, Any] = {}
        for bi in range(len(part_specs)):
            al_n = win_pbufs[0][bi].numel()
            sh_len = al_n // dp
            flat_grads = []
            for r in range(dp):
                fg = torch.zeros(al_n, dtype=torch.float64)
                for p_v, off, cnt in win_buckets[r][bi]:
                    fg[off : off + cnt].copy_(p_v.grad.reshape(-1))
                flat_grads.append(fg)
            summed = flat_grads[0] + flat_grads[1]
            scale_div = 1.0 if corrupt else float(dp)
            if s_idx == 0:
                avg_full = summed / scale_div
                for (pname, pshp), (_, off, cnt) in zip(part_specs[bi], win_buckets[0][bi]):
                    full_reduced_for_check[pname] = torch.nn.Parameter(
                        avg_full[off : off + cnt].view(pshp).clone()
                    )
            for r in range(dp):
                rs_shard = summed[r * sh_len : (r + 1) * sh_len] / scale_div
                win_masters[r][bi].grad = rs_shard.clone()
                win_opts[r][bi].step()
                win_opts[r][bi].zero_grad(set_to_none=True)
            # AllGather updated shards into contiguous bucket parameter buffer on both ranks
            gathered = torch.cat([win_masters[0][bi].detach(), win_masters[1][bi].detach()], dim=0)
            for r in range(dp):
                win_pbufs[r][bi].copy_(gathered)

        if s_idx == 0:
            win_step1_grads = _extract_canonical_unfused_tensors(
                torch, cfg, full_reduced_for_check, fused_projections=True
            )

    base_final = _extract_canonical_unfused_tensors(torch, cfg, base_maps[0], fused_projections=False)
    win_final_r0 = _extract_canonical_unfused_tensors(torch, cfg, win_maps[0], fused_projections=True)
    win_final_r1 = _extract_canonical_unfused_tensors(torch, cfg, win_maps[1], fused_projections=True)

    loss_diff = max(abs(a - b) for a, b in zip(base_losses, win_losses))
    grad_max_diff = max(
        float((base_step1_grads[k] - win_step1_grads[k]).abs().max().item())
        for k in base_step1_grads
    )
    param_max_diff = max(
        float((base_final[k] - win_final_r0[k]).abs().max().item())
        for k in base_final
    )
    cross_rank_diff = max(
        float((win_final_r0[k] - win_final_r1[k]).abs().max().item())
        for k in win_final_r0
    )

    tol = 1e-10
    passed = bool(
        loss_diff < tol
        and grad_max_diff < tol
        and param_max_diff < tol
        and cross_rank_diff == 0.0
    )
    return to_safe_json(
        {
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "corrupt_injected": bool(corrupt),
            "passed": passed,
            "tolerance": tol,
            "steps": steps,
            "loss_diff": loss_diff,
            "grad_max_diff": grad_max_diff,
            "param_max_diff": param_max_diff,
            "cross_rank_param_diff": cross_rank_diff,
            "baseline_losses": base_losses,
            "winner_losses": win_losses,
        }
    )


# ---------------------------------------------------------------------------
# Mandatory Gate 2: Real Step 1..30 Save -> Fresh Rebuild -> Step 31 Resume
# ---------------------------------------------------------------------------


class _TwoRankShardedBF16Trainer:
    """Executable 2-rank BF16 + Sharded FP32 Master-Weight Bucketed Qwen3 Trainer with Checkpointing."""

    def __init__(
        self,
        cfg: Qwen3OpenBuildConfig,
        *,
        mbs: int,
        gbs: int,
        seq_len: int,
        seed: int,
        num_buckets: int = 6,
    ) -> None:
        import torch

        self.torch = torch
        self.cfg = cfg
        self.dp = 2
        self.mbs = int(mbs)
        self.gbs = int(gbs)
        self.seq_len = int(seq_len)
        self.local_samples = self.gbs // self.dp
        if self.local_samples % self.mbs != 0:
            raise ValueError("mbs must divide local_samples")
        self.accum = self.local_samples // self.mbs
        self.step = 0
        self.streaming_ce_cls = _build_streaming_ce_autograd(torch)

        self.data_gen = torch.Generator(device="cpu")
        self.data_gen.manual_seed(int(seed) + 7777)

        specs = _build_parameter_specs(cfg, fused_projections=True)
        self.part_specs = _partition_specs_by_size(specs, num_buckets)

        self.rank_maps: List[Dict[str, Any]] = []
        self.rank_pbufs: List[List[Any]] = []
        self.rank_buckets: List[List[Tuple[Any, int, int]]] = []
        self.rank_masters: List[List[Any]] = []
        self.rank_opts: List[List[Any]] = []

        for r in range(self.dp):
            raw_pm, _ = _build_real_micro_qwen3(
                torch, cfg, fused_projections=True, dtype=torch.bfloat16, seed=seed
            )
            r_pm: Dict[str, Any] = {}
            r_pbufs: List[Any] = []
            r_bmeta: List[Tuple[Any, int, int]] = []
            r_msts: List[Any] = []
            r_opts: List[Any] = []
            for sp_grp in self.part_specs:
                raw_n = sum(math.prod(sh) for _, sh in sp_grp)
                al_n = ((raw_n + self.dp - 1) // self.dp) * self.dp
                pbuf = torch.zeros(al_n, dtype=torch.bfloat16)
                off = 0
                entries: List[Tuple[Any, int, int]] = []
                for pname, pshp in sp_grp:
                    cnt = math.prod(pshp)
                    pbuf[off : off + cnt].copy_(raw_pm[pname].detach().reshape(-1))
                    pv = torch.nn.Parameter(pbuf[off : off + cnt].view(pshp))
                    r_pm[pname] = pv
                    entries.append((pv, off, cnt))
                    off += cnt
                r_pbufs.append(pbuf)
                r_bmeta.append(entries)
                sh_len = al_n // self.dp
                mst = torch.nn.Parameter(
                    pbuf[r * sh_len : (r + 1) * sh_len].detach().to(torch.float32).clone()
                )
                r_msts.append(mst)
                r_opts.append(
                    torch.optim.AdamW([mst], lr=3e-4, weight_decay=0.01, foreach=True)
                )
            self.rank_maps.append(r_pm)
            self.rank_pbufs.append(r_pbufs)
            self.rank_buckets.append(r_bmeta)
            self.rank_masters.append(r_msts)
            self.rank_opts.append(r_opts)

    def run_one_step(self) -> float:
        torch = self.torch
        self.step += 1
        ids_all = torch.randint(
            0,
            self.cfg.vocab_size,
            (self.dp, self.local_samples, self.seq_len),
            generator=self.data_gen,
        )
        tgts_all = torch.randint(
            0,
            self.cfg.vocab_size,
            (self.dp, self.local_samples, self.seq_len),
            generator=self.data_gen,
        )

        for r in range(self.dp):
            for entries in self.rank_buckets[r]:
                for pv, _, _ in entries:
                    pv.grad = None

        rank0_loss_sum = 0.0
        total_rank_tokens = float(self.local_samples * self.seq_len)
        for mb in range(self.accum):
            s0 = mb * self.mbs
            s1 = s0 + self.mbs
            for r in range(self.dp):
                mb_loss = _forward_real_micro_qwen3(
                    torch,
                    self.cfg,
                    self.rank_maps[r],
                    ids_all[r, s0:s1],
                    tgts_all[r, s0:s1],
                    fused_projections=True,
                    streaming_ce_cls=self.streaming_ce_cls,
                    ce_chunks=4,
                    scale_denom=total_rank_tokens,
                    corrupt=False,
                )
                if r == 0:
                    rank0_loss_sum += float(mb_loss.item())
                mb_loss.backward()

        for bi in range(len(self.part_specs)):
            al_n = self.rank_pbufs[0][bi].numel()
            sh_len = al_n // self.dp
            flat_grads = []
            for r in range(self.dp):
                fg = torch.zeros(al_n, dtype=torch.bfloat16)
                for pv, off, cnt in self.rank_buckets[r][bi]:
                    fg[off : off + cnt].copy_(pv.grad.reshape(-1))
                    pv.grad = None
                flat_grads.append(fg)
            # ReduceScatter in BF16 (matching HCCL BF16 ReduceScatter), then cast shard to FP32
            reduced_bf16 = (flat_grads[0] + flat_grads[1])
            for r in range(self.dp):
                shard_g32 = reduced_bf16[r * sh_len : (r + 1) * sh_len].to(torch.float32) / float(self.dp)
                self.rank_masters[r][bi].grad = shard_g32
                self.rank_opts[r][bi].step()
                self.rank_opts[r][bi].zero_grad(set_to_none=True)
            gathered_bf16 = torch.cat(
                [
                    self.rank_masters[0][bi].detach().to(torch.bfloat16),
                    self.rank_masters[1][bi].detach().to(torch.bfloat16),
                ],
                dim=0,
            )
            for r in range(self.dp):
                self.rank_pbufs[r][bi].copy_(gathered_bf16)

        return rank0_loss_sum

    def save_distributed_checkpoint(
        self,
        ckpt_dir: Path,
        *,
        omit_optimizer_state: bool = False,
        omit_fp32_masters: bool = False,
    ) -> List[Path]:
        torch = self.torch
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for r in range(self.dp):
            payload: Dict[str, Any] = {
                "step": int(self.step),
                "rank": int(r),
                "world_size": int(self.dp),
                "bf16_bucket_buffers": [buf.detach().clone() for buf in self.rank_pbufs[r]],
                "data_rng_state": self.data_gen.get_state().clone(),
                "torch_rng_state": torch.random.get_rng_state().clone(),
            }
            if not omit_fp32_masters:
                payload["fp32_master_shards"] = [
                    m.detach().clone() for m in self.rank_masters[r]
                ]
            if not omit_optimizer_state:
                payload["optimizer_states"] = [
                    opt.state_dict() for opt in self.rank_opts[r]
                ]
            target = ckpt_dir / f"step_{self.step:04d}_rank_{r}.pt"
            torch.save(payload, target)
            paths.append(target)
        return paths

    def load_distributed_checkpoint(self, ckpt_dir: Path, step_num: int) -> None:
        torch = self.torch
        for r in range(self.dp):
            target = ckpt_dir / f"step_{step_num:04d}_rank_{r}.pt"
            payload = torch.load(target, map_location="cpu", weights_only=True)
            self.step = int(payload["step"])
            for bi, saved_buf in enumerate(payload["bf16_bucket_buffers"]):
                self.rank_pbufs[r][bi].copy_(saved_buf)
            if "fp32_master_shards" in payload:
                for bi, saved_m in enumerate(payload["fp32_master_shards"]):
                    self.rank_masters[r][bi].data.copy_(saved_m)
            else:
                # Defective checkpoint fallback: reconstruct master from truncated BF16 weights
                sh_len = self.rank_pbufs[r][0].numel() // self.dp
                for bi in range(len(self.part_specs)):
                    sl = self.rank_pbufs[r][bi].numel() // self.dp
                    self.rank_masters[r][bi].data.copy_(
                        self.rank_pbufs[r][bi][r * sl : (r + 1) * sl].to(torch.float32)
                    )
            if "optimizer_states" in payload:
                for bi, opt_sd in enumerate(payload["optimizer_states"]):
                    self.rank_opts[r][bi].load_state_dict(opt_sd)
            if r == 0:
                self.data_gen.set_state(payload["data_rng_state"])
                torch.random.set_rng_state(payload["torch_rng_state"])


def _verify_profile_step_31(
    profile_name: str,
    *,
    mbs: int,
    gbs: int,
    seq_len: int,
    seed: int,
    omit_optimizer_state: bool = False,
    omit_fp32_masters: bool = False,
) -> Dict[str, Any]:
    import torch

    micro_cfg = Qwen3OpenBuildConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=96,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        num_layers=2,
        tied_embeddings=True,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # 1. Continuous 31-step reference run
        ref_trainer = _TwoRankShardedBF16Trainer(
            micro_cfg, mbs=mbs, gbs=gbs, seq_len=seq_len, seed=seed
        )
        ref_losses: List[float] = []
        for _ in range(31):
            ref_losses.append(ref_trainer.run_one_step())

        # 2. Step 1..30 run -> disk checkpoint -> brand-new trainer (different init seed!) -> fresh Step 31
        with tempfile.TemporaryDirectory() as tmp_d:
            ckpt_dir = Path(tmp_d) / "ckpt_step_30"
            first_run = _TwoRankShardedBF16Trainer(
                micro_cfg, mbs=mbs, gbs=gbs, seq_len=seq_len, seed=seed
            )
            saved_losses: List[float] = []
            for _ in range(30):
                saved_losses.append(first_run.run_one_step())
            ckpt_files = first_run.save_distributed_checkpoint(
                ckpt_dir,
                omit_optimizer_state=omit_optimizer_state,
                omit_fp32_masters=omit_fp32_masters,
            )
            ckpt_bytes = sum(p.stat().st_size for p in ckpt_files)
            del first_run

            # Brand-new model, optimizer, and RNG initialized with deliberately distinct seed (seed + 999)!
            fresh_trainer = _TwoRankShardedBF16Trainer(
                micro_cfg, mbs=mbs, gbs=gbs, seq_len=seq_len, seed=seed + 999
            )
            fresh_trainer.load_distributed_checkpoint(ckpt_dir, step_num=30)
            fresh_step_31_loss = fresh_trainer.run_one_step()

        resume_loss_diff = abs(float(fresh_step_31_loss) - float(ref_losses[30]))
        step30_prefix_diff = max(abs(a - b) for a, b in zip(saved_losses, ref_losses[:30]))

        param_diffs: List[float] = []
        master_diffs: List[float] = []
        for r in range(2):
            for b_ref, b_fr in zip(ref_trainer.rank_pbufs[r], fresh_trainer.rank_pbufs[r]):
                param_diffs.append(float((b_ref.float() - b_fr.float()).abs().max().item()))
            for m_ref, m_fr in zip(ref_trainer.rank_masters[r], fresh_trainer.rank_masters[r]):
                master_diffs.append(float((m_ref - m_fr).abs().max().item()))

        resume_param_diff = max(param_diffs) if param_diffs else 0.0
        resume_master_diff = max(master_diffs) if master_diffs else 0.0
        passed = bool(
            step30_prefix_diff == 0.0
            and resume_loss_diff == 0.0
            and resume_param_diff == 0.0
            and resume_master_diff == 0.0
        )

    return to_safe_json(
        {
            "profile": profile_name,
            "fresh_step_31": True,
            "scored_steps": 30,
            "resume_step": 31,
            "gbs": gbs,
            "mbs": mbs,
            "accum": (gbs // 2) // mbs,
            "seq_len": seq_len,
            "omit_optimizer_state": bool(omit_optimizer_state),
            "omit_fp32_masters": bool(omit_fp32_masters),
            "checkpoint_total_bytes": ckpt_bytes,
            "step_1_loss": round(ref_losses[0], 8),
            "step_30_loss": round(ref_losses[29], 8),
            "ref_step_31_loss": round(ref_losses[30], 8),
            "fresh_step_31_loss": round(fresh_step_31_loss, 8),
            "step_1_to_30_max_diff": step30_prefix_diff,
            "resume_loss_diff": resume_loss_diff,
            "resume_param_diff": resume_param_diff,
            "resume_master_diff": resume_master_diff,
            "passed": passed,
        }
    )


def run_fresh_step_31_gate(*, seed: int = 2026) -> Dict[str, Any]:
    """Execute Step 1..30 -> fresh rebuild -> Step 31 gate on both profiles + negative controls."""
    pos_long = _verify_profile_step_31(
        "long_seq", mbs=2, gbs=8, seq_len=32, seed=seed
    )
    pos_upd = _verify_profile_step_31(
        "update_heavy", mbs=8, gbs=16, seq_len=16, seed=seed + 17
    )
    neg_no_opt = _verify_profile_step_31(
        "update_heavy_missing_opt_state",
        mbs=8,
        gbs=16,
        seq_len=16,
        seed=seed + 17,
        omit_optimizer_state=True,
    )
    neg_no_master = _verify_profile_step_31(
        "long_seq_missing_fp32_master",
        mbs=2,
        gbs=8,
        seq_len=32,
        seed=seed,
        omit_fp32_masters=True,
    )

    neg_opt_rejected = bool(
        neg_no_opt["passed"] is False
        and (neg_no_opt["resume_param_diff"] > 0.0 or neg_no_opt["resume_master_diff"] > 0.0)
    )
    neg_master_rejected = bool(
        neg_no_master["passed"] is False
        and (neg_no_master["resume_param_diff"] > 0.0 or neg_no_master["resume_master_diff"] > 0.0)
    )
    overall_passed = bool(
        pos_long["passed"]
        and pos_upd["passed"]
        and pos_long["resume_loss_diff"] == 0.0
        and pos_long["resume_param_diff"] == 0.0
        and pos_upd["resume_loss_diff"] == 0.0
        and pos_upd["resume_param_diff"] == 0.0
        and neg_opt_rejected
        and neg_master_rejected
    )

    return to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": TASK_CODE,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "fresh_step_31": True,
            "passed": overall_passed,
            "profiles": {
                "long_seq": pos_long,
                "update_heavy": pos_upd,
            },
            "negative_controls": {
                "missing_optimizer_state": {
                    **neg_no_opt,
                    "defect_rejected": neg_opt_rejected,
                },
                "missing_fp32_master_shards": {
                    **neg_no_master,
                    "defect_rejected": neg_master_rejected,
                },
            },
        }
    )


# ---------------------------------------------------------------------------
# Canonical Evolutionary Recipes, Ablations & End-to-End RSI Campaign Runner
# ---------------------------------------------------------------------------

GEN0_BASELINE_RECIPE = OpenBuildRecipe(
    recipe_id="gen0_naive_eager_ddp",
    generation=0,
    description=(
        "Naive eager PyTorch 2-NPU trainer: MBS=1 per-microbatch sync AllReduce, "
        "unfused Q/K/V and Gate/Up projections, eager RMSNorm/RoPE/SwiGLU/SDPA, "
        "unsharded per-parameter FP32 AdamW"
    ),
    sync_mode="per_microbatch_allreduce",
    fused_projections=False,
    fused_ascend_ops=False,
    mbs_long_seq=1,
    mbs_update_heavy=1,
    loss_mode="full_ce",
    recompute_layers=0,
)

STRONG_BASELINE_RECIPE = OpenBuildRecipe(
    recipe_id="strong_baseline_async_overlap",
    generation=0,
    description=(
        "Strong baseline: step-boundary no_sync accumulation + per-parameter async "
        "ReduceScatter + sharded FP32 AdamW + async AllGather overlap (MBS=1, eager ops)"
    ),
    sync_mode="per_param_async_zero2",
    fused_projections=False,
    fused_ascend_ops=False,
    mbs_long_seq=1,
    mbs_update_heavy=1,
    loss_mode="full_ce",
    recompute_layers=0,
)

EVOLUTION_GENERATION_CANDIDATES: Tuple[Tuple[OpenBuildRecipe, ...], ...] = (
    # Generation 1: Resolve redundant microbatch AllReduce storm + fuse QKV and Gate+Up GEMMs
    (
        OpenBuildRecipe(
            recipe_id="gen1_nosync_only",
            generation=1,
            description="Step-boundary no_sync gradient accumulation with unfused Q/K/V & Gate/Up",
            sync_mode="step_allreduce",
            fused_projections=False,
            fused_ascend_ops=False,
            mbs_long_seq=1,
            mbs_update_heavy=1,
        ),
        OpenBuildRecipe(
            recipe_id="gen1_nosync_fused_qkv_gateup",
            generation=1,
            description="Step-boundary no_sync + fused QKV (6144x2560) & fused Gate+Up (19456x2560) projections",
            sync_mode="step_allreduce",
            fused_projections=True,
            fused_ascend_ops=False,
            mbs_long_seq=1,
            mbs_update_heavy=1,
        ),
    ),
    # Generation 2: Resolve Vector/Elemwise hotspot via Ascend fused kernels
    (
        OpenBuildRecipe(
            recipe_id="gen2_ascend_fused_kernels",
            generation=2,
            description=(
                "Add npu_rms_norm (x4/layer + final), npu_rotary_mul, npu_swiglu, "
                "and BSND npu_fusion_attention with native 32/8 GQA"
            ),
            sync_mode="step_allreduce",
            fused_projections=True,
            fused_ascend_ops=True,
            mbs_long_seq=1,
            mbs_update_heavy=1,
        ),
    ),
    # Generation 3: Resolve optimizer & exposed comm bottleneck via 6-bucket ZeRO-2 + foreach AdamW
    (
        OpenBuildRecipe(
            recipe_id="gen3_bucketed_zero2_foreach_overlap",
            generation=3,
            description=(
                "6-bucket size-balanced contiguous buffers + async reverse ReduceScatter + "
                "sharded multi-tensor FP32 master AdamW(foreach=True) + in-place async AllGather"
            ),
            sync_mode="bucketed_async_zero2",
            fused_projections=True,
            fused_ascend_ops=True,
            mbs_long_seq=1,
            mbs_update_heavy=1,
            num_buckets=6,
        ),
    ),
    # Generation 4: Profile-Adaptive MBS + Streaming Chunked CE + Selective Recompute exploration
    (
        OpenBuildRecipe(
            recipe_id="gen4_adaptive_mbs_2_8_streaming_ce",
            generation=4,
            description=(
                "Profile-adaptive MBS (long_seq MBS=2, update_heavy MBS=8) + "
                "zero-recompute StreamingLinearCrossEntropy(chunks=8), zero layer recompute"
            ),
            sync_mode="bucketed_async_zero2",
            fused_projections=True,
            fused_ascend_ops=True,
            mbs_long_seq=2,
            mbs_update_heavy=8,
            loss_mode="streaming_chunk_ce",
            ce_chunks=8,
            recompute_layers=0,
            num_buckets=6,
        ),
        OpenBuildRecipe(
            recipe_id="gen4_aggressive_mbs_4_16_no_recompute",
            generation=4,
            description=(
                "Aggressive MBS (long_seq MBS=4, update_heavy MBS=16) + "
                "StreamingLinearCrossEntropy(chunks=8) without recompute (tests 36L 64GiB HBM ceiling)"
            ),
            sync_mode="bucketed_async_zero2",
            fused_projections=True,
            fused_ascend_ops=True,
            mbs_long_seq=4,
            mbs_update_heavy=16,
            loss_mode="streaming_chunk_ce",
            ce_chunks=8,
            recompute_layers=0,
            num_buckets=6,
        ),
        OpenBuildRecipe(
            recipe_id="gen4_aggressive_mbs_4_16_selective_recompute_12",
            generation=4,
            description=(
                "Aggressive MBS (long_seq MBS=4, update_heavy MBS=16) + "
                "StreamingLinearCrossEntropy(chunks=8) + 12-layer selective activation recompute"
            ),
            sync_mode="bucketed_async_zero2",
            fused_projections=True,
            fused_ascend_ops=True,
            mbs_long_seq=4,
            mbs_update_heavy=16,
            loss_mode="streaming_chunk_ce",
            ce_chunks=8,
            recompute_layers=12,
            num_buckets=6,
        ),
    ),
)

WINNER_DEFAULT_RECIPE = EVOLUTION_GENERATION_CANDIDATES[-1][0]


def evaluate_recipe_pair(
    recipe: OpenBuildRecipe,
    *,
    layers: int = 36,
    steps: int = 1,
    arch: str = "Ascend910B2",
    capacity_bytes: int = 64 << 30,
    trace_paths: Optional[Mapping[str, Path]] = None,
) -> Dict[str, Any]:
    """Evaluate a recipe on both ``long_seq`` and ``update_heavy`` and compute equal-weight GM."""
    per_profile: Dict[str, Dict[str, Any]] = {}
    all_reasons: List[str] = []

    for prof in OFFICIAL_PROFILES:
        tr_path = trace_paths.get(prof.name) if trace_paths else None
        _, _, m_dict = run_virtual_openbuild_profile(
            recipe,
            prof,
            layers=layers,
            steps=steps,
            arch=arch,
            capacity_bytes=capacity_bytes,
            export_trace=tr_path,
        )
        reasons = evaluate_veto_reasons(m_dict)
        m_dict["veto_reasons"] = reasons
        m_dict["accepted"] = len(reasons) == 0
        per_profile[prof.name] = m_dict
        for r in reasons:
            all_reasons.append(f"{prof.name}:{r}")

    long_tok_s = float(per_profile["long_seq"]["steady_tok_per_s"])
    upd_tok_s = float(per_profile["update_heavy"]["steady_tok_per_s"])
    gm_tok_s = equal_weight_geomean(long_tok_s, upd_tok_s)
    accepted = len(all_reasons) == 0

    return to_safe_json(
        {
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "recipe": asdict(recipe),
            "recipe_id": recipe.recipe_id,
            "generation": recipe.generation,
            "layers": int(layers),
            "steps_profiled": int(steps),
            "accepted": accepted,
            "veto_reasons": all_reasons,
            "geomean_steady_tok_per_s": round(gm_tok_s, 4),
            "profiles": per_profile,
        }
    )


def _attach_speedup_ratios(
    record: Dict[str, Any],
    naive_base: Mapping[str, Any],
    strong_base: Mapping[str, Any],
) -> Dict[str, Any]:
    out = dict(record)
    naive_long = float(naive_base["profiles"]["long_seq"]["steady_tok_per_s"])
    naive_upd = float(naive_base["profiles"]["update_heavy"]["steady_tok_per_s"])
    naive_gm = float(naive_base["geomean_steady_tok_per_s"])

    strong_long = float(strong_base["profiles"]["long_seq"]["steady_tok_per_s"])
    strong_upd = float(strong_base["profiles"]["update_heavy"]["steady_tok_per_s"])
    strong_gm = float(strong_base["geomean_steady_tok_per_s"])

    cand_long = float(out["profiles"]["long_seq"]["steady_tok_per_s"])
    cand_upd = float(out["profiles"]["update_heavy"]["steady_tok_per_s"])
    cand_gm = float(out["geomean_steady_tok_per_s"])

    out["speedup_vs_naive"] = {
        "long_seq": round(cand_long / naive_long, 6),
        "update_heavy": round(cand_upd / naive_upd, 6),
        "geomean": round(cand_gm / naive_gm, 6),
    }
    out["speedup_vs_strong"] = {
        "long_seq": round(cand_long / strong_long, 6),
        "update_heavy": round(cand_upd / strong_upd, 6),
        "geomean": round(cand_gm / strong_gm, 6),
    }
    return to_safe_json(out)


def _diagnose_bottleneck_for_next_gen(pair_record: Mapping[str, Any]) -> Dict[str, Any]:
    """Derive profiler-driven evolutionary diagnosis from current incumbent's two-profile report."""
    p_long = pair_record["profiles"]["long_seq"]
    p_upd = pair_record["profiles"]["update_heavy"]
    max_comm_share = max(
        float(p_long["exposed_comm_ms"]) / max(1e-9, float(p_long["step_time_ms"])),
        float(p_upd["exposed_comm_ms"]) / max(1e-9, float(p_upd["step_time_ms"])),
    )
    if max_comm_share > 0.15 and int(pair_record["generation"]) == 0:
        return {
            "dominant_bottleneck": "per_microbatch_sync_allreduce_and_fragmented_qkv_gateup_gemms",
            "long_seq_exposed_comm_ms": p_long["exposed_comm_ms"],
            "update_heavy_exposed_comm_ms": p_upd["exposed_comm_ms"],
            "next_action": "enable_step_nosync_and_fuse_qkv_gateup_projections",
        }
    if float(p_long["fusion_hit_rate"]) == 0.0:
        return {
            "dominant_bottleneck": "unfused_rmsnorm_rope_swiglu_and_gqa_repeat_sdpa_hbm_traffic",
            "long_seq_op_count": p_long["op_count"],
            "update_heavy_op_count": p_upd["op_count"],
            "next_action": "enable_ascend_fused_kernels_bsnd_gqa",
        }
    if float(p_long["comm_overlap_ratio"]) < 0.50:
        return {
            "dominant_bottleneck": "unsharded_optimizer_hbm_and_unoverlapped_step_allreduce",
            "peak_allocated_gib_long_seq": p_long["peak_allocated_gib"],
            "exposed_comm_ms_long_seq": p_long["exposed_comm_ms"],
            "next_action": "enable_6bucket_zero2_async_rs_foreach_fp32_adamw_inplace_ag",
        }
    return {
        "dominant_bottleneck": "update_heavy_32_microbatch_small_gemm_launch_storm_and_logit_hbm_spike",
        "update_heavy_op_count": p_upd["op_count"],
        "long_seq_op_count": p_long["op_count"],
        "next_action": "search_profile_adaptive_mbs_with_streaming_chunked_ce_and_recompute_guard",
    }


def run_t06_rsi_campaign(
    out_dir: Optional[Union[str, Path]] = None,
    *,
    layers: int = 36,
    steps: int = 1,
    run_ablations: bool = True,
    seed: int = 2026,
    arch: str = "Ascend910B2",
    capacity_bytes: int = 64 << 30,
) -> Dict[str, Any]:
    """Execute full T06 multi-generation RSI evolution, ablations, gates, and artifact emission."""
    target_dir: Optional[Path] = None
    allowed_root = REPO_ROOT
    if out_dir is not None:
        raw_out = Path(out_dir)
        if raw_out.exists() and raw_out.is_symlink():
            raise PermissionError("out_dir must not be a symlink")
        raw_out.mkdir(parents=True, exist_ok=True)
        resolved_out = raw_out.resolve()
        try:
            resolved_out.relative_to(REPO_ROOT.resolve())
            allowed_root = REPO_ROOT.resolve()
        except ValueError:
            allowed_root = resolved_out
        target_dir = ensure_safe_write_path(resolved_out, allowed_root)

    base_traces = (
        {
            "long_seq": target_dir / "long_seq_baseline_trace.json",
            "update_heavy": target_dir / "update_heavy_baseline_trace.json",
        }
        if target_dir is not None
        else None
    )

    # 1. Evaluate Gen 0 Naive Baseline & Strong Baseline
    naive_base = evaluate_recipe_pair(
        GEN0_BASELINE_RECIPE,
        layers=layers,
        steps=steps,
        arch=arch,
        capacity_bytes=capacity_bytes,
        trace_paths=base_traces,
    )
    strong_base = evaluate_recipe_pair(
        STRONG_BASELINE_RECIPE,
        layers=layers,
        steps=steps,
        arch=arch,
        capacity_bytes=capacity_bytes,
    )
    naive_base = _attach_speedup_ratios(naive_base, naive_base, strong_base)
    strong_base = _attach_speedup_ratios(strong_base, naive_base, strong_base)

    # 2. Mandatory CPU FP64 Numerical Equivalence Gate (+ Negative Corruption Control)
    num_gate_pos = run_cpu_fp64_numerical_gate(steps=2, seed=seed, corrupt=False)
    num_gate_neg = run_cpu_fp64_numerical_gate(steps=2, seed=seed, corrupt=True)
    num_gate_neg_rejected = bool(
        num_gate_neg["passed"] is False
        and (num_gate_neg["loss_diff"] > 1e-6 or num_gate_neg["param_max_diff"] > 1e-6)
    )

    # 3. Mandatory Step 1..30 Save -> Fresh Rebuild -> Step 31 Resume Gate (+ Negative Controls)
    fresh_31_report = run_fresh_step_31_gate(seed=seed)

    # 4. Multi-Generation Profiling-Driven RSI Evolution (Gen 1 .. Gen 4)
    incumbent = naive_base
    incumbent_recipe = GEN0_BASELINE_RECIPE
    accepted_history: List[Tuple[OpenBuildRecipe, Dict[str, Any]]] = [
        (GEN0_BASELINE_RECIPE, naive_base)
    ]
    generations_log: List[Dict[str, Any]] = [
        {
            "generation": 0,
            "role": "baseline",
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "incumbent_recipe_id": GEN0_BASELINE_RECIPE.recipe_id,
            "diagnosis": _diagnose_bottleneck_for_next_gen(naive_base),
            "candidates": [naive_base],
            "strong_baseline_reference": strong_base,
            "selected_recipe_id": GEN0_BASELINE_RECIPE.recipe_id,
            "selected_geomean_tok_per_s": naive_base["geomean_steady_tok_per_s"],
        }
    ]
    vetoed_records: List[Dict[str, Any]] = []

    for gen_idx, cand_group in enumerate(EVOLUTION_GENERATION_CANDIDATES, start=1):
        diagnosis = _diagnose_bottleneck_for_next_gen(incumbent)
        evaluated_cands: List[Dict[str, Any]] = []
        best_gen_rec: Optional[Dict[str, Any]] = None
        best_gen_recipe: Optional[OpenBuildRecipe] = None

        for cand_recipe in cand_group:
            rec = evaluate_recipe_pair(
                cand_recipe,
                layers=layers,
                steps=steps,
                arch=arch,
                capacity_bytes=capacity_bytes,
            )
            if not num_gate_pos["passed"]:
                rec["accepted"] = False
                rec["veto_reasons"] = [*rec["veto_reasons"], "numerical_gate:cpu_fp64_failed"]
            rec = _attach_speedup_ratios(rec, naive_base, strong_base)
            evaluated_cands.append(rec)

            if not rec["accepted"]:
                vetoed_records.append(rec)
                continue
            accepted_history.append((cand_recipe, rec))
            if best_gen_rec is None or float(rec["geomean_steady_tok_per_s"]) > float(
                best_gen_rec["geomean_steady_tok_per_s"]
            ):
                best_gen_rec = rec
                best_gen_recipe = cand_recipe

        promoted = False
        if best_gen_rec is not None and best_gen_recipe is not None:
            if float(best_gen_rec["geomean_steady_tok_per_s"]) > float(
                incumbent["geomean_steady_tok_per_s"]
            ):
                incumbent = best_gen_rec
                incumbent_recipe = best_gen_recipe
                promoted = True

        generations_log.append(
            to_safe_json(
                {
                    "generation": gen_idx,
                    "role": "evolution",
                    "level": "V1.5",
                    "verified_npu": False,
                    "V2": 0,
                    "diagnosis_from_prev_gen": diagnosis,
                    "candidates": evaluated_cands,
                    "accepted_count": sum(1 for c in evaluated_cands if c["accepted"]),
                    "rejected_count": sum(1 for c in evaluated_cands if not c["accepted"]),
                    "promoted": promoted,
                    "selected_recipe_id": incumbent_recipe.recipe_id,
                    "selected_geomean_tok_per_s": incumbent["geomean_steady_tok_per_s"],
                    "selected_speedup_vs_naive": incumbent["speedup_vs_naive"]["geomean"],
                    "selected_speedup_vs_strong": incumbent["speedup_vs_strong"]["geomean"],
                }
            )
        )

    # 6. Full-Depth 36-Layer Verification Block (with automatic 36L OOM fallback when layers < 36)
    if int(layers) == 36:
        full_depth_block = {
            "verified": bool(incumbent["accepted"] and naive_base["accepted"] and strong_base["accepted"]),
            "layers": 36,
            "param_count": qwen3_4b_param_count(36),
            "attempts": [{"recipe_id": incumbent_recipe.recipe_id, "accepted": incumbent["accepted"]}],
            "naive_baseline": naive_base,
            "strong_baseline": strong_base,
            "winner": incumbent,
        }
    else:
        max_gen = max(pair[0].generation for pair in accepted_history)
        top_frontier = [
            pair for pair in accepted_history if pair[0].generation == max_gen
        ] or list(accepted_history)
        top_frontier.sort(
            key=lambda pair: float(pair[1]["geomean_steady_tok_per_s"]),
            reverse=True,
        )
        fd_attempts: List[Dict[str, Any]] = []
        fd_winner: Optional[Dict[str, Any]] = None
        best_fd_pair: Optional[Tuple[OpenBuildRecipe, Dict[str, Any], Dict[str, Any]]] = None
        for cand_r, slice_rec in top_frontier:
            fd_eval = evaluate_recipe_pair(
                cand_r,
                layers=36,
                steps=1,
                arch=arch,
                capacity_bytes=capacity_bytes,
            )
            fd_attempts.append(
                {
                    "recipe_id": cand_r.recipe_id,
                    "accepted": fd_eval["accepted"],
                    "veto_reasons": fd_eval["veto_reasons"],
                    "geomean_steady_tok_per_s": fd_eval["geomean_steady_tok_per_s"],
                }
            )
            if not fd_eval["accepted"]:
                vetoed_records.append(fd_eval)
                continue
            if best_fd_pair is None or float(fd_eval["geomean_steady_tok_per_s"]) > float(
                best_fd_pair[2]["geomean_steady_tok_per_s"]
            ):
                best_fd_pair = (cand_r, slice_rec, fd_eval)

        if best_fd_pair is not None:
            incumbent_recipe, incumbent, fd_winner = best_fd_pair
        full_depth_block = {
            "verified": fd_winner is not None,
            "layers": 36,
            "param_count": qwen3_4b_param_count(36),
            "attempts": fd_attempts,
            "winner": fd_winner,
        }

    # Re-export winner Chrome traces for long_seq and update_heavy if target_dir is provided.
    if target_dir is not None:
        win_traces = {
            "long_seq": target_dir / "long_seq_winner_trace.json",
            "update_heavy": target_dir / "update_heavy_winner_trace.json",
        }
        incumbent = _attach_speedup_ratios(
            evaluate_recipe_pair(
                incumbent_recipe,
                layers=layers,
                steps=steps,
                arch=arch,
                capacity_bytes=capacity_bytes,
                trace_paths=win_traces,
            ),
            naive_base,
            strong_base,
        )
    # 5. Systematic Leave-One-Out & Trade-off Ablation Suite
    ablation_entries: List[Dict[str, Any]] = []
    if run_ablations:
        half_layers = max(1, int(layers) // 2)
        third_layers = max(1, int(layers) // 3)
        ablation_recipes: Tuple[Tuple[str, OpenBuildRecipe], ...] = (
            ("winner_full", incumbent_recipe),
            (
                "ablate_no_adaptive_mbs_keep_mbs1",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_mbs_1_1",
                    description="Ablation: disable profile-adaptive MBS (lock MBS=1 on both profiles)",
                    mbs_long_seq=1,
                    mbs_update_heavy=1,
                ),
            ),
            (
                "ablate_unchunked_full_ce",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_full_ce",
                    description="Ablation: replace StreamingLinearCrossEntropy with unchunked full-vocab FP32 CE",
                    loss_mode="full_ce",
                ),
            ),
            (
                "ablate_checkpoint_chunk_ce",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_ckpt_chunk_ce",
                    description="Ablation: use torch.utils.checkpoint chunked CE (recomputes LM-head GEMM in backward)",
                    loss_mode="ckpt_chunk_ce",
                    ce_chunks=4,
                ),
            ),
            (
                "ablate_selective_recompute_33pct_mbs_2_8",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_recompute_33pct_mbs_2_8",
                    description=f"Ablation: enable {third_layers}-layer selective recompute at MBS=(2, 8)",
                    recompute_layers=third_layers,
                ),
            ),
            (
                "ablate_selective_recompute_50pct_mbs_4_16",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_recompute_50pct_mbs_4_16",
                    description=f"Ablation: enable {half_layers}-layer selective recompute to unlock MBS=(4, 16)",
                    mbs_long_seq=4,
                    mbs_update_heavy=16,
                    recompute_layers=half_layers,
                ),
            ),
            (
                "ablate_no_ascend_fused_ops",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_eager_ops",
                    description="Ablation: disable npu_rms_norm/npu_rotary_mul/npu_swiglu/npu_fusion_attention",
                    fused_ascend_ops=False,
                ),
            ),
            (
                "ablate_no_fused_qkv_gateup_proj",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_unfused_proj",
                    description="Ablation: split QKV and Gate+Up back into 5 separate Linear projections",
                    fused_projections=False,
                ),
            ),
            (
                "ablate_sync_step_allreduce_no_zero2",
                replace(
                    incumbent_recipe,
                    recipe_id="ablate_sync_step_allreduce",
                    description="Ablation: disable 6-bucket ZeRO-2 sharding & async overlap (use sync step AllReduce)",
                    sync_mode="step_allreduce",
                    mbs_long_seq=1,
                    mbs_update_heavy=1,
                ),
            ),
        )
        for ab_tag, ab_rec in ablation_recipes:
            ev = _attach_speedup_ratios(
                evaluate_recipe_pair(
                    ab_rec,
                    layers=layers,
                    steps=steps,
                    arch=arch,
                    capacity_bytes=capacity_bytes,
                ),
                naive_base,
                strong_base,
            )
            ev["ablation_tag"] = ab_tag
            ev["delta_geomean_pct_vs_winner"] = round(
                (
                    (float(ev["geomean_steady_tok_per_s"]) - float(incumbent["geomean_steady_tok_per_s"]))
                    / max(1e-9, float(incumbent["geomean_steady_tok_per_s"]))
                )
                * 100.0,
                4,
            )
            ablation_entries.append(to_safe_json(ev))

    overall_passed = bool(
        naive_base["accepted"]
        and strong_base["accepted"]
        and incumbent["accepted"]
        and float(incumbent["speedup_vs_naive"]["geomean"]) > 1.35
        and float(incumbent["speedup_vs_strong"]["geomean"]) > 1.05
        and num_gate_pos["passed"]
        and num_gate_neg_rejected
        and fresh_31_report["passed"]
        and full_depth_block["verified"]
    )

    generations_payload = to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": TASK_CODE,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "layers": int(layers),
            "param_count": qwen3_4b_param_count(layers),
            "generations": generations_log,
            "vetoed_candidates": vetoed_records,
        }
    )

    ablations_payload = to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": TASK_CODE,
            "level": "V1.5",
            "verified_npu": False,
            "V2": 0,
            "layers": int(layers),
            "winner_recipe_id": incumbent_recipe.recipe_id,
            "winner_geomean_steady_tok_per_s": incumbent["geomean_steady_tok_per_s"],
            "ablations": ablation_entries,
        }
    )

    summary_payload = to_safe_json(
        {
            "schema": SCHEMA_VERSION,
            "task": TASK_CODE,
            "title": "OpenBuild Qwen3-4B 2-NPU Distributed Training System",
            "level": "V1.5",
            "evidence_note": "V1.5 frozen-ruler virtual dispatch interception replay (V2 = 0)",
            "verified_npu": False,
            "V2": 0,
            "passed": overall_passed,
            "arch": arch,
            "world_size": 2,
            "layers": int(layers),
            "param_count": qwen3_4b_param_count(layers),
            "official_top1_reference_ratio": 4.823425,
            "winner_recipe_id": incumbent_recipe.recipe_id,
            "winner_recipe": asdict(incumbent_recipe),
            "metrics": {
                "naive_baseline": {
                    "long_seq_tok_per_s": naive_base["profiles"]["long_seq"]["steady_tok_per_s"],
                    "update_heavy_tok_per_s": naive_base["profiles"]["update_heavy"]["steady_tok_per_s"],
                    "geomean_tok_per_s": naive_base["geomean_steady_tok_per_s"],
                    "long_seq_step_ms": naive_base["profiles"]["long_seq"]["step_time_ms"],
                    "update_heavy_step_ms": naive_base["profiles"]["update_heavy"]["step_time_ms"],
                    "long_seq_peak_gib": naive_base["profiles"]["long_seq"]["peak_allocated_gib"],
                    "update_heavy_peak_gib": naive_base["profiles"]["update_heavy"]["peak_allocated_gib"],
                },
                "strong_baseline": {
                    "long_seq_tok_per_s": strong_base["profiles"]["long_seq"]["steady_tok_per_s"],
                    "update_heavy_tok_per_s": strong_base["profiles"]["update_heavy"]["steady_tok_per_s"],
                    "geomean_tok_per_s": strong_base["geomean_steady_tok_per_s"],
                    "long_seq_step_ms": strong_base["profiles"]["long_seq"]["step_time_ms"],
                    "update_heavy_step_ms": strong_base["profiles"]["update_heavy"]["step_time_ms"],
                    "long_seq_peak_gib": strong_base["profiles"]["long_seq"]["peak_allocated_gib"],
                    "update_heavy_peak_gib": strong_base["profiles"]["update_heavy"]["peak_allocated_gib"],
                },
                "winner": {
                    "long_seq_tok_per_s": incumbent["profiles"]["long_seq"]["steady_tok_per_s"],
                    "update_heavy_tok_per_s": incumbent["profiles"]["update_heavy"]["steady_tok_per_s"],
                    "geomean_tok_per_s": incumbent["geomean_steady_tok_per_s"],
                    "long_seq_step_ms": incumbent["profiles"]["long_seq"]["step_time_ms"],
                    "update_heavy_step_ms": incumbent["profiles"]["update_heavy"]["step_time_ms"],
                    "long_seq_peak_gib": incumbent["profiles"]["long_seq"]["peak_allocated_gib"],
                    "update_heavy_peak_gib": incumbent["profiles"]["update_heavy"]["peak_allocated_gib"],
                    "long_seq_comm_overlap_ratio": incumbent["profiles"]["long_seq"]["comm_overlap_ratio"],
                    "update_heavy_comm_overlap_ratio": incumbent["profiles"]["update_heavy"]["comm_overlap_ratio"],
                },
                "speedup_vs_naive": incumbent["speedup_vs_naive"],
                "speedup_vs_strong": incumbent["speedup_vs_strong"],
            },
            "full_depth_36l": full_depth_block,
            "numerical_gate_cpu_fp64": {
                "positive": num_gate_pos,
                "negative_corruption_control": {
                    **num_gate_neg,
                    "corrupt_rejected": num_gate_neg_rejected,
                },
                "passed": bool(num_gate_pos["passed"] and num_gate_neg_rejected),
            },
            "fresh_step_31_gate": {
                "passed": fresh_31_report["passed"],
                "long_seq_loss_diff": fresh_31_report["profiles"]["long_seq"]["resume_loss_diff"],
                "long_seq_param_diff": fresh_31_report["profiles"]["long_seq"]["resume_param_diff"],
                "update_heavy_loss_diff": fresh_31_report["profiles"]["update_heavy"]["resume_loss_diff"],
                "update_heavy_param_diff": fresh_31_report["profiles"]["update_heavy"]["resume_param_diff"],
                "missing_opt_state_rejected": fresh_31_report["negative_controls"]["missing_optimizer_state"]["defect_rejected"],
                "missing_fp32_master_rejected": fresh_31_report["negative_controls"]["missing_fp32_master_shards"]["defect_rejected"],
            },
            "files": {
                "summary": "summary.json",
                "generations": "generations.json",
                "ablations": "ablations.json",
                "fresh_step_31": "fresh_step_31.json",
                "long_seq_baseline_trace": "long_seq_baseline_trace.json",
                "long_seq_winner_trace": "long_seq_winner_trace.json",
                "update_heavy_baseline_trace": "update_heavy_baseline_trace.json",
                "update_heavy_winner_trace": "update_heavy_winner_trace.json",
            },
        }
    )

    if target_dir is not None:
        atomic_write_json(target_dir / "summary.json", allowed_root, summary_payload)
        atomic_write_json(target_dir / "generations.json", allowed_root, generations_payload)
        atomic_write_json(target_dir / "ablations.json", allowed_root, ablations_payload)
        atomic_write_json(target_dir / "fresh_step_31.json", allowed_root, fresh_31_report)

    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run AscendInfraBench T06 OpenBuild V1.5 RSI Campaign")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="agents/v44_pretrain_t01_t06/results/T06",
        help="Output directory for T06 JSON results and Chrome traces",
    )
    parser.add_argument("--layers", type=int, default=36, help="Transformer depth (default 36 = 4.02B)")
    parser.add_argument("--steps", type=int, default=2, help="Profiled steady-state virtual steps")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_t06_rsi_campaign(
        args.out_dir,
        layers=args.layers,
        steps=args.steps,
        run_ablations=True,
    )
    print(
        json.dumps(
            {
                "passed": summary["passed"],
                "layers": summary["layers"],
                "param_count": summary["param_count"],
                "winner": summary["winner_recipe_id"],
                "speedup_vs_naive": summary["metrics"]["speedup_vs_naive"],
                "speedup_vs_strong": summary["metrics"]["speedup_vs_strong"],
                "numerical_gate_passed": summary["numerical_gate_cpu_fp64"]["passed"],
                "fresh_step_31_passed": summary["fresh_step_31_gate"]["passed"],
            },
            indent=2,
        )
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
