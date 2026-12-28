"""Analytical + calibrated hardware operator & HCCL lookup table for V1.5 virtual runtime.

Supports ``Ascend910B2`` (24 AIC / 48 AIV) and ``Ascend950DT_9582`` (32 AIC / 64 AIV)
with initial physical models for ``MatMul``, ``GroupedGEMM``, ``FA``, ``RMSNorm``,
``RoPE``, ``SwiGLU``, ``Elemwise``, and a ``Roofline`` fallback, plus HCCL collective
timing and round-trip Sim2Real V2 calibration persistence.

Calibration Input Format
------------------------
``HardwareOpLUT.calibrate_from_real_measurements(measurements, path=None)`` accepts either:

1. A sequence of sample dicts, or
2. An envelope dict ``{"level": "V2", "samples": [...]}`` (key ``"measurements"`` also accepted).

Each sample dict represents a hardware-measured V2 (or V3) operator or HCCL collective record::

    {
        "kind": "op" | "comm",          # optional ("hccl"/"collective" alias "comm"); inferred if omitted
        "name": "npu_rms_norm",         # required non-empty op, family, or collective name
        "measured_ms": 0.048,           # required finite float >= 0.0 (aliases: "latency_ms", "ms", "duration_ms")
        "level": "V2",                  # optional; if present must be "V2" or "V3" (virtual levels rejected)
        "verified_npu": True,           # optional; False is rejected
        "shapes": [[1024, 2560]],       # optional tensor shape list/tuple
        "dtype": "bfloat16",            # optional element dtype
        "flops": 0,                     # optional finite int >= 0
        "bytes_accessed": 10485760,     # optional finite int >= 0 (for kind="op")
        "nbytes": 16777216,             # optional finite int >= 0 (for kind="comm")
        "ranks": [0, 1],                # optional participant ranks list/tuple (for kind="comm")
        "uncalibrated_ms": 0.0,         # optional uncalibrated collective baseline duration_ms
    }

All numeric measurements must be non-boolean, finite, and non-negative. When ``path`` is
supplied, the calibrated LUT state is written as canonical UTF-8 JSON and can be restored
identically via ``HardwareOpLUT.load(path)``.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from autotango.training.storage import safe_payload

from .contracts import VirtualCommEvent, VirtualOpEvent

LUT_SCHEMA = "autotango.vr.op_lut.v1"

OP_FAMILIES: Tuple[str, ...] = (
    "MatMul",
    "GroupedGEMM",
    "FA",
    "RMSNorm",
    "RoPE",
    "SwiGLU",
    "Elemwise",
    "Roofline",
)
# Preserve the public v4.2 calibration catalogue. These additional models
# have independent calibration keys, including on persistence and reload.
ALL_OP_FAMILIES = OP_FAMILIES + ("Convolution", "ShortConv_SSM", "UnfusedSDPA")
_FAMILY_BY_LOWER: Dict[str, str] = {fam.lower(): fam for fam in ALL_OP_FAMILIES}


@dataclass(frozen=True)
class _ArchSpec:
    canonical_arch: str
    aic_cores: int
    aiv_cores: int
    cube_bf16_tflops: float
    vector_fp32_tflops: float
    hbm_bw_gbps: float
    single_wave_launch_ms: float
    full_grid_launch_ms: float
    view_metadata_ms: float
    cube_knee_flops: float
    hbm_knee_bytes: float
    hccl_alpha_ms: float
    hccl_bw_gbps: float
    comm_scale_vs_910b2: float
    matmul_eff: float
    gmm_eff: float
    fa_cube_eff: float
    fa_vec_eff: float
    rmsnorm_bw_eff: float
    rope_bw_eff: float
    swiglu_bw_eff: float
    elemwise_bw_eff: float
    roofline_comp_eff: float
    roofline_bw_eff: float


_ASCEND_910B2 = _ArchSpec(
    canonical_arch="Ascend910B2",
    aic_cores=24,
    aiv_cores=48,
    cube_bf16_tflops=320.0,
    vector_fp32_tflops=24.0,
    hbm_bw_gbps=1600.0,
    single_wave_launch_ms=0.0022,
    full_grid_launch_ms=0.0085,
    view_metadata_ms=0.00015,
    cube_knee_flops=64.0e6,
    hbm_knee_bytes=512.0 * 1024.0,
    hccl_alpha_ms=0.0015,
    hccl_bw_gbps=100.0,
    comm_scale_vs_910b2=1.0,
    matmul_eff=0.76,
    gmm_eff=0.72,
    fa_cube_eff=0.74,
    fa_vec_eff=0.68,
    rmsnorm_bw_eff=0.78,
    rope_bw_eff=0.76,
    swiglu_bw_eff=0.80,
    elemwise_bw_eff=0.68,
    roofline_comp_eff=0.62,
    roofline_bw_eff=0.65,
)

_ASCEND_950DT = _ArchSpec(
    canonical_arch="Ascend950DT_9582",
    aic_cores=32,
    aiv_cores=64,
    cube_bf16_tflops=432.0,
    vector_fp32_tflops=48.0,
    hbm_bw_gbps=3200.0,
    single_wave_launch_ms=0.00105,
    full_grid_launch_ms=0.0065,
    view_metadata_ms=0.00010,
    cube_knee_flops=48.0e6,
    hbm_knee_bytes=384.0 * 1024.0,
    hccl_alpha_ms=0.0006,
    hccl_bw_gbps=360.0,
    comm_scale_vs_910b2=100.0 / 360.0,
    matmul_eff=0.82,
    gmm_eff=0.79,
    fa_cube_eff=0.81,
    fa_vec_eff=0.76,
    rmsnorm_bw_eff=0.84,
    rope_bw_eff=0.83,
    swiglu_bw_eff=0.86,
    elemwise_bw_eff=0.75,
    roofline_comp_eff=0.70,
    roofline_bw_eff=0.73,
)

_ARCH_ALIASES: Dict[str, _ArchSpec] = {
    "ASCEND910B2": _ASCEND_910B2,
    "910B2": _ASCEND_910B2,
    "ASCEND_910B2": _ASCEND_910B2,
    "ASCEND910_9382": _ASCEND_910B2,
    "ASCEND950DT_9582": _ASCEND_950DT,
    "ASCEND950DT": _ASCEND_950DT,
    "ASCEND_950DT": _ASCEND_950DT,
    "950DT": _ASCEND_950DT,
}

_VIEW_STEMS = frozenset({
    "view",
    "_unsafe_view",
    "view_as",
    "reshape",
    "_reshape_alias",
    "transpose",
    "permute",
    "t",
    "unsqueeze",
    "squeeze",
    "expand",
    "as_strided",
    "alias",
    "detach",
    "narrow",
    "select",
    "slice",
    "split",
    "split_with_sizes",
    "chunk",
    "unbind",
})

_MATMUL_STEMS = frozenset({
    "matmul",
    "mm",
    "bmm",
    "addmm",
    "baddbmm",
    "addbmm",
    "linear",
    "gemm",
    "dot",
    "mv",
    "einsum",
    "scaled_mm",
    "_scaled_mm",
    "npu_all_gather_base_mm",
    "npu_mm_reduce_scatter_base",
    "all_gather_base_mm",
    "mm_reduce_scatter_base",
    "mm_backward",
    "bmm_backward",
    "linear_backward",
    "matmul_backward",
})

_ELEMWISE_STEMS = frozenset({
    "elemwise",
    "elementwise",
    "pointwise",
    "add",
    "sub",
    "mul",
    "div",
    "true_divide",
    "floor_divide",
    "remainder",
    "fmod",
    "pow",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "sqrt",
    "rsqrt",
    "sin",
    "cos",
    "tan",
    "tanh",
    "tanh_backward",
    "sigmoid",
    "sigmoid_backward",
    "silu",
    "silu_backward",
    "gelu",
    "gelu_backward",
    "relu",
    "leaky_relu",
    "elu",
    "softplus",
    "neg",
    "abs",
    "sign",
    "floor",
    "ceil",
    "round",
    "trunc",
    "reciprocal",
    "clamp",
    "clamp_min",
    "clamp_max",
    "minimum",
    "maximum",
    "where",
    "masked_fill",
    "masked_select",
    "dropout",
    "native_dropout",
    "native_dropout_backward",
    "softmax",
    "_softmax",
    "_softmax_backward_data",
    "log_softmax",
    "_log_softmax",
    "_log_softmax_backward_data",
    "cross_entropy",
    "cross_entropy_loss",
    "nll_loss",
    "nll_loss_forward",
    "nll_loss_backward",
    "mse_loss",
    "sum",
    "mean",
    "prod",
    "amax",
    "amin",
    "max",
    "min",
    "argmax",
    "argmin",
    "var",
    "std",
    "norm",
    "linalg_vector_norm",
    "cat",
    "concat",
    "stack",
    "hstack",
    "vstack",
    "index",
    "index_select",
    "index_put",
    "index_add",
    "index_copy",
    "gather",
    "scatter",
    "scatter_add",
    "scatter_reduce",
    "embedding",
    "embedding_dense_backward",
    "copy",
    "clone",
    "contiguous",
    "to",
    "_to_copy",
    "type_as",
    "cast",
    "npu_dtype_cast",
    "fill",
    "zero",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "empty",
    "empty_like",
    "empty_strided",
    "arange",
    "linspace",
    "triu",
    "tril",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "logical_and",
    "logical_or",
    "logical_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_not",
    "isnan",
    "isinf",
    "isfinite",
    "nan_to_num",
    "lerp",
    "addcmul",
    "addcdiv",
    "_foreach_add",
    "_foreach_mul",
    "_foreach_div",
    "_foreach_lerp",
    "_foreach_norm",
    "_fused_adam",
    "_fused_adamw",
    "adam",
    "adamw",
    "topk",
    "sort",
    "argsort",
    "cumsum",
    "nonzero",
    "repeat",
    "repeat_interleave",
    "pad",
    "constant_pad_nd",
})

_COLLECTIVE_KEYWORDS = (
    "all_reduce",
    "allreduce",
    "all_gather",
    "allgather",
    "reduce_scatter",
    "reducescatter",
    "all_to_all",
    "alltoall",
    "broadcast",
    "barrier",
    "isend",
    "irecv",
    "send",
    "recv",
    "p2p",
    "reduce",
)


def resolve_arch_name(arch: str) -> str:
    """Resolve short or target architecture string to canonical HardwareOpLUT arch name."""
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError("arch must be a non-empty string")
    spec = _ARCH_ALIASES.get(arch.strip().upper())
    if spec is None:
        raise ValueError(
            f"Unsupported Ascend architecture {arch!r}; expected Ascend910B2 or Ascend950DT_9582"
        )
    return spec.canonical_arch


def _size_bucket(work_metric: int) -> str:
    if work_metric <= 0:
        return "0B"
    if work_metric <= 65_536:
        return "le64K"
    if work_metric <= 1_048_576:
        return "le1M"
    if work_metric <= 16_777_216:
        return "le16M"
    if work_metric <= 268_435_456:
        return "le256M"
    return "gt256M"


def _normalize_op_stem(name: str) -> str:
    raw = name.strip().lower().replace("::", ".")
    for prefix in ("torch.ops.npu.", "torch.ops.aten.", "torch_npu.", "aten.", "npu.", "ops."):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    stem = raw.split(".", 1)[0]
    if stem.endswith("_") and stem[:-1] in (_ELEMWISE_STEMS | _VIEW_STEMS):
        stem = stem[:-1]
    return stem


def _normalize_comm_kind(name: str) -> str:
    low = name.strip().lower().replace("::", ".").replace("-", "_")
    if "all_to_all" in low or "alltoall" in low:
        return "all_to_all"
    if "reduce_scatter" in low or "reducescatter" in low:
        return "reduce_scatter"
    if "all_gather" in low or "allgather" in low:
        return "all_gather"
    if "all_reduce" in low or "allreduce" in low:
        return "all_reduce"
    if "broadcast" in low:
        return "broadcast"
    if "barrier" in low:
        return "barrier"
    if any(k in low for k in ("isend", "irecv", "send", "recv", "p2p")):
        return "p2p"
    if "reduce" in low:
        return "reduce"
    return low or "collective"


def _dtype_info(dtype: str) -> Tuple[int, float]:
    """Return ``(element_bytes, cube_rate_multiplier)`` for ``dtype``."""
    low = (dtype or "float32").strip().lower()
    if any(k in low for k in ("float8", "fp8", "int8", "uint8", "bool")):
        return 1, 1.6
    if any(k in low for k in ("bfloat16", "bf16", "float16", "fp16", "half")):
        return 2, 1.0
    if "int16" in low:
        return 2, 1.0
    if any(k in low for k in ("float64", "fp64", "double", "int64", "long")):
        return 8, 0.15
    return 4, 0.45


def _numel(shape: Sequence[int]) -> int:
    prod = 1
    for dim in shape:
        d = int(dim)
        if d < 0:
            return 0
        prod *= d
    return prod


def _validate_nonneg_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a non-boolean number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")
    return fval


def _validate_nonneg_int(value: Any, field_name: str) -> int:
    fval = _validate_nonneg_finite_number(value, field_name)
    if not isinstance(value, int) and not fval.is_integer():
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")
    return int(fval)


def _parse_shapes(raw_shapes: Any) -> Tuple[Tuple[int, ...], ...]:
    if raw_shapes is None:
        return ()
    if not isinstance(raw_shapes, Sequence) or isinstance(raw_shapes, (str, bytes)):
        raise ValueError("shapes must be a sequence of dimension sequences")
    parsed: List[Tuple[int, ...]] = []
    for item in raw_shapes:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)):
            raise ValueError("each shape must be a sequence of non-negative integers")
        parsed.append(tuple(_validate_nonneg_int(d, "shape_dim") for d in item))
    return tuple(parsed)


class HardwareOpLUT:
    """Analytical + Sim2Real calibrated operator and HCCL collective lookup table."""

    def __init__(self, arch: str = "Ascend910B2") -> None:
        canonical = resolve_arch_name(arch)
        self._spec: _ArchSpec = _ARCH_ALIASES[canonical.upper()]
        self.arch: str = self._spec.canonical_arch
        # Calibration tables populated solely by validated V2/V3 measurements.
        self._op_bucket_scales: Dict[str, float] = {}
        self._op_scales: Dict[str, float] = {}
        self._family_scales: Dict[str, float] = {}
        self._op_fixed_ms: Dict[str, float] = {}
        self._comm_bucket_scales: Dict[str, float] = {}
        self._comm_scales: Dict[str, float] = {}
        self._comm_fixed_ms: Dict[str, float] = {}
        self._comm_curves: Dict[Tuple[str, int], List[Tuple[int, float]]] = {}
        self._calibrated_samples: int = 0

    @classmethod
    def for_arch(cls, arch: str, *, calibrated: bool = False) -> HardwareOpLUT:
        """Use analytical priors unless the caller opts into a matching V2 asset."""
        canonical = resolve_arch_name(arch)
        if not calibrated:
            return cls(canonical)
        if canonical != "Ascend910B2":
            raise FileNotFoundError(f"No packaged V2 calibration for {canonical}")
        directory = Path(__file__).resolve().parents[2] / "assets" / "training" / "calibration"
        lut = cls.load(directory / "ascend910b2_v2_lut.json")
        if lut.arch != canonical or not lut._calibrated_samples:
            raise ValueError(f"Missing or mismatched calibration for {canonical}")
        return lut

    @staticmethod
    def classify_op(name: str) -> str:
        """Map an ATen, ``torch_npu``, or canonical op name to a LUT family."""
        if not name:
            return "Roofline"
        low = name.strip().lower()
        if low in _FAMILY_BY_LOWER:
            return _FAMILY_BY_LOWER[low]
        stem = _normalize_op_stem(low)
        if stem in _FAMILY_BY_LOWER:
            return _FAMILY_BY_LOWER[stem]
        if stem.startswith("npu_causal_conv1d"):
            return "ShortConv_SSM"
        if stem.lstrip("_").startswith("convolution"):
            return "Convolution"
        if "scaled_dot_product" in stem or ("attention" in stem and "for_cpu" in stem):
            return "UnfusedSDPA"
        if any(k in low for k in ("grouped_matmul", "grouped_gemm", "megamoe", "moe_gmm")) or stem == "gmm":
            return "GroupedGEMM"
        if any(
            k in low
            for k in (
                "fusion_attention",
                "flash_attention",
                "flash_attn",
                "varlen_attn",
                "thd_attn",
                "thd_attention",
                "prompt_flash_attention",
                "incre_flash_attention",
            )
        ) or stem in ("fa", "sdpa", "fused_attention"):
            return "FA"
        if any(k in low for k in ("rms_norm", "rmsnorm", "layer_norm", "layernorm")):
            return "RMSNorm"
        if "rotary" in low or "rope" in low:
            return "RoPE"
        if any(k in low for k in ("swiglu", "geglu", "silu_and_mul")) or stem == "glu":
            return "SwiGLU"
        if stem in _MATMUL_STEMS or any(
            k in low for k in ("matmul", "gemm", "all_gather_base_mm", "mm_reduce_scatter_base", "addmm", "baddbmm")
        ):
            return "MatMul"
        if stem in _VIEW_STEMS or stem in _ELEMWISE_STEMS or any(
            k in low for k in ("softmax", "dropout", "cross_entropy", "elemwise", "elementwise", "adam")
        ):
            return "Elemwise"
        return "Roofline"

    def _infer_work(self, family: str, event: VirtualOpEvent, elem_bytes: int) -> Tuple[int, int]:
        """Return ``(flops, bytes_accessed)``, inferring missing values from ``event.shapes``."""
        flops = max(0, int(event.flops))
        nbytes = max(0, int(event.bytes_accessed))
        shapes = event.shapes
        if (flops > 0 and nbytes > 0) or not shapes:
            return flops, nbytes

        low_name = event.name.lower()
        is_bwd = "backward" in low_name or "grad" in low_name or "bwd" in low_name

        if family in ("Convolution", "ShortConv_SSM"):
            # Shape-only records lack stride/padding. Assume same spatial
            # extent. Dispatch records carry exact output sizes via FLOPs.
            fused = family == "ShortConv_SSM"
            index = 2 if is_bwd else 1
            w = shapes[index] if len(shapes) > index else ()
            x = shapes[0]
            out = _numel(x)
            if not fused and not is_bwd and len(x) >= 3 and w:
                out = x[0] * w[0] * _numel(x[2:])
            taps = (w[-1] if fused else _numel(w[1:])) if w else 1
            flops = flops or (4 if is_bwd else 2) * out * taps
            nbytes = nbytes or elem_bytes * (sum(map(_numel, shapes)) +
                                              (sum(map(_numel, shapes[1:])) if is_bwd else out))
        elif family == "UnfusedSDPA":
            # CPU SDPA is a proxy for math attention. Backward starts with dO.
            offset = int(is_bwd and len(shapes) >= 4)
            q = shapes[offset]
            k = shapes[offset + 1] if len(shapes) > offset + 1 else q
            if len(q) >= 2 and len(k) >= 2:
                scores = _numel(q[:-1]) * k[-2]
                flops = flops or (8 if is_bwd else 4) * scores * q[-1]
                # Score and probability matrices each written and read.
                io = nbytes or elem_bytes * (_numel(q) + _numel(k)) * (4 if is_bwd else 2)
                nbytes = io + (8 if is_bwd else 4) * scores * elem_bytes
        elif family == "MatMul":
            s0 = shapes[0]
            s1 = shapes[1] if len(shapes) >= 2 else s0
            if s0 and len(s1) >= 2:
                k = max(1, s0[-1])
                m = _numel(s0[:-1]) if len(s0) > 1 else 1
                n = s1[-1] if s1[-2] == k else (s1[-2] if s1[-1] == k else s1[-1])
                if len(s1) > 2 and len(s0) == 2:
                    m *= max(1, _numel(s1[:-2]))
                if flops == 0:
                    flops = 2 * m * k * n
                if nbytes == 0:
                    nbytes = elem_bytes * (m * k + k * n + m * n)
            else:
                elems = sum(_numel(s) for s in shapes)
                if flops == 0:
                    flops = 2 * elems
                if nbytes == 0:
                    nbytes = elem_bytes * max(elems, 1) * 2
        elif family == "GroupedGEMM":
            s0 = shapes[0]
            s1 = shapes[1] if len(shapes) >= 2 else s0
            tokens = _numel(s0[:-1]) if len(s0) >= 2 else _numel(s0)
            k = s0[-1] if s0 else 1
            if len(s1) >= 3:
                experts = max(1, s1[0])
                n = s1[2] if s1[1] == k else s1[1]
            elif len(s1) == 2:
                experts = max(1, len(shapes) - 1)
                n = s1[1] if s1[0] == k else s1[0]
            else:
                experts, n = 1, k
            if flops == 0:
                flops = 2 * tokens * k * n
            if nbytes == 0:
                nbytes = elem_bytes * (tokens * k + experts * k * n + tokens * n)
        elif family == "FA":
            q = shapes[0]
            k_sh = shapes[1] if len(shapes) >= 2 else q
            if len(q) == 4:
                b, d = q[0], q[3]
                if len(k_sh) == 4 and q[1] == k_sh[1] and q[2] != k_sh[2]:
                    h, s_q, s_kv = q[1], q[2], k_sh[2]
                elif len(k_sh) == 4 and q[2] == k_sh[2] and q[1] != k_sh[1]:
                    s_q, s_kv, h = q[1], k_sh[1], q[2]
                else:
                    h = min(q[1], q[2])
                    s_q = max(q[1], q[2])
                    s_kv = max(k_sh[1], k_sh[2]) if len(k_sh) == 4 else s_q
                base_flops = 4 * b * h * s_q * s_kv * d
                base_bytes = elem_bytes * b * h * d * (2 * s_q + 2 * s_kv)
            elif len(q) == 3:
                t_q, h, d = q[0], q[1], q[2]
                t_kv = k_sh[0] if k_sh else t_q
                base_flops = 4 * t_q * t_kv * h * d
                base_bytes = elem_bytes * h * d * (2 * t_q + 2 * t_kv)
            else:
                elems = _numel(q)
                base_flops = 4 * elems * max(1, q[-1] if q else 64)
                base_bytes = elem_bytes * elems * 4
            if flops == 0:
                flops = int(base_flops * (2.5 if is_bwd else 1.0))
            if nbytes == 0:
                nbytes = int(base_bytes * (2.0 if is_bwd else 1.0))
        elif family == "RMSNorm":
            elems = _numel(shapes[0])
            if flops == 0:
                flops = elems * (9 if is_bwd else 5)
            if nbytes == 0:
                nbytes = elem_bytes * elems * (3 if is_bwd else 2)
        elif family == "RoPE":
            elems = _numel(shapes[0])
            if flops == 0:
                flops = elems * 6
            if nbytes == 0:
                nbytes = elem_bytes * elems * 2
        elif family == "SwiGLU":
            elems = _numel(shapes[0])
            if len(shapes) >= 2 and shapes[1] == shapes[0]:
                out_elems = elems
                rw_elems = elems * (4 if is_bwd else 3)
            else:
                out_elems = max(1, elems // 2) if elems > 0 else 0
                rw_elems = elems + out_elems * (2 if is_bwd else 1)
            if flops == 0:
                flops = out_elems * (8 if is_bwd else 5)
            if nbytes == 0:
                nbytes = elem_bytes * rw_elems
        else:
            total_elems = sum(_numel(s) for s in shapes)
            first_elems = _numel(shapes[0])
            if flops == 0:
                flops = first_elems
            if nbytes == 0:
                nbytes = elem_bytes * (total_elems if len(shapes) >= 2 else 2 * first_elems)
        return flops, nbytes

    def _cube_ms(self, flops: float, base_eff: float, dtype_mult: float) -> float:
        if flops <= 0.0:
            return 0.0
        sp = self._spec
        occ = 0.35 + 0.65 * (flops / (flops + sp.cube_knee_flops))
        rate_per_ms = sp.cube_bf16_tflops * 1.0e9 * dtype_mult * base_eff * occ
        return flops / rate_per_ms

    def _vector_ms(self, flops: float, base_eff: float) -> float:
        if flops <= 0.0:
            return 0.0
        rate_per_ms = self._spec.vector_fp32_tflops * 1.0e9 * base_eff
        return flops / rate_per_ms

    def _hbm_ms(self, nbytes: float, base_eff: float) -> float:
        if nbytes <= 0.0:
            return 0.0
        sp = self._spec
        occ = 0.45 + 0.55 * (nbytes / (nbytes + sp.hbm_knee_bytes))
        bw_per_ms = sp.hbm_bw_gbps * 1.0e6 * base_eff * occ
        return nbytes / bw_per_ms

    @staticmethod
    def _pipe_combine(primary_ms: float, secondary_ms: float, tail_overlap: float = 0.18) -> float:
        hi = max(primary_ms, secondary_ms)
        lo = min(primary_ms, secondary_ms)
        return hi + tail_overlap * lo

    def _launch_for_bytes(self, nbytes: int, full_mult: float = 1.0) -> float:
        sp = self._spec
        if nbytes <= 65_536:
            return sp.single_wave_launch_ms * full_mult
        return sp.full_grid_launch_ms * full_mult

    def _base_estimate_ms(self, event: VirtualOpEvent) -> float:
        sp = self._spec
        stem = _normalize_op_stem(event.name)
        family = self.classify_op(event.name)
        if family == "Elemwise" and stem in _VIEW_STEMS and event.flops <= 0:
            return sp.view_metadata_ms

        elem_bytes, dtype_mult = _dtype_info(event.dtype)
        flops, nbytes = self._infer_work(family, event, elem_bytes)

        if family == "MatMul":
            # MC2 collective latency is emitted via VirtualCommEvent in VR1;
            # estimate_ms models only the Cube + HBM GEMM slice to avoid double counting.
            t_comp = self._cube_ms(float(flops), sp.matmul_eff, dtype_mult)
            t_mem = self._hbm_ms(float(nbytes), sp.matmul_eff)
            ms = self._launch_for_bytes(nbytes, 1.0) + self._pipe_combine(t_comp, t_mem, 0.15)
        elif family == "GroupedGEMM":
            t_comp = self._cube_ms(float(flops), sp.gmm_eff, dtype_mult)
            t_mem = self._hbm_ms(float(nbytes), sp.gmm_eff)
            ms = self._launch_for_bytes(nbytes, 1.35) + self._pipe_combine(t_comp, t_mem, 0.20)
        elif family in ("Convolution", "ShortConv_SSM"):
            # Sliding windows reuse taps in local memory. Dense channel
            # contractions use Cube, depthwise short kernels use Vector.
            idx = 2 if "backward" in stem else 1
            w = event.shapes[idx] if len(event.shapes) > idx else ()
            fused = family == "ShortConv_SSM"
            vector = fused or (len(w) >= 2 and w[1] == 1)
            eff = sp.elemwise_bw_eff if fused else sp.roofline_bw_eff
            compute = (self._vector_ms(flops, eff) if vector else
                       self._cube_ms(flops, sp.matmul_eff, dtype_mult))
            ms = self._launch_for_bytes(nbytes) + self._pipe_combine(compute, self._hbm_ms(nbytes, eff))
        elif family == "UnfusedSDPA":
            launches = 6 if "backward" in stem else 3
            ms = launches * self._launch_for_bytes(nbytes) + max(
                self._cube_ms(flops, sp.matmul_eff, dtype_mult), self._hbm_ms(nbytes, sp.elemwise_bw_eff))
        elif family == "FA":
            # Ascend MIX_CV async ping-pong: AIC executes QK^T & PV GEMMs while AIV streams online softmax.
            cube_flops = 0.88 * float(flops)
            vec_flops = 0.12 * float(flops)
            t_cube = self._cube_ms(cube_flops, sp.fa_cube_eff, dtype_mult)
            t_vec = self._vector_ms(vec_flops, sp.fa_vec_eff)
            t_compute = self._pipe_combine(t_cube, t_vec, 0.22)
            t_mem = self._hbm_ms(float(nbytes), sp.fa_cube_eff)
            ms = self._launch_for_bytes(nbytes, 1.25) + self._pipe_combine(t_compute, t_mem, 0.16)
        elif family == "RMSNorm":
            t_vec = self._vector_ms(float(flops), sp.rmsnorm_bw_eff)
            t_mem = self._hbm_ms(float(nbytes), sp.rmsnorm_bw_eff)
            ms = self._launch_for_bytes(nbytes, 0.90) + self._pipe_combine(t_mem, t_vec, 0.12)
        elif family == "RoPE":
            t_vec = self._vector_ms(float(flops), sp.rope_bw_eff)
            t_mem = self._hbm_ms(float(nbytes), sp.rope_bw_eff)
            ms = self._launch_for_bytes(nbytes, 0.90) + self._pipe_combine(t_mem, t_vec, 0.15)
        elif family == "SwiGLU":
            t_vec = self._vector_ms(float(flops), sp.swiglu_bw_eff)
            t_mem = self._hbm_ms(float(nbytes), sp.swiglu_bw_eff)
            ms = self._launch_for_bytes(nbytes, 0.90) + self._pipe_combine(t_mem, t_vec, 0.14)
        elif family == "Elemwise":
            t_vec = self._vector_ms(float(flops), sp.elemwise_bw_eff)
            t_mem = self._hbm_ms(float(nbytes), sp.elemwise_bw_eff)
            ms = self._launch_for_bytes(nbytes, 1.0) + self._pipe_combine(t_mem, t_vec, 0.20)
        else:
            # Roofline fallback: max(compute_roof, memory_roof) selecting Cube vs Vector by arithmetic intensity.
            ai = float(flops) / max(1.0, float(nbytes))
            if ai >= 24.0:
                t_comp = self._cube_ms(float(flops), sp.roofline_comp_eff, dtype_mult)
            else:
                t_comp = self._vector_ms(float(flops), sp.roofline_comp_eff)
            t_mem = self._hbm_ms(float(nbytes), sp.roofline_bw_eff)
            ms = self._launch_for_bytes(nbytes, 1.1) + max(t_comp, t_mem)

        if event.fusion == "silent_eager_fallback":
            # Eager fallback decomposes fused kernels into multiple launches & extra HBM materialization.
            extra_mem = self._hbm_ms(float(nbytes) * 1.25, sp.elemwise_bw_eff)
            ms = ms + 2.5 * sp.full_grid_launch_ms + extra_mem
        return max(0.0, float(ms))

    def estimate_ms(self, event: VirtualOpEvent) -> float:
        """Estimate single-rank NPU execution duration in milliseconds for ``event``."""
        stem = _normalize_op_stem(event.name)
        family = self.classify_op(event.name)
        elem_bytes, _ = _dtype_info(event.dtype)
        flops, nbytes = self._infer_work(family, event, elem_bytes)
        work_key = nbytes if nbytes > 0 else flops

        if work_key == 0 and not event.shapes and stem in self._op_fixed_ms:
            return self._op_fixed_ms[stem]

        base = self._base_estimate_ms(event)
        bkey = f"{stem}|{_size_bucket(work_key)}"
        if bkey in self._op_bucket_scales:
            return base * self._op_bucket_scales[bkey]
        if stem in self._op_scales:
            return base * self._op_scales[stem]
        if family in self._family_scales:
            return base * self._family_scales[family]
        return base

    def _analytic_comm_ms(self, event: VirtualCommEvent) -> float:
        sp = self._spec
        kind = _normalize_comm_kind(event.name)
        nranks = len(event.ranks) if event.ranks else 2
        if nranks <= 1 and kind != "p2p":
            return 0.0
        n = max(2, nranks)
        nbytes = max(0, int(event.nbytes))
        bw_bytes_per_ms = sp.hccl_bw_gbps * 1.0e6

        if kind == "barrier":
            return sp.hccl_alpha_ms * max(1.0, math.ceil(math.log2(n)) * 2.0)
        if kind == "all_reduce":
            steps = max(1, 2 * (n - 1))
            vol = nbytes * 2.0 * (n - 1) / n
            return sp.hccl_alpha_ms * min(steps, 16) + vol / bw_bytes_per_ms
        if kind in ("all_gather", "reduce_scatter"):
            steps = max(1, n - 1)
            vol = nbytes * (n - 1) / n
            return sp.hccl_alpha_ms * min(steps, 12) + vol / bw_bytes_per_ms
        if kind == "all_to_all":
            vol = nbytes * (n - 1) / n
            return sp.hccl_alpha_ms * min(n, 16) + (1.15 * vol) / bw_bytes_per_ms
        if kind in ("broadcast", "reduce"):
            hops = max(1.0, math.ceil(math.log2(n)))
            return sp.hccl_alpha_ms * hops + nbytes / bw_bytes_per_ms
        # Point-to-point send/recv or generic collective.
        return sp.hccl_alpha_ms + nbytes / bw_bytes_per_ms

    def _base_comm_ms(self, event: VirtualCommEvent) -> float:
        if event.duration_ms > 0.0:
            if not math.isfinite(event.duration_ms):
                raise ValueError("VirtualCommEvent.duration_ms must be finite")
            return float(event.duration_ms) * self._spec.comm_scale_vs_910b2
        return self._analytic_comm_ms(event)

    def _index_comm_samples(self) -> None:
        self._comm_curves.clear()
        for key, ms in self._comm_fixed_ms.items():
            fields = key.split("|")
            if len(fields) == 3 and fields[1].isdecimal() and fields[2].isdecimal():
                size = int(fields[2])
                if size > 0:
                    self._comm_curves.setdefault((fields[0], int(fields[1])), []).append((size, ms))
        for points in self._comm_curves.values():
            points.sort()

    def comm_ms(self, event: VirtualCommEvent) -> float:
        """Estimate HCCL collective duration in milliseconds for ``event``."""
        kind = _normalize_comm_kind(event.name)
        nbytes = max(0, int(event.nbytes))
        if nbytes == 0 and event.duration_ms <= 0.0 and kind in self._comm_fixed_ms:
            return self._comm_fixed_ms[kind]

        base = self._base_comm_ms(event)
        bkey = f"{kind}|{_size_bucket(nbytes)}"
        # FakeHCCL can supply a topology-dependent duration. Multiplying
        # this by a scale fitted against a different (analytic) prior would
        # count link costs twice. Use absolute measurements for this group.
        group = len(event.ranks) or 2
        points = self._comm_curves.get((kind, group))
        if points and nbytes:
            # Outside the measured range keep the endpoint payload rate.
            lo, ms_lo = points[0]
            if nbytes <= lo:
                return ms_lo * nbytes / lo
            for hi, ms_hi in points[1:]:
                if nbytes <= hi:
                    return ms_lo + (ms_hi - ms_lo) * (nbytes - lo) / (hi - lo)
                lo, ms_lo = hi, ms_hi
            return ms_lo * nbytes / lo
        if bkey in self._comm_bucket_scales:
            return base * self._comm_bucket_scales[bkey]
        if kind in self._comm_scales:
            return base * self._comm_scales[kind]
        return base

    def calibrate_from_real_measurements(
        self,
        measurements: Union[Sequence[Mapping[str, Any]], Mapping[str, Any]],
        path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Fit per-op, per-family, and HCCL collective scales from validated V2/V3 samples."""
        envelope_level: Optional[str] = None
        if isinstance(measurements, Mapping):
            if "level" in measurements and measurements["level"] is not None:
                envelope_level = str(measurements["level"])
                if envelope_level not in ("V2", "V3"):
                    raise ValueError(f"Calibration requires V2/V3 hardware samples, got {envelope_level!r}")
            if measurements.get("verified_npu") is False:
                raise ValueError("Virtual or unverified NPU samples cannot calibrate HardwareOpLUT")
            if "samples" in measurements:
                raw_list = measurements["samples"]
            elif "measurements" in measurements:
                raw_list = measurements["measurements"]
            else:
                raise ValueError("Measurement mapping must contain 'samples' or 'measurements' list")
        elif isinstance(measurements, Sequence) and not isinstance(measurements, (str, bytes)):
            raw_list = measurements
        else:
            raise ValueError("measurements must be a sequence of sample dicts or an envelope dict")

        if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)) or len(raw_list) == 0:
            raise ValueError("measurements must contain at least one V2/V3 sample")

        op_bucket_ratios: Dict[str, List[float]] = {}
        op_ratios: Dict[str, List[float]] = {}
        family_ratios: Dict[str, List[float]] = {}
        op_fixed: Dict[str, List[float]] = {}
        comm_bucket_ratios: Dict[str, List[float]] = {}
        comm_ratios: Dict[str, List[float]] = {}
        comm_fixed: Dict[str, List[float]] = {}

        for idx, sample in enumerate(raw_list):
            if not isinstance(sample, Mapping):
                raise ValueError(f"Sample at index {idx} must be a mapping")

            level = sample.get("level", envelope_level)
            if level is not None and str(level) not in ("V2", "V3"):
                raise ValueError(f"Sample {idx} has non-hardware level {level!r}; expected 'V2' or 'V3'")
            if sample.get("verified_npu") is False:
                raise ValueError(f"Sample {idx} has verified_npu=False")

            name_raw = sample.get("name") or sample.get("op") or sample.get("collective")
            if not isinstance(name_raw, str) or not name_raw.strip():
                raise ValueError(f"Sample {idx} missing non-empty 'name'")
            name = name_raw.strip()

            ms_key = next(
                (k for k in ("measured_ms", "latency_ms", "ms", "duration_ms") if k in sample),
                None,
            )
            if ms_key is None:
                raise ValueError(f"Sample {idx} ({name!r}) missing 'measured_ms'")
            measured_ms = _validate_nonneg_finite_number(sample[ms_key], ms_key)

            raw_kind = sample.get("kind")
            if raw_kind is not None:
                if not isinstance(raw_kind, str) or raw_kind.lower() not in (
                    "op",
                    "compute",
                    "comm",
                    "hccl",
                    "collective",
                ):
                    raise ValueError(f"Sample {idx} has unsupported kind {raw_kind!r}")
                is_comm = raw_kind.lower() in ("comm", "hccl", "collective")
            else:
                low_n = name.lower()
                is_comm = "nbytes" in sample or (
                    low_n not in _FAMILY_BY_LOWER
                    and _normalize_op_stem(low_n) not in _MATMUL_STEMS
                    and any(ck in low_n for ck in _COLLECTIVE_KEYWORDS)
                )

            if is_comm:
                nbytes = _validate_nonneg_int(sample.get("nbytes", 0), "nbytes")
                raw_ranks = sample.get("ranks")
                if raw_ranks is None:
                    ws = _validate_nonneg_int(sample.get("world_size", 2), "world_size")
                    ranks = tuple(range(max(1, ws)))
                else:
                    if not isinstance(raw_ranks, Sequence) or isinstance(raw_ranks, (str, bytes)):
                        raise ValueError(f"Sample {idx} 'ranks' must be a sequence of ints")
                    ranks = tuple(_validate_nonneg_int(r, "rank") for r in raw_ranks)
                uncal_ms = _validate_nonneg_finite_number(sample.get("uncalibrated_ms", 0.0), "uncalibrated_ms")
                ev_comm = VirtualCommEvent(
                    name=name,
                    ranks=ranks,
                    nbytes=nbytes,
                    duration_ms=uncal_ms,
                )
                kind_key = _normalize_comm_kind(name)
                base_ms = self._base_comm_ms(ev_comm)
                if nbytes == 0 and uncal_ms == 0.0 and kind_key != "barrier":
                    comm_fixed.setdefault(kind_key, []).append(measured_ms)
                elif base_ms > 0.0:
                    ratio = measured_ms / base_ms
                    comm_ratios.setdefault(kind_key, []).append(ratio)
                    comm_bucket_ratios.setdefault(f"{kind_key}|{_size_bucket(nbytes)}", []).append(ratio)
                    if nbytes and not uncal_ms:
                        key = f"{kind_key}|{len(ranks) or 2}|{nbytes}"
                        comm_fixed.setdefault(key, []).append(measured_ms)
                else:
                    comm_fixed.setdefault(kind_key, []).append(measured_ms)
            else:
                shapes = _parse_shapes(sample.get("shapes"))
                dtype = str(sample.get("dtype", "bfloat16"))
                flops = _validate_nonneg_int(sample.get("flops", 0), "flops")
                bytes_acc = _validate_nonneg_int(sample.get("bytes_accessed", 0), "bytes_accessed")
                ev_op = VirtualOpEvent(
                    name=name,
                    shapes=shapes,
                    dtype=dtype,
                    flops=flops,
                    bytes_accessed=bytes_acc,
                )
                stem = _normalize_op_stem(name)
                family = self.classify_op(name)
                elem_bytes, _ = _dtype_info(dtype)
                inf_flops, inf_bytes = self._infer_work(family, ev_op, elem_bytes)
                work_key = inf_bytes if inf_bytes > 0 else inf_flops

                if work_key == 0 and not shapes:
                    op_fixed.setdefault(stem, []).append(measured_ms)
                    continue

                base_ms = self._base_estimate_ms(ev_op)
                if base_ms <= 0.0:
                    op_fixed.setdefault(stem, []).append(measured_ms)
                    continue
                ratio = measured_ms / base_ms
                op_ratios.setdefault(stem, []).append(ratio)
                op_bucket_ratios.setdefault(f"{stem}|{_size_bucket(work_key)}", []).append(ratio)
                if name.lower() in _FAMILY_BY_LOWER or family not in ("Elemwise", "Roofline"):
                    family_ratios.setdefault(family, []).append(ratio)

        for k, vals in op_bucket_ratios.items():
            self._op_bucket_scales[k] = float(statistics.median(vals))
        for k, vals in op_ratios.items():
            self._op_scales[k] = float(statistics.median(vals))
        for k, vals in family_ratios.items():
            self._family_scales[k] = float(statistics.median(vals))
        for k, vals in op_fixed.items():
            self._op_fixed_ms[k] = float(statistics.median(vals))
        for k, vals in comm_bucket_ratios.items():
            self._comm_bucket_scales[k] = float(statistics.median(vals))
        for k, vals in comm_ratios.items():
            self._comm_scales[k] = float(statistics.median(vals))
        for k, vals in comm_fixed.items():
            self._comm_fixed_ms[k] = float(statistics.median(vals))
        self._calibrated_samples += len(raw_list)
        self._index_comm_samples()

        if path is not None:
            self.save(path)

    def to_dict(self) -> Dict[str, Any]:
        """Export canonical JSON-serializable state dictionary."""
        payload = {
            "schema": LUT_SCHEMA,
            "arch": self.arch,
            "calibrated_samples": self._calibrated_samples,
            "op_bucket_scales": dict(sorted(self._op_bucket_scales.items())),
            "op_scales": dict(sorted(self._op_scales.items())),
            "family_scales": dict(sorted(self._family_scales.items())),
            "op_fixed_ms": dict(sorted(self._op_fixed_ms.items())),
            "comm_bucket_scales": dict(sorted(self._comm_bucket_scales.items())),
            "comm_scales": dict(sorted(self._comm_scales.items())),
            "comm_fixed_ms": dict(sorted(self._comm_fixed_ms.items())),
        }
        safe_payload(payload)
        return payload

    def save(self, path: Union[str, Path]) -> Path:
        """Persist calibrated LUT state atomically to ``path``."""
        target = Path(path)
        if target.is_symlink():
            raise PermissionError("Refusing to write HardwareOpLUT to symlink")
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(
            self.to_dict(),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            try:
                tmp.write(encoded)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.replace(tmp.name, target)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return target

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> HardwareOpLUT:
        """Reconstruct and validate a ``HardwareOpLUT`` from a serialized dictionary."""
        if not isinstance(raw, Mapping) or raw.get("schema") != LUT_SCHEMA:
            raise ValueError(f"Invalid HardwareOpLUT schema; expected {LUT_SCHEMA!r}")
        lut = cls(arch=str(raw.get("arch", "")))
        lut._calibrated_samples = _validate_nonneg_int(raw.get("calibrated_samples", 0), "calibrated_samples")

        def _load_map(key: str, valid_keys: Optional[frozenset[str]] = None) -> Dict[str, float]:
            section = raw.get(key, {})
            if not isinstance(section, Mapping):
                raise ValueError(f"LUT section {key!r} must be a mapping")
            out: Dict[str, float] = {}
            for k, v in section.items():
                if not isinstance(k, str) or not k:
                    raise ValueError(f"Invalid key in {key!r}")
                if valid_keys is not None and k not in valid_keys:
                    raise ValueError(f"Unknown family key {k!r} in {key!r}")
                out[k] = _validate_nonneg_finite_number(v, f"{key}.{k}")
            return out

        lut._op_bucket_scales = _load_map("op_bucket_scales")
        lut._op_scales = _load_map("op_scales")
        lut._family_scales = _load_map("family_scales", frozenset(ALL_OP_FAMILIES))
        lut._op_fixed_ms = _load_map("op_fixed_ms")
        lut._comm_bucket_scales = _load_map("comm_bucket_scales")
        lut._comm_scales = _load_map("comm_scales")
        lut._comm_fixed_ms = _load_map("comm_fixed_ms")
        lut._index_comm_samples()
        return lut

    @classmethod
    def load(cls, path: Union[str, Path]) -> HardwareOpLUT:
        """Load a persisted ``HardwareOpLUT`` from JSON file ``path``."""
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f"HardwareOpLUT file not found: {source.name}")

        def _finite_const(token: str) -> float:
            raise ValueError(f"Non-finite constant {token!r} forbidden in HardwareOpLUT JSON")

        data = json.loads(source.read_text(encoding="utf-8"), parse_constant=_finite_const)
        safe_payload(data)
        return cls.from_dict(data)


__all__ = [
    "HardwareOpLUT",
    "LUT_SCHEMA",
    "OP_FAMILIES",
    "resolve_arch_name",
]
