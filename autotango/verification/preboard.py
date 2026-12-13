"""Pre-Board Inner-Loop Verification: Static Compile/Capacity Audit & Low-Precision Accuracy Simulator.

Executes in <5ms on CPU before any NPU launch, catching syntax/MLIR defects, backend purity
violations, peak UB/L1/L0C capacity overflows, 950DT SimdVF 6KB thread-stack overflows,
conditional ThreadSync races, 20x dirty output buffer accumulation bugs, and BF16/FP16 cancellation.
"""
from __future__ import annotations

import ast
import math
import re
import struct
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from autotango.evolution.egir import RSIGenome
from autotango.kb.adapters.base import ProjectedArtifact
from autotango.kb.hardware import HardwareSpec
from autotango.verification.contract import run_local_s3_adversarial_harness


def simulate_fp16(val: float) -> float:
    """Exact IEEE-754 binary16 round-to-nearest-even simulation using stdlib `struct`."""
    if math.isnan(val) or math.isinf(val):
        return val
    try:
        return float(struct.unpack(">e", struct.pack(">e", val))[0])
    except OverflowError:
        return math.copysign(float("inf"), val)


def simulate_bf16(val: float) -> float:
    """Exact IEEE-754 bfloat16 round-to-nearest-even simulation on binary32 bits."""
    if math.isnan(val) or math.isinf(val):
        return val
    try:
        bits = struct.unpack(">I", struct.pack(">f", val))[0]
    except OverflowError:
        return math.copysign(float("inf"), val)
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return float(struct.unpack(">f", struct.pack(">I", rounded))[0])


@dataclass
class PreBoardCompileReport:
    """Offline static compile, hardware resource capacity, and purity verification report."""

    passed: bool
    backend: str
    arch_id: str
    genome_id: str
    peak_ub_bytes: int
    ub_limit_bytes: int
    peak_l1_bytes: int
    l1_limit_bytes: int
    peak_l0c_bytes: int
    l0c_limit_bytes: int
    max_thread_stack_bytes: int
    stack_limit_bytes: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PreBoardCompileVerifier:
    """Offline static verifier for RSIGenome + ProjectedArtifact across TileLang, Triton & BiShengIR."""

    def verify(
        self,
        genome: RSIGenome,
        artifact: ProjectedArtifact,
        hw: HardwareSpec,
    ) -> PreBoardCompileReport:
        errors: List[str] = []
        warnings: List[str] = []
        code = artifact.code_skeleton
        backend = artifact.backend.strip().lower()

        # 1. Syntax / MLIR structural check & Backend purity gate
        if backend in ("tilelang", "triton"):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                errors.append(f"SYNTAX_ERROR: Python AST parse failed at line {exc.lineno}: {exc.msg}")

            if backend == "tilelang":
                if "import tilelang" not in code or "@T.prim_func" not in code:
                    errors.append("PURITY_ERROR: TileLang kernel missing `import tilelang` or `@T.prim_func`")
                if re.search(r"^\s*(?:import|from)\s+triton\b", code, flags=re.MULTILINE):
                    errors.append("PURITY_ERROR: Forbidden `triton` import inside TL-only artifact")
            elif backend == "triton":
                if "import triton" not in code or "@triton.jit" not in code:
                    errors.append("PURITY_ERROR: Triton kernel missing `import triton` or `@triton.jit`")
        elif backend == "ascend_npu_ir":
            if "module attributes" not in code or "hacc.entry" not in code:
                errors.append("MLIR_STRUCTURE_ERROR: Missing `module attributes` or `hacc.entry`")
            if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
                errors.append("MLIR_STRUCTURE_ERROR: Unbalanced braces/parentheses in BiShengIR module")
            expected_target = f'#hacc.target<"{hw.bishengir_target}">'
            if expected_target not in code:
                errors.append(f"TARGET_MISMATCH: Expected `{expected_target}` in module attributes")
            if not hw.supports_tla_regbase and any("--enable-tla-" in f for f in artifact.compile_options):
                errors.append(f"ILLEGAL_PASS_FLAG: A5_ONLY `--enable-tla-*` flag illegal on {hw.arch_id}")
        else:
            errors.append(f"UNKNOWN_BACKEND: '{backend}'")

        # 2. Hardware Memory Capacity Accounting (UB, L1, L0C, SimdVF Thread Stack)
        ub_limit = 253952 if hw.arch_id == "950DT" else hw.ub_size_bytes
        l1_limit = hw.l1_size_bytes
        l0c_limit = hw.l0c_size_kb * 1024
        stack_limit = int(hw.simdvf_thread_stack_cap_kb * 1024)

        max_ub = 0
        max_l1 = 0
        max_l0c = 0
        max_stack = 0

        auto_mb_flag = any("--enable-auto-multi-buffer=true" in f for f in artifact.compile_options)

        for b in genome.branches:
            st = b.pipeline_sync.stages
            ub_b = b.tiling_memory.peak_ub_bytes(st)
            if backend == "ascend_npu_ir" and auto_mb_flag and st >= 3:
                ub_b *= 2
            l1_b = b.tiling_memory.peak_l1_bytes(st)
            l0c_b = b.tiling_memory.peak_l0c_bytes()
            stk_b = b.tiling_memory.thread_local_stack_bytes

            max_ub = max(max_ub, ub_b)
            max_l1 = max(max_l1, l1_b)
            max_l0c = max(max_l0c, l0c_b)
            max_stack = max(max_stack, stk_b)

            if ub_b > ub_limit:
                errors.append(
                    f"UB_CAPACITY_OVERFLOW: Branch `{b.regime_name}` requires {ub_b}B > {ub_limit}B UB limit"
                )
            elif ub_b > int(ub_limit * 0.88):
                warnings.append(
                    f"UB_HIGH_PRESSURE: Branch `{b.regime_name}` uses {ub_b}B (>88% UB safety cap)"
                )

            if l1_b > l1_limit:
                errors.append(
                    f"L1_CAPACITY_OVERFLOW: Branch `{b.regime_name}` requires {l1_b}B > {l1_limit}B L1 limit"
                )
            if l0c_b > l0c_limit:
                errors.append(
                    f"L0C_CAPACITY_OVERFLOW: Branch `{b.regime_name}` requires {l0c_b}B > {l0c_limit}B L0C limit"
                )
            if stk_b > stack_limit:
                errors.append(
                    f"SIMDVF_STACK_OVERFLOW: Branch `{b.regime_name}` thread stack {stk_b}B > {stack_limit}B cap"
                )

            # 3. 32B DMA alignment check on innermost tile dimension
            inner_dim = b.tiling_memory.tile_shape[-1]
            min_elem_bytes = 2
            if (inner_dim * min_elem_bytes) % hw.dma_align_bytes != 0:
                errors.append(
                    f"DMA_ALIGNMENT_ERROR: `{b.regime_name}` inner tile {inner_dim}*2B not {hw.dma_align_bytes}B aligned"
                )

        # 4. Anti-Pattern Static Scan (AP01, AP03, AP05)
        if not any(
            tok in code for tok in ("T.fill(", "tl.zeros(", "init_out_buffer = true", ".zero_()", "linalg.fill")
        ):
            errors.append("AP01_DIRTY_BUFFER_RISK: No explicit in-kernel output/accumulator zero-init detected")

        if re.search(r"\*\s*mask\b|\bmask\s*\*", code):
            errors.append("AP03_NAN_POISON_RISK: Arithmetic `* mask` detected (`Inf * 0 = NaN`); use `where` select")

        # Detect barrier inside indented `if ` block
        lines = code.splitlines()
        for i, ln in enumerate(lines[:-1]):
            stripped = ln.lstrip()
            if stripped.startswith("if ") and stripped.endswith(":"):
                if_indent = len(ln) - len(stripped)
                for sub_ln in lines[i + 1 : i + 5]:
                    sub_strip = sub_ln.lstrip()
                    if not sub_strip or sub_strip.startswith("#"):
                        continue
                    sub_indent = len(sub_ln) - len(sub_strip)
                    if sub_indent <= if_indent:
                        break
                    if any(
                        bar in sub_strip
                        for bar in ("T.sync_grid(", "T.ascend_pipe_barrier(", "tl.debug_barrier(")
                    ):
                        errors.append(
                            "AP05_THREADSYNC_HOIST_RACE: Synchronization barrier placed inside conditional `if` block"
                        )
                        break

        return PreBoardCompileReport(
            passed=(len(errors) == 0),
            backend=backend,
            arch_id=hw.arch_id,
            genome_id=genome.genome_id,
            peak_ub_bytes=max_ub,
            ub_limit_bytes=ub_limit,
            peak_l1_bytes=max_l1,
            l1_limit_bytes=l1_limit,
            peak_l0c_bytes=max_l0c,
            l0c_limit_bytes=l0c_limit,
            max_thread_stack_bytes=max_stack,
            stack_limit_bytes=stack_limit,
            errors=errors,
            warnings=warnings,
        )


@dataclass
class PreBoardAccuracyReport:
    """Offline functional accuracy & 5-probe S3 adversarial simulation report."""

    passed: bool
    op_name: str
    archetype: str
    genome_id: str
    simulated_lowp_mare: float
    mare_threshold: float
    s3_probes: Dict[str, bool]
    failures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PreBoardAccuracyVerifier:
    """Pure-Python IEEE FP16/BF16 numerical & S3 adversarial simulator for pre-board screening."""

    def _build_archetype_simulators(
        self,
        genome: RSIGenome,
    ) -> tuple[Callable[[Sequence[float], List[float], int], List[float]], Callable[[Sequence[float], int], List[float]]]:
        """Construct FP64 golden reference & genome-faithful low-precision candidate simulators."""
        mid = genome.branches[min(1, len(genome.branches) - 1)]
        use_fp32_accum = mid.tiling_memory.l0c_accum_fp32
        guards = set(mid.immutable_guards)
        has_zero_init = "InKernelBufferZeroInit" in guards
        has_clamp = "IndexClampBeforeLoad" in guards
        has_zero_exit = "ZeroExtentHostEarlyExit" in guards
        arch = genome.archetype

        if arch == "norm_quant":
            # RmsNorm / DynamicQuant style: y_i = x_i / sqrt(mean(x^2) + eps)
            def ref_fn(xs: Sequence[float], n: int) -> List[float]:
                if n == 0:
                    return []
                ms = sum(float(xs[i]) * float(xs[i]) for i in range(n)) / float(n)
                inv = 1.0 / math.sqrt(ms + 1e-5)
                return [float(xs[i]) * inv for i in range(n)]

            def cand_fn(src: Sequence[float], out_buf: List[float], n: int) -> List[float]:
                if n == 0:
                    if not has_zero_exit:
                        raise ZeroDivisionError("Missing ZeroExtentHostEarlyExit on N=0")
                    return out_buf
                q = simulate_fp16 if not use_fp32_accum else float
                sq_acc = 0.0 if has_zero_init else (out_buf[0] if out_buf else 0.0)
                for i in range(n):
                    idx = min(max(i, 0), n - 1) if has_clamp else i
                    v = q(simulate_bf16(src[idx]))
                    sq_acc = q(sq_acc + q(v * v))
                inv = q(1.0 / math.sqrt(max(0.0, sq_acc / float(n)) + 1e-5))
                for i in range(n):
                    v = q(simulate_bf16(src[i]))
                    out_buf[i] = simulate_bf16(q(v * inv))
                return out_buf

            return cand_fn, ref_fn

        if arch in ("reduction", "attention"):
            # Online Softmax / LinearCrossEntropy style normalized probabilities
            def ref_fn(xs: Sequence[float], n: int) -> List[float]:
                if n == 0:
                    return []
                m = max(float(xs[i]) for i in range(n))
                exps = [math.exp(float(xs[i]) - m) for i in range(n)]
                denom = sum(exps) + 1e-12
                return [e / denom for e in exps]

            def cand_fn(src: Sequence[float], out_buf: List[float], n: int) -> List[float]:
                if n == 0:
                    if not has_zero_exit:
                        raise ValueError("Empty reduction without early exit")
                    return out_buf
                q = simulate_fp16 if not use_fp32_accum else float
                m_run = -1e30
                l_run = 0.0 if has_zero_init else out_buf[0]
                for i in range(n):
                    idx = min(max(i, 0), n - 1) if has_clamp else i
                    v = q(simulate_bf16(src[idx]))
                    m_new = max(m_run, v)
                    l_run = q(l_run * math.exp(m_run - m_new) + math.exp(v - m_new))
                    m_run = m_new
                for i in range(n):
                    v = q(simulate_bf16(src[i]))
                    out_buf[i] = simulate_fp16(math.exp(v - m_run) / (l_run + 1e-12))
                return out_buf

            return cand_fn, ref_fn

        if arch == "routing_scatter":
            # ScatterBlockUpdate / MoeReRouting partial bucket routing
            def ref_fn(xs: Sequence[float], n: int) -> List[float]:
                if n == 0:
                    return []
                out = [0.0] * n
                for i in range(n):
                    dst = (i * 3) % n
                    out[dst] += float(xs[i])
                return out

            def cand_fn(src: Sequence[float], out_buf: List[float], n: int) -> List[float]:
                if n == 0:
                    return out_buf
                if has_zero_init:
                    for i in range(n):
                        out_buf[i] = 0.0
                q = simulate_fp16 if not use_fp32_accum else float
                for i in range(n):
                    idx = min(max(i, 0), n - 1) if has_clamp else i
                    dst = (idx * 3) % n
                    out_buf[dst] = q(out_buf[dst] + q(simulate_bf16(src[idx])))
                return out_buf

            return cand_fn, ref_fn

        # Default (`matmul_conv` / `MhcPostGrad` / `elementwise` / `sort_select` / `stencil_vm`):
        # Projection residual `y_i = x_i + 0.125 * sum_j(x_j)` sensitive to BF16 cancellation!
        def ref_fn(xs: Sequence[float], n: int) -> List[float]:
            if n == 0:
                return []
            total = sum(float(xs[j]) for j in range(n))
            return [float(xs[i]) + 0.125 * total for i in range(n)]

        def cand_fn(src: Sequence[float], out_buf: List[float], n: int) -> List[float]:
            if n == 0:
                return out_buf
            q = simulate_bf16 if not use_fp32_accum else float
            acc = 0.0 if has_zero_init else out_buf[0]
            for j in range(n):
                idx = min(max(j, 0), n - 1) if has_clamp else j
                acc = q(acc + q(src[idx]))
            for i in range(n):
                out_buf[i] = q(q(src[i]) + q(0.125 * acc))
            return out_buf

        return cand_fn, ref_fn

    def verify(
        self,
        genome: RSIGenome,
        custom_candidate_fn: Optional[Callable[[Sequence[float], List[float], int], List[float]]] = None,
        custom_reference_fn: Optional[Callable[[Sequence[float], int], List[float]]] = None,
        mare_threshold: float = 1.5e-2,
    ) -> PreBoardAccuracyReport:
        """Run offline low-precision cancellation MARE check + 5 S3 adversarial probes."""
        cand_fn, ref_fn = self._build_archetype_simulators(genome)
        if custom_candidate_fn is not None:
            cand_fn = custom_candidate_fn
        if custom_reference_fn is not None:
            ref_fn = custom_reference_fn

        s3_res = run_local_s3_adversarial_harness(cand_fn, ref_fn, tol=2.5e-2)
        failures = list(s3_res["failures"])

        # Exact-in-BF16/FP16 power-of-two cancellation vector: 256.0, 0.5, -256.0 are 100% exact
        # in BF16/FP16, so FP32 accum gets 256.0 + 0.5 - 256.0 = 0.5, while BF16 accum loses 0.5 -> 0.0!
        stress_n = 48
        pattern = (256.0, 0.5, -256.0)
        stress_vec = [pattern[i % 3] for i in range(stress_n)]
        golden = ref_fn(stress_vec, stress_n)
        cand_out = [float("nan")] * (stress_n + 16)
        cand_res = cand_fn(stress_vec + [float("inf")] * 16, cand_out, stress_n)

        max_rel_err = 0.0
        for i in range(stress_n):
            g = golden[i]
            c = cand_res[i]
            if math.isnan(c) or math.isinf(c):
                max_rel_err = float("inf")
                break
            denom = max(abs(g), 1e-3)
            max_rel_err = max(max_rel_err, abs(c - g) / denom)

        if math.isnan(max_rel_err) or max_rel_err > mare_threshold:
            failures.append(
                f"LOWP_CANCELLATION_MARE_EXCEEDED: MARE={max_rel_err:.4e} > gate {mare_threshold:.4e} "
                "(enable FP32 accumulation `l0c_accum_fp32=True`)"
            )

        return PreBoardAccuracyReport(
            passed=(len(failures) == 0),
            op_name=genome.op_name,
            archetype=genome.archetype,
            genome_id=genome.genome_id,
            simulated_lowp_mare=round(min(max_rel_err, 999.0), 6),
            mare_threshold=mare_threshold,
            s3_probes=dict(s3_res["probes"]),
            failures=failures,
        )
