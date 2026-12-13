"""TileLang 0.1.15 Pure-SIMD Projection Adapter."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from autotango.evolution.coevolution import PassChromosome
from autotango.evolution.ir import REGIME_LARGE, REGIME_MID, REGIME_TINY, CanonicalScheduleIR
from autotango.kb.adapters.base import BackendAdapter, ProjectedArtifact
from autotango.kb.genes import BaseGene
from autotango.kb.hardware import HardwareSpec


def _snake_name(op_name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", op_name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


class TileLangAdapter(BackendAdapter):
    """Projects CanonicalScheduleIR into 100% Pure-SIMD TileLang 0.1.15 (`TL-only`)."""

    backend_name = "tilelang"

    def project(
        self,
        ir: CanonicalScheduleIR,
        hw: HardwareSpec,
        genes: Sequence[BaseGene],
        guards: Sequence[BaseGene],
        pass_chromosome: Optional[PassChromosome] = None,
    ) -> ProjectedArtifact:
        fn_stem = _snake_name(ir.op_name)
        tiny = ir.dispatch_plan.get_regime(REGIME_TINY)
        mid = ir.dispatch_plan.get_regime(REGIME_MID)
        large = ir.dispatch_plan.get_regime(REGIME_LARGE)
        tiny_blk = tiny.tile_sizes[0]
        mid_blk = mid.tile_sizes[0]
        use_cube = mid.engine == "MIX_CV" or large.engine == "MIX_CV"
        max_ub_safe_kb = int(hw.ub_size_kb * 0.88)

        gene_comments: List[str] = []
        for g in genes:
            proj = g.get_projection("tilelang")
            gene_comments.append(f"# [{g.gene_id}] Primitives: {', '.join(proj.primitives)}")

        cube_block = ""
        if use_cube:
            m_t, n_t, k_t = (
                large.tile_sizes if len(large.tile_sizes) == 3 else (128, 128, 64)
            )
            cube_block = f"""

def _build_{fn_stem}_mix_cv_kernel(M: int, N: int, K: int, dtype: str = "float16"):
    \"\"\"Large_Streaming_Cube regime: {hw.aic_cores}-AIC Cube MMAD + {hw.aiv_cores}-AIV CV Async Pipe.\"\"\"
    BM, BN, BK = {m_t}, {n_t}, {k_t}

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        Out: T.Buffer((M, N), dtype),
    ):
        with T.MixedKernel({hw.aic_cores}, is_npu=True) as (cid, sub_id):
            a_l1 = T.alloc_L1((BM, BK), dtype)
            b_l1 = T.alloc_L1((BK, BN), dtype)
            c_l0c = T.alloc_L0C((BM, BN), "float32")
            ub_epilogue = T.alloc_ub((BM, BN), "float32")
            for ko in T.Pipelined(T.ceildiv(K, BK), num_stages={large.pipeline_stages}):
                T.copy(A[cid * BM : (cid + 1) * BM, ko * BK : (ko + 1) * BK], a_l1)
                T.copy(B[ko * BK : (ko + 1) * BK, 0:BN], b_l1)
                T.gemm_v0(a_l1, b_l1, c_l0c, init=(ko == 0))
            T.copy(c_l0c, ub_epilogue)
            T.copy(ub_epilogue, Out[cid * BM : (cid + 1) * BM, 0:BN])

    return main
"""

        skeleton = f'''"""AutoTango Projected TileLang 0.1.15 Schedule for `{ir.op_name}` ({hw.arch_id}).

Canonical Schedule IR Hash: `{ir.compute_hash()}`
Purity Invariant: 100% Pure-SIMD TileLang (`tilelang True / triton False`).
"""
import tilelang
import tilelang.language as T

{chr(10).join(gene_comments)}

_KERNEL_CACHE = {{}}
_MAX_SAFE_UB_BYTES = {max_ub_safe_kb * 1024}  # AP04: <=88% of {hw.ub_size_kb}KB UB; SimdVF stack <{hw.simdvf_thread_stack_cap_kb}KB


def _build_{fn_stem}_subwave_kernel(N: int, grid: int, BLK: int = {tiny_blk}, dtype: str = "float16"):
    """Tiny_SubWave regime (<= {ir.dispatch_plan.tiny_threshold_bytes}B): grid=1..{tiny.max_grid} pierces {hw.single_wave_launch_floor_us}us floor."""

    @T.prim_func
    def main(X: T.Buffer((N,), dtype), Out: T.Buffer((N,), dtype)):
        with T.Kernel(grid, is_npu=True) as (cid, _):
            x_ub = T.alloc_ub((BLK,), dtype)
            acc_ub = T.alloc_ub((BLK,), "float32")
            # AP01: mandatory in-kernel zero-init across 20x dirty output buffer re-invocations
            T.fill(acc_ub, 0.0)
            base = cid * BLK
            if base < N:
                # AP03: clamped in-bounds copy; never multiply OOB NaN/Inf by 0
                T.copy(X[base : T.min(N, base + BLK)], x_ub)
                T.SimdVF(acc_ub, x_ub)
                T.copy(acc_ub, Out[base : T.min(N, base + BLK)])

    return main


def _build_{fn_stem}_pipelined_kernel(N: int, grid: int = {mid.max_grid}, BLK: int = {mid_blk}, dtype: str = "float16"):
    """Mid_L2_Resident regime: {mid.pipeline_stages}-stage UB ping-pong + exact main/tail split."""

    @T.prim_func
    def main(X: T.Buffer((N,), dtype), Out: T.Buffer((N,), dtype)):
        with T.Kernel(grid, is_npu=True) as (cid, _):
            x_ub = T.alloc_ub((BLK,), dtype)
            acc_ub = T.alloc_ub((BLK,), "float32")
            n_full = N // (grid * BLK)
            for ko in T.Pipelined(n_full, num_stages={mid.pipeline_stages}):
                T.fill(acc_ub, 0.0)  # AP01+AP02: clean FP32 accumulator every tile
                idx = (ko * grid + cid) * BLK
                T.copy(X[idx : idx + BLK], x_ub)
                T.SimdVF(acc_ub, x_ub)
                T.copy(acc_ub, Out[idx : idx + BLK])
            # Single masked tail peel outside hot pipelined loop (G04)
            tail_base = (n_full * grid + cid) * BLK
            if tail_base < N:
                T.fill(acc_ub, 0.0)
                T.copy(X[tail_base : T.min(N, tail_base + BLK)], x_ub)
                T.SimdVF(acc_ub, x_ub)
                T.copy(acc_ub, Out[tail_base : T.min(N, tail_base + BLK)])

    return main
{cube_block}

def dispatch_{fn_stem}(x, out, elem_bytes: int = 2):
    """Multi-Regime Host Dispatcher synthesized from CanonicalScheduleIR."""
    n_elems = x.numel()
    # AP06: zero-length degenerate shape early-exit guard
    if n_elems == 0:
        return out
    total_bytes = n_elems * elem_bytes
    if total_bytes <= {ir.dispatch_plan.tiny_threshold_bytes}:
        grid = max(1, min({tiny.max_grid}, (total_bytes + 8191) // 8192))
        key = ("tiny", n_elems, grid)
        if key not in _KERNEL_CACHE:
            _KERNEL_CACHE[key] = tilelang.compile(_build_{fn_stem}_subwave_kernel(n_elems, grid))
        return _KERNEL_CACHE[key](x, out)
    key = ("mid", n_elems, {mid.max_grid})
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = tilelang.compile(_build_{fn_stem}_pipelined_kernel(n_elems, {mid.max_grid}))
    return _KERNEL_CACHE[key](x, out)
'''
        return ProjectedArtifact(
            op_name=ir.op_name,
            backend="tilelang",
            arch_id=hw.arch_id,
            ir_hash=ir.compute_hash(),
            code_skeleton=skeleton,
            compile_options=[
                "tilelang==0.1.15",
                f"target=ascend_{hw.arch_id.lower()}",
                f"ub_cap_kb={max_ub_safe_kb}",
                f"simdvf_stack_cap_kb={hw.simdvf_thread_stack_cap_kb}",
            ],
            opt_pass_pipeline=["TL.SimdVFVectorize", "TL.PipelinedDoubleBuffer", "TL.HoistSyncGuard"],
            tuning_space={
                "tiny_max_grid": [1, 2, 4, 8],
                "mid_block_elems": [1024, 2048, 4096],
                "pipeline_stages": [1, 2],
                "l2_policy_switch_mb": [32, 48, 64],
            },
            purity_constraints=[
                "Unconditional top-level `import tilelang` in package `__init__.py`",
                "Zero `import triton` / `_triton` / hybrid fallback (`check_tl_only.py == OK: TL-only`)",
                "Explicit `T.simd.alloc_var` (<6KB local thread stack) and `T.fill(..., 0.0)` inside kernel",
                "Never place shared-UB read-modify-write inside data-dependent `if` (`AP05` ThreadSync hoist guard)",
            ],
            applied_genes=[g.gene_id for g in genes],
            applied_guards=[g.gene_id for g in guards],
        )
