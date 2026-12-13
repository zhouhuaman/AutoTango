"""Triton-Ascend Projection Adapter."""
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


class TritonAdapter(BackendAdapter):
    """Projects CanonicalScheduleIR into Triton-Ascend (`@triton.jit` + 32B alignment + multibuffer)."""

    backend_name = "triton"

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
        use_cube = mid.engine == "MIX_CV" or large.engine == "MIX_CV"

        gene_headers: List[str] = []
        for g in genes:
            proj = g.get_projection("triton")
            gene_headers.append(f"# [{g.gene_id}] Primitives: {', '.join(proj.primitives)}")

        cube_kernel = ""
        if use_cube:
            bm, bn, bk = (
                large.tile_sizes if len(large.tile_sizes) == 3 else (128, 128, 64)
            )
            cube_kernel = f"""

@triton.jit
def _{fn_stem}_cube_kernel(
    a_ptr, b_ptr, out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr = {bm},
    BLOCK_N: tl.constexpr = {bn},
    BLOCK_K: tl.constexpr = {bk},
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_blk = tl.make_block_ptr(
        base=a_ptr, shape=(M, K), strides=(stride_am, stride_ak),
        offsets=(pid_m * BLOCK_M, 0), block_shape=(BLOCK_M, BLOCK_K), order=(1, 0),
    )
    b_blk = tl.make_block_ptr(
        base=b_ptr, shape=(K, N), strides=(stride_bk, stride_bn),
        offsets=(0, pid_n * BLOCK_N), block_shape=(BLOCK_K, BLOCK_N), order=(1, 0),
    )
    # AP01 + AP02: clean FP32 L0C accumulator inside kernel across 20x dirty re-entry
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages={large.pipeline_stages}):
        a_tile = tl.load(a_blk, boundary_check=(0, 1))
        b_tile = tl.load(b_blk, boundary_check=(0, 1))
        acc = tl.dot(a_tile, b_tile, acc=acc, out_dtype=tl.float32)
        a_blk = tl.advance(a_blk, (0, BLOCK_K))
        b_blk = tl.advance(b_blk, (BLOCK_K, 0))
    out_blk = tl.make_block_ptr(
        base=out_ptr, shape=(M, N), strides=(stride_om, stride_on),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0),
    )
    tl.store(out_blk, acc.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))
"""

        skeleton = f'''"""AutoTango Projected Triton-Ascend Schedule for `{ir.op_name}` ({hw.arch_id}).

Canonical Schedule IR Hash: `{ir.compute_hash()}`
DMA Alignment: {hw.dma_align_bytes}B | Physical Cores: {hw.aic_cores} AIC / {hw.aiv_cores} AIV
"""
import triton
import triton.language as tl

{chr(10).join(gene_headers)}


@triton.autotune(
    configs=[
        triton.Config({{"BLOCK_SIZE": 1024}}, num_stages=1),
        triton.Config({{"BLOCK_SIZE": {mid.tile_sizes[0]}}}, num_stages={mid.pipeline_stages}),
        triton.Config({{"BLOCK_SIZE": 4096}}, num_stages=2),
    ],
    key=["n_elements"],
)
@triton.jit
def _{fn_stem}_vec_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    IS_STREAMING_XL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # AP01 + AP02: explicit FP32 accumulator zeroed per tile (never read dirty out_ptr)
    n_full_steps = n_elements // (num_progs * BLOCK_SIZE)
    evict = "evict_first" if IS_STREAMING_XL else "evict_last"

    # G04: branchless 32B-aligned main loop
    for step in tl.range(0, n_full_steps, num_stages={mid.pipeline_stages}):
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        base = (step * num_progs + pid) * BLOCK_SIZE
        offs = base + tl.arange(0, BLOCK_SIZE)
        vals = acc + tl.load(x_ptr + offs, eviction_policy=evict).to(tl.float32)
        tl.store(out_ptr + offs, vals.to(out_ptr.dtype.element_ty))

    # G04 + AP03: single masked tail peel with clamped index BEFORE load (forbids Inf*0=NaN)
    tail_base = (n_full_steps * num_progs + pid) * BLOCK_SIZE
    tail_offs = tail_base + tl.arange(0, BLOCK_SIZE)
    in_bounds = tail_offs < n_elements
    safe_offs = tl.minimum(tl.maximum(tail_offs, 0), tl.maximum(n_elements - 1, 0))
    tail_raw = tl.load(x_ptr + safe_offs, mask=in_bounds, other=0.0).to(tl.float32)
    tail_clean = tl.where(in_bounds, tail_raw, 0.0)
    tl.store(out_ptr + tail_offs, tail_clean.to(out_ptr.dtype.element_ty), mask=in_bounds)
{cube_kernel}

def launch_{fn_stem}(x, out, elem_bytes: int = 2):
    """Multi-Regime Triton-Ascend Host Dispatcher."""
    n_elements = x.numel()
    # AP06: zero-length degenerate shape guard
    if n_elements == 0:
        return out
    total_bytes = n_elements * elem_bytes
    if total_bytes <= {ir.dispatch_plan.tiny_threshold_bytes}:
        # G01: sub-wave dynamic low grid (1..{tiny.max_grid}) pierces {hw.full_grid_launch_tax_us}us full-grid tax
        grid = lambda meta: (max(1, min({tiny.max_grid}, triton.cdiv(n_elements, meta["BLOCK_SIZE"]))),)
        _{fn_stem}_vec_kernel[grid](x, out, n_elements, IS_STREAMING_XL=False)
        return out
    is_xl = total_bytes > {ir.dispatch_plan.large_threshold_bytes}
    grid = lambda meta: (min({hw.aiv_cores}, triton.cdiv(n_elements, meta["BLOCK_SIZE"])),)
    _{fn_stem}_vec_kernel[grid](x, out, n_elements, IS_STREAMING_XL=is_xl)
    return out
'''
        return ProjectedArtifact(
            op_name=ir.op_name,
            backend="triton",
            arch_id=hw.arch_id,
            ir_hash=ir.compute_hash(),
            code_skeleton=skeleton,
            compile_options=[
                f"TRITON_ASCEND_ARCH={hw.bishengir_target}",
                f"multibuffer={'true' if mid.pipeline_stages >= 2 else 'false'}",
                f"dma_align_bytes={hw.dma_align_bytes}",
            ],
            opt_pass_pipeline=[
                "TritonToHFusion",
                "HFusionAutoMultiBuffer",
                "HIVMGraphSyncSolver",
            ],
            tuning_space={
                "BLOCK_SIZE": [512, 1024, 2048, 4096],
                "num_stages": [1, 2, 3],
                "multibuffer": [True, False],
                "tiny_grid_cap": [1, 4, 8],
            },
            purity_constraints=[
                "Enforce 32B-aligned BLOCK_SIZE multiples (16 fp16 / 8 fp32 elements)",
                "Always upcast BF16/FP16 loads to `tl.float32` prior to reduction/subtraction (`AP02`)",
                "Use clamped `safe_offs` + `tl.where(mask, val, 0.0)` instead of `val * mask` (`AP03`)",
                "Cap persistent grid to physical AIV count (`64` on 950DT, `48` on 910B2)",
            ],
            applied_genes=[g.gene_id for g in genes],
            applied_guards=[g.gene_id for g in guards],
        )
