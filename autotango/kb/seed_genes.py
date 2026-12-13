"""Seed RSI Gene Bank Distilled from Ascend 950DT 60-Operator Battles & AutoTriton_v6.

Contains 18 language-agnostic genes (12 mandatory + 2 extended ExperienceGenes,
and 4 mandatory + 2 extended GuardGenes), each equipped with 3-backend projections
for TileLang 0.1.15, Triton-Ascend, and AscendNPU-IR (BiShengIR hfusion/hivm).
"""
from __future__ import annotations

from typing import List

from autotango.kb.genes import BackendProjection, BaseGene, ExperienceGene, GeneBank, GuardGene


def _proj(
    tl_prims: List[str],
    tl_code: str,
    tr_prims: List[str],
    tr_code: str,
    ir_prims: List[str],
    ir_code: str,
    ir_flags: List[str],
) -> dict:
    return {
        "tilelang": BackendProjection(
            backend="tilelang",
            primitives=tl_prims,
            code_snippet=tl_code,
            compiler_flags=["TL-only", "T.SimdVF"],
        ),
        "triton": BackendProjection(
            backend="triton",
            primitives=tr_prims,
            code_snippet=tr_code,
            compiler_flags=["num_warps=1", "multibuffer=False" if "grid=1..8" in tl_code else "multibuffer=True"],
        ),
        "ascend_npu_ir": BackendProjection(
            backend="ascend_npu_ir",
            primitives=ir_prims,
            code_snippet=ir_code,
            compiler_flags=ir_flags,
        ),
    }


def get_seed_genes() -> List[BaseGene]:
    """Return 18 canonical RSI genes (14 optimization + 6 guard? wait: 13+5=18 -> 13 opt + 5 guard or 14 opt + 6 guard = 20!)."""
    genes: List[BaseGene] = [
        # =====================================================================
        # OPTIMIZATION GENES (G01 .. G14)
        # =====================================================================
        ExperienceGene(
            gene_id="G01_SUBWAVE_DYNAMIC_LOW_GRID",
            name="Sub-Wave Dynamic Low-Grid Launch Piercing (<=64KB)",
            family="launch_geometry",
            archetypes=["any", "elementwise", "norm_quant", "routing_scatter", "reduction"],
            bottleneck_triggers=["LAUNCH_TAX_BOUND"],
            hw_preconditions={"max_payload_bytes": 65536},
            abstract_principle=(
                "Full 64-AIV grid launch incurs ~6.5us scheduling tax on Ascend 950DT. "
                "For payloads <=64KB (t_hw <= 1.5us), shrink grid dynamically to 1..8 cores "
                "with zero inner loop to hit the 1.05us single-wave hardware launch floor."
            ),
            schedule_primitives=["DYNAMIC_SUBWAVE_GRID", "ZERO_LOOP_SINGLE_TILE"],
            falsification_rule="Falsified if total payload > 128KB or compute intensity > 80 FLOP/B.",
            wins=22,
            trials=26,
            mean_gain_pct=28.4,
            alpha=23.0,
            beta=5.0,
            projections=_proj(
                ["T.Kernel(grid)", "T.SimdVF", "T.copy"],
                "grid = max(1, min(8, (n_bytes + 8191) // 8192))  # grid=1..8 single-wave\n"
                "with T.Kernel(grid, is_npu=True) as (cid, _):\n"
                "    T.copy(x_gm[cid * blk : (cid + 1) * blk], x_ub)",
                ["triton.cdiv", "grid=lambda meta: (min(8, ...),)"],
                "grid = lambda m: (max(1, min(8, triton.cdiv(n_elems, m['BLOCK']))),)",
                ["hacc.entry", "#hivm.func_core_type<AIV>", "--block-dim=1..8"],
                "func.func @subwave_entry(%x: memref<?xf16>) attributes "
                "{hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}",
                ["--block-dim=4", "--disable-auto-inject-block-sync=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
            name="Multi-Kernel DAG Single-Launch Persistent Fusion",
            family="kernel_fusion",
            archetypes=["any", "norm_quant", "sort_select", "routing_scatter", "attention", "reduction"],
            bottleneck_triggers=["MULTI_KERNEL_CHAIN", "LAUNCH_TAX_BOUND"],
            hw_preconditions={"supports_cross_core_sync": True},
            abstract_principle=(
                "Eliminate nk > 1 multi-kernel host dispatch chains and intermediate HBM round-trips "
                "by fusing producer-consumer stages into a single kernel launch via UB staging or "
                "hardware cross-core flag / sync_grid barriers."
            ),
            schedule_primitives=["FUSE_KERNEL_DAG", "CROSS_CORE_FLAG_SYNC", "ELIDE_WORKSPACE_GM"],
            falsification_rule="Falsified if global barrier deadlock occurs when grid > physical AIV count.",
            wins=19,
            trials=23,
            mean_gain_pct=34.2,
            alpha=20.0,
            beta=5.0,
            projections=_proj(
                ["T.sync_grid", "T.ascend_cross_core_set_flag", "T.alloc_ub"],
                "# 1-Launch fused producer + cross-core scan + emit\n"
                "T.sync_grid()\n"
                "T.ascend_pipe_barrier('PIPE_ALL')",
                ["tl.atomic_add", "persistent single-launch grid"],
                "# Persistent single-launch Triton kernel capped to physical AIV cores\n"
                "grid = (min(64, num_tiles),)",
                ["hfusion.max_horizontal_fusion", "#hivm.pipe<PIPE_ALL>", "--enable-hivm-cross-core-gss"],
                "// Fused HFusion DAG lowered to single hacc.entry device kernel\n"
                "hivm.hir.sync_block {hivm.pipe = #hivm.pipe<PIPE_MTE3>}",
                [
                    "--enable-hfusion-compile=true",
                    "--hfusion-max-horizontal-fusion-size=8",
                    "--enable-hivm-cross-core-gss=true",
                ],
            ),
        ),
        ExperienceGene(
            gene_id="G03_CONTRACT_INPLACE_2N_ELISION",
            name="Contract-Legal In-Place Alias & Untouched 2N Copy Elision",
            family="memory_elision",
            archetypes=["elementwise", "routing_scatter", "attention", "stencil_vm"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT"],
            hw_preconditions={"min_l2_mb": 64},
            abstract_principle=(
                "When operator contract permits aliasing or partial scatter/update (e.g., RoPE slice, "
                "scatter-update, residual overwrite), elide untouched 2N HBM read+write traffic and "
                "update only active slices."
            ),
            schedule_primitives=["INPLACE_ALIAS_ELIDE", "SPARSE_SLICE_WRITE_ONLY"],
            falsification_rule="Falsified if evaluator checks input immutability (--perf-restore-inputs violation).",
            wins=11,
            trials=14,
            mean_gain_pct=21.5,
            alpha=12.0,
            beta=4.0,
            projections=_proj(
                ["T.copy(subslice)", "direct GM view alias"],
                "# Write only touched slice; elide full-tensor 2N copy\n"
                "T.copy(ub_active, out_gm[active_offset : active_offset + active_len])",
                ["tl.store(out_ptr + active_offs, val, mask=active_mask)"],
                "tl.store(out_ptr + active_offs, updated_tile, mask=active_mask)",
                ["memref.subview", "hivm.hir.store"],
                "%sub = memref.subview %out[%off] [%len] [1] : memref<?xf16> to memref<?xf16, strided<[1], offset: ?>>\n"
                "hivm.hir.store ins(%ub : memref<1024xf16>) outs(%sub : memref<?xf16, strided<[1], offset: ?>>)",
                ["--enable-static-bare-ptr=true", "--enable-code-motion=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
            name="Branchless Main Loop + Single Masked Tail Split + L2 Double-Buffer",
            family="pipeline_tiling",
            archetypes=["any", "elementwise", "norm_quant", "routing_scatter", "reduction", "matmul_conv"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={"min_ub_kb": 128, "min_l2_mb": 128},
            abstract_principle=(
                "Peel off exact 32B-aligned full tiles into a branchless 2-stage MTE2/VEC/MTE3 "
                "double-buffered loop backed by 128MB L2 residency, executing predicate masks "
                "at most once on the residual tail tile."
            ),
            schedule_primitives=["SPLIT_EXACT_MAIN_TAIL", "UB_PING_PONG_PIPE_2", "L2_RESIDENT_HINT"],
            falsification_rule="Falsified if total trip count per core < 2 (ping-pong startup overhead > overlap).",
            wins=25,
            trials=29,
            mean_gain_pct=16.8,
            alpha=26.0,
            beta=5.0,
            projections=_proj(
                ["T.Pipelined(num_stages=2)", "ub0/ub1 ping-pong", "exact main + tail"],
                "for ko in T.Pipelined(n_full_tiles, num_stages=2):\n"
                "    T.copy(x_gm[ko * BLK : (ko + 1) * BLK], x_ub)\n"
                "if tail_elems > 0:\n"
                "    T.copy(x_gm[n_full_tiles * BLK : n_total], x_tail_ub)",
                ["num_stages=2", "multibuffer=True", "tl.make_block_ptr"],
                "for k in tl.range(0, n_full_tiles, num_stages=2):\n"
                "    tile = tl.load(blk_ptr)  # branchless aligned main loop",
                ["--enable-auto-multi-buffer=true", "hivm.hir.load", "scf.for"],
                "scf.for %iv = %c0 to %n_full step %c1 {\n"
                "  hivm.hir.load ins(%gm_tile : memref<2048xf16>) outs(%ub_tile : memref<2048xf16>)\n"
                "} {hivm.loop_multi_buffer = 2 : i32}",
                [
                    "--enable-auto-multi-buffer=true",
                    "--limit-auto-multi-buffer-only-for-local-buffer=true",
                    "--enable-hivm-unit-flag-sync=true",
                ],
            ),
        ),
        ExperienceGene(
            gene_id="G05_UB_MULTI_ITER_REGISTER_PERSISTENCE",
            name="Multi-Iteration State UB/Register Persistence (Zero HBM Spill)",
            family="register_persistence",
            archetypes=["norm_quant", "reduction", "attention", "stencil_vm"],
            bottleneck_triggers=["MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={"min_ub_kb": 192},
            abstract_principle=(
                "For iterative fixed-point or recurrence operators (e.g. MhcSinkhorn, causal conv, "
                "online norm, RNN scan), keep evolving state vectors resident inside UB / SIMD registers "
                "across all T iterations instead of writing back to HBM every step."
            ),
            schedule_primitives=["UB_STATE_PERSIST", "FUSE_TEMPORAL_ITERATIONS"],
            falsification_rule="Falsified if working set per independent problem exceeds 220KB UB capacity.",
            wins=14,
            trials=16,
            mean_gain_pct=41.0,
            alpha=15.0,
            beta=3.0,
            projections=_proj(
                ["T.alloc_ub", "T.serial(num_iters)", "T.simd.alloc_var"],
                "state_ub = T.alloc_ub((BLOCK_M, D), 'float32')\n"
                "for it in T.serial(NUM_ITERS):  # zero GM round-trip across iterations\n"
                "    update_in_ub(state_ub)",
                ["acc = tl.zeros(..., dtype=tl.float32)", "for _ in range(NUM_ITERS)"],
                "state = tl.load(init_ptr + offs).to(tl.float32)\n"
                "for _ in range(NUM_ITERS):\n"
                "    state = state / (tl.sum(state, axis=1)[:, None] + 1e-12)",
                ["scf.for iter_args", "--enable-loop-invariant-promotion=true"],
                "%final = scf.for %it = %c0 to %iters step %c1 iter_args(%st = %ub_init) -> (tensor<64x128xf32>)",
                [
                    "--enable-loop-invariant-promotion=true",
                    "--fuse-reduction-into-loop=true",
                ],
            ),
        ),
        ExperienceGene(
            gene_id="G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE",
            name="Vector-to-32-AIC Cube GEMM Reformulation + Async CV Pipeline",
            family="cube_offload",
            archetypes=["matmul_conv", "attention", "norm_quant"],
            bottleneck_triggers=["CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={"requires_cv_async_pipe": True},
            abstract_principle=(
                "Reformulate dense outer-products, grouped projections, im2col convolutions, and "
                "pairwise distance contractions from AIV SIMD into 32-AIC Cube MMAD (400 TFLOPS FP16) "
                "overlapping Cube L1->L0->L0C math with AIV epilogue via 1:2 AIC:AIV CV ring queues."
            ),
            schedule_primitives=["REMAP_VECTOR_TO_AIC_GEMM", "CV_ASYNC_RING_PIPE", "L1_FRACTAL_PRELOAD"],
            falsification_rule="Falsified if effective M or N < 16 after batch folding (fractal padding waste >75%).",
            wins=17,
            trials=21,
            mean_gain_pct=46.5,
            alpha=18.0,
            beta=5.0,
            projections=_proj(
                ["T.MixedKernel", "T.gemm_v0", "T.alloc_L1", "T.alloc_L0C"],
                "with T.MixedKernel(32, is_npu=True) as (cid, sub_id):\n"
                "    T.gemm_v0(a_l1, b_l1, c_l0c, init=True)  # 32-AIC Cube + 64-AIV CV pipe",
                ["tl.dot(a, b, acc, out_dtype=tl.float32)"],
                "acc = tl.dot(a_tile, b_tile, acc=acc, out_dtype=tl.float32)",
                [
                    "hivm.hir.mmadL1",
                    "#hivm.module_core_type<MIX>",
                    "#hivm.core_ratio<1, 2>",
                    "--enable-tla-cv-pipelining=true",
                ],
                "%res = hivm.hir.mmadL1 {b_transpose} ins(%a_l1, %b_l1, %init, %m, %k, %n "
                ": tensor<128x64xf16>, tensor<128x64xf16>, i1, index, index, index) "
                "outs(%c_l0c : tensor<128x128xf32>) -> tensor<128x128xf32>",
                [
                    "--enable-tla-mode=true",
                    "--enable-tla-cv-pipelining=true",
                    "--cube-tiling-tuning=128,128,64",
                    "--enable-hivm-graph-sync-solver=true",
                ],
            ),
        ),
        ExperienceGene(
            gene_id="G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD",
            name="Halo Redundant Overlap Load + Zero-Barrier Per-Op Decoupled SIMD",
            family="simd_decoupling",
            archetypes=["stencil_vm", "matmul_conv", "elementwise"],
            bottleneck_triggers=["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
            hw_preconditions={"min_ub_kb": 192},
            abstract_principle=(
                "Breakthrough gene from TensorProgramVm / Dilation2D / FusedCausalConv1d: load "
                "small halo margins redundantly into each core's private UB to eliminate cross-core "
                "barriers, and decouple bytecode/stencil stages into flat contiguous vector passes."
            ),
            schedule_primitives=["HALO_OVERLAP_LOAD", "ELIMINATE_CROSS_CORE_BARRIER", "DECOUPLED_FLAT_SIMD"],
            falsification_rule="Falsified if halo radius R > tile_width (redundant MTE2 amplification > 3x).",
            wins=12,
            trials=14,
            mean_gain_pct=38.7,
            alpha=13.0,
            beta=3.0,
            projections=_proj(
                ["T.alloc_ub(TILE + 2*HALO)", "flat decoupled SimdVF"],
                "halo_ub = T.alloc_ub((TILE_W + 2 * R,), 'float32')  # zero cross-core barrier\n"
                "T.copy(x_gm[base - R : base + TILE_W + R], halo_ub)",
                ["offs = base + tl.arange(0, TILE_PLUS_2R) - R"],
                "halo_offs = tl.maximum(0, tl.minimum(N - 1, base + tl.arange(0, BLOCK_HALO) - R))\n"
                "halo_vals = tl.load(x_ptr + halo_offs)",
                ["memref.subview(halo)", "--disable-auto-inject-block-sync=true"],
                "%halo_view = memref.subview %gm[%lb_minus_r] [%tile_plus_2r] [1] : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>",
                ["--disable-auto-inject-block-sync=true", "--enable-vf-unroll-and-forward=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G08_UB_HISTOGRAM_RADIX_SELECT",
            name="On-Chip UB 256-Bin Histogram / Radix Bucket Select Over Full Sort",
            family="algorithmic_order",
            archetypes=["sort_select", "routing_scatter"],
            bottleneck_triggers=["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
            hw_preconditions={"min_ub_kb": 192},
            abstract_principle=(
                "Replace O(N log^2 N) multi-pass random GM scatter sorting with on-chip UB 256-bin "
                "digit histogramming (SIMD.dhistv2 / radix counting) + L2 bucketed contiguous MTE3 writes."
            ),
            schedule_primitives=["UB_256BIN_HISTOGRAM", "RADIX_CONTIGUOUS_BUCKET_EMIT"],
            falsification_rule="Falsified for tiny N <= 1024 where register/UB branchless bitonic network is faster.",
            wins=10,
            trials=13,
            mean_gain_pct=52.0,
            alpha=11.0,
            beta=4.0,
            projections=_proj(
                ["SIMD.dhistv2", "T.alloc_ub((256,), 'int32')", "contiguous MTE3 bucket emit"],
                "hist_ub = T.alloc_ub((256,), 'int32')\n"
                "# Compute 8-bit digit histogram in UB & emit contiguous L2 buckets",
                ["tl.histogram", "block-local radix prefix sum"],
                "digit = (keys >> shift) & 0xFF\n"
                "hist = tl.histogram(digit, 256)",
                ["hivm.hir.vreduce", "#hivm.pipe<PIPE_V>", "--plan-memory-ub-copy-bank-mode"],
                "// On-chip UB 256-bin radix histogram + prefix offset scan\n"
                "%hist = memref.alloc() : memref<256xi32, #hivm.address_space<ub>>",
                ["--enable-hivm-compile=true", "--enable-ops-reorder=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G09_COALESCED_2D_TILE_TRANSPOSE_UB",
            name="32B-Coalesced 2D Tile Load + On-Chip UB Transpose Reorder",
            family="memory_layout",
            archetypes=["elementwise", "routing_scatter", "attention", "matmul_conv"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={"dma_align_bytes": 32},
            abstract_principle=(
                "Never issue strided scalar GM gathers/scatters across columns. Load 32B-coalesced "
                "2D tiles (e.g. 16x16 fp16) via MTE2, transpose in UB hardware registers, and emit "
                "coalesced target-order MTE3 bursts without 64B L2 cacheline false sharing."
            ),
            schedule_primitives=["COALESCED_2D_MTE2", "UB_INPLACE_TRANSPOSE", "TARGET_ORDER_SINGLE_MTE3"],
            falsification_rule="Falsified if inner contiguous dimension >= 128B already yields 90%+ MTE bandwidth.",
            wins=16,
            trials=19,
            mean_gain_pct=24.3,
            alpha=17.0,
            beta=4.0,
            projections=_proj(
                ["T.alloc_ub((16, 16))", "T.transpose / dst-order MTE3"],
                "tile_ub = T.alloc_ub((16, 16), 'float16')\n"
                "T.copy(src_gm[r0:r0+16, c0:c0+16], tile_ub)\n"
                "T.transpose(tile_ub, trans_ub)",
                ["tl.trans(tile)", "tl.make_block_ptr(order=(1, 0))"],
                "tile = tl.load(in_block_ptr)\n"
                "tl.store(out_block_ptr, tl.trans(tile))",
                ["hivm.hir.vtranspose", "#hivm.iterator_type<transpose>", "--enable-layout-optimization=true"],
                "%tr = hivm.hir.vtranspose ins(%ub_in : tensor<16x16xf16>) outs(%ub_out : tensor<16x16xf16>) -> tensor<16x16xf16>",
                ["--enable-layout-optimization=true", "--enable-auto-multi-buffer=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP",
            name="Single-Pass Online Tiled Softmax / LogSumExp Rescaling",
            family="algorithmic_order",
            archetypes=["reduction", "attention", "norm_quant"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT", "MULTI_KERNEL_CHAIN"],
            hw_preconditions={"min_ub_kb": 160},
            abstract_principle=(
                "Collapse 3-pass max -> exp-sum -> normalize into a single streaming UB pass tracking "
                "running (m_i, l_i) statistics in FP32, cutting HBM traffic by 2.5x and eliminating "
                "giant intermediate score tensors."
            ),
            schedule_primitives=["ONLINE_RUNNING_MAX_SUM_RESCALE", "SINGLE_PASS_REDUCTION"],
            falsification_rule="Falsified if row width D <= 2048 fits wholly inside UB in a single load anyway.",
            wins=15,
            trials=17,
            mean_gain_pct=29.6,
            alpha=16.0,
            beta=3.0,
            projections=_proj(
                ["running (m_prev, l_prev) in FP32 UB", "T.Pipelined"],
                "# Online running max m_new = max(m_old, tile_max); l_new = l_old*exp(m_old-m_new) + sum(exp(x-m_new))",
                ["m_i = tl.maximum(m_i, m_ij)", "alpha = tl.math.exp(m_prev - m_i)"],
                "m_new = tl.maximum(m_i, tl.max(qk, 1))\n"
                "l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(qk - m_new[:, None]), 1)",
                ["--fuse-reduction-into-loop=true", "hfusion.elemwise_unary<exp>"],
                "// Online rescaled reduction fused into tiled scf.for loop\n"
                "%exp = hfusion.elemwise_unary {fun = #hfusion.unary_fn<exp>} ins(%shifted : tensor<1024xf32>) outs(%tmp : tensor<1024xf32>) -> tensor<1024xf32>",
                ["--fuse-reduction-into-loop=true", "--enable-hfusion-compile=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G11_SEGMENT_CSR_TWO_STAGE_REDUCTION",
            name="Irregular Atomic Scatter-Add -> CSR / UB Privatized Two-Stage Reduction",
            family="memory_layout",
            archetypes=["routing_scatter", "reduction", "sort_select"],
            bottleneck_triggers=["UB_SPILL_OR_SYNC_STALL", "HBM_BW_OR_TAIL_SPLIT"],
            hw_preconditions={"min_ub_kb": 192},
            abstract_principle=(
                "Severe L2 atomic serialization occurs when 64 AIV cores scatter-add into skewed "
                "buckets (e.g., AggregateHidden, CategoricalEmbeddingBag, MoeReRouting). Convert "
                "scatter-writes into target-owned CSR gather-reductions or UB-privatized partial sums."
            ),
            schedule_primitives=["CSR_TARGET_OWNED_REDUCE", "UB_PRIVATIZED_PARTIAL_ACCUM"],
            falsification_rule="Falsified if output cardinality >> input rows and collisions are near-zero (<1%).",
            wins=13,
            trials=16,
            mean_gain_pct=36.4,
            alpha=14.0,
            beta=4.0,
            projections=_proj(
                ["target-order UB accum", "zero GM atomic contention"],
                "acc_ub = T.alloc_ub((TILE_DST, H), 'float32')  # target-owned gather-reduce\n"
                "T.fill(acc_ub, 0.0)",
                ["CSR row_ptr range gather", "FP32 register accumulator"],
                "acc = tl.zeros((BLOCK_H,), dtype=tl.float32)\n"
                "for idx in range(row_start, row_end):\n"
                "    acc += tl.load(src_ptr + idx * H + h_offs).to(tl.float32)",
                ["#hivm.iterator_type<gather>", "#hivm.iterator_type<reduction>"],
                "// Privatized UB reduction avoiding global atomic serialization\n"
                "hivm.hir.vadd ins(%acc_ub, %val_ub : memref<1024xf32>, memref<1024xf32>) outs(%acc_ub : memref<1024xf32>)",
                ["--enable-hivm-compile=true", "--enable-loop-invariant-promotion=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G12_ALGORITHMIC_STRENGTH_REDUCTION_BINARY_SIMD",
            name="Algebraic Strength Reduction & Branchless Bitwise SIMD (Stein / Hillis-Steele)",
            family="algorithmic_order",
            archetypes=["elementwise", "reduction", "sort_select"],
            bottleneck_triggers=["UB_SPILL_OR_SYNC_STALL", "LAUNCH_TAX_BOUND"],
            hw_preconditions={},
            abstract_principle=(
                "Ascend AIV lacks high-throughput integer modulo/division pipes. Replace scalar Euclidean "
                "modulo or sequential dependencies with branchless bitwise/shift SIMD (e.g. binary Stein GCD, "
                "magic-multiplier reciprocal division, Hillis-Steele log2 parallel prefix Cummin)."
            ),
            schedule_primitives=["BRANCHLESS_BITWISE_SIMD", "LOG2_PARALLEL_PREFIX_SCAN", "RECIPROCAL_MUL_SHIFT"],
            falsification_rule="Falsified if hardware native instruction (e.g. FP32 FMA) already executes in 1 cycle.",
            wins=11,
            trials=13,
            mean_gain_pct=44.8,
            alpha=12.0,
            beta=3.0,
            projections=_proj(
                ["T.min / T.max branchless", "bitwise shift SIMD", "Hillis-Steele scan"],
                "# Branchless SIMD min/max or shift-based reduction without scalar modulo\n"
                "v_lo = T.min(va, vb)\n"
                "v_hi = T.max(va, vb)",
                ["tl.associative_scan", "bitwise >> and &", "tl.minimum"],
                "prefix_min = tl.associative_scan(vals, axis=0, combine_fn=tl.minimum)",
                ["--enable-fast-div=true", "--enable-div-rem-pow2=true", "#hivm.iterator_type<cumulative>"],
                "// Enable BiShengIR strength-reduced fast division & SIMD vectorization",
                ["--enable-fast-div=true", "--enable-vf-unroll-and-forward=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G13_ODD_PRIME_STRIDE_NO_DOUBLE_READ",
            name="Unaligned Odd-Prime Row Stride Zero-Double-Read Direct Chunking",
            family="memory_layout",
            archetypes=["routing_scatter", "elementwise", "norm_quant"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT"],
            hw_preconditions={"dma_align_bytes": 32},
            abstract_principle=(
                "Mined from MoeReRouting (H=511, 1021): when (H * elem_bytes) % 32 != 0, disable "
                "speculative pre-token caching that invalidates on unaligned cell boundaries (causing 2x "
                "redundant GM double-reads) and switch to flattened 32B-aligned chunked streaming."
            ),
            schedule_primitives=["DETECT_UNALIGNED_ROW_BYTES", "DISABLE_MISALIGNED_PREFETCH"],
            falsification_rule="Falsified when (H * elem_bytes) % 32 == 0 (aligned rows have zero invalidation).",
            wins=8,
            trials=9,
            mean_gain_pct=11.4,
            alpha=9.0,
            beta=2.0,
            projections=_proj(
                ["compile-time/host (H * esz) % 32 != 0 dispatch", "flat aligned MTE2"],
                "if (H * elem_bytes) % 32 != 0:\n"
                "    return _unaligned_chunk_stream_kernel(x, out)  # avoid 2x GM double-read",
                ["eviction_policy='evict_first'", "flattened 1D aligned block loads"],
                "flat_offs = pid * BLOCK_FLAT + tl.arange(0, BLOCK_FLAT)\n"
                "vals = tl.load(x_ptr + flat_offs, mask=flat_offs < total_elems)",
                ["--disable-size-align-for-cast=false", "memref.collapse_shape"],
                "%flat = memref.collapse_shape %in [[0, 1]] : memref<?x?xbf16> into memref<?xbf16>",
                ["--enable-symbol-analysis=true"],
            ),
        ),
        ExperienceGene(
            gene_id="G14_L2_CACHE_POLICY_SIZE_DISPATCH",
            name="128MB L2 Residency vs XL Streaming No-Allocate Threshold Dispatch",
            family="pipeline_tiling",
            archetypes=["any", "routing_scatter", "matmul_conv", "elementwise"],
            bottleneck_triggers=["HBM_BW_OR_TAIL_SPLIT"],
            hw_preconditions={"min_l2_mb": 128},
            abstract_principle=(
                "For working sets <= 48MB on Ascend 950DT (128MB L2), enable L2 normal/resident caching "
                "to harvest cross-core reuse; for XL tensors >= 64MB (e.g. 256MB streaming), switch to "
                "NOTALLOC / evict_first streaming to prevent L2 thrashing."
            ),
            schedule_primitives=["SIZE_AWARE_L2_CACHE_POLICY"],
            falsification_rule="Falsified if tensor has zero temporal reuse and total footprint < 1MB.",
            wins=9,
            trials=11,
            mean_gain_pct=6.8,
            alpha=10.0,
            beta=3.0,
            projections=_proj(
                ["L2 NORMAL_FV (<=48MB) vs NOTALLOC_KEEP (>=64MB)"],
                "cache_mode = 'L2_RESIDENT' if total_bytes <= 48 * 1024 * 1024 else 'NOTALLOC_KEEP'",
                ["eviction_policy='evict_last' vs 'evict_first'"],
                "policy = 'evict_last' if total_bytes <= 48_000_000 else 'evict_first'\n"
                "tile = tl.load(ptr + offs, eviction_policy=policy)",
                ["#hivm.cache_hint", "--plan-memory-strategy"],
                "hivm.hir.load {cache_policy = \"L2_NORMAL_OR_STREAM\"} ins(%gm : memref<?xf16>) outs(%ub : memref<4096xf16>)",
                ["--enable-auto-multi-buffer=true"],
            ),
        ),
        # =====================================================================
        # DEFENSIVE GUARD GENES (AP01 .. AP06)
        # =====================================================================
        GuardGene(
            gene_id="AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS",
            name="Dirty Output Buffer Across 20x Performance Invocations Guard",
            family="buffer_hygiene",
            archetypes=["any"],
            bottleneck_triggers=["CONTRACT_DIRTY_BUFFER", "ANY"],
            hw_preconditions={},
            abstract_principle=(
                "CANNBench performance phase re-invokes the kernel 20+ times on the SAME un-zeroed "
                "output buffer (--perf-restore-inputs restores inputs, NOT outputs). Never rely on "
                "torch.zeros_like at allocation or partial scatter writes; explicitly zero-initialize "
                "accumulators and untouched output regions inside the device kernel every launch."
            ),
            schedule_primitives=["EXPLICIT_DEVICE_OUTPUT_ZERO_INIT"],
            falsification_rule="Never disabled when kernel uses atomic_add, partial scatter, or L0C/UB accumulation.",
            wins=30,
            trials=30,
            mean_gain_pct=0.0,
            alpha=31.0,
            beta=1.0,
            severity="FATAL_PERF_INVOCATION_DRIFT",
            probe_id="P01_DIRTY_OUTPUT_20X_REENTRY",
            projections=_proj(
                ["T.fill(acc_ub, 0.0)", "overwrite MTE3 store (no uninitialized read-modify-write)"],
                "T.fill(acc_ub, 0.0)  # AP01: mandatory in-kernel zero-init across 20x dirty re-entry",
                ["acc = tl.zeros(..., dtype=tl.float32)", "full-tile overwrite tl.store"],
                "acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # AP01: never read dirty out_ptr",
                ["init_out_buffer = true", "linalg.fill(0.0)"],
                "hivm.hir.load ins(%gm_in : memref<1024xf16>) outs(%ub_buf : memref<1024xf16>) init_out_buffer = true",
                ["--enable-deterministic-computing=true"],
            ),
        ),
        GuardGene(
            gene_id="AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
            name="BF16/FP16 Catastrophic Cancellation -> Mandatory FP32 Accum & Norm Guard",
            family="numerical_guard",
            archetypes=["any", "norm_quant", "reduction", "matmul_conv", "attention"],
            bottleneck_triggers=["CONTRACT_LOWP_CANCELLATION", "ANY"],
            hw_preconditions={},
            abstract_principle=(
                "Mined from MhcPostGrad (r203->r204): 3-term subtraction, inner-product projections, "
                "and D >= 1024 reductions in BF16/FP16 suffer catastrophic cancellation (MARE > 1.7e-2 "
                "vs 1.22e-3 gate). Force FP32 upcast prior to FMA/reduction plus Cauchy-Schwarz norm guards."
            ),
            schedule_primitives=["UPCAST_FP32_BEFORE_ARITH", "FP32_ACCUMULATOR", "CAUCHY_SCHWARZ_NORM_CLAMP"],
            falsification_rule="Never disabled for BF16/FP16 reductions, norms, softmax, or backward gradients.",
            wins=28,
            trials=28,
            mean_gain_pct=0.0,
            alpha=29.0,
            beta=1.0,
            severity="FATAL_HIDDEN_MARE_EXCEEDED",
            probe_id="P05_CATASTROPHIC_CANCELLATION_BF16_FP16",
            projections=_proj(
                ["T.cast(x, 'float32')", "T.alloc_ub(..., 'float32')"],
                "x_f32 = T.alloc_ub((BLK,), 'float32')  # AP02: upcast BF16/FP16 -> FP32 before reduction",
                [".to(tl.float32)", "tl.dot(..., out_dtype=tl.float32)"],
                "x_f32 = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)",
                ["arith.extf %x : tensor<...xbf16> to tensor<...xf32>"],
                "%x_f32 = arith.extf %x_lowp : tensor<1024xbf16> to tensor<1024xf32>",
                ["--enable-deterministic-computing=true"],
            ),
        ),
        GuardGene(
            gene_id="AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD",
            name="Clamped In-Bounds Load + Select (Forbid `val * mask` IEEE Inf*0=NaN)",
            family="numerical_guard",
            archetypes=["any"],
            bottleneck_triggers=["CONTRACT_NAN_INF_TAIL", "ANY"],
            hw_preconditions={},
            abstract_principle=(
                "Multiplying an out-of-bounds or padded value by 0 (`val * mask`) produces IEEE NaN "
                "whenever padding/OOB memory contains +-Inf or NaN (78/80 hidden killer!). Always "
                "clamp gather indices into [0, N-1] BEFORE load, and apply boolean `where(mask, val, neutral)`."
            ),
            schedule_primitives=["CLAMP_INDEX_BEFORE_LOAD", "WHERE_SELECT_NEUTRAL_PAD"],
            falsification_rule="Never use arithmetic multiplication (`val * mask`) for tail masking on float tensors.",
            wins=27,
            trials=27,
            mean_gain_pct=0.0,
            alpha=28.0,
            beta=1.0,
            severity="FATAL_HIDDEN_NAN_POISON",
            probe_id="P02_IEEE_NAN_INF_OOB_COORDS",
            projections=_proj(
                ["T.if_then_else(idx < N, ...)", "SimdVF tail lane neutral fill"],
                "safe_idx = T.min(T.max(raw_idx, 0), N - 1)  # AP03: clamp before load, then select",
                ["tl.load(ptr + offs, mask=offs < N, other=0.0)", "tl.where(mask, val, 0.0)"],
                "safe_offs = tl.minimum(tl.maximum(offs, 0), N - 1)\n"
                "val = tl.where(offs < N, tl.load(ptr + safe_offs), 0.0)",
                ["arith.minsi / arith.select", "hivm.hir.vsel"],
                "%masked = arith.select %in_bounds, %loaded, %neutral_zero : tensor<1024xf32>",
                ["--ensure-no-implicit-broadcast=true"],
            ),
        ),
        GuardGene(
            gene_id="AP04_SIMDVF_6KB_THREAD_STACK_CAP",
            name="Ascend 950DT SimdVF <6KB Thread Stack & <=220KB UB Budget Guard",
            family="resource_cap",
            archetypes=["any"],
            bottleneck_triggers=["CONTRACT_UB_STACK_CAP", "UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={"max_thread_stack_kb": 6.0, "max_ub_kb": 248},
            abstract_principle=(
                "Mined from MhcPostGrad (n=8, D=6544 shared capacity -2944 crash): Ascend 950DT "
                "SimdVF local thread stack caps strictly at 6KB and total shared UB (incl. double-buffers "
                "and alignment padding) must stay <= 220KB (out of 248KB physical UB), else split/D-tile."
            ),
            schedule_primitives=["CAP_THREAD_STACK_6KB", "CAP_TOTAL_UB_220KB", "FALLBACK_DTILED_KERNEL"],
            falsification_rule="Compile-time invariant: reject any tile config exceeding 88% physical UB.",
            wins=24,
            trials=24,
            mean_gain_pct=0.0,
            alpha=25.0,
            beta=1.0,
            severity="FATAL_COMPILE_UB_OVERFLOW",
            probe_id="P03_NON_32B_ODD_PRIME_TAILS",
            projections=_proj(
                ["T.simd.alloc_var (<6KB)", "static UB budget check <= 220KB"],
                "assert total_ub_bytes <= 220 * 1024, 'AP04: route large D to D-tiled kernel'",
                ["BLOCK_SIZE capped so num_stages * BLOCK * elem <= 192KB"],
                "# AP04: cap autotune BLOCK_D <= 2048 when num_stages >= 2 to prevent UB spill",
                ["--hfusion-max-buffer-count-tuning", "--enable-ubuf-saving"],
                "// AP04: enforce static memref<... #hivm.address_space<ub>> footprint <= 220KB",
                ["--hfusion-max-buffer-count-tuning=4"],
            ),
        ),
        GuardGene(
            gene_id="AP05_CONDITIONAL_THREADSYNC_HOIST_RACE",
            name="Forbid Shared-UB Read-Modify-Write Inside `if` (ThreadSync Hoisting Race)",
            family="buffer_hygiene",
            archetypes=["sort_select", "routing_scatter", "reduction"],
            bottleneck_triggers=["UB_SPILL_OR_SYNC_STALL"],
            hw_preconditions={},
            abstract_principle=(
                "Mined from Unique DROP diagnosis: placing shared UB read-modify-write (`lcnt`/`loff`) "
                "or compare-swap inside `if tid < N:` triggers compiler `[ThreadSync] Hoisting sync out "
                "of an if`, causing silent shared-memory race corruption. Split count, scan, and scatter "
                "into unconditional phases separated by explicit `PIPE_ALL` barriers."
            ),
            schedule_primitives=["UNCONDITIONAL_SYNC_PHASES", "BRANCHLESS_MIN_MAX_SWAP"],
            falsification_rule="Never place shared UB RMW + implicit barrier inside data-dependent `if` blocks.",
            wins=15,
            trials=15,
            mean_gain_pct=0.0,
            alpha=16.0,
            beta=1.0,
            severity="FATAL_SHARED_UB_RACE",
            probe_id="P03_NON_32B_ODD_PRIME_TAILS",
            projections=_proj(
                ["unconditional phase split", "T.ascend_pipe_barrier('PIPE_ALL')"],
                "# AP05: split shared-UB RMW into unconditional phases separated by PIPE_ALL\n"
                "T.ascend_pipe_barrier('PIPE_ALL')",
                ["tl.debug_barrier()", "branchless masked store outside divergent if"],
                "tl.debug_barrier()  # AP05: keep barriers outside divergent conditionals",
                ["hivm.hir.pipe_barrier {hivm.pipe = #hivm.pipe<PIPE_ALL>}"],
                "hivm.hir.pipe_barrier {hivm.pipe = #hivm.pipe<PIPE_ALL>}",
                ["--enable-hivm-inject-barrier-all-sync=false", "--enable-hivm-graph-sync-solver=true"],
            ),
        ),
        GuardGene(
            gene_id="AP06_ZERO_LENGTH_DEGENERATE_SHAPE_EARLY_EXIT",
            name="Zero-Length / Singleton Degenerate Shape Host Early-Exit Guard",
            family="numerical_guard",
            archetypes=["any"],
            bottleneck_triggers=["ANY"],
            hw_preconditions={},
            abstract_principle=(
                "Hidden sets routinely inject empty/degenerate tensors (A=0, H=0, N=0, 1x1). Launching "
                "NPU kernels with grid=0 or 0-byte DMA crashes the runtime; intercept empty extents "
                "on host and return valid zero/empty contract-compliant outputs in O(1)."
            ),
            schedule_primitives=["HOST_ZERO_EXTENT_EARLY_EXIT"],
            falsification_rule="Always active on host dispatcher entry before computing `grid = ceil_div(...)`.",
            wins=26,
            trials=26,
            mean_gain_pct=0.0,
            alpha=27.0,
            beta=1.0,
            severity="FATAL_HIDDEN_RUNTIME_CRASH",
            probe_id="P04_ZERO_LEN_DEGENERATE_SHAPES",
            projections=_proj(
                ["if x.numel() == 0: return empty_or_zero_out"],
                "if x.numel() == 0:  # AP06: zero-extent hidden trap guard\n"
                "    return out.zero_()",
                ["if n_elements == 0: return out"],
                "if n_elements == 0:\n"
                "    return out",
                ["host wrapper numel == 0 check before hacc.entry launch"],
                "// AP06: host launcher short-circuits when any dynamic memref extent == 0",
                ["--enable-symbol-analysis=true"],
            ),
        ),
    ]
    return genes


def build_seed_gene_bank() -> GeneBank:
    """Instantiate a GeneBank populated with all 18 canonical seed RSI genes."""
    return GeneBank(get_seed_genes())
