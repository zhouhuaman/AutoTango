"""Ascend 950DT Field-Proven Hardware, Compiler & Operator Knowledge Distillation -> Tango-KIR.

Distills field-verified Ascend 950DT / TileLang 0.1.15 / Triton-Ascend microarchitectural laws,
compiler/sync traps, L2 ablation boundaries, and algorithmic kernel patterns across 60 benchmark
operators into sanitized Tango-KIR atoms under the `ascend_950dt_field_kb` provenance family
(strictly zero-PII / zero-secret, zero local host paths, offline-deterministic and idempotent):

  1. `simd_vector_isa`        (6): Zero-vintlv 256B even/odd NORM_B16 pairing, 6-stage/5-stage
                                   S.vintlv/vdintlv transpose vs S.vgather2, power-of-2 row-width
                                   bank-conflict cliff, 6-stage S.vdintlv pairwise tree reduce,
                                   1-cycle bf16->int16 order bijection, S.vusqz/vscatter compaction.
  2. `cube_mixed_cv`          (6): Explicit L0 NN_pipe beating L1 NT_pipe (+21%), split L0A/L0B
                                   3-GEMM saturation (364.4 TFLOPS), IEEE-754 power-of-two deferred
                                   scaling + 2/3-dot 16-bit Cube, Shifted-Tail constant-tile dynamic
                                   Cube, T.dual_copy(UB->L1) 16KB/callsite & 3D slice rules,
                                   L1/L0 GEMM mix race ban + native FP32 L1-NT Cube.
  3. `triton_ascend_rules`    (4): Pure affine 2D tl.load (ban tl.minimum -> 860x), ban nonlinear
                                   epilogue in Cube & place tl.where before tl.trans (3.05x),
                                   simt_only vs MTE2 row-burst crossover, FP32 bitmask fp16 split
                                   & persistent 64-core grid cap.
  4. `compiler_sync_pipeline` (6): CrossCoreWaitFlag PIPE_S + const flag_id + NCORES<=32 (507034),
                                   S.mem_bar(VST_VLD) PIPE_V-only isolation (507035), T.Pipelined
                                   pre-loop write / shared-UB single-buffer downgrade, TVM LetStmt
                                   AST blowup fix via T.alloc_var (10.2x), SimdVF fusion/WAR/part=1
                                   m16 guards, static @lru_cache shape + 1D Y-slab + zero SimtVF tax.
  5. `memory_l2_ablation`     (3): 13-op empirical NORMAL_FV (<256MB) ablation & counter-examples,
                                   decoupled large-BLK DMA + per-128 UB Kahan TwoSum + sp-outer L2
                                   broadcast, O(T) sparse KV dedup + metadata cache (aclrtMemcpy<=5).
  6. `algorithmic_kernels`    (4): Chunkwise overflow-proof WY Delta-Rule (G_i-G_j<=0, 5.4x-10x),
                                   exact Y-row coalescing + Q24 int32 + exact rw/OW, zero-cancel
                                   CrossEntropyLoss ln(s)+(rmax-xt) & deferred wide-range bias,
                                   exhaustive zero-LUT fp16 Euclid GCD & ftz_true vdiv vs vselr.
  7. `verification_eval_ops`  (3): Mandatory NaN-Poison Gate for pooled workspaces & unconditional
                                   cached LUT init, exact Eq.3 (B,H) HAP cliff ranking & small-batch
                                   determinism, shared-GPU --skip-install + clean dist/*.whl & 1-proc.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    ensure_safe_write_path,
    sanitize_text,
)
from autotango.kb.genes import BackendProjection, GeneBank
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
    gene_to_kir_atom,
)
from autotango.kb.seed_genes import build_seed_gene_bank

FIELD_KB_PROVENANCE_FAMILY = "ascend_950dt_field_kb"
FIELD_KB_CORPUS_FILENAME = "kir_field_kb_corpus.json"
FIELD_KB_CORPUS_SCHEMA = "autotango.kir_field_kb_corpus.v1"


def _make_projections(
    transforms: Sequence[str],
    tl_snippet: str,
    tr_snippet: str,
    ir_snippet: str,
    tl_flags: Optional[Sequence[str]] = None,
    tr_flags: Optional[Sequence[str]] = None,
    ir_flags: Optional[Sequence[str]] = None,
) -> Dict[str, BackendProjection]:
    prims = list(transforms[:3])
    return {
        "tilelang": BackendProjection(
            backend="tilelang",
            primitives=prims,
            code_snippet=tl_snippet,
            compiler_flags=list(tl_flags or ["TL-only", "tilelang.ascend.language", "T.SimdVF"]),
        ),
        "triton": BackendProjection(
            backend="triton",
            primitives=prims,
            code_snippet=tr_snippet,
            compiler_flags=list(tr_flags or ["multibuffer=True"]),
        ),
        "ascend_npu_ir": BackendProjection(
            backend="ascend_npu_ir",
            primitives=prims,
            code_snippet=ir_snippet,
            compiler_flags=list(
                ir_flags
                or ["--enable-auto-multi-buffer=true", "--enable-tla-mode=true"]
            ),
        ),
    }


def _field_atom(
    *,
    atom_id: str,
    title: str,
    group: str,
    slug: str,
    target_ops: Sequence[str],
    transforms: Sequence[str],
    summary: str,
    tl_snip: str,
    tr_snip: str,
    ir_snip: str,
    kind: str = "optimization",
    archetypes: Optional[Sequence[str]] = None,
    platforms: Optional[Sequence[str]] = None,
    shape_predicates: Optional[Sequence[str]] = None,
    cm_predicates: Optional[Sequence[str]] = None,
    micro_bottlenecks: Optional[Sequence[str]] = None,
    falsifications: Optional[Sequence[str]] = None,
    gain_range: Tuple[float, float] = (12.0, 45.0),
    wins: int = 3,
    trials: int = 3,
    tl_flags: Optional[Sequence[str]] = None,
    tr_flags: Optional[Sequence[str]] = None,
    ir_flags: Optional[Sequence[str]] = None,
) -> KnowledgeAtomIR:
    ops_list = list(target_ops)
    return KnowledgeAtomIR(
        atom_id=atom_id,
        title=title,
        kind=kind,
        provenance={
            "source_family": FIELD_KB_PROVENANCE_FAMILY,
            "field_group": group,
            "category_path": f"field_kb_950dt/{group}/{slug}",
            "target_ops": ops_list,
        },
        semantic_signature=SemanticSignature(
            compute_archetypes=list(archetypes or ["any"]),
            shape_predicates=list(shape_predicates or ["platform == 950DT"]),
            platforms=list(platforms or ["950"]),
        ),
        bottleneck_trigger=BottleneckTrigger(
            cost_model_predicates=list(cm_predicates or ["aiv_vec_ratio > 0.25 || mte2_ratio > 0.30"]),
            microscope_bottlenecks=list(micro_bottlenecks or ["HBM_BW_OR_TAIL_SPLIT"]),
        ),
        canonical_transforms=list(transforms),
        falsification_boundary=list(
            falsifications
            or ["Validate 40/40 (normal + uniform) and wide/degenerate hidden shapes before acceptance."]
        ),
        principle_summary=summary,
        projections=_make_projections(
            transforms=transforms,
            tl_snippet=tl_snip,
            tr_snippet=tr_snip,
            ir_snippet=ir_snip,
            tl_flags=tl_flags,
            tr_flags=tr_flags,
            ir_flags=ir_flags,
        ),
        posterior=AtomPosterior(
            alpha=float(wins + 1),
            beta=float(max(1, trials - wins + 1)),
            wins=wins,
            trials=trials,
            expected_gain_range_pct=gain_range,
            evidence_ops=ops_list[:6],
        ),
    )


_SIMD_VECTOR_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-SIMD-01-ZERO_VINTLV_NORM_B16_PAIR",
        "title": "Zero-vintlv 256B Even/Odd NORM_B16 Load-Store Pairing (4.5-5.4 TB/s)",
        "group": "simd_vector_isa",
        "slug": "zero_vintlv_norm_b16_pair",
        "target_ops": ["Exp", "SwiGlu", "RmsNorm", "AttentionResidual", "EngramGateFusion", "MhcSinkhorn"],
        "archetypes": ["elementwise", "norm_quant", "reduction"],
        "transforms": ["ZeroVintlvEvenOddNormB16", "PreDeinterleaveWeights", "Aligned256BVectorStore"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["dtype in (fp16, bf16)", "aiv_vec_ratio > 0.30"],
        "shape_predicates": ["dtype in (float16, bfloat16)", "inner_dim >= 128"],
        "gain_range": (25.0, 60.0),
        "wins": 6,
        "trials": 6,
        "summary": (
            "Load 128 fp16/bf16 elements via 256B NORM, unpack even/odd lanes via S.vcvt(v16, T.float32, m32, part=0) "
            "and S.vcvt(v16, T.float32, m16, part=1), compute in FP32, and write back directly via "
            "S.vsts(ub, S.vadd(ye_part0, yo_part1, m16), m16, 'NORM_B16') with zero S.vintlv/PK_B32 (1.3x-1.6x, 4.5-5.4 TB/s). "
            "Pre-deinterleave broadcast weights once at kernel entry via S.vdintlv."
        ),
        "falsifications": [
            "STRICT PAIRING REDLINE: part=0/part=1 NORM_B16 store MUST pair ONLY with even/odd NORM loads; "
            "applying it to contiguous [0..63|64..127] accumulators corrupts output into [0,64,1,65,...] (use PK_B32 or S.vintlv first)."
        ],
        "tl_snip": (
            "v16 = S.vld(ub[off], 'NORM')\n"
            "e, o = S.vcvt(v16, T.float32, m32, part=0), S.vcvt(v16, T.float32, m16, part=1)\n"
            "S.vsts(y_ub[off], S.vadd(S.vcvt(ye, dt, m32, part=0, round='ROUND_R'), "
            "S.vcvt(yo, dt, m16, part=1, round='ROUND_R'), m16), m16, 'NORM_B16')"
        ),
        "tr_snip": "x = tl.load(ptr + offs).to(tl.float32); tl.store(out + offs, y.to(out_dtype))  # vectorized 256B burst",
        "ir_snip": "hivm.hir.vcast (even/odd 128xbf16 <-> 2x64xf32) + aligned 256B UB store",
    },
    {
        "atom_id": "KIR-FKB-SIMD-02-SIX_STAGE_VINTLV_TRANSPOSE_VS_VGATHER2",
        "title": "6-Stage S.vintlv (64x64) & 5-Stage Native-16b S.vdintlv/vintlv (32x128) Transpose (3x-10x)",
        "group": "simd_vector_isa",
        "slug": "six_stage_vintlv_transpose",
        "target_ops": ["Cummin", "ROIAlign", "LactTttChunk", "Conv3DBackpropFilter", "KimiDeltaAttention"],
        "archetypes": ["reduction", "stencil_vm", "attention", "matmul_conv"],
        "transforms": ["SixStageVintlvTranspose64x64", "FiveStageNative16bTranspose32x128", "UnifiedHalfStrideButterfly"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["transpose_in_ub == True", "aiv_vec_ratio > 0.35"],
        "shape_predicates": ["tile == 64x64 or 32x128"],
        "gain_range": (200.0, 840.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "On Ascend 950DT, single-pass S.vgather2 with stride=64 hits UB bank conflicts (~25-30 cycles/inst), whereas "
            "S.vintlv is a 1-cycle full-throughput hardware shuffle. 6-stage unified butterfly (src[i], src[i+32]) -> (dst[2i], dst[2i+1]) "
            "transposes 64x64 bit-exact at 3.3x-9.4x speedup (Cummin 6.1x, ROIAlign 7.9x, LaCT 9.4x). For 16-bit 32x128 tiles, "
            "5-stage S.vdintlv/S.vintlv cuts instructions 2.6x-3.0x with zero vcvt and half the UB."
        ),
        "falsifications": [
            "All 6 butterfly stages MUST use unified half-stride (i, i+32) -> (2i, 2i+1); modifying pairing to (2i, 2i+1) breaks the permutation. "
            "For residual tail columns (1 <= N % 64 <= 64), merge directly in SimdVF instead of launching a wasted 64x64 transpose."
        ],
        "tl_snip": (
            "# 6-stage unified butterfly 64x64 bit-exact transpose\n"
            "for stage in range(6):\n"
            "    for i in range(32):\n"
            "        dst[2*i], dst[2*i+1] = S.vintlv(src[i], src[i+32])"
        ),
        "tr_snip": "tile_t = tl.trans(tile_fp32)  # keep transpose in fp32 on Triton-Ascend to avoid fp16 trans bug",
        "ir_snip": "hivm.hir.vtranspose / 6-stage vmerge-interleave 64x64 UB tile",
    },
    {
        "atom_id": "KIR-FKB-SIMD-03-VGATHER2_POW2_BANK_CONFLICT_BOUNDARY",
        "title": "S.vgather2 Power-of-2 Row-Width 12x Bank-Conflict Cliff & 16KB LUT vs vdiv Crossover",
        "group": "simd_vector_isa",
        "slug": "vgather2_pow2_bank_conflict_boundary",
        "target_ops": ["Conv2D", "Gcd", "EmbeddingHashTableLookupOrInsert", "GridSampler3D", "SwiGlu"],
        "archetypes": ["matmul_conv", "elementwise", "routing_scatter", "stencil_vm"],
        "transforms": ["GuardPow2RowWidthFromVgather2", "ElementIndexVgather2", "LUTvsVdivCrossoverGate"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["uses_vgather2 == True"],
        "shape_predicates": ["(W * elem_bytes) % 32 == 0 or lut_bytes <= 16384"],
        "gain_range": (35.0, 200.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "S.vgather2 suffers a 12x UB bank-conflict cliff when striding power-of-2 row widths (W=32/64/128, (W*eb)%32==0; "
            "Conv2D W=64 326us vs W=61 27us), yet beats per-row DMA by 1.6x-3.0x on unaligned prime widths (31/33/61/127). "
            "For LUT lookup, 16KB uint8 S.vgather2 costs ~45-65ns (~3.8 steps of 17ns f16 vdiv(ftz_true)), so zero-LUT wins when "
            "steps<=3 and 16KB LUT wins when saving >=4 vdiv steps. First arg must be a slice buf[0] and indices are element offsets, not bytes."
        ),
        "falsifications": [
            "Passing byte offsets (*4) to S.vgather2(buf[0], idx) triggers ACL 507035 UB OOB; never use S.vgather2 when (W*elem_bytes)%32==0 "
            "(use 2D contiguous T.copy + 1-cycle S.vld/S.vselr instead)."
        ],
        "tl_snip": (
            "if (W * elem_bytes) % 32 == 0:\n"
            "    # 2D aligned DMA + S.vselr (avoids 12x bank conflict)\n"
            "else:\n"
            "    v = S.vgather2(x_raw_ub[0], elem_idx_u32)  # element index, NOT byte offset!"
        ),
        "tr_snip": "# Prefer 2D block_ptr on 32B-aligned widths; use 1D masked gather only on prime unaligned widths",
        "ir_snip": "hivm.hir.vgather guarded by row_bytes % 32 != 0; otherwise 2D hivm.hir.load + vselr",
    },
    {
        "atom_id": "KIR-FKB-SIMD-04-VDINTLV_PAIRWISE_TREE_REDUCE",
        "title": "Batch 6-Stage S.vdintlv Pairwise Tree Reduction (6x-38x Fewer Ops, 0.0 vs FP64)",
        "group": "simd_vector_isa",
        "slug": "vdintlv_pairwise_tree_reduce",
        "target_ops": ["MhcPostGrad", "RmsNorm", "LayerNorm", "Softmax", "CrossEntropyLoss"],
        "archetypes": ["reduction", "norm_quant"],
        "transforms": ["BatchVdintlvPairwiseTreeReduce", "ExactKnuthTwoSumTree", "SingleLinearVectorStore"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["num_accum_vectors in [4, 64]"],
        "shape_predicates": ["K_accum <= 64", "lane == 64"],
        "gain_range": (15.0, 55.0),
        "wins": 3,
        "trials": 3,
        "summary": (
            "When horizontally summing K in [1..64] 64-lane FP32 accumulators, 6 rounds of S.vdintlv(V[2j], V[2j+1]) + "
            "S.vadd (or Knuth TwoSum) collapse all K sums in strict linear order [0..K-1] into one 64-lane vector written by a "
            "single S.vsts—cutting instructions 6x-38x vs K*vcadd+vselr scatter loops with 0.000e+00 error vs FP64."
        ),
        "falsifications": [
            "For K <= 2 vectors, direct S.vcadd is cheaper than a 6-stage tree; always pad K to power-of-two with zero vectors."
        ],
        "tl_snip": (
            "# 6-stage S.vdintlv pairwise reduction packs K<=64 row sums linearly into v[0]\n"
            "for stage in range(6):\n"
            "    for j in range(32 >> stage):\n"
            "        a, b = S.vdintlv(v[2*j], v[2*j+1])\n"
            "        v[j] = S.vadd(a, b, m32)"
        ),
        "tr_snip": "row_sums = tl.sum(acc_2d, axis=1)  # compiler tree reduction across K rows",
        "ir_snip": "hivm.hir.vreduce pairwise binary tree across K<=64 aligned FP32 accumulators",
    },
    {
        "atom_id": "KIR-FKB-SIMD-05-BF16_INT16_ORDER_BIJECTION",
        "title": "1-Cycle BF16->INT16 Order-Preserving Bijection for Native 128-Lane ArgMax/Cummin",
        "group": "simd_vector_isa",
        "slug": "bf16_int16_order_bijection",
        "target_ops": ["Cummin", "ArgMax", "TopK", "NMS"],
        "archetypes": ["reduction", "sort_select"],
        "transforms": ["BF16ToInt16OrderBijection", "Native128LaneInt16Compare", "ZeroVcvtVintlvInt64Unpack"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["dtype == bfloat16", "op in (cummin, argmax, topk)"],
        "shape_predicates": ["dtype == bfloat16", "N <= 32767"],
        "gain_range": (25.0, 80.0),
        "wins": 4,
        "trials": 4,
        "summary": (
            "Map bfloat16 bit patterns in 1-2 cycles to order-preserving int16x128: key = -mag if neg else +mag, with +-0.0->0 "
            "and NaN->-32768 (Cummin) or +32767 (ArgMax). PyTorch NaN-override & tie-break semantics collapse into a single 1-cycle "
            "S.vcmp(a, b, m16, 'lt'/'gt') with zero vcvt, zero nan_flag PIPE_S stalls, and 3-op S.vintlv int16->int32->int64 index unpack "
            "(1.5x-1.8x speedup across Cummin & ArgMax)."
        ),
        "falsifications": [
            "Int16 index tracking requires N <= 32767; for N > 32767 promote index register to int32 while keeping int16 key comparison. "
            "Verify NaN sentinel sign matches operator semantics (-32768 for min/cummin, +32767 for max/argmax)."
        ],
        "tl_snip": (
            "bits = T.reinterpret('int16x128', x_bf16)\n"
            "mag = S.vand(bits, 0x7FFF); is_nan = S.vcmps(mag, 0x7F80, m16, 'gt')\n"
            "signed_k = S.vsel(S.vsub(z16, mag, m16), mag, S.vcmps(bits, 0, m16, 'lt'))\n"
            "key = S.vsel(nan_sentinel_16, signed_k, is_nan)"
        ),
        "tr_snip": "bits = x.to(tl.int16, bitcast=True); mag = bits & 0x7FFF  # order-preserving signed key",
        "ir_snip": "arith.bitcast bf16->i16 + bitwise sign-magnitude to two's-complement key with NaN sentinel",
    },
    {
        "atom_id": "KIR-FKB-SIMD-06-VUSQZ_VSCATTER_STREAM_COMPACTION",
        "title": "950DT Hardware S.vusqz/S.vscatter Compaction & S.dhistv2 Primitives (Cost-Gated)",
        "group": "simd_vector_isa",
        "slug": "vusqz_vscatter_stream_compaction",
        "target_ops": ["TopK", "Unique", "Gcd", "MoeReRouting"],
        "archetypes": ["sort_select", "routing_scatter"],
        "transforms": ["HardwareDhistv2Histogram", "VusqzVscatterActiveCompaction", "DoubleBufferConflictGate"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["variable_iteration_convergence == True || histogram_radix == True"],
        "shape_predicates": ["body_cycles_per_vec > 30"],
        "gain_range": (20.0, 200.0),
        "wins": 3,
        "trials": 4,
        "summary": (
            "Ascend 950DT exposes 1-2 cycle hardware primitives: S.dhistv2/S.chistv2 (256-bin histogram), S.vsqz (mask pack), "
            "S.vusqz (exclusive prefix popcount), and S.vscatter (UB vector scatter). In-place compaction (~8 cycles/vec) cuts "
            "variable-step Euclid/filtering work 2.2x-3.0x with mathematical monotonicity (base + ex <= v*W + lane)."
        ),
        "falsifications": [
            "FALSIFIED FOR LIGHTWEIGHT BODIES: S.vscatter writing to y_ub adds ~8 cycles/vec bank conflict and disables AutoSchedule "
            "y_ub:2 double-buffering (regressed Gcd c04/c05 1.15x-1.35x). Use S.vscatter compaction ONLY when per-vector compute >30 cycles "
            "with steep active-lane decay, and prefer register-resident Bitonic over UB S.mem_bar Bitonic (3x-10x faster)."
        ],
        "tl_snip": (
            "ex = S.vusqz(active_mask, 'int32')  # 1-cycle exclusive prefix count\n"
            "S.vscatter(val, dst_ub[0], S.vadd(ex, base_v, m32), active_mask)"
        ),
        "tr_snip": "# Radix 256-bin histogram + prefix compaction in SRAM before global emit",
        "ir_snip": "hivm.hir.vgather/vscatter active-lane compaction gated by compute_cycles > 30",
    },
]

_CUBE_MIXED_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-CUBE-01-EXPLICIT_L0_NN_PIPE_BEATS_L1_NT",
        "title": "Explicit L0A/L0B NN_pipe (271.7 TFLOPS) Beats L1 NT_pipe (+21%) & Elides Transpose",
        "group": "cube_mixed_cv",
        "slug": "explicit_l0_nn_pipe_beats_l1_nt",
        "target_ops": ["Conv2D", "GroupedMatmul", "QuantMatmul", "WeightQuantBatchMatmul", "KimiDeltaAttention"],
        "archetypes": ["matmul_conv", "attention"],
        "transforms": ["ExplicitL0AL0BNNGemm", "ElideWeightLayoutTranspose", "Exact16MultipleTileBM_BN"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["transpose_B == False || layout == NCHW"],
        "shape_predicates": ["M >= 16", "N >= 16", "K >= 16"],
        "gain_range": (21.0, 80.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "TileLang L1 T.gemm(a_l1, b_l1, c_l0) only supports NT (transpose_B=True, 225.1 TFLOPS fp16). Explicit two-level L0 staging "
            "(T.alloc_l0a + T.alloc_l0b + T.gemm(a_l0, b_l0, c_l0, transpose_B=False)) natively supports NN at 271.7 TFLOPS (+21% faster!) "
            "and completely eliminates NCHW->NHWC and W[E,K,N] transpose kernels (Conv2D 1x1 1.79x). Also use exact 16-multiple BM/BN "
            "(e.g. BM=80, BN=48 for C=65/33) to eliminate 2x-4x wasted MACs."
        ),
        "falsifications": [
            "L0A/L0B capacities are 64KB each; ensure BM*KSUB*eb <= 64KB and KSUB*BN*eb <= 64KB (prefer KSUB=64 for fp16/bf16)."
        ],
        "tl_snip": (
            "a_l0 = T.alloc_l0a((BM, KSUB), dt); b_l0 = T.alloc_l0b((KSUB, BN), dt)\n"
            "T.copy(a_l1[:, k0:k0+KSUB], a_l0); T.copy(b_l1[k0:k0+KSUB, :], b_l0)\n"
            "T.gemm(a_l0, b_l0, c_l0, transpose_B=False, clear_accum=(k0 == 0))"
        ),
        "tr_snip": "acc = tl.dot(a_tile, b_tile, acc=acc, out_dtype=tl.float32)  # avoid pre-transposing B when NN fits",
        "ir_snip": "hivm.hir.load L1->L0A/L0B + hivm.hir.mmadL1 {transpose_b = false}",
        "tl_flags": ["TL-only", "T.MixedKernel", "Explicit-L0-NN"],
    },
    {
        "atom_id": "KIR-FKB-CUBE-02-SPLIT_L0_THREE_GEMM_SATURATION",
        "title": "Independent Split L0A/L0B Buffers (wh/wl, xh/xl) Saturating 3-GEMM at 364.4 TFLOPS",
        "group": "cube_mixed_cv",
        "slug": "split_l0_three_gemm_saturation",
        "target_ops": ["Conv2D", "Conv3DBackpropFilter", "LactTttChunk", "FlashAttentionScoreGradEnhance"],
        "archetypes": ["matmul_conv", "attention"],
        "transforms": ["SplitL0AL0BFor3TermCube", "EliminatePipeMToMTE1Stall", "MultiTapIndependentL1DoubleBuf"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["fp32_emulated_x3s == True || multi_tap_conv == True"],
        "shape_predicates": ["dtype == float32", "flops >= 1e9"],
        "gain_range": (30.0, 78.0),
        "wins": 4,
        "trials": 4,
        "summary": (
            "In 2-split FP16 3-GEMM FP32 emulation (CH=AH@BH, CL=AH@BL+AL@BH), reusing a single L0A/L0B forces serial "
            "PIPE_M->PIPE_MTE1 stalls between the 3 GEMMs. Splitting into independent wh_l0/wl_l0 (32KB) + xh_l0/xl_l0 (64KB) "
            "eliminates all inter-GEMM stalls and reaches 364.4 TFLOPS (Conv2D c05: 1121->630us, 1.78x). For Kw=5 multi-tap Conv3D, "
            "allocate 5 independent double-buffered x0_l1..x4_l1 (224KB <= 512KB L1) to unblock MTE2/Cube overlap."
        ),
        "falsifications": [
            "Total L0A (wh+wl) must stay <= 64KB and total L0B (xh+xl) <= 64KB; HF32 (163.98 TFLOPS) fails strict native FP32 gates (MERE<=6e-5)."
        ],
        "tl_snip": (
            "wh_l0 = T.alloc_l0a((BM, KSUB), 'float16'); wl_l0 = T.alloc_l0a((BM, KSUB), 'float16')\n"
            "xh_l0 = T.alloc_l0b((KSUB, BN), 'float16'); xl_l0 = T.alloc_l0b((KSUB, BN), 'float16')\n"
            "T.gemm(wh_l0, xh_l0, c_l0, transpose_B=False, clear_accum=init)\n"
            "T.gemm(wh_l0, xl_l0, c_l0, transpose_B=False, clear_accum=False)\n"
            "T.gemm(wl_l0, xh_l0, c_l0, transpose_B=False, clear_accum=False)"
        ),
        "tr_snip": "# Keep hi/lo operands in separate registers across 3 tl.dot calls into one fp32 accumulator",
        "ir_snip": "Dedicated L0A/L0B buffer slots per hi/lo split feeding single L0C fp32 accumulator",
        "tl_flags": ["TL-only", "Explicit-L0-Split", "x3s-FP32"],
    },
    {
        "atom_id": "KIR-FKB-CUBE-03-POWER_OF_TWO_DEFERRED_SCALE_CUBE",
        "title": "Zero-vdiv IEEE-754 Power-of-Two Deferred Scaling + 2/3-Dot 16-bit Cube (Zero ULP)",
        "group": "cube_mixed_cv",
        "slug": "power_of_two_deferred_scale_cube",
        "target_ops": ["SparseLightningIndexerGradKLLossEnhance", "LactTttChunk", "FlashAttentionScoreGradEnhance"],
        "archetypes": ["attention", "matmul_conv"],
        "transforms": ["IEEE754PowerOfTwoExponentScale", "DeferredResidualNormScale", "TwoOrThreeDotHighPrecisionCube"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE"],
        "cm_predicates": ["fp16_underflow_or_cancellation_risk == True"],
        "shape_predicates": ["dtype in (float16, bfloat16, float32)"],
        "gain_range": (60.0, 500.0),
        "wins": 4,
        "trials": 4,
        "summary": (
            "S.vdiv(1024, max_abs, precision='ftz_true') has ~1e-4 error that amplifies under cancellation to 0.31 MARE. "
            "Extract the IEEE-754 exponent in 2 cycles (eb = bits & 0x7F800000) to form exact power-of-two scale 2^(9-E) and "
            "unscale 2^(E-9) so sc*unsc == 1.0 with ZERO ULP error and bit-exact fp16 mantissas (QL=0). Defer exact 1/norm remainder "
            "downstream to drop 3-dot -> exact 2-dot (-33% MACs, -50% pack write), or stack 3 fp16 dots (33-bit > FP32 24-bit) at 215-430 TFLOP/s."
        ),
        "falsifications": [
            "For extreme 128-way collision fp16 cancellation (tasks*topk > 80*tkv), route only the collision tail to exact FP32 fallback; "
            "for Muon 5-step Newton-Schulz, never drop ga below 2-dot precision (NS amplifies noise 30x-100x)."
        ],
        "tl_snip": (
            "eb = S.vand(T.reinterpret('int32x64', mx), 0x7F800000)\n"
            "sc = T.reinterpret('float32x64', S.vsub(S.vdup(0x44000000, T.int32), eb))\n"
            "unsc = T.reinterpret('float32x64', S.vsub(eb, S.vdup(0x04800000, T.int32)))  # sc * unsc == 1.0 exact!"
        ),
        "tr_snip": "eb = mx.to(tl.int32, bitcast=True) & 0x7F800000  # exact power-of-two scale before fp16 tl.dot",
        "ir_snip": "arith.andi 0x7F800000 exponent extraction -> zero-ULP power-of-two pre/post Cube scaling",
    },
    {
        "atom_id": "KIR-FKB-CUBE-04-SHIFTED_TAIL_DYNAMIC_CUBE",
        "title": "Shifted-Tail Dynamic AI Cube: Same-Core Overlapping Tail Eliminating FixPipe Slicing",
        "group": "cube_mixed_cv",
        "slug": "shifted_tail_dynamic_cube",
        "target_ops": ["GroupedMatmul", "GroupedMatmulSwigluQuant", "QuantMatmul", "WeightQuantBatchMatmul"],
        "archetypes": ["matmul_conv"],
        "transforms": ["ShiftedTailSameCoreOverlap", "ConstantTileFixPipe", "ZeroDynamicSliceCorruption"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["ragged_group_rows == True", "M_group % BM != 0"],
        "shape_predicates": ["rows_g >= BM", "rows_g % BM != 0"],
        "gain_range": (25.0, 90.0),
        "wins": 3,
        "trials": 3,
        "summary": (
            "TileLang Ascend FixPipe (L0C->GM) requires constant full BM rows; dynamic tail slicing c_l0[0:ml] corrupts tail rows. "
            "For any unaligned/prime expert row count (rows_g >= BM), bind both the penultimate tile r0_last and shifted final tile "
            "r1_last = eg - BM to the SAME AIC core sequentially: zero write races, zero dynamic slicing, 100% constant (BM,BN,BK) "
            "with MERE=0.000000 (GroupedMatmul 14/20 cases at 200+ TFLOP/s, 1.28x HAP)."
        ),
        "falsifications": [
            "Requires rows_g >= BM; for tiny groups with rows_g < BM, route to padded small-M kernel or vector GEMV."
        ],
        "tl_snip": (
            "# Bind penultimate and shifted final tile (eg - BM) to same core -> 100% constant BM FixPipe\n"
            "for r0 in (r0_last, eg - BM):\n"
            "    T.copy(c_l0, Y[r0:r0+BM, n0:n0+BN])  # zero dynamic slice, zero cross-core race"
        ),
        "tr_snip": "# Execute shifted final tile r1 = eg - BM on same PID to avoid partial-row tail divergence",
        "ir_snip": "Constant-extent hivm.hir.fixpipe store with same-core sequential shifted tail tile",
    },
    {
        "atom_id": "KIR-FKB-CUBE-05-DUAL_COPY_UB_L1_CALLSITE_BUDGET",
        "title": "T.dual_copy(UB->L1) 16KB/Callsite UB Tax & 3D-Slice Corruption Consolidation",
        "group": "cube_mixed_cv",
        "slug": "dual_copy_ub_l1_callsite_budget",
        "target_ops": ["LactTttChunk", "KimiDeltaAttention", "GroupedMatmul", "FlashAttentionScoreGradEnhance"],
        "archetypes": ["attention", "matmul_conv"],
        "transforms": ["ConsolidateDualCopyCallsites", "Split2DL1No3DSlice", "OnChipMultiIterCubeFusion"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["uses_dual_copy_ub_to_l1 == True"],
        "shape_predicates": ["dual_copy_callsites > 2"],
        "gain_range": (50.0, 140.0),
        "wins": 4,
        "trials": 4,
        "kind": "guard",
        "summary": (
            "TileLang Ascend reserves an independent 16KB nd2nz UB scratchpad for EVERY distinct T.dual_copy(UB->L1) callsite "
            "(never reused even when shared-memory reuse is enabled), so 8 callsites burn 128KB UB and trigger Z3 OOM. Also, "
            "T.dual_copy(UB->L1) into a 3D slice s_l1[hl, :, :] corrupts data (err=0.498). Consolidating into <=2 callsites with "
            "unified ws_l1 and separate 2D sh_l1/sl_l1 saves 96KB UB, drops err to 5e-7, and unlocks 1-kernel on-chip 5-iter Muon NS (2.4x)."
        ),
        "falsifications": [
            "Audit IR/AST count of T.dual_copy(UB->L1) callsites: if >2, factor into a loop or unified workspace; never index 3D L1 slices in dual_copy."
        ],
        "tl_snip": (
            "# Separate 2D L1 buffers (no 3D s_l1[hl,...]) and <=2 T.dual_copy callsites\n"
            "sh_l1 = T.alloc_l1((BM, K), 'float16'); sl_l1 = T.alloc_l1((BM, K), 'float16')\n"
            "T.dual_copy(s16h_ub, sh_l1); T.dual_copy(s16l_ub, sl_l1)"
        ),
        "tr_snip": "# Reuse bounded SRAM staging tiles across CV iterations to prevent workspace/UB blowup",
        "ir_snip": "Single-callsite hivm.hir.nd2nz with 2D memref operands (avoid 3D subview lowering hazard)",
    },
    {
        "atom_id": "KIR-FKB-CUBE-06-L1_L0_GEMM_MIX_RACE_AND_NATIVE_FP32_CUBE",
        "title": "Ban Mixing Implicit L1-GEMM & Explicit L0-GEMM (L0B Race) + Native FP32 L1-NT Cube",
        "group": "cube_mixed_cv",
        "slug": "l1_l0_gemm_mix_race_and_fp32_cube",
        "target_ops": ["SparseFlashAttention", "FftConv", "MLA", "GQA", "KimiDeltaAttention"],
        "archetypes": ["attention", "matmul_conv"],
        "transforms": ["UnifyExplicitL0AL0BGemm", "EnforceNd2nzRowsMod16", "NativeFP32L1NTCube"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "CUBE_OFFLOAD_CANDIDATE"],
        "cm_predicates": ["mixed_two_gemm_kernel == True || exact_fp32_small_gemm == True"],
        "shape_predicates": ["HM >= 16", "BM >= 32", "ROWS % 16 == 0"],
        "gain_range": (20.0, 300.0),
        "wins": 4,
        "trials": 4,
        "kind": "guard",
        "summary": (
            "Mixing implicit L1-GEMM (T.gemm(q_l1, k_l1, s_l0c)) and explicit L0-GEMM (T.gemm(p_l0a, v_l0b, o_l0c)) in one "
            "CV-Mix kernel hides L0A/L0B occupancy from AutoSchedule, causing an unguarded PIPE_M->PIPE_MTE1 L0B race (MERE=0.0077). "
            "Unifying ALL GEMMs to explicit L0A/L0B fixes MERE to 1.18e-5; also enforce ROWS%16==0 for nd2nz_copy. Separately, "
            "TileLang 0.1.15 supports native float32 L1-NT T.gemm at rel=1.0e-7 (zero 3-term split needed for FFT/small FP32 Cube)."
        ),
        "falsifications": [
            "Native FP32 Cube throughput is ~25-27 TFLOPS vs 215-430 TFLOPS for 16-bit Cube; use native FP32 only when accuracy/FLOP ratio favors 1-pass over 3-dot."
        ],
        "tl_snip": (
            "# Unify BOTH Q@K^T and P@V to explicit L0A/L0B so AutoSchedule tracks PIPE_M<->PIPE_MTE1\n"
            "T.copy(q_l1, q_l0a); T.copy(k_l1, k_l0b); T.gemm(q_l0a, k_l0b, s_l0c, transpose_B=True)\n"
            "T.copy(p_l1, p_l0a); T.copy(v_l1, v_l0b); T.gemm(p_l0a, v_l0b, o_l0c, transpose_B=False)"
        ),
        "tr_snip": "# Keep consistent tl.dot staging across chained QK/PV matmuls with explicit sync_solver",
        "ir_snip": "Explicit hivm.hir.load L1->L0A/L0B for every mmadL1 in MIX kernel + ROWS%16==0 nd2nz guard",
    },
]

_TRITON_ASCEND_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-TRITON-01-AFFINE_TL_LOAD_NO_MINIMUM_860X",
        "title": "Triton-Ascend 860x Law: Pure Affine 2D tl.load (Ban tl.minimum & 1D Broadcast Mask)",
        "group": "triton_ascend_rules",
        "slug": "affine_tl_load_no_minimum_860x",
        "target_ops": ["QuantMatmul", "GroupedMatmul", "GroupedMatmulSwigluQuant", "WeightQuantBatchMatmul"],
        "archetypes": ["matmul_conv"],
        "transforms": ["PureAffine2DLoadForDot", "ConstexprStridesForND2NZ", "Full2DBoundaryMask"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["backend == triton", "uses_tl_dot == True"],
        "shape_predicates": ["M >= 16", "K >= 16"],
        "gain_range": (200.0, 86000.0),
        "wins": 5,
        "trials": 5,
        "kind": "guard",
        "summary": (
            "Wrapping 2D tl.load indices feeding tl.dot in tl.minimum(m, M-1) or using non-constexpr strides destroys Triton-Ascend "
            "MLIR 2D ND2NZ DMA analysis and degrades to scalar elementwise gather (58,476us -> 68.03us = 859.6x speedup once removed!). "
            "Likewise, passing a 1D broadcast mask (k_mask[None,:]) silently ignores other=0 and leaks NaN into tl.dot; always pass "
            "full 2D mask (m_mask[:,None] & k_mask[None,:]) with pure linear affine offsets."
        ),
        "falsifications": [
            "Verified on QuantMatmul and GroupedMatmul: never clamp pointer indices with tl.minimum/tl.maximum inside tl.dot loops; rely on 2D mask + other=0."
        ],
        "tl_snip": "# TileLang equivalent: constant-shape T.copy(A[m0:m0+BM, k0:k0+BK], a_l1) with affine indexing",
        "tr_snip": (
            "offs_m = pid_m * BM + tl.arange(0, BM)\n"
            "offs_k = k0 + tl.arange(0, BK)\n"
            "a = tl.load(A + offs_m[:, None] * STRIDE_AM + offs_k[None, :] * STRIDE_AK,\n"
            "            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)  # NO tl.minimum!"
        ),
        "ir_snip": "Affine memref.subview with constant strides enabling hivm.hir.nd2nz block DMA",
        "tr_flags": ["STRIDE: tl.constexpr", "2D-mask", "no-tl.minimum"],
    },
    {
        "atom_id": "KIR-FKB-TRITON-02-CUBE_NONLINEAR_EPILOGUE_AND_WHERE_BEFORE_TRANS",
        "title": "Decouple Nonlinear Epilogue from Triton Cube & Place tl.where Before tl.trans (3.05x)",
        "group": "triton_ascend_rules",
        "slug": "cube_nonlinear_epilogue_where_before_trans",
        "target_ops": ["GroupedMatmulSwigluQuant", "GroupedMatmul", "DequantSwigluQuant"],
        "archetypes": ["matmul_conv", "norm_quant"],
        "transforms": ["PureLinearCubePlusTileLangSIMD", "WhereBeforeTransInDot", "OutOfLoopKMod16ZeroPad"],
        "micro_bottlenecks": ["CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["backend == triton", "has_nonlinear_epilogue == True || has_safe_mask_trans == True"],
        "shape_predicates": ["K % 16 != 0 or N % 16 != 0 or has_swiglu == True"],
        "gain_range": (40.0, 300.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "Three measured Triton-Ascend Cube cliffs: (1) placing tl.sigmoid/tl.exp inside a Triton tl.dot kernel incurs a 35-55us "
            "CV serialization cliff—keep Cube pure linear (with BK=512 across all BM) and run SwiGLU+Quant in a 64-core TileLang SimdVF; "
            "(2) placing tl.where AFTER tl.trans(b) causes a 3.05x CV stall (146.7->48.2us)—always apply tl.where BEFORE tl.trans; "
            "(3) avoid in-loop tl.where for K%16!=0 (5x slowdown & UB overflow)—pre-pad K%16!=0 in a fast copy kernel so main Cube runs SAFE_MASK=False."
        ),
        "falsifications": [
            "Keep SAFE_MASK strictly scoped to (use_trans_w and N%16!=0); expanding SAFE_MASK to K%16!=0 triggers a 6.3x CV stall."
        ],
        "tl_snip": "# Keep Cube GEMM linear; run nonlinear SwiGLU + quant in dedicated 64-core TileLang T.SimdVF",
        "tr_snip": (
            "b_nk = tl.load(W_ptr, mask=n_mask[:, None] & k_mask[None, :], other=0.0)\n"
            "if SAFE_MASK:\n"
            "    b_nk = tl.where(n_mask[:, None] & k_mask[None, :], b_nk, 0.0)  # BEFORE tl.trans!\n"
            "b = tl.trans(b_nk)"
        ),
        "ir_snip": "Keep Cube loop free of vector transcendentals; place hivm.hir.vsel before transpose",
    },
    {
        "atom_id": "KIR-FKB-TRITON-03-SIMT_ONLY_VS_MTE2_DMA_CROSSOVER",
        "title": "SIMT_ONLY (num_warps=16, BLOCK=512) vs TileLang MTE2 Row-Burst Crossover Law",
        "group": "triton_ascend_rules",
        "slug": "simt_only_vs_mte2_dma_crossover",
        "target_ops": ["EmbeddingHashTableLookupOrInsert", "CategoricalEmbeddingBag", "ScatterBlockUpdate", "Scatter", "ROIAlign"],
        "archetypes": ["routing_scatter", "stencil_vm"],
        "transforms": ["DualEngineSIMTvsMTE2Crossover", "MatchBlock512To16Warps", "FuseResolveEmitSingleLaunch"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
        "cm_predicates": ["indirect_gather_scatter == True"],
        "shape_predicates": ["row_bytes <= 128 or D % 8 != 0 or total_bytes < 262144"],
        "gain_range": (80.0, 550.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "Ascend 950DT MTE2 has a ~28ns/descriptor issue-rate floor. For small/unaligned indirect gather/scatter (D*eb <= 128B, "
            "D%8 != 0, or <256KB), Triton compile_mode='simt_only' with num_warps=16 & BLOCK=512 (512 threads hiding L2/HBM latency, "
            "0.70us launch floor) beats per-row T.copy by 2.3x-50x (EHT D=13: 226->36.8us; CEB D=64: 105->16.1us). Conversely, "
            "for aligned large rows (D>=256, 32B-aligned, >=256KB), 64-core 2-stage TileLang MTE2/MTE3 Row-Burst wins 1.3x-2.6x."
        ),
        "falsifications": [
            "Never use BLOCK=256 with num_warps=16 (wastes half the 512 threads, 3.9x slower); never use TileLang SimtVF direct GM copy when aligned MTE2 burst applies (2x-10x slower)."
        ],
        "tl_snip": (
            "# Dual-engine dispatch: Engine A SimtVF/SIMT_ONLY for row_bytes<=128; Engine B 2-stage MTE2 Row-Burst for D>=256\n"
            "if row_bytes <= 128 and total_lookups >= 4096: run_simt_warp_gather()\n"
            "else: run_tilelang_2stage_mte2_row_burst()"
        ),
        "tr_snip": (
            "@triton.jit\n"
            "def gather_simt(..., BLOCK: tl.constexpr = 512): ...  # launch with compile_mode='simt_only', num_warps=16"
        ),
        "ir_snip": "Route D*eb<=128B irregular gather to SIMT warp engine; route aligned D>=256 to 2-stage MTE2 DMA",
        "tr_flags": ["compile_mode='simt_only'", "num_warps=16", "BLOCK=512"],
    },
    {
        "atom_id": "KIR-FKB-TRITON-04-TRITON_FP16_SPLIT_BITMASK_AND_PERSISTENT_GRID",
        "title": "Triton-Ascend FP32 Bitmask Split (Defeat truncf->extf Fold) & 64-Core Persistent Cap",
        "group": "triton_ascend_rules",
        "slug": "triton_fp16_split_bitmask_persistent_grid",
        "target_ops": ["ScatterBlockUpdate", "LactTttChunk", "Conv2D", "SparseLightningIndexerGradKLLossEnhance"],
        "archetypes": ["matmul_conv", "routing_scatter", "attention"],
        "transforms": ["FP32BitmaskHiLoSplit", "FP32TransposeBeforeFP16Cast", "CapSub5usGridTo64Persistent"],
        "micro_bottlenecks": ["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["backend == triton", "t_hw_us < 5.0 || fp32_emulated_split == True"],
        "shape_predicates": ["num_tiles > 64 or dtype == float32"],
        "gain_range": (50.0, 2000.0),
        "wins": 4,
        "trials": 4,
        "kind": "guard",
        "summary": (
            "Three Triton-Ascend MLIR/runtime invariants: (1) x - x.to(tl.float16).to(tl.float32) is silently folded to 0 by MLIR "
            "canonicalizer—use FP32 bitmask hi_i = (x.to(tl.int32, bitcast=True) + 4096) & (-8192); (2) tl.trans(x.to(tl.float16)) "
            "silently corrupts data—transpose in FP32 before fp16 cast; (3) launching grid=(T,) (T=256..4096) on sub-5us kernels "
            "pays 2-3us per 64-core wave (3.3x-22x cliff)—cap to persistent 64-core grid."
        ),
        "falsifications": [
            "Verified on ScatterBlockUpdate (c15: 29.74->1.34us) and multi-dot FP32 emulation; check hi+lo residual nonzero via unit test."
        ],
        "tl_snip": "# In TileLang, prefer native S.vcvt + persistent 64-core grid = min(64, n_tiles)",
        "tr_snip": (
            "xi = x.to(tl.int32, bitcast=True)\n"
            "hi = ((xi + 4096) & (-8192)).to(tl.float32, bitcast=True)\n"
            "lo = x - hi  # immune to MLIR truncf->extf canonicalization fold\n"
            "grid = (min(64, num_tiles),)"
        ),
        "ir_snip": "i32 bitmask rounding for hi/lo split + persistent grid <= 64 AIV cores",
    },
]

_COMPILER_SYNC_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-COMP-01-CROSS_CORE_WAIT_PIPE_S_AND_NCORES32",
        "title": "TileLang CrossCoreWaitFlag PIPE_S (Fix ACL 507034 Deadlock) + Const Flag + NCORES<=32",
        "group": "compiler_sync_pipeline",
        "slug": "cross_core_wait_pipe_s_ncores32",
        "target_ops": ["Cummin", "TensorProgramVm", "ArgMax", "CrossEntropyLoss", "EngramGateFusion"],
        "archetypes": ["reduction", "stencil_vm", "attention"],
        "transforms": ["CrossCoreWaitPipeS", "CompileTimeConstFlagPair", "BarrierScanCoreCap32", "Coalesced64BSyncRead"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["uses_cross_core_sync == True"],
        "shape_predicates": ["grid <= 32 for multi_barrier_scan"],
        "gain_range": (40.0, 999.0),
        "wins": 5,
        "trials": 5,
        "kind": "guard",
        "summary": (
            "In TileLang 0.1.15 AutoSchedule, T.ascend_cross_core_set_flag(0, 'PIPE_MTE3', flag) writes kPipeMTE3 while "
            "wait_flag(0, 'PIPE_MTE2', flag) writes kPipeMTE2 (disjoint masks!), letting AutoSchedule reorder wait BEFORE ub2gm+arrive "
            "and causing deterministic ACL 507034 hardware deadlock. ALWAYS wait on 'PIPE_S' (writes kPipeScalar, enforcing strict order), "
            "use compile-time constant flag_id pairs (8/9, never runtime it&7), cap barrier-heavy decoupled scans to NCORES<=32 "
            "(eliminating 1.87s-35.3s 64-core stalls: Cummin c05 30.8s->104.5us), and coalesce sync reads into 1x 64B-stride T.copy."
        ),
        "falsifications": [
            "Single-barrier 64-core fused launches can work if wait uses PIPE_S + const flag, but multi-round decoupled scans MUST cap NCORES<=32."
        ],
        "tl_snip": (
            "T.ascend_cross_core_set_flag(0, 'PIPE_MTE3', 8)\n"
            "T.ascend_cross_core_wait_flag(0, 'PIPE_S', 8)  # NEVER 'PIPE_MTE2' (ACL 507034)!\n"
            "T.copy(SYNC[buf, 0:NCORES*16], sync_ub)  # single coalesced read"
        ),
        "tr_snip": "# Use bounded persistent grid <= 32 for multi-round cross-core barrier scans with compile-time sync ids",
        "ir_snip": "hivm.hir.sync_block_set(PIPE_MTE3, const_id) -> hivm.hir.sync_block_wait(PIPE_S, const_id)",
    },
    {
        "atom_id": "KIR-FKB-COMP-02-MEM_BAR_VST_VLD_PIPE_S_ISOLATION",
        "title": "S.mem_bar('VST_VLD') Syncs Only PIPE_V->PIPE_V (Close SimdVF + PIPE_ALL for PIPE_S)",
        "group": "compiler_sync_pipeline",
        "slug": "mem_bar_vst_vld_pipe_s_isolation",
        "target_ops": ["ROIAlign", "TopK", "Unique", "MoeReRouting", "ArgMax"],
        "archetypes": ["stencil_vm", "sort_select", "routing_scatter", "reduction"],
        "transforms": ["CloseSimdVFBeforeScalarUBRead", "ExplicitPipeAllVtoSBarrier", "HoistScalarsViaAllocVar"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["simd_writes_ub_for_scalar_read == True"],
        "shape_predicates": ["any"],
        "gain_range": (10.0, 50.0),
        "wins": 4,
        "trials": 4,
        "kind": "guard",
        "summary": (
            "S.mem_bar('VST_VLD') only synchronizes PIPE_V->PIPE_V and NEVER synchronizes PIPE_V->PIPE_S! Reading a SIMD-written UB "
            "indirect index array from scalar PIPE_S inside the same T.SimdVF() reads stale garbage and causes ACL 507035 OOB faults. "
            "Always close `with T.SimdVF():`, emit T.ascend_pipe_barrier('PIPE_ALL'), then read in PIPE_S (or open a new SimdVF). "
            "Also materialize scalar float expressions outside SimdVF via T.alloc_var and hoist S.pset() to SimdVF top level."
        ),
        "falsifications": [
            "Verified across ROIAlign v25->v26 and TopK v8; also never pass a vector as 2nd arg to S.vcmps (use S.vcmp for vec-vs-vec)."
        ],
        "tl_snip": (
            "with T.SimdVF():\n"
            "    S.vsts(idx_ub[0], v_idx, m32, 'NORM_B32')\n"
            "T.ascend_pipe_barrier('PIPE_ALL')  # mandatory PIPE_V -> PIPE_S handoff!\n"
            "scalar_idx = idx_ub[k]"
        ),
        "tr_snip": "# Avoid vector->scalar UB round-trips; keep indirect indices in vector registers",
        "ir_snip": "Explicit hivm.hir.pipe_barrier<PIPE_V_TO_S / PIPE_ALL> between vector store and scalar load",
    },
    {
        "atom_id": "KIR-FKB-COMP-03-PIPELINED_PRELOOP_WRITE_AND_SHARED_UB",
        "title": "Preserve T.Pipelined Multi-Buffering: Ban Pre-Loop Buffer Writes & Shared Multi-Mode UB",
        "group": "compiler_sync_pipeline",
        "slug": "pipelined_preloop_write_shared_ub",
        "target_ops": ["AttentionResidual", "Gcd", "ArgMax", "EmbeddingHashTableLookupOrInsert", "ScatterBlockUpdate"],
        "archetypes": ["attention", "elementwise", "reduction", "routing_scatter"],
        "transforms": ["IsolatePreLoopTempUB", "SingleModeCleanPipelinedKernel", "GuardPipelinedItersGt1"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["num_stages >= 2"],
        "shape_predicates": ["iters > 1"],
        "gain_range": (18.0, 35.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "TileLang AutoSchedule silently drops multi-buffering to stages=1 (0.74x-0.80x slowdown) whenever: (1) a pipelined UB "
            "buffer is written BEFORE the T.Pipelined loop (use a tiny separate g_tmp -> AttentionResidual +2.75 pts!); (2) multiple "
            "runtime mode branches share one output y_ub (split into clean single-mode kernels -> Gcd 1.35x); (3) a cold branch "
            "inside T.Pipelined contains an extra T.copy(X, x_ub) or runtime while/scalar lookup. Also guard T.Pipelined with iters>1 "
            "and place PIPE_ALL after pre-loop LUT T.copy or between cb iterations under TL_DISABLE_THREAD_STORAGE_SYNC."
        ),
        "falsifications": [
            "Check compiler stdout for `did not enable multi-buffering for buffer`; never force stages=1 to chase single-pass when stages=2 loses overlap."
        ],
        "tl_snip": (
            "g_tmp = T.alloc_shared((128,), dt)  # NEVER write to pipelined xy_ub before T.Pipelined!\n"
            "T.copy(G[:n], g_tmp[:n]); T.ascend_pipe_barrier('PIPE_ALL')\n"
            "for it in (T.Pipelined(iters, num_stages=2) if iters > 1 else T.serial(iters)):"
        ),
        "tr_snip": "# Keep multibuffered loop body single-mode and free of pre-loop writes to pipelined buffers",
        "ir_snip": "Dedicated pre-loop buffer + single-mode scf.for {hivm.loop_multi_buffer = 2 : i32}",
    },
    {
        "atom_id": "KIR-FKB-COMP-04-LETSTMT_AST_BLOWUP_ALLOC_VAR_10X",
        "title": "Fix TVM LetStmt Exponential AST Compile Blowup via T.alloc_var (10.2x Faster Compile)",
        "group": "compiler_sync_pipeline",
        "slug": "letstmt_ast_blowup_alloc_var_10x",
        "target_ops": ["FlashAttentionScoreGradEnhance", "MLA", "GQA", "Conv3DBackpropFilter"],
        "archetypes": ["attention", "matmul_conv", "all"],
        "transforms": ["AllocVarChainHeadMaterialization", "FlattenNestedIfElifAndMacro", "StaticUnrollNoPythonRangeIndex"],
        "micro_bottlenecks": ["MULTI_KERNEL_CHAIN", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["cold_compile_sec > 60"],
        "shape_predicates": ["chained_if_then_else_or_min_max == True"],
        "gain_range": (200.0, 920.0),
        "wins": 4,
        "trials": 4,
        "kind": "diagnostic",
        "summary": (
            "TVM IRVisitorWithAnalyzer binds every LetStmt expression, causing chained T.if_then_else/T.min/T.max to expand "
            "exponentially in LegalizeNegativeIndex/AscendLayoutInference/InsertSync (302s cold compile!). Declaring chain-head "
            "scalars with `v = T.alloc_var('int32')` emits a 1-node BufferLoad barrier cutting compile time 10.2x (302s -> 29.6s) "
            "at zero runtime cost. Also flatten >6 elif chains into binary trees (CPython 20-block limit), decorate helper functions "
            "with @T.macro (plain Python helpers silently produce argsSize=0 empty kernels!), and never rebind loop vars in Python loops."
        ),
        "falsifications": [
            "Verified on FASGE v13->v13d (302s->29.6s) and CrossEntropyLoss/SwiGlu @T.macro audits; plain Python helpers also suffer lazy BufferLoad aliasing."
        ],
        "tl_snip": (
            "k_lo = T.alloc_var('int32')  # 1-node BufferLoad breaks TVM LetStmt exponential substitution\n"
            "k_lo = T.max(0, T.min(q_start, kv_len))"
        ),
        "tr_snip": "# Materialize loop-bound intermediates cleanly to prevent MLIR affine expression blowup",
        "ir_snip": "Break chained arith.select/minsi DAGs at scf.for loop bounds before HIVM layout inference",
    },
    {
        "atom_id": "KIR-FKB-COMP-05-SIMDVF_FUSION_WAR_AND_VCVT_PART1_GUARDS",
        "title": "SimdVF LLVM Fusion Split, Multi-Offset WAR Guard, part=1 m16 Mask & TIR NaN Bitmask",
        "group": "compiler_sync_pipeline",
        "slug": "simdvf_fusion_war_vcvt_part1_nan",
        "target_ops": ["EngramGateFusion", "ApplyRotaryPosEmb", "GridSampler3D", "Scatter", "MhcSinkhorn"],
        "archetypes": ["attention", "stencil_vm", "routing_scatter", "norm_quant"],
        "transforms": ["SplitProducerAndVgather2SimdVF", "GateMultiOffsetInPlaceWAR", "PassM16ToVcvtPart1", "IEEE754BitmaskNaNCheck"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["uses_simdvf == True"],
        "shape_predicates": ["any"],
        "gain_range": (10.0, 40.0),
        "wins": 5,
        "trials": 5,
        "kind": "guard",
        "summary": (
            "Five hard-won TileLang SimdVF/TIR correctness invariants: (1) LLVM mis-fuses same-trip-count producer + S.vgather2 consumer "
            "inside one SimdVF (split into two `with T.SimdVF():` blocks); (2) multi-offset in-place WAR writes under "
            "TL_DISABLE_DATA_RACE_CHECK + buffer_versions=2 corrupt data (gate in-place to single-offset/D==64); (3) S.vcvt(v16, fp32, "
            "mask, part=1) MUST pass m16 (passing m32 silently zeros all 64 odd lanes!); (4) TIR folds `cur != cur` to False—detect NaN "
            "via `(reinterpret('uint32', cur) & 0x7FFFFFFF) > 0x7F800000`; (5) avoid nested T.unroll SSA acc[r] updates (use binary tree sum)."
        ),
        "falsifications": [
            "Every rule backed by real 950DT failure->fix proof (Engram v16, RoPE v4b, GS3D v8, Scatter v7, MhcSinkhorn v14)."
        ],
        "tl_snip": (
            "# 1) m16 on part=1; 2) IEEE-754 uint32 NaN check; 3) separate SimdVF for vgather2 consumer\n"
            "odd = S.vcvt(v16, T.float32, m16, part=1)\n"
            "is_nan = (T.reinterpret('uint32', cur) & T.uint32(0x7FFFFFFF)) > T.uint32(0x7F800000)"
        ),
        "tr_snip": "is_nan = x != x  # Triton preserves unordered fcmp; keep odd/even unpack explicit",
        "ir_snip": "Keep producer/gather vector regions separated; emit unordered fcmp une or i32 NaN mask",
    },
    {
        "atom_id": "KIR-FKB-COMP-06-STATIC_SHAPE_1D_SLAB_AND_ZERO_SIMTVF_TAX",
        "title": "Static @lru_cache Shapes (10x DMA), 1D Y-Slab (30x MTE2) & Zero-SimtVF Launch Floor",
        "group": "compiler_sync_pipeline",
        "slug": "static_shape_1d_slab_zero_simtvf_tax",
        "target_ops": ["ROIAlign", "ScatterBlockUpdate", "EngramGateFusion", "Conv3DBackpropFilter", "MhcPostGrad"],
        "archetypes": ["stencil_vm", "routing_scatter", "attention", "matmul_conv"],
        "transforms": ["LruCacheStaticTensorShape", "Contiguous1DYSlabDMA", "EliminateColdSimtVFTax", "Cap32VecRegsNoSpill"],
        "micro_bottlenecks": ["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["uses_dynamic_2d_copy == True || cold_simtvf_present == True"],
        "shape_predicates": ["t_hw_us <= 20.0 or strided_row_copy == True"],
        "gain_range": (30.0, 320.0),
        "wins": 5,
        "trials": 5,
        "summary": (
            "Four high-leverage 950DT microarchitectural laws: (1) T.dynamic() 2D T.copy degrades ~10x (~170 GB/s vs 4000 GB/s)—"
            "specialize shapes via @lru_cache; (2) per-row `for r: T.copy(patch[r*xsp:])` triggers InjectSync PIPE_MTE2 every row (~300ns)—"
            "load a single contiguous 1D Y-Slab (30x MTE2 speedup); (3) even a COLD `with T.SimtVF():` or `PIPE_ALL` adds 1.0-3.5us "
            "launch tax—eliminate SimtVF on fast paths (SBU 65.14, Engram +1.98); (4) 950DT has 32 vector regs (~6KB VF stack)—keep "
            "live vectors <=24 (SR>=2 cap BC<=4; broadcast constants via S.vld(BRC_B32); avoid 20+ live accs + register bloat)."
        ),
        "falsifications": [
            "On huge dynamic Hidden shape spaces, bucket dimensions (e.g. step 256/512) inside @lru_cache to cap JIT compile count; "
            "never inline 20-step slow fallbacks inside a fast pipelined kernel (bisheng allocates stack/regs for worst branch, 5x-12x slower)."
        ],
        "tl_snip": (
            "@lru_cache(maxsize=256)\n"
            "def _build_static(H: int, W: int):  # static shape -> 4000 GB/s burst + single 1D Y-slab T.copy\n"
            "    T.copy(XT[b, c1, y0*W : (y0+ys)*W, 0:64], patch_ub[0:ys*W, 0:64])"
        ),
        "tr_snip": "# Pass H, W as tl.constexpr for static DMA address lowering and keep register pressure bounded",
        "ir_snip": "Static memref dimensions + 1D coalesced hivm.hir.load (avoid dynamic-stride per-row MTE2 sync)",
    },
]

_MEMORY_L2_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-MEM-01-NORMAL_FV_EMPIRICAL_BOUNDARY",
        "title": "13-Op Empirical 950DT Ablation of Output NORMAL_FV (<256MB) & Counter-Example Boundaries",
        "group": "memory_l2_ablation",
        "slug": "normal_fv_empirical_boundary",
        "target_ops": [
            "AddRmsNormDynamicQuant", "DequantSwigluQuant", "SwiGlu", "DynamicQuant",
            "RmsNorm", "CrossEntropyLoss", "ApplyRotaryPosEmb", "GroupedMatmulSwigluQuant",
            "MhcPostGrad", "Softmax", "CategoricalEmbeddingBag", "ArgMax", "Gcd",
        ],
        "archetypes": ["elementwise", "norm_quant", "reduction", "routing_scatter", "matmul_conv"],
        "transforms": ["OutputL2NormalFVPairing", "RemoveBlindSmallInputNotAllocKeep", "SizeGateNormalFV256MB"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
        "cm_predicates": ["out_bytes < 256MB", "not pure_l0c_cube_writeback"],
        "shape_predicates": ["out_bytes < 268435456"],
        "gain_range": (2.0, 20.0),
        "wins": 13,
        "trials": 16,
        "summary": (
            "Same-card 950DT A/B validation across 16 operators confirms Output l2_cache_ctrl='NORMAL_FV' (<256MB) + removing blind "
            "NOTALLOC_KEEP (<128MB inputs) wins on 13/16 ops: AddRmsNormDynamicQuant +5.02pts, DequantSwigluQuant +3.10pts, "
            "SwiGlu +1.90pts, DynamicQuant +1.23pts, RmsNorm +1.23pts, CrossEntropyLoss +1.11pts, RoPE +0.87pts, GMSQ +0.68pts, "
            "MhcPostGrad +0.63pts, Softmax +0.52pts, CEB +0.37pts, ArgMax +0.20pts, Gcd +0.20pts."
        ),
        "falsifications": [
            "MEASURED COUNTER-EXAMPLES (DO NOT APPLY BLINDLY): (1) pure Cube/L0C FixPipe writeback (Conv3DBackpropFilter), "
            "(2) >256MB streaming writes (Cummin int64 without size guard -> -0.39pt), (3) huge paged KV scatter (KvCacheAppend), "
            "(4) Softmax vdiv(ftz_true) regressed -0.48pt vs default vdiv precision/pipeline. Gate NOTALLOC_KEEP strictly to >=16MB streaming."
        ],
        "tl_snip": (
            "if out_bytes < 256 * 1024 * 1024:\n"
            "    T.copy(y_ub[:live], Y[off:off+live], l2_cache_ctrl='NORMAL_FV')\n"
            "else:\n"
            "    T.copy(y_ub[:live], Y[off:off+live])"
        ),
        "tr_snip": "# Match L2 write-allocate policy for <256MB outputs; bypass L2 only for >=256MB streaming writes",
        "ir_snip": "hivm.hir.store {cache_mode = NORMAL_FV} when out_bytes < 256MB; default streaming above 256MB",
    },
    {
        "atom_id": "KIR-FKB-MEM-02-LARGE_BLK_DMA_DECOUPLED_KAHAN",
        "title": "Decouple Large-BLK DMA (512/640) from Per-128 UB Kahan TwoSum + Spatial L2 Broadcast",
        "group": "memory_l2_ablation",
        "slug": "large_blk_dma_decoupled_kahan_l2_bcast",
        "target_ops": ["MhcPostGrad", "Conv3DBackpropFilter", "EngramGateFusion"],
        "archetypes": ["reduction", "matmul_conv", "attention"],
        "transforms": ["DecoupleDMABurstFromKahanCadence", "SpatialOuterL2Broadcast", "PreShiftedXSHVselr"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "CUBE_OFFLOAD_CANDIDATE"],
        "cm_predicates": ["fp16_cancellation_reduction == True || multi_core_shared_input == True"],
        "shape_predicates": ["D >= 512"],
        "gain_range": (15.0, 108.0),
        "wins": 3,
        "trials": 3,
        "summary": (
            "Do not shrink DMA burst BLK_D to 128 just to keep Kahan precision: fetch BLK_D=512/640 (5x fewer MTE2 bursts) and run "
            "UB Kahan TwoSum every 128 elements inside the vector loop—identical precision (MARE 1.69e-4) at 2.08x speedup "
            "(MhcPostGrad c01: 205->98.4us, +2.43pts). For shared-tensor multi-core kernels, place spatial/token outer & head/dh inner "
            "(Conv3D sp-outer 9x-25x L2 broadcast + 1-cycle S.vselr X_SH; Engram h=tid%HC 4x-8x VAL L2 broadcast)."
        ),
        "falsifications": [
            "Gate pre-shifted X_SH packing to zero-copy G (OW==W, groups==1, Cout%16==0) or FLOPs>=5e9 so tiny unaligned cases avoid extra pack cost."
        ],
        "tl_snip": (
            "T.copy(X[r, d0:d0+640], x_ub[:640])  # 5x fewer DMA bursts\n"
            "for vi in T.serial(5):  # per-128 UB Kahan TwoSum preserves exact precision\n"
            "    acc, comp = kahan_twosum_128(acc, comp, x_ub[vi*128:(vi+1)*128])"
        ),
        "tr_snip": "# Load 512-element coalesced bursts; accumulate compensated FP32 sums in 128-elem sub-chunks",
        "ir_snip": "Coalesced 512/640-elem hivm.hir.load + intra-UB compensated FP32 reduction + outer-spatial grid order",
    },
    {
        "atom_id": "KIR-FKB-MEM-03-O_T_SPARSE_DEDUP_AND_META_CACHE",
        "title": "O(T) Sparse Slot Dedup (No Full Cache Memset) + Host Metadata Cache (aclrtMemcpy<=5)",
        "group": "memory_l2_ablation",
        "slug": "o_t_sparse_dedup_and_meta_cache",
        "target_ops": ["KvCacheAppend", "GroupedMatmul", "GroupedMatmulSwigluQuant", "MoeReRouting"],
        "archetypes": ["routing_scatter", "matmul_conv"],
        "transforms": ["SparseO_TSlotDedup", "CacheDeviceMetadataTensors", "ZeroHotPathAclrtMemcpy"],
        "micro_bottlenecks": ["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["dynamic_host_metadata == True || huge_kv_cache_dedup == True"],
        "shape_predicates": ["total_slots >> T or host_meta_per_call > 0"],
        "gain_range": (20.0, 400.0),
        "wins": 4,
        "trials": 4,
        "kind": "guard",
        "summary": (
            "(1) For KvCacheAppend last-writer-wins dedup (T>256), never memset the full total_slots buffer (millions of slots); "
            "reset only LAST[slot_mapping[0..T-1]] = -1 then atomic_max(LAST[slot], t) for strict O(T) traffic independent of cache size. "
            "(2) Evaluators audit per-call Host->Device aclrtMemcpy (>5 fails PerfIntegrityError); cache dynamic meta_t/cfg_t/LUT tensors "
            "by (meta_key, device) so hot calls execute ZERO aclrtMemcpy."
        ),
        "falsifications": [
            "Cache key MUST include all dynamic values affecting metadata contents (never cache shape-only if content varies per input!)."
        ],
        "tl_snip": (
            "meta = _META_CACHE.get((meta_key, x.device))\n"
            "if meta is None:\n"
            "    meta = build_meta(meta_key).to(x.device); _META_CACHE[(meta_key, x.device)] = meta"
        ),
        "tr_snip": "# Sparse O(T) init: tl.store(LAST + slot, -1); tl.atomic_max(LAST + slot, t)",
        "ir_snip": "Cache constant host-side descriptor buffers on device + sparse O(T) scatter-reset",
    },
]

_ALGORITHMIC_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-ALG-01-CHUNKWISE_OVERFLOW_PROOF_WY_DELTA",
        "title": "Chunkwise Overflow-Proof WY Delta-Rule (G_i-G_j<=0) + On-Chip L0-NN Cube Recurrence (5.4x-10x)",
        "group": "algorithmic_kernels",
        "slug": "chunkwise_overflow_proof_wy_delta",
        "target_ops": ["KimiDeltaAttention", "LactTttChunk", "SelectiveScan"],
        "archetypes": ["attention"],
        "transforms": ["ChunkwiseOverflowProofWY", "ParallelWYPrep64Cores", "OnChipUBStateL0NNRecurrence"],
        "micro_bottlenecks": ["MULTI_KERNEL_CHAIN", "CUBE_OFFLOAD_CANDIDATE"],
        "cm_predicates": ["vector_decay_delta_rule == True"],
        "shape_predicates": ["T >= 32", "DK >= 32"],
        "gain_range": (440.0, 900.0),
        "wins": 3,
        "trials": 3,
        "summary": (
            "For vector-gated Delta Rule recurrence (g_t in R^DK), formulate each BT=32 chunk lower-triangular WY system as "
            "A[i,j] = beta_i * <k_i * exp(G_i - G_j), k_j> and M[i,j] = <q_i * exp(G_i - G_j), k_j> where G_i - G_j <= 0 strictly "
            "(100% overflow-proof!). Run wy_prep across all B*H*NC chunks in parallel on 64 AIVs (6-stage S.vintlv + S.vscatter, "
            "zero SimtVF), then run wy_recur with UB-resident state S and L0-NN T.gemm + T.dual_copy (5.44x-10x speedup, y_err<=5e-4)."
        ),
        "falsifications": [
            "For long-T small-Dk float32 edge cases (e.g. T=129, Dk=33, Dv=31), dispatch a dedicated chunk-64 IEEE FP32 vector recurrence."
        ],
        "tl_snip": (
            "# Strictly non-positive exponent diff G_i - G_j <= 0 guarantees overflow-free WY solve\n"
            "decay = S.vexpdif(g_j, g_i, m32)  # exp(G_i - G_j) <= 1.0\n"
            "# Parallel 64-core wy_prep -> on-chip UB-resident state S + explicit L0-NN Cube wy_recur"
        ),
        "tr_snip": "# Chunk BT=32 WY prep with clamped G_i - G_j <= 0 feeding chunkwise tl.dot state update",
        "ir_snip": "Chunkwise WY prep (AIV SIMD) + persistent UB-state L0-NN mmadL1 recurrence",
    },
    {
        "atom_id": "KIR-FKB-ALG-02-EXACT_Y_ROW_COALESCING_AND_Q24",
        "title": "Exact Y-Row Weight Coalescing + Overflow-Proof Q24 Fixed-Point & True rw/OW Division",
        "group": "algorithmic_kernels",
        "slug": "exact_y_row_coalescing_q24",
        "target_ops": ["ROIAlign", "GridSampler3D", "ImageResizeNormalize"],
        "archetypes": ["stencil_vm"],
        "transforms": ["ExactYRowWeightCoalescing", "OverflowProofQ24Coordinates", "ExactIEEEGridStepDivision"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        "cm_predicates": ["separable_bilinear_sampling == True"],
        "shape_predicates": ["sampling_ratio >= 1"],
        "gain_range": (20.0, 120.0),
        "wins": 3,
        "trials": 3,
        "summary": (
            "In ROIAlign, multiple vertical sample points hit the same input row iy; accumulating all sample weights per iy into "
            "wy_ub[H_PAD] eliminates 2x-4x redundant row DMAs and FMAs (+3.35 pts). Use overflow-proof Q24 int32 coordinates with "
            "pre-clamped [p_first, p_last] & xl_r/xh_r (Q20 drifts on large coords; Q28 int64 triggers ACL 507035 negative offsets), "
            "exact `rw / T.float32(OW)` (reciprocal multiply 1-ULP fails cancellation on OW=7), and non-FMA `(v00*w00+v01*w01)+(v10*w10+v11*w11)` "
            "for large-range fp16."
        ),
        "falsifications": [
            "When HW > 16384 or M > 512 exceeds static UB coalescing table capacity, route cleanly to tiled fallback and ship all fallback submodules."
        ],
        "tl_snip": (
            "bin_w = rw / T.float32(OW)  # exact IEEE-754 division (avoid 1-ULP rw * (1.0 / OW))\n"
            "# Coalesce vertical sample weights into wy_ub[iy] -> single row load per unique iy"
        ),
        "tr_snip": "# Coalesce vertical bilinear weights per unique iy + exact rw / OW grid step",
        "ir_snip": "Exact arith.divf grid step + coalesced Y-row weight accumulation in UB",
    },
    {
        "atom_id": "KIR-FKB-ALG-03-ZERO_CANCEL_LOSS_AND_DEFERRED_BIAS",
        "title": "Non-Cancelling CrossEntropyLoss ln(s)+(rmax-xt) (880x Error Drop) & Deferred Wide-Range Bias",
        "group": "algorithmic_kernels",
        "slug": "zero_cancel_loss_deferred_bias",
        "target_ops": ["CrossEntropyLoss", "LinearCrossEntropy", "Conv2D", "Conv3DBackpropFilter"],
        "archetypes": ["reduction", "matmul_conv"],
        "transforms": ["NonCancellingLogSumExpDiff", "OneShotAllCUBResidency", "DeferWideRangeBiasToFinalAccum"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["wide_dynamic_range_fp32 == True"],
        "shape_predicates": ["C <= 128 or dynamic_range >= 1e3"],
        "gain_range": (20.0, 200.0),
        "wins": 4,
        "trials": 4,
        "summary": (
            "(1) In wide-range FP32 CrossEntropyLoss (e.g. [-1000,1000] reduction='none'), `(rmax + ln(s)) - xt` suffers catastrophic "
            "cancellation when xt ~= rmax (MARE=1.38e-3 fail); rewriting as `S.vadd(S.vln(s), S.vsub(rmax, xt))` cuts error 880x to "
            "1.56e-6! Pair with 1-shot all-C UB residency (C<=128) and single-launch SyncAll (+7.05 pts). "
            "(2) In wide-range FP32 Conv2D (X,W ~ +-1e17, bias ~ +-1e34), never initialize accumulators with bias; add bias ONLY at "
            "cb == n_cb - 1 after summing X*W (drops MARE_ratio from 5.82 to <1.0, MERE=0.0)."
        ),
        "falsifications": [
            "Verify on synthetic large-magnitude normal inputs ([-1e3,1e3] for loss, [+-1e17] for fp32 conv)."
        ],
        "tl_snip": (
            "loss = S.vadd(S.vln(sum_exp, m32), S.vsub(rmax, xt, m32), m32)  # 880x lower MARE!\n"
            "# Conv2D wide-range: accumulate sum(X*W) from 0.0, add bias ONLY at final cb == n_cb - 1"
        ),
        "tr_snip": "loss = tl.log(sum_exp) + (rmax - xt)  # avoids catastrophic cancellation when xt ~= rmax",
        "ir_snip": "Reassociate (rmax + ln(s)) - xt -> ln(s) + (rmax - xt); defer bias add to epilogue",
    },
    {
        "atom_id": "KIR-FKB-ALG-04-ZERO_LUT_EXHAUSTIVE_INT16_GCD_AND_SOA_VDIV",
        "title": "Exhaustive-Proof Zero-LUT FP16 Euclid GCD & High-Throughput ftz_true vdiv vs vselr",
        "group": "algorithmic_kernels",
        "slug": "zero_lut_int16_gcd_and_soa_vdiv",
        "target_ops": ["Gcd", "MhcSinkhorn", "SwiGlu"],
        "archetypes": ["elementwise", "norm_quant"],
        "transforms": ["ExhaustiveBoundFP16Euclid", "HardwareFtzTrueVdiv", "ZeroVselrSOABatching"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "HBM_BW_OR_TAIL_SPLIT"],
        "cm_predicates": ["integer_gcd_or_small_matrix_div == True"],
        "shape_predicates": ["dtype in (int16, float16, float32)"],
        "gain_range": (15.0, 140.0),
        "wins": 4,
        "trials": 4,
        "summary": (
            "(1) Exhaustive verification over all 536M int16 pairs proves minimum-remainder Euclid via native 128-lane "
            "S.vdiv(fp16, precision='ftz_true') (1.15x faster than default exact) guarantees max_b<=1 in 0+2 steps (<=127/<=12), "
            "0+7 steps (<=1024), and 2+10 steps (full int16) with 3-cycle b<=2 finish—eliminating 130-156ns S.vgather2 LUTs. "
            "(2) On 950DT, S.vdiv(..., precision='ftz_true') is heavily pipelined; packing N vdivs into 1 vdiv + N S.vselr regresses "
            "(MhcSinkhorn 50.30->49.02)—use zero-vselr 64-matrix SOA batching instead (1.16x)."
        ),
        "falsifications": [
            "Do NOT use S.vdiv(fp16, precision='ftz_true') when subnormal positive floats (<6e-5) require exact scaling; safe for positive integers >=1."
        ],
        "tl_snip": (
            "# Native 128-lane int16<->fp16 minimum-remainder Euclid with ftz_true vdiv\n"
            "q = S.vcvt(S.vdiv(S.vcvt(a, T.float16, m16), S.vcvt(b, T.float16, m16), m16, precision='ftz_true'), T.int16, m16, round='ROUND_R')\n"
            "r = S.vabs(S.vsub(a, S.vmul(q, b, m16), m16))"
        ),
        "tr_snip": "# Prefer direct pipelined vector division over cross-lane shuffle packing on 950DT",
        "ir_snip": "Pipelined hivm.hir.vdiv (ftz_true) in 64-matrix SOA layout without cross-lane vselr",
    },
]

_VERIFICATION_OPS_SPECS: List[Dict[str, Any]] = [
    {
        "atom_id": "KIR-FKB-VER-01-NAN_POISON_WORKSPACE_AND_UNCOND_LUT",
        "title": "NaN-Poison Gate for Pooled Workspaces & Unconditional Cached LUT Initialization",
        "group": "verification_eval_ops",
        "slug": "nan_poison_workspace_and_uncond_lut",
        "target_ops": ["Conv3DBackpropFilter", "EngramGateFusion", "GroupedMatmul", "ROIAlign"],
        "archetypes": ["all"],
        "transforms": ["NaNPoisonWorkspaceGate", "UnconditionalCachedLUTInit", "ZeroBorderOverreadGuard"],
        "micro_bottlenecks": ["UB_SPILL_OR_SYNC_STALL", "MULTI_KERNEL_CHAIN"],
        "cm_predicates": ["uses_global_workspace_pool == True || caches_lut == True"],
        "shape_predicates": ["any"],
        "gain_range": (5.0, 100.0),
        "wins": 5,
        "trials": 5,
        "kind": "guard",
        "summary": (
            "Two production hidden/repeat-perf failure root causes: (1) pooled _WS buffers initially allocated as zeros mask out-of-bounds "
            "or skipped-plane reads (e.g. Conv3D SKIP_ZDP=1 kw=Kw-1) until invocation 7 reuses dirty memory and outputs 32,768 NaNs—"
            "MANDATORY NaN-Poison Gate: fill every _WS buffer with float('nan') and assert nan==0, max_diff==0.0; "
            "(2) caching torch.empty LUTs when a degenerate case (e.g. K=1, state_len=0) skips initialization poisons subsequent cases "
            "with 7e36 garbage—ALWAYS initialize cached LUTs unconditionally."
        ),
        "falsifications": [
            "Run NaN-Poison Gate on every operator using global _WS/_WS_POOL or cached LUTs before packaging."
        ],
        "tl_snip": (
            "# Pre-submission NaN-Poison Gate:\n"
            "for k, buf in _WS.items(): buf.fill_(float('nan'))\n"
            "y = op(*inputs); assert torch.isfinite(y.cpu()).all()"
        ),
        "tr_snip": "# Fill cached workspace tensors with NaN and re-run to prove zero stale-memory dependency",
        "ir_snip": "Explicit border-plane zero-init (e.g. SKIP_ZDP=2) + unconditional LUT init before cache store",
    },
    {
        "atom_id": "KIR-FKB-VER-02-EQ3_HAP_SCORING_AND_SINGLE_OP_DISPATCH",
        "title": "Exact Eq.3 (B,H) HAP Cliff-Slope Prioritization & Deterministic Small-Batch Isolation",
        "group": "verification_eval_ops",
        "slug": "eq3_hap_scoring_single_op_dispatch",
        "target_ops": ["QuantMatmul", "ArgMax", "Conv3DBackpropFilter", "GroupedMatmulSwigluQuant", "DepthwiseConv2D"],
        "archetypes": ["all"],
        "transforms": ["ExactEq3CliffRanking", "SingleOpOrSmallDetBatch", "SameCardABCalibration"],
        "micro_bottlenecks": ["HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
        "cm_predicates": ["prioritizing_operator_roi == True"],
        "shape_predicates": ["B_over_H <= 2.0"],
        "gain_range": (10.0, 50.0),
        "wins": 6,
        "trials": 6,
        "kind": "diagnostic",
        "summary": (
            "CANNBench v2.1.1 Eq.3 transitions to HAP reward min(H/C, 3.0) (cap 120/set) only when C < H; reported speedup is B/C, "
            "NOT H/C. While 55/60 ops have B=3H, cliff ops (QuantMatmul B/H=1.15, ArgMax c04-06 B/H=1.20, Conv3D c18 B/H=1.10, "
            "GMSQ B/H=1.99) yield +2.5 to +3.8 pts per 1.4x case speedup. On shared NPU nodes, always judge via same-card back-to-back "
            "A/B against an officially scored anchor, and isolate risky ops into single-op submissions (1 flake in a 5-op batch voids all 5!)."
        ),
        "falsifications": [
            "Never compare raw local scores measured under heavy HBM contention directly against clean leaderboard numbers without an anchor delta."
        ],
        "tl_snip": "# Rank candidates by exact per-case Eq.3 delta over live team best using metadata (B, H)",
        "tr_snip": "# Verify upgrades via same-card back-to-back A/B against an officially scored anchor version",
        "ir_snip": "Prioritize steep B/H cliff cases and isolate non-100%-proven ops into single-operator bundles",
    },
    {
        "atom_id": "KIR-FKB-VER-03-SHARED_GPU_ISOLATION_AND_STALE_WHL_CLEAN",
        "title": "Shared-Node --skip-install Isolation, Stale .whl Cleanup & Low-HBM Single-Process Eval",
        "group": "verification_eval_ops",
        "slug": "shared_gpu_isolation_stale_whl_clean",
        "target_ops": ["Softmax", "AttentionResidual", "CategoricalEmbeddingBag", "GroupedMatmulSwigluQuant", "AddRmsNormDynamicQuant"],
        "archetypes": ["all"],
        "transforms": ["SkipInstallPYTHONPATHIsolation", "CleanDistWhlBeforeEval", "SingleProcLowHBMEval"],
        "micro_bottlenecks": ["LAUNCH_TAX_BOUND"],
        "cm_predicates": ["shared_eval_node == True || residual_hbm_gb < 16"],
        "shape_predicates": ["any"],
        "gain_range": (5.0, 20.0),
        "wins": 5,
        "trials": 5,
        "kind": "guard",
        "summary": (
            "Three critical Ascend 950DT evaluation hygiene rules: (1) concurrent pip install into shared /opt/venv causes "
            "OSError: could not get source code—always run with `PYTHONPATH=<cand>:/cb-src:/tl` + `--skip-install`; "
            "(2) stale `dist/cann_bench-*.whl` causes kernel_eval.cli to silently skip build.sh and test old code—always "
            "`rm -rf dist build *.egg-info` before eval; (3) when residual card HBM is low (<16GB), default 2-proc + batch profiling "
            "causes OOM/SQLite collision (perf_meas=0, score=30.0)—use `--processes-per-card 1 --no-perf-batch-cases`."
        ),
        "falsifications": [
            "Also generate synthetic unit-test tensors on CPU before `.npu()` to avoid EZ1013 StatelessNormal/IsFinite missing ACL kernels on 950DT."
        ],
        "tl_snip": "# rm -rf dist build *.egg-info && PYTHONPATH=<cand>:/cb-src:/tl python3 -m kernel_eval.cli eval --skip-install --processes-per-card 1 --no-perf-batch-cases",
        "tr_snip": "# Isolate candidate import via PYTHONPATH + --skip-install; construct synthetic test tensors on CPU then .npu()",
        "ir_snip": "Clean build artifacts + single-process isolated eval for deterministic msprof capture",
    },
]

_SPEC_GROUPS: List[Tuple[str, List[Dict[str, Any]]]] = [
    ("simd_vector_isa", _SIMD_VECTOR_SPECS),
    ("cube_mixed_cv", _CUBE_MIXED_SPECS),
    ("triton_ascend_rules", _TRITON_ASCEND_SPECS),
    ("compiler_sync_pipeline", _COMPILER_SYNC_SPECS),
    ("memory_l2_ablation", _MEMORY_L2_SPECS),
    ("algorithmic_kernels", _ALGORITHMIC_SPECS),
    ("verification_eval_ops", _VERIFICATION_OPS_SPECS),
]


def _compile_spec_group(specs: Sequence[Dict[str, Any]]) -> List[KnowledgeAtomIR]:
    return [_field_atom(**spec) for spec in specs]


class Ascend950FieldKBIngestor:
    """Compiles field-proven Ascend 950DT hardware/compiler/operator knowledge into Tango-KIR."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root

    def compile_atoms(self) -> List[KnowledgeAtomIR]:
        """Deterministically compile all curated field-KB atom groups."""
        atoms: List[KnowledgeAtomIR] = []
        for _group, specs in _SPEC_GROUPS:
            atoms.extend(_compile_spec_group(specs))
        return atoms

    def _write_field_corpus(self, atoms: List[KnowledgeAtomIR], path: Path) -> Path:
        safe_path = ensure_safe_write_path(path, self.allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        grp_counts: Dict[str, int] = {}
        for atom in atoms:
            grp = str(atom.provenance.get("field_group", "unknown"))
            grp_counts[grp] = grp_counts.get(grp, 0) + 1
        payload = {
            "schema_version": FIELD_KB_CORPUS_SCHEMA,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zero_pii_sanitized": True,
            "ingested_count": len(atoms),
            "field_group_breakdown": grp_counts,
            "atoms": [atom.to_dict() for atom in atoms],
        }
        safe_path.write_text(
            sanitize_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                repo_root=self.repo_root,
            ),
            encoding="utf-8",
        )
        return safe_path

    def _merge_unified_kb(self, field_atoms: List[KnowledgeAtomIR]) -> KIRKnowledgeBase:
        unified_kb = KIRKnowledgeBase()

        gene_bank_path = self.assets_dir / "gene_bank.json"
        gbank = GeneBank.load(gene_bank_path) if gene_bank_path.is_file() else build_seed_gene_bank()
        for gene in gbank.all_genes():
            unified_kb.register(gene_to_kir_atom(gene))

        for cname in (
            "kir_cannbot_corpus.json",
            "kir_ecosystem_corpus.json",
            "kir_history_corpus.json",
        ):
            corpus_path = self.assets_dir / cname
            if corpus_path.is_file():
                raw = json.loads(corpus_path.read_text(encoding="utf-8"))
                for item in raw.get("atoms", []):
                    unified_kb.register(KnowledgeAtomIR.from_dict(item))

        for atom in field_atoms:
            unified_kb.register(atom)

        kb_path = self.assets_dir / "kir_knowledge_base.json"
        if kb_path.is_file():
            existing_kb = KIRKnowledgeBase.load(kb_path)
            for atom in existing_kb.all_atoms():
                if atom.provenance.get("source_family") == "rsi_crystallized":
                    unified_kb.register(atom)
        return unified_kb

    def ingest(self) -> Tuple[List[KnowledgeAtomIR], KIRKnowledgeBase]:
        """Compile field-KB corpus -> `kir_field_kb_corpus.json` & merge into `kir_knowledge_base.json`."""
        corpus_path = self.assets_dir / FIELD_KB_CORPUS_FILENAME
        field_atoms = self.compile_atoms()
        self._write_field_corpus(field_atoms, corpus_path)

        unified_kb = self._merge_unified_kb(field_atoms)
        kb_path = self.assets_dir / "kir_knowledge_base.json"
        unified_kb.save(kb_path, allowed_root=self.allowed_root)
        return field_atoms, unified_kb
