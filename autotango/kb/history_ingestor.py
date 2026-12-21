"""Ascend FlashAttention Historical Design & Code Knowledge Distillation -> Tango-KIR.

Distills historically validated Ascend FlashAttention operator designs, tuning algebra and
kernel-code structure into sanitized Tango-KIR atoms under the `ascend_history_fa` provenance
family (strictly zero-PII / zero-secret, no verbatim proprietary code):

  1. `910a_fa`  : 910A TIK-Python FlashAttention v1/v2 (FracNZ tiling, Q-outer UB-resident state,
                  next-K prefetch + QK^T overlap, cube ones-matrix row-sum, Newton reciprocal,
                  flat task partitioning, tail masks / 32B alignment).
  2. `v2c`      : Vector->Cube algebraic offload (reduction as ones-GEMV, scalar/row-wise mul as
                  resident diagonal matrix, measured cube-vs-vector cost thresholds, UB->L0 guard).
  3. `exp`      : Vector `exp` precision tiering (`exp_m8_v2` fp32/fp16 vs `exp_fast` failure,
                  invariant FP32 softmax row-sum).
  4. `tsa`      : 910B TiledSelfAttention (L2-cached partial scores, 3-stage cube->vector->cube,
                  3-stage async pipeline, NFNB hoisted cube/vector schedule, SeqSplit BN/BNS,
                  on-chip L0C / DMA-atomic output accumulation, scalar queue + split-HW model).
  5. `decode`   : memory-bound decoding (KV-seqlen split groups + atomic partial O merge, GQA
                  head batching, long-context first-token latency evidence).
  6. `bwd`      : backward engine (space-for-time N-block L2 buffering, cross-scheduled AIC,
                  delayed cross-core sync M, read-for-write KV-outer loop swap + L0C accum,
                  forward LSE reuse, delta preprocess, 3D persistent block mapping).
  7. `short`    : short-sequence regime (B*N axis merge with GQA head-group M stacking,
                  one-way flow-controlled ring sync, ping/pong head stacking, 32B mask slicing).
  8. `long`     : long-sequence slice-split + in-kernel exact segmented-softmax weighted merge,
                  workspace/batch-chunk sizing, short-vs-long regime boundary by UB row capacity.
  9. `sync`     : hardware sync guards (`ffts_cross_core_sync` flag counter <= 15, cross-core sync
                  cost budget, sanitizer/simulator validation, attention numeric + shape contracts).
 10. `fp8`      : low-bit FP8 FlashAttention targeting Q2TritonKernel `flash_attention` kernels on
                  AscendNPU-IR (per-128 block dequant scales, FP8 P with FP32 row-sum, STAGE 1/2/3
                  stage split + causal sparse start balance, Triton-Ascend launch kwargs,
                  scalar-quantized dS backward, atomic dQ + register dK/dV, V dequant pre-pass,
                  persistent grid stride, LSE output contract, scale block_ptr shapes, tolerance
                  gates, GQA head flatten, FP8 range guard).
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

HISTORY_PROVENANCE_FAMILY = "ascend_history_fa"
HISTORY_CORPUS_FILENAME = "kir_history_corpus.json"
HISTORY_CORPUS_SCHEMA = "autotango.kir_history_corpus.v1"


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
            compiler_flags=list(tl_flags or ["TL-only", "tilelang.ascend.language"]),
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
                or ["--enable-auto-multi-buffer=true", "--enable-hivm-graph-sync-solver=true"]
            ),
        ),
    }


def _history_atom(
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
    gain_range: Tuple[float, float] = (10.0, 35.0),
    tl_flags: Optional[Sequence[str]] = None,
    tr_flags: Optional[Sequence[str]] = None,
    ir_flags: Optional[Sequence[str]] = None,
    evidence_ops: Optional[Sequence[str]] = None,
) -> KnowledgeAtomIR:
    is_guard = kind == "guard"
    return KnowledgeAtomIR(
        atom_id=atom_id,
        title=sanitize_text(title),
        kind=kind,
        provenance={
            "source_family": HISTORY_PROVENANCE_FAMILY,
            "category_path": sanitize_text(f"history/{group}/{slug}"),
            "target_ops": list(target_ops),
            "history_group": group,
        },
        semantic_signature=SemanticSignature(
            compute_archetypes=list(archetypes or ["attention"]),
            shape_predicates=list(shape_predicates or ["seq_len >= 1024"]),
            platforms=list(platforms or ["a2", "a3", "950"]),
        ),
        bottleneck_trigger=BottleneckTrigger(
            cost_model_predicates=list(
                cm_predicates or ["aic_mac_ratio < 0.60 || aiv_vec_ratio > 0.35"]
            ),
            microscope_bottlenecks=list(
                micro_bottlenecks or ["CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"]
            ),
        ),
        canonical_transforms=list(transforms),
        falsification_boundary=[sanitize_text(f) for f in (falsifications or [])],
        principle_summary=sanitize_text(summary),
        projections=_make_projections(
            transforms,
            tl_snippet=tl_snip,
            tr_snippet=tr_snip,
            ir_snippet=ir_snip,
            tl_flags=tl_flags,
            tr_flags=tr_flags,
            ir_flags=ir_flags,
        ),
        posterior=AtomPosterior(
            alpha=5.0 if is_guard else 4.6,
            beta=1.0,
            wins=4,
            trials=4,
            expected_gain_range_pct=(0.0, 0.0) if is_guard else gain_range,
            evidence_ops=list(evidence_ops or list(target_ops[:3])),
        ),
    )


# ---------------------------------------------------------------------------
# 1. 910A TIK FlashAttention (v1/v2)
# ---------------------------------------------------------------------------
_FA910A_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-FA910A-01-FRACNZ_TIK_TILING",
        title="910A TIK FlashAttention: FracNZ I/O + UB-Budget Br/Bc Tile Selection",
        group="910a_fa",
        slug="fracnz_tik_tiling",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax"],
        transforms=["FracNZTiledLoad", "UBAwareTileSelection"],
        summary=(
            "910A TIK FlashAttention consumes FracNZ tiles directly (Q/K/V pre-laid out as "
            "(N1, M, N0=16) fractals; DMA granularity 32B = 16 fp16 lanes). Tile selector is "
            "head-dim aware: Br=min(64,Nq), Bc=min(512,N); clamp Bc<=256 when d>=96 and "
            "Bc<=128 when d>=192; a second UB-budget stage raises Br (<=512 when Bc<=64,d<=64; "
            "<=256 when Bc<=160,d<=160; <=128 when Bc<=256,d<=256). Every tail extent is "
            "rounded up to 16 fp16 lanes; v2 simplifies to fixed Br=128, Bc=256. Single-op "
            "result on 910A: 11.25%-36.9% faster than baseline; end-to-end 1024x768 sequence "
            "traffic 22654MB/22.19s -> 8296MB/18.50s (1.2x) and 12 images 14.83s (1.5x); "
            "2048x1024 baseline OOM vs 12336MB/193.6s."
        ),
        tl_snip=(
            "Br, Bc = (128, 256)  # clamp Bc to 128 when head_dim >= 192, 256 when >= 96\n"
            "q_tile = T.alloc_shared((Br, head_dim), 'float16')\n"
            "s_tile = T.alloc_shared((Br, Bc), 'float16')"
        ),
        tr_snip=(
            "BLOCK_M, BLOCK_N = 128, 256  # reduce BLOCK_N to 128 when HEAD_DIM >= 128\n"
            "q = tl.load(Q_block_ptr); k = tl.load(K_block_ptr)"
        ),
        ir_snip=(
            "hivm.hir.load {hivm.data_layout = #hivm.data_layout<ND>} + FracNZ tile attrs; "
            "tile sizes derived from 32B-aligned fractal bounds"
        ),
        shape_predicates=["seq_len >= 512", "head_dim % 16 == 0"],
        cm_predicates=["aic_mac_ratio < 0.65 || ub_overflow_risk"],
        falsifications=[
            "Do not reuse a fixed Br/Bc when head_dim > 128 or seq_len is tiny: re-derive from "
            "32B-aligned FracNZ and L1/UB budgets, else spill or OOB tile loads."
        ],
        gain_range=(11.0, 37.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-02-QOUTER_UB_STATE",
        title="910A TIK FA v2: Q-Outer Loop With UB-Resident (m, l, O) and Single Final Normalization",
        group="910a_fa",
        slug="qouter_ub_state",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["QOuterLoopUBStateResident", "DeferredFinalNormalization"],
        summary=(
            "v1 looped batch -> KV-block outer -> Q-block inner, kept m/l in GM workspace and "
            "read-modified-wrote O in GM every KV block with a normalized-every-step update "
            "(scale1=li*exp(delta)/li_new, scale2=exp(delta)/li_new). v2 flips to batch -> Q-block "
            "outer -> KV-block inner: Q loaded once, mi/li/Oi/Sij all resident in UB across the KV "
            "loop, O accumulated unnormalized as O = O*exp(mi_old-mi_new) + P*V, then divided once "
            "by l at the end (FP32 Newton reciprocal). First KV block takes an explicit copy branch "
            "instead of running update math. Eliminates per-block O GM read/write traffic."
        ),
        tl_snip=(
            "for m_blk in T.serial(NUM_M_BLOCKS):\n"
            "    load Q_tile once; m_i=0, l_i=0, o_acc=0 in UB\n"
            "    for n_blk in T.serial(NUM_N_BLOCKS):\n"
            "        alpha = exp(m_old - m_new); o_acc = o_acc*alpha + pv; l_i = l_i*alpha + rowsum\n"
            "    store o_acc / l_i[:, None]"
        ),
        tr_snip=(
            "for start_m in range(lo, hi, BLOCK_M):\n"
            "    m_i = tl.full([BLOCK_M], -float('inf'), tl.float32); l_i = tl.zeros_like(m_i)\n"
            "    for start_n in range(0, N_CTX, BLOCK_N):\n"
            "        alpha = tl.exp(m_i - m_ij); acc = acc * alpha[:, None] + pv; l_i = l_i*alpha + l_ij\n"
            "    acc = acc / l_i[:, None]"
        ),
        ir_snip=(
            "scf.for %m over Q blocks { hivm.hir.mmadL1 O=QK; vector softmax; "
            "hivm.hir.mmadL1 O+=P*V with iter_args(acc) } then single epilogue div"
        ),
        falsifications=[
            "First-block copy branch assumes state init at kv_blk==0; with seqlen < Bc or empty "
            "rows the first block still must apply mask/tail handling before softmax."
        ],
        gain_range=(12.0, 40.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-03-NEXT_K_PREFETCH_QK_OVERLAP",
        title="910A TIK FA v2: Software-Pipelined Next-K Load + Next QK^T Before Current PV",
        group="910a_fa",
        slug="next_k_prefetch_qk_overlap",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["NextTilePrefetchOverlap", "CVSoftwarePipeline"],
        summary=(
            "Inside the KV loop, when kv_blk_idx < Tc-2 the next K tile is loaded into L1 and "
            "S_{j+1} = Q*K_{j+1}^T is computed into the Sij_ub workspace BEFORE output_compute "
            "(P*V) of block j; the first score block is computed before entering the loop. This "
            "overlaps cube matmul of the next block with vector softmax/PV of the current block "
            "and relies on compiler-inserted event sync per statement scope. L0A/L0B use "
            "double-buffered ping-pong along K in 16-wide chunks with is_bias=0 on first chunk "
            "(init L0C) and is_bias=1 on subsequent accumulate chunks; odd K-chunk tail handled "
            "separately."
        ),
        tl_snip=(
            "T.Pipelined(NUM_N_BLOCKS, num_stages=2):\n"
            "    k_next = T.copy(K[...]); s_next = T.gemm_v0(q, k_next, transpose_B=True)"
        ),
        tr_snip=(
            "for start_n in tl.range(lo, hi, BLOCK_N, num_stages=2):\n"
            "    k = tl.load(K_block_ptr); qk = tl.dot(q, tl.trans(k))\n"
            "    # num_stages + multibuffer software-pipeline GM->L1->L0->cube"
        ),
        ir_snip="scf.for {hivm.loop_multi_buffer = 2 : i32} pipelining load/mad/vector stages",
        tl_flags=["TL-only", "T.Pipelined(num_stages=2)"],
        tr_flags=["num_stages=2", "multibuffer=True"],
        ir_flags=["--enable-auto-multi-buffer=true"],
        falsifications=[
            "Prefetch requires a Tc-2 guard to avoid out-of-range loads; the Sij workspace reused "
            "for S/P must not alias the buffer still read by PV."
        ],
        gain_range=(15.0, 45.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-04-CUBE_ONES_ROWSUM",
        title="910A TIK FA: Row-Sum via Cube Matmul With All-Ones Column (GEMV Offload)",
        group="910a_fa",
        slug="cube_ones_rowsum",
        target_ops=["FlashAttention", "Softmax", "FlashAttentionScoreGradEnhance"],
        transforms=["CubeOnesRowSumOffload", "VectorToCubeReduction"],
        summary=(
            "Softmax row-sum is moved off the vector unit: P (M,K) is multiplied by an all-ones "
            "matrix (K,16) resident in L1/L0B, producing (M,16) whose first column is the row sum "
            "(transpose then extract row). On 910/910B the vector unit is ~128 fp16 ops/cycle while "
            "the cube does 16x16 fp16 matmul/cycle; attention is >80% vector work on 910A, so "
            "moving reductions to cube is the single highest-leverage transform. Keep the ones "
            "matrix resident across all blocks so it never reloads."
        ),
        tl_snip=(
            "ones_l1 = T.alloc_shared((Bc_aligned, 16), 'float16'); fill_ones(ones_l1)\n"
            "row_sum = T.gemm_v0(p_l1, ones_l1)  # first column = row sum, transpose + extract"
        ),
        tr_snip=(
            "ones = tl.full((BLOCK_N, 16), 1.0, q.dtype)  # hoist outside N loop\n"
            "row_sum = tl.dot(p, ones)[:, 0]"
        ),
        ir_snip="hivm.hir.mmadL1(P, ones) then vector extract column 0",
        shape_predicates=["BLOCK_N >= 64"],
        falsifications=[
            "Vector row-sum wins for tiny BLOCK_N or M (see KIR-HIST-V2C-04 thresholds); only "
            "offload when reduction volume amortizes the extra cube matmul."
        ],
        gain_range=(15.0, 50.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-05-NEWTON_RECIP_NORMALIZE",
        title="910A TIK FA: FP32 Newton-Refined Reciprocal for Final 1/l Normalization",
        group="910a_fa",
        slug="newton_recip_normalize",
        target_ops=["FlashAttention", "Softmax", "RmsNorm"],
        transforms=["FP32NewtonReciprocal", "RepeatChunkedVectorTail"],
        summary=(
            "Final O normalization computes 1/l via vector helper that upcasts fp16 -> fp32 "
            "`vrec`, applies two Newton iterations r = r*(2 - x*r), then downcasts back to fp16; "
            "raw fp16 reciprocal error accumulates across the O row. Vector helpers auto-chunk "
            "sizes > 255*128 elements (8-bit vector repeat limit) and move 32B bursts with "
            "address-rollback tail handling plus per-element scalar copy when offset is not "
            "32B-aligned."
        ),
        tl_snip=(
            "r = T.recip(l_i_f32)\n"
            "for _ in T.serial(2): r = r * (2.0 - l_i_f32 * r)\n"
            "o_store = (o_acc * r[:, None]).to('float16')"
        ),
        tr_snip=(
            "inv_l = 1.0 / l_i  # fp32; optionally two Newton refinements before cast\n"
            "o = (acc * inv_l[:, None]).to(tl.float16)"
        ),
        ir_snip="arith.divf fp32 + Newton refine then arith.truncf",
        falsifications=[
            "Do not normalize O in fp16 with a raw hardware reciprocal on long reduction rows: "
            "verify max abs error on rows with l_i > 10^3."
        ],
        gain_range=(4.0, 12.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-06-FLAT_TASK_PARTITION_32CORES",
        title="910A TIK FA: Contiguous Flattened (batch, q_block) Task Partition Across 32 Cores",
        group="910a_fa",
        slug="flat_task_partition_32cores",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["ContiguousFlatTaskPartition", "UBScalarTaskMap"],
        summary=(
            "v2 flattens B*Tr tasks in (batch, q-block) order, divmod by core_num (32 AI cores) "
            "so cores below remainder get one extra task and each core owns a contiguous range, "
            "encoded as small int32 UB task-map tables (batch_start/batch_num, tr_start/tr_end). "
            "v1 instead weights each query block by its sparse-window block count "
            "`min(tr, prev_block_num) + 1 + min(next_block_num, Tc - tr - 1)` for causal/window "
            "load balance. Parallel entry uses for_range(block_num=core_num) mapped to block_idx."
        ),
        tl_snip=(
            "head, tail = tasks // num_cores, tasks % num_cores\n"
            "start = pid*(head+1) if pid < tail else pid*head + tail\n"
            "for t in T.serial(start, start + cnt): ..."
        ),
        tr_snip=(
            "for task in range(pid, NUM_TASKS, NUM_CORES):  # or contiguous per-pid ranges\n"
            "    b, m_blk = task // num_m_blocks, task % num_m_blocks"
        ),
        ir_snip="hivm task map computed in scalar prologue + persistent core loop",
        falsifications=[
            "Strided pid assignment over uneven causal blocks creates tail-core imbalance; use "
            "contiguous balanced ranges or binary-search sparse_start_idx for causal shapes."
        ],
        gain_range=(8.0, 25.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-07-MASK_TAIL_ALIGNMENT",
        title="910A TIK FA Guard: Partial Vector Mask Tail + 32B-Aligned DMA Burst Handling",
        group="910a_fa",
        slug="mask_tail_alignment",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["PartialVectorMaskTail", "AlignedBurstTailCopy"],
        summary=(
            "Non-16-aligned sequence tails are handled with a partial vector mask (valid lanes "
            "n mod 16) in rowmax and by skipping the partial block in the tree reduction so "
            "garbage lanes beyond n never pollute max; data_move requires 32B alignment, so GM<->UB "
            "vector copies split into full 32B bursts plus a tail moved by address rollback and "
            "scalar set_as. 910A masks are prebuilt additive fp16 tiles loaded in NZ layout with "
            "value -10000.0 (exp -> 0 without NaN)."
        ),
        tl_snip=(
            "tl.where(valid_lanes, row_max, -1e4)  # filter tail lanes before vcgmax\n"
            "# DMA tail: 32B bursts + scalar fixup"
        ),
        tr_snip=(
            "mask = offs_n[None, :] < seq_len  # predicate before max/exp\n"
            "qk = tl.where(causal_mask & mask, qk, -1e4)"
        ),
        ir_snip="vector mask predicate on tail lanes + 32B burst load/store attrs",
        kind="guard",
        platforms=["a2"],
        falsifications=[
            "Tail padding read as real data corrupts rowmax and normalization; always probe "
            "non-16-aligned seqlens (e.g. 77->80) and non-32B-aligned head_dim offsets."
        ],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-08-LAYOUT_TRANSFORM_UTILS",
        title="910A TIK FA: On-Chip Layout Conversions (KN->K1NK0, Transpose, Cube Broadcast, Log2 Doubling)",
        group="910a_fa",
        slug="layout_transform_utils",
        target_ops=["FlashAttention", "Transpose", "FlashAttentionScoreGradEnhance"],
        transforms=["OnChipLayoutReorder", "CubeVectorBroadcast", "Log2DoublingBroadcast"],
        summary=(
            "Layout helpers on the vector side: (K,N)->(K1,N,K0) V reorder by per-16-row UB "
            "transpose slabs; vector (M,)->(M,N) broadcast via cube broadcast_ub_to_l0c + vector "
            "transpose + log2-doubling data_move until N; (N1,M,N0)->(M,N) reorder via strided "
            "data_move. V reorder is a known cost (marked TODO in code) - v2 avoids per-block "
            "reorder by loading V straight as (K,N) zN and using a transpose-load mmad variant."
        ),
        tl_snip=(
            "T.copy(V_gm, v_ub); T.transpose(v_ub, v_t_ub)  # prefer load-time ND2NZ/zN when possible"
        ),
        tr_snip=(
            "v = tl.load(V_block_ptr)  # keep natural (S,D) layout; use tl.trans(v) in dot\n"
            "pv = tl.dot(p, v)"
        ),
        ir_snip="hivm load with data_layout attrs (ND/NZ) + transpose flag on L1->L0 load",
        falsifications=[
            "Do not transpose V on the vector unit every KV block: prefer load-time layout "
            "conversion or transpose-load from L1 (910B MTE2 ND2NZ / load_cbuf_to_ca transpose)."
        ],
        gain_range=(5.0, 18.0),
        platforms=["a2"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-09-SPARSE_WINDOW_BALANCE",
        title="910A TIK FA: Sparse-Window Block-Count Load Balancing (prev/next_block_num)",
        group="910a_fa",
        slug="sparse_window_balance",
        target_ops=["CompressedSparseAttentionCore", "FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["WindowedBlockCountBalance"],
        summary=(
            "v1 task mapping reserves `prev_block_num` / `next_block_num` (defaults 65536 = "
            "dense) and weights each query block by `min(tr, prev_block_num) + 1 + "
            "min(next_block_num, Tc-tr-1)` blocks, so sliding-window / causal sparse attention "
            "distributes equal KV-block work per core. In the newer Triton-Ascend kernel this "
            "generalizes to per-row valid block counts + a binary-search `partition_sparse_data` "
            "producing load-balanced sparse_start_idx ranges per core."
        ),
        tl_snip=(
            "work = min(row_blk, prev_blocks) + 1 + min(next_blocks, total_blks - row_blk - 1)\n"
            "assign contiguous [row_blk] ranges by prefix work per core"
        ),
        tr_snip=(
            "row_work[i] = valid_blocks(i); prefix = cumsum(row_work)\n"
            "core range [lo, hi] by binary search on prefix <= my_budget"
        ),
        ir_snip="scalar prologue prefix/binary-search partition feeding per-core block ranges",
        shape_predicates=["causal == true or sliding_window != full"],
        falsifications=[
            "Round-robin block stride wastes up to 2x on triangular causal work; switch to "
            "work-weighted contiguous partition."
        ],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FA910A-10-L0C_FP32_INLINE_CAST",
        title="910A TIK FA: FP32 L0C Accumulation With Inline L0C->UB Downcast (CRMODE)",
        group="910a_fa",
        slug="l0c_fp32_inline_cast",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["FP32L0CAccumulator", "InlineL0CDowncast"],
        summary=(
            "All cube mmad operations accumulate in an fp32 L0C tile (N1,M,16); the L0C->UB "
            "transfer carries an inline F32->F16 cast (CRMODE_F32toF16) so the vector side keeps "
            "fp16 S/P/O/m/l buffers while dot products retain fp32 accumulation. High-level "
            "matmul wrapper and hand-written K-chunked mmad both initialize L0C on the first K "
            "chunk (is_bias=0) and accumulate afterwards (is_bias=1)."
        ),
        tl_snip="T.gemm_v0(a_l1, b_l1, c_l0c, init=(ko == 0))  # fp32 L0C, cast on copy out",
        tr_snip="qk = tl.dot(q, k)  # tl.dot accumulates fp32 in L0C; cast only after softmax",
        ir_snip="hivm.hir.mmadL1 init flag on first K tile; fp32 tensor accumulator",
        falsifications=[
            "Never cast QK to fp16 before softmax or accumulate P*V in fp16 on the vector side: "
            "recheck against fp32 reference at long sequence lengths."
        ],
        gain_range=(5.0, 15.0),
        platforms=["a2", "a3", "950"],
    ),
)


# ---------------------------------------------------------------------------
# 2. Vector->Cube transform algebra + 3. EXP precision tiering
# ---------------------------------------------------------------------------
_V2C_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-V2C-01-REDUCTION_TO_GEMV_ONES",
        title="Vector->Cube Transform: Reduction = GEMV With Resident All-Ones Vector in L0B",
        group="v2c",
        slug="reduction_to_gemv_ones",
        target_ops=["FlashAttention", "Softmax", "RmsNorm", "CrossEntropyLoss"],
        transforms=["CubeReductionViaOnesMatrix", "ResidentOperandL0Reuse"],
        summary=(
            "Any row/column reduction is a matrix product with an all-ones matrix. Construct the "
            "ones matrix once and keep it resident in L0A/L0B across loop iterations: the reload "
            "count drops from M/16 per M-tile to 1. In a worked attention case (32 row-sums of a "
            "128x256 tile) the cube offload removes most of the vector reduction pipe; combine "
            "with row rescaling folded into the same cube pass."
        ),
        tl_snip=(
            "ones_l0 = T.alloc_l1((K, 16), 'float16'); fill_ones(ones_l0)  # once, resident across loop\n"
            "s = T.gemm_v0(tile_l0, ones_l0)"
        ),
        tr_snip="ones = tl.full((K, 16), 1.0, tl.float16)\nrow_sum = tl.dot(tile, ones)[:, 0]",
        ir_snip="hivm.hir.mmadL1 with hoisted constant ones operand in L1",
        shape_predicates=["rows >= 64", "cols >= 64"],
        falsifications=[
            "Avoid when K < 64 or rows are tiny: cube setup + staging costs exceed vector reduce."
        ],
        gain_range=(15.0, 50.0),
    ),
    dict(
        atom_id="KIR-HIST-V2C-02-SCALAR_MUL_TO_DIAG",
        title="Vector->Cube Transform: Element-wise x Scalar = Diagonal Matrix Multiply With Resident Diagonal",
        group="v2c",
        slug="scalar_mul_to_diag",
        target_ops=["FlashAttention", "Softmax", "RmsNorm", "SwiGlu"],
        transforms=["CubeScalarMulViaDiagonal", "ResidentDiagonalOperand"],
        summary=(
            "Multiplying a matrix by a scalar is a matmul by scalar*I (diagonal matrix). Keep the "
            "constructed diagonal resident in L0A/L0B: reload count drops from M*K*K/256 to 1. "
            "In attention, the per-row O rescale by exp(m_old - m_new) or the segment update "
            "alpha is the candidate; replacing the vector pass with a cube diag multiply shows "
            "up to 3.5x on the isolated op and ~46.8% end-to-end on a 128x256 attention vector "
            "profile."
        ),
        tl_snip=(
            "diag_l0 = T.alloc_l1((K, K), 'float16'); fill_diag(diag_l0, scale)  # resident\n"
            "o_tile = T.gemm_v0(diag_l0, pv_l0)"
        ),
        tr_snip=(
            "scale_tile = tl.load(SCALE_block_ptr).to(tl.float32)  # keep vector rescale in fp32\n"
            "acc = acc * scale_tile[:, None] + pv"
        ),
        ir_snip="hivm.hir.mmadL1(A=diag_const_l1, B=matrix_l1) with resident diag operand",
        shape_predicates=["M >= 64", "K >= 64"],
        falsifications=[
            "Keep scalar rescale on vector when the rest of the row math is already vector-bound "
            "and the diag staging would round-trip through GM/L2."
        ],
        gain_range=(12.0, 45.0),
    ),
    dict(
        atom_id="KIR-HIST-V2C-03-ROW_MUL_TO_DIAG_ROWS",
        title="Vector->Cube Transform: Row-wise Multiply = Diagonal Matrix (K/16 Reloads)",
        group="v2c",
        slug="row_mul_to_diag_rows",
        target_ops=["FlashAttention", "RmsNorm", "Softmax"],
        transforms=["CubeRowScaleViaDiagonal"],
        summary=(
            "Per-row scaling diag(vec)*M or M*diag(vec) is expressed as a cube matmul; when the "
            "scale vector varies per row, the constructed diagonal reload count drops from "
            "M*K*K/256 to K/16 because only one diagonal slab needs rebuilding per K/16 chunk. "
            "Use for softmax row rescaling / normalization where per-row scalars are uniform "
            "across row length."
        ),
        tl_snip=(
            "for kb in T.serial(K // 16):\n"
            "    build_diag(diag_l1, row_scale_ub[kb]); tile_l0 = T.gemm_v0(diag_l1, tile_l0)"
        ),
        tr_snip=(
            "row_scale = tl.load(scale_ptr).to(tl.float32)\n"
            "acc = acc * row_scale[:, None]  # or fold into epilogue"
        ),
        ir_snip="hivm.hir.mmadL1 diagonal-slab loop with K/16 rebuild",
        shape_predicates=["K >= 128"],
        falsifications=[
            "Not worthwhile when the row-scale vector already lives in the vector unit and the "
            "output is consumed by vector: the L2 staging round-trip wins."
        ],
        gain_range=(10.0, 35.0),
    ),
    dict(
        atom_id="KIR-HIST-V2C-04-COST_MODEL_THRESHOLDS",
        title="Vector->Cube Offload Cost Model: Rows / Cols / Aspect Thresholds on 910",
        group="v2c",
        slug="cost_model_thresholds",
        target_ops=["Softmax", "FlashAttention", "RmsNorm", "Exp"],
        transforms=["CubeOffloadCostGate"],
        summary=(
            "Measured cube-vs-vector speedup ratios on the 910 series (vector ~128 fp16 ops/cycle "
            "vs cube 16x16 fp16 matmul/cycle; cube >90% die area): as rows grow 1.75x -> 3.50x; "
            "as cols grow: ~0.51x at small cols (vector wins), ~0.50x around 64-128, ~2.82x at "
            "128-192, ~3.0x above 192 cols (cube wins); square tiles: 0.92/0.69/0.55x for small "
            "dims rising to 2.82/3.27/3.54x for large squares. Gate cube offload on: elementwise "
            "volume cost > cube matmul cost + UB->L1/GM staging when cols >= 128."
        ),
        tl_snip=(
            "if cols >= 128 and rows >= 64: offload_to_cube()\n"
            "else: vector_simd_path()"
        ),
        tr_snip="# decide BLOCK_N >= 128 for cube tile; otherwise keep vector reduction",
        ir_snip="cost-model gate: mmad tile >= 64x128 vs hfusion elementwise",
        shape_predicates=["cols >= 128"],
        cm_predicates=["aiv_vec_ratio > 0.50 && cols >= 128"],
        falsifications=[
            "Reject cube offload when cols < 128 or matrix dims are small (<~96): measured "
            "0.5-0.9x regressions."
        ],
        kind="guard",
    ),
    dict(
        atom_id="KIR-HIST-V2C-05-UB_TO_L0_NOT_DIRECT",
        title="Vector->Cube Guard: UB Cannot Transfer Directly to L0A/L0B; Stage Through L1/L2",
        group="v2c",
        slug="ub_to_l0_not_direct",
        target_ops=["FlashAttention", "Softmax", "QuantMatmul"],
        transforms=["NoDirectUBToL0Staging"],
        summary=(
            "On Ascend 910/910B there is no direct UB->L0A/L0B transfer path: vector-side data "
            "must be staged through L1 (via GM/L2 workspace or an existing L1 buffer) before "
            "cube mmad; and on 910B L1 does not connect cube and vector either - L2 (192MB, "
            "7.86TB/s) is the exchange layer. Budget staging traffic and buffer lifetimes "
            "explicitly; keep operands resident in L1/L0 across repeated uses to avoid repeated "
            "GM round-trips."
        ),
        tl_snip=(
            "# no T.copy(ub, l0) path: write ub -> GM/L1 workspace, then load to L1/L0\n"
            "T.copy(ub_tile, ws_gm); T.copy(ws_gm, l1_tile)"
        ),
        tr_snip=(
            "# cube dot operands come from GM block_ptrs; vector->cube handoff goes through L2\n"
            "tl.store(ws_ptrs, p_cast); ...; k = tl.load(K_block_ptr)"
        ),
        ir_snip="hivm load/store pipe attrs: MTE3 ub->GM then MTE2 GM->L1; no UB->L0 pipe",
        kind="guard",
        falsifications=[
            "Assuming a UB->L0 path yields compile failure or an extra GM/L2 round trip that can "
            "negative the offload gain; always account staging bytes in the cost model."
        ],
    ),
    dict(
        atom_id="KIR-HIST-V2C-06-FA32_ROWSUM_END2END",
        title="Vector->Cube Worked Example: FA 32xRowSum(128x256) -> 46.8% End-to-End Reduction",
        group="v2c",
        slug="fa32_rowsum_end2end",
        target_ops=["FlashAttention", "Softmax"],
        transforms=["VectorToCubePipelineRewrite"],
        summary=(
            "Attention vector ops exceed 80% of operator time in the classic 910A analysis. "
            "Applying the algebra to a 32-row softmax tile on a 128x256 block: rewrite row-sum "
            "as ones matrix GEMV with resident ones in L0B, rewrite the per-row rescale as "
            "resident diagonal product, keep both constructed matrices resident across the loop; "
            "the isolated step gains up to 3.54x and the end-to-end operator time drops 46.8%. "
            "Checklist: enumerate vector ops -> express as ones/diag matmul -> residency analysis "
            "-> cost gate (KIR-HIST-V2C-04)."
        ),
        tl_snip=(
            "ones_l1 = fill_ones((BLOCK_N, 16)); diag_l1 = fill_diag(scale)\n"
            "rowsum = T.gemm_v0(p_l1, ones_l1); o_scaled = T.gemm_v0(diag_l1, o_l1)"
        ),
        tr_snip="cube offload not always available in Triton: emulate via larger BLOCK_N / tl.dot",
        ir_snip="hivm.hir.mmadL1 for reduction + scale, resident L1 constants",
        gain_range=(20.0, 47.0),
    ),
)

_EXP_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-EXP-01-EXP_M8_V2_FP32",
        title="EXP Tiering: `exp_m8_v2` Polynomial in FP32 = Accuracy-Equal, ~1.10x Faster",
        group="exp",
        slug="exp_m8_v2_fp32",
        target_ops=["Softmax", "Exp", "FlashAttention"],
        transforms=["PolynomialExpFP32"],
        summary=(
            "Vector `Vexp` fp32 baseline (287.74us at seq 512, 4238.5us at seq 2k) vs polynomial "
            "`exp_m8_v2` fp32 (261.36us / 3843.2us): 1.099x / 1.114x with equal accuracy. "
            "Polynomial input clipped at -13.6796875 where exp underflows. Downstream row-sum "
            "stays fp32."
        ),
        tl_snip="T.simd.vexp(x)  # or polynomial exp_m8_v2 approximation in SIMD registers",
        tr_snip="p = tl.math.exp(qk)  # fp32 exp; accuracy-preserving",
        ir_snip="hfusion unary exp lowering (fp32) or poly exp_m8_v2 sequence",
        shape_predicates=["seq_len >= 512"],
        gain_range=(8.0, 14.0),
    ),
    dict(
        atom_id="KIR-HIST-EXP-02-EXP_M8_V2_FP16_GUARD",
        title="EXP Tiering Guard: `exp_m8_v2` FP16 (~1.45-1.52x) Needs FP32 Row-Sum; `exp_fast` Forbidden",
        group="exp",
        slug="exp_m8_v2_fp16_guard",
        target_ops=["Softmax", "Exp", "FlashAttention"],
        transforms=["PolynomialExpFP16WithFP32RowSum"],
        summary=(
            "`exp_m8_v2` fp16 is 197.82us (1.450x) at seq 512 and 2825.2us (1.516x) at seq 2k "
            "with accuracy 1.00, provided row-sum accumulates in fp32. `exp_fast` fp16 "
            "(207.17us / 2958.6us, maxDiff 0.00463, accuracy 0.69/0.998) fails accuracy. "
            "If row-sum is also fp16, `exp_m8_v2` is already near-optimal: even moving to a "
            "64-bit-exp higher precision yields no measurable gain."
        ),
        tl_snip=(
            "p = polynomial_exp_m8_v2(qk).to('float16'); rowsum = T.reduce_sum(p.to('float32'))"
        ),
        tr_snip="p = tl.math.exp(qk)  # keep fp32 until p cast; sum in fp32 before any cast",
        ir_snip="hfusion exp poly fp16 + extf before reduction (AP02)",
        kind="guard",
        shape_predicates=["seq_len >= 512"],
        falsifications=[
            "Reject `exp_fast` fp16 unless tolerance accepts maxDiff >= 4.6e-3 (observed 69% "
            "element accuracy drop); never accumulate softmax sums in fp16."
        ],
    ),
    dict(
        atom_id="KIR-HIST-EXP-03-EXP_DTYPE_ROWSUM_MATCHING",
        title="EXP Tiering: Keep Softmax Row-Sum in FP32 Regardless of Exp Precision (FP8 P Cast Order)",
        group="exp",
        slug="exp_dtype_rowsum_matching",
        target_ops=["Softmax", "Exp", "FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["FP32RowSumInvariant"],
        summary=(
            "Even when exp output is fp16, accumulating row sums across a 256-512 len tile in "
            "fp16 loses accuracy; fp32 row-sum is the invariant. In FP8 attention kernels: "
            "compute `p_fp32 = tl.math.exp(qk)`, derive `p_cast = p_fp32.to(q.dtype)` for the "
            "PV dot, but compute the sum `l_ij = tl.sum(p_fp32, axis=1)` from pre-cast fp32 "
            "values (matching the reference tsoftmax which sums unquantized p)."
        ),
        tl_snip="rowsum = T.reduce_sum(p.to('float32'), axis=1)  # before any fp16/fp8 cast",
        tr_snip=(
            "p = tl.math.exp(qk); l_ij = tl.sum(p, 1); p_cast = p.to(q.dtype)\n"
            "pv = tl.dot(p_cast, v)"
        ),
        ir_snip="extf fp16->fp32 before hfusion reduce (AP02)",
        kind="optimization",
        gain_range=(4.0, 10.0),
        shape_predicates=["BLOCK_N >= 128"],
    ),
)


# ---------------------------------------------------------------------------
# 4-8. TiledSelfAttention, decoding, backward, short/long sequence regimes
# ---------------------------------------------------------------------------
_TSA_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-TSA-01-L2_SEGMENT_PARTIAL_SCORES",
        title="TiledSelfAttention: L2-Cached Partial Scores + One Full Softmax per KV Segment",
        group="tsa",
        slug="l2_segment_partial_scores",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["L2SegmentScoreBuffering", "SegmentLevelFullSoftmax"],
        summary=(
            "910B has no L1 interconnect between cube and vector: exchange goes through L2 "
            "(192MB, 7.86TB/s vs HBM 1.6TB/s). TiledSelfAttention computes a segment of N blocks "
            "of partial Q*K^T scores, caches them in L2, runs one full softmax per segment (not "
            "per block), then PV on cube; this removes FA2's per-block online rescale and the "
            "per-block cube->vector O move. The tile model minimizes (L2 + GM traffic time + "
            "vector compute + sync) subject to L2 capacity, splitting footprint between S/P "
            "intermediates and QKV cache. Results on 910B1: 0.89-1.06x A100 FA2; vs CANN fusion "
            "attention forward 1.07-1.68x, backward 1.6-2x."
        ),
        tl_snip=(
            "s_l2 = T.alloc_shared((BLOCK_M, seg_blocks*BLOCK_N), 'float16')\n"
            "for j in T.serial(seg_blocks): T.gemm_v0(q_l1, k_l1, s_l2[:, j*BLOCK_N:])\n"
            "p = softmax_full_segment(s_l2); o += T.gemm_v0(p, v_l1)"
        ),
        tr_snip=(
            "for start_n in tl.range(lo, hi, BLOCK_N):\n"
            "    qk = tl.dot(q, tl.trans(k))  # scores segment streamed from L2\n"
            "    p = tl.math.exp(qk * sm_scale - lse[:, None])"
        ),
        ir_snip=(
            "hivm.hir.mmadL1 score segment to L2 buffer + vector full-segment softmax + "
            "hivm.hir.mmadL1 PV; multi_buffer=segment depth"
        ),
        shape_predicates=["seq_len >= 4096", "L2 footprint <= 192MB"],
        cm_predicates=["aic_mac_ratio < 0.65", "l2_hit_rate < 0.90"],
        falsifications=[
            "Segment depth must keep S/P + QKV cache inside 192MB L2; on 950 (128MB L2) "
            "re-derive segment size or fall back to smaller segments."
        ],
        gain_range=(15.0, 60.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-02-THREE_STAGE_ASYNC",
        title="TiledSelfAttention: 3-Stage Async Pipeline (Cube->Vector->Cube) Over 4-Stage FA2",
        group="tsa",
        slug="three_stage_async",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["ThreeStageCubeVectorCubePipeline", "CubeSideAccumulatedUpdate"],
        summary=(
            "FA2-style online softmax needs cube->vector->cube->vector (two vector trips and a "
            "per-block O update on vector). TiledSelfAttention needs only cube->vector->cube: "
            "partial scores from cube, one vector softmax/rescale per segment, PV on cube, and O "
            "accumulated on the cube side via DMA accumulate / cce atomic add (no fixp write per "
            "block). O-move count drops sharply: seqlen 8192, tile 128 gives 64 FA2 updates vs "
            "1 update when Sk=4096; O moves 64 -> 2."
        ),
        tl_snip=(
            "for seg in T.serial(num_segments):\n"
            "    T.gemm_v0(q_l1, k_l1, s_l2)   # cube\n"
            "    p = softmax(s_l2)              # vector once per segment\n"
            "    T.gemm_v0(p, v_l1, o_l0c, init=(seg == 0))  # accumulate on cube"
        ),
        tr_snip=(
            "for block in range(num_n_blocks):\n"
            "    qk = tl.dot(q, kT); p = exp(qk - m); acc += tl.dot(p, v)\n"
            "    # reduce per-block O rescale frequency with segment-level softmax"
        ),
        ir_snip="hivm.hir.mmadL1 O iter_args accumulate with segment-level vector softmax",
        shape_predicates=["seq_len >= 2048"],
        gain_range=(15.0, 50.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-03-INDEPENDENT_TILE_SHAPES",
        title="TiledSelfAttention: Decouple Cube (Square) vs Vector (Long-Strip) Tile Shapes",
        group="tsa",
        slug="independent_tile_shapes",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["DecoupledCubeVectorTiling"],
        summary=(
            "Cube throughput favors square tiles while vector throughput favors long strips; "
            "TiledSelfAttention lets cube and vector use independent Q/KV tile sizes within the "
            "L2 budget instead of forcing one BM/BN on both units. Tile selection is model-driven "
            "(MILP/cost function over N, S, D, block sizes T_k/T_v, bandwidths, activation cost, "
            "core count, L2 capacity, sync time). Apply the same principle in Triton: pick "
            "BLOCK_M/BLOCK_N for cube efficiency and separate vector block width."
        ),
        tl_snip="cube_tile = (128, 128); vec_tile = (16, 512)  # independent shapes",
        tr_snip="BLOCK_M, BLOCK_N, BLOCK_D = tuned independently from vector width; autotune",
        ir_snip="separate hivm tiling attrs for cube and vector regions",
        shape_predicates=["seq_len >= 2048"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-04-NFNB_PIPELINE",
        title="NFNB Pipeline: Hoist Next N-Block Batch's Cube Forward Ahead of Current Vector",
        group="tsa",
        slug="nfub_pipeline",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["NFNBHoistedCubeVectorPipeline"],
        summary=(
            "Schedule model with 4 workers (GM->L1, L1->L0, cube, vector) and MILP start-time "
            "variables x_i (GM->L1), y_i (L1->L0), z_i (cube), w_i (vector) with stage durations "
            "s, u, v, t and dependency edges (vector i depends on cube i; cube i+1 depends only "
            "on its tile load). NFNB hoists the next N-block batch's cube forward work ahead of "
            "the current segment's vector work so cube and vector overlap continuously instead "
            "of alternating. Evidence: pipeline simulator graphs show overlapping cube/vector at "
            "sync frequency N > 1 and BN%core_num jump tests."
        ),
        tl_snip=(
            "for seg in T.Pipelined(num_segments, num_stages=2):\n"
            "    qk_next = T.gemm_v0(q, k_next)  # hoist cube of seg+1 before vector of seg\n"
            "    p = softmax(s_cur)"
        ),
        tr_snip=(
            "for start_n in tl.range(lo, hi, BLOCK_N, num_stages=2):\n"
            "    qk = tl.dot(q, tl.trans(k))  # compiler pipelines next dot with current exp/PV"
        ),
        ir_snip="scf.for loop_multi_buffer=2 with software-pipelined stage schedule",
        shape_predicates=["seq_len >= 2048"],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-05-SEQSPLIT_BN_BNS",
        title="SeqSplit: BN-First Core Partitioning Then BNS Remainder (Worst-Best Core Gap <5%)",
        group="tsa",
        slug="seqsplit_bn_bns",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["BNFirstRemainderBNSSplit"],
        summary=(
            "Distribute attention blocks over cores first by whole BN block batches (balanced), "
            "then split the remainder along BNS; e.g. (B=2, H=12, S=600, D=128) over core_num=20. "
            "Keeps per-core KV work balanced within <5% worst-vs-best even for causal / triangular "
            "shapes, avoiding tail-core idle time at long sequence lengths."
        ),
        tl_snip=(
            "full_batches, rem = divmod(num_bn_batches, core_num)\n"
            "# whole BN batches per core, split remainder by BNS sub-blocks"
        ),
        tr_snip=(
            "grid = num_cores; per-core work = balanced BN batches + split remainder blocks\n"
            "if causal: sparse_start_idx partition"
        ),
        ir_snip="scalar work-split prologue -> per-core contiguous ranges",
        shape_predicates=["causal == true", "seq_len >= 2048"],
        falsifications=[
            "Naive round-robin core assignment on triangular causal blocks causes >10% core "
            "imbalance; verify with per-core cycle counters in msprof."
        ],
        gain_range=(8.0, 25.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-06-ONCHIP_L0C_ACCUM_UPDATE",
        title="TiledSelfAttention: On-Chip L0C Accumulation / DMA Atomic Add For O Update (Elide FixPipe)",
        group="tsa",
        slug="onchip_l0c_accum_update",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["DMAAtomicAccumulateOutputUpdate", "ElideFixpPerBlock"],
        summary=(
            "O = O*alpha + PV is performed without an L0C->UB->GM fixp round-trip per block: PV "
            "accumulates directly into O's buffer (cce atomic add / DMA accumulate to GM), and "
            "alpha correction is folded into a cube-side diagonal multiply or applied once per "
            "segment boundary. Removes per-block fixp writes (16x fewer at N=32 backward buffer "
            "depth). Guard: L0C cannot multiply a scalar in place - perform rescale via a "
            "diagonal matrix on cube or a vector pass at segment boundary."
        ),
        tl_snip=(
            "T.gemm_v0(p_l1, v_l1, o_l0c, init=(first))\n"
            "if segment_done: rescale diag; accumulate into GM with atomic add"
        ),
        tr_snip=(
            "tl.atomic_add(o_ptrs, pv)  # fp32 accumulation target zero-initialized in host\n"
            "# or accumulate in registers across M loop then single store"
        ),
        ir_snip="hivm.hir.mmadL1 init on first K/PV + atomic/accumulate store attr",
        shape_predicates=["seq_len >= 2048"],
        falsifications=[
            "Atomic accumulate requires zero-initialized fp32 output and single-writer or "
            "deterministic ordering; verify 20x dirty-buffer determinism (AP01)."
        ],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-07-SCALAR_QUEUE_AWARE",
        title="AscendC/Triton Scalar Queue Awareness: Hoist Address Math Out of the Hot Loop",
        group="tsa",
        slug="scalar_queue_aware",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["ScalarPrologueAddressHoisting"],
        summary=(
            "Scalar instructions dispatch MTE2/MTE1/MAD/FIXP (cube queues) and MTE2/VEC/MTE3 "
            "(vector queues) on Ascend; scalar ops in the hot loop (index math, loop counters, "
            "tile address calculation) serialize the pipeline when the scalar queue falls behind. "
            "Precompute loop-invariant addresses/increments early, prefer incremental pointer "
            "updates, and keep scalar ratio low (<~10-15%) as seen in msprof. In Triton-Ascend "
            "keep rank/index arithmetic simple and avoid unnecessary int64 casts in inner loops."
        ),
        tl_snip=(
            "base = compute_base_offsets()  # before loop\n"
            "for i in T.serial(N): ptr = base + i*STEP  # incremental, no div/mod in body"
        ),
        tr_snip=(
            "offs_m = start_m + tl.arange(0, BLOCK_M)  # hoisted outside inner N loop\n"
            "q_ptrs = Q + offs_m[:, None] * stride_tok + offs_d[None, :] * stride_d"
        ),
        ir_snip="scalar prologue hoisting + affine loop bounds; check aic_scalar_ratio",
        cm_predicates=["aic_scalar_ratio > 0.20 || aiv_scalar_ratio > 0.25"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-08-CROSS_AIC_SCHEDULE",
        title="Cross-Scheduling AIC Sub-Pipelines: Stagger AIC0/AIC1 Ahead of AIC2",
        group="tsa",
        slug="cross_aic_schedule",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["StaggeredAICSubPipelineStart"],
        summary=(
            "In mixed cube/vector attention (especially backward with multiple cube roles), "
            "starting every AIC sub-pipeline at the same tile index serializes on the shared "
            "vector stage. Offsetting AIC0/AIC1 start tile ahead of AIC2 by one pipeline stage "
            "overlaps cube sub-stages with vector softmax/dS production; deterministic stagger "
            "also avoids synchronized L2/HBM bursts across cores."
        ),
        tl_snip="loop_start = (base_block + stage_offset) % num_blocks  # staggered wavefront",
        tr_snip="block_id = (pid + core_id) % NUM_CORES  # swizzle initial tile order",
        ir_snip="scalar stagger offset on per-core loop bound start",
        shape_predicates=["seq_len >= 4096"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-09-HARDWARE_910B_DIFFERENCES",
        title="910B Split-Architecture Facts: L2 as Cube-Vector Exchange Layer, Bandwidth & Sync Costs",
        group="tsa",
        slug="hardware_910b_differences",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["SplitArchitectureL2ExchangeModel"],
        summary=(
            "910B: L1 does not connect cube and vector; vector FP32 5.7 TFLOPS vs A100 19.5; cube "
            "FP16 364 TFLOPS vs 312; HBM 1.6 TB/s vs 2.04; L2 192MB at 7.86 TB/s vs 40MB at 7.05; "
            "cross-core sync ~0.5-2us. L2 capacity makes long score segments feasible; long "
            "seqlen and non-triangular blocks amortize sync. Normalized to A100 FA2: Ascend C FA "
            "~0.6x, TiledSelfAttention 0.89-1.06x, FA1 ~0.35x; 910B3 decoding achieves 1.3 TB/s "
            "of 1.6 theoretical (1.4 measured); backward cube utilization 71.4% (from 30-40%)."
        ),
        tl_snip="L2-sized score segment buffer; keep KV tile in L1 across vector/cube exchange via GM/L2 workspace",
        tr_snip="block_ptr / eviction_policy aware of 192MB L2; BLOCK_N sized to keep S/P segment in L2",
        ir_snip="hivm data_layout / cache hints targeting L2 (NORMAL_FV / NOTALLOC policy)",
        shape_predicates=["platform in {910B2, 910B3, 910B1}"],
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-10-GQA_UNEQUAL_SEQ_IN_KERNEL_MASK",
        title="TiledSelfAttention Generalization: GQA Head-Axis Flatten, Unequal Q/KV, In-Kernel Mask",
        group="tsa",
        slug="gqa_unequal_seq_in_kernel_mask",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["GQAHeadAxisFlatten", "InKernelTiledMaskGeneration"],
        summary=(
            "Supports BF16/FP16, BNSD/BSH layout, unequal Q/KV seqlens, GQA by flattening the Q "
            "head axis into the dot so one K/V tile serves all heads in a group, non-16-aligned "
            "seqlen via clamped tail tiles, and in-kernel attention mask generation in 128x128 "
            "tiles (a 128K square fp16/uint8 mask is ~32GB in GM; materializing it is infeasible; "
            "small mask offsets built once per block per core). Sliding-window/shared-prefix "
            "masks handled at 32B granularity. The published TurboAttention snapshot ships GM "
            "mask input and ndNum=1 2D copies; treat 3D batch descriptors and in-kernel mask as "
            "design targets to validate per platform."
        ),
        tl_snip=(
            "mask_tile = (row_offs[:, None] >= col_offs[None, :])  # generated in kernel, not GM"
        ),
        tr_snip=(
            "mask = tl.load(ATTEN_MASK + ...)  # or in-kernel causal compare\n"
            "qk = tl.where(mask, qk, -1e4)"
        ),
        ir_snip="in-kernel mask tile generation + hivm mask attr on load",
        shape_predicates=["gqa_group >= 1", "q_seqlen != kv_seqlen"],
        falsifications=[
            "Materializing an (N_CTX, N_CTX) mask costs 32GB at 128K seqlen even at 1 byte; "
            "never allocate a full quadratic mask for long contexts.",
            "The custom-op snapshot instantiates head_dim=128 only (bf16/fp16), reads "
            "kv_num_heads at host but addresses K/V with q_num_heads (GQA broadcast unwired), "
            "and drives BNSD addressing only; validate per-build before assuming GQA/BSH."
        ],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-11-FWD_SEGMENT_PARTIAL_O_MERGE",
        title="Forward KV Segmentation: Splice KV Into <=32 Segments (4096 Tokens), Merge Partial O m/l In-Kernel",
        group="tsa",
        slug="fwd_segment_partial_o_merge",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["ForwardKVSegmentPartialOMerge", "AIVSubBlockHalfRowSplit"],
        summary=(
            "Forward splits long KV into large_small_ratio = ceil(kv_seqlen/4096) segments "
            "(KV_SPLIT_THRESHOLD=4096, max 32 segments = 131072 tokens). Each segment writes "
            "unnormalized partial O plus per-segment tmp_rowmax/tmp_rowsum; when ratio==1 the "
            "short path normalizes P inline and AIC writes attentionOut directly with no merge. "
            "AIV compute is split across two vector sub-blocks (1 AIC : 2 AIV per block): "
            "sub_m0 = (sub_block_id==1) ? (__m0 - __m0/2) : __m0/2, offset sub_block_id*__m0/2; "
            "update_o merges segments with exact weights exp(m_i - m_max) * O_i / l_sum and "
            "writes attentionOut, softmaxMax, softmaxSum. Workspace is 2-slot ping-pong "
            "(BUFFER_NUM=2 sp/p, TMP_OML_BUFFER_NUM=2 tmp_o/rowmax/rowsum)."
        ),
        tl_snip=(
            "segments = ceil_div(kv_seqlen, 4096)\n"
            "if segments == 1: normalize_inline_and_store()  # direct write\n"
            "else: per-segment partial o/m/l -> update_o merge"
        ),
        tr_snip=(
            "if kv_len <= SEG_THRESHOLD: single-pass normalized store\n"
            "else: partial = dot(p, v); merge = sum(exp(m_i-m)*partial)/sum(l_i*exp(m_i-m))"
        ),
        ir_snip="hivm multi-segment workspace buffers + vector merge epilogue",
        shape_predicates=["seq_len >= 4096"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-TSA-12-VECTOR_BISECTION_REDUCE_VBRCB",
        title="Vector Micro-Opt: Bisection Fold Reduce + vbrcb Expand Broadcast + UB Strip Height by Row Len",
        group="tsa",
        slug="vector_bisection_reduce_vbrcb",
        target_ops=["Softmax", "FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["BisectionFoldVectorReduce", "VbrcbExpandBroadcast", "AdaptiveUBStripHeight"],
        summary=(
            "Vector rowmax/rowsum use manual bisection fold reductions (foldx=64 fp32 / 128 half, "
            "halving foldn 4096..128 with vcmax/vcadd and __set_mask(foldx)), broadcast of the "
            "row scalar uses vbrcb expand (dstBlockStride=1, dstRepeatStride=8, repeat=len/8), "
            "and row-wise vector ops broadcast via src1BlockStride=0/src1RepeatStride=1 so one "
            "1-row block applies across repeats. UB strip height is chosen by row length "
            "(get_subm: 64/32/16/8/4/2/1 for S<=128..>=8192 bf16; up to 8k/16k segments) to "
            "keep long rows inside UB (grad layout ~177KB, forward ~186.5KB of 192KB). Use "
            "these primitives before trying polynomial exp or cube offload for small ops."
        ),
        tl_snip=(
            "row_max = T.reduce_max(s_ub, axis=1)  # compiler emits fold-reduce\n"
            "row_vec = T.broadcast(row_scalar, s_ub.shape)"
        ),
        tr_snip="m = tl.max(qk, 1); qk = qk - m[:, None]  # rows broadcast in reduce/mul",
        ir_snip="hivm vector reduce fold + vbrcb broadcast attrs; UB strip height from tile shape",
        shape_predicates=["seq_len >= 512"],
        gain_range=(5.0, 20.0),
        platforms=["a2"],
    ),
)

_DECODE_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-DEC-01-KV_SPLIT_GROUPS_ATOMIC_O",
        title="Turbo Decoding: KV-Seqlen Split Groups + Atomic-Add Partial O Merge (Fewer Segments, Fewer Syncs)",
        group="decode",
        slug="kv_split_groups_atomic_o",
        target_ops=["FlashAttention", "CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance"],
        transforms=["DecodeKVSplitGroupAtomicMerge"],
        summary=(
            "Decoding rows are (1, kv) memory-bound. Partition cores into M groups: outer BN "
            "groups over blocks, inner KV-seqlen split across cores in a group; each core computes "
            "a complete softmax for its KV segment and the partial O is merged via atomic add "
            "(cce atomic add / tl.atomic_add), avoiding a separate reduction kernel and extra GM "
            "round-trip. Design rule: fewer segments and fewer cross-core syncs; one-shot all BN "
            "tasks to reduce syncs; KV split min granularity ~1024; keep score/prob vectors in L2. "
            "Result: vs PagedAttention 1.04-1.85x (GQA +30-60%, bandwidth 1.3 TB/s)."
        ),
        tl_snip=(
            "group_id, split_id = decode_core_groups(core_num)\n"
            "partial = flash_decode(kv_slice); T.atomic_add(o_fp32, partial)"
        ),
        tr_snip=(
            "if split_kv: partial = tl.dot(p_cast, v); tl.atomic_add(O + offs, partial)\n"
            "# host zero-inits fp32 O and casts to fp16 after kernel"
        ),
        ir_snip="hivm atomic add store attr + scalar group/split id mapping",
        shape_predicates=["q_seqlen == 1", "kv_seqlen >= 1024"],
        cm_predicates=["mte2_ratio > 0.50 && aiv_vec_ratio < 0.20"],
        micro_bottlenecks=["HBM_BW_OR_TAIL_SPLIT"],
        falsifications=[
            "Excessive KV splits add >100us of cross-core sync on 910B; cap split count so "
            "sync cost < compute/bandwidth savings."
        ],
        gain_range=(10.0, 85.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-DEC-02-MEMORY_BOUND_KV_GM2L1",
        title="Turbo Decoding Guard: GM->L1 KV Load Dominates; Optimize Bandwidth and Sync, Not Vector Compute",
        group="decode",
        slug="memory_bound_kv_gm2l1",
        target_ops=["FlashAttention", "CompressedSparseAttentionCore"],
        transforms=["DecodeMemoryBoundKVStreaming"],
        summary=(
            "During decode the softmax vector work is tiny (1 row x kv) relative to KV traffic; "
            "the bottleneck is GM->L1 KV bandwidth and cumulative cross-core sync (~0.5-2us per "
            "sync on 910B). Optimize by: keeping score/prob vectors in L2, reading each KV tile "
            "once per head group, and one segment per split core. Do not apply per-small-tile "
            "online-softmax updates or per-tile sync in the decode loop."
        ),
        tl_snip="for kv_tile in T.serial(kv_seqlen // BLOCK_N): load KV once; accumulate in UB",
        tr_snip=(
            "for start_n in range(0, kv_len, BLOCK_N):\n"
            "    k = tl.load(K_block_ptr); v = tl.load(V_block_ptr); ..."
        ),
        ir_snip="MTE2 streaming attrs + minimal sync frequency",
        kind="guard",
        shape_predicates=["q_seqlen == 1"],
        cm_predicates=["mte2_ratio > 0.55"],
        micro_bottlenecks=["HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-DEC-03-BATCHED_GQA_HEADS",
        title="Turbo Decoding: Batch GQA Query Heads per KV Head to Reuse the KV Tile",
        group="decode",
        slug="batched_gqa_heads",
        target_ops=["FlashAttention", "CompressedSparseAttentionCore"],
        transforms=["DecodeGQAHeadBatching"],
        summary=(
            "For GQA decode, query heads sharing a KV head are batched into the Q row dimension "
            "(flattened head axis) so one KV tile load serves all of them. Example: "
            "(1,40,1,128) Q x (1,40,240K,128) KV gains +60% vs the accelerated library at min "
            "KV-split granularity 1024; core partition example (2,12,1,128) with core_num=20. "
            "BN/KV-split mapping stays balanced by grouping heads per KV head."
        ),
        tl_snip="Q_group = T.alloc_shared((gqa_group, head_dim)); reuse K/V tile across group",
        tr_snip="group_size = H_q // H_kv; fold head group into BLOCK_M rows",
        ir_snip="hivm load once + reuse in mmad for all query heads in group",
        shape_predicates=["q_seqlen == 1", "H_q > H_kv"],
        gain_range=(15.0, 60.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-DEC-04-910C_LONG_CTX_RESULTS",
        title="Long-Context Evidence: First-Token Latency -2.6% to -32.6% at 8k-128k Context",
        group="decode",
        slug="910c_long_ctx_results",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["LongContextFirstTokenLatencyOptimization"],
        summary=(
            "At 128k context with 50% prefill share, first-token latency drops ~30% -> end-to-end "
            "throughput +17.6% (8k-128k range: first-token -2.6% to -32.6%). LongBench inference "
            "speedup 1.11-1.49x and first-token 1.25-2.95x vs PyTorch self-attention; diffusion "
            "single-op +20%; LLM prefill +20%; decoding +10%. Use these as expected-gain "
            "calibration for long-context attention atoms."
        ),
        tl_snip="prefill segment tiling; decode split groups with atomic O merge",
        tr_snip="causal STAGE split + sparse_start_idx balance for long prefill",
        ir_snip="multi-buffer segment pipeline long-context projection",
        shape_predicates=["seq_len >= 8192"],
        gain_range=(10.0, 33.0),
        platforms=["a2", "a3"],
    ),
)


_BWD_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-BWD-01-SPACE_FOR_TIME_NBLOCK",
        title="Backward Space-For-Time: Buffer N Blocks in L2 to Cut FixP Writes (Optimal N=32 -> 16x Fewer)",
        group="bwd",
        slug="space_for_time_nblock",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["SpaceForTimeNBlockL2Buffering"],
        summary=(
            "Attention backward moves huge dS/dQ/dK/dV traffic. Allocate L2 buffers for N "
            "consecutive blocks of intermediate cube tiles so cube sub-results are consumed in "
            "batches instead of per block (space-for-time full buffering). On 910B1 optimal N=32 "
            "reduces fixp writes 16x and raises cube utilization from 30-40% to 71.4%; single-op "
            "backward +52%-86%, up to 2x vs CANN fusion attention backward. Constraint: "
            "N-block buffers plus Q/K/V cache and tiles must fit 192MB L2."
        ),
        tl_snip=(
            "for nb in T.serial(0, num_n_blocks, N_BUF):\n"
            "    cache dS/dP tile batch in workspace; consume vector batch; mmad dV/dK"
        ),
        tr_snip=(
            "for start_n in tl.range(0, N_CTX, BLOCK_N1, num_stages=2):\n"
            "    # batch N-block intermediates in scratch/workspace (limit_auto_multi_buffer_of_local_buffer)"
        ),
        ir_snip="workspace buffer attrs: N-block L2 buffering + delayed sync schedule",
        shape_predicates=["seq_len >= 4096", "backward == true"],
        gain_range=(20.0, 86.0),
        platforms=["a2", "a3"],
        evidence_ops=["FlashAttentionScoreGradEnhance", "FlashAttention", "CompressedSparseAttentionCore"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-02-DELAYED_CROSS_CORE_SYNC",
        title="Backward Delayed Cross-Core Sync: Sync Every M Blocks (Convex Trade-Off, M <= N)",
        group="bwd",
        slug="delayed_cross_core_sync",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["DelayedCrossCoreSyncFrequencyM"],
        summary=(
            "Cross-core cube<->vector sync costs ~0.5-2us on 910B. Increasing the sync interval "
            "M reduces sync stalls but raises pipeline buffer pressure/stall - a convex trade-off; "
            "choose M <= N where N is the space-for-time block batch size (e.g. sync once per M "
            "blocks with N=32 buffers). Pair with cross-scheduling/NFNB so deeper buffers are "
            "actually consumed. Sweep M with pipeline simulator before NPU runs."
        ),
        tl_snip="if (block_inner % M_SYNC == 0): T.sync_all()  # delayed barrier",
        tr_snip="sync_solver=True; let compiler place cross-core sync per multi-buffer stage",
        ir_snip="hivm graph sync solver + explicit delayed sync frequency attr",
        shape_predicates=["backward == true", "seq_len >= 4096"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-03-READ_FOR_WRITE_LOOP_SWAP",
        title="Backward Read-For-Write Loop Swap: KV-Outer/Q-Inner, dV/dK L0C Accum, dQ Atomic Add",
        group="bwd",
        slug="read_for_write_loop_swap",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["KVOuterQInnerBackwardLoopSwap", "OnChipdVdKAccumulation"],
        summary=(
            "With outer N-blocks (KV) and inner M-blocks (Q), dV and dK accumulate on-chip in "
            "L0C/registers across the inner M loop (single write), while dQ is scattered per "
            "(M,N) pair and merged by `tl.atomic_add` / DMA atomic accumulate into an fp32 dQ "
            "buffer (cast to fp16 on host). The Q-outer variant saves row-sum vector work but "
            "turns dV/dK updates into repeated fixp read-modify-writes - measure which traffic "
            "dominates (dV/dK volume vs dQ atomic collisions) before swapping. Flow: C1 Sij, "
            "V1 Delta_i, C2 dPij, V2 Pij, V3 dSij, C3 dVj, C4-1 dQi, C4-2 dKj (5 matmuls + 3 "
            "vector ops)."
        ),
        tl_snip=(
            "outer KV block: dk_acc, dv_acc in L0C\n"
            "  inner Q block: s = Q*K^T; p = exp(s - lse); dv += P^T dO; dp = dO V^T\n"
            "  dq = dS*K -> atomic add dQ; store dk/dv once"
        ),
        tr_snip=(
            "for start_n in range(0, N_CTX, BLOCK_N1):  # KV outer\n"
            "    dk_acc = tl.zeros(...); dv_acc = tl.zeros(...)\n"
            "    for start_m in range(0, N_CTX, BLOCK_M1):\n"
            "        dq = tl.dot(ds, k) * ratio; tl.atomic_add(DQ + q_ptrs, dq)"
        ),
        ir_snip="hivm.hir.mmadL1 iter_args for dK/dV + atomic consume/store for dQ",
        shape_predicates=["backward == true"],
        gain_range=(15.0, 50.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-04-REUSE_FWD_LSE_STATS",
        title="Backward Reuses Forward RowMax/RowSum: Store LSE Only, No Recompute Reduce",
        group="bwd",
        slug="reuse_fwd_lse_stats",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["StoreForwardLSEForBackward"],
        summary=(
            "Backward step 2 computes Pij = exp(Sij*scale - lse); forward stores only the "
            "log-sum-exp per row, so backward skips rowmax/rowsum reductions entirely. In the "
            "Q2TritonKernel FP8 kernel, forward stores M = m_i + log(l_i) in fp32 shape "
            "(B,H,N_CTX) and saves q,k,v,o,M; backward loads lse per M tile and computes "
            "p = exp(s_quant*sm_scale - lse[: , None]). Guard: lse must be fp32 and consistent "
            "with the mask/scale used in forward."
        ),
        tl_snip="lse = m_i + T.log(l_i); T.store(M_ptr, lse)  # fp32; backward loads M",
        tr_snip=(
            "m_i += tl.math.log(l_i); tl.store(M_ptrs, m_i)\n"
            "# backward: m = tl.load(M + offs_m).to(tl.float32); p = tl.math.exp(s*sm_scale - m[:, None])"
        ),
        ir_snip="forward extra fp32 lse output buffer; backward load only",
        shape_predicates=["backward == true"],
        gain_range=(8.0, 20.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-05-DELTA_PREPROCESS",
        title="Backward Delta Preprocess: Separate Kernel delta = sum(O*dO) in FP32",
        group="bwd",
        slug="delta_preprocess",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["PreprocessDeltaRowSum"],
        summary=(
            "Precompute row-wise delta = sum(O * dO, axis=1) once in a lean preprocess kernel "
            "(block 64 in Q2TritonKernel) instead of recomputing inside the inner M loop, "
            "breaking the dK/dV/dQ dependency chain. Store delta in fp32 with shape matching lse "
            "per (batch, head, token). Guard: use fp32 accumulation; low precision collapses on "
            "cancellation; validate delta shape and dtype before launching the main backward."
        ),
        tl_snip="delta = T.reduce_sum(o_f32 * do_f32, axis=1); T.store(Delta, delta)",
        tr_snip=(
            "@triton.jit def _attn_backward_preprocess(O, DO, Delta, ...):\n"
            "    delta = tl.sum(tl.load(O_ptr) * tl.load(DO_ptr), axis=1); tl.store(D_ptr, delta)"
        ),
        ir_snip="hfusion reduce fp32 over head_dim -> Delta f32 buffer",
        shape_predicates=["backward == true"],
        gain_range=(3.0, 10.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-06-BWD_BLOCK_TASK_MAPPING",
        title="Backward Persistent Task Mapping: 3D Tile Decomposition Over Total Blocks",
        group="bwd",
        slug="bwd_block_task_mapping",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["PersistentTaskLoopBlockDecomposition"],
        summary=(
            "Block index decomposition: Start = curQblkId*n_loop; m_idx0 = start % "
            "(m_loop*n_loop) / n_loop; n_idx0 = loop_inner % (m_loop*n_loop) % n_loop; "
            "Total_block = core_num * 32 (e.g. 640 for (1,20,4096,128)). A flat persistent task "
            "loop (for task in range(pid_core, NUM_TASKS, NUM_CORES), NUM_TASKS = "
            "(Z*H)*(N_CTX//BLOCK_N1)) schedules without host tiling; for causal, prefer "
            "contiguous balanced task ranges per core over strided assignment. Combine with "
            "compile-time tile constants and dynamic batch/seq."
        ),
        tl_snip="for t in T.serial(pid, total_blocks, num_cores): m_idx, n_idx = decompose(t)",
        tr_snip=(
            "for task in range(pid_core, NUM_TASKS, NUM_CORES):\n"
            "    z_h = task // NUM_N_BLOCKS; start_n = (task % NUM_N_BLOCKS) * BLOCK_N1"
        ),
        ir_snip="scalar prologue decompose + persistent core loop bounds",
        shape_predicates=["backward == true"],
        gain_range=(5.0, 15.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-BWD-07-ATOMIC_DV_DK_SINGLE_WRITE_AND_FLAG_MAP",
        title="Backward Atomic Output Writes: dV/dK Segment-Single Atomic Write, dQ Per-Block Atomic, Global Init Barrier",
        group="bwd",
        slug="atomic_dv_dk_single_write_flag_map",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["SegmentSingleAtomicWrite", "GlobalInitBarrierMode0"],
        summary=(
            "Backward cube processes 0..4: AIC0 S=QK^T, AIC1 dP=dO V^T into float workspace, "
            "AIC2 dV=P^T dO accumulating in a single L0C across the segment then written ONCE "
            "with set_atomic_f32() -> copy_matrix_cc_to_gm -> set_atomic_none(), AIC3 dQ=dS K "
            "double-buffered L0C written per block with atomic f32, AIC4 dK=dS^T Q segment-"
            "accumulated and written once atomically. Forward flag ids ping-pong by block parity "
            "(S ready 0/1, P ready 2/3, partial-O ready 4/5); backward uses fixed flag ids 0..3 "
            "and a single global mode-0 barrier (ffts_cross_core_sync(PIPE_MTE3, 1+256*10); "
            "wait_flag_dev(10)) after AIV_compute_d so every core's delta is ready before cube "
            "starts. AIV_compute_d distributes D rows evenly across 20 cores into workspace "
            "offset 0. Always pair set_atomic_f32 with set_atomic_none and zero-init targets."
        ),
        tl_snip=(
            "for kv_blk: dk_acc += ...; dv_acc += ...  # in-register/L0C accumulation\n"
            "atomic_add(dq_gm, dq); store_once(dk_gm, dk_acc); store_once(dv_gm, dv_acc)\n"
            "barrier_all()  # after delta = sum(O*dO) pre-pass"
        ),
        tr_snip=(
            "for start_n in ...:  # KV block\n"
            "    dk_acc = tl.zeros(...); dv_acc = tl.zeros(...)\n"
            "    for start_m in ...: tl.atomic_add(DQ + q_ptrs, dq)\n"
            "    tl.store(DK + k_ptrs, dk_acc); tl.store(DV + v_ptrs, dv_acc)"
        ),
        ir_snip="hivm atomic store attr pairs + mode-0 cross-core barrier after preprocess",
        shape_predicates=["backward == true"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL", "CUBE_OFFLOAD_CANDIDATE"],
        gain_range=(8.0, 25.0),
        platforms=["a2", "a3"],
    ),
)


_SHORT_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-SHORT-01-AXIS_MERGE",
        title="Short-Sequence Attention: Merge Batch x GQA-Head Axes (He-Axis) -> Avg 6x Throughput",
        group="short",
        slug="axis_merge",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["BatchSeqAxisMerge", "FlatTaskGridSchedule"],
        summary=(
            "The short-sequence kernel flattens task_total = num_batchs * kv_heads over "
            "CORE_NUM=20 cores with contiguous head/tail partition (block < tail gets head+1 "
            "tasks), and stacks the GQA query-head group into the GEMM M dimension: "
            "SEQ_M = num_heads/kv_heads, MAT_M = ROUND_UP_16B(SEQ_M) reduced until "
            "MAT_M*head_dim <= 32768 fp16 L0C half-buffer elements (capped 128). One K/V stream "
            "serves all SEQ_M heads. Measured: average 6x compute throughput via axis merge; "
            "single-op 6-14x vs SA; vs product FA prefill 2.2-2.5x, decoding 1.2-1.5x; "
            "whole-network 17-20%."
        ),
        tl_snip=(
            "task_total = num_batchs * kv_heads\n"
            "head, tail = divmod(task_total, core_num); contiguous task range per core"
        ),
        tr_snip=(
            "grid = min(num_cores, Z * H_kv)\n"
            "pid -> (batch, kv_head); M dimension stacks GQA query heads"
        ),
        ir_snip="flat task loop with scalar head/tail partition + M-stacked GQA group",
        shape_predicates=["seq_len <= 2048"],
        cm_predicates=["aiv_scalar_ratio > 0.20 || task_duration_us <= 10.0"],
        micro_bottlenecks=["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
        falsifications=[
            "Axis merge can inflate per-core launch work at tiny shapes; keep grid <= tasks and "
            "only merge when total_tasks >= num_cores."
        ],
        gain_range=(20.0, 140.0),
        platforms=["a2", "a3"],
        evidence_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
    ),
    dict(
        atom_id="KIR-HIST-SHORT-02-RING_BUFFER_SYNC",
        title="Short-Sequence Sync: One-Way Flow-Controlled Ring (Depth 15) Instead of Two-Way RPC",
        group="short",
        slug="ring_buffer_sync",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["OneWayRingBufferHardSync"],
        summary=(
            "Fast cross-core handshake uses ffts_cross_core_sync(pipe, mode + (flag_id << 8)) "
            "with mode 0 = barrier, mode 1 = all-AIV rendezvous, mode 2 = one-way notify, and "
            "wait_flag_dev(flag_id). A flow-control ring of depth CV_SYNC_FLOW_DEPTH=15 bounds "
            "in-flight events: AIC QK does `ffts_cross_core_sync(PIPE_FIX, 0x21 + (flag<<8))` "
            "and `if (++sync_cnt >= 15) { wait_flag_dev(flag_sync); sync_cnt -= 15; }`; AIV waits "
            "QK_READY, softmaxes, then mode-2 notifies SOFTMAX_READY with the same 15 gate and a "
            "drain loop `for (sync=pv_sync_cnt; sync<task_cnt; sync++)` before task end. "
            "Mode-1 rendezvous is only used once at task end; steady state is one-way notify."
        ),
        tl_snip=(
            "sync_cnt += 1\nif sync_cnt >= 15: wait_flag(flag_sync); sync_cnt -= 15\n"
            "ffts_cross_core_sync(PIPE_MTE3, 0x21 + (flag_id << 8))"
        ),
        tr_snip="sync_solver=True; rely on compiler auto cross-core sync + multibuffer flags",
        ir_snip="hivm graph sync solver with ring depth 15; flag_id << 8 encoding",
        shape_predicates=["seq_len <= 2048"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3"],
        evidence_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
    ),
    dict(
        atom_id="KIR-HIST-SHORT-03-PINGPONG_HEAD_STACK",
        title="Short-Sequence Ping-Pong Head Stacking: 4-Head AIV Step (2 When Long Row), K/V L1 Ping-Pong",
        group="short",
        slug="pingpong_head_stack",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["CrossPipelineOverlap", "WVStackedPipeline"],
        summary=(
            "Short path AIV splits heads across two vector sub-blocks with ping/pong buffers: "
            "step=4 heads (sub-block 0 handles cur_head, cur_head+1 on ping; +2/+3 on pong) "
            "with EVENT_ID0/1 (MTE3<->MTE2, MTE2->V) and EVENT_ID2/3 for mask; step drops to 2 "
            "when round_kv_seqlen_max > 9*1024 (no ping-pong). UB layout starts with a 256B "
            "zero buffer then ls/lp (f32), mask (f16), tmp (512 f32), each 256B-aligned. AIC "
            "loops K/V in steps of 2 (`loop_inner += 2`, `min(N_LOOP, loop_inner+2)`) selecting "
            "l1k_buf0/1 and L0A/L0B/L0C half-buffers by idx = loop_inner % 2. AIC runs "
            "AIC_process_qk then AIC_process_pv per call overlapped with AIV via the flag ring; "
            "head ping-pong is the concrete realization of the stacked-pipeline idea."
        ),
        tl_snip=(
            "for h in T.serial(0, num_heads, 4):\n"
            "    sub0: softmax heads h, h+1; sub1: softmax heads h+2, h+3  # ping/pong UB pair"
        ),
        tr_snip="num_stages=2 + per-block independent rows allow compiler ping-pong buffers",
        ir_snip="hivm pingpong buffer pairs + event ids 0..3 for cross-pipe sync",
        shape_predicates=["seq_len <= 2048"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-SHORT-04-STRIDED_ND2NZ_HEAD_SLICE",
        title="Short-Sequence DMA: Single 2D ND->NZ Descriptor With Head Stride for BSH Slicing",
        group="short",
        slug="strided_nd2nz_head_slice",
        target_ops=["FlashAttention", "Transpose", "FlashAttentionScoreGradEnhance"],
        transforms=["3DBatchedND2NZTransfer"],
        summary=(
            "Short-seq shapes produce many small tiles; a single 2D ND->NZ transfer with head "
            "stride (srcDv_gm = MAT_K * kv_heads for K, MAT_N * kv_heads for V) extracts one "
            "head slice from a BSH-style tensor without per-element loops. Note: the shipped "
            "TurboAttention snapshot uses ndNum=1 everywhere; a 3D batch ND->NZ descriptor is a "
            "design target to validate per platform, not a currently-implemented call. Tile "
            "sizes: MAT_M=ROUND_UP_16B(SEQ_M), MAT_K=ROUND_UP_16B(qk_head_size), "
            "MAT_N=ROUND_UP_16B(block_size=128), N_LOOP=round_kv_seqlen/MAT_N, K_LOOP=/MAT_K "
            "with last_n_side = kv_seqlen % MAT_N."
        ),
        tl_snip=(
            "T.copy(GM[b, :, kv_head*D:(kv_head+1)*D], l1_k)  # 2D strided ND->NZ single burst"
        ),
        tr_snip="block_ptr strides (stride_z, stride_h, stride_tok, stride_d); load K/V head slice once",
        ir_snip="hivm ND->NZ 2D/3D strided DMA descriptor (design target)",
        shape_predicates=["seq_len <= 2048", "layout == BSH or BNSD"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-SHORT-05-FINE_GRAIN_CV_SYNC",
        title="Short-Sequence Full-Row Softmax Guard: KV Row Must Fit UB (~9K In-Flight With Ping-Pong)",
        group="short",
        slug="fine_grain_cv_sync",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["FineGrainedCVSyncControl"],
        summary=(
            "The short-path AIV computes the full KV row in one pass with no online-softmax "
            "accumulator; row length is bounded by UB: kv_seqlen_max_with_pingpong = 9*1024 "
            "(short) / 8*1024 (long, ping-pong disabled above it; step drops from 4 to 2 when "
            "round_kv_seqlen_max > 9*1024). Softmax stages: load S fp16->f32, optional mask "
            "add (fp16 mask -10000), multiply by scale, vcmax with masked tail, broadcast via "
            "vbrcb, vsub, vexp, vcadd, broadcast, vdiv, cast back (vconv_f322bf16r), store. "
            "Keep sync minimal (one flag per segment; independent cube/vector tile schedules)."
        ),
        tl_snip="if kv_seqlen <= 9*1024: full_row_softmax()  # else online tiled softmax",
        tr_snip="if kv_len <= MAX_FULL_ROW: single-pass row softmax else online softmax loop",
        ir_snip="UB capacity guard on full-row score buffer; ping-pong flag budget",
        kind="guard",
        shape_predicates=["seq_len <= 10240"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        falsifications=[
            "Above ~9K KV tokens the full-row score/prob pair no longer fits 192KB UB with "
            "ping-pong; switch to tiled online softmax or the long-sequence slice path."
        ],
        platforms=["a2", "a3"],
    ),
)


_LONG_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-LONG-01-SLICE_SPLIT_CONTIGUOUS",
        title="Long-Sequence Attention: Split KV Seqlen Into Contiguous Per-Core Slices (Block-Granular)",
        group="long",
        slug="slice_split_contiguous",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["KVSlenCoreSliceSplit"],
        summary=(
            "Each of CORE_NUM=20 cores takes a contiguous KV seqlen slice: QK splits at "
            "MAT_N granularity (head = (round_kv_seqlen/MAT_N)/core_num; tail = remainder; "
            "cores < tail get head+1 blocks; last core adjusts s_slice by kv_seqlen % MAT_N), "
            "PV splits at MAT_K granularity, AIV at block_size granularity. S slice layout is "
            "[core][head][M x s_slice] with dstStride = round_s_slice; workspace offsets computed "
            "in scalar prologue from block_idx."
        ),
        tl_snip="schedule = split_kv_slices(kv_seqlen, core_num, align=BLOCK_N)",
        tr_snip=(
            "if SPLIT_KV: slice_len = ceil_div(N_CTX, NUM_SPLIT); kv_lo = split_id*slice_len\n"
            "for start_n in range(kv_lo, min(kv_lo+slice_len, N_CTX), BLOCK_N): ..."
        ),
        ir_snip="scalar slice-partition prologue + per-slice workspace offset attrs",
        shape_predicates=["seq_len >= 4096"],
        gain_range=(8.0, 25.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-LONG-02-EXACT_SEGMENTED_SOFTMAX_MERGE",
        title="Long-Sequence In-Kernel Merge: Exact Segmented-Softmax Weighted Sum of Partial O, m, l",
        group="long",
        slug="exact_segmented_softmax_merge",
        target_ops=["FlashAttention", "Softmax", "FlashAttentionScoreGradEnhance"],
        transforms=["ExactSegmentedSoftmaxMerge"],
        summary=(
            "Each slice core softmaxes only its KV slice, writes partial max m_i and partial sum "
            "l_i (one 32B block each at per-core offsets) and its already-normalized partial "
            "O_i = P_i V_i. AIV update_o merges in-kernel: load m_i/l_i per core (32B bursts, "
            "compacted from 8-float stride slots), m = max_i m_i, w_i = l_i*exp(m_i - m) / "
            "sum_j(l_j*exp(m_j - m)), O = sum_i w_i*O_i (strided 2D load nBurst=core_num with "
            "srcGap=(num_heads-1)*head_dim/16), cast to fp16/bf16, store to o_gm. This is the "
            "exact segmented-softmax identity, NOT iterative online-softmax - no cross-slice "
            "dependency during the slice pass."
        ),
        tl_snip=(
            "m = reduce_max(m_parts); w = l_parts * exp(m_parts - m); w = w / reduce_sum(w)\n"
            "o = sum_i(w[i] * o_partial[i])  # in-kernel merge, exact"
        ),
        tr_snip=(
            "partial m_i/l_i per split core; final kernel: m=max(m_i); w=l_i*exp(m_i-m)/sum; "
            "o = sum(w_i * partial_wi)"
        ),
        ir_snip="vector reduce max/sum over core_num stats + weighted accumulate across partial O",
        shape_predicates=["seq_len >= 4096", "kv_split > 1"],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-LONG-03-WORKSPACE_BATCH_CHUNK",
        title="Long-Sequence Workspace & Batch Chunking: ws_item_num = min(batch, 2) Double-Buffer",
        group="long",
        slug="workspace_batch_chunk",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["WorkspaceBatchChunkDoubleBuffer"],
        summary=(
            "Host sizes workspace as ws_len = ws_item_num * ws_len_item with "
            "ws_item_num = min(batch, WORKSPACE_NUM_MAX=2) for the long build (1 for the short "
            "build); ws_len_sp = q_num_heads*kv_seqlen*2, ws_len_o = CORE_NUM*q_num_heads*head_dim*2, "
            "ws_len_m = ws_len_l = batch*q_num_heads*CORE_NUM*32. AIC wrapper loops "
            "batch_outer += ws_item_num, running QK for the chunk then PV for the chunk, ping-pong "
            "indexed by batch % ws_item_num. init_gm_ml zeroes m/l with a mode-0 barrier "
            "(0x1 + (flag<<8); wait_flag_dev) before use."
        ),
        tl_snip="ws_item_num = min(batch, 2); for batch_outer in range(0, batch, ws_item_num): ...",
        tr_snip="double-buffer workspace for partial scores across batch chunks; zero m/l buffers",
        ir_snip="workspace alloc attrs + mode-0 init barrier",
        shape_predicates=["seq_len >= 4096"],
        gain_range=(5.0, 18.0),
        platforms=["a2", "a3"],
    ),
)

# Attach the long group name to its atoms (group="long" used above only via slug prefix)
for _spec in _LONG_SPECS:  # noqa: E305
    _spec["group"] = "long"


# ---------------------------------------------------------------------------
# 9. Hardware sync & numeric guards
# ---------------------------------------------------------------------------
_SYNC_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-SYNC-01-FFTS_FLAG_COUNTER_GUARD",
        title="FFTS Cross-Core Sync Guard: `flag_id` in [0,15), Counter Max 15 Before Pipeline Hang",
        group="sync",
        slug="ffts_flag_counter_guard",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["CapFFTSFlagCounterModulo16"],
        summary=(
            "ffts_cross_core_sync(PIPE_FIX, 33 + 256*((loop_inner/FFTS_SYNC_FREQ) % 64)) paired "
            "with wait_flag_dev((loop_inner/FFTS_SYNC_FREQ) % 64): the event flag id slots are "
            "limited to [0,15) and the per-flag counter saturates at 15 outstanding sync events - "
            "exceeding it wraps or hangs the pipeline (hard to debug, silent stall). Bound "
            "sync frequency with modulo 16 (or ping/pong flag pairs with 64+ offset), pace with "
            "the 15-deep ring gate (++sync_cnt >= 15 -> wait_flag_dev then -=15), and always "
            "stress-test loops longer than 16 sync periods."
        ),
        tl_snip="flag_id = (loop_inner // SYNC_FREQ) % 16; wait_flag(flag_id)  # keep id < 16",
        tr_snip="rely on sync_solver=True auto sync placement; avoid manual flag ids >= 16",
        ir_snip="hivm event id limit attr; flag_id < 16 and outstanding <= 15",
        kind="guard",
        shape_predicates=["seq_len >= 4096"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        falsifications=[
            "flag_id >= 16 or >15 outstanding events: silent wraparound or hang; gate with a "
            "long-loop (>16 sync periods) stress probe."
        ],
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-SYNC-02-CROSS_CORE_SYNC_COST",
        title="Cross-Core Sync Cost Budget: ~0.5-2us per Sync on 910B; Size Tiles to Amortize",
        group="sync",
        slug="cross_core_sync_cost",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["SyncCostAwareTileSizing"],
        summary=(
            "Each cube<->vector / AIC<->AIV sync on 910B costs ~0.5-2us; tile time must exceed "
            "sync cost to hide it. Size tiles/sync frequency so per-segment compute >> sync "
            "(TSA N-block segments amortize; decode minimizes split count). Include a sync_time "
            "term in the tile objective; measure with pipeline simulator graphs and msprof pipe "
            "ratios; use mssanitizer for race checking before chasing micro-tiles."
        ),
        tl_snip="min_tile_time_us = 4.0 * sync_cost_us  # choose tile sizes above this floor",
        tr_snip="BLOCK_N chosen so tl.dot/softmax tile time >> cross-core sync; multibuffer stages hide loads",
        ir_snip="sync solver objective + multi-buffer depth tuned against sync cost",
        shape_predicates=["seq_len >= 1024"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-SYNC-03-ASYNC_RACE_GUARD",
        title="Mixed Pipeline Async Guard: Validate With mssanitizer + Pipeline Simulator Before NPU Runs",
        group="sync",
        slug="async_race_guard",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["SanitizerAndSimulatorPipelineValidation"],
        summary=(
            "Hand-scheduled mixed cube/vector double-buffered kernels can corrupt buffers without "
            "deadlocking. Before NPU runs: inspect pipeline simulator graphs (ttK/simulator), "
            "verify every set_flag pairs with exactly one wait_flag on the same flag_id and "
            "pipe, run mssanitizer race/memory checks, and start from deterministic single-op "
            "A/B shapes. In Triton-Ascend, enable sync_solver and test with and without "
            "multibuffer on a small shape."
        ),
        tl_snip="assert each set_flag(pipe,id) matched by wait_flag(pipe,id) in generated CCE",
        tr_snip="run mssanitizer; verify 20x repeated invocation determinism",
        ir_snip="hivm graph sync solver verification + sanitizer pass",
        kind="guard",
        shape_predicates=["any"],
        falsifications=[
            "Micro-tile double-buffer kernels that pass one invocation can race on dirty "
            "workspace reuse; require 20x repeated determinism probe."
        ],
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-SYNC-04-NUMERIC_GUARD_ATTN",
        title="Attention Numerics Guard: FP32 LSE/Accumulators, Finite Mask (-1e4), propagate_nan",
        group="sync",
        slug="numeric_guard_attn",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax"],
        transforms=["AttentionNumericStabilityGuard"],
        summary=(
            "Accumulate QK/PV in fp32, keep LSE rowmax/rowsum fp32, and use finite mask fill "
            "-1e4 with propagate_nan=True / tl.PropagateNan.ALL so masked rows do not turn into "
            "NaN through matmul or exp. Cast p to low precision only after ratio/sum; never put "
            "fp16/bf16 in running max/sum accumulators. For causal block-pointer loops, mask "
            "blocks outside the diagonal with the finite fill value rather than reading "
            "out-of-range tiles that produce Inf/NaN."
        ),
        tl_snip=(
            "qk = T.where(mask, qk, -1e4); m = T.reduce_max(qk.to('float32')); "
            "p = T.exp(qk_f32 - m); l = T.reduce_sum(p)"
        ),
        tr_snip=(
            "qk = tl.where(mask, -1e4, qk); m_ij = tl.maximum(m_i, tl.max(qk, 1))\n"
            "p = tl.math.exp(qk - m_ij[:, None]); l_ij = tl.sum(p, 1)"
        ),
        ir_snip="extf before reduce/max (AP02); mask -1e4 constant; propagate-nan semantic",
        kind="guard",
        shape_predicates=["any"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        falsifications=[
            "Masking with raw -inf before exp or fp16 accumulation causes NaN / MARE collapse "
            "on fully masked or extreme-magnitude rows; verify with -1e4 and propagate_nan."
        ],
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-SYNC-05-ATTN_ALIGNMENT_CONTRACT",
        title="Attention Shape Contract Guard: N_CTX % BLOCK == 0, HEAD_DIM % 16 == 0, HEAD_DIM <= 256",
        group="sync",
        slug="attn_alignment_contract",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["AttentionShapeDivisibilityGuard"],
        summary=(
            "FP8 attention kernels assert HEAD_DIM in {16,32,64,128,256}; backward host asserts "
            "o dtype fp16/fp32, do contiguous, q/k/v/o/do identical strides, N_CTX % PRE_BLOCK "
            "(64) == 0; tests skip cases unless N_CTX % BM == 0, N_CTX % BN == 0 and "
            "HEAD_DIM % 16 == 0. FP8 block_quantize requires S % per_block_size == 0 for its "
            "view reshape. Add explicit host guards or tail-tile masking instead of silently "
            "reading OOB tiles."
        ),
        tl_snip=(
            "assert head_dim % 16 == 0 and n_ctx % BLOCK_M == 0 and n_ctx % BLOCK_N == 0\n"
            "assert block_m % PER_BLOCK_SIZE_Q == 0"
        ),
        tr_snip=(
            "assert N_CTX % BLOCK_M == 0 and N_CTX % BLOCK_N == 0 and HEAD_DIM % 16 == 0\n"
            "assert HEAD_DIM in (16, 32, 64, 128, 256)"
        ),
        ir_snip="shape divisibility preconditions on kernel entry",
        kind="guard",
        shape_predicates=["any"],
        falsifications=[
            "Non-divisible shapes silently produce OOB tile loads or reshape errors; host "
            "guard or mask tails explicitly."
        ],
        platforms=["a2", "a3", "950"],
    ),
)


# ---------------------------------------------------------------------------
# 10. Low-bit FP8 FlashAttention targeting Q2TritonKernel / AscendNPU-IR
# ---------------------------------------------------------------------------
_FP8_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-FP8-01-BLOCK_DEQUANT_SCALES",
        title="FP8 FlashAttention: Per-128-Token Block Quantization + Scale Applied After Dot",
        group="fp8",
        slug="block_dequant_scales",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax", "DynamicQuant"],
        transforms=["PerBlockFP8DequantScaleKernel", "HoistScaleQLoopInvariant"],
        summary=(
            "FP8 flash attention quantizes per token block of 128: reshape (B,H,S//128,128,D), "
            "max abs per block, scale = FP8_MAX / max_val.clamp(min=1e-12) (FP8_MAX 448 for "
            "e4m3fn, 57344 for e5m2), dequant d_scale = 1/scale stored shape (B,H,G,1). Kernel "
            "loads scale_q once per M block (hoisted out of the N loop) and scale_k/scale_v per "
            "N block via block pointers; after `qk = tl.dot(q, trans_k)` apply "
            "`qk = qk * scale_q_value; qk = qk * scale_k_value` then `* sm_scale`, and after "
            "PV dot apply `pv = pv * scale_v_value`. Keep dequant in fp32 before softmax."
        ),
        tl_snip=(
            "qk = T.gemm_v0(q_l1, k_l1, transpose_B=True) * dq_scale * dk_scale * sm_scale\n"
            "pv = T.gemm_v0(p_l1, v_l1) * dv_scale"
        ),
        tr_snip=(
            "qk = tl.dot(q, trans_k); qk = qk * scale_q_value; qk = qk * scale_k_value\n"
            "qk = qk * qk_scale; pv = tl.dot(p_cast, v); pv = pv * scale_v_value"
        ),
        ir_snip="hfusion mul scale broadcast after hivm.hir.mmadL1 (fp32) then softmax",
        shape_predicates=["seq_len >= 1024", "dtype in {fp8_e4m3fn, fp8_e5m2}"],
        cm_predicates=["aic_mac_ratio < 0.70 || mte2_ratio > 0.45"],
        gain_range=(10.0, 40.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-02-P_FP8_PV_FP32_ROWSUM",
        title="FP8 FlashAttention: Cast P to FP8 Before PV Dot, Keep Softmax RowSum From FP32 P",
        group="fp8",
        slug="p_fp8_pv_fp32_rowsum",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax"],
        transforms=["FP8PVWithFP32SoftmaxSum"],
        summary=(
            "In the FP8 kernel, `p` is computed fp32 via `tl.math.exp(qk)` then cast to the "
            "quantized element type for the second matmul (`p_cast = p.to(q.type)`), making P*V "
            "an FP8 cube op. Row sum and online rescale stay fp32: "
            "`l_ij = tl.sum(p, 1)` (pre-cast fp32 values), `alpha = exp(m_i - m_ij)`, "
            "`l_i = l_i*alpha + l_ij`, `acc = acc*alpha[:, None] + pv`. Reference softmax "
            "tsoftmax also sums unquantized p before casting. Do not cast p before summing."
        ),
        tl_snip="p = exp(s32); l = reduce_sum(p); p_l1 = cast(p, 'float8_e4m3fn'); T.gemm_v0(p_l1, v_l1)",
        tr_snip=(
            "p = tl.math.exp(qk); l_ij = tl.sum(p, 1); p_cast = p.to(q.type)\n"
            "pv = tl.dot(p_cast, v); alpha = tl.exp(m_i - m_ij)"
        ),
        ir_snip="fp32 exp/softmax then truncf to fp8 operand for mmadL1",
        shape_predicates=["dtype in {fp8_e4m3fn, fp8_e5m2}"],
        cm_predicates=["aiv_vec_ratio > 0.30 || aic_mac_ratio < 0.60"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-03-FWD_STAGE_SPLIT_CAUSAL",
        title="FP8 Forward STAGE 1/2/3 Split: Unmasked, Diagonal-Masked, Causal Variable-Bounds + Sparse Start Balance",
        group="fp8",
        slug="fwd_stage_split_causal",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore"],
        transforms=["AttentionStageSplit", "CausalSparseStartBalance"],
        summary=(
            "Forward splits the inner KV loop into STAGE 1 (unmasked full blocks lo=0..start_m*BM; "
            "non-causal skips start_m=0) and STAGE 2 on-band diagonal blocks with the atten_mask "
            "block pointer (masked value -1e4). Causal uses a load-balanced per-core "
            "sparse_start_idx computed from per-row valid block counts via binary search "
            "partition_sparse_data; non-causal strides block indices by AICORE_NUM. Block "
            "schedule: flat pid*NUM_BLOCKS_PER_CORE, NUM_BLOCKS_hz = NUM_BLOCKS // "
            "NUM_BLOCKS_M; block pointers order=(1,0) on (N_CTX, HEAD_DIM)."
        ),
        tl_snip=(
            "for stage in (1, 2): bounds = stage_bounds(stage, start_m)\n"
            "# causal: loop bounds from per-core sparse_start_idx partition"
        ),
        tr_snip=(
            "lo, hi = (0, start_m*BLOCK_M) if stage == 1 else (start_m*BLOCK_M, (start_m+1)*BLOCK_M)\n"
            "for start_n in range(lo, hi, BLOCK_N): ...  # causal start/step from sparse_start_idx"
        ),
        ir_snip="scf.for with stage-dependent affine bounds + scalar sparse_start_idx prologue",
        shape_predicates=["causal == true or false", "seq_len >= 1024"],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-04-LAUNCH_HINT_MULTIBUFFER",
        title="Triton-Ascend Launch Config: multibuffer + num_stages=2 + auto_sub_block + sync_solver",
        group="fp8",
        slug="launch_hint_multibuffer",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["TritonAscendAutoMultibufferLaunch"],
        summary=(
            "FP8 attention kernels launch with: num_stages=2, multibuffer=True, "
            "enable_auto_bind_sub_block=True, sync_solver=True, set_workspace_multibuffer=2; "
            "forward adds limit_auto_multi_buffer_of_local_buffer='no-limit' while backward uses "
            "'no-l0c' because L0C accumulators (dk/dv) cannot be multi-buffered. Scripts set "
            "TRITON_ALL_BLOCKS_PARALLEL=1 for static block-to-core mapping. The compiler then "
            "software-pipelines GM->L1->L0->cube and auto-inserts cross-core sync. Tune "
            "num_stages only within on-chip budget (910B L1 512KB / UB 192KB)."
        ),
        tl_snip="T.Pipelined(num_stages=2) with double-buffered L1/L0 tiles; no manual flag ids",
        tr_snip=(
            "@triton.jit(... launch kwargs) kernel:\n"
            "num_stages=2, multibuffer=True, enable_auto_bind_sub_block=True, sync_solver=True,\n"
            "set_workspace_multibuffer=2, limit_auto_multi_buffer_of_local_buffer='no-l0c' (bwd)"
        ),
        ir_snip="bishengir-compile: enable auto multi-buffer + graph sync solver; L0C buffer marked non-multi-buffer",
        tl_flags=["TL-only", "T.Pipelined(num_stages=2)"],
        tr_flags=[
            "num_stages=2",
            "multibuffer=True",
            "enable_auto_bind_sub_block=True",
            "sync_solver=True",
            "set_workspace_multibuffer=2",
        ],
        ir_flags=[
            "--enable-auto-multi-buffer=true",
            "--enable-hivm-graph-sync-solver=true",
        ],
        shape_predicates=["seq_len >= 1024"],
        falsifications=[
            "Do not multi-buffer L0C accumulators (backward dk/dv) or exceed L1/UB capacity with "
            "num_stages>2 on 910B; verify compile + deterministic 20x output."
        ],
        gain_range=(10.0, 40.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-05-BWD_DS_QUANT_SCALE",
        title="FP8 Backward: Quantize dS With Scalar ds_scale, Rescale dQ/dK by Dequant-Scale Ratio",
        group="fp8",
        slug="bwd_ds_quant_scale",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["ScalarQuantizedDSBackward", "CompileHintFastTF32Mul"],
        summary=(
            "Backward computes dS fp32 = p*(dP - delta)*sm_scale, then scalar-quantizes it: "
            "`ds_fp8 = (ds * ds_scale_scalar).to(fp8)`. dq = dot(ds_fp8, K) * "
            "(d_scale_k_scalar / ds_scale_scalar); dk = dot(trans(ds_fp8), Q) * "
            "(d_scale_q_scalar / ds_scale_scalar) restores fp32 units. Call "
            "`tl.extra.cann.extension.compile_hint(dq, 'enable_fast_tf32_mul')` around the "
            "rescale multiply. Default ds_scale ~3.5 (gen() sets tensor([3.5])). Guard: choose "
            "ds_scale so dS*ds_scale stays inside FP8 range (no saturation at 448/57344); a "
            "wrong or swapped ratio is a common silent accuracy bug."
        ),
        tl_snip="ds_q = cast(ds * ds_scale, 'float8_e4m3fn'); dq = gemm(ds_q, k) * (dk_scale/ds_scale)",
        tr_snip=(
            "ds = ds * ds_scale_scalar; ds = ds.to(Q.dtype.element_ty)\n"
            "dq = tl.dot(ds, k) * (d_scale_k_scalar / ds_scale_scalar)\n"
            "tl.extra.cann.extension.compile_hint(dq, 'enable_fast_tf32_mul')"
        ),
        ir_snip="hfusion scale-mul + truncf to fp8 then mmadL1; fast tf32 mul hint attr",
        shape_predicates=["backward == true", "dtype in {fp8_e4m3fn, fp8_e5m2}"],
        gain_range=(10.0, 35.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-06-BWD_ATOMIC_DQ_REG_DK_DV",
        title="FP8 Backward: Persistent N-Outer/M-Inner, Register dK+dV Accum, Atomic-Add dQ",
        group="fp8",
        slug="bwd_atomic_dq_reg_dk_dv",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention"],
        transforms=["BackwardAtomicAddDQ", "KVRegisterAccumulation"],
        summary=(
            "Main backward kernel iterates tasks `for task in range(pid_core, NUM_TASKS, "
            "NUM_CORES)` with NUM_TASKS=(Z*H)*(N_CTX//BLOCK_N1): per task loads K,V tiles once "
            "(dequant scale_k via start_n // BLOCK_SIZE_KV), runs inner M loop accumulating "
            "dv += dot(trans(p_fp16), do) and dk in registers/L0C across M, and dq per (M,N) is "
            "`tl.atomic_add(dq_ptrs, dq)` into an fp32 DQ buffer (host casts to fp16). dk/dv "
            "are stored fp32 then host casts to fp16. Reduce dS with ratio scalars before dots; "
            "s = tl.dot(q, trans_k) then dequant scales."
        ),
        tl_snip="outer N block loads K/V once; inner M loop: dv/dk accumulate on chip; dq atomic add",
        tr_snip=(
            "for task in range(pid_core, NUM_TASKS, NUM_CORES):\n"
            "    dk_out = tl.dot(tl.trans(ds), q) * (d_scale_q_scalar / ds_scale_scalar)\n"
            "    dk += dk_out; tl.atomic_add(dq_ptrs, dq)"
        ),
        ir_snip="hivm mmad iter_args for dK/dV + atomic-add store for dQ fp32 buffer",
        shape_predicates=["backward == true", "seq_len >= 1024"],
        gain_range=(15.0, 50.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-07-V_DEQUANT_PREPASS",
        title="FP8 Backward: Pre-Dequantize V Once on Host (Reshape-Mul-Reshape) Before Kernel",
        group="fp8",
        slug="v_dequant_prepass",
        target_ops=["FlashAttentionScoreGradEnhance", "FlashAttention", "DequantSwigluQuant"],
        transforms=["PrepassTensorDequant"],
        summary=(
            "The backward inner M loop reuses V across all M blocks; dequantizing V per inner "
            "iteration wastes vector ops. Host performs a one-shot block dequant: reshape "
            "(B,H,S//blk,blk,D) * d_scale, flatten (blk,D), multiply, reshape back to "
            "do.dtype before launch; the kernel loads already-dequantized V and tiles it once "
            "per N block. Trade-off: extra GM pass vs repeated in-loop dequant; wins when "
            "M_blocks > 1 and V fits L2/HBM streaming budget. Forward instead applies d_scale_v "
            "after PV dot (no dequant pass)."
        ),
        tl_snip="v = reshape(dq_v * d_scale_v, shape)  # host pre-pass once before kernel",
        tr_snip=(
            "v = (v_fp8.view(B,H,S//blk,blk,D) * d_scale_v).view(B,H,S,D).to(do.dtype)\n"
            "# launch backward with pre-dequantized v"
        ),
        ir_snip="host/launch pre-pass hfusion block dequant (or in-kernel scale attr when supported)",
        shape_predicates=["backward == true", "M_blocks > 1"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-08-PERSISTENT_GRID_STRIDE",
        title="Triton-Ascend Persistent Grid: Stride Task Loop Over Fixed Physical Core Count",
        group="fp8",
        slug="persistent_grid_stride",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["PersistentTaskLoopStride"],
        summary=(
            "FP8 kernels use a persistent loop (for task in range(pid, NUM_TASKS, NUM_CORES) / "
            "pid_core) matching physical cores (32 cube / 64 vector) instead of launching one "
            "program per block, avoiding launch/scheduler overhead; combined with "
            "TRITON_ALL_BLOCKS_PARALLEL=1 for static block-to-core mapping. Select core count "
            "from device properties (npu_utils.get_num_cores reads num_aicore / num_vectorcore). "
            "Avoid grid oversubscription for mixed cube+vector kernels; for causal shapes "
            "prefer contiguous balanced ranges over pure stride."
        ),
        tl_snip="T.Persistent([num_tasks], num_cores, pid)  # matches 32 cube / 64 vector cores",
        tr_snip="grid = (num_cores,) ; for task in range(pid, NUM_TASKS, NUM_CORES): ...",
        ir_snip="--block-dim=num_cores with persistent core loop attr",
        shape_predicates=["seq_len >= 1024"],
        micro_bottlenecks=["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-09-GOLDEN_TOLERANCE",
        title="FP8 FlashAttention Verification Gate: Forward max|diff|<0.1, Backward assert_close 1e-2",
        group="fp8",
        slug="golden_tolerance",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["FP8ToleranceGate"],
        summary=(
            "FP8 forward is validated against an fp32-dequant reference (block_dequant with "
            "per-block scales + tsoftmax where PV gets p cast to fp8 but sum uses fp32 p; "
            "chunked_matmul_with_quant over 128 token blocks): max abs diff < 0.1. Backward is "
            "validated against golden .pt tensors per (HEAD_DIM, dtype) or the "
            "fag_fp8_reference (delta=sum(O*dO), v dequant pre-pass, ds quantized "
            "`(ds*ds_scale).to(fp8).to(fp32)`): torch.testing.assert_close(atol=1e-2, "
            "rtol=1e-2, equal_nan=True). Run both e4m3fn and e5m2, causal and non-causal."
        ),
        tl_snip="assert max_abs(tri_out - ref_out) < 0.1  # forward tolerance",
        tr_snip=(
            "torch.testing.assert_close(dv, dv_ref, atol=1e-2, rtol=1e-2, equal_nan=True)\n"
            "torch.testing.assert_close(dq, dq_ref, ...); assert_close(dk, dk_ref, ...)"
        ),
        ir_snip="numeric validation gate before any KIR posterior update (E5 evidence)",
        kind="guard",
        shape_predicates=["dtype in {fp8_e4m3fn, fp8_e5m2}"],
        falsifications=[
            "A kernel that only passes forward diff < 0.1 may still fail backward 1e-2 "
            "assert_close; gate both directions before accepting an FP8 change."
        ],
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-10-OUTPUT_LSE_CONTRACT",
        title="FP8 Forward Output Contract: Store LSE M = m_i + log(l_i) fp32, Normalize O = acc / l_i",
        group="fp8",
        slug="output_lse_contract",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["StoreLSEForwardEpilogue"],
        summary=(
            "Forward epilogue: `m_i += tl.math.log(l_i); acc = acc / l_i[:, None]; "
            "tl.store(m_ptrs, m_i); tl.store(O_block_ptr, acc.to(Out.type.element_ty))`. M is "
            "fp32 shape (B,H,N_CTX); host saves q,k,v,o,M for backward. Backward consumes M as "
            "lse: `m = tl.load(M + offs_m).to(f32); p = tl.math.exp(s_quant*sm_scale - "
            "m[:, None])`. Q/K/V/O block pointers shape (N_CTX, HEAD_DIM) order=(1,0); scales "
            "shape (N_CTX//PER_BLOCK_SIZE, 1) with block (BLOCK_M//PER_BLOCK_SIZE, 1)."
        ),
        tl_snip="lse = m_i + T.log(l_i); O_store = acc / l_i[:, None]; T.store(M, lse); T.store(O, O_store)",
        tr_snip=(
            "m_i += tl.math.log(l_i); acc = acc / l_i[:, None]\n"
            "tl.store(m_ptrs, m_i); tl.store(O_block_ptr, acc.to(Out.type.element_ty))"
        ),
        ir_snip="fp32 epilogue log/div + extra fp32 lse GM output",
        shape_predicates=["seq_len >= 1024"],
        gain_range=(3.0, 10.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-11-SCALE_BLOCK_PTR_SHAPE",
        title="FP8 Scale Loading Contract: Block Pointers (N_CTX//PER_BLOCK_SIZE, 1), Advance Per N Block",
        group="fp8",
        slug="scale_block_ptr_shape",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "DynamicQuant"],
        transforms=["PerBlockScalePointerAdvance"],
        summary=(
            "Per-128 block dequant scales are stored (B,H,S//128,1). Kernel builds SCALE_Q/K/V "
            "block pointers with shape (N_CTX//PER_BLOCK_SIZE, 1) and block_shape "
            "(BLOCK_M//PER_BLOCK_SIZE, 1); scale_q is loaded once before the M loop and "
            "scale_k/scale_v advance per N block inside the inner loop. Backward reads "
            "`d_scale_k_scalar = tl.load(D_SCALE_K + start_n // BLOCK_SIZE_KV)` per N block. "
            "Guard: if BLOCK_M/BLOCK_N spans multiple 128-blocks the tile must apply the "
            "multiple scales per sub-block, so require BM/BN multiple of PER_BLOCK_SIZE."
        ),
        tl_snip="dq_scale = T.load(SCALE_Q + m_block)  # hoisted; dk_scale per n_block",
        tr_snip=(
            "scale_q_block_ptr = tl.make_block_ptr(SCALE_Q, shape=(N_CTX//PER_BLOCK_SIZE_Q, 1),\n"
            "    block_shape=(BLOCK_M//PER_BLOCK_SIZE_Q, 1), order=(1, 0))\n"
            "scale_q_value = tl.load(scale_q_block_ptr)"
        ),
        ir_snip="scalar slice load of per-block scale with hoist/advance scheduling",
        shape_predicates=["dtype in {fp8_e4m3fn, fp8_e5m2}"],
        falsifications=[
            "Misaligned BLOCK_M/BLOCK_N vs PER_BLOCK_SIZE (128) applies wrong per-block scale; "
            "assert block shape divisibility before launch."
        ],
        gain_range=(3.0, 10.0),
        platforms=["a2", "a3"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-12-ATTN_MASK_BLOCK",
        title="FP8 Masking: Block-Pointer Mask Loaded on Diagonal Stage, Fill -1e4 Before Softmax",
        group="fp8",
        slug="attn_mask_block",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["BlockDiagonalMaskStage"],
        summary=(
            "atten_mask is an upper-triangular bool tensor (N_CTX, N_CTX) in tests. STAGE 2 "
            "loads the mask block via ATTEN_MASK block pointer and applies `tl.where(mask, -1e4, "
            "qk)` before softmax; STAGE 1 skips mask loads entirely. For causal long contexts "
            "prefer in-kernel generated mask tiles (see KIR-HIST-TSA-10) to avoid materializing "
            "the quadratic mask in GM. Guard: use finite -1e4 so exp underflows to 0 without "
            "NaN; apply mask before subtracting row max."
        ),
        tl_snip="mask = T.load(atten_mask_block); qk = T.where(mask, -1e4, qk)",
        tr_snip=(
            "mask = tl.load(atten_mask_block_ptr)\n"
            "qk = tl.where(mask, -1e4, qk)"
        ),
        ir_snip="mask block load + where-select op before exp",
        shape_predicates=["causal == true or mask != None"],
        gain_range=(4.0, 12.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-13-GQA_HEAD_FLATTEN",
        title="Attention GQA: Flatten Q-Head Axis Into M Dimension to Reuse KV Tiles (TSA + Triton)",
        group="fp8",
        slug="gqa_head_flatten",
        target_ops=["FlashAttention", "CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance"],
        transforms=["GQAHeadAxisFlatten"],
        summary=(
            "GQA with group size g shares each KV head across g query heads; flattening the Q "
            "head axis into the M/row dimension lets one K/V tile serve all g heads. TSA "
            "implements this at kernel level (SEQ_M = num_heads/kv_heads stacked in GEMM M); "
            "the Q2 reference expands K/V by repeat_interleave (num_groups = H_q // H_kv). "
            "Guard: when H_q % H_kv != 0 fall back to explicit mapping; keep d_scale_k/v per "
            "KV head (not per Q head), and in decode batch query heads per KV head for reuse."
        ),
        tl_snip="SEQ_M = num_heads // kv_heads; stack SEQ_M query heads into M dimension rows",
        tr_snip=(
            "if num_kv_heads < num_heads:\n"
            "    k = k.repeat_interleave(num_heads // num_kv_heads, dim=1)  # reference\n"
            "# kernel: map q head -> kv head = q_head // group_size"
        ),
        ir_snip="head-axis flatten on load: block_ptr stride_h scaled by group size",
        shape_predicates=["H_q > H_kv", "H_q % H_kv == 0"],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-FP8-14-FP8_RANGE_GUARD",
        title="FP8 Quantization Guard: e4m3fn Max 448 vs e5m2 57344, Clamp Min 1e-12, Scale FP32",
        group="fp8",
        slug="fp8_range_guard",
        target_ops=["DynamicQuant", "DequantSwigluQuant", "FlashAttention", "FlashAttentionScoreGradEnhance"],
        transforms=["FP8BlockScaleRangeGuard"],
        summary=(
            "block_quantize chooses FP8_MAX = 448.0 for float8_e4m3fn or 57344.0 for "
            "float8_e5m2; scale = FP8_MAX / max(|block|).clamp(min=1e-12); dequant d_scale = "
            "1/scale stored fp32. Values beyond range saturate or NaN in cast; pick e4m3fn "
            "for normalized dynamic-range-limited tensors (softmax probabilities) and e5m2 for "
            "wider-range tensors. The 1e-12 clamp avoids inf scale / NaN on zero blocks; test "
            "both dtypes with golden tensors per (HEAD_DIM, dtype) at atol/rtol 1e-2."
        ),
        tl_snip=(
            "FP8_MAX = 448.0 if dtype == 'float8_e4m3fn' else 57344.0\n"
            "scale = FP8_MAX / max_abs.clamp(min=1e-12); d_scale = 1.0 / scale"
        ),
        tr_snip=(
            "scale_val = FP8_MAX / max_val.clamp(min=1e-12)\n"
            "q = (x * scale_val).to(fp8_dtype); d_scale = 1.0 / scale_val"
        ),
        ir_snip="quant op attrs: fp8 dtype max, clamp eps, fp32 scale tensor",
        kind="guard",
        shape_predicates=["dtype in {fp8_e4m3fn, fp8_e5m2}"],
        falsifications=[
            "All-zero / tiny-magnitude blocks without the 1e-12 clamp produce inf scale and NaN "
            "after dequant; assert no inf/NaN on zero-block probe."
        ],
        platforms=["a2", "a3", "950"],
    ),
)


_NPUIR_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        atom_id="KIR-HIST-NPUIR-01-MULTIBUFFER_MODE_DEFAULTS",
        title="AscendNPU-IR Builder: Per-Level multibuffer_mode Defaults (A5 vs A2/A3) and Overflow Fallback",
        group="npuir",
        slug="multibuffer_mode_defaults",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Matmul", "Softmax"],
        transforms=["PerScopeMultiBufferPlan", "MultiBufferOverflowFallback"],
        summary=(
            "bishengir-compile exposes `--enable-auto-multi-buffer` (default true) plus "
            "`--multibuffer-mode=\"[(gm,N),(l1,N),(l0c,N),(ub,N)]\"`. When empty, platform "
            "defaults are A5/RegBase [(gm,2),(l1,2),(l0c,1),(ub,2)] and A2/A3/MemBase "
            "[(gm,4),(l1,2),(l0c,1),(ub,1)]; N=1 disables a level, N=0 is a compile error; "
            "gm>1 forces `--set-workspace-multibuffer=gm` (GM workspace depth is the source of "
            "MIX cube+vector parallelism; software pipeline stages == workspace multi-buffers). "
            "On PlanMemory overflow the compiler retries by disabling levels (A5: per-level then "
            "master switch; A3: code-motion then master switch) - pass `--enable-tuning-mode` "
            "to expose overflow instead of silent fallback, and avoid over-deep slots because "
            "memory grows linearly and small blocks get slower with N."
        ),
        tl_snip="T.Pipelined(num_stages=2)  # maps to l1=2/l0c slots; workspace depth per gm level",
        tr_snip=(
            "# launch kwargs: multibuffer=True, set_workspace_multibuffer=2|4,\n"
            "# multibuffer_mode='[(gm,2),(l1,2),(l0c,1),(ub,2)]'"
        ),
        ir_snip=(
            "bishengir-compile --enable-auto-multi-buffer=true "
            "--multibuffer-mode='[(gm,2),(l1,2),(l0c,1),(ub,2)]' --set-workspace-multibuffer=2"
        ),
        ir_flags=[
            "--enable-auto-multi-buffer=true",
            "--multibuffer-mode=[(gm,2),(l1,2),(l0c,1),(ub,2)]",
            "--set-workspace-multibuffer=2",
        ],
        shape_predicates=["seq_len >= 1024"],
        cm_predicates=["aic_mac_ratio < 0.65 || aiv_vec_ratio > 0.30"],
        falsifications=[
            "Do not raise ub/l0c slots without checking 192KB UB / L0C capacity: overflow "
            "silently disables multibuffer unless --enable-tuning-mode is set; measure with "
            "and without multibuffer as the A/B baseline."
        ],
        gain_range=(10.0, 40.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-NPUIR-02-GRAPH_SYNC_SOLVER_DEBUG",
        title="AscendNPU-IR Sync: GraphSyncSolver v2 Default, CrossCoreGSS For MIX, Debug Inject Paths",
        group="npuir",
        slug="graph_sync_solver_debug",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax", "Matmul"],
        transforms=["GraphSyncSolverSelection", "HangDebugInjectPath"],
        summary=(
            "bishengir-compile defaults `--enable-hivm-graph-sync-solver=true` (solver version "
            "v2), `--enable-hivm-cross-core-gss=true` (MIX kernels only), and "
            "`--enable-hivm-delayed-cross-core-gss=true` (RegBase/A5 after mix-kernel split); "
            "Triton launch kwarg `sync_solver=True` selects the graph solver (+ cross-core GSS "
            "on A2/A3). For hang debugging switch to the InjectSync fallback with "
            "`inject_barrier_all` (all-pipe barriers) or `inject_block_all` (block sync) - "
            "these force the inject path and disable graph optimization. Recommended hang "
            "workaround ladder from the compiler docs: inject_block_all -> inject_barrier_all "
            "-> multibuffer_mode='[(gm,1),...]' -> multibuffer=False; then bisect the offending "
            "pass (--disable-hivm-auto-inject-sync, --enable-hivm-unit-flag-sync)."
        ),
        tl_snip="sync_solver=True + multibuffer=True; fall back to explicit T.sync_all() when debugging",
        tr_snip=(
            "# kernel launch: sync_solver=True; debug: inject_barrier_all=True / inject_block_all=True\n"
            "# disable_single_buffer: multibuffer=False"
        ),
        ir_snip=(
            "bishengir-compile --enable-hivm-graph-sync-solver=true "
            "--enable-hivm-cross-core-gss=true --enable-hivm-delayed-cross-core-gss=true"
        ),
        ir_flags=[
            "--enable-hivm-graph-sync-solver=true",
            "--enable-hivm-cross-core-gss=true",
            "--enable-hivm-delayed-cross-core-gss=true",
        ],
        shape_predicates=["seq_len >= 1024"],
        micro_bottlenecks=["UB_SPILL_OR_SYNC_STALL"],
        falsifications=[
            "If a kernel hangs under graph sync, do not edit flags randomly: first reproduce "
            "with inject_block_all or multibuffer=False to localize whether the fault is sync "
            "placement or buffer aliasing."
        ],
        gain_range=(5.0, 25.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS",
        title="AscendNPU-IR Triton Extensions: compile_hint (tile_mix_cube_num, fast_tf32_mul), multibuffer, scope, sync_block",
        group="npuir",
        slug="compile_hints_and_extension_ops",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax", "Matmul"],
        transforms=["AnnotationMarkCompileHint", "ManualSyncBlockOps"],
        summary=(
            "`triton.language.extra.cann.extension` provides compiler-facing controls: "
            "`al.compile_hint(ptr, name, val=None)` emits `annotation.mark` - known hints include "
            "`'hivm.tile_mix_cube_num', 2` (attach to the second dot/PV result in a QK->PV chain "
            "so the compiler does not fall back to a single tile shape and hit L1 OOB across two "
            "matmuls; also `'hivm.tile_mix_vector_loop'`) and `'enable_fast_tf32_mul'` (fused "
            "into `hivm.hir.fixpipe` as quant_scale via InlineFixpipeFusion, cheap dequant-scale "
            "mul on dq/dpv accumulators). Also: `al.multibuffer(src, 2)` (only size 2), "
            "`al.scope(core_mode='cube'|'vector')`, `al.parallel(..., bind_sub_block=True)` for "
            "910B MIX 1:2 AIV loops (max 2 vector cores), `al.sync_block_set/wait(sender, "
            "receiver, event_id, ...)`, `al.sync_block_all(mode, event_id)` with modes "
            "all_cube|all_vector|all|all_sub_vector, `al.sub_vec_id()/sub_vec_num()`, and "
            "`al.cast(..., overflow_mode='trunc'|'saturate')`."
        ),
        tl_snip="T.annotate_layout / hints; T.gemm_v0(pv) with tile mix cube num hint",
        tr_snip=(
            "import triton.language.extra.cann.extension as al\n"
            "pv = tl.dot(p_cast, v)\n"
            "tl.extra.cann.extension.compile_hint(pv, 'hivm.tile_mix_cube_num', 2)\n"
            "tl.extra.cann.extension.compile_hint(dq, 'enable_fast_tf32_mul')"
        ),
        ir_snip=(
            "annotation.mark {hivm.tile_mix_cube_num = 2} / {enable_fast_tf32_mul} -> "
            "hivm.hir.fixpipe quant_scale fusion"
        ),
        shape_predicates=["seq_len >= 1024"],
        falsifications=[
            "Hint names are compiler-internal contracts: verify the mark survives into the "
            "expected hivm op (dump IR) before trusting a performance delta."
        ],
        gain_range=(5.0, 25.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-NPUIR-04-MIX_SUBBLOCK_AND_CV_PIPELINE",
        title="AscendNPU-IR MIX Kernel: 1:2 AIV Sub-Block Binding, tile_mix Loops, CV Pipeline Modes",
        group="npuir",
        slug="mix_subblock_and_cv_pipeline",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Matmul"],
        transforms=["AutoBindSubBlock", "CVPipelineSkewPreload"],
        summary=(
            "MIX kernels marked `hivm.part_of_mix` can bind AIV sub-blocks 1:2 via "
            "`--enable-auto-bind-sub-block` (default true; TileAndBindSubBlock), halving per-AIV "
            "row work like the hand-written 1 AIC:2 AIV forward. It falls back to 1:1 with a "
            "`limit_sub_block_id0` write-back guard when axis selection/bubble-up fails, core "
            "ratio < 2, custom ops, or batch_matmul are present; `--skip-hivm-bind-sub-block-pass` "
            "skips entirely. `--tile-mix-vector-loop` / `--tile-mix-cube-loop` (1|2|4, default 2) "
            "only take effect when GM-workspace multibuffer is on and control mixed-kernel split "
            "tiling. CV pipelining: `--set-cv-pipeline-mode` off|unroll(default)|skew|dynamic; "
            "`--enable-preload` (skew/preload mode aimed at CV fusion like FlashAttention) is "
            "false by default on A3 and true on A5; `--use-pipelinev2` is the A5 pipeline."
        ),
        tl_snip="T.Pipelined(num_stages=2)  # CV unroll/preload schedule chosen by compiler pipeline mode",
        tr_snip=(
            "launch kwargs: enable_auto_bind_sub_block=True, tile_mix_vector_loop=2, "
            "tile_mix_cube_loop=2, set_workspace_multibuffer=2"
        ),
        ir_snip=(
            "bishengir-compile --enable-auto-bind-sub-block=true --set-cv-pipeline-mode=unroll "
            "--tile-mix-vector-loop=2 --tile-mix-cube-loop=2 --enable-preload=true (A5)"
        ),
        ir_flags=[
            "--enable-auto-bind-sub-block=true",
            "--set-cv-pipeline-mode=unroll",
            "--tile-mix-vector-loop=2",
            "--tile-mix-cube-loop=2",
        ],
        shape_predicates=["seq_len >= 1024"],
        cm_predicates=["aiv_vec_ratio > 0.30 || aic_mac_ratio < 0.60"],
        falsifications=[
            "Sub-block binding can fall back to 1:1 silently on shapes that break axis "
            "selection: check generated IR for the sub-block id predicate before assuming 2x "
            "vector parallelism."
        ],
        gain_range=(8.0, 30.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-NPUIR-05-FP8_LOWERING_AND_MEMORY_PLANNING",
        title="AscendNPU-IR FP8 Legalization and PlanMemory Knobs (A2/A3 MemBase vs A5 RegBase MmadMx)",
        group="npuir",
        slug="fp8_lowering_and_memory_planning",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "DynamicQuant", "Matmul"],
        transforms=["FP8LegalizeAndScaleFusion", "PlanMemoryStrategyTuning"],
        summary=(
            "FP8 types Float8E4M3FN/E5M2 are legalized in HFusion/HIVM (LegalizeFP8, "
            "LegalizeScalarFP8 with RINT round mode); fixpipe supports FP8 store with "
            "quant_scale so scalar dequant multiplies can fuse into the output pipe. A5 "
            "RegBase exposes block-scaled MmadMx capability profiles (F8E4M3FN/F8E4M3FN, "
            "E5M2/E4M3 mixes, hfusion.matmul_mx from Triton); A2/A3 use the MemBase compile "
            "path (`--enable-hivm-compile=true`) while A5 select `--reg-based=true`. Memory "
            "planning knobs: `--plan-memory-strategy=largest-first`, "
            "`--plan-memory-ub-copy-bank-mode=off|prefer|require`, "
            "`--disable-tightly-coupled-buffer-reuse`, `--enable-hivm-auto-storage-align` "
            "(default true), `--enable-hivm-nd2nz-on-vector`, `--enable-auto-blockify-loop` "
            "(frontend adds with TRITON_ALL_BLOCKS_PARALLEL); UB alignment is 32B. Target "
            "selection: `--target=Ascend910B1..4`, `Ascend910_93xx`, A5 `Ascend950PR_*` "
            "(TLA pipeline default)."
        ),
        tl_snip="T.cast(..., 'float8_e4m3fn'); T.gemm_v0(p_fp8, v)  # dequant scale fused in epilogue",
        tr_snip=(
            "x_fp8 = ...; scale = ...\n"
            "tl.cast(x, dtype, overflow_mode='saturate')  # or 'trunc'\n"
            "tl.extra.cann.extension.compile_hint(acc, 'enable_fast_tf32_mul')"
        ),
        ir_snip=(
            "bishengir-compile --target=Ascend910B2 --enable-hivm-compile=true "
            "--plan-memory-strategy=largest-first --plan-memory-ub-copy-bank-mode=prefer"
        ),
        ir_flags=[
            "--plan-memory-strategy=largest-first",
            "--enable-hivm-auto-storage-align=true",
            "--enable-hivm-nd2nz-on-vector=true",
        ],
        shape_predicates=["dtype in {fp8_e4m3fn, fp8_e5m2}"],
        gain_range=(5.0, 25.0),
        platforms=["a2", "a3", "950"],
    ),
    dict(
        atom_id="KIR-HIST-NPUIR-06-LAUNCH_KWARG_FLAG_MAPPING",
        title="Triton-Ascend Launch Kwargs -> bishengir Flags Mapping and Deprecated Flag Replacement",
        group="npuir",
        slug="launch_kwarg_flag_mapping",
        target_ops=["FlashAttention", "FlashAttentionScoreGradEnhance", "Softmax", "Matmul"],
        transforms=["LaunchKwgargToCompilerFlagMap"],
        summary=(
            "Installed Triton-Ascend frontend maps launch kwargs to bishengir flags on the A2/A3 "
            "path: `multibuffer=False` or `num_stages=1` -> `--enable-auto-multi-buffer=false`; "
            "`enable_auto_bind_sub_block` -> `--enable-auto-bind-sub-block=`; `sync_solver=True` "
            "-> `--enable-hivm-graph-sync-solver=` and (A2/A3) `--enable-hivm-cross-core-gss=`; "
            "`set_workspace_multibuffer=n` -> `--set-workspace-multibuffer=n`; "
            "`limit_auto_multi_buffer_of_local_buffer='no-l0c'|'no-limit'` -> "
            "`--limit-auto-multi-buffer-of-local-buffer=` (deprecated in 1.4.0, replaced by "
            "`multibuffer_mode`, kept for compat). Best-practice FA kwargs: multibuffer=True, "
            "num_stages=2, set_workspace_multibuffer 2|4, tile_mix_vector_loop/tile_mix_cube_loop "
            "1|2|4 (effective only with GM workspace multibuffer). Env knobs: "
            "TRITON_NPU_COMPILER_PATH, TRITON_ENABLE_SANITIZER, TRITON_PRINT_AUTOTUNING, "
            "TRITON_PRINT_UBTUNING, TRITON_ENABLE_UBTUNER, TRITON_MEMORY_DISPLAY, "
            "TRITON_ALL_BLOCKS_PARALLEL (auto-blockify), TRITON_DISABLE_FFTS, TRITON_ASCEND_ARCH."
        ),
        tl_snip="TL-side passes num_stages/pipelining; compiler flags applied by backend",
        tr_snip=(
            "kernel[grid](..., num_stages=2, multibuffer=True, sync_solver=True,\n"
            "    set_workspace_multibuffer=2, enable_auto_bind_sub_block=True,\n"
            "    limit_auto_multi_buffer_of_local_buffer='no-l0c')"
        ),
        ir_snip=(
            "equivalent explicit flags: --enable-auto-multi-buffer=true "
            "--enable-auto-bind-sub-block=true --enable-hivm-graph-sync-solver=true "
            "--enable-hivm-cross-core-gss=true --set-workspace-multibuffer=2 "
            "--multibuffer-mode=[(gm,2),(l1,2),(l0c,1),(ub,1)]"
        ),
        ir_flags=[
            "--enable-auto-multi-buffer=true",
            "--enable-auto-bind-sub-block=true",
            "--enable-hivm-graph-sync-solver=true",
            "--enable-hivm-cross-core-gss=true",
            "--set-workspace-multibuffer=2",
        ],
        shape_predicates=["seq_len >= 1024"],
        falsifications=[
            "Deprecated limit-auto-multi-buffer flags are removed in the newer compiler; use "
            "multibuffer_mode on current bishengir builds and verify compiled flag set via "
            "TRITON_PRINT_AUTOTUNING/compile logs."
        ],
        gain_range=(5.0, 20.0),
        platforms=["a2", "a3", "950"],
    ),
)


_SPEC_GROUPS: Tuple[Tuple[str, Tuple[Dict[str, Any], ...]], ...] = (
    ("910a_fa", _FA910A_SPECS),
    ("v2c", _V2C_SPECS),
    ("exp", _EXP_SPECS),
    ("tsa", _TSA_SPECS),
    ("decode", _DECODE_SPECS),
    ("bwd", _BWD_SPECS),
    ("short", _SHORT_SPECS),
    ("long", _LONG_SPECS),
    ("sync", _SYNC_SPECS),
    ("fp8", _FP8_SPECS),
    ("npuir", _NPUIR_SPECS),
)


def _compile_spec_group(specs: Tuple[Dict[str, Any], ...]) -> List[KnowledgeAtomIR]:
    return [_history_atom(**spec) for spec in specs]


class AscendHistoryIngestor:
    """Compiles historical Ascend FlashAttention knowledge into Tango-KIR atoms."""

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
        """Deterministically compile all curated history atom groups."""
        atoms: List[KnowledgeAtomIR] = []
        for _group, specs in _SPEC_GROUPS:
            atoms.extend(_compile_spec_group(specs))
        return atoms

    def _write_history_corpus(self, atoms: List[KnowledgeAtomIR], path: Path) -> Path:
        safe_path = ensure_safe_write_path(path, self.allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        fam_counts: Dict[str, int] = {}
        for atom in atoms:
            grp = str(atom.provenance.get("history_group", "unknown"))
            fam_counts[grp] = fam_counts.get(grp, 0) + 1
        payload = {
            "schema_version": HISTORY_CORPUS_SCHEMA,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "zero_pii_sanitized": True,
            "ingested_count": len(atoms),
            "history_family_breakdown": fam_counts,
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

    def _merge_unified_kb(self, history_atoms: List[KnowledgeAtomIR]) -> KIRKnowledgeBase:
        unified_kb = KIRKnowledgeBase()

        gene_bank_path = self.assets_dir / "gene_bank.json"
        gbank = GeneBank.load(gene_bank_path) if gene_bank_path.is_file() else build_seed_gene_bank()
        for gene in gbank.all_genes():
            unified_kb.register(gene_to_kir_atom(gene))

        for cname in (
            "kir_cannbot_corpus.json",
            "kir_ecosystem_corpus.json",
            "kir_field_kb_corpus.json",
        ):
            corpus_path = self.assets_dir / cname
            if corpus_path.is_file():
                raw = json.loads(corpus_path.read_text(encoding="utf-8"))
                for item in raw.get("atoms", []):
                    unified_kb.register(KnowledgeAtomIR.from_dict(item))

        for atom in history_atoms:
            unified_kb.register(atom)

        kb_path = self.assets_dir / "kir_knowledge_base.json"
        if kb_path.is_file():
            existing_kb = KIRKnowledgeBase.load(kb_path)
            for atom in existing_kb.all_atoms():
                if atom.provenance.get("source_family") in (
                    "rsi_crystallized",
                    "ascend_950dt_field_kb",
                ):
                    unified_kb.register(atom)
        return unified_kb

    def ingest(self) -> Tuple[List[KnowledgeAtomIR], KIRKnowledgeBase]:
        """Compile history corpus -> `kir_history_corpus.json` & merge into `kir_knowledge_base.json`."""
        corpus_path = self.assets_dir / HISTORY_CORPUS_FILENAME
        history_atoms = self.compile_atoms()
        self._write_history_corpus(history_atoms, corpus_path)

        unified_kb = self._merge_unified_kb(history_atoms)
        kb_path = self.assets_dir / "kir_knowledge_base.json"
        unified_kb.save(kb_path, allowed_root=self.allowed_root)
        return history_atoms, unified_kb
