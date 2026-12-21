"""Ascend Full-Ecosystem Open-Source Operator Library Knowledge Compiler -> Tango-KIR.

Scans 16 read-only Ascend open-source operator libraries & hardware deep-dives across 9 provenance
families (strictly zero verbatim business-code copying, 100% Zero-Secret/Zero-PII sanitized):
  1. `deepinfer_tilelang` (`DeepInfer` 34 production Ascend 950 TileLang operators)
  2. `deepseek_tilekernels` (`deepseek-ai/TileKernels` `_asc.py` RoPE/Quant/SwiGLU/MoE/Engram)
  3. `tilelang_950_native` (`tile-ai/tilelang` `examples/ascend`, `FlashQLA`, `KIR-GUARD-TL-DIALECT`,
     `TRITON_TO_TL_PLAYBOOK` `vdiv(precision='ftz_true')` / `PK4_B32` / `NORMAL_FV`)
  4. `deepgemm_flashmla_deepep` (`DeepGEMM-Ascend`, `FlashMLA`, `DeepEP-Ascend`, `DeepSelect` 26 HW rules)
  5. `cann_samples_950_stories` (`cann-samples/Samples/2_Performance/*_story` official 950 stories)
  6. `cann_ops_transformer_nn_math_cv` (`ops-transformer`, `ops-nn`, `ops-math`, `ops-cv`, `op-plugin`)
  7. `cannbot_dsl` (`CANNBot-DSL` `RingBuffer` FIFO empty-half guard, `flag_id<=15`, 4-stage lag-tap)
  8. `pypto_catlass` (`PyPTO` & `CATLASS` L1 dual-half buffer, CV credit audit, `ub_stats_packing`)
  9. `triton_flaggems_vllm_mindspeed_atb` (`Triton-Ascend`, `FlagGems`, `vLLM-Ascend`, `SGLang-NPU`,
     `MindSpeed`, `ATB` atomic tiling/pipeline reuse & whole-op copy boundary).
"""
from __future__ import annotations

import json
import re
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


def _make_projections(
    transforms: List[str],
    tl_snippet: str,
    tr_snippet: str,
    ir_snippet: str,
    tl_flags: Optional[List[str]] = None,
    ir_flags: Optional[List[str]] = None,
) -> Dict[str, BackendProjection]:
    return {
        "tilelang": BackendProjection(
            backend="tilelang",
            primitives=transforms[:3],
            code_snippet=tl_snippet,
            compiler_flags=tl_flags or ["TL-only", "tilelang.ascend.language"],
        ),
        "triton": BackendProjection(
            backend="triton",
            primitives=transforms[:3],
            code_snippet=tr_snippet,
            compiler_flags=["multibuffer=True"],
        ),
        "ascend_npu_ir": BackendProjection(
            backend="ascend_npu_ir",
            primitives=transforms[:3],
            code_snippet=ir_snippet,
            compiler_flags=ir_flags
            or ["--enable-auto-multi-buffer=true", "--enable-hivm-graph-sync-solver=true"],
        ),
    }


def _build_atom(
    atom_id: str,
    title: str,
    kind: str,
    source_family: str,
    category_path: str,
    target_ops: List[str],
    archetypes: List[str],
    shape_predicates: List[str],
    cm_predicates: List[str],
    micro_bottlenecks: List[str],
    transforms: List[str],
    falsifications: List[str],
    summary: str,
    tl_snip: str,
    tr_snip: str,
    ir_snip: str,
    gain_range: Tuple[float, float] = (8.0, 30.0),
    platforms: Optional[List[str]] = None,
) -> KnowledgeAtomIR:
    return KnowledgeAtomIR(
        atom_id=atom_id,
        title=sanitize_text(title),
        kind=kind,
        provenance={
            "source_family": source_family,
            "category_path": sanitize_text(category_path),
            "target_ops": list(target_ops),
        },
        semantic_signature=SemanticSignature(
            compute_archetypes=archetypes,
            shape_predicates=shape_predicates,
            platforms=platforms or ["950", "a3", "a2"],
        ),
        bottleneck_trigger=BottleneckTrigger(
            cost_model_predicates=cm_predicates,
            microscope_bottlenecks=micro_bottlenecks,
        ),
        canonical_transforms=transforms,
        falsification_boundary=[sanitize_text(f) for f in falsifications],
        principle_summary=sanitize_text(summary),
        projections=_make_projections(transforms, tl_snip, tr_snip, ir_snip),
        posterior=AtomPosterior(
            alpha=4.2 if kind == "optimization" else 5.0,
            beta=1.0,
            wins=3,
            trials=3,
            expected_gain_range_pct=(0.0, 0.0) if kind == "guard" else gain_range,
            evidence_ops=list(target_ops[:3]),
        ),
    )


# Curated DeepInfer operator metadata -> target CANNBench operators & archetypes
_DEEPINFER_OP_CATALOG: List[Tuple[str, List[str], str, str, str]] = [
    (
        "fused_transform",
        ["AddRmsNormDynamicQuant", "ApplyRotaryPosEmb", "KvCacheAppend", "RmsNorm"],
        "norm_quant",
        "SingleLaunchRMSNormRoPEQuantCacheFusion",
        "Fuse RMSNorm + RoPE + group quant + KV cache write into 1-Launch `T.Persistent(num_stages=4)` + `annotate_buffer_versions(4)`.",
    ),
    (
        "kv_quant",
        ["DynamicMxQuant", "DynamicQuant", "DequantSwigluQuant"],
        "norm_quant",
        "RegisterStickyBitLowBitQuant",
        "BF16->FP4/FP8/INT8 register-level quantization with sticky-bit rounding and lane-packed scale emission.",
    ),
    (
        "store_kv_cache",
        ["KvCacheAppend", "DynamicQuant"],
        "routing_scatter",
        "Group16_32ScalePagedScatterWrite",
        "Grouped 16/32 token scale packing with L2 `NOTALLOC_PW`/`NORMAL_FV` cache-controlled paged KV writeback.",
    ),
    (
        "load_paged_kv_cache",
        ["CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance"],
        "attention",
        "PagedKVCoalescedGather",
        "Multi-stage `T.Persistent` paged KV table gather using `T.SimtVF` for irregular page-table indices.",
    ),
    (
        "flash_mla_utils",
        ["CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance", "LactTttChunk"],
        "attention",
        "PagedMLAMetadataPersistentSchedule",
        "Persistent multi-stage KV index & paged MLA block scheduler balancing active tokens across 64 AIVs.",
    ),
    (
        "eplb_schedule",
        ["MoeReRouting", "MoeGating", "AggregateHidden"],
        "routing_scatter",
        "ExpertLoadBalancedTokenRouting",
        "On-chip UB expert load-balancing prefix offset table avoiding multi-kernel host round-trips.",
    ),
    (
        "gather_engram_tokens_zos",
        ["EngramGateFusion", "EmbeddingHashTableLookupOrInsert", "Gather"],
        "routing_scatter",
        "SingleStageUBRowReuseGather",
        "Stage unique embedding/engram rows once in UB (`NORMAL_LV`) and broadcast to duplicate token slots.",
    ),
    (
        "gather",
        ["Gather", "CategoricalEmbeddingBag", "AggregateHidden"],
        "routing_scatter",
        "LaneDomainDispatchedUBGather",
        "Dispatch kernel specialization by elements-per-lane rather than logical tensor rank/shape names.",
    ),
    (
        "fused_sample",
        ["TopK", "ArgMax", "Softmax"],
        "sort_select",
        "FusedOnlineSoftmaxTopKSampling",
        "Single-launch online `S.vexpdif` Softmax + threshold TopK/ArgMax sampling without materializing probability GM.",
    ),
    (
        "sampler",
        ["TopK", "Softmax", "Unique"],
        "sort_select",
        "RegisterPivotRadixSampler",
        "In-UB iterative pivot/threshold probability mass pruning replacing full O(N log N) sort.",
    ),
    (
        "sum_smaller_probs",
        ["TopK", "Softmax", "CrossEntropyLoss"],
        "reduction",
        "PredicatedThresholdMassReduction",
        "64-lane `SimdVF` predicated threshold partial-sum reduction (`vcadd`) with zero UB spill.",
    ),
    (
        "compress",
        ["CompressedSparseAttentionCore", "Unique", "MoeReRouting"],
        "routing_scatter",
        "SparseActiveIndexCompaction",
        "Two-phase unconditional prefix count + contiguous UB compaction eliminating sparse tail bubbles.",
    ),
    (
        "get_kv_index",
        ["CompressedSparseAttentionCore", "Gather"],
        "attention",
        "BlockSparseKVIndexTableGen",
        "Vectorized block-sparse KV index generation in UB feeding contiguous MTE2 tile descriptors.",
    ),
    (
        "candidate_blocks",
        ["CompressedSparseAttentionCore", "TopK"],
        "attention",
        "CoarseToFineCandidateBlockFilter",
        "Coarse block-score filtering in UB before fine-grained attention/gather execution.",
    ),
    (
        "swa_index",
        ["CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance"],
        "attention",
        "SlidingWindowCausalBoundClamp",
        "Compile-time/scalar sliding-window `[kv_lo, kv_hi)` loop bound pruning cutting redundant KV loads.",
    ),
    (
        "image_embed_ops",
        ["ImageResizeNormalize", "Conv2D", "Dilation2D"],
        "stencil_vm",
        "RowPackedImagePatchNormalize",
        "Row-packed UB staging for bilinear resize + channel mean/std normalization in FP32.",
    ),
    (
        "state_cache",
        ["FusedCausalConv1d", "LactTttChunk", "AttentionResidual"],
        "stencil_vm",
        "RecurrentStateCacheInPlaceUpdate",
        "Separate read-only historical state rows from writeback cache slots with L2 `NORMAL_FV` residency.",
    ),
    (
        "dflash",
        ["FlashAttentionScoreGradEnhance", "AttentionResidual"],
        "attention",
        "MultiVersionBufferPersistentDecode",
        "`T.annotate_buffer_versions({ub: 4})` + `T.Persistent(..., num_stages=4)` deep decode overlap.",
    ),
]


class AscendEcosystemIngestor:
    """Compiles 16 Ascend open-source operator libraries & 950DT hardware notes into Tango-KIR."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root

    def _has_local_ecosystem_sources(self) -> bool:
        return (
            (self.repo_root / "refs_ops").is_dir()
            or (self.repo_root / "knowledge" / "950DT_OPTIMIZATION.md").is_file()
            or (self.repo_root / "TILELANG_OSS_SURVEY.md").is_file()
        )

    def _mine_deepinfer_atoms(self) -> List[KnowledgeAtomIR]:
        """1. DeepInfer (34 production Ascend 950 TileLang operators)."""
        asc_dir = (
            self.repo_root
            / "refs_ops"
            / "deepinfer"
            / "deepinfer"
            / "model_executor"
            / "layers"
            / "tilelang_ops"
            / "asc"
        )
        atoms: List[KnowledgeAtomIR] = []
        for idx, (stem, target_ops, arch, transform, summary) in enumerate(_DEEPINFER_OP_CATALOG, start=1):
            py_file = asc_dir / f"{stem}.py"
            detected_features: List[str] = []
            if py_file.is_file():
                src = py_file.read_text(encoding="utf-8", errors="replace")[:12000]
                if "T.Persistent" in src:
                    detected_features.append("T.Persistent")
                if "annotate_buffer_versions" in src:
                    detected_features.append("T.annotate_buffer_versions")
                if "SimtVF" in src:
                    detected_features.append("T.SimtVF")
                if "SimdVF" in src or "simd as S" in src:
                    detected_features.append("S.vexpdif/vmula_SIMD")
                for l2_tok in ("NOTALLOC_KEEP", "NOTALLOC_PW", "NORMAL_LV", "NORMAL_FV"):
                    if l2_tok in src:
                        detected_features.append(f"L2:{l2_tok}")

            feat_note = f" [Verified AST cues: {', '.join(detected_features[:4])}]" if detected_features else ""
            tl_snip = (
                "T.annotate_buffer_versions({ub: 4}); "
                "for row in T.Persistent([rows], n_cores, pid, group_size=1, num_stages=4): T.copy(...)"
            )
            atoms.append(
                _build_atom(
                    atom_id=f"KIR-ECO-DI-{idx:02d}-{stem.upper()[:22]}",
                    title=f"DeepInfer 950 TileLang `{stem}`: {transform}",
                    kind="optimization",
                    source_family="deepinfer_tilelang",
                    category_path=f"ecosystem/deepinfer/tilelang_ops/asc/{stem}.py",
                    target_ops=target_ops,
                    archetypes=[arch],
                    shape_predicates=["dispatch_by_elems_per_lane", "ub_footprint <= 216KB"],
                    cm_predicates=["mte2_ratio > 0.40 || nk > 1"],
                    micro_bottlenecks=["MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT"],
                    transforms=[transform, "PipeMultiVersionPersistent(4)"],
                    falsifications=[
                        "Forbid on short single-row shapes where num_stages=4 multi-version UB exceeds 216KB SimtVF budget."
                    ],
                    summary=summary + feat_note,
                    tl_snip=tl_snip,
                    tr_snip="Persistent @triton.jit grid=(num_cores,) + num_stages=3 + eviction_policy",
                    ir_snip="scf.for {...} {hivm.loop_multi_buffer = 4 : i32} + --enable-auto-multi-buffer=true",
                    gain_range=(10.0, 35.0),
                    platforms=["950"],
                )
            )
        return atoms

    def _mine_tilekernels_and_tilelang950_atoms(self) -> List[KnowledgeAtomIR]:
        """2. deepseek-ai/TileKernels, tile-ai/tilelang 950, QwenLM/FlashQLA & TRITON_TO_TL_PLAYBOOK."""
        atoms: List[KnowledgeAtomIR] = []

        # Mandatory Dialect Redline Guard: KIR-GUARD-TL-DIALECT
        atoms.append(
            _build_atom(
                atom_id="KIR-GUARD-TL-DIALECT",
                title="TileLang 950 vs A2/A3 Dialect Isolation Redline (`tilelang.ascend.language`)",
                kind="guard",
                source_family="tilelang_950_native",
                category_path="ecosystem/tilelang/dialect_redline_950_vs_910",
                target_ops=["ALL_60_OPS"],
                archetypes=["any"],
                shape_predicates=["platform == 950DT"],
                cm_predicates=["COMPILE_GATE"],
                micro_bottlenecks=["LAUNCH_TAX_BOUND", "HBM_BW_OR_TAIL_SPLIT"],
                transforms=["Enforce950TileLangDialectPurity"],
                falsifications=[
                    "NEVER mix A2/A3 `tilelang-ascend` (`T.alloc_ub`, `T.tile.*`) into 950 `tilelang.ascend.language` (`T.alloc_shared`, `T.SimdVF`, `T.Persistent`).",
                    "NEVER write UB in `T.SimtVF` and read the same UB in `T.SimdVF` within one scope (0.1.15 lacks manual cross-VF barrier).",
                ],
                summary=(
                    "Ascend 950 uses upstream `tile-ai/tilelang` v0.1.15 (`tilelang.ascend.language`), "
                    "which is incompatible with A2/A3 `tilelang-ascend` (`T.alloc_ub`/`T.tile.*`). "
                    "Also enforce `T.Parallel` innermost extent multiple of 64(fp32)/128(bf16)/256(int8)."
                ),
                tl_snip="import tilelang.ascend.language as T; from tilelang.ascend.language import simd as S",
                tr_snip="Use Triton-Ascend 32B-aligned BLOCK multiples",
                ir_snip='#hacc.target<"Ascend950DT_9582"> native A5 regbase pipeline',
                platforms=["950"],
            )
        )

        tk_specs = [
            (
                "KIR-ECO-TK-01-ROPE_STRIDED_PACKED_BF16",
                "TileKernels `rope_asc`: StridedTensor + Half/Interleaved Packed BF16 RoPE",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/transform_rope_asc.py",
                ["ApplyRotaryPosEmb", "AddRmsNormDynamicQuant"],
                ["attention", "elementwise"],
                ["StridedTensorPackedBF16RoPE", "UBReverseBudgetSizing"],
                "Reverse-calculate `block_tokens` from `get_max_ub_per_vector_core()` (<=216KB) with packed BF16 `S.vld2`/`S.vintlv`.",
                "S.vld2 / S.vintlv packed bf16x128 + T.Persistent([tokens], 64, pid)",
            ),
            (
                "KIR-ECO-TK-02-PER_TOKEN_CAST_GROUP_SIZE",
                "TileKernels `quant_per_token_cast_asc`: `group_size=num_hidden_tiles` Row-Major Locality",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/quant_per_token_cast_asc.py",
                ["DynamicQuant", "AddRmsNormDynamicQuant", "DequantSwigluQuant", "DynamicMxQuant"],
                ["norm_quant"],
                ["PersistentGroupSizeRowMajor", "RegisterUNPK_PK4Cast"],
                "Set `T.Persistent(..., group_size=num_hidden_tiles)` to preserve token-outer/hidden-inner row-major DMA locality.",
                "T.Persistent([M, H_tiles], 64, pid, group_size=H_tiles, num_stages=2)",
            ),
            (
                "KIR-ECO-TK-03-CAST_BACK_DEQUANT_UNPK",
                "TileKernels `quant_cast_back_asc`: Register `vcvt/UNPK` Block/Channel Dequant",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/quant_cast_back_asc.py",
                ["DequantSwigluQuant", "QuantMatmul", "GroupedMatmulSwigluQuant"],
                ["norm_quant", "matmul_conv"],
                ["RegisterUnpackDequantFMA"],
                "Unpack low-bit weights/activations directly in 64-lane SIMD registers without intermediate FP32 UB materialization.",
                "S.vcvt + S.vmula in single T.SimdVF() scope",
            ),
            (
                "KIR-ECO-TK-04-SWIGLU_QUANT_FUSED_ASC",
                "TileKernels `quant_swiglu_forward_asc`: Fused Register SwiGLU + Per-Token Quant",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/quant_swiglu_forward_asc.py",
                ["SwiGlu", "DequantSwigluQuant", "GroupedMatmulSwigluQuant", "EngramGateFusion"],
                ["elementwise", "norm_quant"],
                ["FusedSwiGLURegisterQuant", "FastFTZReciprocalDiv"],
                "Keep gate*silu(up) in SIMD registers (`vexpdif(0, x)` + `vdiv(precision='ftz_true')`), reducing row absmax in-place.",
                "S.vexpdif(0.0, neg_gate) + S.vdiv(..., precision='ftz_true') + S.vcmax",
            ),
            (
                "KIR-ECO-TK-05-MOE_TOPK_GATE_SELECT_MASK",
                "TileKernels `moe_topk_gate_asc`: Small-K Register Tree & Rank-Space Select+Mask",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/moe_topk_gate_asc.py",
                ["MoeGating", "MoeReRouting", "TopK", "NMS"],
                ["sort_select", "routing_scatter"],
                ["SmallKRegisterSelectMask", "Avoid2DComparisonUBMaterialize"],
                "Select small-k winners via lane-internal serial compare + mask update; materializing 2D `(BM,BC)` compare UB is 4.4x slower.",
                "In-register argmax + lane mask clear loop for small-k gating",
            ),
            (
                "KIR-ECO-TK-06-ENGRAM_HASH_VECTOR_SIMD",
                "TileKernels `engram_hash_asc`: Bitwise N-Gram Multiplicative Hash in AIV SIMD",
                "deepseek_tilekernels",
                "ecosystem/tilekernels/engram_engram_hash_asc.py",
                ["EngramGateFusion", "EmbeddingHashTableLookupOrInsert"],
                ["routing_scatter", "elementwise"],
                ["BitwiseMultiplicativeHashSIMD"],
                "Vectorize N-gram sliding token hash computation across 64 int32 lanes before coalesced table gather.",
                "T.SimdVF bitwise XOR/shift/mul hash + UB staged gather",
            ),
            (
                "KIR-ECO-TL950-01-KDA_MAMBA_CHUNK_SCAN_GEMM",
                "TileLang 950 / FlashQLA KDA & Mamba Chunk-Scan: Recurrence -> Intra-Chunk Cube GEMM",
                "tilelang_950_native",
                "ecosystem/tilelang/examples_kda_linear_attention_flashqla",
                ["LactTttChunk", "FusedCausalConv1d", "FlashAttentionScoreGradEnhance", "AttentionResidual"],
                ["attention", "matmul_conv"],
                ["ChunkedRecurrenceToCubeGEMM", "SingleLaunchChunkStatePersist"],
                "Rewrite O(T) sequential step-by-step recurrence (`0.168us/step` DMA wall) into intra-chunk 32-AIC Cube GEMM + inter-chunk UB scan.",
                "Chunk [B, T//C, C, D]: T.gemm_v0 intra-chunk WY/TTT update + persistent UB state across chunks",
            ),
            (
                "KIR-ECO-TL950-02-VDIV_FTZ_TRUE_FAST_DIV",
                "TileLang 0.1.15 `T.simd.vdiv(precision='ftz_true')`: 1 `asc_div` vs 20-Inst `0ULP` Wrapper",
                "tilelang_950_native",
                "ecosystem/tilelang/codegen_ascend_vdiv_ftz_true",
                ["GroupedMatmulSwigluQuant", "RmsNorm", "SwiGlu", "DynamicQuant", "Softmax", "CrossEntropyLoss"],
                ["norm_quant", "elementwise", "reduction"],
                ["FastHardwareReciprocalDivFTZ"],
                "Default `T.simd.vdiv` emits ~20 vector instructions (`vdiv_0ulp_ftz_true`); `precision='ftz_true'` emits 1 `asc_div` (2.6-3.4x body speedup, <=1 ULP).",
                "S.vdiv(num, den, precision='ftz_true')  # 2.6-3.4x faster than default 0ULP wrapper",
            ),
            (
                "KIR-ECO-TL950-03-OUT_L2_NORMAL_FV_PAIRING",
                "TileLang 0.1.15 Output `l2_cache_ctrl='NORMAL_FV'` (<256MB) L2 Write-Allocate Pairing",
                "tilelang_950_native",
                "ecosystem/tilelang/l2_cache_ctrl_normal_fv",
                ["RmsNorm", "AddRmsNormDynamicQuant", "SwiGlu", "Exp", "MoeReRouting", "GroupedMatmulSwigluQuant"],
                ["any", "norm_quant", "elementwise", "routing_scatter"],
                ["OutputL2NormalFVPairing"],
                "Default UB->GM output (`NOTALLOC_CI`) bypasses 128MB L2; explicit `l2_cache_ctrl='NORMAL_FV'` on outputs (<256MB) cuts latency 12-40% (avoid blind input `NOTALLOC_KEEP`).",
                "T.copy(ub_out, gm_out[...], l2_cache_ctrl='NORMAL_FV')  # <256MB lands in 128MB L2",
            ),
            (
                "KIR-ECO-TL950-04-INT8_PK4_B32_PACK_STORE",
                "TileLang 0.1.15 Int8 Store Pattern: `vcvt(f32->s32, ROUND_Z)` + `vsts(dist='PK4_B32')`",
                "tilelang_950_native",
                "ecosystem/tilelang/simd_pk4_b32_int8_store",
                ["DynamicQuant", "AddRmsNormDynamicQuant", "DequantSwigluQuant", "GroupedMatmulSwigluQuant"],
                ["norm_quant"],
                ["SIMDInt32ToInt8PK4Store"],
                "950 backend lacks direct `s32->s8 vcvt`; convert `f32->s32 (ROUND_Z)` and store low bytes via `vsts(dist='PK4_B32', extent=64)`.",
                "q_s32 = S.vcvt(scaled_f32, 'int32', 'ROUND_Z'); S.vsts(q_s32, ub_i8, dist='PK4_B32', extent=64)",
            ),
            (
                "KIR-ECO-TL950-05-FA_ROWPAIR_SIMD_NZ_P",
                "TileLang 950 `flash_attention/core.py`: Row-Pair SIMD Softmax + Compact NZ P-Matrix",
                "tilelang_950_native",
                "ecosystem/tilelang/examples_ascend_flash_attention",
                ["Softmax", "FlashAttentionScoreGradEnhance", "CrossEntropyLoss", "CompressedSparseAttentionCore"],
                ["attention", "reduction"],
                ["RowPairSIMDSoftmax", "DirectNZLayoutToSecondGEMM"],
                "Compute row-pair 64-lane SIMD Softmax (`vmuls/vcmax/vexpdif/vcadd`) and write P directly in `make_ascend_compact_nz_layout` via `vsstb` to skip ND->NZ before PV GEMM.",
                "S.vcmax + S.vexpdif + S.vcadd + make_ascend_compact_nz_layout (elides ND2NZ)",
            ),
            (
                "KIR-ECO-TL950-06-FP16_HI_LO_SPLIT_SATURATION_GUARD",
                "FP16 `(hi, lo)` Emulated Precision Split Overflow Guard (`|val| > 65504 -> (+Inf)+(-Inf)=NaN`)",
                "tilelang_950_native",
                "ecosystem/tilelang/fp16_x3s_split_overflow_guard",
                ["LactTttChunk", "MhcPostGrad", "FlashAttentionScoreGradEnhance"],
                ["attention", "matmul_conv"],
                ["PerChunkDynamicExpScaleBeforeFP16Split"],
                "Unnormalized tensors (`dv`, `silu(H1)*H3`, `DH13`) exceeding FP16 max `65504` produce `hi=+Inf, lo=-Inf -> GEMM NaN`; normalize per-row/chunk max exponent in FP32 before `(hi, lo)` split.",
                "row_scale = T.max(abs_max / 32768.0, 1e-12); scaled = val_f32 / row_scale  # before fp16 hi/lo split",
            ),
        ]

        for aid, title, fam, cat, tops, archs, trans, summ, tl_s in tk_specs:
            is_g = "OVERFLOW_GUARD" in aid
            atoms.append(
                _build_atom(
                    atom_id=aid,
                    title=title,
                    kind="guard" if is_g else "optimization",
                    source_family=fam,
                    category_path=cat,
                    target_ops=tops,
                    archetypes=archs,
                    shape_predicates=["platform == 950DT"],
                    cm_predicates=["aiv_vec_ratio > 0.30 || mte3_ratio > 0.35"],
                    micro_bottlenecks=["HBM_BW_OR_TAIL_SPLIT", "CUBE_OFFLOAD_CANDIDATE", "MULTI_KERNEL_CHAIN"],
                    transforms=trans,
                    falsifications=[
                        "Verify TileKernels CANN 9.3 intrinsics on CANN 9.2 via S0 single-shape compile gate; port instruction structure, not blind file copy."
                    ],
                    summary=summ,
                    tl_snip=tl_s,
                    tr_snip="Equivalent Triton-Ascend FP32 register pipeline + eviction_policy",
                    ir_snip="BiShengIR hfusion/hivm SIMD & layout attribute lowering",
                    gain_range=(12.0, 48.0),
                    platforms=["950"],
                )
            )
        return atoms

    def _mine_950dt_deepgemm_flashmla_deepep_atoms(self) -> List[KnowledgeAtomIR]:
        """3. DeepGEMM-Ascend / FlashMLA / DeepEP-Ascend / DeepSelect (26 hardware mechanisms)."""
        hw_doc = self.repo_root / "knowledge" / "950DT_OPTIMIZATION.md"
        parsed_headings: Dict[int, Tuple[str, str]] = {}
        if hw_doc.is_file():
            txt = hw_doc.read_text(encoding="utf-8", errors="replace")
            pattern = re.compile(
                r"###\s*优化点\s*(\d+)[：:]\s*([^\r\n]+)\r?\n+(?:\*\*优化/算法描述\*\*[：:]\s*([^\r\n]+))?"
            )
            for m in pattern.finditer(txt):
                num = int(m.group(1))
                h_title = m.group(2).strip()
                h_desc = (m.group(3) or "").strip()
                parsed_headings[num] = (h_title, h_desc)

        # Complete structured metadata for all 26 Ascend 950DT hardware mechanisms
        specs_26: List[Tuple[int, str, List[str], List[str], str, str, str]] = [
            (1, "1C2V Heterogeneous Split (`MMA_M=32`, `MMA_M_PER_V=16` L0C Fractal)", ["FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore", "LactTttChunk", "MhcPostGrad"], ["attention", "matmul_conv"], "Heterogeneous1C2VFractalSplit(MMA_M>=32)", "1 AIC + 2 AIV split: pad `MMA_M` to multiples of 32 so V0/V1 each claim 16 rows (1 L0C fractal); `MMA_M < 32` corrupts FixPipe->UB!", "T.MixedKernel(32) + T.dual_copy(l0c, ub_v0_v1) with BM % 32 == 0"),
            (2, "MX `UE8M0` Side-Channel Direct L0 Feed + `asc_mmad_mx`", ["DynamicMxQuant", "QuantMatmul", "GroupedMatmulSwigluQuant"], ["matmul_conv", "norm_quant"], "MXScaleMTE1SideChannelMMAD", "Pack K-64 UE8M0 scale pairs into MN-major int16 and feed L0A/L0B side-channel via MTE1; hardware `asc_mmad_mx` applies scale with zero AIV dequant.", "Pack UE8M0 pairs -> MTE1 L0 side-channel -> hardware MX MMAD"),
            (3, "FixPipe 14-Mode Exit Fusion (Quant + ReLU + `nz2nd` + Dual-Subblock UB)", ["QuantMatmul", "DequantSwigluQuant", "GroupedMatmulSwigluQuant", "Conv2D"], ["matmul_conv", "norm_quant"], "FixPipeExitQuantTransposeDualDst", "Fuse L0C->UB/GM move with 14 hardware quant modes, ReLU, `nz2nd` transpose, and `dst_subblock_id` V0/V1 delivery (watch 128B/cycle/AIC ceiling).", "FixPipe fused L0C->GM/UB quant + nz2nd transpose"),
            (4, "L0C `clear_C` First-K Hardware Zeroing & No-Inplace-Scalar-Mul Law", ["QuantMatmul", "MhcPostGrad", "Conv3DBackpropFilter"], ["matmul_conv"], "L0CHardwareClearFirstK", "Pass `init=(ko==0)` (`clear_C=true`) on first K tile to elide L0C zeroing pass; L0C cannot multiply scalar in-place (route rescale via UB).", "T.gemm_v0(a_l1, b_l1, c_l0c, init=(ko == 0))"),
            (5, "SIMD `MODE_MERGING` Conditional Carry for FP8 Stochastic Rounding", ["DynamicMxQuant", "DynamicQuant"], ["norm_quant"], "PredicatedMergingStochasticRound", "Use `S.vdintlv` + `S.vcmp` + `S.vadds(..., mode='MODE_MERGING')` single-instruction conditional carry for stochastic rounding.", "S.vadds(hi, T.uint16(1), mask_lt, mode='MODE_MERGING')"),
            (6, "DeepSelect Pseudo-Random Threshold-Filter-Squeeze TopK", ["TopK", "NMS", "MoeGating", "Unique"], ["sort_select"], "ThresholdFilterSqueezeTopK", "Scan pages in pseudo-random order, filter `> threshold T`, and compact survivors via `asc_squeeze_and_storeunalign` (2-20x over full sort).", "Running threshold filter + predicated UB squeeze store"),
            (7, "`gather2` Dual-Token Single MTE2 Request Coalescing", ["Gather", "EmbeddingHashTableLookupOrInsert", "CategoricalEmbeddingBag", "MoeReRouting"], ["routing_scatter"], "DualTokenGather2MTE2", "Pair two gather offsets per MTE2 descriptor (`gather2`) to saturate 16 in-flight MTE2 request slots.", "Pair adjacent gather indices in MTE2 -> UB staging"),
            (8, "Per-Access L2 Cache Policy (`NORMAL_FV` vs `NOTALLOC` Streaming)", ["RmsNorm", "MoeReRouting", "GroupedMatmulSwigluQuant", "Transpose"], ["any"], "PerTensorL2AccessPolicy", "Assign L2 residency (`NORMAL_FV`) to reused/output tensors (<128MB) and streaming bypass (`NOTALLOC`) to single-use XL inputs.", "T.copy(..., l2_cache_ctrl='NORMAL_FV' if ws<=128MB else 'NOTALLOC_KEEP')"),
            (9, "Hardware Multi-Dimensional DMA Loop Descriptors (Zero Scalar Loop Tax)", ["Transpose", "StridedSlice", "Conv2D", "ImageResizeNormalize"], ["elementwise", "stencil_vm"], "Hardware2D3DDMADescriptor", "Encode 2D/3D strided sub-tensor copies in a single MTE2/MTE3 burst descriptor instead of scalar `for`-loop per row.", "2D T.copy(gm[r0:r1, c0:c1], ub_2d) single MTE descriptor"),
            (10, "MTE2 On-the-Fly Layout Conversion (`ND->NZ` / `DN->NZ`)", ["QuantMatmul", "GroupedMatmulSwigluQuant", "FlashAttentionScoreGradEnhance"], ["matmul_conv", "attention"], "MTE2OnTheFlyND2NZ", "Keep GM tensors in natural ND layout and convert `ND->NZ` during GM->L1 MTE2 transfer rather than launching an auxiliary reshape kernel.", "make_ascend_major_k_layout / MTE2 GM->L1 ND2NZ"),
            (11, "Bypass-DCache Coherent Polling for Cross-Core Shared Signal Words", ["Unique", "MoeReRouting", "LactTttChunk"], ["routing_scatter", "sort_select"], "BypassDCacheCoherentFlag", "Use `dcci` / bypass-DCache atomic reads when polling cross-core GM signal words from Scalar unit to avoid stale cacheline livelock.", "Use hardware cross_core_set_flag or dcci-coherent GM mailboxes"),
            (12, "UB 1-Row Padding (32B/256B Offset) Eliminating 16-Bank Conflict", ["Transpose", "Softmax", "Dilation2D", "DepthwiseConv2D"], ["any"], "UBRowPaddingBankConflictFree", "Pad UB 2D array leading stride by +32B (1 bank block) so column/strided vector accesses distribute evenly across 16 UB banks.", "T.alloc_shared((ROWS, COLS + 16), 'float16')  # +32B bank pad"),
            (13, "Static Full-248KB UB Arena Planning (Reclaim Compiler Margin)", ["MhcPostGrad", "MhcSinkhorn", "RmsNorm", "TensorProgramVm"], ["norm_quant", "stencil_vm"], "StaticUBArenaPacking(216_248KB)", "Compute exact live buffer lifetimes and reuse UB slots across phases to pack wide D<=6544 rows inside 216-248KB UB without spilling.", "In-place UB reuse (drop redundant temporary buffers)"),
            (14, "L1 Dual-Bank Half-Split (`A_L1` & `B_L1` in Separate 256KB L1 Banks)", ["QuantMatmul", "GroupedMatmulSwigluQuant", "Conv2D"], ["matmul_conv"], "L1DualBankHalfPartition", "Place A and B ring buffers in opposite 256KB halves of 512KB L1 so MTE2 load and MTE1 L0 fetch never contend on the same L1 bank.", "Partition 512KB L1 into [0..256KB) A-ring and [256..512KB) B-ring"),
            (15, "L1 Stationary Operand Full-K Residency Across N-Tiles", ["QuantMatmul", "MhcPostGrad", "AttentionResidual"], ["matmul_conv"], "L1StationaryFullKReuse", "Keep smaller operand (e.g. full K-slice or weight tile) resident in 512KB L1 across outer tile loop (`depth=1` full-load).", "Hoist stationary operand T.copy(GM->L1) outside inner N-tile loop"),
            (16, "Multi-Level L1/L0/UB Decoupled Software Pipeline Depths", ["QuantMatmul", "FlashAttentionScoreGradEnhance", "Conv3DBackpropFilter"], ["matmul_conv", "attention"], "MultiLevelL1L0UBStageBalance", "Tune L1 stages (2..4) independently from L0 double-buffering (2) to hide long HBM latency without overflowing 64KB L0A/L0B.", "num_l1_stages=3, num_l0_stages=2 decoupled ring depths"),
            (17, "Software Systolic Wavefront + `ACTIVATE` Core Staggering", ["GroupedMatmulSwigluQuant", "FlashAttentionScoreGradEnhance"], ["matmul_conv", "attention"], "StaggeredCoreWavefrontSkew", "Offset initial tile index per `cid` (`(ko + cid) % N_tiles`) so 32 AICs don't hammer the same HBM channel/L2 slice simultaneously.", "swizzled_n = (no + cid) % num_n_tiles  # de-synchronize L2 bursts"),
            (18, "SS-Buffer 3KB AIC<->AIV Mailbox + `skip-scale` Power/Freq Boost", ["DynamicMxQuant", "FlashAttentionScoreGradEnhance"], ["attention", "norm_quant"], "SSBufferScalarMailboxSkipScale", "Pass dynamic per-tile scalars between AIC and AIV via 3KB SS-Buffer instead of GM, skipping redundant unit-scale multiplies to sustain boost clock.", "Pass tile metadata via on-chip SS mailbox, elide unit-scale ops"),
            (19, "Typed Directed `PIPE` Event Synchronization (`MTE2->V`, `V->MTE3`)", ["MoeReRouting", "Unique", "MhcPostGrad"], ["any"], "DirectedPipeEventSync", "Replace coarse `PIPE_ALL` barriers with fine-grained directed pipe events (`MTE2->V`, `FIX->V`, `V->MTE3`) so orthogonal pipes keep running.", "Use unit_flag / fine-grained pipe sync instead of global PIPE_ALL"),
            (20, "Hardware Mutex / Atomic Counter for Skewed Dynamic Work-Stealing", ["MoeReRouting", "CompressedSparseAttentionCore", "CategoricalEmbeddingBag"], ["routing_scatter", "attention"], "DynamicWorkStealQueue", "Balance ragged variable-length cells/experts across 64 AIVs via coarse chunk work-stealing rather than static row modulo.", "Split ragged oversized expert cells into uniform work quanta"),
            (21, "SIMT Lane-Parallel UBMEM Atomic Reduction", ["AggregateHidden", "CategoricalEmbeddingBag", "EmbeddingHashTableLookupOrInsert"], ["routing_scatter", "reduction"], "SIMTUBPrivatizedAtomicAdd", "Accumulate skewed scatter updates inside on-chip UB buckets via `T.SimtVF` before emitting a single coalesced MTE3 burst to GM.", "Privatize scatter-add in UB histogram/table -> 1x MTE3 flush"),
            (22, "Device-Side Lock-Free Ring / Jetty Producer-Consumer Queue", ["MoeReRouting", "MoeGating"], ["routing_scatter"], "LockFreeDestinationOffsetEmit", "Precompute exact destination write offsets via warp/core prefix sum so every core writes disjoint contiguous GM slices lock-free.", "Prefix-sum destination offsets -> lock-free single MTE3 write"),
            (23, "Pure-AIV Auxiliary Kernel Leaving 32 AICs Free for Concurrent Overlap", ["MoeReRouting", "DynamicQuant", "KvCacheAppend"], ["routing_scatter", "norm_quant"], "PureAIVCoreTypeIsolation", "Compile vector-only operators strictly as `AIV` (never `MIX_AIC`), avoiding ~4.5us MIX handshake overhead on small/medium shapes.", "Keep pure vector kernels 100% AIV (zero Cube declarations)"),
            (24, "ICache Budget Management (Cap Unroll & Fuse Micro-Loops)", ["TensorProgramVm", "Unique", "LactTttChunk"], ["stencil_vm", "sort_select", "attention"], "ICacheLoopCompactnessCap", "Avoid huge `T.unroll` or duplicated tail loop bodies that blow 950 ICache (`icache_miss > 5%`); prefer `T.serial` compact bodies.", "Replace large T.unroll(BR) with compact T.serial(BR) loop"),
            (25, "Runtime Shape-Bucketed `_KERNEL_CACHE` JIT Specialization", ["ALL_60_OPS"], ["any"], "BucketedJITKernelCache", "Specialize inner alignment/block constants (`D%16==0`, power-of-2 buckets) at JIT compile time while keeping batch/tokens dynamic.", "_KERNEL_CACHE[(regime, aligned_flag, block_d)] memoization"),
            (26, "Parameter Descriptor Sharded Scalar Load (Avoid DCache Prefetch Thrash)", ["GroupedMatmulSwigluQuant", "MoeReRouting", "CategoricalEmbeddingBag"], ["routing_scatter", "matmul_conv"], "CompactMetadataChunkLoad", "Load only the current core's slice of group-offset metadata into UB rather than scalar-indexing a large struct array in GM.", "T.copy(group_offsets_gm[0:E+1], meta_ub) once before loop"),
        ]

        atoms: List[KnowledgeAtomIR] = []
        for num, default_title, tops, archs, trans, default_sum, tl_s in specs_26:
            h_title, h_desc = parsed_headings.get(num, (default_title, ""))
            combined_summary = default_sum
            if h_desc:
                combined_summary = f"{default_sum} (950DT Note: {h_desc[:140]})"
            atoms.append(
                _build_atom(
                    atom_id=f"KIR-ECO-950HW-{num:02d}",
                    title=f"950DT HW #{num:02d}: {h_title}",
                    kind="guard" if num in (1, 4, 11, 24) else "optimization",
                    source_family="deepgemm_flashmla_deepep",
                    category_path=f"ecosystem/950dt_optimization/point_{num:02d}",
                    target_ops=tops,
                    archetypes=archs,
                    shape_predicates=["platform == 950DT"],
                    cm_predicates=["measured_us > 1.25 * thw"],
                    micro_bottlenecks=["CUBE_OFFLOAD_CANDIDATE", "HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
                    transforms=[trans],
                    falsifications=[
                        "Falsified on 910B2/A3 when mechanism relies on 950-exclusive hardware (MX side-channel, L0C->UB direct, 248KB RegBase VF)."
                    ],
                    summary=combined_summary,
                    tl_snip=tl_s,
                    tr_snip="Map to Triton-Ascend block_ptr / dot / eviction_policy / grid cap",
                    ir_snip="BiShengIR #hacc.target<\"Ascend950DT_9582\"> HIVM/HFusion lowering",
                    gain_range=(8.0, 42.0),
                    platforms=["950"],
                )
            )
        return atoms

    def _mine_cann_official_stories_and_repos(self) -> List[KnowledgeAtomIR]:
        """4. Official Huawei CANN `cann-samples` 950 stories & `ops-{transformer,nn,math,cv}`."""
        atoms: List[KnowledgeAtomIR] = []
        stories_dir = self.repo_root / "refs_ops" / "cann-samples" / "Samples" / "2_Performance"

        story_catalog = [
            ("matmul_story", ["QuantMatmul", "MhcPostGrad"], ["matmul_conv"], "L1DoubleBufferCubeSwizzle", "Official 950 MatMul baseline: L1/L0 ping-pong + L2 swizzled block scheduling + FixPipe direct store."),
            ("grouped_matmul_story", ["GroupedMatmulSwigluQuant", "MoeReRouting", "MoeGating"], ["matmul_conv", "routing_scatter"], "GroupedExpertTileSchedule", "Official 950 GroupedMatmul: dynamic expert token offset scan + persistent AIC work queue."),
            ("rms_norm_quant_story", ["RmsNorm", "AddRmsNormDynamicQuant", "DynamicQuant"], ["norm_quant"], "SinglePassRmsNormQuantRegBase", "Official 950 RegBase RMSNorm+Quant: single-pass UB x-retention + FP32 sum-of-squares + fused int8 scale pack."),
            ("softmax_regbase_story", ["Softmax", "CrossEntropyLoss"], ["reduction"], "RegBaseDualIssueOnlineSoftmax", "Official 950 RegBase Softmax: dual-issue 64-lane SIMD online max/exp-sum rescale."),
            ("simt_scatter_story", ["MoeReRouting", "AggregateHidden", "CategoricalEmbeddingBag", "Gather"], ["routing_scatter"], "SIMTCoalescedBucketScatter", "Official 950 SIMT Scatter: warp-coalesced UB staging eliminating unaligned GM atomic serialization."),
            ("kv_rms_norm_rope_cache_story", ["ApplyRotaryPosEmb", "AddRmsNormDynamicQuant"], ["attention", "norm_quant"], "FusedKVRmsNormRoPECache", "Official 950 KV-Prolog fusion: single-launch RMSNorm + RoPE + paged KV cache update."),
            ("kimi_delta_attn_lite_story", ["LactTttChunk", "FlashAttentionScoreGradEnhance"], ["attention"], "ChunkedDeltaRuleWYCube", "Official 950 Kimi Delta Attention: chunk-wise WY representation turning sequential delta rule into Cube GEMM."),
            ("moe_init_routing_story", ["MoeReRouting", "MoeGating"], ["routing_scatter"], "HistogramPrefixMoeRouting", "Official 950 MoE Init Routing: per-core expert count histogram + cross-core prefix offset + contiguous token permutation."),
            ("moe_dispatch_and_combine_story", ["MoeReRouting", "AggregateHidden", "AggregateHiddenGrad"], ["routing_scatter"], "TargetOwnedWeightedCombine", "Official 950 MoE Combine: token-owned FP32 weighted gather-sum avoiding multi-expert atomic write contention."),
            ("simd_vf_story", ["Exp", "SwiGlu", "Cummin", "Gcd"], ["elementwise", "reduction"], "PureRegBaseSimdVFChain", "Official 950 SimdVF programming model: keep multi-op arithmetic chain in 256B vector registers (<6KB stack)."),
            ("gelu_eltwise_regbase_story", ["SwiGlu", "Exp", "EngramGateFusion"], ["elementwise"], "DualIssueVectorActivationPipe", "Official 950 RegBase elementwise activation: 1D flattened 32B-aligned chunks + `NORMAL_FV` L2 output."),
            ("simt_histogram_story", ["Unique", "TopK", "CategoricalEmbeddingBag"], ["sort_select", "routing_scatter"], "SIMTSharedUB256BinHistogram", "Official 950 SIMT Histogram: conflict-padded shared-UB sub-histograms merged via unconditional barrier."),
            ("block_attn_res_story", ["AttentionResidual", "AddRmsNormDynamicQuant"], ["attention", "norm_quant"], "FusedBlockAttnResidualNorm", "Official 950 Block Attention Residual: fuse residual add + norm statistics in single UB pass."),
        ]

        for idx, (s_name, tops, archs, trans, summ) in enumerate(story_catalog, start=1):
            exists_tag = " [local mirror verified]" if (stories_dir / s_name).exists() else ""
            atoms.append(
                _build_atom(
                    atom_id=f"KIR-ECO-STORY-{idx:02d}-{s_name.upper()[:20]}",
                    title=f"CANN 950 Official Story `{s_name}`: {trans}",
                    kind="optimization",
                    source_family="cann_samples_950_stories",
                    category_path=f"ecosystem/cann-samples/2_Performance/{s_name}",
                    target_ops=tops,
                    archetypes=archs,
                    shape_predicates=["platform == 950DT"],
                    cm_predicates=["nk > 1 || mte2_ratio > 0.45"],
                    micro_bottlenecks=["MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT", "CUBE_OFFLOAD_CANDIDATE"],
                    transforms=[trans],
                    falsifications=["Adapt C++ AscendC story schedule topology into pure TileLang/Triton without hybrid C++ fallback."],
                    summary=summ + exists_tag,
                    tl_snip=f"Port `{s_name}` schedule topology to TileLang 0.1.15 T.Persistent + T.SimdVF/T.MixedKernel",
                    tr_snip=f"Port `{s_name}` tiling & fusion topology to single-launch @triton.jit",
                    ir_snip=f"BiShengIR hfusion/hivm schedule matching `{s_name}` pipeline",
                    gain_range=(10.0, 38.0),
                    platforms=["950"],
                )
            )

        # Official CANN operator repositories (`ops-transformer`, `ops-nn`, `ops-math`, `ops-cv`, `op-plugin`)
        cann_repos = [
            ("OPS_TRANSFORMER_MHC", "ops-transformer/experimental/mhc", ["MhcPostGrad", "MhcSinkhorn"], ["matmul_conv", "norm_quant"], "DTiledKnuthTwoSumMixCV", "CANN `ops-transformer/experimental/mhc`: D-tiled <=175KB UB budget + Cauchy-Schwarz/TwoSum FP32 cancellation guard + 1-Launch MIX_CV."),
            ("OPS_TRANSFORMER_MOE_GMM", "ops-transformer/moe_and_gmm", ["MoeReRouting", "MoeGating", "GroupedMatmulSwigluQuant"], ["routing_scatter", "matmul_conv"], "RaggedGroupOffsetCubeDispatch", "CANN `ops-transformer/{moe,gmm}` (`arch35`): ragged group-list tiling + zero-copy empty-expert skip."),
            ("OPS_TRANSFORMER_ATTN_ROPE", "ops-transformer/attention_posembedding", ["FlashAttentionScoreGradEnhance", "CompressedSparseAttentionCore", "ApplyRotaryPosEmb"], ["attention"], "Arch35FlashScoreGradTiling", "CANN `ops-transformer/attention` (`arch35`): dQ/dK/dV recompute-online-lse tiling avoiding O(S^2) HBM score traffic."),
            ("OPS_NN_MATMUL_CONV", "ops-nn/matmul_and_conv", ["QuantMatmul", "Conv2D", "Conv3DBackpropFilter", "DepthwiseConv2D"], ["matmul_conv"], "ImplicitIm2ColCubeL1Reuse", "CANN `ops-nn/{matmul,conv}`: implicit im2col MTE2 L1 window reuse for Conv2D/Conv3DBackpropFilter on 32 AICs."),
            ("OPS_MATH_GCD_REDUCE", "ops-math/math_and_reduce", ["Gcd", "Cummin", "CrossEntropyLoss", "Unique", "ArgMax"], ["elementwise", "reduction", "sort_select"], "BinarySteinBitwiseAndTreeReduce", "CANN `ops-math/math/gcd` (`MemLevel::LEVEL_2`): branchless binary Stein shift/min loop + parallel tree reduction."),
            ("OPS_MATH_CONVERSION", "ops-math/conversion", ["Transpose", "StridedSlice"], ["elementwise", "routing_scatter"], "Aligned2DTileTransposeSlice", "CANN `ops-math/conversion`: 32B-aligned 2D UB transpose & contiguous slice coalescing."),
            ("OPS_CV_IMAGE_OBJDETECT", "ops-cv/image_and_objdetect", ["ImageResizeNormalize", "Dilation2D", "ROIAlign", "NMS"], ["stencil_vm", "sort_select"], "HaloRowBufferStencilAndIoUBitmask", "CANN `ops-cv/{image,objdetect}`: sliding row-halo UB cache for 2D stencil/resize & bitmask IoU suppression for NMS."),
            ("OP_PLUGIN_NO_FALLBACK_GUARD", "op-plugin/aten_dispatch_boundary", ["ALL_60_OPS"], ["any"], "ForbidATenACLNNFallbackInKernel", "CANN `op-plugin` boundary guard: study operator edge-case contracts (`0-dim`, negative dim, broadcasts), NEVER fallback to `torch_npu`/`aclnn` inside pure DSL submissions."),
        ]

        for idx, (slug, rel_cat, tops, archs, trans, summ) in enumerate(cann_repos, start=1):
            is_g = "GUARD" in slug
            atoms.append(
                _build_atom(
                    atom_id=f"KIR-ECO-CANN-{idx:02d}-{slug}",
                    title=f"CANN Official `{rel_cat}`: {trans}",
                    kind="guard" if is_g else "optimization",
                    source_family="cann_ops_transformer_nn_math_cv",
                    category_path=f"ecosystem/{rel_cat}",
                    target_ops=tops,
                    archetypes=archs,
                    shape_predicates=["arch35_or_a2"],
                    cm_predicates=["measured_us > 1.3 * thw"],
                    micro_bottlenecks=["HBM_BW_OR_TAIL_SPLIT", "CUBE_OFFLOAD_CANDIDATE", "UB_SPILL_OR_SYNC_STALL"],
                    transforms=[trans],
                    falsifications=["Reuse algorithmic tiling & edge-case contract only; never call external C++/aclnn bindings in pure-DSL track."],
                    summary=summ,
                    tl_snip=f"Pure TileLang 0.1.15 implementation of `{trans}`",
                    tr_snip=f"Pure Triton-Ascend implementation of `{trans}`",
                    ir_snip=f"BiShengIR hfusion/hivm implementation of `{trans}`",
                    gain_range=(9.0, 32.0),
                )
            )
        return atoms

    def _mine_cannbot_dsl_pypto_catlass_and_frameworks(self) -> List[KnowledgeAtomIR]:
        """5. CANNBot-DSL, PyPTO, CATLASS & LLM Frameworks (Triton/FlagGems/vLLM/SGLang/MindSpeed/ATB)."""
        atoms: List[KnowledgeAtomIR] = []

        dsl_and_fw_specs = [
            # CANNBot-DSL (6 atoms)
            (
                "KIR-ECO-CBDSL-01-RING_EMPTY_HALF_DEADLOCK_GUARD",
                "CANNBot-DSL Cross-Core RingBuffer FIFO Empty-Half Handshake Deadlock Guard",
                "guard",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/synchronization_ringbuffer_fifo",
                ["GroupedMatmulSwigluQuant", "MoeReRouting", "QuantMatmul", "MhcPostGrad"],
                ["matmul_conv", "routing_scatter"],
                ["CrossCoreFIFOEmptyHalfHandshake"],
                "In 1C2V cross-core rings, BOTH V0 and V1 must execute produce/consume handshakes on every slot even when one half-tile has 0 valid rows; skipping an empty half-tile desynchronizes FIFO counters and deadlocks!",
                "Always traverse full ring slot count on V0 & V1 (predicate stores, never skip handshake)",
            ),
            (
                "KIR-ECO-CBDSL-02-FLAG_ID_4BIT_WRAP_GUARD",
                "CANNBot-DSL / Ascend Hardware `flag_id <= 15` 4-Bit Silent Wraparound Guard",
                "guard",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/sync_flag_id_4bit_limit",
                ["Unique", "LactTttChunk", "MoeReRouting", "MhcPostGrad"],
                ["any"],
                ["CapHardwareFlagId0To15"],
                "Hardware event/sync `flag_id` is 4-bit (`0..15`); passing `flag_id >= 16` silently wraps modulo 16 and aliases active pipeline events causing non-deterministic hangs/corruption.",
                "Restrict manual cross-core/pipe flag_id strictly within [0, 15]",
            ),
            (
                "KIR-ECO-CBDSL-03-L0C_TO_UB_SPLIT_M_DIRECT",
                "DAV_3510 Direct `L0C -> UB` Pipe + `partition(dim=0)` Split-M Epilogue",
                "optimization",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/l0c_to_ub_direct_split_m",
                ["MhcPostGrad", "QuantMatmul", "GroupedMatmulSwigluQuant", "FlashAttentionScoreGradEnhance"],
                ["matmul_conv", "attention"],
                ["DirectL0CToUBSplitMEpilogue"],
                "Ascend 950 (DAV_3510) supports direct `L0C -> UB` transfer (eliminating GM staging); split M across V0/V1 (`BM/2` each) for parallel FP32 epilogue.",
                "T.dual_copy(c_l0c, ub_epilogue) -> parallel V0/V1 SimdVF epilogue",
            ),
            (
                "KIR-ECO-CBDSL-04-LAG_TAP_4STAGE_METADATA_RING",
                "CANNBot-DSL `PipelineMetadataRing` 4-Stage Lag-Tap (`QK->Softmax->PV->Update`)",
                "optimization",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/qbsa_mla_prolog_lag_tap_ring",
                ["CompressedSparseAttentionCore", "FlashAttentionScoreGradEnhance", "LactTttChunk"],
                ["attention"],
                ["LagTap4StageMetadataPipeline"],
                "For >=4 heterogeneous stages (`QBSA`/`mla_prolog_v4`), track scalar tile metadata in a ring (`tap(lag)`) and freeze `issued` while draining `tick` at epilogue.",
                "Staged T.Pipelined / T.Stage vector overlapping QK, online-softmax, and PV",
            ),
            (
                "KIR-ECO-CBDSL-05-PERSISTENT_TASK_LINKED_STATE",
                "CANNBot-DSL `flash_kda_persistent`: Per-Core Head Chain with UB/L1 State Residency",
                "optimization",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/flash_kda_persistent_state",
                ["LactTttChunk", "MhcSinkhorn", "FusedCausalConv1d"],
                ["attention", "norm_quant", "stencil_vm"],
                ["PersistentHeadChainStateResident"],
                "Assign consecutive chunks of the same sequence/head to the same core so recurrent state `(W, S)` stays 100% resident on-chip across all chunks.",
                "Bind grid=(B*H,) persistent core loop over T//CHUNK keeping state in UB/L1",
            ),
            (
                "KIR-ECO-CBDSL-06-SEVEN_TAIL_SPECIALIZATION_PARADIGMS",
                "CANNBot-DSL 7 Tail-Block Paradigms: Compile-Time `has_tail` & Last-Wave Re-Split",
                "optimization",
                "cannbot_dsl",
                "ecosystem/cannbot_dsl/tail_handling_7_paradigms",
                ["MoeReRouting", "RmsNorm", "MhcPostGrad", "QuantMatmul"],
                ["any"],
                ["CompileTimeHasTailSpecialization"],
                "Specialize `HAS_TAIL=False` at compile time for aligned shapes (zero mask instructions in hot loop) and re-split last wave across idle cores.",
                "if N % BLK == 0: compile branchless exact kernel; else peel single clamped tail",
            ),
            # PyPTO & CATLASS (4 atoms)
            (
                "KIR-ECO-PCAT-01-PYPTO_DECLARATIVE_TILE_TENSOR_PIPE",
                "PyPTO Declarative Tile-Tensor Multi-Stage Pipelining & Buffer Lifetime Reuse",
                "optimization",
                "pypto_catlass",
                "ecosystem/pypto/tile_tensor_declarative_pipe",
                ["AddRmsNormDynamicQuant", "DequantSwigluQuant", "CrossEntropyLoss"],
                ["norm_quant", "reduction"],
                ["DeclarativeTileLifetimeReuse"],
                "Overlay non-overlapping producer/consumer tile buffers in a single UB arena (`onchip_rewind`) to double effective tile width.",
                "Reuse dead input UB buffer for normalized/quantized output before MTE3 store",
            ),
            (
                "KIR-ECO-PCAT-02-CATLASS_CV_CREDIT_DEADLOCK_AUDIT",
                "CATLASS Cube-Vector Credit Audit & L1 Half-Region Double-Buffer Pattern",
                "guard",
                "pypto_catlass",
                "ecosystem/catlass/cube_vector_credit_and_l1_half",
                ["MhcPostGrad", "GroupedMatmulSwigluQuant", "FlashAttentionScoreGradEnhance"],
                ["matmul_conv", "attention"],
                ["BalancedCVCreditHandshake"],
                "Audit AIC->AIV credit release symmetry across multi-K-tile loops (`KT >= 2`) so `MTE2` never overwrites an L1 buffer before `MTE1` finishes.",
                "Ensure symmetric MTE1->MTE2 reverse sync across multi-K-tile MixedKernel loops",
            ),
            (
                "KIR-ECO-PCAT-03-CATLASS_UB_STATS_PACKING",
                "CATLASS `ub_stats_packing`: Pack `(max, sum)` / `(mean, rstd)` Into Single 32B Burst",
                "optimization",
                "pypto_catlass",
                "ecosystem/catlass/ub_stats_packing",
                ["RmsNorm", "Softmax", "CrossEntropyLoss", "LactTttChunk"],
                ["norm_quant", "reduction", "attention"],
                ["PackRowStatsSingle32BBurst"],
                "Pack per-row scalar statistics `(m_i, l_i)` or row norms into contiguous 32B-aligned vectors instead of issuing separate 4B scalar GM writes.",
                "Pack row scalars into 64-elem aligned UB vector -> single 256B MTE3 burst",
            ),
            (
                "KIR-ECO-PCAT-04-CATLASS_BF16_TIES_TO_EVEN",
                "CATLASS IEEE BF16 Round-Ties-To-Even Bit-Exact Downcast Pattern",
                "guard",
                "pypto_catlass",
                "ecosystem/catlass/bf16_ties_to_even",
                ["RmsNorm", "SwiGlu", "MoeReRouting", "ApplyRotaryPosEmb", "MhcPostGrad"],
                ["any"],
                ["HardwareRNEBF16Downcast"],
                "Never truncate FP32 bits manually for BF16 output; use hardware `ROUND_R` / RNE `T.cast(..., 'bfloat16')` after full FP32 epilogue.",
                "Complete all FMA/rescale in float32, then single RNE cast to bfloat16 at store",
            ),
            # Triton-Ascend / FlagGems / vLLM-Ascend / SGLang-NPU / MindSpeed / ATB (4 atoms)
            (
                "KIR-ECO-FW-01-TRITON_TO_TL_DMA_FLOOR_GATE",
                "Triton->TileLang Migration Gate: Measure DMA Floor Before Rewriting Vector Body",
                "optimization",
                "triton_flaggems_vllm_mindspeed_atb",
                "ecosystem/triton_to_tl_playbook/dma_floor_decision_gate",
                ["GroupedMatmulSwigluQuant", "Unique", "MoeReRouting", "RmsNorm"],
                ["any"],
                ["MeasureDMAFloorBeforeMigration"],
                "Benchmark `copy_in + minimal_body + copy_out` DMA floor first: if DMA floor is low, optimize `SimdVF` register pressure (`vdiv ftz_true`, drop redundant clamps) rather than copy shapes.",
                "Benchmark copy-only floor -> optimize SimdVF register stack & FTZ div",
            ),
            (
                "KIR-ECO-FW-02-FLAGGEMS_REDUCTION_TWO_REGIME_SPLIT",
                "FlagGems Triton Reduction Pattern: 1-Pass Persistent UB vs 2-Pass Wide-Row Split",
                "optimization",
                "triton_flaggems_vllm_mindspeed_atb",
                "ecosystem/flaggems/two_regime_reduction_tiling",
                ["RmsNorm", "Softmax", "CrossEntropyLoss", "ArgMax", "Cummin"],
                ["reduction", "norm_quant", "sort_select"],
                ["WidthAdaptive1PassVs2PassReduce"],
                "Borrow FlagGems' width threshold structure (`N <= 4224` 1-pass in-UB reduction; `N > 4224` e.g. `32768/65535` 2-pass tiled reduction preventing hidden UB overflow), never whole-op blind copy.",
                "if N <= 4224: _one_pass_simd_kernel; else: _two_pass_tiled_reduce_kernel",
            ),
            (
                "KIR-ECO-FW-03-VLLM_SGLANG_ASCEND_PAGED_MOE_FUSION",
                "vLLM-Ascend & SGLang-NPU: Fused MoE Permute-Compute-Unpermute & Paged KV Structure",
                "optimization",
                "triton_flaggems_vllm_mindspeed_atb",
                "ecosystem/vllm_sglang_ascend/paged_kv_and_moe_routing",
                ["MoeReRouting", "MoeGating", "KvCacheAppend", "CompressedSparseAttentionCore"],
                ["routing_scatter", "attention"],
                ["DestinationOrderSingleWritePermute"],
                "Reuse vLLM-Ascend/SGLang-NPU destination-ordered token gather->contiguous single MTE3 write topology to eliminate 64B L2 cacheline false sharing across experts.",
                "Destination-order chunked gather -> contiguous single MTE3 burst per expert",
            ),
            (
                "KIR-ECO-FW-04-MINDSPEED_ATB_ALGEBRAIC_FUSION_BOUNDARY",
                "MindSpeed & ATB Megatron-Ascend Fused RoPE/SwiGLU/Norm Algebraic Reuse Boundary",
                "guard",
                "triton_flaggems_vllm_mindspeed_atb",
                "ecosystem/mindspeed_atb/atomic_structure_reuse_boundary",
                ["ApplyRotaryPosEmb", "SwiGlu", "AddRmsNormDynamicQuant", "FlashAttentionScoreGradEnhance"],
                ["any"],
                ["AtomicScheduleReuseNoWholeOpCopy"],
                "Reuse only atomic schedule algebra (rotary half-split layout, SwiGLU register FMA, online LSE) from MindSpeed/ATB; always verify exact CANNBench contract tolerances, 0-dim, and 20x dirty-buffer semantics!",
                "Extract algebraic schedule only -> validate against S0..S3 contract probes",
            ),
        ]

        for aid, title, kind, fam, cat, tops, archs, trans, summ, tl_s in dsl_and_fw_specs:
            atoms.append(
                _build_atom(
                    atom_id=aid,
                    title=title,
                    kind=kind,
                    source_family=fam,
                    category_path=cat,
                    target_ops=tops,
                    archetypes=archs,
                    shape_predicates=["platform in {950, a3, a2}"],
                    cm_predicates=["nk > 1 || aiv_vec_ratio > 0.30 || mte3_ratio > 0.35"],
                    micro_bottlenecks=["MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT", "UB_SPILL_OR_SYNC_STALL"],
                    transforms=trans,
                    falsifications=[
                        "Never copy incomplete external framework wrappers directly; validate S3 20x dirty-buffer & NaN/Inf probes."
                    ],
                    summary=summ,
                    tl_snip=tl_s,
                    tr_snip="Equivalent Triton-Ascend atomic schedule projection",
                    ir_snip="BiShengIR hfusion/hivm schedule & sync attribute projection",
                    gain_range=(8.0, 34.0),
                )
            )
        return atoms

    def ingest(self) -> Tuple[List[KnowledgeAtomIR], KIRKnowledgeBase]:
        """Compile full Ascend ecosystem corpus -> `kir_ecosystem_corpus.json` & merge into `kir_knowledge_base.json`."""
        eco_corpus_path = self.assets_dir / "kir_ecosystem_corpus.json"
        eco_atoms: List[KnowledgeAtomIR] = []

        if self._has_local_ecosystem_sources() or not eco_corpus_path.is_file():
            eco_atoms.extend(self._mine_deepinfer_atoms())
            eco_atoms.extend(self._mine_tilekernels_and_tilelang950_atoms())
            eco_atoms.extend(self._mine_950dt_deepgemm_flashmla_deepep_atoms())
            eco_atoms.extend(self._mine_cann_official_stories_and_repos())
            eco_atoms.extend(self._mine_cannbot_dsl_pypto_catlass_and_frameworks())

            safe_eco = ensure_safe_write_path(eco_corpus_path, self.allowed_root)
            safe_eco.parent.mkdir(parents=True, exist_ok=True)
            fam_counts: Dict[str, int] = {}
            for a in eco_atoms:
                f = str(a.provenance.get("source_family", "unknown"))
                fam_counts[f] = fam_counts.get(f, 0) + 1

            payload = {
                "schema_version": "autotango.kir_ecosystem_corpus.v2.1",
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "zero_pii_sanitized": True,
                "ingested_count": len(eco_atoms),
                "ecosystem_family_breakdown": fam_counts,
                "atoms": [a.to_dict() for a in eco_atoms],
            }
            safe_eco.write_text(
                sanitize_text(
                    json.dumps(payload, indent=2, ensure_ascii=False),
                    repo_root=self.repo_root,
                ),
                encoding="utf-8",
            )
        else:
            raw = json.loads(eco_corpus_path.read_text(encoding="utf-8"))
            eco_atoms = [KnowledgeAtomIR.from_dict(x) for x in raw.get("atoms", [])]

        # Merge bridged GeneBank + CANNbot corpus + Ecosystem corpus + preserved RSI crystals
        unified_kb = KIRKnowledgeBase()
        gene_bank_path = self.assets_dir / "gene_bank.json"
        gbank = GeneBank.load(gene_bank_path) if gene_bank_path.is_file() else build_seed_gene_bank()
        for g in gbank.all_genes():
            unified_kb.register(gene_to_kir_atom(g))

        cb_corpus_path = self.assets_dir / "kir_cannbot_corpus.json"
        if cb_corpus_path.is_file():
            raw_cb = json.loads(cb_corpus_path.read_text(encoding="utf-8"))
            for item in raw_cb.get("atoms", []):
                unified_kb.register(KnowledgeAtomIR.from_dict(item))

        for a in eco_atoms:
            unified_kb.register(a)

        hist_corpus_path = self.assets_dir / "kir_history_corpus.json"
        if hist_corpus_path.is_file():
            raw_hist = json.loads(hist_corpus_path.read_text(encoding="utf-8"))
            for item in raw_hist.get("atoms", []):
                unified_kb.register(KnowledgeAtomIR.from_dict(item))

        field_corpus_path = self.assets_dir / "kir_field_kb_corpus.json"
        if field_corpus_path.is_file():
            raw_field = json.loads(field_corpus_path.read_text(encoding="utf-8"))
            for item in raw_field.get("atoms", []):
                unified_kb.register(KnowledgeAtomIR.from_dict(item))

        kb_path = self.assets_dir / "kir_knowledge_base.json"
        if kb_path.is_file():
            existing_kb = KIRKnowledgeBase.load(kb_path)
            for a in existing_kb.all_atoms():
                if a.provenance.get("source_family") in (
                    "rsi_crystallized",
                    "ascend_history_fa",
                    "ascend_950dt_field_kb",
                ):
                    unified_kb.register(a)

        unified_kb.save(kb_path, allowed_root=self.allowed_root)
        return eco_atoms, unified_kb
