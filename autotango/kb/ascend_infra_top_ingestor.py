"""AscendInfraBench Top-Solution Real-910B Technique Distiller for AutoTango v4.4.

Formalizes 8 high-impact real-machine Ascend 910B2 / 950DT pretraining optimizations
into 100% original structured `ATOM-ASCEND-INFRA-*` atoms, `LL-ASCEND-INFRA-*` guardrail
lessons, executable `FSIR` safety guards, and v3 `Tango-KIR` (`kir_atom_ids`) kernel
primitives bridging operator generation with full-stack training:

  1. RoPE `cos/sin` constant caching + full-head-dim zero-copy elision of empty `t_pass`
     `cat` (`_version` / `dtype` / `mscale` / NPU stream invalidation guard) — T01/T02/T03
  2. In-place multi-tensor gradient clipping scaling (`_foreach_mul_` grouped by device/dtype,
     eliminating `multi_tensor_scale` full-gradient temporary copies) — T01/T02/T04
  3. Multi-tensor list-batched fused AdamW (batching compatible params/grads/moments by
     device and dtype to collapse per-parameter ACL dispatch overhead) — T01/T02
  4. Native Ascend large-vocabulary cross-entropy kernel (`npu_vocab_cross_entropy` FP32
     online log-sum-exp + NLL with `TP==1`, `rows<=200000`, `int64` in-range guard) — T01/T04/T05
  5. Cross-TP-rank synchronized `gc.collect()` boundary alignment (`gc.disable()` + aligned
     post-setup promotion to eliminate collective straggler tail jitter) — T02/T04
  6. Megatron DDP `pp_rank > 0` multi-bucket retention fix under `overlap_param_gather`
     (preventing monolithic single-bucket collapse on downstream PP stages) — T04
  7. Training E2E `fast_exit` & deferred ACL/HCCL teardown gated behind a 4-stage durable
     checkpoint `fsync`, rank barrier, and stdio flush safety fence — T01/T03/T04/T05
  8. T06 OpenBuild full-stack co-design: precompiled zero-JIT AscendC/TileLang single-pass
     fused vector kernel (grad clip + FP32 AdamW + RNE BF16 writeback) + float-free uint64
     FNV-1a/SplitMix64 sharded initialization + byte-shuffled parallel `zstd` checkpoint codec,
     bridged into v3 `Tango-KIR` via `KIR_ATOM_IDS_BRIDGE`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT
from autotango.kb.genes import BackendProjection
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
)
from autotango.kb.training_ingestor import EXPECTED_REVISIONS, TRAINING_GUARD_REGISTRY
from autotango.training.contracts import (
    Atom,
    FSIR,
    Lesson,
    SourceRef,
    decode,
    loads,
)
from autotango.training.storage import safe_payload

SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds"
ASCEND_INFRA_TOP_ATOMS_SEED_PATH: Path = SEEDS_DIR / "ascend_infra_top_atoms.json"
ASCEND_INFRA_TOP_LESSONS_SEED_PATH: Path = SEEDS_DIR / "ascend_infra_top_lessons.json"

ASCEND_INFRA_ATOM_ID_RE = re.compile(r"^ATOM-ASCEND-INFRA-[0-9]{2}-[A-Z0-9-]+$")
ASCEND_INFRA_LESSON_ID_RE = re.compile(r"^LL-ASCEND-INFRA-[0-9]{3,}$")
ASCEND_INFRA_KIR_PROVENANCE = "ascend_infra_top"

EXPECTED_ASCEND_INFRA_REVISIONS: Dict[str, str] = {
    **EXPECTED_REVISIONS,
    "ascendinfrabench": "afef73292b92",
}


@dataclass(frozen=True)
class AscendInfraTechniqueSpec:
    """Formal catalogue record linking each distilled 910B technique across v4 FSIR and v3 KIR."""

    index: int
    slug: str
    atom_id: str
    lesson_id: str
    guard_id: str
    target_tasks: Tuple[str, ...]
    kir_atom_ids: Tuple[str, ...]


ASCEND_INFRA_TECHNIQUE_SPECS: Tuple[AscendInfraTechniqueSpec, ...] = (
    AscendInfraTechniqueSpec(
        index=1,
        slug="rope_const_cache_zerocopy_t_pass",
        atom_id="ATOM-ASCEND-INFRA-01-ROPE-CONST-CACHE-ZEROCOPY",
        lesson_id="LL-ASCEND-INFRA-001",
        guard_id="guard_infra_rope_cache_version_and_zerocopy",
        target_tasks=("T01", "T02", "T03"),
        kir_atom_ids=(
            "KIR-ASCEND-INFRA-ROPE-CONST-CACHE-ZEROCOPY",
            "KIR-GENE-G03_CONTRACT_INPLACE_2N_ELISION",
        ),
    ),
    AscendInfraTechniqueSpec(
        index=2,
        slug="inplace_foreach_grad_clip_scale",
        atom_id="ATOM-ASCEND-INFRA-02-INPLACE-FOREACH-GRAD-CLIP-SCALE",
        lesson_id="LL-ASCEND-INFRA-002",
        guard_id="guard_infra_inplace_grad_clip_foreach_scale",
        target_tasks=("T01", "T02", "T04"),
        kir_atom_ids=("KIR-GENE-G03_CONTRACT_INPLACE_2N_ELISION",),
    ),
    AscendInfraTechniqueSpec(
        index=3,
        slug="multi_tensor_batch_fused_adamw",
        atom_id="ATOM-ASCEND-INFRA-03-MULTI-TENSOR-BATCH-FUSED-ADAMW",
        lesson_id="LL-ASCEND-INFRA-003",
        guard_id="guard_infra_multi_tensor_batch_adamw",
        target_tasks=("T01", "T02"),
        kir_atom_ids=("KIR-GENE-G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",),
    ),
    AscendInfraTechniqueSpec(
        index=4,
        slug="npu_vocab_cross_entropy_fp32",
        atom_id="ATOM-ASCEND-INFRA-04-NPU-VOCAB-CROSS-ENTROPY",
        lesson_id="LL-ASCEND-INFRA-004",
        guard_id="guard_infra_npu_vocab_cross_entropy_bounds",
        target_tasks=("T01", "T04", "T05"),
        kir_atom_ids=(
            "KIR-ASCEND-INFRA-VOCAB-CROSS-ENTROPY-FP32",
            "KIR-GENE-G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP",
            "KIR-GENE-AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
        ),
    ),
    AscendInfraTechniqueSpec(
        index=5,
        slug="tp_sync_gc_collect_alignment",
        atom_id="ATOM-ASCEND-INFRA-05-TP-SYNC-GC-COLLECT-ALIGNMENT",
        lesson_id="LL-ASCEND-INFRA-005",
        guard_id="guard_infra_tp_sync_gc_boundary",
        target_tasks=("T02", "T04"),
        kir_atom_ids=(),
    ),
    AscendInfraTechniqueSpec(
        index=6,
        slug="ddp_pp_rank_bucket_prefetch_fix",
        atom_id="ATOM-ASCEND-INFRA-06-DDP-PP-RANK-BUCKET-PREFETCH-FIX",
        lesson_id="LL-ASCEND-INFRA-006",
        guard_id="guard_infra_ddp_pp_overlap_param_gather_bucketing",
        target_tasks=("T04",),
        kir_atom_ids=(),
    ),
    AscendInfraTechniqueSpec(
        index=7,
        slug="e2e_fast_exit_safe_flush",
        atom_id="ATOM-ASCEND-INFRA-07-E2E-FAST-EXIT-SAFE-FLUSH",
        lesson_id="LL-ASCEND-INFRA-007",
        guard_id="guard_infra_e2e_fast_exit_checkpoint_and_log_flush",
        target_tasks=("T01", "T03", "T04", "T05"),
        kir_atom_ids=(),
    ),
    AscendInfraTechniqueSpec(
        index=8,
        slug="t06_fused_vector_adamw_init_zstd_fullstack",
        atom_id="ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK",
        lesson_id="LL-ASCEND-INFRA-008",
        guard_id="guard_infra_t06_fused_adamw_init_zstd_continuity",
        target_tasks=("T06",),
        kir_atom_ids=(
            "KIR-ASCEND-INFRA-FUSED-CLIP-ADAMW-BF16-WRITEBACK",
            "KIR-GENE-G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
            "KIR-GENE-G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
        ),
    ),
)

# Bridge table mapping v4 training Atom IDs -> v3 Tango-KIR kernel primitive IDs (`kir_atom_ids`)
KIR_ATOM_IDS_BRIDGE: Dict[str, Tuple[str, ...]] = {
    spec.atom_id: spec.kir_atom_ids
    for spec in ASCEND_INFRA_TECHNIQUE_SPECS
    if spec.kir_atom_ids
}


# ---------------------------------------------------------------------------
# Executable Ascend 910B2 / 950DT Infrastructure Guardrails
# ---------------------------------------------------------------------------


def _guard_infra_rope_cache_version_and_zerocopy(fsir: FSIR) -> bool:
    """Reject unversioned/cross-stream/inference-mode RoPE caching and invalid odd head widths."""
    forbidden = {
        "rope_global_unversioned_cache",
        "rope_cross_stream_unsafe_cache",
        "rope_inference_tensor_cache_in_train",
        "rope_learned_freqs_frozen_cache",
        "rope_unconditional_empty_t_pass_cat",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    w = fsir.workload
    if w.heads <= 0 or w.hidden <= 0 or w.hidden % w.heads != 0:
        return False
    head_dim = w.hidden // w.heads
    return head_dim >= 2 and head_dim % 2 == 0


def _guard_infra_inplace_grad_clip_foreach_scale(fsir: FSIR) -> bool:
    """Reject out-of-place temporary copy gradient scaling and unsafe ungrouped/non-aliased _foreach_mul_."""
    forbidden = {
        "grad_clip_ephemeral_copy_loop",
        "foreach_mul_mixed_dtype_ungrouped",
        "inplace_clip_distinct_dst_overwrite",
        "foreach_mul_non_floating_grad",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_infra_multi_tensor_batch_adamw(fsir: FSIR) -> bool:
    """Reject per-parameter single-list AdamW loops, ungrouped mixed-dtype batches, and host step syncs."""
    forbidden = {
        "per_param_single_list_fused_adamw",
        "ungrouped_mixed_dtype_fused_adamw",
        "amsgrad_state_arity_mismatch",
        "host_item_step_sync_adamw",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.virtual_optimizer and fsir.sched.optimizer == "muon":
        return False
    return True


def _guard_infra_npu_vocab_cross_entropy_bounds(fsir: FSIR) -> bool:
    """Enforce TP==1, <=200000 token rows, int64 in-range targets, FP32 upcast, and zero label smoothing."""
    passes = set(fsir.graph.passes)
    forbidden = {
        "npu_vocab_ce_with_tp_gt_1",
        "npu_vocab_ce_rows_over_200k_unsplit",
        "npu_vocab_ce_int32_or_oob_target",
        "npu_vocab_ce_bf16_unupcast",
        "npu_vocab_ce_nonzero_label_smoothing",
    }
    if forbidden & passes:
        return False
    if "npu_vocab_cross_entropy_strict_tp1" in passes:
        if fsir.parallel.tp != 1 or fsir.sched.micro_tokens > 200_000:
            return False
    return True


def _guard_infra_tp_sync_gc_boundary(fsir: FSIR) -> bool:
    """Reject asynchronous rank-skewed cyclic GC or per-microbatch Full GC thrashing across TP ranks."""
    forbidden = {
        "async_rank_skewed_auto_gc",
        "per_microbatch_full_gc_collect",
        "rank0_only_gc_collect",
        "negative_manual_gc_interval",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_infra_ddp_pp_overlap_param_gather_bucketing(fsir: FSIR) -> bool:
    """Reject disabling DDP bucketing on pp_rank > 0 when overlap_param_gather prefetching is enabled."""
    passes = set(fsir.graph.passes)
    forbidden = {
        "ddp_disable_bucketing_pp_gt_0_with_param_gather",
        "monolithic_bucket_param_gather_pp_stage",
    }
    if forbidden & passes:
        return False
    if "require_pp_param_gather_buckets" in passes:
        d = fsir.parallel.dp_shard * fsir.parallel.dp_replicate
        if fsir.parallel.pp <= 1 or d <= 1:
            return False
    return True


def _guard_infra_e2e_fast_exit_checkpoint_and_log_flush(fsir: FSIR) -> bool:
    """Require checkpoint fsync+atomic-rename, distributed barrier, and stdio flush before os._exit(0)."""
    forbidden = {
        "fast_exit_before_checkpoint_fsync",
        "fast_exit_without_rank_barrier",
        "fast_exit_unflushed_stdio",
        "async_ckpt_orphaned_on_fast_exit",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_infra_t06_fused_adamw_init_zstd_continuity(fsir: FSIR) -> bool:
    """Enforce zero runtime JIT, RNE BF16 writeback, single-counted tied norm, and lossless zstd step-31 state."""
    forbidden = {
        "runtime_jit_compile_during_benchmark",
        "bf16_truncation_no_rne_writeback",
        "lossy_ckpt_drop_fp32_master_or_moments",
        "double_count_tied_embedding_grad_norm",
        "non_atomic_ckpt_manifest_write",
        "drop_fp32_master_on_rollout_sleep",
        "bf16_master_overwrite_on_ckpt",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.useful_flops > 0 and fsir.workload.step_tokens > 0


ASCEND_INFRA_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    "guard_infra_rope_cache_version_and_zerocopy": _guard_infra_rope_cache_version_and_zerocopy,
    "guard_infra_inplace_grad_clip_foreach_scale": _guard_infra_inplace_grad_clip_foreach_scale,
    "guard_infra_multi_tensor_batch_adamw": _guard_infra_multi_tensor_batch_adamw,
    "guard_infra_npu_vocab_cross_entropy_bounds": _guard_infra_npu_vocab_cross_entropy_bounds,
    "guard_infra_tp_sync_gc_boundary": _guard_infra_tp_sync_gc_boundary,
    "guard_infra_ddp_pp_overlap_param_gather_bucketing": _guard_infra_ddp_pp_overlap_param_gather_bucketing,
    "guard_infra_e2e_fast_exit_checkpoint_and_log_flush": _guard_infra_e2e_fast_exit_checkpoint_and_log_flush,
    "guard_infra_t06_fused_adamw_init_zstd_continuity": _guard_infra_t06_fused_adamw_init_zstd_continuity,
}

TRAINING_GUARD_REGISTRY.update(ASCEND_INFRA_GUARDS)


# ---------------------------------------------------------------------------
# v3 Tango-KIR Kernel Primitives Bridge (`kir_atom_ids` <-> v4 Training Atoms)
# ---------------------------------------------------------------------------


def _make_kir_projections(
    transforms: Sequence[str],
    tl_code: str,
    tr_code: str,
    ir_code: str,
) -> Dict[str, BackendProjection]:
    prims = list(transforms)
    return {
        "tilelang": BackendProjection(
            backend="tilelang",
            primitives=prims,
            code_snippet=tl_code,
            compiler_flags=["TL-only", "T.SimdVF", "--precompile-aot-zero-jit"],
        ),
        "triton": BackendProjection(
            backend="triton",
            primitives=prims,
            code_snippet=tr_code,
            compiler_flags=["num_warps=1", "multibuffer=True"],
        ),
        "ascend_npu_ir": BackendProjection(
            backend="ascend_npu_ir",
            primitives=prims,
            code_snippet=ir_code,
            compiler_flags=["--hivm-core-type=AIV", "--enable-ub-double-buffer=true"],
        ),
    }


def build_ascend_infra_kir_atoms() -> Tuple[KnowledgeAtomIR, ...]:
    """Build formal v3 Tango-KIR kernel primitives bridged by v4 `ATOM-ASCEND-INFRA-*` atoms."""
    return (
        KnowledgeAtomIR(
            atom_id="KIR-ASCEND-INFRA-FUSED-CLIP-ADAMW-BF16-WRITEBACK",
            title="Single-Pass UB-Double-Buffered Clip + FP32 AdamW + RNE BF16 Shard Writeback",
            kind="optimization",
            provenance={
                "source_family": ASCEND_INFRA_KIR_PROVENANCE,
                "category_path": "autotango/kb/ascend_infra_top/t06_fused_clip_adamw_bf16",
                "target_ops": ["FusedClipAdamWBF16Writeback", "AdamW", "ApplyFusedAdamWV2"],
                "bridged_v4_atom_id": "ATOM-ASCEND-INFRA-08-T06-FUSED-ADAMW-CLIP-INIT-ZSTD-FULLSTACK",
                "family": "kernel_fusion",
            },
            semantic_signature=SemanticSignature(
                compute_archetypes=["elementwise", "norm_quant", "any"],
                shape_predicates=["numel_aligned_64", "ub_footprint_le_220kb", "precompiled_aot=true"],
                platforms=["a2", "a3", "950"],
            ),
            bottleneck_trigger=BottleneckTrigger(
                cost_model_predicates=["nk >= 3 && mte2_ratio > 0.55", "mte3_ratio > 0.45"],
                microscope_bottlenecks=["MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
            ),
            canonical_transforms=[
                "SinglePassClipAdamWBF16Writeback",
                "PipeDoubleBuffer(MTE2,VEC,MTE3)",
                "RoundToNearestEvenBF16Emit",
            ],
            falsification_boundary=[
                "Falsified if runtime JIT compiler is invoked inside timed training window.",
                "Falsified if BF16 output uses bit truncation instead of round-to-nearest-even (RNE).",
                "Falsified if tied embedding and lm_head coordinates are counted twice in pre-clip L2 norm.",
            ],
            principle_summary=(
                "Fuse gradient clip scaling, FP32 first/second moment updates, bias-corrected decoupled "
                "weight decay, FP32 master update, and RNE BF16 parameter shard emission into one "
                "precompiled UB-ping-pong AIV vector kernel so 4x FP32 optimizer arrays stream across "
                "HBM exactly once per update with zero runtime JIT latency."
            ),
            projections=_make_kir_projections(
                transforms=(
                    "SinglePassClipAdamWBF16Writeback",
                    "PipeDoubleBuffer(MTE2,VEC,MTE3)",
                ),
                tl_code=(
                    "with T.Kernel(aiv_cores, is_npu=True) as (cid, _):\n"
                    "    for tile in T.Pipelined(num_tiles, num_stages=2):\n"
                    "        T.copy(g_gm[base:end], g_ub); T.copy(p32_gm[base:end], p_ub)\n"
                    "        T.copy(m_gm[base:end], m_ub); T.copy(v_gm[base:end], v_ub)\n"
                    "        # g_scaled = clip_coef * g_ub; update m_ub, v_ub, p_ub in FP32; RNE -> p16_ub\n"
                    "        T.copy(p_ub, p32_gm[base:end]); T.copy(p16_ub, p16_gm[base:end])"
                ),
                tr_code=(
                    "g = tl.load(g_ptr + offs, mask=m) * clip_coef\n"
                    "m1 = beta1 * m1 + (1.0 - beta1) * g\n"
                    "v2 = beta2 * v2 + (1.0 - beta2) * g * g\n"
                    "p32 = p32 * (1.0 - lr * wd) - step_size * (m1 / (tl.sqrt(v2) + eps))\n"
                    "tl.store(p32_ptr + offs, p32, mask=m); tl.store(p16_ptr + offs, p32.to(tl.bfloat16), mask=m)"
                ),
                ir_code=(
                    "func.func @fused_clip_adamw_bf16(%p32: memref<?xf32>, %g32: memref<?xf32>, "
                    "%m32: memref<?xf32>, %v32: memref<?xf32>, %p16: memref<?xbf16>) "
                    "attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}"
                ),
            ),
            posterior=AtomPosterior(
                alpha=9.0,
                beta=1.0,
                wins=8,
                trials=8,
                expected_gain_range_pct=(25.0, 58.0),
                evidence_ops=["FusedClipAdamWBF16Writeback", "ApplyFusedAdamWV2"],
            ),
        ),
        KnowledgeAtomIR(
            atom_id="KIR-ASCEND-INFRA-ROPE-CONST-CACHE-ZEROCOPY",
            title="Version/Stream-Guarded RoPE Factor Cache & Full-Width Zero-Copy Bypass",
            kind="optimization",
            provenance={
                "source_family": ASCEND_INFRA_KIR_PROVENANCE,
                "category_path": "autotango/kb/ascend_infra_top/rope_const_cache_zerocopy",
                "target_ops": ["RotaryPosEmb", "ApplyRotaryPosEmbBshd", "RoPE"],
                "bridged_v4_atom_id": "ATOM-ASCEND-INFRA-01-ROPE-CONST-CACHE-ZEROCOPY",
                "family": "memory_elision",
            },
            semantic_signature=SemanticSignature(
                compute_archetypes=["elementwise", "attention", "any"],
                shape_predicates=["rot_dim == head_dim", "freqs.requires_grad == false"],
                platforms=["a2", "a3", "950"],
            ),
            bottleneck_trigger=BottleneckTrigger(
                cost_model_predicates=["nk > 1 && task_duration_us <= 25.0"],
                microscope_bottlenecks=["LAUNCH_TAX_BOUND", "MULTI_KERNEL_CHAIN"],
            ),
            canonical_transforms=[
                "VersionedRoPECacheZeroCopyBypass",
                "InPlaceAliasElision",
            ],
            falsification_boundary=[
                "Falsified when rotary frequencies require gradients or mutate in-place without _version check.",
                "Falsified when cached factors are read on a different NPU stream or captured under inference_mode.",
            ],
            principle_summary=(
                "Cache scaled rotary (cos, sin) tensors locally under a (_version, dtype, mscale, stream) "
                "validity tuple and skip tail slicing plus empty torch.cat whenever rot_dim == head_dim, "
                "eliminating per-layer trig kernels and backward slice-concat copies."
            ),
            projections=_make_kir_projections(
                transforms=("VersionedRoPECacheZeroCopyBypass", "InPlaceAliasElision"),
                tl_code=(
                    "# Precomputed stream-local cos_gm/sin_gm; zero t_pass slice/cat when rot_dim == D\n"
                    "with T.Kernel(grid, is_npu=True) as (cid, _):\n"
                    "    T.copy(x_gm[cid, :], x_ub); T.copy(cos_gm[pos, :], c_ub); T.copy(sin_gm[pos, :], s_ub)"
                ),
                tr_code=(
                    "# Reuse version-guarded (cos, sin); write full head_dim directly without tail cat\n"
                    "y0 = x0 * cos - x1 * sin; y1 = x1 * cos + x0 * sin"
                ),
                ir_code=(
                    "func.func @rope_full_head_zerocopy(%x: memref<?x?xbf16>, %cos: memref<?x?xbf16>, "
                    "%sin: memref<?x?xbf16>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}"
                ),
            ),
            posterior=AtomPosterior(
                alpha=7.0,
                beta=1.0,
                wins=6,
                trials=6,
                expected_gain_range_pct=(6.0, 18.0),
                evidence_ops=["ApplyRotaryPosEmbBshd", "RotaryPosEmb"],
            ),
        ),
        KnowledgeAtomIR(
            atom_id="KIR-ASCEND-INFRA-VOCAB-CROSS-ENTROPY-FP32",
            title="Unsharded TP=1 FP32 Online LogSumExp Native Vocab Cross-Entropy",
            kind="optimization",
            provenance={
                "source_family": ASCEND_INFRA_KIR_PROVENANCE,
                "category_path": "autotango/kb/ascend_infra_top/npu_vocab_cross_entropy",
                "target_ops": ["VocabCrossEntropy", "NpuCrossEntropyLoss", "CrossEntropyLoss"],
                "bridged_v4_atom_id": "ATOM-ASCEND-INFRA-04-NPU-VOCAB-CROSS-ENTROPY",
                "family": "precision_reduction",
            },
            semantic_signature=SemanticSignature(
                compute_archetypes=["reduction", "elementwise", "any"],
                shape_predicates=["tp_world_size == 1", "0 < rows <= 200000", "target_dtype == int64"],
                platforms=["a2", "a3", "950"],
            ),
            bottleneck_trigger=BottleneckTrigger(
                cost_model_predicates=["vocab_size >= 32000 && mte2_ratio > 0.50"],
                microscope_bottlenecks=["HBM_BW_OR_TAIL_SPLIT", "MULTI_KERNEL_CHAIN"],
            ),
            canonical_transforms=[
                "OnlineFP32VocabLogSumExpNLL",
                "FP32UpcastBeforeArith",
                "ElideIntermediateGM",
            ],
            falsification_boundary=[
                "Falsified if TP > 1 (sharded vocabulary requires distributed vocab_parallel_cross_entropy).",
                "Falsified if flattened token rows > 200000, target is not int64 in [0, V), or label_smoothing != 0.",
            ],
            principle_summary=(
                "Replace multi-pass eager max/sub/exp/sum/log/gather vocabulary loss chains on TP==1 "
                "models with FP32-upcast online log-sum-exp + NLL reduction, eliminating multiple "
                "full [N, V] intermediate HBM allocations while enforcing CANN row/index bounds."
            ),
            projections=_make_kir_projections(
                transforms=("OnlineFP32VocabLogSumExpNLL", "FP32UpcastBeforeArith"),
                tl_code=(
                    "# Gate: tp == 1 and 0 < rows <= 200000 and int64 target in [0, V) and smoothing == 0\n"
                    "with T.Kernel(rows, is_npu=True) as (r, _):\n"
                    "    # Stream V chunks in FP32 UB: running rmax, rsumexp, and target logit x_t"
                ),
                tr_code=(
                    "rmax = -float('inf'); rsum = 0.0\n"
                    "for v0 in range(0, V, BLOCK_V):\n"
                    "    x = tl.load(logits_ptr + r * V + v0 + offs, mask=m).to(tl.float32)\n"
                    "    bmax = tl.max(x, 0); nmax = tl.maximum(rmax, bmax)\n"
                    "    rsum = rsum * tl.exp(rmax - nmax) + tl.sum(tl.exp(x - nmax), 0); rmax = nmax"
                ),
                ir_code=(
                    "func.func @vocab_cross_entropy_fp32(%logits: memref<?x?xf32>, %target: memref<?xi64>, "
                    "%loss: memref<?xf32>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}"
                ),
            ),
            posterior=AtomPosterior(
                alpha=8.0,
                beta=1.0,
                wins=7,
                trials=7,
                expected_gain_range_pct=(12.0, 32.0),
                evidence_ops=["VocabCrossEntropy", "CrossEntropyLoss"],
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Source Anchor Verification (Offline-First, Live `refs_v4` Optional)
# ---------------------------------------------------------------------------


def _read_repo_revision(repo_dir: Path) -> Optional[str]:
    git_dir = repo_dir / ".git"
    if not git_dir.is_dir():
        return None
    try:
        head = (git_dir / "HEAD").read_text("utf-8").strip()
        if head.startswith("ref: "):
            ref_file = git_dir / head[5:].strip()
            if ref_file.is_file():
                return ref_file.read_text("utf-8").strip()[:12]
        elif len(head) >= 12:
            return head[:12]
    except OSError:
        return None
    return None


def _resolve_infra_top_source(refs_root: Path, src: SourceRef) -> Path:
    if src.repo == "mindspeed":
        repo_dir = refs_root / "MindSpeed"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"MindSpeed revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / "mindspeed" / src.path
    if src.repo == "torchtitan_npu":
        repo_dir = refs_root / "torchtitan-npu"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"torchtitan-npu revision mismatch: expected {src.revision}, found {rev}")
        if src.path.startswith(("docs/", "torchtitan_npu_recipes/")):
            return repo_dir / src.path
        return repo_dir / "torchtitan_npu" / src.path
    if src.repo == "hccl":
        repo_dir = refs_root / "hccl"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"hccl revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo == "ascendinfrabench":
        target = refs_root / "ascendinfrabench" / src.path
        if target.is_file() and not target.is_symlink():
            digest_12 = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            if digest_12 != src.revision:
                raise ValueError(f"ascendinfrabench digest mismatch: expected {src.revision}, found {digest_12}")
        return target
    if src.repo == "autotango":
        return AUTOTANGO_ROOT / src.path
    raise ValueError(f"unknown SourceRef repo: {src.repo}")


def _verify_infra_top_anchor(file_path: Path, src: SourceRef) -> None:
    if file_path.is_symlink() or not file_path.is_file():
        raise FileNotFoundError(f"missing source anchor file for {src.repo}:{src.path}")
    text = file_path.read_text("utf-8", errors="replace")
    lines = text.splitlines()
    if src.line < 1 or src.line > max(1, len(lines)):
        raise ValueError(f"source line {src.line} out of bounds in {src.repo}:{src.path}")

    if file_path.suffix == ".py":
        tree = ast.parse(text)
        symbols: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        symbols.add(tgt.id)
        if src.symbol not in symbols:
            raise ValueError(f"symbol {src.symbol} not found in AST of {src.repo}:{src.path}")
    elif file_path.suffix == ".json":
        window = "\n".join(lines[max(0, src.line - 3) : min(len(lines), src.line + 3)])
        if f'"{src.symbol}"' not in window and src.symbol not in text:
            raise ValueError(f"symbol {src.symbol} not found near line {src.line} in {src.repo}:{src.path}")


class AscendInfraTopIngestor:
    """Idempotent offline-first distiller for the 8 real-910B AscendInfraBench Top techniques."""

    def __init__(
        self,
        atoms_seed_path: Optional[Path] = None,
        lessons_seed_path: Optional[Path] = None,
    ) -> None:
        self.atoms_seed_path = (
            Path(atoms_seed_path) if atoms_seed_path is not None else ASCEND_INFRA_TOP_ATOMS_SEED_PATH
        )
        self.lessons_seed_path = (
            Path(lessons_seed_path) if lessons_seed_path is not None else ASCEND_INFRA_TOP_LESSONS_SEED_PATH
        )

    def kir_atoms(self) -> Tuple[KnowledgeAtomIR, ...]:
        """Return v3 Tango-KIR kernel primitives bridged to v4 `ATOM-ASCEND-INFRA-*` atoms."""
        return build_ascend_infra_kir_atoms()

    def kir_atom_ids(self) -> Dict[str, Tuple[str, ...]]:
        """Return formal `ATOM-ASCEND-INFRA-*` -> v3 `Tango-KIR` `kir_atom_ids` mapping."""
        return dict(KIR_ATOM_IDS_BRIDGE)

    def _validate_atom(self, atom: Atom, known_kir_ids: Optional[Set[str]] = None) -> None:
        safe_payload(atom)
        if not ASCEND_INFRA_ATOM_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid ASCEND-INFRA atom_id: {atom.atom_id}")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not atom.guards:
            raise ValueError(f"atom {atom.atom_id} missing Ascend safety guards")
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for src in atom.sources:
            exp_rev = EXPECTED_ASCEND_INFRA_REVISIONS.get(src.repo)
            if exp_rev is not None and src.revision != exp_rev:
                raise ValueError(f"atom {atom.atom_id} source {src.repo} revision {src.revision} != {exp_rev}")
        for g in atom.guards:
            if g not in TRAINING_GUARD_REGISTRY:
                raise ValueError(f"atom {atom.atom_id} references unregistered guard {g}")
        for link in atom.links:
            if link.src != atom.atom_id:
                raise ValueError(f"atom {atom.atom_id} has link with mismatched src {link.src}")
        if known_kir_ids is not None:
            for kid in atom.kir_ids:
                if kid not in known_kir_ids:
                    raise ValueError(f"atom {atom.atom_id} references unknown KIR primitive {kid}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        """Load, validate, and deduplicate all `ATOM-ASCEND-INFRA-*` training atoms."""
        if not self.atoms_seed_path.is_file() or self.atoms_seed_path.is_symlink():
            raise FileNotFoundError(f"AscendInfraTop atoms seed not found: {self.atoms_seed_path.name}")
        raw = loads(self.atoms_seed_path.read_text("utf-8"))
        entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid AscendInfraTop atoms seed structure")

        kir_kb = KIRKnowledgeBase.load_or_default()
        known_kir_ids = set(kir_kb._atoms.keys()) | {k.atom_id for k in self.kir_atoms()}

        by_id: Dict[str, Atom] = {}
        by_sig: Dict[Tuple[str, Tuple[Tuple[str, str, str], ...], Tuple[Tuple[str, str], ...]], str] = {}

        for item in entries:
            atom = decode(Atom, item)
            self._validate_atom(atom, known_kir_ids=known_kir_ids)
            src_sig = tuple(sorted((s.repo, s.path, s.symbol) for s in atom.sources))
            edit_sig = tuple((e.field, repr(e.after)) for e in atom.edits)
            sem_key = (atom.layer, src_sig, edit_sig)
            if atom.atom_id in by_id or sem_key in by_sig:
                continue
            by_id[atom.atom_id] = atom
            by_sig[sem_key] = atom.atom_id

        for atom in by_id.values():
            for link in atom.links:
                if link.dst.startswith("ATOM-ASCEND-INFRA-") and link.dst not in by_id:
                    raise ValueError(f"atom {atom.atom_id} links to missing AscendInfra atom {link.dst}")

        atoms = list(by_id.values())

        if refs is not None:
            refs_root = Path(refs)
            if refs_root.is_symlink() or not refs_root.is_dir():
                raise FileNotFoundError(f"refs directory not found: {refs_root.name}")
            for req_sub in ("MindSpeed", "ascendinfrabench"):
                sub_dir = refs_root / req_sub
                if sub_dir.is_symlink() or not sub_dir.is_dir():
                    raise FileNotFoundError(f"missing required reference directory: {req_sub}")
            for atom in atoms:
                for src in atom.sources:
                    resolved = _resolve_infra_top_source(refs_root, src)
                    _verify_infra_top_anchor(resolved, src)

        return atoms

    def lessons(self, refs: Optional[Path] = None) -> List[Lesson]:
        """Load and validate all `LL-ASCEND-INFRA-*` 910B/950DT guardrail lessons."""
        if not self.lessons_seed_path.is_file() or self.lessons_seed_path.is_symlink():
            raise FileNotFoundError(f"AscendInfraTop lessons seed not found: {self.lessons_seed_path.name}")
        raw = loads(self.lessons_seed_path.read_text("utf-8"))
        entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid AscendInfraTop lessons seed structure")

        known_atom_ids = {a.atom_id for a in self.ingest(None)}
        out: List[Lesson] = []
        seen_ids: Set[str] = set()

        for item in entries:
            lesson = decode(Lesson, item)
            safe_payload(lesson)
            if not ASCEND_INFRA_LESSON_ID_RE.fullmatch(lesson.lesson_id):
                raise ValueError(f"invalid AscendInfra lesson_id: {lesson.lesson_id}")
            if lesson.lesson_id in seen_ids:
                raise ValueError(f"duplicate lesson_id: {lesson.lesson_id}")
            seen_ids.add(lesson.lesson_id)
            for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
                if len(getattr(lesson, slot).strip()) < 20:
                    raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
            if lesson.guard not in TRAINING_GUARD_REGISTRY:
                raise ValueError(f"lesson {lesson.lesson_id} references unregistered guard {lesson.guard}")
            exp_rev = EXPECTED_ASCEND_INFRA_REVISIONS.get(lesson.source.repo)
            if exp_rev is not None and lesson.source.revision != exp_rev:
                raise ValueError(
                    f"lesson {lesson.lesson_id} source {lesson.source.repo} revision "
                    f"{lesson.source.revision} != {exp_rev}"
                )
            if lesson.status == "validated":
                if not lesson.evidence_ids:
                    raise ValueError(f"validated lesson {lesson.lesson_id} requires evidence_ids")
                if not lesson.atom_ids:
                    raise ValueError(f"validated lesson {lesson.lesson_id} requires bound atom_ids")
            for aid in lesson.atom_ids:
                if aid not in known_atom_ids:
                    raise ValueError(f"lesson {lesson.lesson_id} binds unknown atom_id {aid}")
            if refs is not None:
                resolved = _resolve_infra_top_source(Path(refs), lesson.source)
                _verify_infra_top_anchor(resolved, lesson.source)
            out.append(lesson)
        return out

    def task_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-ASCEND-INFRA-*` IDs by AscendInfraBench pretraining task T01..T06."""
        atoms = self.ingest(None)
        return {
            code: tuple(
                a.atom_id for a in atoms if code in a.applies or code in a.triggers
            )
            for code in ("T01", "T02", "T03", "T04", "T05", "T06")
        }


__all__ = [
    "ASCEND_INFRA_ATOM_ID_RE",
    "ASCEND_INFRA_GUARDS",
    "ASCEND_INFRA_KIR_PROVENANCE",
    "ASCEND_INFRA_LESSON_ID_RE",
    "ASCEND_INFRA_TECHNIQUE_SPECS",
    "ASCEND_INFRA_TOP_ATOMS_SEED_PATH",
    "ASCEND_INFRA_TOP_LESSONS_SEED_PATH",
    "AscendInfraTechniqueSpec",
    "AscendInfraTopIngestor",
    "EXPECTED_ASCEND_INFRA_REVISIONS",
    "KIR_ATOM_IDS_BRIDGE",
    "_resolve_infra_top_source",
    "_verify_infra_top_anchor",
    "build_ascend_infra_kir_atoms",
]
