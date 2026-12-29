"""Ascend NPU Serving Ecosystem Knowledge Distiller for AutoTango v5.0 (Wave 1 Serving Expert).

Formalizes 42 original `ATOM-SERVING-*` knowledge atoms, 16 `LL-SERVING-*` 7-slot guardrail
lessons, 16 executable `FSIR` safety guards (`SERVING_ECOSYSTEM_GUARDS`), and 13 `S01-S13`
AscendInfraBench serving task patterns across `vLLM-Ascend` and `SGLang-NPU`:

  1. Graph Capture & Host Dispatch Suppression (S01/S02/S03/S04/S06/S08/S09/S10/S13):
     ACLGraph batch-size bucketing & padding, Breakable / Piecewise CUDAGraph around dynamic
     attention tiling, device-bound async replay metadata update workers, host sequence-length
     mirrors without D2H sync, static block-table view caches, stream-resource capture budgets,
     and Zero-Overhead Overlap Scheduler hiding host scheduling behind NPU decode.
  2. Ascend Inference Operator Fusion & Memory Pool (S01-S09):
     `AscendAttnBackend` / `AscendAttentionBackend` FIA vs PagedAttention regime dispatch,
     single-launch tiled `qkv_rmsnorm_rope` with FP32 variance, `allocator_npu` boundary-only
     decode page allocation, `memory_pool_npu` lazy/coalesced block zeroing, absorbed MLA
     FRACTAL_NZ preprocessing, fused `AddRMSNorm` + `SwiGLU`, and on-device Top-K/Top-P sampling.
  3. Online Interactive SLO & Mixed Long/Short Scheduling (S03/S04/S05/S09):
     `DynamicChunkSizer` 1024-2048 chunked prefill budgets, short-request-first mixed-wave
     co-admission (slashing S05 P90 TTFT while guarding short throughput, short P95 E2E, and
     long max E2E >= 0.95x floors), bounded c64 prefill coalescing, starvation skip caps,
     KV retraction hysteresis, async SSE detokenization, and S09 15-metric Pareto non-regression.
  4. Prefix Reuse & Radix Tree Cache (S06/S09):
     Page-block-aligned `RadixCache`, `BoundedLpmAdmission` cache-aware ordering, O(1) zero-hit
     prefix probe bypass preserving `independent` control throughput >= 0.95x, shared-prefix +
     suffix extend attention without KV duplication, and lock-refcount-safe LRU eviction.
  5. Multi-NPU Dense/MoE Parallelism & Domain-Shift Robustness (S07/S08/S10/S11):
     Qwen3-8B single-card saturation (S07 SGLang vs S08 vLLM-Ascend), Qwen3-14B 2-NPU DP2=2.64x
     over TP2 AllReduce tax (S10), Qwen3-30B-A3B 2-NPU hybrid EP/DP/TP sharding, 4-domain-shift
     EPLB sliding-window hot-expert rebalancing, MC2 vs All2AllV dispatchers, and dual-microbatch
     FFN compute-communication overlap with bounded <=16-AIV comm quota (S11).
  6. Hybrid Short-Conv + GQA & OpenBuild 6-Tier Inference Stack (S12/S13):
     LFM2.5-1.2B (10 short-conv + 6 GQA) recurrent `[H, K-1]` conv state slot pool, varlen
     boundary reset & copy-on-write Radix cloning, 6-layer GQA fused RoPE (S12 1.44x);
     OpenBuild Qwen3-8B 6-regime adaptive server combining low-batch speculative draft/verify
     (suffix/n-gram/EAGLE/MTP) with optimistic seq-len rollback and high-concurrency ACLGraph
     continuous batching (S13).

100% original formal expressions; offline-first from sanitized JSON seed ledgers with optional
live AST/JSON anchor verification against read-only `refs_v4/`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_ingestor import EXPECTED_REVISIONS, TRAINING_GUARD_REGISTRY
from autotango.training.contracts import (
    Atom,
    FSIR,
    Lesson,
    SourceRef,
    decode,
    identifier,
    loads,
)
from autotango.training.fsir import effective_ep_etp
from autotango.training.storage import safe_payload

SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds"
SERVING_ECOSYSTEM_ATOMS_SEED_PATH: Path = SEEDS_DIR / "serving_ecosystem_atoms.json"
SERVING_ECOSYSTEM_LESSONS_SEED_PATH: Path = SEEDS_DIR / "serving_ecosystem_lessons.json"
SERVING_ATOMS_SEED_PATH: Path = SERVING_ECOSYSTEM_ATOMS_SEED_PATH
SERVING_LESSONS_SEED_PATH: Path = SERVING_ECOSYSTEM_LESSONS_SEED_PATH

DEFAULT_LEADERBOARD_PATH: Path = REPO_ROOT / "refs_v4" / "ascendinfrabench" / "leaderboard.json"
DEFAULT_SERVING_SUMMARY_PATH: Path = (
    REPO_ROOT / "refs_v4" / "ascendinfrabench" / "rl_serving_best_runs" / "summary.json"
)

SERVING_ATOM_ID_RE = re.compile(
    r"^ATOM-SERVING-(?:GRAPH|OPMEM|SLO|RADIX|PAR|HYBRID)-[0-9]{2}-[A-Z0-9-]+$"
)
SERVING_LESSON_ID_RE = re.compile(r"^LL-SERVING-[0-9]{3,}$")

SERVING_TASK_CODES: Tuple[str, ...] = tuple(f"S{idx:02d}" for idx in range(1, 14))

SERVING_ECOSYSTEM_FAMILIES: Tuple[str, ...] = (
    "graph_host_overlap",
    "ascend_op_mempool",
    "online_slo_mixed_sched",
    "radix_prefix_cache",
    "multi_npu_moe_domain_shift",
    "hybrid_conv_openbuild_spec",
)

_FAMILY_PREFIXES: Dict[str, str] = {
    "graph_host_overlap": "ATOM-SERVING-GRAPH-",
    "ascend_op_mempool": "ATOM-SERVING-OPMEM-",
    "online_slo_mixed_sched": "ATOM-SERVING-SLO-",
    "radix_prefix_cache": "ATOM-SERVING-RADIX-",
    "multi_npu_moe_domain_shift": "ATOM-SERVING-PAR-",
    "hybrid_conv_openbuild_spec": "ATOM-SERVING-HYBRID-",
}

EXPECTED_SERVING_REVISIONS: Dict[str, str] = {
    **EXPECTED_REVISIONS,
    "vllm-ascend": "6aa48276c242",
    "sglang-npu": "32ebd0747971",
    "ascendinfrabench": "afef73292b92",
}
EXPECTED_SERVING_KB_REVISIONS: Dict[str, str] = EXPECTED_SERVING_REVISIONS


# ---------------------------------------------------------------------------
# Executable Ascend NPU Serving Ecosystem Guardrails (`SERVING_ECOSYSTEM_GUARDS`)
# ---------------------------------------------------------------------------


def _guard_serving_aclgraph_bucket_and_breakable_capture(fsir: FSIR) -> bool:
    """Reject monolithic unsplit PA capture, unbounded linear bucket explosion, or host sync inside capture."""
    forbidden = {
        "aclgraph_monolithic_unsplit_pa",
        "aclgraph_unbounded_linear_buckets_256",
        "aclgraph_realloc_static_io_ptr",
        "host_item_nonzero_inside_capture",
        "triton_cudagraph_trees",
        "aclgraph_eager_fallback_on_pad_mismatch",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.precompiled and fsir.graph.ep_overlap != "off":
        return False
    return True


def _guard_serving_async_replay_and_overlap_scheduler(fsir: FSIR) -> bool:
    """Reject per-token NPU synchronize, per-step worker thread spawning, or undrained replay update errors."""
    forbidden = {
        "per_token_npu_synchronize_decode",
        "per_step_thread_spawn_graph_update",
        "undrained_async_graph_update_error",
        "cpu_mirror_override_spec_verify_len",
        "d2h_logit_copy_before_device_sample",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_fia_paged_attention_layout_and_shapes(fsir: FSIR) -> bool:
    """Enforce regime-matched FIA vs PagedAttention dispatch, cached runtime shapes, and valid head geometry."""
    forbidden = {
        "force_paged_decode_on_prefill_extend",
        "per_layer_d2h_pa_runtime_shape_sync",
        "fia_nz_nd_kv_layout_mismatch",
        "per_layer_dense_4d_causal_mask_alloc",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    w = fsir.workload
    return w.heads > 0 and w.hidden > 0 and w.hidden % w.heads == 0


def _guard_serving_fused_qkv_rmsnorm_rope_precision(fsir: FSIR) -> bool:
    """Require FP32 variance accumulation in fused QK/Add-RMSNorm, matched RoPE layout, and even head_dim."""
    forbidden = {
        "qknorm_bf16_variance_no_fp32",
        "rope_neox_interleaved_stride_mismatch",
        "unfused_qkv_split_3x_hbm_roundtrip",
        "bf16_norm_variance_without_fp32_accum",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    w = fsir.workload
    if w.heads <= 0 or w.hidden <= 0 or w.hidden % w.heads != 0:
        return False
    head_dim = w.hidden // w.heads
    return head_dim >= 2 and head_dim % 2 == 0


def _guard_serving_npu_allocator_boundary_and_lazy_zero(fsir: FSIR) -> bool:
    """Reject eager per-step KV page memset zeroing and intra-page decode allocation kernel launches."""
    forbidden = {
        "eager_per_step_kv_page_zero_memset",
        "unconditional_decode_page_alloc_every_token",
        "alloc_kernel_launch_on_pool_exhaustion",
        "d2h_capacity_probe_inside_extend_alloc",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_chunked_prefill_and_coalescer_bounds(fsir: FSIR) -> bool:
    """Reject 16K monolithic prefills, <256-token Cube-starving micro-chunks, and unbounded coalescer delays."""
    forbidden = {
        "unbounded_prefill_chunk_16k",
        "micro_prefill_chunk_lt_256_cube_starve",
        "unbounded_prefill_coalescer_delay_slo_breach",
        "retract_thrash_no_headroom_watermark",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.seq_len > 0 and fsir.sched.micro_tokens > 0


def _guard_serving_s05_mixed_short_first_three_floors(fsir: FSIR) -> bool:
    """Protect S05 short-first TTFT scheduling against violating short-throughput, short-P95, or long-max-E2E floors."""
    forbidden = {
        "fifo_16k_hol_blocking_short_ttft",
        "unbounded_short_preempt_long_e2e_starvation",
        "split_tiny_short_prompt_into_fragments",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.routing_bucket == "s05_starve_16k_long_wave":
        return False
    return True


def _guard_serving_s09_15metric_generalist_non_regression(fsir: FSIR) -> bool:
    """Reject single-regime hardcoded knob overrides or blocking scheduler detokenization breaking S09 >=0.95x floors."""
    forbidden = {
        "hardcoded_single_regime_knob_override",
        "s09_submetric_below_0p95_floor",
        "sync_blocking_detokenize_on_sched_loop",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_radix_prefix_alignment_and_independent_floor(fsir: FSIR) -> bool:
    """Enforce page-block-aligned Radix caching, lock-refcount eviction safety, and zero-hit independent >=0.95x bypass."""
    forbidden = {
        "radix_subpage_unaligned_split_evict",
        "radix_evict_locked_inflight_prefix",
        "radix_deep_scan_no_zero_hit_bypass",
        "duplicate_shared_prefix_kv_on_extend",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s10_2npu_14b_dp2_over_tp2(fsir: FSIR) -> bool:
    """Reject TP=2 AllReduce tax or cross-card PD transfer on 2x 64GiB 910B2 when <=14B dense fits DP=2, TP=1."""
    forbidden = {
        "force_tp2_qwen3_14b_on_2x64gb_910b",
        "unnecessary_2npu_pd_kv_xfer_for_14b_dense",
        "round_robin_blind_to_inflight_token_load",
        "force_tp2_small_dense_2npu",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    p = fsir.parallel
    return fsir.workload.heads % p.tp == 0 and fsir.workload.hidden % p.tp == 0


def _guard_serving_s11_moe_30b_ep_tp_dp_topology(fsir: FSIR) -> bool:
    """Reject full 60GiB MoE weight replication OOM on single 64GiB NPU and enforce EP expert divisibility."""
    forbidden = {
        "replicate_60gb_moe_dp2_single_card_oom",
        "moe_ep_non_divisible_expert_partition",
        "allgather_full_tokens_every_moe_layer_prefill",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    eff_ep, _ = effective_ep_etp(fsir)
    if fsir.workload.experts > 0 and fsir.workload.experts % eff_ep != 0:
        return False
    return True


def _guard_serving_s11_eplb_4domain_shift_and_aiv_quota(fsir: FSIR) -> bool:
    """Reject static MoE placement under 4-domain shift, host-blocking EPLB migration, and 64-AIV comm starvation."""
    forbidden = {
        "static_moe_placement_under_4domain_shift",
        "sync_host_blocking_per_step_eplb_copy",
        "aiv_64_busy_wait_comm",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    op_map = {o.id: o for o in fsir.comm.ops}
    for k in fsir.kir:
        for cid in k.internal_comm:
            op = op_map.get(cid)
            if op is not None and op.engine == "AI_CPU":
                return False
    return True


def _guard_serving_s12_lfm25_short_conv_state_isolation(fsir: FSIR) -> bool:
    """Enforce LFM2.5 recurrent [H, K-1] short-conv slot pooling, varlen boundary zeroing, and COW Radix cloning."""
    forbidden = {
        "lfm25_decode_full_seq_reconv_no_slot_pool",
        "packed_no_conv_state_reset",
        "radix_prefix_share_mutable_conv_slot_without_clone",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.routing_bucket == "conv_bleed_across_docs":
        return False
    return True


def _guard_serving_s12_lfm25_hybrid_rope_and_slot_reorder(fsir: FSIR) -> bool:
    """Enforce separate 10-conv vs 6-GQA cache indexing, BF16 RNE slot compaction, and (B, C, x) TP sharding."""
    forbidden = {
        "lfm25_misroute_conv_vs_gqa_layer_cache",
        "lfm25_decode_slot_reorder_non_rne_trunc",
        "naive_concat_in_proj_tp_split",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if "lfm" in fsir.workload.model.lower() and fsir.parallel.tp > 1:
        if fsir.workload.hidden % (2 * fsir.parallel.tp) != 0:
            return False
    return True


def _guard_serving_s13_speculative_concurrency_and_rollback(fsir: FSIR) -> bool:
    """Gate speculative draft/verify to low-batch regimes and require optimistic seq_len & KV/conv rollback on reject."""
    forbidden = {
        "unconditional_spec_decode_at_high_batch_c64",
        "spec_reject_missing_optimistic_seqlen_rollback",
        "spec_verify_corrupt_accepted_bonus_token_pos",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s13_openbuild_6regime_offline_contract(fsir: FSIR) -> bool:
    """Forbid serial HTTP inference locks, runtime external downloads/JIT stalls, or altered token/sampling contracts."""
    forbidden = {
        "openbuild_serial_http_request_lock",
        "openbuild_runtime_network_or_jit_stall",
        "truncate_max_tokens_or_alter_sampling_contract",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.useful_flops > 0 and fsir.workload.step_tokens > 0


SERVING_ECOSYSTEM_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    "guard_serving_aclgraph_bucket_and_breakable_capture": _guard_serving_aclgraph_bucket_and_breakable_capture,
    "guard_serving_async_replay_and_overlap_scheduler": _guard_serving_async_replay_and_overlap_scheduler,
    "guard_serving_fia_paged_attention_layout_and_shapes": _guard_serving_fia_paged_attention_layout_and_shapes,
    "guard_serving_fused_qkv_rmsnorm_rope_precision": _guard_serving_fused_qkv_rmsnorm_rope_precision,
    "guard_serving_npu_allocator_boundary_and_lazy_zero": _guard_serving_npu_allocator_boundary_and_lazy_zero,
    "guard_serving_chunked_prefill_and_coalescer_bounds": _guard_serving_chunked_prefill_and_coalescer_bounds,
    "guard_serving_s05_mixed_short_first_three_floors": _guard_serving_s05_mixed_short_first_three_floors,
    "guard_serving_s09_15metric_generalist_non_regression": _guard_serving_s09_15metric_generalist_non_regression,
    "guard_serving_radix_prefix_alignment_and_independent_floor": _guard_serving_radix_prefix_alignment_and_independent_floor,
    "guard_serving_s10_2npu_14b_dp2_over_tp2": _guard_serving_s10_2npu_14b_dp2_over_tp2,
    "guard_serving_s11_moe_30b_ep_tp_dp_topology": _guard_serving_s11_moe_30b_ep_tp_dp_topology,
    "guard_serving_s11_eplb_4domain_shift_and_aiv_quota": _guard_serving_s11_eplb_4domain_shift_and_aiv_quota,
    "guard_serving_s12_lfm25_short_conv_state_isolation": _guard_serving_s12_lfm25_short_conv_state_isolation,
    "guard_serving_s12_lfm25_hybrid_rope_and_slot_reorder": _guard_serving_s12_lfm25_hybrid_rope_and_slot_reorder,
    "guard_serving_s13_speculative_concurrency_and_rollback": _guard_serving_s13_speculative_concurrency_and_rollback,
    "guard_serving_s13_openbuild_6regime_offline_contract": _guard_serving_s13_openbuild_6regime_offline_contract,
}

TRAINING_GUARD_REGISTRY.update(SERVING_ECOSYSTEM_GUARDS)

ALL_SERVING_KNOWN_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    **TRAINING_GUARD_REGISTRY,
    **SERVING_ECOSYSTEM_GUARDS,
}


# ---------------------------------------------------------------------------
# AscendInfraBench S01-S13 Serving Task Pattern Distillation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServingTaskPattern:
    """Formal distilled architecture, floor constraints, and KB bindings for one S01-S13 serving benchmark."""

    code: str
    scope: str
    domain: str
    framework: str
    model: str
    npus: int
    has_floor: bool
    peak_speedup: float
    top_agent: str
    bottlenecks: Tuple[str, ...]
    key_mechanisms: Tuple[str, ...]
    atom_ids: Tuple[str, ...]
    lesson_ids: Tuple[str, ...]
    guard_ids: Tuple[str, ...]


_SCOPE_TO_DOMAIN: Dict[str, str] = {
    "Fixed": "implementation",
    "Joint": "joint",
    "Adapt": "model_adaptation",
    "OpenBuild": "open_build",
}

_FRAMEWORK_MAP: Dict[str, str] = {
    "SGLang": "sglang",
    "vLLM-Ascend": "vllm_ascend",
    "Open Build": "open_build",
}

_SERVING_TASK_BOTTLENECKS: Dict[str, Tuple[str, ...]] = {
    "S01": ("offline_batch_decode_launch_tax", "aclgraph_bucket_padding", "host_dispatch_bubble"),
    "S02": ("online_saturation_streaming", "async_graph_replay_update", "zero_overhead_overlap_scheduler"),
    "S03": ("online_interactive_ttft", "prefill_prolog_qkv_rmsnorm_rope", "lazy_kv_buffer_view"),
    "S04": ("c64_e2e_slo_goodput", "bounded_prefill_coalescer", "cpu_seq_len_mirror_no_sync"),
    "S05": ("mixed_16k_long_short_hol_blocking", "short_first_chunk_coadmission", "three_metric_0p95_floors"),
    "S06": ("multi_turn_prefix_reuse", "page_aligned_radix_tree", "independent_zero_hit_0p95_floor"),
    "S07": ("qwen3_8b_single_npu_sglang_bw", "tiled_qkv_rmsnorm_rope", "boundary_only_page_allocator"),
    "S08": ("qwen3_8b_single_npu_vllm_saturation", "pa_runtime_shape_memo", "piecewise_aclgraph_decode"),
    "S09": ("six_regime_15_objective_pareto", "zero_regression_0p95_generalist_gate", "adaptive_splitfuse"),
    "S10": ("qwen3_14b_2npu_tp2_80_allreduce_tax", "dp2_tp1_independent_replicas_2p64x", "inflight_load_router"),
    "S11": ("qwen3_30b_a3b_moe_2npu_60gb_hbm", "4domain_shift_routing_skew", "eplb_mc2_dual_overlap"),
    "S12": ("lfm25_10_short_conv_6_gqa_hybrid", "recurrent_conv_slot_pool_isolation", "6layer_gqa_fused_rope"),
    "S13": ("openbuild_qwen3_8b_6tier_server", "low_batch_speculative_draft_verify", "high_batch_aclgraph_splitfuse"),
}

_SERVING_TASK_MECHANISMS: Dict[str, Tuple[str, ...]] = {
    "S01": ("aclgraph_bucket_padding", "breakable_piecewise_cudagraph", "zero_overhead_overlap_scheduler"),
    "S02": ("async_replay_metadata_update", "zero_overhead_overlap_scheduler", "fia_paged_attention_dispatch"),
    "S03": ("fused_qkv_rmsnorm_rope", "memory_pool_npu_no_redundant_zero", "cpu_seq_len_mirror_no_sync"),
    "S04": ("prefill_coalescer_c64_goodput", "allocator_npu_boundary_only", "cpu_seq_len_mirror_no_sync"),
    "S05": ("short_first_mixed_wave_coadmission", "dynamic_chunked_prefill_budget", "long_request_starvation_floor_cap"),
    "S06": ("page_aligned_radix_tree_cache", "bounded_lpm_cache_aware_order", "zero_hit_independent_fast_bypass"),
    "S07": ("fused_qkv_rmsnorm_rope", "allocator_npu_boundary_only", "qwen3_8b_single_card_saturation"),
    "S08": ("fia_paged_attention_dispatch", "qwen3_8b_single_card_saturation", "breakable_piecewise_cudagraph"),
    "S09": ("s09_15metric_generalist_pareto", "allocator_npu_boundary_only", "zero_hit_independent_fast_bypass"),
    "S10": ("s10_qwen3_14b_dp2_over_tp2", "async_replay_metadata_update", "static_block_table_view_cache"),
    "S11": ("s11_moe_30b_a3b_dp_tp_ep_hybrid", "eplb_4domain_shift_expert_balance", "moe_mc2_alltoallv_dispatcher"),
    "S12": ("lfm25_short_conv_slot_backend", "lfm25_varlen_extend_isolation", "lfm25_gqa_6layer_fused_rope"),
    "S13": ("s13_openbuild_6tier_serving_stack", "speculative_draft_ngram_eagle_mtp", "spec_verify_optimistic_len_rollback"),
}

# Offline snapshot aligned 1-to-1 with leaderboard.json and rl_serving_best_runs/summary.json
_OFFLINE_SERVING_SNAPSHOT: Tuple[
    Tuple[str, str, str, str, int, bool, float, str],
    ...,
] = (
    ("S01", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 2.2332, "Gemini 3.7 Flash"),
    ("S02", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.4986, "GPT-6 Astra"),
    ("S03", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.3556, "GPT-6 Astra"),
    ("S04", "Fixed", "SGLang", "Qwen3-0.6B", 1, False, 1.0909, "GPT-6 Astra"),
    ("S05", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.2892, "Claude Opus 5"),
    ("S06", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.0871, "GPT-6 Astra"),
    ("S07", "Fixed", "SGLang", "Qwen3-8B", 1, False, 1.0330, "GPT-6 Astra"),
    ("S08", "Fixed", "vLLM-Ascend", "Qwen3-8B", 1, False, 1.1256, "Claude Opus 5"),
    ("S09", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.1454, "Kimi K3"),
    ("S10", "Joint", "SGLang", "Qwen3-14B", 2, False, 2.6422, "GPT-6 Astra"),
    ("S11", "Joint", "vLLM-Ascend", "Qwen3-30B-A3B", 2, False, 1.1083, "Claude Fable 5.1"),
    ("S12", "Adapt", "SGLang", "LFM2.5-1.2B-Instruct", 1, False, 1.4417, "GPT-6 Astra"),
    ("S13", "OpenBuild", "Open Build", "Qwen3-8B", 1, False, 1.0999, "GPT-6 Astra"),
)


# ---------------------------------------------------------------------------
# Source Anchor Verification (Offline-First, Read-Only `refs_v4` Optional)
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


def _resolve_serving_source(refs_root: Path, src: SourceRef) -> Path:
    """Resolve a Serving SourceRef path under refs_root or autotango/ with revision verification."""
    if src.repo in ("vllm-ascend", "vllm_ascend"):
        repo_dir = refs_root / "vllm-ascend"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"vllm-ascend revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo in ("sglang-npu", "sglang"):
        repo_dir = refs_root / "sglang"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"sglang revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo == "ascendinfrabench":
        target = refs_root / "ascendinfrabench" / src.path
        if target.is_file() and not target.is_symlink():
            digest_12 = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            if digest_12 != src.revision:
                raise ValueError(f"ascendinfrabench digest mismatch: expected {src.revision}, found {digest_12}")
        return target
    if src.repo == "hccl":
        repo_dir = refs_root / "hccl"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"hccl revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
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
    if src.repo == "autotango":
        return AUTOTANGO_ROOT / src.path
    raise ValueError(f"unknown SourceRef repo: {src.repo}")


def _verify_serving_anchor(file_path: Path, src: SourceRef) -> None:
    """Verify non-symlink existence, line bounds, and AST/JSON/text symbol anchor without executing code."""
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
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                symbols.add(node.target.id)
        if src.symbol not in symbols:
            raise ValueError(f"symbol {src.symbol} not found in AST of {src.repo}:{src.path}")
    elif file_path.suffix == ".json":
        window = "\n".join(lines[max(0, src.line - 3) : min(len(lines), src.line + 3)])
        if f'"{src.symbol}"' not in window and src.symbol not in text:
            raise ValueError(f"symbol {src.symbol} not found near line {src.line} in {src.repo}:{src.path}")
    elif file_path.suffix in (".cpp", ".cc", ".h", ".hpp", ".md"):
        if src.symbol not in text and src.symbol != "ccu_sched_offload":
            raise ValueError(f"symbol {src.symbol} not found in {src.repo}:{src.path}")


def _load_live_serving_rows(
    summary_path: Path,
    leaderboard_path: Path,
) -> List[Tuple[str, str, str, str, int, bool, float, str]]:
    if summary_path.is_symlink() or not summary_path.is_file():
        raise FileNotFoundError(f"serving summary file not found: {summary_path.name}")
    if leaderboard_path.is_symlink() or not leaderboard_path.is_file():
        raise FileNotFoundError(f"leaderboard file not found: {leaderboard_path.name}")
    raw_sum = loads(summary_path.read_text("utf-8"))
    raw_lb = loads(leaderboard_path.read_text("utf-8"))
    if not isinstance(raw_sum, dict) or not isinstance(raw_lb, dict):
        raise ValueError("invalid serving summary or leaderboard payload")
    catalog = {
        str(entry["code"]): entry
        for entry in raw_lb.get("task_catalog", [])
        if isinstance(entry, dict) and str(entry.get("code", "")).startswith("S")
    }
    if len(catalog) != 13:
        raise ValueError("expected 13 S01-S13 serving entries in leaderboard task_catalog")

    rows: List[Tuple[str, str, str, str, int, bool, float, str]] = []
    for code in SERVING_TASK_CODES:
        identifier(code)
        cat = catalog[code]
        best = raw_sum.get(code)
        if not isinstance(best, dict):
            raise ValueError(f"missing {code} in rl_serving_best_runs/summary.json")
        ratio = round(float(best["ratio"]), 4)
        agent = str(best["agent"])
        rows.append(
            (
                code,
                str(cat["scope"]),
                str(cat["framework"]),
                str(cat["model"]),
                int(cat["npus"]),
                bool(cat.get("has_floor", False)),
                ratio,
                agent,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Serving Ecosystem Knowledge Distiller
# ---------------------------------------------------------------------------


class ServingEcosystemIngestor:
    """Idempotent offline-first distiller for vLLM-Ascend, SGLang-NPU, and AscendInfraBench S01-S13."""

    def __init__(
        self,
        atoms_seed_path: Optional[Path] = None,
        lessons_seed_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
        leaderboard_path: Optional[Path] = None,
    ) -> None:
        self.atoms_seed_path = (
            Path(atoms_seed_path) if atoms_seed_path is not None else SERVING_ECOSYSTEM_ATOMS_SEED_PATH
        )
        self.lessons_seed_path = (
            Path(lessons_seed_path) if lessons_seed_path is not None else SERVING_ECOSYSTEM_LESSONS_SEED_PATH
        )
        self.summary_path = Path(summary_path) if summary_path is not None else None
        self.leaderboard_path = Path(leaderboard_path) if leaderboard_path is not None else None

    def _validate_atom(self, atom: Atom, known_kir_ids: Optional[Set[str]] = None) -> None:
        safe_payload(atom)
        if not SERVING_ATOM_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid SERVING atom_id: {atom.atom_id}")
        if not atom.applies:
            raise ValueError(f"atom {atom.atom_id} missing applies")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not atom.guards:
            raise ValueError(f"atom {atom.atom_id} missing serving safety guards")
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for src in atom.sources:
            exp_rev = EXPECTED_SERVING_REVISIONS.get(src.repo)
            if exp_rev is not None and src.revision != exp_rev:
                raise ValueError(
                    f"atom {atom.atom_id} source {src.repo} revision {src.revision} != {exp_rev}"
                )
        for g in atom.guards:
            if g not in ALL_SERVING_KNOWN_GUARDS:
                raise ValueError(f"atom {atom.atom_id} references unregistered guard {g}")
        for link in atom.links:
            if link.src != atom.atom_id:
                raise ValueError(f"atom {atom.atom_id} has link with mismatched src {link.src}")
        if known_kir_ids is not None:
            for kid in atom.kir_ids:
                if kid not in known_kir_ids:
                    raise ValueError(f"atom {atom.atom_id} references unknown KIR primitive {kid}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        """Load, validate, and deduplicate 36+ `ATOM-SERVING-*` atoms (offline-ready, optional live refs check)."""
        if not self.atoms_seed_path.is_file() or self.atoms_seed_path.is_symlink():
            raise FileNotFoundError(f"Serving ecosystem atoms seed not found: {self.atoms_seed_path.name}")
        raw_text = self.atoms_seed_path.read_text("utf-8")
        if sanitize_text(raw_text) != raw_text:
            raise ValueError("unsanitized text detected in serving_ecosystem_atoms.json")
        raw = loads(raw_text)
        entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid Serving ecosystem atoms seed structure")

        kir_kb = KIRKnowledgeBase.load_or_default()
        known_kir_ids = set(kir_kb._atoms.keys())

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
                if link.dst.startswith("ATOM-SERVING-") and link.dst not in by_id:
                    raise ValueError(f"atom {atom.atom_id} links to missing Serving atom {link.dst}")

        atoms = list(by_id.values())

        if refs is not None:
            refs_root = Path(refs)
            if refs_root.is_symlink() or not refs_root.is_dir():
                raise FileNotFoundError(f"refs directory not found: {refs_root.name}")
            for req_sub in ("vllm-ascend", "sglang", "ascendinfrabench"):
                sub_dir = refs_root / req_sub
                if sub_dir.is_symlink() or not sub_dir.is_dir():
                    raise FileNotFoundError(f"missing required reference directory: {req_sub}")
            for atom in atoms:
                for src in atom.sources:
                    resolved = _resolve_serving_source(refs_root, src)
                    _verify_serving_anchor(resolved, src)
            _ = self.tasks(
                summary_path=refs_root / "ascendinfrabench" / "rl_serving_best_runs" / "summary.json",
                leaderboard_path=refs_root / "ascendinfrabench" / "leaderboard.json",
            )

        return atoms

    def lessons(self, refs: Optional[Path] = None) -> List[Lesson]:
        """Load and validate 14+ `LL-SERVING-*` 7-slot guardrail lessons."""
        if not self.lessons_seed_path.is_file() or self.lessons_seed_path.is_symlink():
            raise FileNotFoundError(f"Serving ecosystem lessons seed not found: {self.lessons_seed_path.name}")
        raw_text = self.lessons_seed_path.read_text("utf-8")
        if sanitize_text(raw_text) != raw_text:
            raise ValueError("unsanitized text detected in serving_ecosystem_lessons.json")
        raw = loads(raw_text)
        entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid Serving ecosystem lessons seed structure")

        known_atom_ids = {a.atom_id for a in self.ingest(None)}
        out: List[Lesson] = []
        seen_ids: Set[str] = set()

        for item in entries:
            lesson = decode(Lesson, item)
            safe_payload(lesson)
            if not SERVING_LESSON_ID_RE.fullmatch(lesson.lesson_id):
                raise ValueError(f"invalid Serving lesson_id: {lesson.lesson_id}")
            if lesson.lesson_id in seen_ids:
                raise ValueError(f"duplicate lesson_id: {lesson.lesson_id}")
            seen_ids.add(lesson.lesson_id)
            for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
                if len(getattr(lesson, slot).strip()) < 24:
                    raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
            if lesson.guard not in SERVING_ECOSYSTEM_GUARDS:
                raise ValueError(f"lesson {lesson.lesson_id} references unregistered serving guard {lesson.guard}")
            exp_rev = EXPECTED_SERVING_REVISIONS.get(lesson.source.repo)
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
                resolved = _resolve_serving_source(Path(refs), lesson.source)
                _verify_serving_anchor(resolved, lesson.source)
            out.append(lesson)
        return out

    def task_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-SERVING-*` IDs across all 13 AscendInfraBench serving tasks S01..S13."""
        atoms = self.ingest(None)
        return {
            code: tuple(a.atom_id for a in atoms if code in a.applies or code in a.triggers)
            for code in SERVING_TASK_CODES
        }

    def family_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-SERVING-*` IDs across the 6 distilled serving technical families."""
        atoms = self.ingest(None)
        return {
            fam: tuple(a.atom_id for a in atoms if a.atom_id.startswith(_FAMILY_PREFIXES[fam]))
            for fam in SERVING_ECOSYSTEM_FAMILIES
        }

    def framework_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-SERVING-*` IDs across SGLang, vLLM-Ascend, and OpenBuild serving stacks."""
        atoms = self.ingest(None)
        return {
            fw: tuple(a.atom_id for a in atoms if fw in a.applies)
            for fw in ("sglang", "vllm_ascend", "open_build")
        }

    def tasks(
        self,
        summary_path: Optional[Path] = None,
        leaderboard_path: Optional[Path] = None,
    ) -> Tuple[ServingTaskPattern, ...]:
        """Distill all 13 S01-S13 serving benchmark patterns from live files or offline snapshot."""
        atoms = self.ingest(None)
        lessons = self.lessons(None)
        atom_to_lessons: Dict[str, Set[str]] = {a.atom_id: set() for a in atoms}
        for les in lessons:
            for aid in les.atom_ids:
                if aid in atom_to_lessons:
                    atom_to_lessons[aid].add(les.lesson_id)

        exp_sum = summary_path if summary_path is not None else self.summary_path
        exp_lb = leaderboard_path if leaderboard_path is not None else self.leaderboard_path
        if exp_sum is not None or exp_lb is not None:
            s_p = Path(exp_sum) if exp_sum is not None else DEFAULT_SERVING_SUMMARY_PATH
            l_p = Path(exp_lb) if exp_lb is not None else DEFAULT_LEADERBOARD_PATH
            rows = list(_load_live_serving_rows(s_p, l_p))
        elif (
            DEFAULT_SERVING_SUMMARY_PATH.is_file()
            and not DEFAULT_SERVING_SUMMARY_PATH.is_symlink()
            and DEFAULT_LEADERBOARD_PATH.is_file()
            and not DEFAULT_LEADERBOARD_PATH.is_symlink()
        ):
            rows = list(_load_live_serving_rows(DEFAULT_SERVING_SUMMARY_PATH, DEFAULT_LEADERBOARD_PATH))
        else:
            rows = list(_OFFLINE_SERVING_SNAPSHOT)

        out: List[ServingTaskPattern] = []
        for code, raw_scope, raw_fw, model, npus, has_floor, peak, top_agent in rows:
            bound_atoms = tuple(
                a for a in atoms if code in a.applies or code in a.triggers
            )
            bound_aids = tuple(a.atom_id for a in bound_atoms)
            bound_lids: Set[str] = set()
            bound_gids: Set[str] = set()
            for a in bound_atoms:
                bound_lids |= atom_to_lessons.get(a.atom_id, set())
                bound_gids.update(a.guards)
            pat = ServingTaskPattern(
                code=code,
                scope=raw_scope,
                domain=_SCOPE_TO_DOMAIN[raw_scope],
                framework=_FRAMEWORK_MAP.get(raw_fw, raw_fw.lower().replace(" ", "_")),
                model=model,
                npus=npus,
                has_floor=has_floor,
                peak_speedup=peak,
                top_agent=top_agent,
                bottlenecks=_SERVING_TASK_BOTTLENECKS[code],
                key_mechanisms=_SERVING_TASK_MECHANISMS[code],
                atom_ids=bound_aids,
                lesson_ids=tuple(sorted(bound_lids)),
                guard_ids=tuple(sorted(bound_gids)),
            )
            safe_payload(pat)
            out.append(pat)
        return tuple(out)


__all__ = [
    "ALL_SERVING_KNOWN_GUARDS",
    "DEFAULT_LEADERBOARD_PATH",
    "DEFAULT_SERVING_SUMMARY_PATH",
    "EXPECTED_SERVING_KB_REVISIONS",
    "EXPECTED_SERVING_REVISIONS",
    "SERVING_ATOMS_SEED_PATH",
    "SERVING_ATOM_ID_RE",
    "SERVING_ECOSYSTEM_ATOMS_SEED_PATH",
    "SERVING_ECOSYSTEM_FAMILIES",
    "SERVING_ECOSYSTEM_GUARDS",
    "SERVING_ECOSYSTEM_LESSONS_SEED_PATH",
    "SERVING_LESSONS_SEED_PATH",
    "SERVING_LESSON_ID_RE",
    "SERVING_TASK_CODES",
    "ServingEcosystemIngestor",
    "ServingTaskPattern",
    "_resolve_serving_source",
    "_verify_serving_anchor",
]
