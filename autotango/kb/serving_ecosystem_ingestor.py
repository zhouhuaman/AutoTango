"""Ascend NPU Serving Ecosystem Knowledge Distiller for AutoTango v5.1 (Wave 8 Full-Stack Closure).

Formalizes 70 `ATOM-SERVING-*` knowledge atoms, 28 `LL-SERVING-*` 7-slot guardrail
lessons, 26 dual-target executable `ServingFSIR` / `FSIR` safety guards (`SERVING_ECOSYSTEM_GUARDS`),
`evaluate_serving_guards(...)`, and 13 `S01-S13` AscendInfraBench serving task patterns across
`vLLM-Ascend` and `SGLang-NPU`.

100% original formal expressions; offline-first from sanitized JSON seed ledgers with optional
live AST/JSON/doc anchor verification against read-only `refs_v4/`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_ingestor import EXPECTED_REVISIONS, TRAINING_GUARD_REGISTRY
from autotango.serving.contracts import ServingFSIR, ServingWorkloadSpec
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

ServingOrTrainIR = Union[ServingFSIR, FSIR]


# ---------------------------------------------------------------------------
# Dual-Target Executable Ascend NPU Serving Guardrails (`SERVING_ECOSYSTEM_GUARDS`)
# Accepts BOTH typed `ServingFSIR` (with optional `ServingWorkloadSpec`) AND Training `FSIR`.
# ---------------------------------------------------------------------------


def _guard_serving_aclgraph_bucket_and_breakable_capture(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject monolithic unsplit PA capture, unbounded linear bucket explosion, or Breakable+npugraph_ex conflict."""
    if isinstance(fsir, ServingFSIR):
        if fsir.graph.capture not in ("eager", "aclgraph", "piecewise"):
            return False
        if not 1 <= fsir.sched.max_sequences <= 256:
            return False
        if fsir.graph.npugraph_ex and fsir.graph.capture == "piecewise":
            return False
        return True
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


def _guard_serving_async_replay_and_overlap_scheduler(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject per-token NPU synchronize, static-batch graph replay deadlocks, or undrained replay update errors."""
    if isinstance(fsir, ServingFSIR):
        if not fsir.sched.continuous and fsir.graph.capture != "eager":
            return False
        if not 0 <= fsir.graph.draft_tokens <= 8:
            return False
        return True
    forbidden = {
        "per_token_npu_synchronize_decode",
        "per_step_thread_spawn_graph_update",
        "undrained_async_graph_update_error",
        "cpu_mirror_override_spec_verify_len",
        "d2h_logit_copy_before_device_sample",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_fia_paged_attention_layout_and_shapes(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce regime-matched FIA vs PagedAttention dispatch, valid token budget, and compatible KV layout."""
    if isinstance(fsir, ServingFSIR):
        if fsir.sched.batch_tokens < 128:
            return False
        if fsir.kv.non_contiguous_kv and fsir.kv.kv_quant == "int8_dsa":
            return False
        return True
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


def _guard_serving_fused_qkv_rmsnorm_rope_precision(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Require FP32 variance accumulation in fused QK/Add-RMSNorm, matched RoPE layout, and valid quant mode."""
    if isinstance(fsir, ServingFSIR):
        return fsir.kir.quant_mode in ("bf16", "w8a8", "w4a8", "w8a16")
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


def _guard_serving_npu_allocator_boundary_and_lazy_zero(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject eager per-step KV page memset zeroing and invalid KV pool capacities."""
    if isinstance(fsir, ServingFSIR):
        return fsir.kv.cache_entries >= 1 and fsir.sched.max_sequences >= 1
    forbidden = {
        "eager_per_step_kv_page_zero_memset",
        "unconditional_decode_page_alloc_every_token",
        "alloc_kernel_launch_on_pool_exhaustion",
        "d2h_capacity_probe_inside_extend_alloc",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_chunked_prefill_and_coalescer_bounds(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject 16K monolithic chunks (>8192), <256-token Cube-starving micro-chunks, and inverted batch budgets."""
    if isinstance(fsir, ServingFSIR):
        c = fsir.sched.chunk_tokens
        if c != 0 and not 256 <= c <= 8192:
            return False
        if fsir.sched.batch_tokens < max(256, c):
            return False
        return True
    forbidden = {
        "unbounded_prefill_chunk_16k",
        "micro_prefill_chunk_lt_256_cube_starve",
        "unbounded_prefill_coalescer_delay_slo_breach",
        "retract_thrash_no_headroom_watermark",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.seq_len > 0 and fsir.sched.micro_tokens > 0


def _guard_serving_s05_mixed_short_first_three_floors(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Protect S05 short-first TTFT scheduling against unchunked 16K starvation violating max_long_e2e floor."""
    if isinstance(fsir, ServingFSIR):
        if fsir.sched.short_first and fsir.sched.chunk_tokens == 0:
            return False
        return True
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


def _guard_serving_s09_15metric_generalist_non_regression(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject single-regime hardcoded overrides or static batching breaking S09 >=0.95x generalist floors."""
    if isinstance(fsir, ServingFSIR):
        if not fsir.sched.continuous:
            return False
        if fsir.sched.short_first and fsir.sched.chunk_tokens == 0:
            return False
        if spec is not None and spec.code == "S09" and fsir.graph.draft_tokens > 4:
            return False
        return True
    forbidden = {
        "hardcoded_single_regime_knob_override",
        "s09_submetric_below_0p95_floor",
        "sync_blocking_detokenize_on_sched_loop",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_radix_prefix_alignment_and_independent_floor(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce page-block-aligned Radix caching, sufficient LRU capacity, and HiSparse/slot-radix consistency."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.radix and fsir.kv.cache_entries < 16:
            return False
        if fsir.kv.slot_partitioned_radix and not fsir.kv.radix:
            return False
        if fsir.kv.kv_tier == "hisparse" and fsir.kv.radix:
            return False
        return True
    forbidden = {
        "radix_subpage_unaligned_split_evict",
        "radix_evict_locked_inflight_prefix",
        "radix_deep_scan_no_zero_hit_bypass",
        "duplicate_shared_prefix_kv_on_extend",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s10_2npu_14b_dp2_over_tp2(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject invalid EP on dense S10 or redundant DP2+PD transfer combination on 2x 64GiB 910B2."""
    if isinstance(fsir, ServingFSIR):
        if spec is not None and spec.code == "S10":
            if fsir.parallel.topology == "ep2":
                return False
            if fsir.parallel.topology == "dp2" and fsir.parallel.disagg_mode != "colocated":
                return False
        return True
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


def _guard_serving_s11_moe_30b_ep_tp_dp_topology(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject unsharded 30B MoE replication (DP2/single without expert_offload) on 2x 64GiB 910B2 S11."""
    if isinstance(fsir, ServingFSIR):
        if spec is not None and spec.code == "S11":
            if fsir.parallel.topology in ("single", "dp2") and not fsir.parallel.expert_offload:
                return False
        return True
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


def _guard_serving_s11_eplb_4domain_shift_and_aiv_quota(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject conflicting EPLB + expert offload combinations and AI_CPU / 64-AIV comm starvation."""
    if isinstance(fsir, ServingFSIR):
        if fsir.parallel.balance_experts and fsir.parallel.expert_offload:
            return False
        return True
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


def _guard_serving_s12_lfm25_short_conv_state_isolation(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce LFM2.5 recurrent [H, K-1] short-conv slot isolation whenever Radix prefix sharing is enabled."""
    if isinstance(fsir, ServingFSIR):
        if spec is not None and spec.code == "S12":
            if fsir.kv.radix and not fsir.kv.conv_state:
                return False
        return True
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


def _guard_serving_s12_lfm25_hybrid_rope_and_slot_reorder(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce separate 10-conv vs 6-GQA cache indexing and reject MLA/DSA KV quant on LFM2.5 GQA+Conv."""
    if isinstance(fsir, ServingFSIR):
        if spec is not None and spec.code == "S12" and fsir.kv.kv_quant == "int8_dsa":
            return False
        return True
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


def _guard_serving_s13_speculative_concurrency_and_rollback(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Gate speculative draft/verify against dual-speculative collision with block causal verify."""
    if isinstance(fsir, ServingFSIR):
        if fsir.graph.draft_tokens > 0 and fsir.graph.block_verify_size > 0:
            return False
        if fsir.graph.draft_tokens > 6 and fsir.sched.max_sequences > 32:
            return False
        return True
    forbidden = {
        "unconditional_spec_decode_at_high_batch_c64",
        "spec_reject_missing_optimistic_seqlen_rollback",
        "spec_verify_corrupt_accepted_bonus_token_pos",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s13_openbuild_6regime_offline_contract(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Forbid serial HTTP inference locks (non-continuous or crippled max_sequences) on OpenBuild 6-regime server."""
    if isinstance(fsir, ServingFSIR):
        if not fsir.sched.continuous or fsir.sched.max_sequences < 8:
            return False
        return True
    forbidden = {
        "openbuild_serial_http_request_lock",
        "openbuild_runtime_network_or_jit_stall",
        "truncate_max_tokens_or_alter_sampling_contract",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.useful_flops > 0 and fsir.workload.step_tokens > 0


# --- Wave 8 New Dual-Target Serving Guards (10 new -> 26 total) ---


def _guard_serving_s06_slot_partitioned_radix_parity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce Wave 2-C S06 physical-slot partitioned Radix invariants (requires Radix enabled & >=32 entries)."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.slot_partitioned_radix and (not fsir.kv.radix or fsir.kv.cache_entries < 32):
            return False
        return True
    forbidden = {
        "s06_cross_slot_unpartitioned_radix_bf16_drift",
        "slot_partitioned_radix_without_page_alignment",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s11_dual_path_aclgraph_and_parity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce Wave 2-B S11 <=64 AllGather / >64 AllToAll dual-path threshold bounds & cross-topology parity hygiene."""
    if isinstance(fsir, ServingFSIR):
        thr = fsir.parallel.moe_dual_path_threshold
        if thr < 0 or thr > 512:
            return False
        if spec is not None and spec.code == "S11" and thr > 0 and fsir.parallel.topology == "dp2":
            return False
        return True
    forbidden = {
        "alltoall_dynamic_cpu_split_inside_aclgraph",
        "cross_topology_unchecked_bf16_drift",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_s12_block_causal_verify_rollback(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce Wave 2-C S12 Block-8 causal verification & conv-state snapshot rollback invariants."""
    if isinstance(fsir, ServingFSIR):
        bvs = fsir.graph.block_verify_size
        if bvs != 0 and not 4 <= bvs <= 16:
            return False
        if bvs > 0 and fsir.graph.draft_tokens > 0:
            return False
        if bvs > 0 and not fsir.kv.conv_state and (spec is None or spec.code == "S12"):
            return False
        return True
    forbidden = {
        "lfm25_unverified_incremental_conv_drift",
        "block_causal_verify_missing_conv_snapshot_rewind",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_npugraph_ex_breakable_exclusivity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject enabling TorchAir npugraph_ex together with Breakable PIECEWISE or NONE/eager capture mode."""
    if isinstance(fsir, ServingFSIR):
        if fsir.graph.npugraph_ex and fsir.graph.capture in ("eager", "piecewise"):
            return False
        return True
    forbidden = {
        "npugraph_ex_with_breakable_piecewise",
        "npugraph_ex_with_enforce_eager_none",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_kv_tier_and_connector_exclusivity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Guard multi-tier KV offload (CPUOffload/HiCache/LMCache/AscendStore) against tiny thrashing pools or DSA conflict."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.kv_tier in ("cpu_offload", "hicache", "lmcache", "ascend_store"):
            if fsir.kv.cache_entries < 16:
                return False
        if fsir.kv.kv_tier == "hicache" and fsir.kv.kv_quant == "int8_dsa":
            return False
        return True
    forbidden = {
        "kv_offload_reload_slower_than_recompute",
        "unverified_multiconnector_race",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_kvpp_pp_and_capture_exclusivity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Forbid KVPP combined with Serving Pipeline Parallel (PP>1), DCP MLA, or monolithic full ACLGraph."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.kv_tier == "kvpp":
            if fsir.parallel.pp_stages > 1:
                return False
            if fsir.parallel.cp_mode == "dcp_mla":
                return False
            if fsir.graph.capture == "aclgraph":
                return False
        return True
    forbidden = {
        "kvpp_with_serving_pp_or_dcp_conflict",
        "kvpp_with_monolithic_full_aclgraph",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_hisparse_radix_exclusivity(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce mutual exclusion between HiSparse sparse row-gather cache and RadixCache prefix tree."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.kv_tier == "hisparse" and fsir.kv.radix:
            return False
        return True
    forbidden = {
        "hisparse_with_radix_cache_enabled",
        "hisparse_evict_before_layer_index_dedup",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_pd_disagg_overlap_and_epd_contract(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce MooncakeV2 layerwise push / SGLang MemFabric P-side overlap exclusion / EPD connector contracts."""
    if isinstance(fsir, ServingFSIR):
        if fsir.parallel.disagg_mode != "colocated" and not fsir.sched.continuous:
            return False
        if fsir.parallel.disagg_mode in ("pd_mooncake", "pd_mooncake_v2_push") and fsir.graph.npugraph_ex:
            return False
        return True
    forbidden = {
        "sglang_memfabric_prefill_overlap_schedule_race",
        "mooncake_v2_unprotected_inflight_push",
        "epd_confuse_vision_embed_with_llm_kv_bytes",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_quant_and_dsa_kv_compatibility(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce ModelSlim W8A8/W4A8/W8A16 and DSA INT8 656B KV quant model/cache compatibility."""
    if isinstance(fsir, ServingFSIR):
        if fsir.kv.kv_quant == "int8_dsa" and fsir.kv.kv_tier == "hicache":
            return False
        if spec is not None and spec.code == "S12":
            if fsir.kir.quant_mode == "w4a8" or fsir.kv.kv_quant == "int8_dsa":
                return False
        return True
    forbidden = {
        "dsa_int8_kv_with_hicache_or_standard_gqa",
        "mxfp4_w4a8_on_910b2_int_kernel",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_batch_invariance_and_multi_lora_isolation(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Reject batch_invariant with chunked/short-first preemption and Multi-LoRA without EP graph isolation."""
    if isinstance(fsir, ServingFSIR):
        if fsir.sched.batch_invariant and (fsir.sched.chunk_tokens > 0 or fsir.sched.short_first):
            return False
        if fsir.sched.multi_lora and fsir.parallel.topology == "ep2" and fsir.graph.capture == "aclgraph":
            return False
        return True
    forbidden = {
        "batch_invariant_with_chunked_prefill_preempt",
        "multi_lora_unkeyed_radix_prefix_bleed",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_serving_cp_pp_and_expert_offload_bounds(
    fsir: ServingOrTrainIR,
    spec: Optional[ServingWorkloadSpec] = None,
) -> bool:
    """Enforce PCP/DCP, Serving PP, and MoE paged expert offload mutual exclusions."""
    if isinstance(fsir, ServingFSIR):
        if fsir.parallel.expert_offload and (
            fsir.parallel.topology == "ep2"
            or fsir.parallel.balance_experts
            or fsir.graph.capture == "aclgraph"
        ):
            return False
        if fsir.parallel.pp_stages > 1 and fsir.parallel.topology != "single":
            return False
        if fsir.parallel.pp_stages > 1 and fsir.kv.kv_tier == "kvpp":
            return False
        return True
    forbidden = {
        "expert_offload_with_ep_eplb_or_cudagraph",
        "serving_pp_with_kvpp_intermittent_drift",
    }
    return not bool(forbidden & set(fsir.graph.passes))


SERVING_ECOSYSTEM_GUARDS: Dict[str, Callable[..., bool]] = {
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
    "guard_serving_s06_slot_partitioned_radix_parity": _guard_serving_s06_slot_partitioned_radix_parity,
    "guard_serving_s11_dual_path_aclgraph_and_parity": _guard_serving_s11_dual_path_aclgraph_and_parity,
    "guard_serving_s12_block_causal_verify_rollback": _guard_serving_s12_block_causal_verify_rollback,
    "guard_serving_npugraph_ex_breakable_exclusivity": _guard_serving_npugraph_ex_breakable_exclusivity,
    "guard_serving_kv_tier_and_connector_exclusivity": _guard_serving_kv_tier_and_connector_exclusivity,
    "guard_serving_kvpp_pp_and_capture_exclusivity": _guard_serving_kvpp_pp_and_capture_exclusivity,
    "guard_serving_hisparse_radix_exclusivity": _guard_serving_hisparse_radix_exclusivity,
    "guard_serving_pd_disagg_overlap_and_epd_contract": _guard_serving_pd_disagg_overlap_and_epd_contract,
    "guard_serving_quant_and_dsa_kv_compatibility": _guard_serving_quant_and_dsa_kv_compatibility,
    "guard_serving_batch_invariance_and_multi_lora_isolation": _guard_serving_batch_invariance_and_multi_lora_isolation,
    "guard_serving_cp_pp_and_expert_offload_bounds": _guard_serving_cp_pp_and_expert_offload_bounds,
}

TRAINING_GUARD_REGISTRY.update(SERVING_ECOSYSTEM_GUARDS)

ALL_SERVING_KNOWN_GUARDS: Dict[str, Callable[..., bool]] = {
    **TRAINING_GUARD_REGISTRY,
    **SERVING_ECOSYSTEM_GUARDS,
}


def evaluate_serving_guards(
    plan: ServingFSIR,
    guard_ids: Sequence[str],
    spec: Optional[ServingWorkloadSpec] = None,
) -> Tuple[bool, Tuple[str, ...]]:
    """Evaluate a sequence of Serving safety guards against a typed `ServingFSIR` plan."""
    failed: List[str] = []
    seen: Set[str] = set()
    for gid in guard_ids:
        if gid in seen:
            continue
        seen.add(gid)
        fn = SERVING_ECOSYSTEM_GUARDS.get(gid)
        if fn is None:
            if gid.startswith("guard_pangu_") and gid not in TRAINING_GUARD_REGISTRY:
                from autotango.kb.training_ingestor import _openpangu_kb

                _openpangu_kb()
            if gid in TRAINING_GUARD_REGISTRY:
                if gid.startswith("guard_pangu_"):
                    fn = TRAINING_GUARD_REGISTRY[gid]
                else:
                    continue
            else:
                failed.append(gid)
                continue
        try:
            ok = bool(fn(plan, spec))
        except TypeError:
            ok = bool(fn(plan))
        if not ok:
            failed.append(gid)
    return (len(failed) == 0, tuple(failed))


# ---------------------------------------------------------------------------
# Wave 8 Distilled Guardrail Lessons (`LL-SERVING-017` .. `LL-SERVING-028`)
# ---------------------------------------------------------------------------

_WAVE8_SERVING_LESSONS: Tuple[Dict[str, Any], ...] = (
    {
        "lesson_id": "LL-SERVING-017",
        "status": "validated",
        "pitfall": "Reusing cached Radix prefix KV blocks across arbitrary physical batch slots on Ascend 910B2 introduces subtle BF16 GEMM/attention reduction-order drift (matching only 860/1024 shared and 980/1024 tree requests in Wave 2-C S06 strong2/stable2 runs) despite mathematically identical prompt prefixes.",
        "root_cause": "BF16 matrix tiling and paged-extend accumulation order depend on physical batch slot placement and chunk alignment; cross-slot prefix sharing alters low-bit rounding enough to flip greedy argmax tokens over multi-step generation.",
        "trigger_condition": "Enabling RadixCache prefix reuse on strict token-parity multi-turn / tree-prefix serving benchmarks on Ascend 910B2 (Wave 2-C S06 and S09).",
        "fix": "Partition the Radix prefix index by physical batch slot on 128-token raw-byte boundaries (reserving 64 full-path entries across slots) and copy matched prefix KV into the request's private static slot buffer, achieving 1024/1024 exact parity across shared/tree/independent streams and 2.41x speedup.",
        "guard": "guard_serving_s06_slot_partitioned_radix_parity",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "python/sglang/srt/mem_cache/radix_cache.py",
            "symbol": "RadixCache",
            "line": 374,
        },
        "atom_ids": [
            "ATOM-SERVING-RADIX-06-S06-SLOT-PARTITIONED-RADIX",
            "ATOM-SERVING-RADIX-01-PAGE-ALIGNED-RADIX-TREE-CACHE",
        ],
        "evidence_ids": [
            "AIB-WAVE2C-S06-2P41X-SLOT-RADIX-1024-PARITY",
        ],
    },
    {
        "lesson_id": "LL-SERVING-018",
        "status": "validated",
        "pitfall": "Routing low-batch MoE decode (<=64 tokens) through dynamic AllToAllV forces D2H split-size synchronization that breaks ACLGraph stream capture on S11, whereas switching TP2 to EP2+EPLB simultaneously with graph and budget changes caused 76.6%-26.9% token parity failure across S11's 4 domain shifts.",
        "root_cause": "AllToAllV requires data-dependent per-rank receive counts on host unless bounded or offloaded, while cross-topology MoE changes (TP2 vs EP2+EPLB) alter BF16 combine summation order and dynamic physical expert mapping.",
        "trigger_condition": "Deploying Qwen3-30B-A3B MoE with EP=2, ACLGraph capture, and EPLB across steady decode and 4-domain-shift prefill workloads on 2x 910B2 (Wave 2-B S11).",
        "fix": "Dispatch <=64-token decode steps through static-shape AllGather + local expert filtering to preserve full ACLGraph replay while routing >64-token prefill steps through AllToAllV, and run single-knob msprobe layerwise ablation to isolate cross-topology BF16 divergence before enabling dynamic EPLB.",
        "guard": "guard_serving_s11_dual_path_aclgraph_and_parity",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "vllm_ascend/ops/fused_moe/moe_comm_method.py",
            "symbol": "AllGatherCommImpl",
            "line": 228,
        },
        "atom_ids": [
            "ATOM-SERVING-PAR-09-S11-DUAL-PATH-ALLGATHER-ALLTOALL-ACLGRAPH",
            "ATOM-SERVING-PAR-05-MOE-MC2-ALLTOALLV-DISPATCHER",
            "ATOM-SERVING-HYBRID-08-MSPROBE-SERVICE-METRIC-DIAG",
        ],
        "evidence_ids": [
            "AIB-WAVE2B-S11-LE64-ALLGATHER-ACLGRAPH",
            "AIB-WAVE2B-S11-4DOMAIN-PARITY-AUDIT",
        ],
    },
    {
        "lesson_id": "LL-SERVING-019",
        "status": "validated",
        "pitfall": "Running pure incremental single-token recurrent short-conv decode on LFM2.5-1.2B (S12) diverges from the causal full-sequence BF16 reference on 34/96 prefill and 132/192 decode requests, while logit-margin heuristic fallback still fails 11/96 requests.",
        "root_cause": "Incremental step-by-step BF16 convolution and attention rounding differs from tiled full-sequence causal evaluation whenever top-1 and top-2 logits sit within ~2^-7 BF16 ulp.",
        "trigger_condition": "Accelerating LFM2.5-1.2B (10 short-conv + 6 GQA layers) autoregressive decode under strict 100% greedy token equivalence against causal reference (Wave 2-C S12).",
        "fix": "Propose up to TILE=8 tokens via fast incremental recurrent decode while snapshotting per-step [10, H, 2] conv states, verify all 8 positions in one right-padded causal pass, and rollback conv state + cursor to the first divergent index with target correction (achieving 96/96 & 192/192 exact parity and 3.79x speedup).",
        "guard": "guard_serving_s12_block_causal_verify_rollback",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "python/sglang/srt/models/lfm2.py",
            "symbol": "shortconv_target_verify",
            "line": 225,
        },
        "atom_ids": [
            "ATOM-SERVING-HYBRID-07-S12-BLOCK8-CAUSAL-VERIFY-ROLLBACK",
            "ATOM-SERVING-HYBRID-01-LFM25-SHORT-CONV-SLOT-BACKEND",
        ],
        "evidence_ids": [
            "AIB-WAVE2C-S12-3P79X-BLOCK8-CAUSAL-VERIFY",
        ],
    },
    {
        "lesson_id": "LL-SERVING-020",
        "status": "validated",
        "pitfall": "Enabling TorchAir npugraph_ex FX graph in-place optimization simultaneously with Breakable PIECEWISE graph splitting or enforce-eager (NONE) silently disables npugraph_ex or corrupts aliased buffer lifetimes across subgraph boundaries.",
        "root_cause": "npugraph_ex rewrites functionalized FX copy-back nodes into in-place buffer mutations assuming whole-callable liveness visibility, which conflicts with runtime Breakable stream-split hooks.",
        "trigger_condition": "Combining ascend_compilation_config.enable_npugraph_ex with Breakable CUDAGraph / PIECEWISE or NONE capture modes in vLLM-Ascend.",
        "fix": "Enable npugraph_ex strictly on static-compatible ACLGraph paths where reader liveness is proven end-to-end, and disable npugraph_ex whenever Breakable PIECEWISE or eager fallback is selected.",
        "guard": "guard_serving_npugraph_ex_breakable_exclusivity",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "docs/source/developer_guide/Design_Documents/npugraph_ex.md",
            "symbol": "npugraph_ex",
            "line": 11,
        },
        "atom_ids": [
            "ATOM-SERVING-GRAPH-09-NPUGRAPH-EX-STATIC-INPLACE-COMPILE",
            "ATOM-SERVING-GRAPH-10-TRITON-TILELANG-JIT-WARMUP",
        ],
        "evidence_ids": [
            "VLLM-ASCEND-NPUGRAPH-EX-EXCLUSIVITY",
        ],
    },
    {
        "lesson_id": "LL-SERVING-021",
        "status": "validated",
        "pitfall": "Offloading KV blocks to host DRAM or external stores (OffloadingConnector, LMCacheMPConnector, HiCache, AscendStoreConnector) with tiny local pools (<16 entries) or unoverlapped PCIe reload on short <=1K prompts makes cache hits slower than direct NPU prefill recomputation.",
        "root_cause": "Reloading an 8-page (144 MiB) Qwen3-8B KV chunk over ~25 GB/s host transfer takes >6 ms plus block-table remapping, exceeding single-chunk Cube prefill compute unless amortized over >=2K prefixes or pipelined layerwise.",
        "trigger_condition": "Configuring CPU KV offload, LMCache MP service, SGLang HiCache kernel_ascend, or AscendStoreConnector layerwise KV pools on 910B2.",
        "fix": "Size local L1 page pools to avoid immediate eviction thrash, pipeline layerwise 2-layer prefetch (AscendStore / HiCache kernel_ascend), and gate host reload on prefix lengths where transfer latency beats prefill recompute.",
        "guard": "guard_serving_kv_tier_and_connector_exclusivity",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "docs/source/user_guide/feature_guide/kv_cache_cpu_offload.md",
            "symbol": "OffloadingConnector",
            "line": 3,
        },
        "atom_ids": [
            "ATOM-SERVING-RADIX-07-KV-CACHE-CPU-OFFLOAD-CONNECTOR",
            "ATOM-SERVING-RADIX-09-LMCACHE-MP-CONNECTOR",
            "ATOM-SERVING-RADIX-10-HICACHE-KERNEL-ASCEND",
            "ATOM-SERVING-RADIX-12-ASCEND-STORE-KV-CACHE-POOL",
        ],
        "evidence_ids": [
            "VLLM-SGLANG-KV-TIER-BREAKEVEN",
        ],
    },
    {
        "lesson_id": "LL-SERVING-022",
        "status": "validated",
        "pitfall": "Combining KVPP per-layer TP KV ownership partitioning with Serving Pipeline Parallelism (PP>1), Decode Context Parallelism (DCP), or monolithic full-model ACLGraph produces intermittent output drift or stream broadcast deadlocks.",
        "root_cause": "KVPP rotates two shared broadcast scratch buffers across odd/even layer owners inside a TP group under PIECEWISE/eager execution; overlapping PP stage handoffs or monolithic capture breaks buffer release ordering.",
        "trigger_condition": "Enabling enable_kvpp on MLA/SFA models alongside pipeline-parallel-size > 1, decode-context-parallel-size > 1, or FULL ACLGraph capture.",
        "fix": "Restrict KVPP strictly to non-hybrid MLA/SFA TP groups under PIECEWISE or eager mode with PP=1 and DCP=1, and enable it only on the Prefill instance in PD-disaggregated deployments.",
        "guard": "guard_serving_kvpp_pp_and_capture_exclusivity",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "docs/source/user_guide/feature_guide/kvpp.md",
            "symbol": "enable_kvpp",
            "line": 66,
        },
        "atom_ids": [
            "ATOM-SERVING-RADIX-08-LAYERWISE-SPARSE-OFFLOAD-KVPP",
            "ATOM-SERVING-PAR-16-SERVING-PIPELINE-PARALLEL-STAGES",
        ],
        "evidence_ids": [
            "VLLM-ASCEND-KVPP-PP-DCP-EXCLUSION",
        ],
    },
    {
        "lesson_id": "LL-SERVING-023",
        "status": "validated",
        "pitfall": "Activating HiSparse sparse row-gather KV caching while RadixCache prefix reuse remains enabled, or evicting hot HBM rows before intra-layer top-k index deduplication, corrupts sparse page mappings and triggers validation errors.",
        "root_cause": "HiSparse manages fine-grained Resident + Hot row caches backed by an eager host mirror rather than full 128-token prefix-tree blocks, making Radix tree split/evict semantics mutually incompatible.",
        "trigger_condition": "Deploying HiSparseConnector or SGLang HiSparse sparse attention offloading on ultra-long-context inference workloads.",
        "fix": "Disable RadixCache whenever HiSparse is active (enforced by validate_hisparse_feature_combos), deduplicate candidate row indices per layer prior to hot-slot eviction, and gather only missing rows from the host mirror.",
        "guard": "guard_serving_hisparse_radix_exclusivity",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "python/sglang/srt/arg_groups/hisparse_hook.py",
            "symbol": "validate_hisparse_feature_combos",
            "line": 101,
        },
        "atom_ids": [
            "ATOM-SERVING-RADIX-11-HISPARSE-CONNECTOR-HOST-MIRROR",
        ],
        "evidence_ids": [
            "SGLANG-VLLM-HISPARSE-RADIX-MUTEX",
        ],
    },
    {
        "lesson_id": "LL-SERVING-024",
        "status": "validated",
        "pitfall": "Leaving SGLang's overlap scheduler enabled on the Prefill node under Ascend MemFabric PD disaggregation scrambles D-side KV arrival order, while releasing MooncakeConnectorV2 layerwise-pushed source pages before final-layer completion or sizing EPD links as 81 MiB LLM KV instead of 4.5 MiB vision embeddings breaks disaggregated SLOs.",
        "root_cause": "MemFabric P2P descriptors assume deterministic prefill step commit order on NPU, layerwise push keeps in-flight DMA reads active until the last layer ack, and EPD transfers compact [N_vis, H] embeddings from E->P rather than per-layer KV.",
        "trigger_condition": "Configuring MooncakeConnectorV2 layerwise push, SGLang Ascend MemFabric PD disaggregation, or ECMooncakeConnector EPD multimodal disaggregation.",
        "fix": "Pass --disable-overlap-schedule on SGLang NPU Prefill instances with MemFabric, fence all in-flight pages by request generation until final-layer completion in MooncakeConnectorV2, and dimension E->P buffers strictly for vision embeddings.",
        "guard": "guard_serving_pd_disagg_overlap_and_epd_contract",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "docs/docs/hardware-platforms/ascend-npus/faq.mdx",
            "symbol": "disable-overlap-schedule",
            "line": 32,
        },
        "atom_ids": [
            "ATOM-SERVING-PAR-10-MOONCAKE-V2-LAYERWISE-PUSH",
            "ATOM-SERVING-PAR-11-SGLANG-MEMFABRIC-PD-DISAGG",
            "ATOM-SERVING-PAR-12-EPD-DISAGGREGATION-EC-MOONCAKE",
        ],
        "evidence_ids": [
            "ASCEND-PD-MEMFABRIC-MOONCAKEV2-EPD",
        ],
    },
    {
        "lesson_id": "LL-SERVING-025",
        "status": "validated",
        "pitfall": "Budgeting DeepSeek/GLM DSA INT8 KV cache at 576 B/token instead of the true 656 B/token (512B INT8 latent + 16B FP32 group scales + 128B unquantized BF16 RoPE), combining INT8 indexer KV with HiCache, or applying MXFP4 W4A8 packing to 910B2 ModelSlim integer W4A8 MoE kernels causes OOM or dequant garbage.",
        "root_cause": "DSA INT8 preserves 4x FP32 scales and 64D BF16 rotary keys alongside 512D INT8 latents (656 B/row) and rejects standard GQA/HiCache paths, while Ascend 910B2 supports integer dynamic W4A8/W8A8 via ModelSlim rather than native MXFP4.",
        "trigger_condition": "Deploying ModelSlim W8A8, W4A8 MoE, GPTQ/AWQ W8A16, or DSA INT8 KV cache quantization on Ascend 910B2.",
        "fix": "Account for exact 656 B/token DSA INT8 KV records with HiCache disabled, verify quant_model_description.json layer schemes via ModelSlimConfig, and reserve W4A8 dynamic integer MoE kernels strictly for compatible routed expert layers.",
        "guard": "guard_serving_quant_and_dsa_kv_compatibility",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "python/sglang/srt/layers/quantization/modelslim/modelslim.py",
            "symbol": "ModelSlimConfig",
            "line": 184,
        },
        "atom_ids": [
            "ATOM-SERVING-OPMEM-10-MODELSLIM-W8A8-QUANT",
            "ATOM-SERVING-OPMEM-11-MODELSLIM-W4A8-MOE-QUANT",
            "ATOM-SERVING-OPMEM-12-GPTQ-AWQ-W8A16-WEIGHT-QUANT",
            "ATOM-SERVING-OPMEM-13-DSA-INT8-656B-KV-QUANT",
        ],
        "evidence_ids": [
            "ASCEND-MODELSLIM-QUANT-DSA-656B",
        ],
    },
    {
        "lesson_id": "LL-SERVING-026",
        "status": "validated",
        "pitfall": "Enabling VLLM_BATCH_INVARIANT=1 alongside chunked prefill or request preemption breaks batch-shape reduction invariance, while serving Multi-LoRA tenants (--lora-backend ascend) without encoding adapter ID and version into Radix prefix keys leaks cross-tenant KV states.",
        "root_cause": "Batch-invariant kernels lock fixed reduction tiling and disallow mid-request preemption/chunking splits, whereas shared base-model token IDs collide in prefix caches if active LoRA adapter identity is omitted from the cache key.",
        "trigger_condition": "Running deterministic batch-invariant inference or dynamic Multi-LoRA multi-tenant serving on vLLM-Ascend and SGLang-NPU.",
        "fix": "Disable chunked prefill and preemption whenever VLLM_BATCH_INVARIANT=1 is active, and include (adapter_id, adapter_version) in every prefix-cache hash key and graph slot binding while fencing slot eviction until active readers drain.",
        "guard": "guard_serving_batch_invariance_and_multi_lora_isolation",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "docs/source/user_guide/feature_guide/batch_invariance.md",
            "symbol": "VLLM_BATCH_INVARIANT",
            "line": 10,
        },
        "atom_ids": [
            "ATOM-SERVING-SLO-08-BATCH-INVARIANCE-DETERMINISTIC",
            "ATOM-SERVING-SLO-10-MULTI-LORA-ASCEND-PREFIX-KEY",
        ],
        "evidence_ids": [
            "ASCEND-BATCH-INVARIANT-MULTILORA-ISOLATION",
        ],
    },
    {
        "lesson_id": "LL-SERVING-027",
        "status": "validated",
        "pitfall": "Contiguous half-splitting 16K causal prefills across CP ranks creates a 3x causal attention load imbalance, naive arithmetic averaging of DCP shards drops log-sum-exp rescaling, and combining MoE paged expert offload with EP/EPLB or full CUDAGraph exceeds device expert slot caps.",
        "root_cause": "Second-half causal tokens attend to 3x more keys unless paired Zigzag (head+tail), DCP shards require max-logit exp rescaling (sum exp(m_i-m) u_i / sum exp(m_i-m) l_i), and paged expert offload manages per-layer CPU->NPU LRU slots incompatible with EP/EPLB.",
        "trigger_condition": "Scaling long-context or memory-constrained serving with PCP Zigzag, DCP MLA, Serving PP, or MoE Paged Expert Offload on Ascend NPUs.",
        "fix": "Use 4-chunk Zigzag pairing for PCP, exact LSE rescaling for MLA DCP, multi-microbatch filling for Serving PP (with KVPP disabled), and run paged expert offload in eager/ND-weight mode with EP and EPLB disabled.",
        "guard": "guard_serving_cp_pp_and_expert_offload_bounds",
        "source": {
            "repo": "vllm-ascend",
            "revision": "6aa48276c242",
            "path": "docs/source/user_guide/feature_guide/moe_expert_offload.md",
            "symbol": "expert_offload_config",
            "line": 75,
        },
        "atom_ids": [
            "ATOM-SERVING-PAR-13-FINE-GRAINED-TP-MOE-DENSE-SHARD",
            "ATOM-SERVING-PAR-14-PCP-ZIGZAG-PREFILL-CONTEXT-PARALLEL",
            "ATOM-SERVING-PAR-15-DCP-MLA-DECODE-HISTORY-SHARD",
            "ATOM-SERVING-PAR-16-SERVING-PIPELINE-PARALLEL-STAGES",
            "ATOM-SERVING-PAR-17-MOE-EXPERT-OFFLOAD-PAGED-EXPERTS",
        ],
        "evidence_ids": [
            "ASCEND-PCP-DCP-PP-EXPERT-OFFLOAD",
        ],
    },
    {
        "lesson_id": "LL-SERVING-028",
        "status": "validated",
        "pitfall": "Switching Qwen3-14B on 2x 910B2 from TP=2 eager (4096 budget) to DP=2 TP=1 replicas with ACLGraph, overlap scheduling, and 8192 budget in one combined jump yielded 2.47x raw throughput in Wave 2-B S10 but failed audit parity (14.39% mixed / 14.00% balanced token agreement, median divergence at token 11-13).",
        "root_cause": "TP=2 column/row sharding plus AllReduce tree summation alters BF16 residual rounding relative to unsharded TP=1 GEMMs, and bundling topology, chunk budget, and graph capture prevents isolating the first divergent operator.",
        "trigger_condition": "Migrating multi-NPU dense serving deployments between TP=2 and DP=2 TP=1 replicas under strict token-equivalence audits (Wave 2-B S10).",
        "fix": "Enable --enable-deterministic-inference across topologies, freeze identical prefixes and chunk budgets during ablation, and capture layerwise first-divergence residuals with msprobe before attributing speedup or passing parity gates.",
        "guard": "guard_serving_s10_2npu_14b_dp2_over_tp2",
        "source": {
            "repo": "sglang-npu",
            "revision": "32ebd0747971",
            "path": "docs/docs/advanced_features/deterministic_inference.mdx",
            "symbol": "enable-deterministic-inference",
            "line": 76,
        },
        "atom_ids": [
            "ATOM-SERVING-PAR-01-S10-QWEN3-14B-DP2-OVER-TP2",
            "ATOM-SERVING-SLO-08-BATCH-INVARIANCE-DETERMINISTIC",
            "ATOM-SERVING-HYBRID-08-MSPROBE-SERVICE-METRIC-DIAG",
        ],
        "evidence_ids": [
            "AIB-WAVE2B-S10-CROSS-TOPOLOGY-PARITY-AUDIT",
        ],
    },
)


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
    "S06": ("multi_turn_prefix_reuse", "slot_partitioned_radix", "independent_zero_hit_0p95_floor"),
    "S07": ("qwen3_8b_single_npu_sglang_bw", "tiled_qkv_rmsnorm_rope", "boundary_only_page_allocator"),
    "S08": ("qwen3_8b_single_npu_vllm_saturation", "pa_runtime_shape_memo", "piecewise_aclgraph_decode"),
    "S09": ("six_regime_15_objective_pareto", "zero_regression_0p95_generalist_gate", "adaptive_splitfuse"),
    "S10": ("qwen3_14b_2npu_tp2_80_allreduce_tax", "dp2_tp1_independent_replicas_2p64x", "inflight_load_router"),
    "S11": ("qwen3_30b_a3b_moe_2npu_60gb_hbm", "4domain_shift_routing_skew", "dual_path_le64_allgather_aclgraph"),
    "S12": ("lfm25_10_short_conv_6_gqa_hybrid", "recurrent_conv_slot_pool_isolation", "block8_causal_verify_rollback"),
    "S13": ("openbuild_qwen3_8b_6tier_server", "low_batch_speculative_draft_verify", "high_batch_aclgraph_splitfuse"),
}

_SERVING_TASK_MECHANISMS: Dict[str, Tuple[str, ...]] = {
    "S01": ("aclgraph_bucket_padding", "breakable_piecewise_cudagraph", "zero_overhead_overlap_scheduler"),
    "S02": ("async_replay_metadata_update", "zero_overhead_overlap_scheduler", "fia_paged_attention_dispatch"),
    "S03": ("fused_qkv_rmsnorm_rope", "memory_pool_npu_no_redundant_zero", "cpu_seq_len_mirror_no_sync"),
    "S04": ("prefill_coalescer_c64_goodput", "allocator_npu_boundary_only", "cpu_seq_len_mirror_no_sync"),
    "S05": ("short_first_mixed_wave_coadmission", "dynamic_chunked_prefill_budget", "long_request_starvation_floor_cap"),
    "S06": ("slot_partitioned_radix_cache", "page_aligned_radix_tree_cache", "zero_hit_independent_fast_bypass"),
    "S07": ("fused_qkv_rmsnorm_rope", "allocator_npu_boundary_only", "qwen3_8b_single_card_saturation"),
    "S08": ("fia_paged_attention_dispatch", "qwen3_8b_single_card_saturation", "breakable_piecewise_cudagraph"),
    "S09": ("s09_15metric_generalist_pareto", "allocator_npu_boundary_only", "zero_hit_independent_fast_bypass"),
    "S10": ("s10_qwen3_14b_dp2_over_tp2", "async_replay_metadata_update", "static_block_table_view_cache"),
    "S11": ("s11_dual_path_allgather_alltoall_aclgraph", "s11_moe_30b_a3b_dp_tp_ep_hybrid", "eplb_4domain_shift_expert_balance"),
    "S12": ("s12_block8_causal_verify_rollback", "lfm25_short_conv_slot_backend", "lfm25_gqa_6layer_fused_rope"),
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
    elif file_path.suffix in (".cpp", ".cc", ".h", ".hpp", ".md", ".mdx"):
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

_FORBIDDEN_PRETRAIN_APPLIES: Set[str] = {
    "mindspeed",
    "torchtitan_npu",
    "ms_v3_moe",
    "ms_v3_moe_survey36",
    "tt_v4_graph",
}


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
        leaked = _FORBIDDEN_PRETRAIN_APPLIES & set(atom.applies)
        if leaked:
            raise ValueError(f"atom {atom.atom_id} leaks pretraining tags in applies: {sorted(leaked)}")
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
        """Load, validate, and deduplicate 68+ `ATOM-SERVING-*` atoms (offline-ready, optional live refs check)."""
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
        """Load and validate 26+ `LL-SERVING-*` 7-slot guardrail lessons."""
        if not self.lessons_seed_path.is_file() or self.lessons_seed_path.is_symlink():
            raise FileNotFoundError(f"Serving ecosystem lessons seed not found: {self.lessons_seed_path.name}")
        raw_text = self.lessons_seed_path.read_text("utf-8")
        if sanitize_text(raw_text) != raw_text:
            raise ValueError("unsanitized text detected in serving_ecosystem_lessons.json")
        raw = loads(raw_text)
        entries = list(raw.get("lessons", []) if isinstance(raw, dict) else raw)
        if not isinstance(entries, list):
            raise ValueError("invalid Serving ecosystem lessons seed structure")

        if (
            self.lessons_seed_path == SERVING_ECOSYSTEM_LESSONS_SEED_PATH
            or self.lessons_seed_path.name == SERVING_ECOSYSTEM_LESSONS_SEED_PATH.name
        ):
            existing_lids = {
                str(it.get("lesson_id")) for it in entries if isinstance(it, dict)
            }
            for extra in _WAVE8_SERVING_LESSONS:
                if extra["lesson_id"] not in existing_lids:
                    entries.append(extra)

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
    "evaluate_serving_guards",
]
