"""openPangu Full-Stack Infrastructure, Serving, RL/Sandbox & AscendC/PyPTO Operator KB Ingestor (v5.2).

Integrates the 9 verified JSON seed ledgers under `autotango/assets/training/seeds/openpangu/`:
  - Pre-Training (`training_atoms.json`: 16 atoms, `training_lessons.json`: 8 lessons, 47 guards)
  - Serving & GenRec (`serving_atoms.json`: 16 atoms, `serving_lessons.json`: 8 lessons, 8 guards)
  - Agentic RL & Sandbox (`rl_atoms.json`: 16 atoms, `rl_lessons.json`: 8 lessons, 8 guards)
  - AscendC / PyPTO Operators (`op_atoms.json`: 10 atoms, `op_lessons.json`: 6 lessons, 6 guards,
    `op_kir_atoms.json`: 8 `KIR-PANGU-OP-001..008` Tango-KIR leaf primitives)

Totals: 58 system `Atom`s, 8 `KnowledgeAtomIR` leaf primitives, 30 7-slot `Lesson`s, and 69
dual/tri-target executable `guard_pangu_*` safety guards safe across `FSIR`, `ServingFSIR`, and `RLFSIR`.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango import ASSETS_DIR, sanitize_text
from autotango.kb.kir import KIRKnowledgeBase, KnowledgeAtomIR
from autotango.kb.training_ingestor import TRAINING_GUARD_REGISTRY
from autotango.rl.contracts import RLFSIR
from autotango.serving.contracts import ServingFSIR
from autotango.training.contracts import (
    Atom,
    FSIR,
    Lesson,
    SourceRef,
    decode,
    loads,
)
from autotango.training.fsir import effective_ep_etp
from autotango.training.storage import safe_payload

OPENPANGU_SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds" / "openpangu"

OPENPANGU_TRAINING_ATOMS_PATH: Path = OPENPANGU_SEEDS_DIR / "training_atoms.json"
OPENPANGU_TRAINING_LESSONS_PATH: Path = OPENPANGU_SEEDS_DIR / "training_lessons.json"
OPENPANGU_SERVING_ATOMS_PATH: Path = OPENPANGU_SEEDS_DIR / "serving_atoms.json"
OPENPANGU_SERVING_LESSONS_PATH: Path = OPENPANGU_SEEDS_DIR / "serving_lessons.json"
OPENPANGU_RL_ATOMS_PATH: Path = OPENPANGU_SEEDS_DIR / "rl_atoms.json"
OPENPANGU_RL_LESSONS_PATH: Path = OPENPANGU_SEEDS_DIR / "rl_lessons.json"
OPENPANGU_OP_ATOMS_PATH: Path = OPENPANGU_SEEDS_DIR / "op_atoms.json"
OPENPANGU_OP_LESSONS_PATH: Path = OPENPANGU_SEEDS_DIR / "op_lessons.json"
OPENPANGU_OP_KIR_ATOMS_PATH: Path = OPENPANGU_SEEDS_DIR / "op_kir_atoms.json"

OPENPANGU_KIR_PROVENANCE = "openpangu_op"

OPENPANGU_ATOM_ID_RE = re.compile(r"^ATOM-PANGU-(?:TRAIN|SERVE|RL|OP)-[0-9]{2}-[A-Z0-9-]+$")
OPENPANGU_LESSON_ID_RE = re.compile(r"^LL-PANGU-(?:TRAIN|SERVE|RL|OP)-[0-9]{3,}$")
OPENPANGU_KIR_ID_RE = re.compile(r"^KIR-PANGU-OP-[0-9]{3}$")

OPENPANGU_REPO_DIRS: Dict[str, str] = {
    "openpangu_training": "openPangu-training-system",
    "openpangu_inference": "openPangu-inference-system",
    "openpangu_genrec": "openPangu-genrec-Infer",
    "openpangu_rl": "openPangu-RL-system",
    "openpangu_sandbox": "openPangu-sandbox-system",
    "openpangu_op": "openPangu-op",
}

EXPECTED_OPENPANGU_REVISIONS: Dict[str, str] = {
    "openpangu_training": "dda5cba74d68",
    "openpangu_inference": "8db52c20c540",
    "openpangu_genrec": "80cf94165cf2",
    "openpangu_rl": "ae04a9914ff7",
    "openpangu_sandbox": "95ff7d486f4d",
    "openpangu_op": "414a6ae1cf51",
}


# ---------------------------------------------------------------------------
# Tango-KIR Leaf Builder (`KIR-PANGU-OP-001` .. `KIR-PANGU-OP-008`)
# ---------------------------------------------------------------------------


def build_openpangu_kir_atoms(seed_path: Optional[Path] = None) -> List[KnowledgeAtomIR]:
    """Load all 8 verified openPangu-op Tango-KIR leaf atoms via `KnowledgeAtomIR.from_dict`."""
    path = Path(seed_path) if seed_path is not None else OPENPANGU_OP_KIR_ATOMS_PATH
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"openPangu KIR atoms seed not found: {path.name}")
    raw = loads(path.read_text("utf-8"))
    entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("invalid openPangu KIR atoms seed structure")

    out: List[KnowledgeAtomIR] = []
    seen: Set[str] = set()
    for item in entries:
        atom = KnowledgeAtomIR.from_dict(item)
        if not OPENPANGU_KIR_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid openPangu KIR atom_id: {atom.atom_id}")
        if atom.atom_id in seen:
            raise ValueError(f"duplicate openPangu KIR atom_id: {atom.atom_id}")
        seen.add(atom.atom_id)
        out.append(atom)
    return out


# ---------------------------------------------------------------------------
# Dual/Tri-Target Helpers (`FSIR` | `ServingFSIR` | `RLFSIR`)
# ---------------------------------------------------------------------------


def _passes_of(plan: FSIR) -> Set[str]:
    return set(plan.graph.passes)


def _serving_base_ok(plan: ServingFSIR) -> bool:
    if plan.sched.batch_tokens < 1 or plan.sched.max_sequences < 1 or plan.sched.chunk_tokens < 0:
        return False
    if plan.sched.chunk_tokens > 0 and plan.sched.batch_tokens < plan.sched.chunk_tokens:
        return False
    if plan.kv.radix and plan.kv.kv_tier == "hisparse":
        return False
    if plan.graph.npugraph_ex and plan.graph.capture in ("eager", "piecewise"):
        return False
    return True


def _rl_base_ok(plan: RLFSIR) -> bool:
    if len(plan.placement.rollout) < 1 or len(plan.placement.actor) < 1:
        return False
    if len(plan.placement.rollout) % plan.rollout.tp != 0:
        return False
    if len(plan.placement.actor) % plan.train.cp_size != 0:
        return False
    if plan.rollout.multi_pd and (
        len(plan.placement.rollout) < 2 or plan.rollout.backend == "ascend_decoder"
    ):
        return False
    if plan.train.npu_deterministic and plan.rollout.partial_rollout_max_split > 1:
        return False
    if plan.memory.optimizer_offload and plan.memory.swap_optimizer:
        return False
    return True


def _non_train_fallback(plan: Any) -> bool:
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    return False


# ---------------------------------------------------------------------------
# 1. Pre-Training Guards (47 `guard_pangu_train_*`)
# ---------------------------------------------------------------------------


def _guard_pangu_train_lego_lcm_and_grad_slices(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "encoder_mbs_not_multiple_of_text",
        "local_batch_not_lcm_aligned",
        "missing_embedding_text_lens",
        "hetero_language_without_encoder",
    }
    if forbidden & _passes_of(plan):
        return False
    dp = plan.parallel.dp_shard * plan.parallel.dp_replicate
    return (
        plan.sched.micro_tokens > 0
        and plan.sched.accum > 0
        and dp > 0
        and plan.workload.step_tokens % dp == 0
    )


def _guard_pangu_train_feature_swap_fences(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "shared_storage_released_before_copy",
        "host_pinned_budget_exceeded",
        "decoder_activation_offload_as_encoder_feature_swap",
        "async_with_pinned_mem_novaswap_conflict",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.swap_attention and plan.sched.recompute == "full":
        return False
    return True


def _guard_pangu_train_lego_encoder_lengths_and_source_rank(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "cp_size_exceeds_visual_heads",
        "stale_builder_rank_after_resume",
        "unequal_per_dp_builder_counts",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.parallel.cp > 1 and plan.workload.heads < plan.parallel.cp:
        return False
    return plan.workload.seq_len > 0


def _guard_pangu_train_hsdp_dual_mesh_and_drain(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "zero3_with_pp_gt_1",
        "mcore_distributed_optimizer",
        "overlap_1f1b",
        "comm_fusion_on_ragged",
        "pending_rs_or_replica_ar",
        "grad_accumulation_fusion_on_zero3",
        "read_meta_parameter_before_init_states",
        "read_async_shard_before_wait",
    }
    if forbidden & _passes_of(plan):
        return False
    p = plan.parallel
    if p.fsdp == "hsdp":
        if p.pp > 1 or plan.sched.dtype == "fp16":
            return False
        if p.dp_shard * p.dp_replicate * p.tp * p.pp * p.cp != p.world_size:
            return False
        es, er = plan.options.expert_shard, plan.options.expert_replicate
        if es is not None and er is not None:
            eff_ep, eff_etp = effective_ep_etp(plan)
            if es * er * eff_ep * eff_etp * p.pp != p.world_size:
                return False
    return True


def _guard_pangu_train_hsdp_1024_ep64_profile(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "world_ne_1024_for_this_edit",
        "tp_cp_etp_ne_1_for_this_edit",
        "ep_ne_64_for_this_edit",
        "fp16",
    }
    if forbidden & _passes_of(plan):
        return False
    p = plan.parallel
    if p.fsdp == "hsdp" and (plan.options.expert_shard, plan.options.expert_replicate) == (2, 8):
        if p.world_size != 1024 or (p.tp, p.cp, p.pp, p.etp) != (1, 1, 1, 1) or p.ep != 64:
            return False
    return True


def _guard_pangu_train_mxfp8_scope_and_scale(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "device_lacks_mx",
        "sentinel_all_expands_scope",
        "unsupported_control_name",
        "whole_network_fp8_sum",
        "unscaled_e4m3",
        "floor_exponent_saturates",
        "ascend_910b_unemulated_mxfp8_state_mmad",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.quant_states == "mxfp8" or plan.options.quant_recipe == "mxfp8":
        if plan.sched.dtype == "fp16":
            return False
    return True


def _guard_pangu_train_mxfp8_monitor_weight_step(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "equal_weight_rank_ratios",
        "stale_sample_after_resume",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.quant_states == "mxfp8" and plan.sched.dtype == "fp16":
        return False
    return plan.workload.useful_flops > 0


def _guard_pangu_train_mxfp8_axes_and_recompute(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "local_rows_not_multiple_of_64",
        "unequal_expert_shards",
        "axis_inverted_for_grouped_weight",
        "single_axis_with_backward_replay",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.quant_states == "mxfp8" or plan.options.quant_recipe in (
        "mxfp8",
        "pangu_a950_dual_axis_32x32_mxfp8",
    ):
        if plan.sched.dtype == "fp16" or plan.workload.hidden % 64 != 0:
            return False
        if plan.workload.experts > 0 and plan.workload.experts % max(1, plan.parallel.ep) != 0:
            return False
    return True


def _guard_pangu_train_mxfp8_eligible_ag_data_scale_only(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "blanket_dtype_cast_of_mixed_allgather_roles",
        "dp_sum_in_fp8",
        "missing_scale",
        "mistaken_scale_free_byte_count",
    }
    if forbidden & _passes_of(plan):
        return False
    for op in plan.comm.ops:
        if op.dtype == "fp8" and op.reduce == "sum":
            return False
    return True


def _guard_pangu_train_mxfp8_wait_before_wgrad(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "ddp_bf16_staging",
        "read_async_shard_before_wait",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.comm.overlap_param_gather and plan.parallel.fsdp == "none" and plan.parallel.pp > 1:
        if "ddp_disable_bucketing_pp_gt_0_with_param_gather" in _passes_of(plan):
            return False
    return True


def _guard_pangu_train_mxfp4_routed_standard_gmm(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "shared_expert_override",
        "moonep",
        "megamoe",
        "ep_mc2",
        "expert_placement",
        "no_routed_expert",
        "applying_mxfp4_to_dsa_kv_instead_of_routed_weights",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.options.quant_recipe == "moe_mxfp4_qat":
        if plan.workload.experts <= 0 or plan.comm.dispatcher in ("moonep", "hmc"):
            return False
        if plan.options.moe_mc2 or plan.parallel.dynamic_expert_placement:
            return False
    return True


def _guard_pangu_train_mxfp4_axes64_and_base_recipe(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_bf16_mxfp8_base",
        "frozen_llm",
        "unaligned_latent_or_ffn",
        "dsa_kv_ste_is_separate",
        "unrelated_intx_workflow",
        "up_projection_after_wrong_hidden_axis",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.options.quant_recipe == "moe_mxfp4_qat":
        if plan.sched.dtype == "fp16" or plan.workload.hidden % 64 != 0:
            return False
    return True


def _guard_pangu_train_router_unbiased_sigmoid_weights(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "bias_leaks_into_sigmoid_combine_weight",
        "fp16_bias_drift",
        "replay_with_group_limiting",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_router_fp32_counts_and_domains(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "local_counts_only",
        "nondivisible_micro_dp_ep_domains",
        "partial_group_skips_sequence_shards",
        "double_count_recomputed_tokens",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.workload.experts > 0:
        eff_ep, _ = effective_ep_etp(plan)
        if plan.workload.experts % eff_ep != 0:
            return False
    return True


def _guard_pangu_train_router_compile_site_equivalence(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {"missing_decorated_callsite"}
    if forbidden & _passes_of(plan):
        return False
    if plan.graph.mode == "compile" and plan.graph.backend == "none":
        return False
    return True


def _guard_pangu_train_router_placement_moves_state(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "stale_optimizer_slots_after_expert_migration",
        "routing_cache_uses_pre_migration_expert_id",
        "dynamic_swap_without_fp32_router",
        "dynamic_swap_without_1f1b_overlap",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.parallel.dynamic_expert_placement and plan.sched.dtype == "fp16":
        return False
    return True


def _guard_pangu_train_muon_whole_matrix_owner(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "independent_row_shard_ns",
        "per_rank_owner_disagreement",
        "duplicate_ns_on_all_replicas",
        "one_dimensional_norm_or_bias",
        "missing_adjusted_lr_broadcast",
        "no_optimizer_migration",
        "mixed_mfu_numerators",
        "muon_1d_bias_or_norm_newton_schulz",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.optimizer == "muon":
        if plan.sched.dtype == "fp16" or plan.options.virtual_optimizer:
            return False
        if plan.workload.hidden < 2 or plan.workload.hidden % max(1, plan.parallel.tp) != 0:
            return False
    return True


def _guard_pangu_train_megamoe_bf16_hmc_graph(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "tt_hmc_not_bf16",
        "tt_tp_cp_pp_not_one",
        "ep_not_divisor",
        "local_recompute_or_swap",
        "overlap_1f1b",
        "ep_outer_not_one",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.comm.dispatcher == "hmc":
        p = plan.parallel
        if (p.tp, p.cp, p.pp) != (1, 1, 1) or p.ep <= 1 or plan.graph.ep_overlap != "off":
            return False
        if plan.sched.dtype != "bf16" and plan.sched.quant_states == "none":
            return False
        if plan.workload.experts <= 0 or plan.workload.experts % p.ep != 0:
            return False
    return True


def _guard_pangu_train_megamoe_native_mxfp8_contract(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "mx_clip_or_pre_fc2_probs",
        "mx_native_low_precision_monitor",
        "mx_missing_dual_axis",
        "QAT_override",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.comm.dispatcher == "hmc" and plan.options.quant_recipe == "moe_mxfp4_qat":
        return False
    return True


def _guard_pangu_train_megamoe_routed_semantics(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "latent_moe",
        "dynamic_placement",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.comm.dispatcher == "hmc" and plan.parallel.dynamic_expert_placement:
        return False
    return True


def _guard_pangu_train_engram_one_backward_per_table(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "second_main_grad_write",
        "per_microbatch_memory_overflow",
        "hetero_schedule",
        "overlap_1f1b",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_engram_world_owner_epoch(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "tp_cp_pp_not_one",
        "missing_shard_owner",
        "slot_count_mismatch",
    }
    if forbidden & _passes_of(plan):
        return False
    return plan.parallel.world_size >= 1


def _guard_pangu_train_engram_no_checkpoint_backend(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {"checkpoint_load_or_save"}
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_engram_fp32_main_grad_and_reduce(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "non_bf16_table",
        "fsdp2_comm_fusion",
        "bf16_reduction_of_table_gradients",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_mhc_branch_join_and_saved_state(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_mhc_block",
        "pre_consumes_unmaterialized_phi",
        "sinkhorn_without_join",
        "mixing_off_diagonal_tokens",
        "multimodal_expansion_not_repeat",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.recompute_policy == "dsv4_mhc" and plan.workload.hidden % 16 != 0:
        return False
    return True


def _guard_pangu_train_mhc_replay_exclusivity(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "simultaneous_local_and_cross_layer_recompute",
        "missing_p2p_overlap_for_cross_layer",
        "dsv4_mhc_with_full_recompute_conflict",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.recompute_policy == "dsv4_mhc" and plan.sched.recompute == "full":
        return False
    return True


def _guard_pangu_train_dsa_causal_topk_and_cache(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_actual_seq_lengths",
        "first_indexer_shared",
        "topk_pruning_discards_ties",
        "stale_cross_microbatch_indices",
        "swa_and_dsa_same_layer",
        "kv_only_recompute",
        "stale_softmax_statistics",
        "attention_swap_with_full_recompute",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.sched.swap_attention and plan.sched.recompute == "full":
        return False
    return True


def _guard_pangu_train_dsa_kl_and_replica_sync(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "overlap_1f1b",
        "inconsistent_kl_token_denominator",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_dsa_pure_kv_cp(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "hybrid_cp",
        "token_kvcp_balance",
        "indexcache_with_use_balance_kv",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.workload.varlen_layout == "tnd" and plan.parallel.cp_algo == "hybrid":
        return False
    return True


def _guard_pangu_train_ccu_domain_budget(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "all_domains_on_ccu",
        "no_layer0_for_ccu_gather",
        "duplicate_rs_communicator_reuse",
    }
    if forbidden & _passes_of(plan):
        return False
    ccu_groups: Set[str] = set()
    for op in plan.comm.ops:
        if op.engine in ("CCU_SCHED", "CCU_MS"):
            ccu_groups.add(op.group)
            if op.kind in ("allgather", "reduce_scatter") and 0 not in op.netlayers:
                return False
    return len(ccu_groups) <= 4


def _guard_pangu_train_ccu_follow_actual_ep_and_tp_groups(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_tp_or_ep_group",
        "assumed_warmup_from_comm_name",
        "changing_rank_order",
        "ccu_applied_to_unused_parent_group",
        "ep_inner_size_does_not_divide_etp_ep",
        "mc2_without_sequence_parallel",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.options.tp_mc2 and (plan.parallel.tp <= 1 or not plan.options.sequence_parallel):
        return False
    group_ids = {g.id for g in plan.parallel.groups}
    for op in plan.comm.ops:
        if op.engine in ("CCU_SCHED", "CCU_MS") and group_ids and op.group not in group_ids:
            return False
    return True


def _guard_pangu_train_kvcp_document_scoped_splits(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "cross_document_pair",
        "unsorted_lengths_for_precompute",
        "odd_half_swap",
        "both_balance_modes",
        "token_balance_with_dsa",
        "unpaired_rank_skips_collective",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.parallel.cp > 1 and plan.workload.seq_len % plan.parallel.cp != 0:
        return False
    if plan.workload.per_doc_alignment > 1 and plan.parallel.cp > 1:
        if plan.workload.per_doc_alignment % plan.parallel.cp != 0:
            return False
    return True


def _guard_pangu_train_kvcp_group_factorization(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "seq_not_divisible_by_cp",
        "invalid_tp_ulysses_heads",
        "mqa_with_ulysses",
    }
    if forbidden & _passes_of(plan):
        return False
    p = plan.parallel
    u = plan.options.ulysses
    if u > 1:
        if p.cp < u or p.cp % u != 0:
            return False
        if p.cp_algo != "unaligned_ulysses" and plan.workload.heads % (u * p.tp) != 0:
            return False
        if plan.workload.kv_heads == 1 and p.cp_algo != "unaligned_ulysses":
            return False
    return p.cp >= 1 and plan.workload.seq_len % p.cp == 0


def _guard_pangu_train_kvcp_q_permutation_kv_accumulation(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_inverse_output",
        "core_attention_recompute_with_kvcp",
        "padding_billed_as_active_tokens",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.parallel.cp_algo == "kvallgather" and plan.parallel.cp > 1 and plan.sched.recompute == "full":
        return False
    return True


def _guard_pangu_train_kvcp_sink_and_future_boundaries(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "fused_sink_with_kv_cp",
        "mtp_teacher_skips_cp_prefix",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_dp_sampler_bijection_and_layout(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "stale_map_after_gbs_dp_or_blend_change",
        "missing_tail_keys",
        "silent_double_shuffle",
        "partial_ready_publication",
    }
    if forbidden & _passes_of(plan):
        return False
    dp = plan.parallel.dp_shard * plan.parallel.dp_replicate
    return dp >= 1 and plan.workload.step_tokens % dp == 0


def _guard_pangu_train_dp_text_strided_mbs1_4k(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "text_unequal_shard_lengths",
        "text_contiguous_mbs_gt_one",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_fastvit_first_epoch_inverse_map(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "unspecified_visual_recompute",
        "mismatch_visual_mbs",
        "wrong_visual_cp_bucket_count",
        "second_epoch_reuse",
        "invalid_grid_shape",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_raw_repack_capacity_and_critical_work(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "cross_gbs_move",
        "candidate_coverage_before_small_pack_filter",
    }
    if forbidden & _passes_of(plan):
        return False
    return plan.sched.micro_tokens >= 1


def _guard_pangu_train_dp_effective_tokens_and_head_denominators(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "repacked_unequal_counts_averaged_per_microbatch",
        "unmasked_substitute_record",
    }
    if forbidden & _passes_of(plan):
        return False
    return plan.workload.useful_flops > 0 and plan.workload.step_tokens > 0


def _guard_pangu_train_ha_replica_and_commit_boundary(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "post_optimizer_replay",
        "instance_count_lt_two",
        "no_healthy_same_shard",
        "assumed_arbitrary_multi_rank_repair",
        "first_log_used_as_first_successful_update",
        "counting_replay_or_dummy_as_training",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.options.torchft_preemption and plan.parallel.world_size < 2:
        return False
    return True


def _guard_pangu_train_ha_1024_ep64_muon_domain(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "muon_count_not_divisor",
        "mismatched_encoder_dp",
        "fp32_optimizer",
        "reuse_fp32_param",
        "non_dp_scale_change",
        "insufficient_hbm_after_reshard",
    }
    if forbidden & _passes_of(plan):
        return False
    p = plan.parallel
    if p.fsdp == "hsdp" and p.world_size == 1024 and p.ep == 64 and plan.options.torchft_preemption:
        if p.dp_shard > 8:
            return False
    return True


def _guard_pangu_train_ha_clean_replay_iteration(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "stale_prefetch",
        "untracked_host_rng",
        "replay_before_swap_restore",
    }
    if forbidden & _passes_of(plan):
        return False
    if plan.options.npu_deterministic and plan.options.anticipatory:
        return False
    return True


def _guard_pangu_train_dcp_publish_after_persist(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "async_without_hyper_dcp",
        "unshared_storage",
        "saturated_host_snapshot",
        "unfinished_commit",
        "second_save_in_flight",
        "async_final_iteration",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_dcp_resume_compatible_layout(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "legacy_fused_tp_ep_change",
        "incompatible_optimizer_mesh",
        "incomplete_split_aliases",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_dcp_master_and_forward_scale(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "non_hyper_fp8_gather_save_without_bf16",
        "merged_weights_used_as_committed_optimizer_state",
    }
    return not bool(forbidden & _passes_of(plan))


def _guard_pangu_train_dcp_preemption_requires_data_quorum(plan: Any, _spec: Any = None) -> bool:
    if not isinstance(plan, FSIR):
        return _non_train_fallback(plan)
    forbidden = {
        "missing_data_state",
        "precompiled_capture",
        "world_lt_two",
        "treating_torchft_as_dcp",
        "torchft_cuda_graph_capture_enabled",
        "torchft_missing_dataloader_state",
    }
    if forbidden & _passes_of(plan):
        return False
    o = plan.options
    if o.torchft_last_words and not o.torchft_preemption:
        return False
    if o.torchft_preemption and (plan.parallel.world_size < 2 or o.precompiled):
        return False
    return True


# ---------------------------------------------------------------------------
# 2. Serving & GenRec Guards (8 `guard_pangu_serve_*`)
# ---------------------------------------------------------------------------


def _guard_pangu_serve_pd_pool_lifetime(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.parallel.disagg_mode != "colocated" and not plan.sched.continuous:
            return False
        if plan.parallel.disagg_mode in ("pd_mooncake", "pd_mooncake_v2_push") and plan.graph.npugraph_ex:
            return False
        if plan.kv.kv_tier in ("cpu_offload", "hicache", "lmcache", "ascend_store") and plan.kv.cache_entries < 8:
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "treat_store_put_as_PD_pull_done",
            "free_source_before_all_TP_receipts",
            "skip_no_op_rank_ack",
            "duplicate_completion_as_new_rank",
            "publish_before_MTP_store_ready",
            "reuse_destination_with_DMA_in_flight",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_prefix_replay(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kv.radix and plan.kv.cache_entries < 4:
            return False
        # MoME 256-token replay window must never equal or exceed chunk_tokens when chunking is active
        if plan.kv.conv_state and plan.kv.radix and 0 < plan.sched.chunk_tokens <= 256:
            return False
        if plan.sched.chunk_tokens != 0 and plan.sched.chunk_tokens < 256:
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "route_by_deepest_hit_only",
            "double_count_HBM_and_pool_prefix",
            "evict_all_attention_history",
            "overwrite_replayed_DSA_or_SWA_KV",
            "set_chunk_tokens_to_replay_length",
            "resume_D_without_MoME",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_prefill_partition(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.parallel.moe_dual_path_threshold == 800:
            return False
        if plan.parallel.expert_offload and (
            plan.parallel.topology == "ep2" or plan.parallel.balance_experts
        ):
            return False
        if plan.parallel.cp_mode == "pcp_zigzag" and plan.kv.kv_tier == "kvpp" and plan.parallel.pp_stages > 1:
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "leak_zigzag_order_into_SWA_or_MoE",
            "drop_inverse_permutation",
            "cross_request_conv_halo",
            "wait_for_host_before_fixed_wave",
            "use_800us_as_token_threshold",
            "skip_collective_when_local_rest_empty",
            "combine_before_recv_and_scale_ready",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_graph_state(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kir.msprobe_diag and plan.graph.capture == "aclgraph":
            return False
        if plan.graph.capture != "eager" and not plan.sched.continuous:
            return False
        return 0 <= plan.graph.draft_tokens <= 8
    if isinstance(plan, RLFSIR):
        if plan.memory.msprobe_diag and plan.rollout.aclgraph_capture:
            return False
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "reinterpret_1024_as_capture_width",
            "pad_last_real_conv_state",
            "stale_block_idx_for_PAD",
            "capture_prefill_with_decode_rows",
            "host_rewrites_device_next_ids",
            "early_pinned_slot_reuse",
            "treat_msprobe_as_trace_switch",
            "profile_debug_eager_as_production_graph",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_mixed_precision(plan: Any, spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kv.kv_quant == "int8_dsa" and plan.kv.kv_tier == "hicache":
            return False
        if spec is not None and getattr(spec, "code", None) == "S12":
            if plan.kir.quant_mode == "w4a8" or plan.kv.kv_quant == "int8_dsa":
                return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "blanket_INT4_gate_or_shared_or_MTP",
            "INT8_RoPE_roundoff",
            "forget_indexer_scale",
            "budget_656B_for_whole_DSA",
            "trust_generic_W4_default_for_42_43_and_MTP",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_beam_lineage(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if not 1 <= plan.sched.max_sequences <= 256:
            return False
        if not plan.sched.continuous and (
            plan.parallel.disagg_mode != "colocated" or plan.sched.short_first
        ):
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "mix_width_schedules_in_one_batch",
            "stage_width_512_in_current_runner",
            "topk_before_valid_SID_filter",
            "average_normalized_attention_outputs",
            "overwrite_alias_before_all_children_read",
            "treat_global_parent_as_local",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_stream_capacity(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.sched.batch_tokens < 128 or plan.sched.max_sequences > 256:
            return False
        if plan.graph.capture == "aclgraph" and plan.parallel.expert_offload:
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "overpartition_1B_at_5_Cube_10_Vector",
            "reuse_busy_stream_workspace",
            "collide_equal_tokens_different_beam_shapes",
            "replay_after_pool_reallocation",
            "assume_TorchAir_equals_ACLGraph",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_serve_user_kv_fence(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kv.kv_tier in ("cpu_offload", "hicache", "lmcache", "ascend_store"):
            if plan.kv.cache_entries < 8:
                return False
            # Single-request sync demo mode must stay in eager mode rather than unverified graph replay
            if plan.sched.max_sequences == 1 and plan.graph.capture != "eager":
                return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "hash_empty_prompt_as_user_identity",
            "evict_part_of_one_user",
            "lose_partial_last_block",
            "publish_failed_PUT",
            "mix_sync_store_with_async_or_graph",
            "enable_layerwise_in_openpangu_sync",
            "put_future_get_inside_captured_graph",
            "reuse_event_from_previous_replay",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


# ---------------------------------------------------------------------------
# 3. Agentic RL & Sandbox Guards (8 `guard_pangu_rl_*`)
# ---------------------------------------------------------------------------


def _guard_pangu_rl_tail_credit_and_turn_boundary(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.rollout.multi_pd and plan.rollout.lanes < 2:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "homogeneous_pd_fifo_tool_tail",
            "same_decode_batch_for_both_pools",
            "oversubscribed_tail_credits",
            "move_with_no_free_tail_credit",
            "failed_intent_without_credit_rollback",
            "replay_already_emitted_tokens",
            "multi_pd_on_single_rollout_rank",
            "multi_pd_on_standalone_ascend_decoder",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_unique_response_and_score_alignment(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.train.rollout_is_corr and plan.refit.refresh_every > 4:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "execution_drift_misdiagnosed_as_policy_lag",
            "renormalized_topk_hides_tail",
            "sampled_token_logq_missing",
            "sis_or_external_is_stacked_on_tis_sc",
            "shared_assistant_trained_on_each_leaf",
            "tool_output_policy_loss",
            "fork_count_bias_in_group_baseline",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_terminal_reward_and_timeout_budget(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.train.sandbox_fusion and plan.rollout.lanes < 2:
            return False
        if plan.train.sandbox_fusion and plan.rollout.partial_rollout_max_split > 4:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "gateway_event_loop_sse_starvation",
            "full_budget_after_partial_abort",
            "stale_attempt_overwrites_leaf",
            "unbounded_timeout_growth",
            "count_cancel_ack_as_terminal",
            "train_on_surplus_responses",
            "deferred_multi_reward_with_oversampling",
            "judge_failure_used_as_zero_quality",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_versioned_refit_and_pool_ownership(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.refit.transport == "ipc" and set(plan.placement.actor) != set(plan.placement.rollout):
            return False
        if plan.refit.refresh_every > 8:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "locked_rank_map_override",
            "stale_experience_relabelled_current",
            "multi_pd_after_single_rank_rollout_split",
            "read_evicted_checkpoint",
            "partial_weight_resume",
            "stale_kv_after_policy_change",
            "simultaneous_train_rollout_on_elastic_npu",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_runtime_readiness_and_npu_release(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.placement.colocated and plan.train.sandbox_fusion and not plan.memory.sleep_kv:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "pod_running_as_application_ready",
            "hdc_target_without_echo",
            "pin_one_card_during_edit_compile",
            "shared_host_devices_for_untrusted_tenants",
            "release_before_device_work_settles",
            "leak_device_on_cancel",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_shard_epoch_and_claim_ownership(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if len(set(plan.placement.actor)) != len(plan.placement.actor):
            return False
        if len(set(plan.placement.rollout)) != len(plan.placement.rollout):
            return False
        if plan.train.sandbox_fusion and plan.rollout.lanes > 128:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "stale_snapshot_as_reservation",
            "ignore_replica_rate_multiplier",
            "claim_dirty_or_stale_pod",
            "double_bind_on_conflict",
            "refund_before_target_cleanup",
            "remap_existing_sandboxes_on_upgrade",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_route_lifetime_and_conntrack_budget(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.train.sandbox_fusion and plan.rollout.lanes > 64:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "proxy_every_exec_via_control_plane",
            "expired_or_superseded_route",
            "unbounded_connect_retries",
            "publish_before_listener_online",
            "leave_partial_litellm_registration",
            "close_both_directions_on_request_eof",
            "expose_runtime_admin_port",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_rl_push_backpressure_and_image_readiness(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, RLFSIR):
        if not _rl_base_ok(plan):
            return False
        if plan.train.sandbox_fusion and plan.rollout.partial_rollout_max_split > 8:
            return False
        if plan.memory.msprobe_diag and plan.rollout.aclgraph_capture:
            return False
        return True
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "build_slot_as_delivered_image",
            "unbounded_push_backlog",
            "cancel_running_builds",
            "tag_only_cache_hit",
            "blind_upgrade_during_recovery",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


# ---------------------------------------------------------------------------
# 4. AscendC & PyPTO Operator Guards (6 `guard_pangu_op_*`)
# ---------------------------------------------------------------------------


def _guard_pangu_op_grouped_sfa_shared_topk_contract(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kv.kv_tier == "hisparse" and (plan.kv.radix or plan.sched.batch_invariant):
            return False
        if plan.sched.batch_tokens <= 96 and plan.kv.kv_tier == "hisparse":
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "hisparse_with_radix_cache_enabled",
            "sfa_route_gm_missing_dcache_clean_invalid",
            "sfa_skip_rescale_when_return_softmax_lse_true",
            "sfa_shared_topk_query_rows_le_96",
            "kv_rmsnorm_rope_cache_duplicate_scatter_index",
            "chunk_delta_recurrence_unaligned_actual_seqlens",
            "inplace_tp_ce_overwrite_logits_needed_by_mtp_kl",
        }
        if forbidden & _passes_of(plan):
            return False
        if plan.options.npu_vocab_ce and plan.workload.mtp_layers > 0:
            return False
        if any("KIR-PANGU-OP-001" in k.atoms for k in plan.kir) and plan.sched.micro_tokens <= 96:
            return False
        return plan.sched.micro_tokens > 0
    return False


def _guard_pangu_op_indexer_arch_adaptive_cube_offload(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        if not _serving_base_ok(plan):
            return False
        if plan.kv.kv_quant == "int8_dsa" and plan.kv.kv_tier == "hicache":
            return False
        return True
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "force_a3_cube_weighted_sum_on_a950_8to1",
            "stream_dynamic_key_via_128b_l0b_mte1",
            "spill_fp32_r_matrix_to_gm_between_mm1_mm2",
            "a950_lightning_indexer_missing_2048_metadata",
            "indexer_nan_score_undefined_topk_order",
            "qli_w_times_scale_q_fp16_overflow",
        }
        return not bool(forbidden & _passes_of(plan))
    return False


def _guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "mhc_3bf16_flat_3qk_or_prescaled_weight_pack",
            "mhc_fp32_vec_upcast_8tnd_roundtrip",
            "dsv4_mhc_with_full_recompute_conflict",
            "mega_mhc_autograd_requires_grad_without_custom_bwd",
            "a3_mega_mhc_inline_sinkhorn_iters_nonzero",
            "serial_main_stream_sinkhorn_vector_stall",
        }
        if forbidden & _passes_of(plan):
            return False
        if plan.sched.recompute_policy == "dsv4_mhc":
            if plan.sched.recompute == "full" or plan.workload.hidden % 16 != 0:
                return False
        return True
    return False


def _guard_pangu_op_a950_dual_axis_mx_quant_contract(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "ascend_910b_unemulated_mxfp8_state_mmad",
            "pta_dynamic_block_mx_quant_pass_aclnn_dst_type_36",
            "swiglu_bwd_dual_quant_unpaired_weight_y_origin",
        }
        if forbidden & _passes_of(plan):
            return False
        if plan.sched.quant_states == "mxfp8" or plan.options.quant_recipe == "pangu_a950_dual_axis_32x32_mxfp8":
            if plan.sched.dtype == "fp16" or plan.workload.hidden % 64 != 0:
                return False
        return True
    return False


def _guard_pangu_op_pypto_engram_and_recompute_qat_alignment(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "pypto_engram_reuse_kready_event_without_ack",
            "pypto_engram_unaligned_h64_or_de128",
            "pypto_engram_inference_allocate_backward_caches",
            "qat_unprotected_zero_scale_div",
            "qat_saved_full_weight_mask_hbm_bloat",
            "qat_unaligned_group_size_or_non_integer_bounds",
        }
        if forbidden & _passes_of(plan):
            return False
        if (
            plan.options.quant_recipe == "pypto_zero_cache_lsq_plus_qat"
            or any("KIR-PANGU-OP-007" in k.atoms for k in plan.kir)
        ) and plan.workload.hidden % 64 != 0:
            return False
        return plan.workload.hidden > 0
    return False


def _guard_pangu_op_moonep_urma_single_owner_poison_fence(plan: Any, _spec: Any = None) -> bool:
    if isinstance(plan, ServingFSIR):
        return _serving_base_ok(plan)
    if isinstance(plan, RLFSIR):
        return _rl_base_ok(plan)
    if isinstance(plan, FSIR):
        forbidden = {
            "urma_multi_aiv_shared_channel_fault_507035",
            "urma_readnbi_rely_on_cqe_drain_without_poison_gate",
            "moonep_reduce_grad_missing_epilogue_read_rendezvous",
            "moonep_oversized_ccl_buffer_size_tail_oob",
        }
        if forbidden & _passes_of(plan):
            return False
        if plan.comm.dispatcher == "moonep":
            if plan.parallel.ep <= 1 or plan.workload.experts <= 0:
                return False
            if plan.workload.experts % plan.parallel.ep != 0:
                return False
        return True
    return False


# ---------------------------------------------------------------------------
# Guard Registries (47 Train + 8 Serve + 8 RL + 6 Op = 69 Total)
# ---------------------------------------------------------------------------

OPENPANGU_TRAIN_GUARDS: Dict[str, Callable[[Any], bool]] = {
    "guard_pangu_train_lego_lcm_and_grad_slices": _guard_pangu_train_lego_lcm_and_grad_slices,
    "guard_pangu_train_feature_swap_fences": _guard_pangu_train_feature_swap_fences,
    "guard_pangu_train_lego_encoder_lengths_and_source_rank": _guard_pangu_train_lego_encoder_lengths_and_source_rank,
    "guard_pangu_train_hsdp_dual_mesh_and_drain": _guard_pangu_train_hsdp_dual_mesh_and_drain,
    "guard_pangu_train_hsdp_1024_ep64_profile": _guard_pangu_train_hsdp_1024_ep64_profile,
    "guard_pangu_train_mxfp8_scope_and_scale": _guard_pangu_train_mxfp8_scope_and_scale,
    "guard_pangu_train_mxfp8_monitor_weight_step": _guard_pangu_train_mxfp8_monitor_weight_step,
    "guard_pangu_train_mxfp8_axes_and_recompute": _guard_pangu_train_mxfp8_axes_and_recompute,
    "guard_pangu_train_mxfp8_eligible_ag_data_scale_only": _guard_pangu_train_mxfp8_eligible_ag_data_scale_only,
    "guard_pangu_train_mxfp8_wait_before_wgrad": _guard_pangu_train_mxfp8_wait_before_wgrad,
    "guard_pangu_train_mxfp4_routed_standard_gmm": _guard_pangu_train_mxfp4_routed_standard_gmm,
    "guard_pangu_train_mxfp4_axes64_and_base_recipe": _guard_pangu_train_mxfp4_axes64_and_base_recipe,
    "guard_pangu_train_router_unbiased_sigmoid_weights": _guard_pangu_train_router_unbiased_sigmoid_weights,
    "guard_pangu_train_router_fp32_counts_and_domains": _guard_pangu_train_router_fp32_counts_and_domains,
    "guard_pangu_train_router_compile_site_equivalence": _guard_pangu_train_router_compile_site_equivalence,
    "guard_pangu_train_router_placement_moves_state": _guard_pangu_train_router_placement_moves_state,
    "guard_pangu_train_muon_whole_matrix_owner": _guard_pangu_train_muon_whole_matrix_owner,
    "guard_pangu_train_megamoe_bf16_hmc_graph": _guard_pangu_train_megamoe_bf16_hmc_graph,
    "guard_pangu_train_megamoe_native_mxfp8_contract": _guard_pangu_train_megamoe_native_mxfp8_contract,
    "guard_pangu_train_megamoe_routed_semantics": _guard_pangu_train_megamoe_routed_semantics,
    "guard_pangu_train_engram_one_backward_per_table": _guard_pangu_train_engram_one_backward_per_table,
    "guard_pangu_train_engram_world_owner_epoch": _guard_pangu_train_engram_world_owner_epoch,
    "guard_pangu_train_engram_no_checkpoint_backend": _guard_pangu_train_engram_no_checkpoint_backend,
    "guard_pangu_train_engram_fp32_main_grad_and_reduce": _guard_pangu_train_engram_fp32_main_grad_and_reduce,
    "guard_pangu_train_mhc_branch_join_and_saved_state": _guard_pangu_train_mhc_branch_join_and_saved_state,
    "guard_pangu_train_mhc_replay_exclusivity": _guard_pangu_train_mhc_replay_exclusivity,
    "guard_pangu_train_dsa_causal_topk_and_cache": _guard_pangu_train_dsa_causal_topk_and_cache,
    "guard_pangu_train_dsa_kl_and_replica_sync": _guard_pangu_train_dsa_kl_and_replica_sync,
    "guard_pangu_train_dsa_pure_kv_cp": _guard_pangu_train_dsa_pure_kv_cp,
    "guard_pangu_train_ccu_domain_budget": _guard_pangu_train_ccu_domain_budget,
    "guard_pangu_train_ccu_follow_actual_ep_and_tp_groups": _guard_pangu_train_ccu_follow_actual_ep_and_tp_groups,
    "guard_pangu_train_kvcp_document_scoped_splits": _guard_pangu_train_kvcp_document_scoped_splits,
    "guard_pangu_train_kvcp_group_factorization": _guard_pangu_train_kvcp_group_factorization,
    "guard_pangu_train_kvcp_q_permutation_kv_accumulation": _guard_pangu_train_kvcp_q_permutation_kv_accumulation,
    "guard_pangu_train_kvcp_sink_and_future_boundaries": _guard_pangu_train_kvcp_sink_and_future_boundaries,
    "guard_pangu_train_dp_sampler_bijection_and_layout": _guard_pangu_train_dp_sampler_bijection_and_layout,
    "guard_pangu_train_dp_text_strided_mbs1_4k": _guard_pangu_train_dp_text_strided_mbs1_4k,
    "guard_pangu_train_fastvit_first_epoch_inverse_map": _guard_pangu_train_fastvit_first_epoch_inverse_map,
    "guard_pangu_train_raw_repack_capacity_and_critical_work": _guard_pangu_train_raw_repack_capacity_and_critical_work,
    "guard_pangu_train_dp_effective_tokens_and_head_denominators": _guard_pangu_train_dp_effective_tokens_and_head_denominators,
    "guard_pangu_train_ha_replica_and_commit_boundary": _guard_pangu_train_ha_replica_and_commit_boundary,
    "guard_pangu_train_ha_1024_ep64_muon_domain": _guard_pangu_train_ha_1024_ep64_muon_domain,
    "guard_pangu_train_ha_clean_replay_iteration": _guard_pangu_train_ha_clean_replay_iteration,
    "guard_pangu_train_dcp_publish_after_persist": _guard_pangu_train_dcp_publish_after_persist,
    "guard_pangu_train_dcp_resume_compatible_layout": _guard_pangu_train_dcp_resume_compatible_layout,
    "guard_pangu_train_dcp_master_and_forward_scale": _guard_pangu_train_dcp_master_and_forward_scale,
    "guard_pangu_train_dcp_preemption_requires_data_quorum": _guard_pangu_train_dcp_preemption_requires_data_quorum,
}

OPENPANGU_SERVE_GUARDS: Dict[str, Callable[[Any], bool]] = {
    "guard_pangu_serve_pd_pool_lifetime": _guard_pangu_serve_pd_pool_lifetime,
    "guard_pangu_serve_prefix_replay": _guard_pangu_serve_prefix_replay,
    "guard_pangu_serve_prefill_partition": _guard_pangu_serve_prefill_partition,
    "guard_pangu_serve_graph_state": _guard_pangu_serve_graph_state,
    "guard_pangu_serve_mixed_precision": _guard_pangu_serve_mixed_precision,
    "guard_pangu_serve_beam_lineage": _guard_pangu_serve_beam_lineage,
    "guard_pangu_serve_stream_capacity": _guard_pangu_serve_stream_capacity,
    "guard_pangu_serve_user_kv_fence": _guard_pangu_serve_user_kv_fence,
}

OPENPANGU_RL_GUARDS: Dict[str, Callable[[Any], bool]] = {
    "guard_pangu_rl_tail_credit_and_turn_boundary": _guard_pangu_rl_tail_credit_and_turn_boundary,
    "guard_pangu_rl_unique_response_and_score_alignment": _guard_pangu_rl_unique_response_and_score_alignment,
    "guard_pangu_rl_terminal_reward_and_timeout_budget": _guard_pangu_rl_terminal_reward_and_timeout_budget,
    "guard_pangu_rl_versioned_refit_and_pool_ownership": _guard_pangu_rl_versioned_refit_and_pool_ownership,
    "guard_pangu_rl_runtime_readiness_and_npu_release": _guard_pangu_rl_runtime_readiness_and_npu_release,
    "guard_pangu_rl_shard_epoch_and_claim_ownership": _guard_pangu_rl_shard_epoch_and_claim_ownership,
    "guard_pangu_rl_route_lifetime_and_conntrack_budget": _guard_pangu_rl_route_lifetime_and_conntrack_budget,
    "guard_pangu_rl_push_backpressure_and_image_readiness": _guard_pangu_rl_push_backpressure_and_image_readiness,
}

OPENPANGU_OP_GUARDS: Dict[str, Callable[[Any], bool]] = {
    "guard_pangu_op_grouped_sfa_shared_topk_contract": _guard_pangu_op_grouped_sfa_shared_topk_contract,
    "guard_pangu_op_indexer_arch_adaptive_cube_offload": _guard_pangu_op_indexer_arch_adaptive_cube_offload,
    "guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap": _guard_pangu_op_mhc_3bf16_stack_and_sinkhorn_overlap,
    "guard_pangu_op_a950_dual_axis_mx_quant_contract": _guard_pangu_op_a950_dual_axis_mx_quant_contract,
    "guard_pangu_op_pypto_engram_and_recompute_qat_alignment": _guard_pangu_op_pypto_engram_and_recompute_qat_alignment,
    "guard_pangu_op_moonep_urma_single_owner_poison_fence": _guard_pangu_op_moonep_urma_single_owner_poison_fence,
}

OPENPANGU_GUARDS: Dict[str, Callable[[Any], bool]] = {
    **OPENPANGU_TRAIN_GUARDS,
    **OPENPANGU_SERVE_GUARDS,
    **OPENPANGU_RL_GUARDS,
    **OPENPANGU_OP_GUARDS,
}

TRAINING_GUARD_REGISTRY.update(OPENPANGU_GUARDS)


# ---------------------------------------------------------------------------
# Source Verification (`refs/openpangu/<repo>/...`)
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


def _resolve_openpangu_root(refs: Path) -> Optional[Path]:
    refs_path = Path(refs)
    if refs_path.is_symlink() or not refs_path.is_dir():
        raise FileNotFoundError(f"refs directory not found: {refs_path.name}")
    sub = refs_path / "openpangu"
    if sub.is_dir() and not sub.is_symlink():
        return sub
    if any((refs_path / repo_dir).is_dir() for repo_dir in OPENPANGU_REPO_DIRS.values()):
        return refs_path
    return None


def _resolve_openpangu_source(openpangu_root: Path, src: SourceRef) -> Path:
    repo_folder = OPENPANGU_REPO_DIRS.get(src.repo)
    if repo_folder is None:
        raise ValueError(f"unknown openPangu SourceRef repo: {src.repo}")
    repo_dir = openpangu_root / repo_folder
    if repo_dir.is_symlink() or not repo_dir.is_dir():
        raise FileNotFoundError(f"missing openPangu reference repository: {repo_folder}")
    rev = _read_repo_revision(repo_dir)
    if rev is not None and rev != src.revision:
        raise ValueError(f"{repo_folder} revision mismatch: expected {src.revision}, found {rev}")
    return repo_dir / src.path


def _verify_openpangu_anchor(file_path: Path, src: SourceRef) -> None:
    if file_path.is_symlink() or not file_path.is_file():
        raise FileNotFoundError(f"missing source anchor file for {src.repo}:{src.path}")
    text = file_path.read_text("utf-8", errors="replace")
    lines = text.splitlines()
    if src.line < 1 or src.line > max(1, len(lines)):
        raise ValueError(f"source line {src.line} out of bounds in {src.repo}:{src.path}")
    if src.symbol and src.symbol not in text:
        raise ValueError(f"symbol {src.symbol} not found in {src.repo}:{src.path}")


# ---------------------------------------------------------------------------
# Unified openPangu Full-Stack Ingestor
# ---------------------------------------------------------------------------


class OpenPanguInfraIngestor:
    """Offline-first ingestor for all 58 openPangu full-stack atoms, 8 KIR leaves, and 30 lessons."""

    DEFAULT_ATOM_SEEDS: Tuple[Path, ...] = (
        OPENPANGU_TRAINING_ATOMS_PATH,
        OPENPANGU_SERVING_ATOMS_PATH,
        OPENPANGU_RL_ATOMS_PATH,
        OPENPANGU_OP_ATOMS_PATH,
    )
    DEFAULT_LESSON_SEEDS: Tuple[Path, ...] = (
        OPENPANGU_TRAINING_LESSONS_PATH,
        OPENPANGU_SERVING_LESSONS_PATH,
        OPENPANGU_RL_LESSONS_PATH,
        OPENPANGU_OP_LESSONS_PATH,
    )

    def __init__(
        self,
        atom_seed_paths: Optional[Sequence[Path]] = None,
        lesson_seed_paths: Optional[Sequence[Path]] = None,
        kir_seed_path: Optional[Path] = None,
    ) -> None:
        self.atom_seed_paths: Tuple[Path, ...] = (
            tuple(Path(p) for p in atom_seed_paths)
            if atom_seed_paths is not None
            else self.DEFAULT_ATOM_SEEDS
        )
        self.lesson_seed_paths: Tuple[Path, ...] = (
            tuple(Path(p) for p in lesson_seed_paths)
            if lesson_seed_paths is not None
            else self.DEFAULT_LESSON_SEEDS
        )
        self.kir_seed_path: Path = (
            Path(kir_seed_path) if kir_seed_path is not None else OPENPANGU_OP_KIR_ATOMS_PATH
        )

    def kir_atoms(self) -> List[KnowledgeAtomIR]:
        return build_openpangu_kir_atoms(self.kir_seed_path)

    def _validate_atom(self, atom: Atom, known_kir_ids: Set[str]) -> None:
        safe_payload(atom)
        if not OPENPANGU_ATOM_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid openPangu atom_id: {atom.atom_id}")
        if not atom.applies:
            raise ValueError(f"atom {atom.atom_id} missing applies")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not atom.guards:
            raise ValueError(f"atom {atom.atom_id} missing guards")
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for g in atom.guards:
            if g not in OPENPANGU_GUARDS:
                raise ValueError(f"atom {atom.atom_id} references unregistered openPangu guard {g}")
        for src in atom.sources:
            exp_rev = EXPECTED_OPENPANGU_REVISIONS.get(src.repo)
            if exp_rev is None:
                raise ValueError(f"atom {atom.atom_id} references unknown openPangu repo {src.repo}")
            if src.revision != exp_rev:
                raise ValueError(
                    f"atom {atom.atom_id} source {src.repo} revision {src.revision} != {exp_rev}"
                )
        for link in atom.links:
            if link.src != atom.atom_id:
                raise ValueError(f"atom {atom.atom_id} link src mismatch: {link.src}")
        for kid in atom.kir_ids:
            if kid not in known_kir_ids:
                raise ValueError(f"atom {atom.atom_id} references unknown KIR primitive {kid}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        """Load and validate all 58 openPangu system atoms across Training, Serving, RL, and Op."""
        TRAINING_GUARD_REGISTRY.update(OPENPANGU_GUARDS)
        kir_kb = KIRKnowledgeBase.load_or_default()
        known_kir_ids = set(kir_kb._atoms.keys()) | {k.atom_id for k in self.kir_atoms()}

        by_id: Dict[str, Atom] = {}
        for seed_path in self.atom_seed_paths:
            if not seed_path.is_file() or seed_path.is_symlink():
                raise FileNotFoundError(f"openPangu atoms seed not found: {seed_path.name}")
            raw_txt = seed_path.read_text("utf-8")
            if sanitize_text(raw_txt) != raw_txt:
                raise ValueError(f"unsanitized text in {seed_path.name}")
            raw = loads(raw_txt)
            entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
            if not isinstance(entries, list):
                raise ValueError(f"invalid atoms structure in {seed_path.name}")
            for item in entries:
                atom = decode(Atom, item)
                self._validate_atom(atom, known_kir_ids=known_kir_ids)
                if atom.atom_id in by_id:
                    raise ValueError(f"duplicate openPangu atom_id: {atom.atom_id}")
                by_id[atom.atom_id] = atom

        for atom in by_id.values():
            for link in atom.links:
                if link.dst.startswith("ATOM-PANGU-") and link.dst not in by_id:
                    raise ValueError(f"atom {atom.atom_id} links to missing openPangu atom {link.dst}")

        atoms = list(by_id.values())

        if refs is not None:
            openpangu_root = _resolve_openpangu_root(Path(refs))
            if openpangu_root is not None:
                for atom in atoms:
                    for src in atom.sources:
                        resolved = _resolve_openpangu_source(openpangu_root, src)
                        _verify_openpangu_anchor(resolved, src)

        return atoms

    def lessons(self, refs: Optional[Path] = None) -> List[Lesson]:
        """Load and validate all 30 7-slot openPangu lessons across Training, Serving, RL, and Op."""
        TRAINING_GUARD_REGISTRY.update(OPENPANGU_GUARDS)
        known_atom_ids = {a.atom_id for a in self.ingest(None)}
        openpangu_root = _resolve_openpangu_root(Path(refs)) if refs is not None else None

        out: List[Lesson] = []
        seen_ids: Set[str] = set()
        for seed_path in self.lesson_seed_paths:
            if not seed_path.is_file() or seed_path.is_symlink():
                raise FileNotFoundError(f"openPangu lessons seed not found: {seed_path.name}")
            raw_txt = seed_path.read_text("utf-8")
            if sanitize_text(raw_txt) != raw_txt:
                raise ValueError(f"unsanitized text in {seed_path.name}")
            raw = loads(raw_txt)
            entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
            if not isinstance(entries, list):
                raise ValueError(f"invalid lessons structure in {seed_path.name}")
            for item in entries:
                lesson = decode(Lesson, item)
                safe_payload(lesson)
                if not OPENPANGU_LESSON_ID_RE.fullmatch(lesson.lesson_id):
                    raise ValueError(f"invalid openPangu lesson_id: {lesson.lesson_id}")
                if lesson.lesson_id in seen_ids:
                    raise ValueError(f"duplicate openPangu lesson_id: {lesson.lesson_id}")
                seen_ids.add(lesson.lesson_id)
                # Validate all 7 slots: pitfall, root_cause, trigger_condition, fix, guard, source, atom_ids/evidence_ids
                for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
                    if len(getattr(lesson, slot).strip()) < 16:
                        raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
                if lesson.guard not in OPENPANGU_GUARDS:
                    raise ValueError(
                        f"lesson {lesson.lesson_id} references unregistered openPangu guard {lesson.guard}"
                    )
                exp_rev = EXPECTED_OPENPANGU_REVISIONS.get(lesson.source.repo)
                if exp_rev is None or lesson.source.revision != exp_rev:
                    raise ValueError(
                        f"lesson {lesson.lesson_id} source {lesson.source.repo} revision mismatch: {lesson.source.revision}"
                    )
                if not lesson.source.path or not lesson.source.symbol or lesson.source.line < 1:
                    raise ValueError(f"lesson {lesson.lesson_id} incomplete source anchor")
                if not lesson.atom_ids:
                    raise ValueError(f"lesson {lesson.lesson_id} missing bound atom_ids")
                for aid in lesson.atom_ids:
                    if aid not in known_atom_ids:
                        raise ValueError(f"lesson {lesson.lesson_id} binds unknown atom_id {aid}")
                if lesson.status == "validated" and not lesson.evidence_ids:
                    raise ValueError(f"validated lesson {lesson.lesson_id} requires evidence_ids")
                if openpangu_root is not None:
                    resolved = _resolve_openpangu_source(openpangu_root, lesson.source)
                    _verify_openpangu_anchor(resolved, lesson.source)
                out.append(lesson)
        return out

    def domain_breakdown(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested openPangu atom IDs by domain (`training`, `serving`, `rl`, `op`)."""
        atoms = self.ingest(None)
        return {
            "training": tuple(a.atom_id for a in atoms if a.atom_id.startswith("ATOM-PANGU-TRAIN-")),
            "serving": tuple(a.atom_id for a in atoms if a.atom_id.startswith("ATOM-PANGU-SERVE-")),
            "rl": tuple(a.atom_id for a in atoms if a.atom_id.startswith("ATOM-PANGU-RL-")),
            "op": tuple(a.atom_id for a in atoms if a.atom_id.startswith("ATOM-PANGU-OP-")),
        }


__all__ = [
    "EXPECTED_OPENPANGU_REVISIONS",
    "OPENPANGU_ATOM_ID_RE",
    "OPENPANGU_GUARDS",
    "OPENPANGU_KIR_ID_RE",
    "OPENPANGU_KIR_PROVENANCE",
    "OPENPANGU_LESSON_ID_RE",
    "OPENPANGU_OP_ATOMS_PATH",
    "OPENPANGU_OP_GUARDS",
    "OPENPANGU_OP_KIR_ATOMS_PATH",
    "OPENPANGU_OP_LESSONS_PATH",
    "OPENPANGU_REPO_DIRS",
    "OPENPANGU_RL_ATOMS_PATH",
    "OPENPANGU_RL_GUARDS",
    "OPENPANGU_RL_LESSONS_PATH",
    "OPENPANGU_SEEDS_DIR",
    "OPENPANGU_SERVE_GUARDS",
    "OPENPANGU_SERVING_ATOMS_PATH",
    "OPENPANGU_SERVING_LESSONS_PATH",
    "OPENPANGU_TRAINING_ATOMS_PATH",
    "OPENPANGU_TRAINING_LESSONS_PATH",
    "OPENPANGU_TRAIN_GUARDS",
    "OpenPanguInfraIngestor",
    "build_openpangu_kir_atoms",
]
