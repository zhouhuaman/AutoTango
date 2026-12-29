"""Ascend RL Ecosystem Knowledge Distiller for AutoTango v5.0 (verl + MindSpeed-RL + R01..R05).

Formalizes 30 high-impact Ascend 910B2 / 950DT Reinforcement Learning (GRPO / PPO / RLVR)
architectural and kernel-level optimizations across five full-stack pillars into 100% original
structured `ATOM-RL-*` atoms, 19 `LL-RL-*` guardrail lessons, and 19 executable `FSIR` guards:

  1. Single-NPU Colocated GRPO & NPU Fused Kernels / Optimizers (R01 2.21x):
     FSDP2 Actor + TP1 vLLM-Ascend Rollout colocated `VLLM_SLEEP_LEVEL=1` switching,
     `npu_flash_attention` 1D `TND` variable-length `rmpad` unpadding, chunked fused LM-head
     target-token FP32 online LogSumExp logprob extraction, grouped multi-tensor fused AdamW
     with persistent FP32 master shards, persistent Paged KV pool reuse, and zero hot-loop
     host-device synchronization.
  2. Dual-NPU Online GRPO / PPO Order-of-Magnitude Architectural Breakthroughs
     (R02 5.99x & R03 16.43x):
     Long-lived resident Actor/Rollout workers bypassing Ray ObjectStore CPU tensor pickling,
     bucketed direct HCCL / NPU IPC (with POSIX shared-memory fallback) `policy_transfer`,
     3D-HybridEngine zero-redundancy resharding, intra-step microbatch pipelining under a
     strict `policy_lag == 0` step-boundary freshness barrier, lightweight custom
     `ascend_decoder` (`ACLGraph` static decode capture + on-device Top-K/Top-P batch
     generation), and 4-role PPO (1.7B Actor/Ref + 0.6B Critic/RM) cooperative 2-NPU
     placement with `inference_mode` Ref/RM isolation and fused FP32 GAE + KL reverse scan.
  3. Variable-Length Rollout Load Balancing & LFM2.5 Hybrid Architecture Adaptation (R04 1.49x):
     Dynamic `rollout_load_balancer` LPT sequence-length scheduling, Karmarkar-Karp variable-
     length microbatch token balancing with exact global response-token loss normalization,
     LFM2.5 packed-sequence `K-1` causal short-conv state zeroing (`LL-RL-001`), de-interleaved
     `(B, C, x)` FSDP2-to-TP2 gated conv resharding, and Sleep-Mode hybrid KV + conv-slot caps.
  4. OpenBuild Zero-Ray In-Process GRPO Engine (R05 3.00x):
     Direct `torchrun + HCCL` zero-Ray dual-NPU engine, in-process zero-copy weight view sharing
     eliminating 100% cross-process weight transfer and duplicate inference weights, pre-warmed
     `StaticCache + ACLGraph` fused generation-training loop, per-step `policy_version` refresh
     verification with 5-tuple deterministic seed provenance, and workload-invariant continuity.
  5. MindSpeed-RL Ascend-Native Mechanisms:
     Static Weight Resharding Table (`MegatronShardingManager` + `MegatronStyleVllmWeightContainer`
     + `WeightAdaptor` + contiguous aligned `ModelWeightBuffer`), `tp_size`-aligned Dynamic
     Packing (`preprocess_packed_seqs` + `balanced_bin_packing`), persistent cross-step HCCL
     process-group reuse, `GRPOTransferDock` / `TransferQueueManager` column-streaming partial
     rollouts, and `IntegratedWorker` shared-backbone double-buffered async offload.

Remains 100% offline-ready from sanitized JSON seeds while supporting live AST and SHA-256
anchor verification against `refs_v4/verl`, `refs_v4/MindSpeed-RL`, and `refs_v4/ascendinfrabench`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple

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
from autotango.training.storage import safe_payload

SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds"
RL_ECOSYSTEM_ATOMS_SEED_PATH: Path = SEEDS_DIR / "rl_ecosystem_atoms.json"
RL_ECOSYSTEM_LESSONS_SEED_PATH: Path = SEEDS_DIR / "rl_ecosystem_lessons.json"
DEFAULT_RL_SUMMARY_PATH: Path = (
    REPO_ROOT / "refs_v4" / "ascendinfrabench" / "rl_serving_best_runs" / "summary.json"
)

RL_ATOM_ID_RE = re.compile(r"^ATOM-RL-[0-9]{2}-[A-Z0-9-]+$")
RL_LESSON_ID_RE = re.compile(r"^LL-RL-[0-9]{3,}$")

EXPECTED_RL_REVISIONS: Dict[str, str] = {
    **EXPECTED_REVISIONS,
    "verl": "5b337616684d",
    "mindspeed_rl": "adb494ad777e",
    "ascendinfrabench": "afef73292b92",
    "ascendinfrabench_best_runs": "e30dc95ec4b3",
}

RL_ECOSYSTEM_FAMILIES: Tuple[str, ...] = (
    "r01_colocated_grpo_npu_fusion",
    "r02_r03_online_grpo_ppo_breakthrough",
    "r04_varlen_balance_lfm25_hybrid",
    "r05_openbuild_zero_ray_grpo",
    "mindspeed_rl_ascend_native",
)

# Cross-ecosystem atom references preserved on LL-RL-001 so unified session lesson maps
# retain both v4.1 GPU2ASCEND and v5.0 RL ecosystem bindings seamlessly.
KNOWN_CROSS_ECOSYSTEM_RL_ATOMS: Tuple[str, ...] = (
    "ATOM-GPU2ASCEND-RL-05-PACKED-DOC-LFM25-CONV-STATE-RESET",
    "ATOM-GPU2ASCEND-SERVE-10-LFM25-HYBRID-CONV-KV-POOL",
)


@dataclass(frozen=True)
class RLTechniqueSpec:
    """Formal catalogue record binding each distilled RL atom to its family, guard, lesson, and tasks."""

    index: int
    family: str
    atom_id: str
    lesson_id: str
    guard_id: str
    target_tasks: Tuple[str, ...]


RL_TECHNIQUE_SPECS: Tuple[RLTechniqueSpec, ...] = (
    # Pillar 1: Single-NPU Colocated GRPO & NPU Fused Kernels / Optimizers (R01)
    RLTechniqueSpec(
        1,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-01-COLOC-FSDP2-TP1-SLEEP-WAKE-LEVEL1",
        "LL-RL-009",
        "guard_rl_sleep_level1_and_kv_reuse",
        ("R01", "R04"),
    ),
    RLTechniqueSpec(
        2,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-02-NPU-FA-RMPAD-TND-VARLEN-PACK",
        "LL-RL-010",
        "guard_rl_npu_rmpad_tnd_flash_attn",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    RLTechniqueSpec(
        3,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-03-FUSED-LM-HEAD-SELECTIVE-LOGPROB",
        "LL-RL-011",
        "guard_rl_fused_lm_head_fp32_logprob",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    RLTechniqueSpec(
        4,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-04-LOCAL-SHARD-MULTI-TENSOR-FUSED-ADAMW",
        "LL-RL-012",
        "guard_rl_fp32_master_and_fused_optim",
        ("R01", "R02", "R03", "R05"),
    ),
    RLTechniqueSpec(
        5,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-05-PERSISTENT-PAGED-KV-POOL-NO-REALLOC",
        "LL-RL-009",
        "guard_rl_sleep_level1_and_kv_reuse",
        ("R01", "R04"),
    ),
    RLTechniqueSpec(
        6,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-06-ZERO-HOST-SYNC-LAZY-WORKER-INIT",
        "LL-RL-013",
        "guard_rl_no_hotloop_host_sync",
        ("R01", "R02", "R03", "R04"),
    ),
    # Pillar 2: Dual-NPU Online GRPO / PPO Order-of-Magnitude Breakthroughs (R02 5.99x / R03 16.43x)
    RLTechniqueSpec(
        7,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-07-RESIDENT-WORKER-RAY-OBJSTORE-BYPASS",
        "LL-RL-014",
        "guard_rl_zero_ray_objstore_pickle",
        ("R02", "R03"),
    ),
    RLTechniqueSpec(
        8,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-08-BUCKETED-DIRECT-HCCL-IPC-POLICY-TRANSFER",
        "LL-RL-015",
        "guard_rl_bucketed_policy_transfer_completeness",
        ("R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        9,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-09-3D-HYBRID-ENGINE-ZERO-REDUNDANCY-RESHARD",
        "LL-RL-012",
        "guard_rl_fp32_master_and_fused_optim",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        10,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-10-DISAGG-ACTOR-ROLLOUT-ONPOLICY-PIPELINE",
        "LL-RL-016",
        "guard_rl_strict_on_policy_version_barrier",
        ("R02", "R03"),
    ),
    RLTechniqueSpec(
        11,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-11-CUSTOM-ASCEND-DECODER-ACLGRAPH-BATCH-GEN",
        "LL-RL-017",
        "guard_rl_ascend_decoder_graph_and_sampling",
        ("R03", "R05"),
    ),
    RLTechniqueSpec(
        12,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-12-PPO-4ROLE-DUAL-NPU-COOPERATIVE-PLACEMENT",
        "LL-RL-018",
        "guard_rl_ppo_4role_isolation_and_no_thrash",
        ("R03",),
    ),
    RLTechniqueSpec(
        13,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-13-PPO-FROZEN-REF-RM-INFERENCE-BATCH-SHARE",
        "LL-RL-018",
        "guard_rl_ppo_4role_isolation_and_no_thrash",
        ("R03",),
    ),
    RLTechniqueSpec(
        14,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-14-FUSED-FP32-GAE-KL-EOS-MASK-SCAN",
        "LL-RL-019",
        "guard_rl_fp32_gae_kl_eos_mask",
        ("R02", "R03"),
    ),
    # Pillar 3: Variable-Length Rollout Load Balancing & LFM2.5 Hybrid Adaptation (R04 1.49x)
    RLTechniqueSpec(
        15,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-15-ROLLOUT-LPT-SEQLEN-LOAD-BALANCER",
        "LL-RL-020",
        "guard_rl_lpt_load_balance_and_global_token_norm",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        16,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-16-KARMARKAR-KARP-MICROBATCH-TOKEN-BALANCE",
        "LL-RL-020",
        "guard_rl_lpt_load_balance_and_global_token_norm",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    RLTechniqueSpec(
        17,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-17-LFM25-PACKED-SHORT-CONV-BOUNDARY-ZERO",
        "LL-RL-001",
        "guard_rl_lfm25_packed_conv_boundary_reset",
        ("R04",),
    ),
    RLTechniqueSpec(
        18,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-18-LFM25-BCX-DEINTERLEAVED-TP2-CONV-SHARD",
        "LL-RL-021",
        "guard_rl_lfm25_tp2_bcx_and_hybrid_cache",
        ("R04",),
    ),
    RLTechniqueSpec(
        19,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-19-LFM25-TP2-HYBRID-KV-CONV-STATE-SLEEP-CAP",
        "LL-RL-021",
        "guard_rl_lfm25_tp2_bcx_and_hybrid_cache",
        ("R04",),
    ),
    # Pillar 4: OpenBuild Zero-Ray In-Process GRPO Engine (R05 3.00x)
    RLTechniqueSpec(
        20,
        "r05_openbuild_zero_ray_grpo",
        "ATOM-RL-20-OPENBUILD-TORCHRUN-HCCL-ZERO-RAY-ENGINE",
        "LL-RL-022",
        "guard_rl_openbuild_inproc_zero_ray_version_sync",
        ("R05",),
    ),
    RLTechniqueSpec(
        21,
        "r05_openbuild_zero_ray_grpo",
        "ATOM-RL-21-IN-PROCESS-ZERO-COPY-WEIGHT-VIEW-SHARING",
        "LL-RL-022",
        "guard_rl_openbuild_inproc_zero_ray_version_sync",
        ("R05",),
    ),
    RLTechniqueSpec(
        22,
        "r05_openbuild_zero_ray_grpo",
        "ATOM-RL-22-STATIC-KV-ACLGRAPH-FUSED-ROLLOUT-TRAIN-LOOP",
        "LL-RL-017",
        "guard_rl_ascend_decoder_graph_and_sampling",
        ("R05",),
    ),
    RLTechniqueSpec(
        23,
        "r05_openbuild_zero_ray_grpo",
        "ATOM-RL-23-PER-STEP-POLICY-VERSION-AND-SEED-PROVENANCE",
        "LL-RL-022",
        "guard_rl_openbuild_inproc_zero_ray_version_sync",
        ("R02", "R05"),
    ),
    RLTechniqueSpec(
        24,
        "r05_openbuild_zero_ray_grpo",
        "ATOM-RL-24-RL-WORKLOAD-INVARIANCE-AND-RESTART-PROBE",
        "LL-RL-023",
        "guard_rl_workload_invariance_and_probe_continuity",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    # Pillar 5: MindSpeed-RL Ascend-Native Mechanisms
    RLTechniqueSpec(
        25,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-25-MSRL-WEIGHT-RESHARDING-TABLE-BUFFER",
        "LL-RL-024",
        "guard_rl_msrl_resharding_table_alignment",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        26,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-26-MSRL-TP-ALIGNED-DYNAMIC-PACKING",
        "LL-RL-026",
        "guard_rl_msrl_packing_dock_and_offload",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        27,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-27-MSRL-PERSISTENT-HCCL-GROUP-REUSE",
        "LL-RL-025",
        "guard_rl_msrl_persistent_hccl_group_reuse",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    RLTechniqueSpec(
        28,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-28-MSRL-TRANSFER-DOCK-STREAMING-PARTIAL-ROLLOUT",
        "LL-RL-026",
        "guard_rl_msrl_packing_dock_and_offload",
        ("R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        29,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-29-MSRL-INTEGRATED-WORKER-BACKBONE-OFFLOAD",
        "LL-RL-026",
        "guard_rl_msrl_packing_dock_and_offload",
        ("R01", "R03"),
    ),
    RLTechniqueSpec(
        30,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-30-MSRL-DYNAMIC-SAMPLING-ZERO-VAR-FILTER",
        "LL-RL-023",
        "guard_rl_workload_invariance_and_probe_continuity",
        ("R01", "R02", "R04"),
    ),
)


# ---------------------------------------------------------------------------
# Executable Ascend 910B2 / 950DT Reinforcement Learning Safety Guardrails
# ---------------------------------------------------------------------------


def _guard_rl_lfm25_packed_conv_boundary_reset(fsir: FSIR) -> bool:
    """Enforce causal short-conv K-1 state zeroing across packed trajectory boundaries (LL-RL-001)."""
    forbidden = {
        "packed_no_conv_state_reset",
        "radix_prefix_share_mutable_conv_slot_without_clone",
        "lfm25_rmpad_no_cu_seqlens_conv_zero",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.routing_bucket == "conv_bleed_across_docs":
        return False
    return True


def _guard_rl_sleep_level1_and_kv_reuse(fsir: FSIR) -> bool:
    """Enforce NPU VLLM_SLEEP_LEVEL=1, persistent Paged KV pool reuse, and post-wake prefix flush."""
    forbidden = {
        "vllm_ascend_sleep_level2_unsupported",
        "rebuild_kv_cache_every_rl_step",
        "wake_without_kv_prefix_flush",
        "uncapped_sleep_kv_blocks_oom",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_npu_rmpad_tnd_flash_attn(fsir: FSIR) -> bool:
    """Reject 4D padded RL attention masks and host Python unpadding loops in TND rmpad execution."""
    forbidden = {
        "dense_4d_rl_padding_mask",
        "host_python_loop_rmpad_unpad",
        "missing_actual_seq_qkvlen_tnd",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    return fsir.workload.seq_len > 0 and fsir.sched.micro_tokens > 0


def _guard_rl_fused_lm_head_fp32_logprob(fsir: FSIR) -> bool:
    """Reject full-vocab padded FP32 logit materialization, BF16 KL cancellation, and double label shifts."""
    forbidden = {
        "full_padded_fp32_vocab_logits",
        "bf16_kl_accum",
        "bf16_logprob_ratio_cancellation",
        "ulysses_double_roll_shift_labels",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_fp32_master_and_fused_optim(fsir: FSIR) -> bool:
    """Enforce persistent FP32 master weights across sleep/reshard transitions and batched fused AdamW."""
    forbidden = {
        "drop_fp32_master_on_rollout_sleep",
        "bf16_master_overwrite_on_ckpt",
        "per_param_unbatched_rl_adamw",
        "hybrid_reshard_duplicate_full_weights",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.virtual_optimizer and fsir.sched.optimizer == "muon":
        return False
    return True


def _guard_rl_no_hotloop_host_sync(fsir: FSIR) -> bool:
    """Reject per-microbatch .item()/stream-sync stalls and cold Ray worker reimports inside RL hot loops."""
    forbidden = {
        "per_microbatch_host_item_sync",
        "per_step_npu_stream_synchronize_hotloop",
        "eager_cold_ray_worker_reimport",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_zero_ray_objstore_pickle(fsir: FSIR) -> bool:
    """Reject Ray Plasma ObjectStore CPU tensor pickling and per-step rollout worker teardown/respawn."""
    forbidden = {
        "ray_objstore_cpu_tensor_pickle",
        "per_step_worker_teardown_respawn",
        "driver_cpu_state_dict_gather",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_bucketed_policy_transfer_completeness(fsir: FSIR) -> bool:
    """Enforce aligned bucket views, oversized tensor fallback, and NPU IPC-to-SHM safety in policy_transfer."""
    forbidden = {
        "unaligned_bucket_dtype_view",
        "drop_oversized_bucket_parameter",
        "force_unsupported_npu_cuda_ipc_no_shm_fallback",
        "partial_tensor_refresh_skip",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_strict_on_policy_version_barrier(fsir: FSIR) -> bool:
    """Forbid cross-step stale policy rollouts (policy_lag > 0) when online policy freshness is required."""
    forbidden = {
        "async_stale_policy_lag_gt_0",
        "rollout_before_policy_barrier",
        "unverified_policy_version_drift",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.anticipatory and fsir.parallel.pp > 1:
        return False
    return True


def _guard_rl_ascend_decoder_graph_and_sampling(fsir: FSIR) -> bool:
    """Reject stale ACLGraph decode KV/weight bindings, off-by-one Top-P sampling, and heavy server bloat."""
    forbidden = {
        "heavy_http_server_for_short_2npu_ppo",
        "graphed_decode_stale_kv_position_ptr",
        "nucleus_top_p_boundary_off_by_one",
        "wake_stale_aclgraph_ptr",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.precompiled and fsir.graph.ep_overlap != "off":
        return False
    return True


def _guard_rl_ppo_4role_isolation_and_no_thrash(fsir: FSIR) -> bool:
    """Enforce inference_mode isolation on frozen Ref/RM, distinct Actor/Critic buffers, and zero CPU thrash."""
    forbidden = {
        "ref_rm_autograd_enabled",
        "shared_actor_critic_optim_buf",
        "four_role_sequential_cpu_offload_thrash",
        "mutable_ppo_frozen_observation",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_fp32_gae_kl_eos_mask(fsir: FSIR) -> bool:
    """Enforce FP32 GAE (gamma=1.0, lam=0.95) + KL reverse scan with terminal EOS included and pad masked."""
    forbidden = {
        "bf16_gae_reverse_scan",
        "gae_leak_post_eos_padding",
        "gae_exclude_terminal_eos_token",
        "unmasked_advantage_whitening",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_lpt_load_balance_and_global_token_norm(fsir: FSIR) -> bool:
    """Reject skewed FIFO rollout routing and biased per-microbatch local token-mean loss denominators."""
    forbidden = {
        "fifo_skewed_longtail_rollout_routing",
        "per_microbatch_local_token_mean_loss_bias",
        "unbalanced_varlen_dp_straggler",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_lfm25_tp2_bcx_and_hybrid_cache(fsir: FSIR) -> bool:
    """Enforce de-interleaved (B, C, x) TP sharding and capped Sleep-Mode hybrid conv/KV pools on LFM2.5."""
    forbidden = {
        "naive_concat_in_proj_tp_split",
        "unsharded_conv_groups_mismatch",
        "uncapped_hybrid_conv_kv_sleep_blocks",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if "lfm" in fsir.workload.model.lower() and fsir.parallel.tp > 1:
        if fsir.workload.hidden % (2 * fsir.parallel.tp) != 0:
            return False
    return True


def _guard_rl_openbuild_inproc_zero_ray_version_sync(fsir: FSIR) -> bool:
    """Enforce in-process weight refresh version checks, deterministic 5-tuple seeding, and 0-var stability."""
    forbidden = {
        "openbuild_stale_inproc_weight_view",
        "openbuild_unseeded_nondeterministic_rollout",
        "zero_variance_group_nan_or_drop_momentum",
        "openbuild_external_ray_http_daemon",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_workload_invariance_and_probe_continuity(fsir: FSIR) -> bool:
    """Enforce exact step-token conservation, live reward verification, and lossless FP32 restart probes."""
    forbidden = {
        "truncate_rollout_trajs",
        "cached_reward_bypass",
        "reduced_max_new_tokens",
        "drop_zero_var_groups_on_locked_benchmark",
        "probe_drop_fp32_adam_moments",
    }
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.workload.useful_flops <= 0:
        return False
    dp_degree = fsir.parallel.dp_shard * fsir.parallel.dp_replicate
    return fsir.workload.step_tokens == fsir.sched.micro_tokens * dp_degree * fsir.sched.accum


def _guard_rl_msrl_resharding_table_alignment(fsir: FSIR) -> bool:
    """Enforce aligned ModelWeightBuffer resharding, QKV/Gate-Up adaptation, and moe_tp_extend_ep rules."""
    forbidden = {
        "msrl_unpadded_fragmented_weight_reshard",
        "msrl_infer_ep_not_divisible_by_train_ep",
        "msrl_ep_without_moe_tp_extend_ep",
        "msrl_unadapted_qkv_gate_up_layout",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_msrl_persistent_hccl_group_reuse(fsir: FSIR) -> bool:
    """Forbid per-iteration HCCL communicator rebuild/teardown leaks during RL weight resharding & sync."""
    forbidden = {
        "msrl_per_step_hccl_new_group_leak",
        "hccl_ckpt_engine_rebuild_group_every_step",
        "destroy_reshard_allgather_group_per_iter",
    }
    return not bool(forbidden & set(fsir.graph.passes))


def _guard_rl_msrl_packing_dock_and_offload(fsir: FSIR) -> bool:
    """Enforce tp_size-aligned sequence packing, ordered TransferDock stage reads, and pinned async offload."""
    passes = set(fsir.graph.passes)
    forbidden = {
        "msrl_packed_seq_unaligned_to_tp_size",
        "msrl_transfer_dock_premature_column_read",
        "msrl_unpinned_sync_offload_stall",
    }
    if forbidden & passes:
        return False
    if "msrl_require_tp_aligned_pack" in passes:
        if fsir.sched.micro_tokens % max(1, fsir.parallel.tp) != 0:
            return False
    return True


RL_ECOSYSTEM_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    "guard_rl_lfm25_packed_conv_boundary_reset": _guard_rl_lfm25_packed_conv_boundary_reset,
    "guard_rl_sleep_level1_and_kv_reuse": _guard_rl_sleep_level1_and_kv_reuse,
    "guard_rl_npu_rmpad_tnd_flash_attn": _guard_rl_npu_rmpad_tnd_flash_attn,
    "guard_rl_fused_lm_head_fp32_logprob": _guard_rl_fused_lm_head_fp32_logprob,
    "guard_rl_fp32_master_and_fused_optim": _guard_rl_fp32_master_and_fused_optim,
    "guard_rl_no_hotloop_host_sync": _guard_rl_no_hotloop_host_sync,
    "guard_rl_zero_ray_objstore_pickle": _guard_rl_zero_ray_objstore_pickle,
    "guard_rl_bucketed_policy_transfer_completeness": _guard_rl_bucketed_policy_transfer_completeness,
    "guard_rl_strict_on_policy_version_barrier": _guard_rl_strict_on_policy_version_barrier,
    "guard_rl_ascend_decoder_graph_and_sampling": _guard_rl_ascend_decoder_graph_and_sampling,
    "guard_rl_ppo_4role_isolation_and_no_thrash": _guard_rl_ppo_4role_isolation_and_no_thrash,
    "guard_rl_fp32_gae_kl_eos_mask": _guard_rl_fp32_gae_kl_eos_mask,
    "guard_rl_lpt_load_balance_and_global_token_norm": _guard_rl_lpt_load_balance_and_global_token_norm,
    "guard_rl_lfm25_tp2_bcx_and_hybrid_cache": _guard_rl_lfm25_tp2_bcx_and_hybrid_cache,
    "guard_rl_openbuild_inproc_zero_ray_version_sync": _guard_rl_openbuild_inproc_zero_ray_version_sync,
    "guard_rl_workload_invariance_and_probe_continuity": _guard_rl_workload_invariance_and_probe_continuity,
    "guard_rl_msrl_resharding_table_alignment": _guard_rl_msrl_resharding_table_alignment,
    "guard_rl_msrl_persistent_hccl_group_reuse": _guard_rl_msrl_persistent_hccl_group_reuse,
    "guard_rl_msrl_packing_dock_and_offload": _guard_rl_msrl_packing_dock_and_offload,
}

TRAINING_GUARD_REGISTRY.update(RL_ECOSYSTEM_GUARDS)


# ---------------------------------------------------------------------------
# AscendInfraBench R01..R05 Breakthrough Architectural Pattern Distillation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLBestRunBreakthroughPattern:
    """Formalized architectural root-cause analysis for each AscendInfraBench R01..R05 top run."""

    code: str
    peak_ratio: float
    npus: int
    scope: str
    model: str
    paradigm_shift: str
    eliminated_bottlenecks: Tuple[str, ...]
    atom_ids: Tuple[str, ...]
    lesson_ids: Tuple[str, ...]


_RL_BREAKTHROUGH_META: Dict[str, Tuple[int, str, str, str, Tuple[str, ...]]] = {
    "R01": (
        1,
        "Fixed",
        "Qwen3-0.6B",
        "colocated_fsdp2_tp1_sleep_level1_rmpad_tnd_fused_lm_head_and_local_shard_adamw",
        (
            "padded_4d_attention_and_full_vocab_fp32_logit_materialization",
            "per_step_paged_kv_pool_destruction_and_reallocation",
            "per_parameter_single_tensor_adamw_acl_dispatch_tax",
            "hotloop_host_npu_item_sync_and_eager_ray_actor_cold_init",
        ),
    ),
    "R02": (
        2,
        "Joint",
        "Qwen3-1.7B",
        "resident_actor_rollout_zero_ray_pickle_bucketed_hccl_policy_transfer_onpolicy_pipeline",
        (
            "ray_objectstore_cpu_tensor_pickling_and_worker_respawn_overhead",
            "cpu_state_dict_serialization_during_per_step_policy_sync",
            "fixed_batch_padding_waste_and_local_microbatch_token_norm_bias",
            "stale_policy_lag_source_rejection_hazard",
        ),
    ),
    "R03": (
        2,
        "Joint",
        "Qwen3-1.7B + 0.6B RM/Critic",
        "custom_aclgraph_ascend_decoder_dual_npu_4role_cooperative_ppo_fused_fp32_gae_kl",
        (
            "heavyweight_general_http_inference_server_startup_and_ipc_tax",
            "four_role_sequential_cpu_offload_reload_pcie_thrashing",
            "autograd_activation_tracking_on_frozen_ref_and_reward_models",
            "ray_rpc_serialization_and_bf16_gae_kl_eos_mask_drift",
        ),
    ),
    "R04": (
        2,
        "Adapt",
        "LFM2.5-1.2B-Instruct",
        "lpt_seqlen_rollout_load_balancer_packed_short_conv_k_minus_1_zero_and_bcx_tp2_shard",
        (
            "cross_document_causal_short_conv1d_k_minus_1_boundary_bleed",
            "naive_half_slice_of_fused_bcx_gated_conv_projection_under_tp2",
            "longtail_variable_length_rollout_straggler_imbalance",
            "uncapped_sleep_mode_hybrid_conv_state_and_kv_block_overflow",
        ),
    ),
    "R05": (
        2,
        "OpenBuild",
        "Qwen3-1.7B",
        "zero_ray_torchrun_hccl_in_process_weight_view_sharing_static_kv_aclgraph_grpo_loop",
        (
            "entire_ray_cluster_gcs_actor_rpc_and_http_middleware_stack",
            "duplicate_inference_weight_hbm_copy_and_cross_process_weight_transfer",
            "eager_per_token_python_decode_kernel_launch_overhead",
            "unverified_in_place_policy_version_refresh_and_restart_state_drift",
        ),
    ),
}

_OFFLINE_RL_SUMMARY_RATIOS: Dict[str, float] = {
    "R01": 2.2102,
    "R02": 5.9939,
    "R03": 16.4321,
    "R04": 1.4902,
    "R05": 3.0049,
}


# ---------------------------------------------------------------------------
# Offline-First Source Resolution & Static AST / SHA-256 Anchor Verification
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


def _resolve_rl_source(refs_root: Path, src: SourceRef) -> Path:
    """Resolve a SourceRef under `refs_v4` or `autotango` with deterministic revision checks."""
    if src.repo == "verl":
        repo_dir = refs_root / "verl"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"verl revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / "verl" / src.path
    if src.repo == "mindspeed_rl":
        repo_dir = refs_root / "MindSpeed-RL"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"MindSpeed-RL revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / "mindspeed_rl" / src.path
    if src.repo == "ascendinfrabench":
        target = refs_root / "ascendinfrabench" / src.path
        if target.is_file() and not target.is_symlink():
            digest_12 = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            if digest_12 != src.revision:
                raise ValueError(f"ascendinfrabench digest mismatch: expected {src.revision}, found {digest_12}")
        return target
    if src.repo == "ascendinfrabench_best_runs":
        target = refs_root / "ascendinfrabench" / "rl_serving_best_runs" / src.path
        if target.is_file() and not target.is_symlink():
            digest_12 = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            if digest_12 != src.revision:
                raise ValueError(
                    f"ascendinfrabench_best_runs digest mismatch: expected {src.revision}, found {digest_12}"
                )
        return target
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
    if src.repo == "autotango":
        return AUTOTANGO_ROOT / src.path
    raise ValueError(f"unknown SourceRef repo: {src.repo}")


def _verify_rl_anchor(file_path: Path, src: SourceRef) -> None:
    """Verify file existence, line range, and static AST/JSON symbol anchor without executing code."""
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


def _parse_rl_summary_ratios(summary_path: Path) -> Dict[str, float]:
    if summary_path.is_symlink() or not summary_path.is_file():
        raise FileNotFoundError(f"RL summary file not found: {summary_path.name}")
    if summary_path.stat().st_size > 2_000_000:
        raise ValueError("RL summary file exceeds 2MB safety cap")
    raw = loads(summary_path.read_text("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("invalid RL summary JSON object")
    out: Dict[str, float] = {}
    for code in ("R01", "R02", "R03", "R04", "R05"):
        identifier(code)
        entry = raw.get(code)
        if not isinstance(entry, dict) or not isinstance(entry.get("ratio"), (int, float)):
            raise ValueError(f"missing valid ratio for {code} in summary.json")
        out[code] = round(float(entry["ratio"]), 4)
    return out


class RLEcosystemIngestor:
    """Idempotent offline-first distiller for Ascend RL (`verl`, `MindSpeed-RL`, `R01`..`R05`)."""

    def __init__(
        self,
        atoms_seed_path: Optional[Path] = None,
        lessons_seed_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
    ) -> None:
        self.atoms_seed_path = (
            Path(atoms_seed_path) if atoms_seed_path is not None else RL_ECOSYSTEM_ATOMS_SEED_PATH
        )
        self.lessons_seed_path = (
            Path(lessons_seed_path) if lessons_seed_path is not None else RL_ECOSYSTEM_LESSONS_SEED_PATH
        )
        self.summary_path = Path(summary_path) if summary_path is not None else None

    def _validate_atom(self, atom: Atom, known_kir_ids: Optional[Set[str]] = None) -> None:
        safe_payload(atom)
        if not RL_ATOM_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid RL ecosystem atom_id: {atom.atom_id}")
        if not atom.applies:
            raise ValueError(f"atom {atom.atom_id} missing applies scope")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not atom.guards:
            raise ValueError(f"atom {atom.atom_id} missing executable RL safety guards")
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for src in atom.sources:
            exp_rev = EXPECTED_RL_REVISIONS.get(src.repo)
            if exp_rev is not None and src.revision != exp_rev:
                raise ValueError(f"atom {atom.atom_id} source {src.repo} revision {src.revision} != {exp_rev}")
        for g in atom.guards:
            if g not in RL_ECOSYSTEM_GUARDS and g not in TRAINING_GUARD_REGISTRY:
                raise ValueError(f"atom {atom.atom_id} references unregistered guard {g}")
        for link in atom.links:
            if link.src != atom.atom_id:
                raise ValueError(f"atom {atom.atom_id} has link with mismatched src {link.src}")
        if known_kir_ids is not None:
            for kid in atom.kir_ids:
                if kid not in known_kir_ids:
                    raise ValueError(f"atom {atom.atom_id} references unknown KIR primitive {kid}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        """Load, validate, and deduplicate 30 `ATOM-RL-*` atoms (offline-ready, optional live refs check)."""
        if not self.atoms_seed_path.is_file() or self.atoms_seed_path.is_symlink():
            raise FileNotFoundError(f"RL ecosystem atoms seed not found: {self.atoms_seed_path.name}")
        raw_text = self.atoms_seed_path.read_text("utf-8")
        if sanitize_text(raw_text) != raw_text:
            raise ValueError("unsanitized text in RL ecosystem atoms seed")
        raw = loads(raw_text)
        entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid RL ecosystem atoms seed structure")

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
                if link.dst.startswith("ATOM-RL-") and link.dst not in by_id:
                    raise ValueError(f"atom {atom.atom_id} links to missing RL atom {link.dst}")

        atoms = list(by_id.values())

        if refs is not None:
            refs_root = Path(refs)
            if refs_root.is_symlink() or not refs_root.is_dir():
                raise FileNotFoundError(f"refs directory not found: {refs_root.name}")
            for req_sub in ("verl", "MindSpeed-RL", "ascendinfrabench"):
                sub_dir = refs_root / req_sub
                if sub_dir.is_symlink() or not sub_dir.is_dir():
                    raise FileNotFoundError(f"missing required RL reference directory: {req_sub}")
            for atom in atoms:
                for src in atom.sources:
                    resolved = _resolve_rl_source(refs_root, src)
                    _verify_rl_anchor(resolved, src)
            live_sum = refs_root / "ascendinfrabench" / "rl_serving_best_runs" / "summary.json"
            if live_sum.is_file():
                _ = self.best_runs(summary_path=live_sum)

        return atoms

    def lessons(self, refs: Optional[Path] = None) -> List[Lesson]:
        """Load and validate 19 `LL-RL-*` 7-slot Ascend RL guardrail lessons."""
        if not self.lessons_seed_path.is_file() or self.lessons_seed_path.is_symlink():
            raise FileNotFoundError(f"RL ecosystem lessons seed not found: {self.lessons_seed_path.name}")
        raw_text = self.lessons_seed_path.read_text("utf-8")
        if sanitize_text(raw_text) != raw_text:
            raise ValueError("unsanitized text in RL ecosystem lessons seed")
        raw = loads(raw_text)
        entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid RL ecosystem lessons seed structure")

        known_rl_atoms = {a.atom_id for a in self.ingest(None)}
        allowed_atoms = known_rl_atoms | set(KNOWN_CROSS_ECOSYSTEM_RL_ATOMS)
        out: List[Lesson] = []
        seen_ids: Set[str] = set()

        for item in entries:
            lesson = decode(Lesson, item)
            safe_payload(lesson)
            if not RL_LESSON_ID_RE.fullmatch(lesson.lesson_id):
                raise ValueError(f"invalid RL lesson_id: {lesson.lesson_id}")
            if lesson.lesson_id in seen_ids:
                raise ValueError(f"duplicate lesson_id: {lesson.lesson_id}")
            seen_ids.add(lesson.lesson_id)
            for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
                if len(getattr(lesson, slot).strip()) < 24:
                    raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
            if lesson.guard not in RL_ECOSYSTEM_GUARDS:
                raise ValueError(f"lesson {lesson.lesson_id} references unregistered RL guard {lesson.guard}")
            exp_rev = EXPECTED_RL_REVISIONS.get(lesson.source.repo)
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
                if not any(aid in known_rl_atoms for aid in lesson.atom_ids):
                    raise ValueError(f"lesson {lesson.lesson_id} must bind at least one ATOM-RL-* atom")
            for aid in lesson.atom_ids:
                if aid not in allowed_atoms:
                    raise ValueError(f"lesson {lesson.lesson_id} binds unknown atom_id {aid}")
            if refs is not None:
                resolved = _resolve_rl_source(Path(refs), lesson.source)
                _verify_rl_anchor(resolved, lesson.source)
            out.append(lesson)
        return out

    def task_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-RL-*` IDs across AscendInfraBench RL tasks `R01`..`R05`."""
        atoms = self.ingest(None)
        return {
            code: tuple(a.atom_id for a in atoms if code in a.applies or code in a.triggers)
            for code in ("R01", "R02", "R03", "R04", "R05")
        }

    def family_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested `ATOM-RL-*` IDs across the 5 distilled Ascend RL ecosystem pillars."""
        known_ids = {a.atom_id for a in self.ingest(None)}
        return {
            fam: tuple(s.atom_id for s in RL_TECHNIQUE_SPECS if s.family == fam and s.atom_id in known_ids)
            for fam in RL_ECOSYSTEM_FAMILIES
        }

    def best_runs(self, summary_path: Optional[Path] = None) -> Tuple[RLBestRunBreakthroughPattern, ...]:
        """Distill R01..R05 breakthrough ratios and architectural patterns (live or offline)."""
        atoms = self.ingest(None)
        lessons = self.lessons(None)
        atom_to_lessons: Dict[str, Set[str]] = {a.atom_id: set() for a in atoms}
        for les in lessons:
            for aid in les.atom_ids:
                if aid in atom_to_lessons:
                    atom_to_lessons[aid].add(les.lesson_id)
            for a in atoms:
                if les.guard in a.guards:
                    atom_to_lessons[a.atom_id].add(les.lesson_id)

        explicit_path = summary_path if summary_path is not None else self.summary_path
        if explicit_path is not None:
            ratios = _parse_rl_summary_ratios(Path(explicit_path))
        elif DEFAULT_RL_SUMMARY_PATH.is_file() and not DEFAULT_RL_SUMMARY_PATH.is_symlink():
            ratios = _parse_rl_summary_ratios(DEFAULT_RL_SUMMARY_PATH)
        else:
            ratios = dict(_OFFLINE_RL_SUMMARY_RATIOS)

        patterns: List[RLBestRunBreakthroughPattern] = []
        for code in ("R01", "R02", "R03", "R04", "R05"):
            npus, scope, model, paradigm, eliminated = _RL_BREAKTHROUGH_META[code]
            bound_atoms = tuple(a.atom_id for a in atoms if code in a.applies or code in a.triggers)
            bound_lessons: Set[str] = set()
            for aid in bound_atoms:
                bound_lessons |= atom_to_lessons.get(aid, set())
            pat = RLBestRunBreakthroughPattern(
                code=code,
                peak_ratio=ratios[code],
                npus=npus,
                scope=scope,
                model=model,
                paradigm_shift=paradigm,
                eliminated_bottlenecks=eliminated,
                atom_ids=bound_atoms,
                lesson_ids=tuple(sorted(bound_lessons)),
            )
            safe_payload(pat)
            patterns.append(pat)
        return tuple(patterns)


__all__ = [
    "DEFAULT_RL_SUMMARY_PATH",
    "EXPECTED_RL_REVISIONS",
    "KNOWN_CROSS_ECOSYSTEM_RL_ATOMS",
    "RLBestRunBreakthroughPattern",
    "RLTechniqueSpec",
    "RL_ATOM_ID_RE",
    "RL_ECOSYSTEM_ATOMS_SEED_PATH",
    "RL_ECOSYSTEM_FAMILIES",
    "RL_ECOSYSTEM_GUARDS",
    "RL_ECOSYSTEM_LESSONS_SEED_PATH",
    "RL_LESSON_ID_RE",
    "RL_TECHNIQUE_SPECS",
    "RLEcosystemIngestor",
    "_resolve_rl_source",
    "_verify_rl_anchor",
]
