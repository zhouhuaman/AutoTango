"""Ascend RL Ecosystem Knowledge Distiller for AutoTango v5.1 (verl + MindSpeed-RL + R01..R05).

Formalizes 53 high-impact Ascend 910B2 / 950DT Reinforcement Learning (GRPO / PPO / DAPO / RLOO /
OPO / GPG / RLVR) architectural and kernel-level optimizations across five full-stack pillars into
100% original structured `ATOM-RL-*` atoms with executable `RLFSIR` edits, 30 `LL-RL-*` guardrail
lessons, and 30 dual-target executable safety guards (`RLFSIR` + Training `FSIR`):

  1. Single-NPU Colocated GRPO & NPU Fused Kernels / Optimizers (R01 2.21x):
     FSDP2 Actor + TP1 vLLM-Ascend Rollout colocated `VLLM_SLEEP_LEVEL=1` switching,
     `npu_flash_attention` 1D `TND` variable-length `rmpad` unpadding, chunked fused LM-head
     target-token FP32 online LogSumExp logprob extraction, grouped multi-tensor fused AdamW
     with persistent FP32 master shards, persistent Paged KV pool reuse, zero hot-loop
     host-device synchronization, FSDP-Turbo FP32 projection, and LoRA RL fast adapter refits.
  2. Dual-NPU Online GRPO / PPO Order-of-Magnitude Architectural Breakthroughs
     (R02 5.99x & R03 16.43x & Wave 2-A SixBucketResidentUpdater 1.801x / 1.745x):
     Wave 2-A 6-Bucket ZeRO-2 Resident Flat Storage curing FSDP2 `data_ptr()` drift and cutting
     ACLGraph recaptures `8x -> 1x`, long-lived resident Actor/Rollout workers bypassing Ray
     ObjectStore CPU tensor pickling, bucketed direct HCCL / NPU IPC `policy_transfer`,
     3D-HybridEngine zero-redundancy resharding, Megatron-Lite & SGLang / Multi-PD / Mooncake
     KV-offload rollout workers, custom `ascend_decoder`, and 4-role PPO cooperative placement.
  3. Variable-Length Rollout Load Balancing, Online RL Spectrum & LFM2.5 Hybrid Adaptation (R04 1.49x):
     Dynamic `rollout_load_balancer` LPT scheduling, Karmarkar-Karp variable-length microbatch
     balancing, Full DAPO (`clip_ratio_low/high`, `overlong_buffer`, `token-mean` PG), Rollout
     Correction IS (`rollout_corr`), critic-free `RLOO` / `OPO` / `GPG`, Multi-Turn Agentic RL
     loss masking, Sandbox Fusion, and LFM2.5 packed-sequence `K-1` short-conv state zeroing.
  4. OpenBuild Zero-Ray In-Process GRPO Engine (R05 3.00x):
     Direct `torchrun + HCCL` zero-Ray dual-NPU engine, in-process zero-copy weight view sharing,
     pre-warmed `StaticCache + ACLGraph` fused generation-training loop, per-step `policy_version`
     refresh verification with 5-tuple deterministic seed provenance, and workload invariance.
  5. MindSpeed-RL Ascend-Native Mechanisms:
     Static Weight Resharding Table, `tp_size`-aligned Dynamic Packing, persistent cross-step HCCL
     process-group reuse, `GRPOTransferDock` streaming partial rollouts, `IntegratedWorker`
     offload, Native ACLGraph (`TASK_QUEUE_ENABLE=1`), Chunked Prefill, vLLM Prefix Cache sharing,
     Rollout EPLB, `swap_optimizer` + `reuse_fp32_param`, `swap_attention` + `recompute_norm` /
     `recompute_activation`, Actor CP/VPP, `npu_deterministic + guarantee_order`, and `msprobe`.

Remains 100% offline-ready from sanitized JSON seeds while supporting live AST and SHA-256
anchor verification against `refs_v4/verl`, `refs_v4/MindSpeed-RL`, and `refs_v4/ascendinfrabench`.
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
from autotango.rl.contracts import RLFSIR, RLWorkloadSpec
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

FORBIDDEN_NON_RL_APPLIES: Set[str] = {
    "mindspeed",
    "torchtitan_npu",
    "ms_v3_moe",
    "ms_v3_moe_survey36",
    "tt_v4_graph",
    "vllm_ascend",
    "sglang",
}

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
# retain both v4.1 GPU2ASCEND and v5.0/v5.1 RL ecosystem bindings seamlessly.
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
    # Wave 8 Full-Stack RL Ecosystem Closure (ATOM-RL-31 .. ATOM-RL-53)
    RLTechniqueSpec(
        31,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-31-WAVE2A-SIX-BUCKET-ZERO2-RESIDENT-FLAT",
        "LL-RL-027",
        "guard_rl_six_bucket_resident_flat_ptr",
        ("R01", "R02", "R03", "R04", "R05"),
    ),
    RLTechniqueSpec(
        32,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-32-DAPO-ASYMMETRIC-CLIP-OVERLONG-TOKEN-MEAN",
        "LL-RL-028",
        "guard_rl_dapo_clip_and_overlong_invariance",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        33,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-33-ROLLOUT-CORRECTION-TRUNCATED-IS-MASK",
        "LL-RL-029",
        "guard_rl_rollout_is_correction_bounds",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        34,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-34-ONLINE-RL-RLOO-LEAVE-ONE-OUT-ADVANTAGE",
        "LL-RL-030",
        "guard_rl_critic_free_estimator_baseline",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        35,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-35-ONLINE-RL-OPO-ORTHOGONAL-POLICY-BASELINE",
        "LL-RL-030",
        "guard_rl_critic_free_estimator_baseline",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        36,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-36-ONLINE-RL-GPG-GROUP-POLICY-GRADIENT",
        "LL-RL-030",
        "guard_rl_critic_free_estimator_baseline",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        37,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-37-LORA-RL-LOW-RANK-ADAPTER-FAST-REFIT",
        "LL-RL-031",
        "guard_rl_lora_rank_and_adapter_refit",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        38,
        "r01_colocated_grpo_npu_fusion",
        "ATOM-RL-38-VERL-FSDP-TURBO-FP32-PROJECTION-ENGINE",
        "LL-RL-012",
        "guard_rl_fp32_master_and_fused_optim",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        39,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-39-VERL-MEGATRON-LITE-PACKED-ENGINE",
        "LL-RL-024",
        "guard_rl_msrl_resharding_table_alignment",
        ("R02", "R03"),
    ),
    RLTechniqueSpec(
        40,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-40-VERL-SGLANG-RADIX-ROLLOUT-WORKER",
        "LL-RL-032",
        "guard_rl_sglang_and_multi_pd_rollout",
        ("R02", "R03"),
    ),
    RLTechniqueSpec(
        41,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-41-VERL-VLLM-MULTI-PD-DISAGG-ROLLOUT",
        "LL-RL-032",
        "guard_rl_sglang_and_multi_pd_rollout",
        ("R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        42,
        "r02_r03_online_grpo_ppo_breakthrough",
        "ATOM-RL-42-VERL-ROLLOUT-KV-OFFLOAD-MOONCAKE-POOL",
        "LL-RL-032",
        "guard_rl_sglang_and_multi_pd_rollout",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        43,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-43-AGENTIC-MULTI-TURN-RESPONSE-LOSS-MASK",
        "LL-RL-033",
        "guard_rl_multi_turn_mask_and_sandbox",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        44,
        "r04_varlen_balance_lfm25_hybrid",
        "ATOM-RL-44-SANDBOX-FUSION-ASYNC-REWARD-EXECUTION",
        "LL-RL-033",
        "guard_rl_multi_turn_mask_and_sandbox",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        45,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-45-MSRL-NATIVE-ACLGRAPH-TASK-QUEUE-ROLLOUT",
        "LL-RL-034",
        "guard_rl_msrl_aclgraph_and_chunked_prefill",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        46,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-46-MSRL-CHUNKED-PREFILL-GENERATE-BUDGET",
        "LL-RL-034",
        "guard_rl_msrl_aclgraph_and_chunked_prefill",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        47,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-47-MSRL-VLLM-PREFIX-CACHE-INTRA-STEP-SHARE",
        "LL-RL-009",
        "guard_rl_sleep_level1_and_kv_reuse",
        ("R01", "R02", "R04"),
    ),
    RLTechniqueSpec(
        48,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-48-MSRL-EPLB-EXPERT-REBALANCE-ROLLOUT",
        "LL-RL-035",
        "guard_rl_msrl_eplb_and_cp_vpp",
        ("R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        49,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-49-MSRL-SWAP-OPTIMIZER-REUSE-FP32-PARAM",
        "LL-RL-036",
        "guard_rl_msrl_memory_swap_and_reuse_fp32",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        50,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-50-MSRL-SWAP-ATTENTION-SELECTIVE-NORM-RECOMPUTE",
        "LL-RL-036",
        "guard_rl_msrl_memory_swap_and_reuse_fp32",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        51,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-51-MSRL-ACTOR-CP-AND-VPP-INTERLEAVED",
        "LL-RL-035",
        "guard_rl_msrl_eplb_and_cp_vpp",
        ("R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        52,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-52-MSRL-NPU-DETERMINISTIC-GUARANTEE-ORDER",
        "LL-RL-037",
        "guard_rl_deterministic_order_and_msprobe",
        ("R01", "R02", "R03", "R04"),
    ),
    RLTechniqueSpec(
        53,
        "mindspeed_rl_ascend_native",
        "ATOM-RL-53-MSRL-MSPROBE-TOKEN-RANGE-FIRST-DIFF",
        "LL-RL-037",
        "guard_rl_deterministic_order_and_msprobe",
        ("R01", "R02", "R03", "R04"),
    ),
)


# 11 Wave 8 structured 7-slot Ascend RL guardrail lessons (LL-RL-027 .. LL-RL-037)
_WAVE8_RL_LESSONS: Tuple[Dict[str, Any], ...] = (
    {
        "lesson_id": "LL-RL-027",
        "status": "validated",
        "pitfall": "Standard FSDP2 dynamically frees and reallocates unsharded parameter buffers on every RL update step so weight data_ptr() addresses drift across steps, forcing 8x ACLGraph recaptures on rollout wake-up and stalling R02 and R03 handoffs.",
        "root_cause": "Ephemeral FSDP2 AllGather staging tensors obtain fresh CANN caching-allocator blocks per iteration, invalidating static device weight pointers bound inside captured rollout ACLGraphs.",
        "trigger_condition": "Running multi-step online GRPO or PPO on Ascend 910B2 with ACLGraph-captured rollout decode and per-step Actor-to-Rollout weight refits (Wave 2-A R02 1.801x and R03 1.745x).",
        "fix": "Adopt SixBucketResidentUpdater 6-Bucket ZeRO-2 resident flat storage (sharding_mode=six_bucket_zero2, bucketed_resident_flat=True, bucket_count=6) so parameter data_ptr() stays invariant and ACLGraph captures drop from 8x to 1x.",
        "guard": "guard_rl_six_bucket_resident_flat_ptr",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "workers/rollout/vllm/utils/weight_update_utils.py",
            "symbol": "apply_buffer_updates",
            "line": 40,
        },
        "atom_ids": [
            "ATOM-RL-31-WAVE2A-SIX-BUCKET-ZERO2-RESIDENT-FLAT"
        ],
        "evidence_ids": [
            "REGR-RL-WAVE2A-SIX-BUCKET-RESIDENT-027",
            "AIB-WAVE2A-R02-1P801X-R03-1P745X",
        ],
    },
    {
        "lesson_id": "LL-RL-028",
        "status": "validated",
        "pitfall": "Applying symmetric PPO clip ratios on long-chain RLVR causes premature entropy collapse, whereas dropping zero-variance prompt groups via filter_groups on locked-count benchmarks or using sequence-mean PG skews length gradients and fails audit.",
        "root_cause": "Symmetric upper clipping suppresses low-probability exploration tokens, sequence-level averaging penalizes long valid reasoning traces, and unfiltered group rejection alters audited trajectory counts.",
        "trigger_condition": "Training reasoning policies with DAPO (clip_ratio_low/high, overlong_buffer, token-mean policy gradient, and FilterGroupsConfig) in verl or MindSpeed-RL.",
        "fix": "Decouple clip_ratio_low and clip_ratio_high (Clip-Higher) with token-mean loss reduction and soft overlong_buffer reward shaping, while gating filter_groups group dropping off on fixed-trajectory benchmarks and Critic PPO.",
        "guard": "guard_rl_dapo_clip_and_overlong_invariance",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "trainer/config/algorithm.py",
            "symbol": "FilterGroupsConfig",
            "line": 44,
        },
        "atom_ids": [
            "ATOM-RL-32-DAPO-ASYMMETRIC-CLIP-OVERLONG-TOKEN-MEAN"
        ],
        "evidence_ids": [
            "REGR-RL-DAPO-CLIP-OVERLONG-028"
        ],
    },
    {
        "lesson_id": "LL-RL-029",
        "status": "validated",
        "pitfall": "Ignoring kernel numerical discrepancies between vLLM-Ascend rollout sampling logprobs and FSDP/Megatron training logprobs or applying unclamped importance ratios causes policy gradient variance spikes and sudden KL divergence collapse.",
        "root_cause": "Paged-attention BF16 decode kernels and packed TND training kernels differ slightly in softmax tail rounding, so raw exp(logp_train - logp_rollout) ratios can explode on rare tail tokens.",
        "trigger_condition": "Enabling rollout importance-sampling correction (rollout_corr / RolloutCorrectionConfig) across heterogeneous rollout and training engines on Ascend NPUs.",
        "fix": "Compute rollout_corr importance weights and outlier rejection masks in FP32 under explicit truncation safety bounds while enforcing synchronous refresh_every=1 policy version alignment.",
        "guard": "guard_rl_rollout_is_correction_bounds",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "trainer/ppo/rollout_corr_helper.py",
            "symbol": "compute_rollout_correction_and_rejection_mask",
            "line": 815,
        },
        "atom_ids": [
            "ATOM-RL-33-ROLLOUT-CORRECTION-TRUNCATED-IS-MASK"
        ],
        "evidence_ids": [
            "REGR-RL-ROLLOUT-IS-CORR-029"
        ],
    },
    {
        "lesson_id": "LL-RL-030",
        "status": "validated",
        "pitfall": "Selecting critic-free group outcome estimators (RLOO, OPO, or GPG) when responses_per_prompt is 1 or on 4-role Critic PPO tasks triggers K-1 division-by-zero NaNs or discards learned value-function baselines.",
        "root_cause": "Leave-one-out (RLOO), orthogonal length-weighted (OPO), and group policy gradient (GPG) baselines construct unbiased counterfactuals strictly from G >= 2 peer completions per prompt.",
        "trigger_condition": "Configuring algo_variant in (rloo, opo, gpg) for online RL policy optimization without a learned Critic network.",
        "fix": "Restrict RLOO, OPO, and GPG strictly to critic-free multi-sample group workloads with responses >= 2 and critic_b == 0, accumulating group baselines and token denominators in FP32.",
        "guard": "guard_rl_critic_free_estimator_baseline",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "trainer/ppo/core_algos.py",
            "symbol": "compute_rloo_vectorized_outcome_advantage",
            "line": 866,
        },
        "atom_ids": [
            "ATOM-RL-34-ONLINE-RL-RLOO-LEAVE-ONE-OUT-ADVANTAGE",
            "ATOM-RL-35-ONLINE-RL-OPO-ORTHOGONAL-POLICY-BASELINE",
            "ATOM-RL-36-ONLINE-RL-GPG-GROUP-POLICY-GRADIENT",
        ],
        "evidence_ids": [
            "REGR-RL-CRITIC-FREE-SPECTRUM-030"
        ],
    },
    {
        "lesson_id": "LL-RL-031",
        "status": "validated",
        "pitfall": "Broadcasting full backbone state dicts during LoRA RL (ppo_lora / grpo_lora) or configuring rollout max_lora_rank smaller than the Actor adapter rank wastes >95% of refit bandwidth or crashes TensorLoRARequest weight loading.",
        "root_cause": "LoRA freezes base BF16 backbone weights and updates only compact low-rank A/B adapter matrices; mismatched PEFT base_layer prefixes or rank caps prevent vLLM-Ascend from binding updated adapters.",
        "trigger_condition": "Running memory-constrained online PPO-LoRA or GRPO-LoRA with per-step adapter weight refit to vLLM-Ascend or SGLang rollout workers.",
        "fix": "Validate rollout max_lora_rank >= actor_lora_rank at startup, strip PEFT wrapper key prefixes cleanly, keep FP32 master precision on LoRA adapters, and stream only low-rank adapter deltas via TensorLoRARequest.",
        "guard": "guard_rl_lora_rank_and_adapter_refit",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "workers/rollout/vllm/patch/lora_patch.py",
            "symbol": "TensorLoRARequest",
            "line": 28,
        },
        "atom_ids": [
            "ATOM-RL-37-LORA-RL-LOW-RANK-ADAPTER-FAST-REFIT"
        ],
        "evidence_ids": [
            "REGR-RL-LORA-FAST-REFIT-031"
        ],
    },
    {
        "lesson_id": "LL-RL-032",
        "status": "validated",
        "pitfall": "Enabling disaggregated Multi-PD rollout (vLLMPDReplica) on a single rollout rank, retaining stale SGLang RadixAttention prefix trees across policy refits, or leaking Mooncake Ascend KV pool regions causes deadlock or off-policy KV corruption.",
        "root_cause": "Prefill-Decode disaggregation requires distinct prefill and decode worker ranks connected via Mooncake KV connectors, and cached radix/offloaded KV blocks become invalid as soon as Actor weights update.",
        "trigger_condition": "Deploying SGLangHttpServer rollout workers, vllm_multi_pd Prefill-Decode disaggregation, or Mooncake rollout_kv_offload pools in verl on Ascend NPUs.",
        "fix": "Require at least two rollout ranks before activating multi_pd, flush SGLang RadixAttention and Mooncake KV pool logical hashes immediately after every policy weight refit, and honor locked benchmark engine rules.",
        "guard": "guard_rl_sglang_and_multi_pd_rollout",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "workers/rollout/vllm/vllm_pd_replica.py",
            "symbol": "vLLMPDReplica",
            "line": 47,
        },
        "atom_ids": [
            "ATOM-RL-40-VERL-SGLANG-RADIX-ROLLOUT-WORKER",
            "ATOM-RL-41-VERL-VLLM-MULTI-PD-DISAGG-ROLLOUT",
            "ATOM-RL-42-VERL-ROLLOUT-KV-OFFLOAD-MOONCAKE-POOL",
        ],
        "evidence_ids": [
            "REGR-RL-SGLANG-MULTIPD-KVPOOL-032"
        ],
    },
    {
        "lesson_id": "LL-RL-033",
        "status": "validated",
        "pitfall": "Re-tokenizing concatenated multi-turn tool transcripts without continuous-token boundary verification leaks policy gradients into environment observation spans, while serial synchronous code-execution rewards stall rollout workers.",
        "root_cause": "BPE token merges across assistant-to-tool turn boundaries shift token alignments relative to rollout token IDs, and CPU-bound unit-test verifiers block NPU rollout pipelines if unbatched.",
        "trigger_condition": "Training multi-turn agentic tool-use policies (ToolAgentLoop) with code/math execution verifiers (SandboxFusionTool / SandboxFusionConfig) in verl or MindSpeed-RL.",
        "fix": "Preserve exact rollout token IDs across turns with continuous_token_check, zero loss_mask strictly on all user/tool observation spans, and batch live reward verification asynchronously through SandboxFusion worker pools.",
        "guard": "guard_rl_multi_turn_mask_and_sandbox",
        "source": {
            "repo": "verl",
            "revision": "5b337616684d",
            "path": "experimental/agent_loop/tool_agent_loop.py",
            "symbol": "ToolAgentLoop",
            "line": 107,
        },
        "atom_ids": [
            "ATOM-RL-43-AGENTIC-MULTI-TURN-RESPONSE-LOSS-MASK",
            "ATOM-RL-44-SANDBOX-FUSION-ASYNC-REWARD-EXECUTION",
        ],
        "evidence_ids": [
            "REGR-RL-MULTITURN-MASK-SANDBOX-033"
        ],
    },
    {
        "lesson_id": "LL-RL-034",
        "status": "validated",
        "pitfall": "Capturing MindSpeed-RL native vLLM ACLGraphs under incompatible TASK_QUEUE_ENABLE=2 or simultaneous msprobe tensor hooks crashes stream capture, while enabling chunked_prefill with under-sized max_num_batched_tokens triggers GenerateConfig errors.",
        "root_cause": "Ascend ACLGraph capture requires TASK_QUEUE_ENABLE=1 deterministic stream submission without host callback hooks, and chunked prefill requires batched token budgets aligned to GenerateConfig constraints.",
        "trigger_condition": "Activating native ACLGraph decode capture and chunked prefill inside MindSpeed-RL VLLMInferEngine and GenerateConfig.",
        "fix": "Pin TASK_QUEUE_ENABLE=1 when rollout aclgraph_capture=True, disable msprobe per-op tensor dumping during graph capture, and validate GenerateConfig chunked_prefill token budgets via validate_rl_args.",
        "guard": "guard_rl_msrl_aclgraph_and_chunked_prefill",
        "source": {
            "repo": "mindspeed_rl",
            "revision": "adb494ad777e",
            "path": "models/rollout/vllm_engine.py",
            "symbol": "VLLMInferEngine",
            "line": 32,
        },
        "atom_ids": [
            "ATOM-RL-45-MSRL-NATIVE-ACLGRAPH-TASK-QUEUE-ROLLOUT",
            "ATOM-RL-46-MSRL-CHUNKED-PREFILL-GENERATE-BUDGET",
        ],
        "evidence_ids": [
            "REGR-RL-MSRL-ACLGRAPH-CHUNK-034"
        ],
    },
    {
        "lesson_id": "LL-RL-035",
        "status": "validated",
        "pitfall": "Enabling rollout Expert Parallel Load Balancing (EPLB) without refreshing redundant expert weight mappings on reshard, or setting Actor Context Parallelism cp_size indivisible by Actor rank count, corrupts MoE routing or crashes HCCL ring setup.",
        "root_cause": "Hierarchical EPLB replicates hot experts onto physical EP slots whose weights change every RL step, and Actor CP / VPP requires exact rank divisibility and VPP-aware resharding table indexing.",
        "trigger_condition": "Using EPLB (rebalance_experts_hierarchical) in MoE rollout or configuring cp_size > 1 and vpp_stages > 1 on RL Actor workers.",
        "fix": "Synchronize EPLB logical-to-physical expert placement tables during every Megatron-to-vLLM weight reshard, and enforce len(placement.actor) % train.cp_size == 0 with VPP-aligned WeightAdaptor tables.",
        "guard": "guard_rl_msrl_eplb_and_cp_vpp",
        "source": {
            "repo": "mindspeed_rl",
            "revision": "adb494ad777e",
            "path": "workers/eplb/eplb.py",
            "symbol": "rebalance_experts_hierarchical",
            "line": 80,
        },
        "atom_ids": [
            "ATOM-RL-48-MSRL-EPLB-EXPERT-REBALANCE-ROLLOUT",
            "ATOM-RL-51-MSRL-ACTOR-CP-AND-VPP-INTERLEAVED",
        ],
        "evidence_ids": [
            "REGR-RL-MSRL-EPLB-CP-VPP-035"
        ],
    },
    {
        "lesson_id": "LL-RL-036",
        "status": "validated",
        "pitfall": "Activating MindSpeed-RL layerwise swap_optimizer simultaneously with full synchronous optimizer_offload double-swaps FP32 optimizer states and corrupts reuse_fp32_param storage aliases on 64 GiB Ascend 910B2 cards.",
        "root_cause": "MegatronOffLoader.reuse_storage_of_distributed_optimizer aliases BF16 parameter views into the FP32 distributed optimizer buffer; concurrent full-state CPU offload invalidates layerwise pinned swap pointers.",
        "trigger_condition": "Combining MindSpeed-RL swap_optimizer, reuse_fp32_param, swap_attention, recompute_norm, and recompute_activation under tight 64 GiB HBM caps.",
        "fix": "Keep swap_optimizer and full synchronous optimizer_offload mutually exclusive, pair reuse_fp32_param with pinned async swap_optimizer, and layer swap_attention with selective recompute_norm before full recompute_activation.",
        "guard": "guard_rl_msrl_memory_swap_and_reuse_fp32",
        "source": {
            "repo": "mindspeed_rl",
            "revision": "adb494ad777e",
            "path": "workers/resharding/megatron_off_loader.py",
            "symbol": "MegatronOffLoader",
            "line": 32,
        },
        "atom_ids": [
            "ATOM-RL-49-MSRL-SWAP-OPTIMIZER-REUSE-FP32-PARAM",
            "ATOM-RL-50-MSRL-SWAP-ATTENTION-SELECTIVE-NORM-RECOMPUTE",
        ],
        "evidence_ids": [
            "REGR-RL-MSRL-SWAP-REUSE-FP32-036"
        ],
    },
    {
        "lesson_id": "LL-RL-037",
        "status": "validated",
        "pitfall": "Enabling npu_deterministic with guarantee_order=True while partial_rollout_max_split > 1 deadlocks or scrambles TransferDock trajectory ordering, and running unbounded msprobe dumps across captured ACLGraphs stalls RL steps.",
        "root_cause": "Partial rollout splitting re-queues incomplete long-tail segments asynchronously across sub-batches, directly conflicting with strict arrival-order reduction barriers required by guarantee_order.",
        "trigger_condition": "Debugging bit-exact RL reproducibility with npu_deterministic + guarantee_order or localizing first-diff token ranges via MsprobeConfig in MindSpeed-RL and verl.",
        "fix": "Enforce strict mutual exclusion forbidding partial_rollout_max_split > 1 whenever npu_deterministic and guarantee_order are both active, and scope msprobe diagnostics to eager token-range first-diff windows.",
        "guard": "guard_rl_deterministic_order_and_msprobe",
        "source": {
            "repo": "mindspeed_rl",
            "revision": "adb494ad777e",
            "path": "config_cls/rl_config.py",
            "symbol": "RLConfig",
            "line": 6,
        },
        "atom_ids": [
            "ATOM-RL-52-MSRL-NPU-DETERMINISTIC-GUARANTEE-ORDER",
            "ATOM-RL-53-MSRL-MSPROBE-TOKEN-RANGE-FIRST-DIFF",
        ],
        "evidence_ids": [
            "REGR-RL-DETERMINISTIC-MSPROBE-037"
        ],
    },
)


# ---------------------------------------------------------------------------
# Dual-Target Executable Safety Guardrails (RLFSIR + Training FSIR)
# ---------------------------------------------------------------------------

GuardTarget = Union[FSIR, RLFSIR]


def _fsir_passes(fsir: FSIR) -> Set[str]:
    graph = getattr(fsir, "graph", None)
    return set(getattr(graph, "passes", ()) or ())


def _guard_rl_lfm25_packed_conv_boundary_reset(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce causal short-conv K-1 state zeroing across packed trajectory boundaries (LL-RL-001)."""
    if isinstance(target, RLFSIR):
        if target.train.packed_rmpad and not target.train.reset_conv_state:
            if spec is None or spec.code == "R04" or "lfm" in spec.model.lower():
                return False
        return True
    forbidden = {
        "packed_no_conv_state_reset",
        "radix_prefix_share_mutable_conv_slot_without_clone",
        "lfm25_rmpad_no_cu_seqlens_conv_zero",
    }
    if forbidden & _fsir_passes(target):
        return False
    if target.options.routing_bucket == "conv_bleed_across_docs":
        return False
    return True


def _guard_rl_sleep_level1_and_kv_reuse(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce NPU VLLM_SLEEP_LEVEL=1, persistent Paged KV pool reuse, and post-wake prefix flush."""
    if isinstance(target, RLFSIR):
        if target.rollout.lanes < 1 or target.rollout.tp not in (1, 2):
            return False
        if (
            spec is not None
            and spec.code in ("R01", "R04")
            and target.placement.colocated
            and not target.memory.sleep_kv
            and target.rollout.prefix_cache
        ):
            return False
        return True
    forbidden = {
        "vllm_ascend_sleep_level2_unsupported",
        "rebuild_kv_cache_every_rl_step",
        "wake_without_kv_prefix_flush",
        "uncapped_sleep_kv_blocks_oom",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_npu_rmpad_tnd_flash_attn(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject 4D padded RL attention masks and host Python unpadding loops in TND rmpad execution."""
    if isinstance(target, RLFSIR):
        if target.train.cp_size < 1:
            return False
        if spec is not None and (spec.prompt_tokens <= 0 or spec.batch_size <= 0):
            return False
        return True
    forbidden = {
        "dense_4d_rl_padding_mask",
        "host_python_loop_rmpad_unpad",
        "missing_actual_seq_qkvlen_tnd",
    }
    if forbidden & _fsir_passes(target):
        return False
    return target.workload.seq_len > 0 and target.sched.micro_tokens > 0


def _guard_rl_fused_lm_head_fp32_logprob(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject full-vocab padded FP32 logit materialization, BF16 KL cancellation, and double label shifts."""
    if isinstance(target, RLFSIR):
        return target.train.cp_size >= 1 and len(target.placement.actor) % target.train.cp_size == 0
    forbidden = {
        "full_padded_fp32_vocab_logits",
        "bf16_kl_accum",
        "bf16_logprob_ratio_cancellation",
        "ulysses_double_roll_shift_labels",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_fp32_master_and_fused_optim(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce persistent FP32 master weights across sleep/reshard transitions and batched fused AdamW."""
    if isinstance(target, RLFSIR):
        if target.memory.optimizer_offload and target.memory.swap_optimizer:
            return False
        if spec is not None and spec.code in ("R01", "R04") and not target.train.fsdp2:
            return False
        return True
    forbidden = {
        "drop_fp32_master_on_rollout_sleep",
        "bf16_master_overwrite_on_ckpt",
        "per_param_unbatched_rl_adamw",
        "hybrid_reshard_duplicate_full_weights",
    }
    if forbidden & _fsir_passes(target):
        return False
    if target.options.virtual_optimizer and target.sched.optimizer == "muon":
        return False
    return True


def _guard_rl_no_hotloop_host_sync(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject per-microbatch .item()/stream-sync stalls and cold Ray worker reimports inside RL hot loops."""
    if isinstance(target, RLFSIR):
        return not (target.memory.msprobe_diag and target.rollout.aclgraph_capture)
    forbidden = {
        "per_microbatch_host_item_sync",
        "per_step_npu_stream_synchronize_hotloop",
        "eager_cold_ray_worker_reimport",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_zero_ray_objstore_pickle(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject Ray Plasma ObjectStore CPU tensor pickling and per-step rollout worker teardown/respawn."""
    if isinstance(target, RLFSIR):
        return target.refit.refresh_every >= 1 and target.rollout.lanes >= 1
    forbidden = {
        "ray_objstore_cpu_tensor_pickle",
        "per_step_worker_teardown_respawn",
        "driver_cpu_state_dict_gather",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_bucketed_policy_transfer_completeness(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce aligned bucket views, oversized tensor fallback, and NPU IPC-to-SHM safety in policy_transfer."""
    if isinstance(target, RLFSIR):
        if target.refit.bucket_count < 1:
            return False
        if target.refit.transport == "ipc" and set(target.placement.actor) != set(target.placement.rollout):
            return False
        return True
    forbidden = {
        "unaligned_bucket_dtype_view",
        "drop_oversized_bucket_parameter",
        "force_unsupported_npu_cuda_ipc_no_shm_fallback",
        "partial_tensor_refresh_skip",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_strict_on_policy_version_barrier(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Forbid cross-step stale policy rollouts (policy_lag > 0) when online policy freshness is required."""
    if isinstance(target, RLFSIR):
        return target.refit.refresh_every == 1
    forbidden = {
        "async_stale_policy_lag_gt_0",
        "rollout_before_policy_barrier",
        "unverified_policy_version_drift",
    }
    if forbidden & _fsir_passes(target):
        return False
    if target.options.anticipatory and target.parallel.pp > 1:
        return False
    return True


def _guard_rl_ascend_decoder_graph_and_sampling(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject stale ACLGraph decode KV/weight bindings, off-by-one Top-P sampling, and heavy server bloat."""
    if isinstance(target, RLFSIR):
        if spec is not None and spec.code == "R05" and target.rollout.backend != "ascend_decoder":
            return False
        if target.rollout.backend == "ascend_decoder" and target.rollout.multi_pd:
            return False
        return True
    forbidden = {
        "heavy_http_server_for_short_2npu_ppo",
        "graphed_decode_stale_kv_position_ptr",
        "nucleus_top_p_boundary_off_by_one",
        "wake_stale_aclgraph_ptr",
    }
    if forbidden & _fsir_passes(target):
        return False
    if target.options.precompiled and target.graph.ep_overlap != "off":
        return False
    return True


def _guard_rl_ppo_4role_isolation_and_no_thrash(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce inference_mode isolation on frozen Ref/RM, distinct Actor/Critic buffers, and zero CPU thrash."""
    if isinstance(target, RLFSIR):
        if target.memory.optimizer_offload and target.memory.swap_optimizer:
            return False
        if spec is not None and spec.critic_b > 0:
            if not target.placement.critic or not target.placement.rm:
                return False
        return True
    forbidden = {
        "ref_rm_autograd_enabled",
        "shared_actor_critic_optim_buf",
        "four_role_sequential_cpu_offload_thrash",
        "mutable_ppo_frozen_observation",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_fp32_gae_kl_eos_mask(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce FP32 GAE (gamma=1.0, lam=0.95) + KL reverse scan with terminal EOS included and pad masked."""
    if isinstance(target, RLFSIR):
        if spec is not None and spec.algorithm == "PPO":
            if target.train.algo_variant in ("dapo", "rloo", "opo", "gpg"):
                return False
        return True
    forbidden = {
        "bf16_gae_reverse_scan",
        "gae_leak_post_eos_padding",
        "gae_exclude_terminal_eos_token",
        "unmasked_advantage_whitening",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_lpt_load_balance_and_global_token_norm(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Reject skewed FIFO rollout routing and biased per-microbatch local token-mean loss denominators."""
    if isinstance(target, RLFSIR):
        return target.rollout.lanes >= 1 and len(target.placement.rollout) % target.rollout.tp == 0
    forbidden = {
        "fifo_skewed_longtail_rollout_routing",
        "per_microbatch_local_token_mean_loss_bias",
        "unbalanced_varlen_dp_straggler",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_lfm25_tp2_bcx_and_hybrid_cache(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce de-interleaved (B, C, x) TP sharding and capped Sleep-Mode hybrid conv/KV pools on LFM2.5."""
    if isinstance(target, RLFSIR):
        if spec is not None and spec.code == "R04":
            if target.rollout.tp != 2 or len(target.placement.rollout) % 2 != 0:
                return False
            if target.train.packed_rmpad and not target.train.reset_conv_state:
                return False
        return True
    forbidden = {
        "naive_concat_in_proj_tp_split",
        "unsharded_conv_groups_mismatch",
        "uncapped_hybrid_conv_kv_sleep_blocks",
    }
    if forbidden & _fsir_passes(target):
        return False
    if "lfm" in target.workload.model.lower() and target.parallel.tp > 1:
        if target.workload.hidden % (2 * target.parallel.tp) != 0:
            return False
    return True


def _guard_rl_openbuild_inproc_zero_ray_version_sync(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce in-process weight refresh version checks, deterministic 5-tuple seeding, and 0-var stability."""
    if isinstance(target, RLFSIR):
        if target.refit.refresh_every != 1:
            return False
        if spec is not None and spec.code == "R05" and target.rollout.backend != "ascend_decoder":
            return False
        return True
    forbidden = {
        "openbuild_stale_inproc_weight_view",
        "openbuild_unseeded_nondeterministic_rollout",
        "zero_variance_group_nan_or_drop_momentum",
        "openbuild_external_ray_http_daemon",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_workload_invariance_and_probe_continuity(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce exact step-token conservation, live reward verification, and lossless FP32 restart probes."""
    if isinstance(target, RLFSIR):
        if target.refit.refresh_every != 1:
            return False
        if spec is not None and (spec.prompt_tokens <= 0 or spec.updates < 1 or spec.batch_size < 1):
            return False
        return True
    forbidden = {
        "truncate_rollout_trajs",
        "cached_reward_bypass",
        "reduced_max_new_tokens",
        "drop_zero_var_groups_on_locked_benchmark",
        "probe_drop_fp32_adam_moments",
    }
    if forbidden & _fsir_passes(target):
        return False
    if target.workload.useful_flops <= 0:
        return False
    dp_degree = target.parallel.dp_shard * target.parallel.dp_replicate
    return target.workload.step_tokens == target.sched.micro_tokens * dp_degree * target.sched.accum


def _guard_rl_msrl_resharding_table_alignment(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce aligned ModelWeightBuffer resharding, QKV/Gate-Up adaptation, and moe_tp_extend_ep rules."""
    if isinstance(target, RLFSIR):
        if len(target.placement.rollout) % target.rollout.tp != 0:
            return False
        if len(target.placement.actor) % target.train.cp_size != 0:
            return False
        if (
            spec is not None
            and spec.code in ("R01", "R04")
            and target.train.sharding_mode in ("megatron_lite", "megatron")
        ):
            return False
        return True
    forbidden = {
        "msrl_unpadded_fragmented_weight_reshard",
        "msrl_infer_ep_not_divisible_by_train_ep",
        "msrl_ep_without_moe_tp_extend_ep",
        "msrl_unadapted_qkv_gate_up_layout",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_msrl_persistent_hccl_group_reuse(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Forbid per-iteration HCCL communicator rebuild/teardown leaks during RL weight resharding & sync."""
    if isinstance(target, RLFSIR):
        if target.refit.refresh_every < 1:
            return False
        if target.refit.transport == "ipc" and set(target.placement.actor) != set(target.placement.rollout):
            return False
        return True
    forbidden = {
        "msrl_per_step_hccl_new_group_leak",
        "hccl_ckpt_engine_rebuild_group_every_step",
        "destroy_reshard_allgather_group_per_iter",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_msrl_packing_dock_and_offload(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce tp_size-aligned sequence packing, ordered TransferDock stage reads, and pinned async offload."""
    if isinstance(target, RLFSIR):
        if target.rollout.partial_rollout_max_split < 1:
            return False
        if len(target.placement.rollout) % target.rollout.tp != 0:
            return False
        if (
            target.train.npu_deterministic
            and target.train.guarantee_order
            and target.rollout.partial_rollout_max_split > 1
        ):
            return False
        return True
    passes = _fsir_passes(target)
    forbidden = {
        "msrl_packed_seq_unaligned_to_tp_size",
        "msrl_transfer_dock_premature_column_read",
        "msrl_unpinned_sync_offload_stall",
    }
    if forbidden & passes:
        return False
    if "msrl_require_tp_aligned_pack" in passes:
        if target.sched.micro_tokens % max(1, target.parallel.tp) != 0:
            return False
    return True


def _guard_rl_six_bucket_resident_flat_ptr(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce SixBucketResidentUpdater flat bucket invariants curing FSDP2 data_ptr() drift (LL-RL-027)."""
    if isinstance(target, RLFSIR):
        if target.refit.bucket_count < 1:
            return False
        if target.train.sharding_mode == "six_bucket_zero2" and not target.train.fsdp2:
            return False
        if target.refit.transport == "ipc" and set(target.placement.actor) != set(target.placement.rollout):
            return False
        return True
    forbidden = {
        "fsdp2_ephemeral_unshard_data_ptr_drift",
        "per_step_aclgraph_recapture_8x",
        "unaligned_bucket_dtype_view",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_dapo_clip_and_overlong_invariance(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce DAPO asymmetric clip/overlong safety and reject group-filter trajectory drops or PPO misuse."""
    if isinstance(target, RLFSIR):
        if target.train.algo_variant == "dapo" and spec is not None:
            if spec.responses < 2 or spec.algorithm == "PPO":
                return False
        return True
    forbidden = {
        "dapo_inverted_clip_bounds",
        "drop_zero_var_groups_on_locked_benchmark",
        "sequence_level_mean_length_bias",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_rollout_is_correction_bounds(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce truncated FP32 rollout importance-sampling weights and on-policy version freshness (LL-RL-029)."""
    if isinstance(target, RLFSIR):
        if target.train.rollout_is_corr and target.refit.refresh_every != 1:
            return False
        return True
    forbidden = {
        "unbounded_rollout_is_weight_explosion",
        "bf16_rollout_is_ratio_overflow",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_critic_free_estimator_baseline(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce responses >= 2 and critic_b == 0 for critic-free RLOO, OPO, and GPG estimators (LL-RL-030)."""
    if isinstance(target, RLFSIR):
        if target.train.algo_variant in ("rloo", "opo", "gpg") and spec is not None:
            if spec.responses < 2 or spec.critic_b > 0 or spec.algorithm == "PPO":
                return False
        return True
    forbidden = {
        "single_response_rloo_div_by_zero",
        "rloo_on_four_role_critic_ppo",
        "single_response_opo_degenerate_baseline",
        "opo_on_four_role_critic_ppo",
        "single_response_gpg_zero_signal",
        "gpg_on_four_role_critic_ppo",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_lora_rank_and_adapter_refit(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce valid LoRA adapter rank alignment and non-conflicting FP32 master storage (LL-RL-031)."""
    if isinstance(target, RLFSIR):
        if target.train.lora_enabled and target.memory.optimizer_offload and target.memory.swap_optimizer:
            return False
        return True
    forbidden = {
        "vllm_max_lora_rank_below_actor_lora",
        "lora_refit_full_backbone_copy",
        "unmerged_lora_base_layer_key_mismatch",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_sglang_and_multi_pd_rollout(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce >= 2 rollout ranks for Multi-PD disaggregation and locked benchmark engine compatibility."""
    if isinstance(target, RLFSIR):
        if target.rollout.multi_pd:
            if len(target.placement.rollout) < 2 or target.rollout.backend == "ascend_decoder":
                return False
        if spec is not None and spec.code in ("R01", "R04", "R05") and target.rollout.backend == "sglang":
            return False
        return True
    forbidden = {
        "sglang_stale_radix_tree_post_refit",
        "sglang_on_locked_vllm_benchmark",
        "multi_pd_on_single_rollout_rank",
        "multi_pd_mixed_policy_version_kv_transfer",
        "kv_pool_cross_step_stale_hash_reuse",
        "unreleased_mooncake_ascend_region",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_multi_turn_mask_and_sandbox(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce observation-span loss masking and live async SandboxFusion execution (LL-RL-033)."""
    if isinstance(target, RLFSIR):
        if target.refit.refresh_every != 1:
            return False
        if spec is not None and spec.prompt_tokens <= 0:
            return False
        return True
    forbidden = {
        "tool_output_unmasked_policy_gradient_leak",
        "retokenized_multi_turn_bpe_boundary_drift",
        "blocking_serial_code_sandbox_eval",
        "cached_reward_bypass",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_msrl_aclgraph_and_chunked_prefill(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce TASK_QUEUE_ENABLE=1 ACLGraph stream safety and chunked-prefill token budget bounds (LL-RL-034)."""
    if isinstance(target, RLFSIR):
        if target.rollout.aclgraph_capture and target.memory.msprobe_diag:
            return False
        return target.rollout.lanes >= 1
    forbidden = {
        "aclgraph_with_task_queue_level2_conflict",
        "aclgraph_concurrent_msprobe_hook_stall",
        "chunked_prefill_batched_tokens_below_chunk_floor",
        "unbounded_prefill_wave_oom",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_msrl_eplb_and_cp_vpp(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce Actor CP rank divisibility, VPP stage validity, and EPLB reshard sync (LL-RL-035)."""
    if isinstance(target, RLFSIR):
        if target.train.cp_size < 1 or target.train.vpp_stages < 1:
            return False
        if len(target.placement.actor) % target.train.cp_size != 0:
            return False
        return True
    forbidden = {
        "eplb_stale_routing_map_after_reshard",
        "unbalanced_moe_rollout_all2all_straggler",
        "actor_cp_exceeds_actor_world_size",
        "vpp_reshard_stage_order_mismatch",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_msrl_memory_swap_and_reuse_fp32(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Forbid conflicting full optimizer_offload with layerwise swap_optimizer + reuse_fp32_param (LL-RL-036)."""
    if isinstance(target, RLFSIR):
        return not (target.memory.optimizer_offload and target.memory.swap_optimizer)
    forbidden = {
        "double_optimizer_offload_and_swap_conflict",
        "reuse_fp32_param_alias_corruption",
        "msrl_unpinned_sync_offload_stall",
        "full_recompute_without_norm_selectivity",
    }
    return not bool(forbidden & _fsir_passes(target))


def _guard_rl_deterministic_order_and_msprobe(
    target: GuardTarget,
    spec: Optional[RLWorkloadSpec] = None,
) -> bool:
    """Enforce mutual exclusion between npu_deterministic + guarantee_order and partial_rollout_max_split > 1."""
    if isinstance(target, RLFSIR):
        if (
            target.train.npu_deterministic
            and target.train.guarantee_order
            and target.rollout.partial_rollout_max_split > 1
        ):
            return False
        if target.memory.msprobe_diag and target.rollout.aclgraph_capture:
            return False
        return True
    forbidden = {
        "guarantee_order_with_partial_rollout_split_gt_1",
        "nondeterministic_hccl_allreduce_order",
        "msprobe_full_step_unbounded_tensor_dump",
        "aclgraph_concurrent_msprobe_hook_stall",
    }
    return not bool(forbidden & _fsir_passes(target))


RL_ECOSYSTEM_GUARDS: Dict[str, Callable[..., bool]] = {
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
    "guard_rl_six_bucket_resident_flat_ptr": _guard_rl_six_bucket_resident_flat_ptr,
    "guard_rl_dapo_clip_and_overlong_invariance": _guard_rl_dapo_clip_and_overlong_invariance,
    "guard_rl_rollout_is_correction_bounds": _guard_rl_rollout_is_correction_bounds,
    "guard_rl_critic_free_estimator_baseline": _guard_rl_critic_free_estimator_baseline,
    "guard_rl_lora_rank_and_adapter_refit": _guard_rl_lora_rank_and_adapter_refit,
    "guard_rl_sglang_and_multi_pd_rollout": _guard_rl_sglang_and_multi_pd_rollout,
    "guard_rl_multi_turn_mask_and_sandbox": _guard_rl_multi_turn_mask_and_sandbox,
    "guard_rl_msrl_aclgraph_and_chunked_prefill": _guard_rl_msrl_aclgraph_and_chunked_prefill,
    "guard_rl_msrl_eplb_and_cp_vpp": _guard_rl_msrl_eplb_and_cp_vpp,
    "guard_rl_msrl_memory_swap_and_reuse_fp32": _guard_rl_msrl_memory_swap_and_reuse_fp32,
    "guard_rl_deterministic_order_and_msprobe": _guard_rl_deterministic_order_and_msprobe,
}

TRAINING_GUARD_REGISTRY.update(RL_ECOSYSTEM_GUARDS)


def evaluate_rl_guards(
    plan: RLFSIR,
    guard_ids: Sequence[str],
    spec: Optional[RLWorkloadSpec] = None,
) -> Tuple[bool, Tuple[str, ...]]:
    """Evaluate named RL safety guards on a typed RLFSIR plan, returning (passed, failed_guard_ids)."""
    if not isinstance(plan, RLFSIR):
        raise TypeError("evaluate_rl_guards expects an RLFSIR plan")
    failed: List[str] = []
    for gid in guard_ids:
        fn = RL_ECOSYSTEM_GUARDS.get(gid)
        if fn is None:
            if gid.startswith("guard_pangu_") and gid not in TRAINING_GUARD_REGISTRY:
                from autotango.kb.training_ingestor import _openpangu_kb

                _openpangu_kb()
            if gid in TRAINING_GUARD_REGISTRY:
                if gid.startswith("guard_pangu_"):
                    fn = TRAINING_GUARD_REGISTRY[gid]
                else:
                    # Non-RL legacy training guards operate exclusively on pretraining FSIR.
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
    return (not failed, tuple(failed))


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
        "resident_actor_rollout_six_bucket_zero2_flat_hccl_policy_transfer_onpolicy_pipeline",
        (
            "ray_objectstore_cpu_tensor_pickling_and_worker_respawn_overhead",
            "fsdp2_data_ptr_drift_forcing_per_step_aclgraph_recaptures",
            "cpu_state_dict_serialization_during_per_step_policy_sync",
            "fixed_batch_padding_waste_and_local_microbatch_token_norm_bias",
            "stale_policy_lag_source_rejection_hazard",
        ),
    ),
    "R03": (
        2,
        "Joint",
        "Qwen3-1.7B + 0.6B RM/Critic",
        "custom_aclgraph_ascend_decoder_six_bucket_zero2_dual_npu_4role_cooperative_ppo",
        (
            "heavyweight_general_http_inference_server_startup_and_ipc_tax",
            "fsdp2_data_ptr_drift_and_four_role_cpu_offload_reload_pcie_thrashing",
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
        leaked_tags = FORBIDDEN_NON_RL_APPLIES & set(atom.applies)
        if leaked_tags:
            raise ValueError(f"atom {atom.atom_id} leaks non-RL applies tags: {sorted(leaked_tags)}")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not any(
            e.field.startswith(("placement.", "refit.", "rollout.", "train.", "memory."))
            for e in atom.edits
        ):
            raise ValueError(f"atom {atom.atom_id} missing executable RLFSIR edit")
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
        """Load, validate, and deduplicate 53 `ATOM-RL-*` atoms (offline-ready, optional live refs check)."""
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
        """Load and validate 30 `LL-RL-*` 7-slot Ascend RL guardrail lessons."""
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
        seed_ids = {item.get("lesson_id") for item in entries if isinstance(item, dict)}
        combined_entries: List[Dict[str, Any]] = list(entries)
        for extra in _WAVE8_RL_LESSONS:
            if extra["lesson_id"] not in seed_ids and all(
                aid in allowed_atoms for aid in extra["atom_ids"]
            ):
                combined_entries.append(extra)

        out: List[Lesson] = []
        seen_ids: Set[str] = set()

        for item in combined_entries:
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
    "FORBIDDEN_NON_RL_APPLIES",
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
    "evaluate_rl_guards",
]
