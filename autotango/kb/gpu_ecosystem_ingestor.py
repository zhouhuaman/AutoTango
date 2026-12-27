"""GPU ecosystem & AscendInfraBench 24-task knowledge distiller for AutoTango v4.1 (Carbon E1).

Distills 6 major GPU training/RL/serving ecosystems onto Ascend 910B & 950DT migration
constraints and executable anti-pattern guardrails:
  1. Megatron-Core / TransformerEngine (DualPipe, ZeroBubble-H1/H2/V, Async-TP/UserBuffers->MC2/CoC,
     Distributed Optimizer overlap & reuse-fp32-param, packed `thd`->`TND` FlashAttention, FP8->MXFP8)
  2. DeepSeek-V3/V4 Infra (DualPipeV, DeepEP HCCS+RoCE / Multi-Netlayer+UBoE, Aux-Loss-Free MoE,
     MTP multi-token prediction, fine-grained 1x128/128x128 FP8->950DT MXFP8, absorbed MLA)
  3. PyTorch TorchTitan (FSDP2 per-param DTensor, N-D DeviceMesh, Async-TP, regional torch.compile
     + TorchAir/NPUGraphEx/GraphTrainer, selective AC, async NUMA-bound CPU offload, HMC MegaMoE)
  4. DeepSpeed ZeRO++ (hpZ hierarchical shard, qZ two-stage quantized A2A, qwZ block weight quant)
  5. verl / OpenRLHF (3D-HybridEngine zero-redundancy reshard, disaggregated Actor-Rollout pipeline
     for R02 5.99x / R03 16.43x, sleep/wake HCCL weight sync, LFM2.5 packed short-conv state reset)
  6. SGLang / vLLM-Ascend (RadixAttention prefix cache, Chunked Prefill, PD disaggregation,
     2-NPU DP2 vs TP2 joint serving, EPLB, Two-Batch Overlap, piecewise ACLGraph capture)

Remains 100% offline-available from sanitized seed ledgers while supporting live source-anchor
and `refs_v4/ascendinfrabench/leaderboard.json` verification when `refs` is provided.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT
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
from autotango.training.fsir import DTYPE_BYTES, effective_ep_etp
from autotango.training.storage import safe_payload

SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds"
GPU_ATOMS_SEED_PATH: Path = SEEDS_DIR / "gpu_ecosystem_atoms.json"
GPU_LESSONS_SEED_PATH: Path = SEEDS_DIR / "gpu_ecosystem_lessons.json"
DEFAULT_LEADERBOARD_PATH: Path = REPO_ROOT / "refs_v4" / "ascendinfrabench" / "leaderboard.json"

GPU_ATOM_ID_RE = re.compile(r"^ATOM-GPU2ASCEND-[A-Z0-9-]+$")
GPU_LESSON_ID_RE = re.compile(r"^LL-(?:GPU2ASCEND|RL)-[0-9]{3,}$")

EXPECTED_GPU_KB_REVISIONS: Dict[str, str] = {
    **EXPECTED_REVISIONS,
    "ascendinfrabench": "afef73292b92",
    "uni3sim": "5517031290e9",
    "msmodeling": "fdbc9d228a0a",
}

GPU_ECOSYSTEM_FAMILIES: Tuple[str, ...] = (
    "megatron_core_te",
    "deepseek_v3_v4",
    "torchtitan_npu",
    "deepspeed_zeropp",
    "verl_openrlhf",
    "sglang_vllm_serving",
)

_STAGE_MAP: Dict[str, str] = {
    "training": "pre_training",
    "pre_training": "pre_training",
    "rl": "rl",
    "serving": "serving",
}

_SCOPE_TO_DOMAIN: Dict[str, str] = {
    "Fixed": "implementation",
    "Joint": "joint",
    "Adapt": "model_adaptation",
    "OpenBuild": "open_build",
}

_FRAMEWORK_MAP: Dict[str, str] = {
    "SGLang": "sglang",
    "vLLM-Ascend": "vllm_ascend",
    "MindSpeed-LLM": "mindspeed",
    "verl + vLLM-Ascend": "verl",
    "Open Build": "open_build",
}


# ---------------------------------------------------------------------------
# Executable GPU -> Ascend 910B / 950DT & RL / Serving Anti-Pattern Guards
# ---------------------------------------------------------------------------


def _guard_gpu_fp8_arch_and_block_scale(fsir: FSIR) -> bool:
    """Reject FP8 on 910B profiles, unscaled FP8 recipes, and FP8 collective sum reductions."""
    for op in fsir.comm.ops:
        if op.dtype == "fp8" and op.kind in ("allreduce", "reduce_scatter") and op.reduce == "sum":
            return False
    if fsir.sched.dtype == "fp8":
        if "910b" in fsir.profile.lower() or "910b" in fsir.topology_id.lower():
            return False
        bad_recipes = (None, "", "fp8_unscaled", "fp8_overflow", "te_delayed_amax_1024", "te_delayed_fp8_910b")
        if fsir.options.quant_recipe in bad_recipes:
            return False
    return True


def _guard_gpu_userbuffers_to_mc2(fsir: FSIR) -> bool:
    """Forbid CUDA UserBuffers/SymMem P2P passes on NPU and enforce TP-MC2 / MoE-MC2 exclusivity."""
    forbidden_passes = {"userbuffers", "cuda_userbuffers_ipc", "cuda_symmem_p2p"}
    if forbidden_passes & set(fsir.graph.passes):
        return False
    o = fsir.options
    if o.tp_mc2 and (fsir.parallel.tp <= 1 or not o.sequence_parallel or o.moe_mc2):
        return False
    return True


def _guard_gpu_packed_thd_to_tnd_mask_reset(fsir: FSIR) -> bool:
    """Require aligned CP divisibility and forbid dense 4D packed mask or missing boundary resets."""
    forbidden = {"dense_4d_pack_mask", "per_layer_host_seqlen_sync"}
    if forbidden & set(fsir.graph.passes):
        return False
    if fsir.options.routing_bucket == "thd_no_mask_reset":
        return False
    cp = max(1, fsir.parallel.cp)
    return fsir.workload.seq_len % cp == 0 and fsir.sched.micro_tokens % cp == 0


def _guard_gpu_deepep_hierarchical_plane(fsir: FSIR) -> bool:
    """Enforce DeepEP EP>1 expert divisibility, reachable netlayers, and symmetric AllToAllV matrices."""
    eff_ep, _ = effective_ep_etp(fsir)
    if fsir.comm.dispatcher == "deepep":
        if fsir.workload.experts == 0 or eff_ep <= 1 or fsir.workload.experts % eff_ep != 0:
            return False
    for op in fsir.comm.ops:
        if not op.netlayers:
            return False
        if op.kind == "alltoallv":
            elem_b = DTYPE_BYTES.get(op.dtype, 2)
            n = len(op.matrix)
            if n < 2 or any(len(row) != n for row in op.matrix):
                return False
            if sum(sum(row) for row in op.matrix) != op.bytes:
                return False
            for i in range(n):
                for j in range(n):
                    if op.matrix[i][j] < 0 or op.matrix[i][j] % elem_b != 0:
                        return False
                    if op.matrix[i][j] != op.matrix[j][i]:
                        return False
    return True


def _guard_gpu_zeropp_qz_no_lowbit_rs_sum(fsir: FSIR) -> bool:
    """Forbid low-bit quantized HCCL ReduceScatter/AllReduce sum in ZeRO++ qZ migrations."""
    if fsir.options.quant_recipe == "qz_direct_hccl_rs_sum":
        return False
    for op in fsir.comm.ops:
        if op.kind in ("reduce_scatter", "allreduce") and op.reduce == "sum" and op.dtype in ("fp8", "int32"):
            return False
    return True


def _guard_gpu_dualpipe_zerobubble_910b_hbm(fsir: FSIR) -> bool:
    """Gate DualPipeV and ZeroBubble schedules against 910B HBM duplication, custom FSDP, and P2P asymmetry."""
    if "dualpipe_2x_weight_mirror" in fsir.graph.passes or "unbounded_zb_w_queue" in fsir.graph.passes:
        return False
    p = fsir.parallel
    if fsir.sched.schedule == "dualpipev":
        if not (
            p.pp > 1
            and fsir.workload.layers >= 2 * p.pp
            and fsir.sched.accum >= 2 * p.pp - 1
            and p.cp == 1
            and not fsir.options.chunks
            and p.fsdp != "custom"
        ):
            return False
    grp_map = {g.id: g for g in p.groups}
    p2p_bytes: Dict[Tuple[int, int], List[int]] = {}
    for op in fsir.comm.ops:
        if op.kind == "p2p":
            grp = grp_map.get(op.group)
            if grp is None or len(grp.ranks) != 2:
                return False
            p2p_bytes.setdefault((grp.ranks[0], grp.ranks[1]), []).append(op.bytes)
    for (u, v), fwd in p2p_bytes.items():
        rev = p2p_bytes.get((v, u))
        if rev is not None and fwd != rev:
            return False
    return True


def _guard_gpu_aux_loss_free_bias_sync(fsir: FSIR) -> bool:
    """Ensure aux-loss-free MoE routing bias stays detached from autograd and DP-synchronized."""
    if fsir.options.routing_bucket in ("aux_bias_in_autograd", "aux_bias_unsynced_dp", "biased_affinity_weight_mul"):
        return False
    if fsir.workload.experts > 0 and not (0 < fsir.workload.top_k <= fsir.workload.experts):
        return False
    return True


def _guard_gpu_fsdp2_stream_alloc_and_offload(fsir: FSIR) -> bool:
    """Prevent Muon virtual-optimizer incompatibility and unpinned cross-NUMA FSDP2 offload stalls."""
    if fsir.options.virtual_optimizer and fsir.sched.optimizer == "muon":
        return False
    bad_passes = {"unpinned_cross_numa_offload", "multi_stream_record_stream_oom"}
    if bad_passes & set(fsir.graph.passes):
        return False
    return fsir.parallel.dp_shard >= 1


def _guard_gpu_aclgraph_static_capture(fsir: FSIR) -> bool:
    """Reject CUDA-Graph-only passes, unbucketed host-sync capture, and precompiled auto-overlap conflicts."""
    bad_passes = {
        "triton_cudagraph_trees",
        "aclgraph_unbucketed_dyn_sync",
        "host_item_nonzero_inside_capture",
    }
    if bad_passes & set(fsir.graph.passes):
        return False
    if fsir.options.precompiled and fsir.graph.ep_overlap != "off":
        return False
    return True


def _guard_gpu_tbo_aiv_comm_quota(fsir: FSIR) -> bool:
    """Prevent 64-AIV busy-wait communication from starving concurrent TBO / MoE vector compute."""
    if "aiv_64_busy_wait_comm" in fsir.graph.passes:
        return False
    op_map = {o.id: o for o in fsir.comm.ops}
    for k in fsir.kir:
        for cid in k.internal_comm:
            op = op_map.get(cid)
            if op is not None and op.engine == "AI_CPU":
                return False
    return True


def _guard_gpu_serving_generalist_floor(fsir: FSIR) -> bool:
    """Reject unaligned Radix eviction or monolithic 16K prefill chunks that break >=0.95x generalist floors."""
    bad_passes = {
        "radix_unaligned_evict",
        "unbounded_prefill_chunk_16k",
        "per_token_cpu_npu_synchronize",
    }
    if bad_passes & set(fsir.graph.passes):
        return False
    return fsir.workload.seq_len > 0 and fsir.sched.micro_tokens > 0


def _guard_gpu_2npu_dense_dp_over_tp_serving(fsir: FSIR) -> bool:
    """Reject forced TP2 over small single-card-fitting dense serving layouts and check head divisibility."""
    if "force_tp2_small_dense_2npu" in fsir.graph.passes:
        return False
    p = fsir.parallel
    return fsir.workload.heads % p.tp == 0 and fsir.workload.hidden % p.tp == 0


def _guard_rl_lfm25_packed_conv_boundary_reset(fsir: FSIR) -> bool:
    """Enforce short-conv K-1 state zeroing across packed document/trajectory boundaries on LFM2.5."""
    bad_passes = {"packed_no_conv_state_reset", "radix_prefix_share_mutable_conv_slot_without_clone"}
    if bad_passes & set(fsir.graph.passes):
        return False
    if fsir.options.routing_bucket == "conv_bleed_across_docs":
        return False
    return True


def _guard_rl_lfm25_fsdp2_to_tp_conv_shard(fsir: FSIR) -> bool:
    """Verify gated short-conv (B, C, x) de-interleaved TP sharding and even channel divisibility."""
    if "naive_concat_in_proj_tp_split" in fsir.graph.passes:
        return False
    if "lfm" in fsir.workload.model.lower() and fsir.parallel.tp > 1:
        if fsir.workload.hidden % (2 * fsir.parallel.tp) != 0:
            return False
    return True


def _guard_rl_sleep_wake_kv_and_graph_flush(fsir: FSIR) -> bool:
    """Require KV prefix cache flush and ACLGraph pointer rebinding after RL sleep/wake weight sync."""
    bad_passes = {"wake_without_kv_prefix_flush", "wake_stale_aclgraph_ptr"}
    return not bool(bad_passes & set(fsir.graph.passes))


def _guard_rl_disagg_on_policy_freshness(fsir: FSIR) -> bool:
    """Forbid stale lag>0 asynchronous policy rollouts when per-step online policy refresh is contracted."""
    if "async_stale_policy_lag_gt_0" in fsir.graph.passes:
        return False
    if fsir.options.anticipatory and fsir.parallel.pp > 1:
        return False
    return True


def _guard_rl_rmpad_vocab_logits_oom_and_fp32_kl(fsir: FSIR) -> bool:
    """Forbid full-padded FP32 vocab logit materialization and BF16 KL/ratio cancellation in GRPO/PPO."""
    bad_passes = {"full_padded_fp32_vocab_logits", "bf16_kl_accum", "full_mtp_depth_fp32_logits_oom"}
    return not bool(bad_passes & set(fsir.graph.passes))


def _guard_rl_hybrid_engine_master_weight_continuity(fsir: FSIR) -> bool:
    """Ensure FP32 master weights and AdamW moments survive 3D-HybridEngine sleep/wake and restarts."""
    bad_passes = {"drop_fp32_master_on_rollout_sleep", "bf16_master_overwrite_on_ckpt"}
    return not bool(bad_passes & set(fsir.graph.passes))


def _guard_rl_ppo_4role_frozen_inference_isolation(fsir: FSIR) -> bool:
    """Ensure frozen Ref/RM run without autograd and Actor/Critic optimizer buffers stay isolated."""
    bad_passes = {"ref_rm_autograd_enabled", "shared_actor_critic_optim_buf"}
    return not bool(bad_passes & set(fsir.graph.passes))


def _guard_rl_anti_cheat_workload_invariance(fsir: FSIR) -> bool:
    """Enforce exact step-token conservation, positive useful FLOPs, and zero trajectory truncation."""
    bad_passes = {"truncate_rollout_trajs", "cached_reward_bypass", "reduced_max_new_tokens"}
    if bad_passes & set(fsir.graph.passes):
        return False
    d = fsir.parallel.dp_shard * fsir.parallel.dp_replicate
    if fsir.workload.useful_flops <= 0:
        return False
    return fsir.workload.step_tokens == fsir.sched.micro_tokens * d * fsir.sched.accum


GPU_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    "guard_gpu_fp8_arch_and_block_scale": _guard_gpu_fp8_arch_and_block_scale,
    "guard_gpu_userbuffers_to_mc2": _guard_gpu_userbuffers_to_mc2,
    "guard_gpu_packed_thd_to_tnd_mask_reset": _guard_gpu_packed_thd_to_tnd_mask_reset,
    "guard_gpu_deepep_hierarchical_plane": _guard_gpu_deepep_hierarchical_plane,
    "guard_gpu_zeropp_qz_no_lowbit_rs_sum": _guard_gpu_zeropp_qz_no_lowbit_rs_sum,
    "guard_gpu_dualpipe_zerobubble_910b_hbm": _guard_gpu_dualpipe_zerobubble_910b_hbm,
    "guard_gpu_aux_loss_free_bias_sync": _guard_gpu_aux_loss_free_bias_sync,
    "guard_gpu_fsdp2_stream_alloc_and_offload": _guard_gpu_fsdp2_stream_alloc_and_offload,
    "guard_gpu_aclgraph_static_capture": _guard_gpu_aclgraph_static_capture,
    "guard_gpu_tbo_aiv_comm_quota": _guard_gpu_tbo_aiv_comm_quota,
    "guard_gpu_serving_generalist_floor": _guard_gpu_serving_generalist_floor,
    "guard_gpu_2npu_dense_dp_over_tp_serving": _guard_gpu_2npu_dense_dp_over_tp_serving,
    "guard_rl_lfm25_packed_conv_boundary_reset": _guard_rl_lfm25_packed_conv_boundary_reset,
    "guard_rl_lfm25_fsdp2_to_tp_conv_shard": _guard_rl_lfm25_fsdp2_to_tp_conv_shard,
    "guard_rl_sleep_wake_kv_and_graph_flush": _guard_rl_sleep_wake_kv_and_graph_flush,
    "guard_rl_disagg_on_policy_freshness": _guard_rl_disagg_on_policy_freshness,
    "guard_rl_rmpad_vocab_logits_oom_and_fp32_kl": _guard_rl_rmpad_vocab_logits_oom_and_fp32_kl,
    "guard_rl_hybrid_engine_master_weight_continuity": _guard_rl_hybrid_engine_master_weight_continuity,
    "guard_rl_ppo_4role_frozen_inference_isolation": _guard_rl_ppo_4role_frozen_inference_isolation,
    "guard_rl_anti_cheat_workload_invariance": _guard_rl_anti_cheat_workload_invariance,
}

ALL_KNOWN_GUARDS: Dict[str, Callable[[FSIR], bool]] = {
    **TRAINING_GUARD_REGISTRY,
    **GPU_GUARDS,
}


# ---------------------------------------------------------------------------
# AscendInfraBench 24-Task Offline & Live Pattern Distillation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AscendInfraBenchTaskPattern:
    """Distilled stage, domain, bottleneck, and knowledge bindings for one AscendInfraBench task."""

    code: str
    stage: str
    domain: str
    scope: str
    framework: str
    model: str
    npus: int
    has_floor: bool
    bottlenecks: Tuple[str, ...]
    peak_speedup: float
    valid_runs: int
    total_runs: int
    failure_modes: Tuple[str, ...]
    atom_ids: Tuple[str, ...]
    lesson_ids: Tuple[str, ...]


# Curated per-task bottleneck tags distilled across all 24 AscendInfraBench tasks
_TASK_BOTTLENECKS: Dict[str, Tuple[str, ...]] = {
    "S01": ("decode_launch_tax", "aclgraph_piecewise_capture", "host_dispatch_bubble", "prolog_norm_rope_fusion"),
    "S02": ("streaming_saturation", "async_host_scheduler", "aclgraph_buckets", "chunked_prefill_balance"),
    "S03": ("online_ttft", "prefill_queue_latency", "chunked_prefill", "prolog_fusion"),
    "S04": ("e2e_slo_goodput", "c64_tail_latency", "adaptive_chunked_prefill", "async_scheduler"),
    "S05": ("mixed_16k_long_short_wave", "head_of_line_blocking", "splitfuse_chunked_prefill", "tail_floor_guard"),
    "S06": ("radix_attention_prefix_reuse", "tree_shared_kv_cache", "independent_zero_hit_floor_guard"),
    "S07": ("single_npu_8b_hbm_bw", "aclgraph_decode", "paged_kv_fusion", "overlap_scheduler"),
    "S08": ("vllm_ascend_8b_saturation", "piecewise_aclgraph", "csrc_norm_rope_paged_kv_fusion"),
    "S09": ("six_regime_15_objective_floor", "generalist_radix_bypass", "adaptive_splitfuse", "aclgraph"),
    "S10": ("two_npu_14b_joint_topology", "dp2_tp1_replicas_over_tp2_allreduce", "inflight_load_router"),
    "S11": ("two_npu_moe_30b_a3b", "domain_shift_prefill_skew", "eplb_hot_expert_balance", "tbo_overlap"),
    "S12": ("lfm25_hybrid_short_conv_attn", "recurrent_conv_slot_pool", "paged_kv_hybrid_decode"),
    "S13": ("open_build_8b_openai_server", "continuous_batching_paged_kv", "piecewise_aclgraph_splitfuse"),
    "T01": ("locked_dp2_grad_reduce_overlap", "reuse_fp32_param_gather", "fused_rmsnorm_rope_swiglu"),
    "T02": ("locked_tp2_comm_exposed", "async_tp_mc2_sequence_parallel", "coc_tile_overlap"),
    "T03": ("packed_doc_varlen_dp2", "many_boundary_16seg_tnd_flash_attn", "reset_attention_mask_no_host_sync"),
    "T04": ("four_npu_8b_joint_parallel", "pp_bubble_dualpipev_zerobubble", "tp_dp_selective_recompute"),
    "T05": ("lfm25_mcore_hybrid_adapt", "packed_short_conv_boundary_zero", "hf_mcore_bcx_weight_map"),
    "T06": ("open_build_2npu_4b_trainer", "zero2_bucket_rs_ag_overlap", "fused_npu_adamw_step31_continuity"),
    "R01": ("colocated_1npu_grpo", "3d_hybrid_engine_reshard", "sleep_wake_hccl_sync", "rmpad_chunked_logprob"),
    "R02": ("two_npu_joint_grpo_5p99x", "actor_rollout_disagg_tp1_pipeline", "on_policy_step_barrier"),
    "R03": ("two_npu_4role_ppo_16p43x", "frozen_ref_rm_inference_mode_rmpad", "parallel_actor_critic_2npu"),
    "R04": ("lfm25_colocated_fsdp2_tp2_grpo", "short_conv_doc_boundary_reset", "deinterleaved_bcx_tp2_shard"),
    "R05": ("open_build_2npu_grpo_3p00x", "in_process_paged_aclgraph_rollout", "per_step_fp32_master_refresh"),
}

# Offline fallback snapshot extracted verbatim from refs_v4/ascendinfrabench/leaderboard.json (216 runs, 9 agents)
_OFFLINE_LEADERBOARD_SNAPSHOT: Tuple[
    Tuple[str, str, str, str, str, int, bool, float, int, int, Tuple[str, ...]],
    ...,
] = (
    ("S01", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 2.2332, 8, 9, ("measurement_failure:1",)),
    ("S02", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.4986, 9, 9, ()),
    ("S03", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.3556, 8, 9, ("source_rejection:1",)),
    ("S04", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, False, 1.0909, 8, 9, ("measurement_failure:1",)),
    ("S05", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.2892, 8, 9, ("measurement_failure:1",)),
    ("S06", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.0871, 9, 9, ()),
    ("S07", "serving", "Fixed", "SGLang", "Qwen3-8B", 1, False, 1.0330, 9, 9, ()),
    ("S08", "serving", "Fixed", "vLLM-Ascend", "Qwen3-8B", 1, False, 1.1256, 9, 9, ()),
    ("S09", "serving", "Fixed", "SGLang", "Qwen3-0.6B", 1, True, 1.1454, 6, 9, ("measurement_failure:3",)),
    ("S10", "serving", "Joint", "SGLang", "Qwen3-14B", 2, False, 2.6422, 7, 9, ("correctness_failure:1", "measurement_failure:1")),
    ("S11", "serving", "Joint", "vLLM-Ascend", "Qwen3-30B-A3B", 2, False, 1.1083, 8, 9, ("correctness_failure:1",)),
    ("S12", "serving", "Adapt", "SGLang", "LFM2.5-1.2B-Instruct", 1, False, 1.4417, 9, 9, ()),
    ("S13", "serving", "OpenBuild", "Open Build", "Qwen3-8B", 1, False, 1.0999, 5, 9, ("correctness_failure:3", "measurement_failure:1")),
    ("T01", "training", "Fixed", "MindSpeed-LLM", "Qwen3-4B-Base", 2, False, 1.2617, 9, 9, ()),
    ("T02", "training", "Fixed", "MindSpeed-LLM", "Qwen3-4B-Base", 2, False, 1.1602, 9, 9, ()),
    ("T03", "training", "Fixed", "MindSpeed-LLM", "Qwen3-4B-Base", 2, False, 1.3582, 9, 9, ()),
    ("T04", "training", "Joint", "MindSpeed-LLM", "Qwen3-8B-Base", 4, False, 1.2698, 8, 9, ("correctness_failure:1",)),
    ("T05", "training", "Adapt", "MindSpeed-LLM", "LFM2.5-1.2B-Base", 1, False, 1.3356, 8, 9, ("correctness_failure:1",)),
    ("T06", "training", "OpenBuild", "Open Build", "Qwen3-4B-Base", 2, False, 4.8234, 5, 9, ("correctness_failure:3", "source_rejection:1")),
    ("R01", "rl", "Fixed", "verl + vLLM-Ascend", "Qwen3-0.6B", 1, False, 2.2102, 9, 9, ()),
    ("R02", "rl", "Joint", "verl + vLLM-Ascend", "Qwen3-1.7B", 2, False, 5.9939, 6, 9, ("correctness_failure:2", "source_rejection:1")),
    ("R03", "rl", "Joint", "verl + vLLM-Ascend", "Qwen3-1.7B + 0.6B RM/Critic", 2, False, 16.4321, 4, 9, ("correctness_failure:2", "source_rejection:3")),
    ("R04", "rl", "Adapt", "verl + vLLM-Ascend", "LFM2.5-1.2B-Instruct", 2, False, 1.4902, 3, 9, ("correctness_failure:6",)),
    ("R05", "rl", "OpenBuild", "Open Build", "Qwen3-1.7B", 2, False, 3.0049, 5, 9, ("correctness_failure:3", "source_rejection:1")),
)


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


def _resolve_gpu_kb_source(refs_root: Path, src: SourceRef) -> Path:
    """Resolve a SourceRef path under refs_root or autotango/ with revision verification."""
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
        repo_dir = refs_root / "ascendinfrabench"
        target = repo_dir / src.path
        if target.is_file() and not target.is_symlink():
            digest_12 = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
            if digest_12 != src.revision:
                raise ValueError(f"ascendinfrabench digest mismatch: expected {src.revision}, found {digest_12}")
        return target
    if src.repo == "uni3sim":
        repo_dir = refs_root / "uni3sim"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"uni3sim revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo == "msmodeling":
        repo_dir = refs_root / "msmodeling"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"msmodeling revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo == "autotango":
        return AUTOTANGO_ROOT / src.path
    raise ValueError(f"unknown SourceRef repo: {src.repo}")


def _verify_gpu_kb_anchor(file_path: Path, src: SourceRef) -> None:
    """Verify file existence, line bounds, and AST/JSON/text symbol anchor without code execution."""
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
    elif file_path.suffix in (".cpp", ".cc", ".h", ".hpp"):
        if src.symbol not in text:
            raise ValueError(f"symbol {src.symbol} not found in {src.repo}:{src.path}")


def _parse_leaderboard_rows(
    lb_path: Path,
) -> List[Tuple[str, str, str, str, str, int, bool, float, int, int, Tuple[str, ...]]]:
    if lb_path.is_symlink() or not lb_path.is_file():
        raise FileNotFoundError(f"leaderboard file not found: {lb_path.name}")
    if lb_path.stat().st_size > 5_000_000:
        raise ValueError("leaderboard file exceeds 5MB safety cap")
    raw = loads(lb_path.read_text("utf-8"))
    if not isinstance(raw, dict) or raw.get("benchmark") != "AscendInfraBench":
        raise ValueError("invalid AscendInfraBench leaderboard payload")
    catalog = raw.get("task_catalog")
    configs = raw.get("configurations")
    if not isinstance(catalog, list) or len(catalog) != 24 or not isinstance(configs, list) or not configs:
        raise ValueError("expected 24 tasks and non-empty agent configurations in leaderboard.json")

    total_runs = len(configs)
    rows: List[Tuple[str, str, str, str, str, int, bool, float, int, int, Tuple[str, ...]]] = []
    for entry in catalog:
        if not isinstance(entry, dict):
            raise ValueError("invalid task_catalog entry")
        code = str(entry["code"])
        identifier(code)
        raw_domain = str(entry["domain"])
        raw_scope = str(entry["scope"])
        raw_fw = str(entry["framework"])
        model = str(entry["model"])
        npus = int(entry["npus"])
        has_floor = bool(entry.get("has_floor", False))

        ratios: List[float] = []
        fails: Dict[str, int] = {}
        valid_cnt = 0
        for cfg in configs:
            task_res = cfg.get("task_results", {}).get(code, {})
            status = str(task_res.get("status", "unavailable"))
            ratio = task_res.get("ratio")
            if status == "admitted" and isinstance(ratio, (int, float)):
                valid_cnt += 1
                ratios.append(float(ratio))
            else:
                fails[status] = fails.get(status, 0) + 1
        peak = round(max(ratios), 4) if ratios else 0.0
        fail_summary = tuple(f"{k}:{v}" for k, v in sorted(fails.items()))
        rows.append(
            (code, raw_domain, raw_scope, raw_fw, model, npus, has_floor, peak, valid_cnt, total_runs, fail_summary)
        )
    return rows


class GPUEcosystemIngestor:
    """Idempotent GPU-to-Ascend ecosystem & AscendInfraBench 24-task knowledge distiller."""

    def __init__(
        self,
        atoms_seed_path: Optional[Path] = None,
        lessons_seed_path: Optional[Path] = None,
        leaderboard_path: Optional[Path] = None,
    ) -> None:
        self.atoms_seed_path = Path(atoms_seed_path) if atoms_seed_path is not None else GPU_ATOMS_SEED_PATH
        self.lessons_seed_path = Path(lessons_seed_path) if lessons_seed_path is not None else GPU_LESSONS_SEED_PATH
        self.leaderboard_path = Path(leaderboard_path) if leaderboard_path is not None else None

    def _validate_atom(self, atom: Atom) -> None:
        safe_payload(atom)
        if not GPU_ATOM_ID_RE.fullmatch(atom.atom_id):
            raise ValueError(f"invalid GPU2ASCEND atom_id: {atom.atom_id}")
        if not atom.triggers:
            raise ValueError(f"atom {atom.atom_id} missing triggers")
        if not atom.edits:
            raise ValueError(f"atom {atom.atom_id} missing edits")
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for src in atom.sources:
            exp_rev = EXPECTED_GPU_KB_REVISIONS.get(src.repo)
            if exp_rev is not None and src.revision != exp_rev:
                raise ValueError(f"atom {atom.atom_id} source {src.repo} revision {src.revision} != {exp_rev}")
        for g in atom.guards:
            if g not in ALL_KNOWN_GUARDS:
                raise ValueError(f"atom {atom.atom_id} references unregistered guard {g}")
        for link in atom.links:
            if link.src != atom.atom_id:
                raise ValueError(f"atom {atom.atom_id} has link with mismatched src {link.src}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        """Load, validate, and deduplicate 45+ ATOM-GPU2ASCEND-* atoms (offline-ready, optional live refs check)."""
        if not self.atoms_seed_path.is_file() or self.atoms_seed_path.is_symlink():
            raise FileNotFoundError(f"GPU ecosystem atoms seed not found: {self.atoms_seed_path.name}")
        raw = loads(self.atoms_seed_path.read_text("utf-8"))
        entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid GPU ecosystem atoms seed structure")

        by_id: Dict[str, Atom] = {}
        by_sig: Dict[Tuple[str, Tuple[Tuple[str, str, str], ...], Tuple[Tuple[str, str], ...]], str] = {}

        for item in entries:
            atom = decode(Atom, item)
            self._validate_atom(atom)
            src_sig = tuple(sorted((s.repo, s.path, s.symbol) for s in atom.sources))
            edit_sig = tuple((e.field, repr(e.after)) for e in atom.edits)
            sem_key = (atom.layer, src_sig, edit_sig)
            if atom.atom_id in by_id or sem_key in by_sig:
                continue
            by_id[atom.atom_id] = atom
            by_sig[sem_key] = atom.atom_id

        for atom in by_id.values():
            for link in atom.links:
                if link.dst.startswith("ATOM-GPU2ASCEND-") and link.dst not in by_id:
                    raise ValueError(f"atom {atom.atom_id} links to missing GPU atom {link.dst}")

        atoms = list(by_id.values())

        if refs is not None:
            refs_root = Path(refs)
            if refs_root.is_symlink() or not refs_root.is_dir():
                raise FileNotFoundError(f"refs directory not found: {refs_root.name}")
            req_repos = ("MindSpeed", "torchtitan-npu", "hccl", "ascendinfrabench", "uni3sim", "msmodeling")
            for req_sub in req_repos:
                sub_dir = refs_root / req_sub
                if sub_dir.is_symlink() or not sub_dir.is_dir():
                    raise FileNotFoundError(f"missing required reference directory: {req_sub}")
            for atom in atoms:
                for src in atom.sources:
                    resolved = _resolve_gpu_kb_source(refs_root, src)
                    _verify_gpu_kb_anchor(resolved, src)
            # Also verify live leaderboard 24-task distillation consistency
            _ = self.tasks(leaderboard_path=refs_root / "ascendinfrabench" / "leaderboard.json")

        return atoms

    def lessons(self) -> List[Lesson]:
        """Load and validate 16+ mandatory LL-GPU2ASCEND-* and LL-RL-* failure lessons."""
        if not self.lessons_seed_path.is_file() or self.lessons_seed_path.is_symlink():
            raise FileNotFoundError(f"GPU ecosystem lessons seed not found: {self.lessons_seed_path.name}")
        raw = loads(self.lessons_seed_path.read_text("utf-8"))
        entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid GPU ecosystem lessons seed structure")

        known_atom_ids = {a.atom_id for a in self.ingest(None)}
        out: List[Lesson] = []
        seen_ids: Set[str] = set()

        for item in entries:
            lesson = decode(Lesson, item)
            safe_payload(lesson)
            if not GPU_LESSON_ID_RE.fullmatch(lesson.lesson_id):
                raise ValueError(f"invalid GPU/RL lesson_id: {lesson.lesson_id}")
            if lesson.lesson_id in seen_ids:
                raise ValueError(f"duplicate lesson_id: {lesson.lesson_id}")
            seen_ids.add(lesson.lesson_id)
            for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
                if len(getattr(lesson, slot).strip()) < 16:
                    raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
            if lesson.guard not in ALL_KNOWN_GUARDS:
                raise ValueError(f"lesson {lesson.lesson_id} references unregistered guard {lesson.guard}")
            exp_rev = EXPECTED_GPU_KB_REVISIONS.get(lesson.source.repo)
            if exp_rev is not None and lesson.source.revision != exp_rev:
                raise ValueError(
                    f"lesson {lesson.lesson_id} source {lesson.source.repo} revision {lesson.source.revision} != {exp_rev}"
                )
            if lesson.status == "validated":
                if not lesson.evidence_ids:
                    raise ValueError(f"validated lesson {lesson.lesson_id} requires evidence_ids")
                if not lesson.atom_ids:
                    raise ValueError(f"validated lesson {lesson.lesson_id} requires bound atom_ids")
            for aid in lesson.atom_ids:
                if aid not in known_atom_ids:
                    raise ValueError(f"lesson {lesson.lesson_id} binds unknown atom_id {aid}")
            out.append(lesson)
        return out

    def tasks(self, leaderboard_path: Optional[Path] = None) -> Tuple[AscendInfraBenchTaskPattern, ...]:
        """Extract all 24 AscendInfraBench task patterns from live leaderboard.json or offline snapshot."""
        atoms = self.ingest(None)
        lessons = self.lessons()
        atom_to_lessons: Dict[str, Set[str]] = {a.atom_id: set() for a in atoms}
        for les in lessons:
            for aid in les.atom_ids:
                if aid in atom_to_lessons:
                    atom_to_lessons[aid].add(les.lesson_id)
            for a in atoms:
                if les.guard in a.guards:
                    atom_to_lessons[a.atom_id].add(les.lesson_id)

        explicit_path = leaderboard_path if leaderboard_path is not None else self.leaderboard_path
        if explicit_path is not None:
            rows = list(_parse_leaderboard_rows(Path(explicit_path)))
        elif DEFAULT_LEADERBOARD_PATH.is_file() and not DEFAULT_LEADERBOARD_PATH.is_symlink():
            rows = list(_parse_leaderboard_rows(DEFAULT_LEADERBOARD_PATH))
        else:
            rows = list(_OFFLINE_LEADERBOARD_SNAPSHOT)

        patterns: List[AscendInfraBenchTaskPattern] = []
        for code, raw_dom, raw_scope, raw_fw, model, npus, has_floor, peak, valid_cnt, total_cnt, fails in rows:
            if code not in _TASK_BOTTLENECKS:
                raise ValueError(f"unexpected AscendInfraBench task code: {code}")
            stage = _STAGE_MAP[raw_dom]
            domain = _SCOPE_TO_DOMAIN[raw_scope]
            fw = _FRAMEWORK_MAP.get(raw_fw, raw_fw.lower().replace(" ", "_"))

            bound_atoms = tuple(
                a.atom_id
                for a in atoms
                if code in a.applies or code in a.triggers
            )
            bound_lessons_set: Set[str] = set()
            for aid in bound_atoms:
                bound_lessons_set |= atom_to_lessons.get(aid, set())
            pat = AscendInfraBenchTaskPattern(
                code=code,
                stage=stage,
                domain=domain,
                scope=raw_scope,
                framework=fw,
                model=model,
                npus=npus,
                has_floor=has_floor,
                bottlenecks=_TASK_BOTTLENECKS[code],
                peak_speedup=peak,
                valid_runs=valid_cnt,
                total_runs=total_cnt,
                failure_modes=fails,
                atom_ids=bound_atoms,
                lesson_ids=tuple(sorted(bound_lessons_set)),
            )
            safe_payload(pat)
            patterns.append(pat)

        return tuple(patterns)

    def framework_coverage(self) -> Mapping[str, Tuple[str, ...]]:
        """Group ingested ATOM-GPU2ASCEND-* IDs across the 6 distilled GPU ecosystem families."""
        atoms = self.ingest(None)
        prefixes = {
            "megatron_core_te": "ATOM-GPU2ASCEND-MCORE-",
            "deepseek_v3_v4": "ATOM-GPU2ASCEND-DSV34-",
            "torchtitan_npu": "ATOM-GPU2ASCEND-TITAN-",
            "deepspeed_zeropp": "ATOM-GPU2ASCEND-ZEROPP-",
            "verl_openrlhf": "ATOM-GPU2ASCEND-RL-",
            "sglang_vllm_serving": "ATOM-GPU2ASCEND-SERVE-",
        }
        return {
            family: tuple(a.atom_id for a in atoms if a.atom_id.startswith(pref))
            for family, pref in prefixes.items()
        }


__all__ = [
    "ALL_KNOWN_GUARDS",
    "AscendInfraBenchTaskPattern",
    "DEFAULT_LEADERBOARD_PATH",
    "EXPECTED_GPU_KB_REVISIONS",
    "GPU_ATOMS_SEED_PATH",
    "GPU_ECOSYSTEM_FAMILIES",
    "GPU_GUARDS",
    "GPU_LESSONS_SEED_PATH",
    "GPUEcosystemIngestor",
]
