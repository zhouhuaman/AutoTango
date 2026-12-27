"""Dependency-free host-side adapters for document boundaries and rollout handoff.

Each invocation accepts the host's actual tensors/callables. No dynamic import
from an exported recipe, execution of patch text or checkpoint deserialization.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


def document_lengths(cu_seqlens, tokens):
    """Validate THD cumulative offsets before constructing TND attention inputs."""
    offsets = tuple(cu_seqlens)
    if (type(tokens) is not int or tokens <= 0 or len(offsets) < 2
            or any(type(x) is not int for x in offsets)
            or offsets[0] != 0 or offsets[-1] != tokens
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid packed document boundaries")
    return offsets[1:]


def packed_forward(block, hidden, cu_seqlens, *, cat):
    """Reference fallback for hybrid blocks. Recreate convolution and KV state per document.

    'hidden' is token-major. 'block' consumes one sequence plus keyword states
    and returns its hidden tensor. Supply torch.cat as 'cat' in the caller.
    """
    ends = document_lengths(cu_seqlens, len(hidden))
    start = 0
    outputs = []
    for end in ends:
        out = block(hidden[start:end], conv_state=None, kv_cache=None)
        if len(out) != end - start:
            raise ValueError("packed block changed token count")
        outputs.append(out)
        start = end
    return cat(outputs, dim=0)


def packed_attention(fusion_attention, q, k, v, heads, cu_seqlens, **kwargs):
    """Call torch_npu.npu_fusion_attention on causal, packed self-attention.

    The caller supplies the causal mask and sparse mode for the pinned stack.
    Keep Q/K/V offsets identical so no document can consume another's KV.
    """
    if not len(q) == len(k) == len(v) or kwargs.get("atten_mask") is None:
        raise ValueError("expected causal self attention")
    ends = document_lengths(cu_seqlens, len(q))
    return fusion_attention(q, k, v, heads, "TND", actual_seq_qlen=ends,
                            actual_seq_kvlen=ends, **kwargs)


@dataclass(frozen=True)
class RolloutHandoff:
    actor: Tuple[int, ...]
    rollout: Tuple[int, ...]

    def __post_init__(self):
        ranks = self.actor + self.rollout
        if (not self.actor or not self.rollout or len(set(ranks)) != len(ranks)
                or any(type(rank) is not int or rank < 0 for rank in ranks)):
            raise ValueError("invalid or overlapping actor and rollout pools")

    async def exchange(self, version, *, reshard, install, sample, update):
        """Overlap sampling and the next actor update after every shard is acknowledged.

        Host adapters own device placement, immutable weight snapshots, sleep/wake
        and transport. A failed branch cancels its peer before returning.
        """
        import asyncio
        if type(version) is not int or version < 0:
            raise ValueError("invalid policy version")
        shards = await reshard(version, self.actor, self.rollout)
        if set(shards) != set(self.rollout):
            raise ValueError("incomplete reshard")
        received = await asyncio.gather(*(install(r, shards[r], version) for r in self.rollout))
        if any(type(v) is not int or v != version for v in received):
            raise ValueError("stale rollout weights")
        jobs = [asyncio.create_task(sample(version)), asyncio.create_task(update(version + 1))]
        try:
            (policy, batch), current = await asyncio.gather(*jobs)
            if policy != version or current != version + 1:
                raise ValueError("policy version drift")
            return batch, policy, current
        finally:
            for job in jobs:
                if not job.done():
                    job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)


def state_issues(fsir):
    """Enforce state and causal-boundary invariants even on direct V1 replay."""
    from autotango.kb.gpu_ecosystem_ingestor import GPU_GUARDS
    from .contracts import Issue
    issues = []
    for guard, lesson in (
        ("guard_gpu_packed_thd_to_tnd_mask_reset", "LL-GPU2ASCEND-003"),
        ("guard_rl_lfm25_packed_conv_boundary_reset", "LL-RL-001"),
        ("guard_rl_lfm25_fsdp2_to_tp_conv_shard", "LL-RL-002"),
        ("guard_rl_sleep_wake_kv_and_graph_flush", "LL-RL-003"),
        ("guard_rl_hybrid_engine_master_weight_continuity", "LL-RL-006"),
        ("guard_rl_ppo_4role_frozen_inference_isolation", "LL-RL-007"),
    ):
        if not GPU_GUARDS[guard](fsir):
            issues.append(Issue("STATE_LEAK", "graph", guard, (fsir.workload.model,), (), lesson))
    if "async_stale_policy_lag_gt_0" in fsir.graph.passes:
        issues.append(Issue("STATE_LEAK", "sched", "stale_policy", (), (), "LL-RL-004"))
    return issues
