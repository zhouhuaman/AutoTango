"""AutoTango v3.0 Heterogeneous Quota-Aware Swarm Router (`3+1` Fleet + Specialist).

Models the battle-proven Ascend 950DT sprint topology:
  - Fast Fleet (`N` high-throughput workers, default 3) handles broad `standard_rsi` waves.
  - Specialist Expert (`1` deep-reasoning worker) focuses exclusively on:
      * `P0_HIDDEN_REPAIR` / `P0_ESCALATION` (allowed while specialist 7d quota < 92%)
      * `P1_HARD_OP` (allowed ONLY while specialist 7d quota < 82%; auto-standby above 82%
        to preserve emergency P0 rescue capacity).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class SwarmTask:
    op_name: str
    lane: str  # P0_HIDDEN_REPAIR | P0_ESCALATION | P1_HARD_OP | STANDARD_RSI
    priority_score: float = 0.0
    gap_to_top1: float = 0.0
    reason: str = ""


@dataclass
class WorkerQuotaState:
    fast_workers_capacity: int = 3
    specialist_capacity: int = 1
    specialist_7d_used_pct: float = 0.0
    fast_5h_remaining_pct: float = 100.0
    specialist_p1_cap_pct: float = 82.0
    specialist_p0_cap_pct: float = 92.0


class QuotaAwareSwarmRouter:
    """Deterministic priority & quota-aware task scheduler across heterogeneous model roles."""

    def __init__(self, quota: Optional[WorkerQuotaState] = None) -> None:
        self.quota = quota or WorkerQuotaState()

    def can_specialist_run(self, lane: str) -> bool:
        used = self.quota.specialist_7d_used_pct
        if lane in ("P0_HIDDEN_REPAIR", "P0_ESCALATION"):
            return used < self.quota.specialist_p0_cap_pct
        if lane == "P1_HARD_OP":
            return used < self.quota.specialist_p1_cap_pct
        return False

    def route(
        self,
        tasks: List[SwarmTask],
        active_ops: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        locked = set(active_ops or set())
        p0_queue = sorted(
            [t for t in tasks if t.lane in ("P0_HIDDEN_REPAIR", "P0_ESCALATION") and t.op_name not in locked],
            key=lambda x: (0 if x.lane == "P0_HIDDEN_REPAIR" else 1, -x.priority_score, -x.gap_to_top1),
        )
        p1_queue = sorted(
            [t for t in tasks if t.lane == "P1_HARD_OP" and t.op_name not in locked],
            key=lambda x: (-x.priority_score, -x.gap_to_top1),
        )
        std_queue = sorted(
            [t for t in tasks if t.lane == "STANDARD_RSI" and t.op_name not in locked],
            key=lambda x: (-x.priority_score, -x.gap_to_top1),
        )

        specialist_assignments: List[Dict[str, Any]] = []
        specialist_standby_reason: Optional[str] = None
        claimed: Set[str] = set(locked)

        # Assign Specialist slots (P0 strictly ahead of P1, subject to 92% / 82% quota caps)
        for _ in range(self.quota.specialist_capacity):
            picked: Optional[SwarmTask] = None
            for t in p0_queue:
                if t.op_name not in claimed:
                    if self.can_specialist_run(t.lane):
                        picked = t
                    else:
                        specialist_standby_reason = (
                            f"specialist_quota_guard_p0:{self.quota.specialist_7d_used_pct:.1f}%>="
                            f"{self.quota.specialist_p0_cap_pct:.0f}%"
                        )
                    break
            if picked is None and specialist_standby_reason is None:
                for t in p1_queue:
                    if t.op_name not in claimed:
                        if self.can_specialist_run(t.lane):
                            picked = t
                        else:
                            specialist_standby_reason = (
                                f"specialist_quota_guard_p1:{self.quota.specialist_7d_used_pct:.1f}%>="
                                f"{self.quota.specialist_p1_cap_pct:.0f}%"
                            )
                        break
            if picked is not None:
                claimed.add(picked.op_name)
                specialist_assignments.append(
                    {
                        "role": "specialist_expert",
                        "op_name": picked.op_name,
                        "lane": picked.lane,
                        "reason": picked.reason,
                    }
                )

        # Assign Fast Fleet slots
        fast_assignments: List[Dict[str, Any]] = []
        for t in std_queue:
            if len(fast_assignments) >= self.quota.fast_workers_capacity:
                break
            if t.op_name in claimed:
                continue
            claimed.add(t.op_name)
            fast_assignments.append(
                {
                    "role": "fast_worker",
                    "op_name": t.op_name,
                    "lane": t.lane,
                    "reason": t.reason,
                }
            )

        return {
            "topology": f"{self.quota.fast_workers_capacity}x_fast+{self.quota.specialist_capacity}x_specialist",
            "specialist_7d_used_pct": self.quota.specialist_7d_used_pct,
            "specialist_p1_cap_pct": self.quota.specialist_p1_cap_pct,
            "specialist_p0_cap_pct": self.quota.specialist_p0_cap_pct,
            "specialist_standby_reason": specialist_standby_reason,
            "specialist_assignments": specialist_assignments,
            "fast_assignments": fast_assignments,
            "pending_p0_count": max(0, len([t for t in p0_queue if t.op_name not in claimed])),
            "pending_p1_count": max(0, len([t for t in p1_queue if t.op_name not in claimed])),
            "pending_std_count": max(0, len([t for t in std_queue if t.op_name not in claimed])),
        }
