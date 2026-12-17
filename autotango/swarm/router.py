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
from typing import Any, Dict, List, Optional, Set, Tuple

CURVE_REGIME_RISING = "RISING_FAST_TRACK"
CURVE_REGIME_STAGNANT = "STAGNANT_OVERHAUL"
CURVE_REGIME_SATURATED = "SATURATED_FREEZE"
CURVE_REGIME_STEADY = "STEADY_MONITOR"


def classify_curve_regime(
    *,
    std_gap_to_top1: Optional[float],
    hid_gap_to_top1: Optional[float] = None,
    beats_top1: bool = False,
    last_verdict: str = "KEEP",
    last_ab_delta: float = 0.0,
    net_gain: float = 0.0,
    recent_drops: int = 0,
) -> Dict[str, str]:
    """Classify an operator's tuning curve slope into an actionable Swarm routing regime.

    Rules:
      - `SATURATED_FREEZE`: already beats #1 or within physical ceiling (`std_gap<=1.2` & `hid_gap<=3.0`).
      - `STAGNANT_OVERHAUL`: repeated DROPs or flat slope (`<0.25` pts) despite large gap (`std>=5` or `total>=14`)
        -> ban fast-fleet micro-tuning, route to Specialist for paradigm-level architectural overhaul.
      - `RISING_FAST_TRACK`: strong recent upward slope (`KEEP >= +0.35` or `net_gain >= 4.0` with `<=1` recent DROP
        and `std_gap >= 2.0`) -> prioritize on Fast Fleet for highest point-per-token ROI.
      - `STEADY_MONITOR`: intermediate regime.
    """
    sg = float(std_gap_to_top1) if std_gap_to_top1 is not None else 0.0
    hg = float(hid_gap_to_top1) if hid_gap_to_top1 is not None else 0.0
    tot_gap = max(0.0, sg) + max(0.0, hg)

    if beats_top1 or (sg <= 1.2 and hg <= 3.0):
        return {
            "regime": CURVE_REGIME_SATURATED,
            "label": "🧊 已饱和冻结",
            "target_role": "freeze",
            "action": "已反超榜一或贴近物理极限，冻结免派单以零损耗额度",
        }
    if (last_verdict != "KEEP" or (recent_drops >= 2 and last_ab_delta < 0.25)) and (sg >= 5.0 or tot_gap >= 14.0):
        return {
            "regime": CURVE_REGIME_STAGNANT,
            "label": "⚡ 需专家大改",
            "target_role": "specialist_expert",
            "action": "局部微调已触顶/连DROP，停派快车，移交专家做 Cube/1-Launch 范式大改",
        }
    if (last_verdict == "KEEP" and last_ab_delta >= 0.35) or (net_gain >= 4.0 and recent_drops <= 1 and sg >= 2.0):
        return {
            "regime": CURVE_REGIME_RISING,
            "label": "🔥 快车追涨",
            "target_role": "fast_worker",
            "action": "上升斜率陡峭且空间充足，优先分配快车舰队高 ROI 抢分",
        }
    return {
        "regime": CURVE_REGIME_STEADY,
        "label": "• 常规观察",
        "target_role": "fast_worker",
        "action": "按常规队列择机复查",
    }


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
