"""AutoTango v3.0 Layer-2 Unified Multi-Agent Swarm Orchestration Package."""
from __future__ import annotations

from autotango.swarm.handoff import (
    FreshContextReviewer,
    ReviewFinding,
    StructuredHandoffPackage,
)
from autotango.swarm.harness import (
    PROMOTION_THRESHOLD,
    SOP_LANES,
    FrictionLedger,
    FrictionRecord,
    verify_bundle_imports,
)
from autotango.swarm.router import (
    QuotaAwareSwarmRouter,
    SwarmTask,
    WorkerQuotaState,
)

__all__ = [
    "SOP_LANES",
    "PROMOTION_THRESHOLD",
    "FrictionRecord",
    "FrictionLedger",
    "verify_bundle_imports",
    "StructuredHandoffPackage",
    "ReviewFinding",
    "FreshContextReviewer",
    "SwarmTask",
    "WorkerQuotaState",
    "QuotaAwareSwarmRouter",
]
