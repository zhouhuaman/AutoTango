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
    CURVE_REGIME_RISING,
    CURVE_REGIME_SATURATED,
    CURVE_REGIME_STAGNANT,
    CURVE_REGIME_STEADY,
    QuotaAwareSwarmRouter,
    SwarmTask,
    WorkerQuotaState,
    classify_curve_regime,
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
    "CURVE_REGIME_RISING",
    "CURVE_REGIME_STAGNANT",
    "CURVE_REGIME_SATURATED",
    "CURVE_REGIME_STEADY",
    "classify_curve_regime",
]
