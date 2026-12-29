"""AutoTango virtual RL SDK."""

from .contracts import (
    RLFSIR,
    MemoryLifecycleIR,
    RLWorkloadSpec,
    RolePlacementIR,
    RolloutEngineIR,
    TrainUpdateIR,
    WeightRefitIR,
)
from .rl_evo import (
    EquivalenceGate,
    NumericalReplay,
    check_equivalence,
    evolve_rl,
    grpo_advantages,
    kl_divergence,
    packed_short_conv,
    ppo_gae,
    probe,
)
from .rl_simulator import PolicyVersion, RLResult, Stage, lane_loads, simulate_rl

__all__ = [
    "RLFSIR",
    "EquivalenceGate",
    "MemoryLifecycleIR",
    "NumericalReplay",
    "PolicyVersion",
    "RLResult",
    "RLWorkloadSpec",
    "RolePlacementIR",
    "RolloutEngineIR",
    "Stage",
    "TrainUpdateIR",
    "WeightRefitIR",
    "check_equivalence",
    "evolve_rl",
    "grpo_advantages",
    "kl_divergence",
    "lane_loads",
    "packed_short_conv",
    "ppo_gae",
    "probe",
    "simulate_rl",
]
