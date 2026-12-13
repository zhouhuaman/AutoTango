"""Pillar 2: Language-Agnostic Schedule Evolution, Bayesian UCB Selector & Compiler Co-Evolution."""
from __future__ import annotations

from autotango.evolution.ir import (
    REGIME_LARGE,
    REGIME_MID,
    REGIME_TINY,
    CanonicalScheduleIR,
    MultiRegimeDispatchPlan,
    RegimeSpec,
    build_canonical_schedule_ir,
    mutate_engine_aiv_to_aic,
    mutate_grid_wave,
    mutate_pipeline_depth,
    mutate_ub_tiling_ratio,
    splice_multi_regime_dispatch,
)
from autotango.evolution.selector import (
    CausalBayesianGeneSelector,
    EarlyStopCircuitBreaker,
    EliteCell,
    MAPElitesArchive,
    legacy_v6_route_score,
)
from autotango.evolution.coevolution import (
    BiShengIRCoEvolutionEngine,
    CoEvoIndividual,
    PassChromosome,
)

__all__ = [
    "REGIME_TINY",
    "REGIME_MID",
    "REGIME_LARGE",
    "RegimeSpec",
    "MultiRegimeDispatchPlan",
    "CanonicalScheduleIR",
    "build_canonical_schedule_ir",
    "mutate_grid_wave",
    "mutate_ub_tiling_ratio",
    "mutate_pipeline_depth",
    "mutate_engine_aiv_to_aic",
    "splice_multi_regime_dispatch",
    "CausalBayesianGeneSelector",
    "EarlyStopCircuitBreaker",
    "EliteCell",
    "MAPElitesArchive",
    "legacy_v6_route_score",
    "PassChromosome",
    "CoEvoIndividual",
    "BiShengIRCoEvolutionEngine",
]
