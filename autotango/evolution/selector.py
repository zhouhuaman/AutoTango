"""Causal Bottleneck-Conditioned Bayesian UCB + Thompson Gene Selector & MAP-Elites."""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from autotango.kb.genes import BaseGene, ExperienceGene, GeneBank, GuardGene
from autotango.kb.hardware import HardwareSpec


def legacy_v6_route_score(pass_prob: float, expected_gain: float, cost: float = 1.0) -> float:
    """Backward-compatible AutoTriton v6.1-lite route score formula."""
    return 0.5 * pass_prob + 0.3 * expected_gain + 0.2 * (1.0 / max(cost, 0.1))


@dataclass
class EarlyStopCircuitBreaker:
    """Prunes orthogonal gene families after consecutive sub-threshold (<3%) mutations.

    Prevents LLM token burn on saturated micro-tuning directions (ForgeKernel/AutoTriton v6.1 stop rule).
    """

    min_meaningful_gain_pct: float = 3.0
    max_stagnant_streak: int = 2
    family_streaks: Dict[str, int] = field(default_factory=dict)
    pruned_families: Set[str] = field(default_factory=set)

    def record_outcome(self, gene_family: str, verdict: str, delta_pct: float) -> bool:
        """Record an episode outcome; returns True if the gene family just tripped & pruned."""
        v = verdict.strip().upper()
        improved = (v == "KEEP") and (delta_pct >= self.min_meaningful_gain_pct)
        if improved:
            self.family_streaks[gene_family] = 0
            return False

        streak = self.family_streaks.get(gene_family, 0) + 1
        self.family_streaks[gene_family] = streak
        if streak >= self.max_stagnant_streak:
            self.pruned_families.add(gene_family)
            return True
        return False

    def is_pruned(self, gene_family: str) -> bool:
        return gene_family in self.pruned_families

    def reset(self) -> None:
        self.family_streaks.clear()
        self.pruned_families.clear()


@dataclass
class EliteCell:
    """Single MAP-Elites cell indexed by (ShapeRegime, BottleneckType)."""

    regime: str
    bottleneck: str
    ir_hash: str
    fitness_score: float
    genes: List[str]
    backend: str
    op_name: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MAPElitesArchive:
    """Quality-Diversity Archive over (ShapeRegime x PhysicalBottleneck) cells."""

    REGIMES = ("Tiny_SubWave", "Mid_L2_Resident", "Large_Streaming_Cube")
    BOTTLENECKS = (
        "LAUNCH_TAX_BOUND",
        "MULTI_KERNEL_CHAIN",
        "HBM_BW_OR_TAIL_SPLIT",
        "CUBE_OFFLOAD_CANDIDATE",
        "UB_SPILL_OR_SYNC_STALL",
        "SATURATED_NEAR_TOP1",
    )

    def __init__(self) -> None:
        self._grid: Dict[Tuple[str, str], EliteCell] = {}

    def update(self, candidate: EliteCell) -> bool:
        """Insert candidate if cell is unoccupied or strictly surpassed in fitness."""
        key = (candidate.regime, candidate.bottleneck)
        incumbent = self._grid.get(key)
        if incumbent is None or candidate.fitness_score > incumbent.fitness_score:
            self._grid[key] = candidate
            return True
        return False

    def get_elite(self, regime: str, bottleneck: str) -> Optional[EliteCell]:
        return self._grid.get((regime, bottleneck))

    def all_elites(self) -> List[EliteCell]:
        return list(self._grid.values())

    @property
    def total_capacity(self) -> int:
        return len(self.REGIMES) * len(self.BOTTLENECKS)

    def coverage_ratio(self) -> float:
        return len(self._grid) / float(self.total_capacity)

    def to_dict(self) -> Dict[str, object]:
        return {
            "occupied_cells": len(self._grid),
            "total_capacity": self.total_capacity,
            "coverage_ratio": round(self.coverage_ratio(), 4),
            "cells": [cell.to_dict() for cell in self._grid.values()],
        }


class CausalBayesianGeneSelector:
    """Selects optimal RSI gene combinations conditioned on microscope causal bottlenecks."""

    def __init__(
        self,
        gene_bank: GeneBank,
        exploration_c: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.gene_bank = gene_bank
        self.exploration_c = exploration_c
        self._rng = random.Random(seed)

    def _causal_affinity(
        self,
        gene: BaseGene,
        active_bottlenecks: Sequence[str],
        archetype: str,
    ) -> float:
        b_set = set(active_bottlenecks)
        trig_hits = len(b_set.intersection(gene.bottleneck_triggers))
        arch_match = ("any" in gene.archetypes) or (archetype in gene.archetypes)

        if trig_hits == 0 and not arch_match:
            return 0.05
        affinity = 0.35 if arch_match else 0.15
        if trig_hits > 0:
            affinity += min(0.65, 0.45 + 0.20 * (trig_hits - 1))
            if archetype in gene.archetypes and archetype != "any":
                affinity += 0.15
        return min(1.15, affinity)

    def score_ucb(
        self,
        gene: ExperienceGene,
        active_bottlenecks: Sequence[str],
        archetype: str,
        total_pool_trials: Optional[int] = None,
    ) -> float:
        """Compute Causal Bottleneck-Conditioned Bayesian UCB score."""
        if total_pool_trials is None:
            total_pool_trials = sum(max(1, g.trials) for g in self.gene_bank.optimization_genes())
        total_t = max(2, total_pool_trials)

        win_prob = gene.posterior_win_rate
        norm_gain = min(1.0, max(0.0, gene.mean_gain_pct / 50.0))
        # Upgrade of v6.1 route_score with empirical posterior + UCB uncertainty bonus
        posterior_utility = 0.55 * win_prob + 0.45 * norm_gain
        n_eff = max(1.0, gene.alpha + gene.beta - 2.0)
        ucb_bonus = self.exploration_c * math.sqrt(math.log(float(total_t)) / n_eff)
        penalty = 0.12 * gene.hidden_fail_count + 0.06 * gene.compile_fail_count

        affinity = self._causal_affinity(gene, active_bottlenecks, archetype)
        return round(max(0.0, affinity * (posterior_utility + ucb_bonus) - penalty), 4)

    def score_thompson(
        self,
        gene: ExperienceGene,
        active_bottlenecks: Sequence[str],
        archetype: str,
    ) -> float:
        """Sample posterior utility via Beta(alpha, beta) Thompson Sampling."""
        sampled_prob = self._rng.betavariate(max(0.5, gene.alpha), max(0.5, gene.beta))
        norm_gain = min(1.0, max(0.0, gene.mean_gain_pct / 50.0))
        affinity = self._causal_affinity(gene, active_bottlenecks, archetype)
        penalty = 0.12 * gene.hidden_fail_count
        return round(max(0.0, affinity * (0.55 * sampled_prob + 0.45 * norm_gain) - penalty), 4)

    def rank_genes(
        self,
        hw: HardwareSpec,
        active_bottlenecks: Sequence[str],
        archetype: str,
        mode: str = "ucb",
        circuit_breaker: Optional[EarlyStopCircuitBreaker] = None,
    ) -> List[Tuple[float, ExperienceGene]]:
        candidates = self.gene_bank.optimization_genes(hw=hw)
        total_trials = sum(max(1, g.trials) for g in candidates)
        scored: List[Tuple[float, ExperienceGene]] = []

        for g in candidates:
            if circuit_breaker is not None and circuit_breaker.is_pruned(g.family):
                continue
            if mode == "thompson":
                s = self.score_thompson(g, active_bottlenecks, archetype)
            else:
                s = self.score_ucb(g, active_bottlenecks, archetype, total_trials)
            scored.append((s, g))

        scored.sort(key=lambda item: (-item[0], item[1].gene_id))
        return scored

    def select_top_genes(
        self,
        hw: HardwareSpec,
        active_bottlenecks: Sequence[str],
        archetype: str,
        top_k: int = 3,
        mode: str = "ucb",
        circuit_breaker: Optional[EarlyStopCircuitBreaker] = None,
        dead_end_checker: Optional[Callable[[List[str]], bool]] = None,
        diversify_families: bool = True,
    ) -> Tuple[List[Tuple[float, ExperienceGene]], List[GuardGene]]:
        """Select top-K orthogonal ExperienceGenes + all applicable mandatory GuardGenes."""
        ranked = self.rank_genes(
            hw=hw,
            active_bottlenecks=active_bottlenecks,
            archetype=archetype,
            mode=mode,
            circuit_breaker=circuit_breaker,
        )

        selected: List[Tuple[float, ExperienceGene]] = []
        used_families: Set[str] = set()
        for score, gene in ranked:
            if len(selected) >= top_k:
                break
            if diversify_families and gene.family in used_families:
                continue
            trial_combo = [g.gene_id for _, g in selected] + [gene.gene_id]
            if dead_end_checker is not None and dead_end_checker(trial_combo):
                continue
            selected.append((score, gene))
            used_families.add(gene.family)

        # Fallback fill if strict family diversification left fewer than top_k
        if len(selected) < top_k:
            chosen_ids = {g.gene_id for _, g in selected}
            for score, gene in ranked:
                if len(selected) >= top_k:
                    break
                if gene.gene_id in chosen_ids:
                    continue
                trial_combo = [g.gene_id for _, g in selected] + [gene.gene_id]
                if dead_end_checker is not None and dead_end_checker(trial_combo):
                    continue
                selected.append((score, gene))
                chosen_ids.add(gene.gene_id)

        guards = self._select_mandatory_guards(hw, archetype, active_bottlenecks)
        return selected, guards

    def _select_mandatory_guards(
        self,
        hw: HardwareSpec,
        archetype: str,
        active_bottlenecks: Sequence[str],
    ) -> List[GuardGene]:
        out: List[GuardGene] = []
        for g in self.gene_bank.guard_genes(hw=hw):
            if "any" in g.archetypes or archetype in g.archetypes:
                out.append(g)
            elif any(b in g.bottleneck_triggers for b in active_bottlenecks):
                out.append(g)
        return out
