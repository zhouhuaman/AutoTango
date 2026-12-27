"""Five-layer Meta-AOS operator selection and conservative multi-layer credit accounting."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from .contracts import LAYERS, Credit, Layer, Result, TrainingGenome

AttributionMethod = Literal["ablation", "equal", "single"]


@dataclass
class _CreditAccumulator:
    layer: Layer
    operator: str
    level: str
    trials: int = 0
    wins: int = 0
    rejects: int = 0
    reward_sum: float = 0.0
    method: AttributionMethod = "single"

    def to_credit(self) -> Credit:
        return Credit(
            layer=self.layer,
            operator=self.operator,
            level=self.level,
            trials=self.trials,
            wins=self.wins,
            rejects=self.rejects,
            reward_sum=self.reward_sum,
            method=self.method,
        )


@dataclass
class _OperatorArmStat:
    trials: int = 0
    wins: int = 0
    rejects: int = 0
    reward_sum: float = 0.0


def _infer_level_from_scope(scope: str) -> Optional[str]:
    for token in reversed(scope.replace("/", ":").split(":")):
        if token in ("V0", "V1", "V2", "V3"):
            return token
    return None


class LayerMetaAOS:
    """UCB-based Adaptive Operator Selection with exact 5-layer reward conservation."""

    def __init__(self, exploration_c: float = 0.5) -> None:
        if not math.isfinite(exploration_c) or exploration_c < 0.0:
            raise ValueError("exploration_c must be non-negative finite")
        self.exploration_c = float(exploration_c)
        # Keyed by (scope_key, level, layer, operator)
        self._scoped_credits: Dict[Tuple[str, str, Layer, str], _CreditAccumulator] = {}
        # Aggregated per (level, layer, operator) across same-level records for Archive.credits
        self._global_credits: Dict[Tuple[str, Layer, str], _CreditAccumulator] = {}
        # Operator-level UCB arms keyed by (scope, operator) and fallback ("__level__:" + level, operator)
        self._arms: Dict[Tuple[str, str], _OperatorArmStat] = {}
        # Idempotency ledger: (run_id, trial_id, level)
        self._recorded_trials: Set[Tuple[str, str, str]] = set()

    def _arm_for_scope(self, scope: str, operator: str) -> _OperatorArmStat:
        direct = self._arms.get((scope, operator))
        if direct is not None:
            return direct
        # If no records exist under exact `scope`, check unscoped records matching inferred level
        has_any_in_scope = any(s == scope for (s, _) in self._arms.keys())
        if not has_any_in_scope:
            inferred = _infer_level_from_scope(scope)
            if inferred is not None:
                fallback = self._arms.get((f"__unscoped__:{inferred}", operator))
                if fallback is not None:
                    return fallback
            else:
                fallback_v1 = self._arms.get(("__unscoped__:V1", operator))
                if fallback_v1 is not None:
                    return fallback_v1
                fallback_v0 = self._arms.get(("__unscoped__:V0", operator))
                if fallback_v0 is not None:
                    return fallback_v0
        return _OperatorArmStat()

    def choose(self, scope: str, operators: Sequence[str], rng: random.Random) -> str:
        """Choose untried operators first, then maximize mean + c * sqrt(ln(1 + N) / n)."""
        unique_ops: List[str] = list(dict.fromkeys(operators))
        if not unique_ops:
            raise ValueError("operators must be non-empty")

        stats = {op: self._arm_for_scope(scope, op) for op in unique_ops}
        untried = [op for op in unique_ops if stats[op].trials == 0]
        if untried:
            return untried[rng.randrange(len(untried))]

        total_trials = sum(stats[op].trials for op in unique_ops)
        best_score = -math.inf
        best_ops: List[str] = []
        for op in unique_ops:
            arm = stats[op]
            mean_reward = arm.reward_sum / float(arm.trials)
            bonus = self.exploration_c * math.sqrt(math.log(1.0 + total_trials) / float(arm.trials))
            score = mean_reward + bonus
            if score > best_score + 1e-15:
                best_score = score
                best_ops = [op]
            elif abs(score - best_score) <= 1e-15:
                best_ops.append(op)
        if len(best_ops) == 1:
            return best_ops[0]
        return best_ops[rng.randrange(len(best_ops))]

    @staticmethod
    def _attribute_layers(
        touched: Tuple[Layer, ...],
        gain: float,
        ablations: Mapping[str, float],
    ) -> Tuple[AttributionMethod, Dict[Layer, float]]:
        if len(touched) == 1:
            return "single", {touched[0]: gain}

        # Multi-layer change: prefer normalized non-negative single-layer undo marginals
        valid_ablation = True
        weights: Dict[Layer, float] = {}
        for layer in touched:
            if layer not in ablations or ablations[layer] is None:
                valid_ablation = False
                break
            raw_val = float(ablations[layer])
            if not math.isfinite(raw_val):
                valid_ablation = False
                break
            weights[layer] = max(0.0, raw_val)

        total_weight = sum(weights.values()) if valid_ablation else 0.0
        shares: Dict[Layer, float] = {}
        if valid_ablation and total_weight > 0.0:
            method: AttributionMethod = "ablation"
            running = 0.0
            for idx, layer in enumerate(touched):
                if idx == len(touched) - 1:
                    shares[layer] = max(0.0, gain - running) if gain > 0.0 else 0.0
                else:
                    part = gain * (weights[layer] / total_weight) if gain > 0.0 else 0.0
                    shares[layer] = part
                    running += part
            return method, shares

        method = "equal"
        running = 0.0
        count = float(len(touched))
        for idx, layer in enumerate(touched):
            if idx == len(touched) - 1:
                shares[layer] = max(0.0, gain - running) if gain > 0.0 else 0.0
            else:
                part = (gain / count) if gain > 0.0 else 0.0
                shares[layer] = part
                running += part
        return method, shares

    def record(
        self,
        genome: TrainingGenome,
        result: Result,
        gain: float,
        ablations: Mapping[str, float],
        scope: Optional[str] = None,
    ) -> List[Credit]:
        """Record an evaluated trial once, conserving reward_sum across touched layers."""
        if genome.genome_id != result.genome_id or genome.fsir_id != result.fsir_id:
            raise ValueError("genome and result identity mismatch")
        if not math.isfinite(gain):
            raise ValueError("gain must be finite")

        trial_key = (result.run_id, result.trial_id, result.level)
        if trial_key in self._recorded_trials:
            return self.credits(scope=scope)
        self._recorded_trials.add(trial_key)

        touched_unique: List[Layer] = []
        for layer in genome.touched:
            if layer not in LAYERS:
                raise ValueError(f"unknown layer: {layer}")
            if layer not in touched_unique:
                touched_unique.append(layer)
        if not touched_unique:
            return self.credits(scope=scope)

        touched_tuple = tuple(touched_unique)
        is_pass = result.verdict == "pass" and result.level != "V0" and result.metrics is not None
        is_reject = result.verdict != "pass"
        effective_gain = max(0.0, float(gain)) if is_pass else 0.0
        is_win = is_pass and effective_gain > 0.0

        method, shares = self._attribute_layers(touched_tuple, effective_gain, ablations)
        scope_key = scope if scope is not None else f"__unscoped__:{result.level}"

        # Update UCB operator arm once per trial
        arm_keys = [(scope_key, genome.operator)]
        if scope is not None:
            # Keep V0 reject feasibility signal visible to V1 selection in the same workload/framework bucket
            if result.level == "V0" and scope.endswith(":V0"):
                v1_scope = scope[:-3] + ":V1"
                arm_keys.append((v1_scope, genome.operator))
        else:
            if result.level == "V0":
                arm_keys.append(("__unscoped__:V1", genome.operator))

        for a_key in arm_keys:
            arm = self._arms.setdefault(a_key, _OperatorArmStat())
            arm.trials += 1
            if is_win:
                arm.wins += 1
            if is_reject:
                arm.rejects += 1
            arm.reward_sum += effective_gain

        for layer in touched_tuple:
            share = shares[layer]
            s_acc = self._scoped_credits.get((scope_key, result.level, layer, genome.operator))
            if s_acc is None:
                s_acc = _CreditAccumulator(
                    layer=layer,
                    operator=genome.operator,
                    level=result.level,
                    method=method,
                )
                self._scoped_credits[(scope_key, result.level, layer, genome.operator)] = s_acc
            s_acc.trials += 1
            if is_win:
                s_acc.wins += 1
            if is_reject:
                s_acc.rejects += 1
            s_acc.reward_sum += share
            if method == "ablation" or s_acc.trials == 1:
                s_acc.method = method

            g_acc = self._global_credits.get((result.level, layer, genome.operator))
            if g_acc is None:
                g_acc = _CreditAccumulator(
                    layer=layer,
                    operator=genome.operator,
                    level=result.level,
                    method=method,
                )
                self._global_credits[(result.level, layer, genome.operator)] = g_acc
            g_acc.trials += 1
            if is_win:
                g_acc.wins += 1
            if is_reject:
                g_acc.rejects += 1
            g_acc.reward_sum += share
            if method == "ablation" or g_acc.trials == 1:
                g_acc.method = method

        return self.credits(scope=scope)

    def credits(self, level: Optional[str] = None, scope: Optional[str] = None) -> List[Credit]:
        if scope is not None:
            items = [
                acc.to_credit()
                for (s_key, lvl, _, _), acc in self._scoped_credits.items()
                if s_key == scope and (level is None or lvl == level)
            ]
        else:
            items = [
                acc.to_credit()
                for (lvl, _, _), acc in self._global_credits.items()
                if level is None or lvl == level
            ]
        items.sort(key=lambda c: (LAYERS.index(c.layer), c.operator, c.level))
        return items
