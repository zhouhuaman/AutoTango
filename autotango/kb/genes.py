"""Language-Agnostic RSI Gene Ontology & Bayesian Posterior GeneBank."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from autotango import ensure_safe_write_path
from autotango.kb.hardware import HardwareSpec

SUPPORTED_BACKENDS = ("tilelang", "triton", "ascend_npu_ir")


@dataclass
class BackendProjection:
    """Concrete projection of an abstract schedule gene onto a target DSL / IR."""

    backend: str
    primitives: List[str]
    code_snippet: str
    compiler_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "primitives": list(self.primitives),
            "code_snippet": self.code_snippet,
            "compiler_flags": list(self.compiler_flags),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackendProjection":
        return cls(
            backend=str(data["backend"]),
            primitives=list(data.get("primitives", [])),
            code_snippet=str(data.get("code_snippet", "")),
            compiler_flags=list(data.get("compiler_flags", [])),
        )


@dataclass
class BaseGene:
    """Language-agnostic RSI Gene capturing physical hardware constraints & schedule transforms."""

    gene_id: str
    name: str
    kind: str  # "optimization" | "guard"
    family: str
    archetypes: List[str]
    bottleneck_triggers: List[str]
    hw_preconditions: Dict[str, Any]
    abstract_principle: str
    schedule_primitives: List[str]
    falsification_rule: str
    wins: int = 1
    trials: int = 2
    mean_gain_pct: float = 5.0
    alpha: float = 2.0
    beta: float = 1.0
    hidden_fail_count: int = 0
    compile_fail_count: int = 0
    mined_op_hits: List[str] = field(default_factory=list)
    projections: Dict[str, BackendProjection] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            self.alpha = float(max(1, self.wins) + 1)
        if self.beta <= 0:
            losses = max(0, self.trials - self.wins)
            self.beta = float(losses + 1)

    @property
    def posterior_win_rate(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    def is_compatible_with_hw(self, hw: HardwareSpec) -> bool:
        min_ub = self.hw_preconditions.get("min_ub_kb")
        if min_ub is not None and hw.ub_size_kb < int(min_ub):
            return False
        req_cv = self.hw_preconditions.get("requires_cv_async_pipe")
        if req_cv and not hw.supports_cv_async_pipe:
            return False
        min_l2 = self.hw_preconditions.get("min_l2_mb")
        if min_l2 is not None and hw.l2_size_mb < int(min_l2):
            return False
        return True

    def get_projection(self, backend: str) -> BackendProjection:
        key = backend.strip().lower()
        if key not in self.projections:
            raise KeyError(
                f"Gene '{self.gene_id}' missing projection for backend '{backend}'. "
                f"Available: {sorted(self.projections)}"
            )
        return self.projections[key]

    def update_posterior(self, verdict: str, delta_pct: float, op_name: Optional[str] = None) -> None:
        """Bayesian Beta-Bernoulli + running empirical gain update from RSI feedback."""
        v = verdict.strip().upper()
        self.trials += 1
        if op_name and op_name not in self.mined_op_hits and v == "KEEP":
            self.mined_op_hits.append(op_name)

        if v == "KEEP":
            self.wins += 1
            gain_weight = 1.25 if delta_pct >= 5.0 else 1.0
            self.alpha += gain_weight
            effective_gain = max(0.0, float(delta_pct))
            # Exponentially weighted empirical mean gain update
            prev_w = max(1, self.wins - 1)
            self.mean_gain_pct = round(
                (self.mean_gain_pct * prev_w + effective_gain) / float(prev_w + 1),
                3,
            )
        elif v == "DROP":
            self.beta += 1.0
            if delta_pct < 0:
                self.mean_gain_pct = round(max(0.5, self.mean_gain_pct * 0.96), 3)
        elif v == "HIDDEN_FAIL":
            self.hidden_fail_count += 1
            self.beta += 1.6
        elif v == "COMPILE_FAIL":
            self.compile_fail_count += 1
            self.beta += 1.2
        else:
            raise ValueError(f"Unsupported RSI verdict: '{verdict}'")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "gene_id": self.gene_id,
            "name": self.name,
            "kind": self.kind,
            "family": self.family,
            "archetypes": list(self.archetypes),
            "bottleneck_triggers": list(self.bottleneck_triggers),
            "hw_preconditions": dict(self.hw_preconditions),
            "abstract_principle": self.abstract_principle,
            "schedule_primitives": list(self.schedule_primitives),
            "falsification_rule": self.falsification_rule,
            "wins": self.wins,
            "trials": self.trials,
            "mean_gain_pct": round(self.mean_gain_pct, 4),
            "alpha": round(self.alpha, 4),
            "beta": round(self.beta, 4),
            "posterior_win_rate": round(self.posterior_win_rate, 4),
            "hidden_fail_count": self.hidden_fail_count,
            "compile_fail_count": self.compile_fail_count,
            "mined_op_hits": list(self.mined_op_hits),
            "projections": {k: v.to_dict() for k, v in self.projections.items()},
        }
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseGene":
        projs = {
            k: BackendProjection.from_dict(v)
            for k, v in data.get("projections", {}).items()
        }
        kind = str(data.get("kind", "optimization"))
        common_kwargs = dict(
            gene_id=str(data["gene_id"]),
            name=str(data["name"]),
            kind=kind,
            family=str(data.get("family", "general")),
            archetypes=list(data.get("archetypes", ["any"])),
            bottleneck_triggers=list(data.get("bottleneck_triggers", [])),
            hw_preconditions=dict(data.get("hw_preconditions", {})),
            abstract_principle=str(data.get("abstract_principle", "")),
            schedule_primitives=list(data.get("schedule_primitives", [])),
            falsification_rule=str(data.get("falsification_rule", "")),
            wins=int(data.get("wins", 1)),
            trials=int(data.get("trials", 2)),
            mean_gain_pct=float(data.get("mean_gain_pct", 5.0)),
            alpha=float(data.get("alpha", 2.0)),
            beta=float(data.get("beta", 1.0)),
            hidden_fail_count=int(data.get("hidden_fail_count", 0)),
            compile_fail_count=int(data.get("compile_fail_count", 0)),
            mined_op_hits=list(data.get("mined_op_hits", [])),
            projections=projs,
        )
        if kind == "guard":
            return GuardGene(
                **common_kwargs,
                severity=str(data.get("severity", "FATAL_HIDDEN_ZERO")),
                probe_id=str(data.get("probe_id", "")),
            )
        return ExperienceGene(**common_kwargs)


@dataclass
class ExperienceGene(BaseGene):
    """Performance optimization RSI gene transferable across TileLang, Triton, and AscendNPU-IR."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["kind"] = "optimization"
        super().__init__(**kwargs)


@dataclass
class GuardGene(BaseGene):
    """Numerical, boundary, alignment, and dirty-buffer hygiene guard gene preventing hidden 0s."""

    severity: str = "FATAL_HIDDEN_ZERO"
    probe_id: str = ""

    def __init__(
        self,
        severity: str = "FATAL_HIDDEN_ZERO",
        probe_id: str = "",
        **kwargs: Any,
    ) -> None:
        kwargs["kind"] = "guard"
        super().__init__(**kwargs)
        self.severity = severity
        self.probe_id = probe_id

    def to_dict(self) -> Dict[str, Any]:
        payload = super().to_dict()
        payload["severity"] = self.severity
        payload["probe_id"] = self.probe_id
        return payload


class GeneBank:
    """Persistent repository of optimization ExperienceGenes and defensive GuardGenes."""

    def __init__(self, genes: Optional[Iterable[BaseGene]] = None) -> None:
        self._genes: Dict[str, BaseGene] = {}
        if genes is not None:
            for g in genes:
                self.register(g)

    def register(self, gene: BaseGene) -> None:
        self._genes[gene.gene_id] = gene

    def get(self, gene_id: str) -> BaseGene:
        if gene_id not in self._genes:
            raise KeyError(f"Unknown RSI gene_id: '{gene_id}'")
        return self._genes[gene_id]

    def __contains__(self, gene_id: str) -> bool:
        return gene_id in self._genes

    def __len__(self) -> int:
        return len(self._genes)

    def all_genes(self) -> List[BaseGene]:
        return list(self._genes.values())

    def optimization_genes(self, hw: Optional[HardwareSpec] = None) -> List[ExperienceGene]:
        out: List[ExperienceGene] = []
        for g in self._genes.values():
            if g.kind == "optimization" and isinstance(g, ExperienceGene):
                if hw is None or g.is_compatible_with_hw(hw):
                    out.append(g)
        return out

    def guard_genes(self, hw: Optional[HardwareSpec] = None) -> List[GuardGene]:
        out: List[GuardGene] = []
        for g in self._genes.values():
            if g.kind == "guard" and isinstance(g, GuardGene):
                if hw is None or g.is_compatible_with_hw(hw):
                    out.append(g)
        return out

    def save(self, path: Path, allowed_root: Optional[Path] = None) -> Path:
        target = ensure_safe_write_path(path, allowed_root) if allowed_root else ensure_safe_write_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "autotango.gene_bank.v1",
            "total_genes": len(self._genes),
            "optimization_count": len(self.optimization_genes()),
            "guard_count": len(self.guard_genes()),
            "genes": [g.to_dict() for g in self._genes.values()],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path) -> "GeneBank":
        raw = json.loads(path.read_text(encoding="utf-8"))
        genes = [BaseGene.from_dict(item) for item in raw.get("genes", [])]
        return cls(genes)

    @classmethod
    def load_or_seed(cls, path: Path) -> "GeneBank":
        if path.exists():
            return cls.load(path)
        from autotango.kb.seed_genes import build_seed_gene_bank

        return build_seed_gene_bank()
