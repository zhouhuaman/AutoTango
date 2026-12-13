"""Abstract Base Interface for Language-Agnostic Schedule IR Projection."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from autotango.evolution.coevolution import PassChromosome
from autotango.evolution.ir import CanonicalScheduleIR
from autotango.kb.genes import BaseGene
from autotango.kb.hardware import HardwareSpec


@dataclass
class ProjectedArtifact:
    """Concrete target-language artifact projected from a CanonicalScheduleIR."""

    op_name: str
    backend: str
    arch_id: str
    ir_hash: str
    code_skeleton: str
    compile_options: List[str] = field(default_factory=list)
    opt_pass_pipeline: List[str] = field(default_factory=list)
    tuning_space: Dict[str, Any] = field(default_factory=dict)
    purity_constraints: List[str] = field(default_factory=list)
    applied_genes: List[str] = field(default_factory=list)
    applied_guards: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BackendAdapter(ABC):
    """Projects a CanonicalScheduleIR + selected RSI genes into target DSL / IR code."""

    backend_name: str = "abstract"

    @abstractmethod
    def project(
        self,
        ir: CanonicalScheduleIR,
        hw: HardwareSpec,
        genes: Sequence[BaseGene],
        guards: Sequence[BaseGene],
        pass_chromosome: Optional[PassChromosome] = None,
    ) -> ProjectedArtifact:
        """Render target DSL / MLIR skeleton and compiler/autotune configuration."""
