"""Pillar 1: Language-Agnostic Enhanced Knowledge Base (Hardware + RSI Genes + Tango-KIR + Adapters)."""
from __future__ import annotations

from autotango.kb.cannbot_ingestor import CANNbotKnowledgeIngestor
from autotango.kb.ecosystem_ingestor import AscendEcosystemIngestor
from autotango.kb.history_ingestor import AscendHistoryIngestor
from autotango.kb.field_kb_ingestor import Ascend950FieldKBIngestor
from autotango.kb.genes import (
    BackendProjection,
    BaseGene,
    ExperienceGene,
    GeneBank,
    GuardGene,
)
from autotango.kb.hardware import (
    ASCEND_910B2,
    ASCEND_950DT,
    HARDWARE_REGISTRY,
    HardwareSpec,
    get_hardware_spec,
)
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
    gene_to_kir_atom,
    kir_atom_to_gene,
)
from autotango.kb.retriever import (
    RetrievalBundle,
    RetrievalQuery,
    RetrievedAtom,
    TangoHGRRetriever,
    benchmark_hgr_vs_legacy_ucb,
)

__all__ = [
    "ASCEND_910B2",
    "ASCEND_950DT",
    "HARDWARE_REGISTRY",
    "HardwareSpec",
    "get_hardware_spec",
    "BackendProjection",
    "BaseGene",
    "ExperienceGene",
    "GuardGene",
    "GeneBank",
    "SemanticSignature",
    "BottleneckTrigger",
    "AtomPosterior",
    "KnowledgeAtomIR",
    "KIRKnowledgeBase",
    "gene_to_kir_atom",
    "kir_atom_to_gene",
    "CANNbotKnowledgeIngestor",
    "AscendEcosystemIngestor",
    "AscendHistoryIngestor",
    "Ascend950FieldKBIngestor",
]
