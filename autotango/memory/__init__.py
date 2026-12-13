"""Pillar 4: Three-Tier + Autonomous Self-Consolidating RSI Memory Architecture."""
from __future__ import annotations

from autotango.memory.auto_memory import (
    AutoTangoRSISession,
    KnowledgeConsolidator,
    LearnedAntiPattern,
    LongTermMemory,
    ProvenTrajectory,
    SessionTabooSet,
    ShortTermMemory,
    TrialTrace,
    build_naive_baseline_genome,
)
from autotango.memory.episodic import (
    EpisodeRecord,
    EpisodicLedger,
    GenealogyDAG,
)
from autotango.memory.semantic import (
    RSIAssetMiner,
    SemanticDistiller,
)
from autotango.memory.working import (
    MAX_BRIEF_BYTES,
    WorkingMemoryBriefBuilder,
)

__all__ = [
    "EpisodeRecord",
    "EpisodicLedger",
    "GenealogyDAG",
    "RSIAssetMiner",
    "SemanticDistiller",
    "MAX_BRIEF_BYTES",
    "WorkingMemoryBriefBuilder",
    "TrialTrace",
    "SessionTabooSet",
    "ShortTermMemory",
    "ProvenTrajectory",
    "LearnedAntiPattern",
    "LongTermMemory",
    "KnowledgeConsolidator",
    "AutoTangoRSISession",
    "build_naive_baseline_genome",
]
