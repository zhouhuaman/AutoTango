"""AutoTango v3.0: Unified 3-Layer Ascend NPU Operator RSI & Multi-Agent Swarm Platform.

Unified Architecture (v3.0):
  - Layer 1 (`autotango.kb` / `evolution` / `verification` / `memory` / `worker_bridge`):
    * Language-agnostic `Tango-KIR` (`L0-L4` Maturity Ladder) + 7-slot `LL-XXX` Lessons Ledger
    * Eval Axioms `E2` (multi-dim veto), `E4` (platform failure metabolism), `E5` (anti-pollution)
    * Hierarchical `Tango-EGIR` + `MetaEvolutionAOS` + BiShengIR Schedule x Pass Co-Evolution
    * Dual-Loop Pre-Board / On-Board Verifier + `<=1200B` Worker Bridge
  - Layer 2 (`autotango.swarm`):
    * Declarative `SOP_LANES` + `Code-as-Harness` `FrictionLedger` (`>=2` -> auto-promote)
    * `StructuredHandoffPackage` + stateless `FreshContextReviewer` (Hidden Red-Flag Finding Generator)
    * `QuotaAwareSwarmRouter` (`3x Fast Fleet + 1x Specialist` with `82%/92%` quota guardrails)
  - Layer 3 (`autotango.studio`):
    * Unified `/api/autotango/v3` zero-secret telemetry & standalone/TriBody cockpit bridge.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

__version__ = "3.0.0"

AUTOTANGO_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = AUTOTANGO_ROOT.parent
ASSETS_DIR: Path = AUTOTANGO_ROOT / "assets"

# Compiled regex rules for Zero-Secret / Zero-PII sanitization before persisting or displaying
_IPV4_FULL_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV4_PREFIX_RE = re.compile(r"\b(?:122\.9|193\.112)(?:\.[0-9*]+)+\b")
_NODE_ALIAS_RE = re.compile(r"\b0000[45]\b")
_RUNNER_HOST_RE = re.compile(r"\b(?:runner-950dt-[A-Za-z0-9_-]+|pangu-\d+)\b")
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:cnb|agg|sk|ghp)_[A-Za-z0-9_-]{5,}\b"
    r"|\b(?:sk|glpat)-[A-Za-z0-9_-]{6,}\b"
    r"|\bAIza[A-Za-z0-9_-]{8,}\b"
)
_ABS_UNIX_PATH_RE = re.compile(
    r"/(?:Users|home|root|private/var|var/folders|tmp/ascend-sekd)/[^\s`'\"<>)\]]+"
)


def ensure_safe_write_path(target_path: Path, allowed_root: Path = AUTOTANGO_ROOT) -> Path:
    """Enforce strict isolation: writes outside autotango/ (or explicit test tmpdir) are forbidden."""
    resolved_target = target_path.resolve()
    resolved_root = allowed_root.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise PermissionError(
            "AutoTango Isolation Violation: refusing to write target outside allowed directory."
        ) from exc
    return resolved_target


def to_rel_posix_path(path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Convert any path to a sanitized workspace-relative POSIX path (never exposing local host paths)."""
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
        return rel.as_posix()
    except ValueError:
        return path.name


def sanitize_text(text: str, repo_root: Optional[Path] = None) -> str:
    """Scrub host absolute paths, server IPs/node aliases, and API/platform tokens."""
    if not text:
        return ""
    out = text
    root = repo_root or REPO_ROOT
    root_str = str(root.resolve())
    if root_str in out:
        out = out.replace(root_str + "/", "").replace(root_str, ".")
    out = _SECRET_TOKEN_RE.sub("<REDACTED_TOKEN>", out)
    out = _IPV4_FULL_RE.sub("<NPU_NODE>", out)
    out = _IPV4_PREFIX_RE.sub("<NPU_NODE>", out)
    out = _NODE_ALIAS_RE.sub("<NPU_NODE>", out)
    out = _RUNNER_HOST_RE.sub("<NPU_RUNNER>", out)
    out = _ABS_UNIX_PATH_RE.sub("<LOCAL_PATH>", out)
    return out


TRAINING_VERSION = "4.2.0"

_LAZY_SDK_EXPORTS = {
    "AscendInfraBenchRunner": ("autotango.training.ascend_infra_bench", "AscendInfraBenchRunner"),
    "GPUEcosystemIngestor": ("autotango.kb.gpu_ecosystem_ingestor", "GPUEcosystemIngestor"),
    "TrainingSession": ("autotango.training.session", "TrainingSession"),
    "TrainingStore": ("autotango.training.storage", "TrainingStore"),
    "FSIR": ("autotango.training.contracts", "FSIR"),
    "KnowledgeAtomIR": ("autotango.kb.kir", "KnowledgeAtomIR"),
    "KIRKnowledgeBase": ("autotango.kb.kir", "KIRKnowledgeBase"),
    "CANNbotKnowledgeIngestor": ("autotango.kb.cannbot_ingestor", "CANNbotKnowledgeIngestor"),
    "AscendEcosystemIngestor": ("autotango.kb.ecosystem_ingestor", "AscendEcosystemIngestor"),
    "AscendHistoryIngestor": ("autotango.kb.history_ingestor", "AscendHistoryIngestor"),
    "Ascend950FieldKBIngestor": ("autotango.kb.field_kb_ingestor", "Ascend950FieldKBIngestor"),
    "TangoHGRRetriever": ("autotango.kb.retriever", "TangoHGRRetriever"),
    "RetrievalQuery": ("autotango.kb.retriever", "RetrievalQuery"),
    "WorkerSupervisorBridge": ("autotango.worker_bridge", "WorkerSupervisorBridge"),
    "MAX_WORKER_HINT_BYTES": ("autotango.worker_bridge", "MAX_WORKER_HINT_BYTES"),
    "RSIGenome": ("autotango.evolution.egir", "RSIGenome"),
    "MetaEvolutionAOS": ("autotango.evolution.egir", "MetaEvolutionAOS"),
    "PreBoardCompileVerifier": ("autotango.verification.preboard", "PreBoardCompileVerifier"),
    "PreBoardAccuracyVerifier": ("autotango.verification.preboard", "PreBoardAccuracyVerifier"),
    "AscendAnalyticalCostModel": ("autotango.verification.cost_model", "AscendAnalyticalCostModel"),
    "MsprofReportParser": ("autotango.verification.msprof_parser", "MsprofReportParser"),
    "AutoTangoRSISession": ("autotango.memory.auto_memory", "AutoTangoRSISession"),
    "ShortTermMemory": ("autotango.memory.auto_memory", "ShortTermMemory"),
    "LongTermMemory": ("autotango.memory.auto_memory", "LongTermMemory"),
    "KnowledgeConsolidator": ("autotango.memory.auto_memory", "KnowledgeConsolidator"),
    "LessonsLedger": ("autotango.kb.governance", "LessonsLedger"),
    "LessonCard": ("autotango.kb.governance", "LessonCard"),
    "EvalGovernanceGate": ("autotango.kb.governance", "EvalGovernanceGate"),
    "FrictionLedger": ("autotango.swarm.harness", "FrictionLedger"),
    "FreshContextReviewer": ("autotango.swarm.handoff", "FreshContextReviewer"),
    "StructuredHandoffPackage": ("autotango.swarm.handoff", "StructuredHandoffPackage"),
    "QuotaAwareSwarmRouter": ("autotango.swarm.router", "QuotaAwareSwarmRouter"),
    "build_unified_v3_snapshot": ("autotango.studio.server", "build_unified_v3_snapshot"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SDK_EXPORTS:
        mod_name, attr_name = _LAZY_SDK_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'autotango' has no attribute '{name}'")


__all__ = [
    "GPUEcosystemIngestor", "AscendInfraBenchRunner",
    "TRAINING_VERSION", "TrainingSession", "TrainingStore", "FSIR",
    "__version__",
    "AUTOTANGO_ROOT",
    "REPO_ROOT",
    "ASSETS_DIR",
    "ensure_safe_write_path",
    "to_rel_posix_path",
    "sanitize_text",
    "KnowledgeAtomIR",
    "KIRKnowledgeBase",
    "CANNbotKnowledgeIngestor",
    "AscendEcosystemIngestor",
    "AscendHistoryIngestor",
    "Ascend950FieldKBIngestor",
    "TangoHGRRetriever",
    "RetrievalQuery",
    "WorkerSupervisorBridge",
    "MAX_WORKER_HINT_BYTES",
    "RSIGenome",
    "MetaEvolutionAOS",
    "PreBoardCompileVerifier",
    "PreBoardAccuracyVerifier",
    "AscendAnalyticalCostModel",
    "MsprofReportParser",
    "AutoTangoRSISession",
    "ShortTermMemory",
    "LongTermMemory",
    "KnowledgeConsolidator",
    "LessonsLedger",
    "LessonCard",
    "EvalGovernanceGate",
    "FrictionLedger",
    "FreshContextReviewer",
    "StructuredHandoffPackage",
    "QuotaAwareSwarmRouter",
    "build_unified_v3_snapshot",
]
