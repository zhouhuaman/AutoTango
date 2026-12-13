"""AutoTango v2.0: Language-Agnostic Ascend NPU Operator Generation & Autonomous RSI Foundation.

Core Architecture (v2.0):
  - Pillar 1 (`autotango.kb`): HardwareSpec + 20 RSI Seed Genes + Formal 5-Tuple `Tango-KIR`
    (`KnowledgeAtomIR`) + `CANNbotKnowledgeIngestor` + 3 Backend Adapters (`TileLang`, `Triton`, `AscendNPU-IR`).
  - Pillar 2 (`autotango.evolution`): Hierarchical `Tango-EGIR` (`RSIGenome`) + Structure-Aware
    Mutations + Second-Order `MetaEvolutionAOS` + BiShengIR Schedule x Pass Co-Evolution.
  - Pillar 3 (`autotango.verification`): Dual-Loop Feedback — Pre-Board Static Compile/Capacity,
    IEEE Low-Precision & 20x Dirty-Buffer S3 Simulator, Calibrated `AscendAnalyticalCostModel`,
    and On-Board Raw `MsprofReportParser` (8-CSV `msprof op` & 47-col `kernel_details.csv`).
  - Pillar 4 (`autotango.memory`): `AutoTangoRSISession` uniting `ShortTermMemory` (`<=4KB` prompt
    + `SessionTabooSet`), `LongTermMemory`, and autonomous `KnowledgeConsolidator` (`KIR-RSI-*`).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

__version__ = "2.1.0"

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


_LAZY_SDK_EXPORTS = {
    "KnowledgeAtomIR": ("autotango.kb.kir", "KnowledgeAtomIR"),
    "KIRKnowledgeBase": ("autotango.kb.kir", "KIRKnowledgeBase"),
    "CANNbotKnowledgeIngestor": ("autotango.kb.cannbot_ingestor", "CANNbotKnowledgeIngestor"),
    "AscendEcosystemIngestor": ("autotango.kb.ecosystem_ingestor", "AscendEcosystemIngestor"),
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
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SDK_EXPORTS:
        mod_name, attr_name = _LAZY_SDK_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'autotango' has no attribute '{name}'")


__all__ = [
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
]
