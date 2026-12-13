"""AutoTango: Language-Agnostic Ascend NPU Operator Generation & RSI Foundation.

Evolved from AutoTriton_v6 / v6.1-lite and battle-tested across 60 Ascend 950DT operators.
Core Philosophy:
    DSL is merely a surface projection; hardware physical invariants and canonical
    schedule transformations are the cross-language ontological knowledge.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

__version__ = "1.0.0"

AUTOTANGO_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = AUTOTANGO_ROOT.parent
ASSETS_DIR: Path = AUTOTANGO_ROOT / "assets"

# Compiled regex rules for Zero-Secret / Zero-PII sanitization before persisting or displaying
_IPV4_FULL_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV4_PREFIX_RE = re.compile(r"\b(?:122|193)\.(?:9|112)(?:\.[0-9*]+)+\b")
_NODE_ALIAS_RE = re.compile(r"\b0{4}[45]\b")
_BENCH_TAG_RE = re.compile(r"\b[a-z][a-z0-9_]{1,15}-[A-Z][A-Za-z0-9_]+-(?:w\d+|r\d+)[A-Za-z0-9_-]*\b")
_RUNNER_HOST_RE = re.compile(r"\b(?:runner-950dt-[A-Za-z0-9_-]+|pangu-\d+)\b")
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:cnb|agg|sk|ghp)_[A-Za-z0-9_-]{5,}\b"
    r"|\b(?:sk|glpat)-[A-Za-z0-9_-]{6,}\b"
    r"|\bAIza[A-Za-z0-9_-]{8,}\b"
)
_ABS_UNIX_PATH_RE = re.compile(r"/(?:Users|home|root|private/var|var/folders)/[^\s`'\"<>)\]]+")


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
    out = _BENCH_TAG_RE.sub("<BENCH_SUBMISSION_TAG>", out)
    out = _RUNNER_HOST_RE.sub("<NPU_RUNNER>", out)
    out = _ABS_UNIX_PATH_RE.sub("<LOCAL_PATH>", out)
    return out


__all__ = [
    "__version__",
    "AUTOTANGO_ROOT",
    "REPO_ROOT",
    "ASSETS_DIR",
    "ensure_safe_write_path",
    "to_rel_posix_path",
    "sanitize_text",
]
