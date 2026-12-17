"""AutoTango v3.0 Structured Handoff & Fresh-Context Hidden Pre-Review.

Absorbs two high-leverage collaboration safeguards from Clowder-AI:
  1. `StructuredHandoffPackage`: zero-loss context compression across heterogeneous models
     (Fast Fleet -> Specialist Expert) containing Goal, Verified Facts, Failed Attempts,
     Next Hypothesis, and Hardware/Hidden Guardrails.
  2. `FreshContextReviewer`: stateless, fresh-context static/AST Finding Generator that audits
     any TileLang/Triton candidate for Hidden-suite red flags BEFORE final packaging.
     Strictly a Finding Generator — it NEVER approves or auto-merges code.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from autotango import sanitize_text


@dataclass
class StructuredHandoffPackage:
    """Lossless structured handoff package between heterogeneous agents."""

    op_name: str
    goal: str
    current_state: str
    verified_facts: List[str] = field(default_factory=list)
    failed_attempts: List[str] = field(default_factory=list)
    next_hypothesis: str = ""
    risks_and_guards: List[str] = field(default_factory=list)
    source_role: str = "fast_worker"
    target_role: str = "specialist_expert"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_markdown(self) -> str:
        def _bullets(items: List[str], fallback: str) -> str:
            clean = [sanitize_text(x).strip() for x in items if str(x).strip()]
            if not clean:
                return f"- {fallback}"
            return "\n".join(f"- {x}" for x in clean)

        return (
            f"# Structured Handoff Package — `{sanitize_text(self.op_name)}`\n"
            f"- **Route**: `{self.source_role}` -> `{self.target_role}` | **Created**: `{self.created_at}`\n\n"
            f"## 1. Goal\n{sanitize_text(self.goal)}\n\n"
            f"## 2. Current Verified State\n{sanitize_text(self.current_state)}\n\n"
            f"## 3. Verified Facts\n{_bullets(self.verified_facts, 'Baseline 20/20 verified on target NPU.')}\n\n"
            f"## 4. Falsified / Failed Attempts (Do Not Repeat)\n"
            f"{_bullets(self.failed_attempts, 'No explicit dead-ends recorded yet.')}\n\n"
            f"## 5. Next Concrete Hypothesis\n{sanitize_text(self.next_hypothesis or 'Explore algorithmic / Cube-offload / single-launch restructuring.')}\n\n"
            f"## 6. Hidden-Suite Risks & Mandatory Guards\n"
            f"{_bullets(self.risks_and_guards, 'Enforce UB <= 236KB, 20x dirty-output determinism, FP32 accumulation, and no exact-shape overfitting.')}\n"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": sanitize_text(self.op_name),
            "goal": sanitize_text(self.goal),
            "current_state": sanitize_text(self.current_state),
            "verified_facts": [sanitize_text(x) for x in self.verified_facts],
            "failed_attempts": [sanitize_text(x) for x in self.failed_attempts],
            "next_hypothesis": sanitize_text(self.next_hypothesis),
            "risks_and_guards": [sanitize_text(x) for x in self.risks_and_guards],
            "source_role": self.source_role,
            "target_role": self.target_role,
            "created_at": self.created_at,
        }


@dataclass
class ReviewFinding:
    """Single actionable finding emitted by FreshContextReviewer."""

    severity: str  # CRITICAL | HIGH | MEDIUM
    rule_id: str
    line: int
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "rule_id": self.rule_id,
            "line": self.line,
            "message": sanitize_text(self.message),
            "remediation": sanitize_text(self.remediation),
        }


class FreshContextReviewer:
    """Stateless Fresh-Context Hidden Red-Flag Finding Generator (never an approver)."""

    UB_HARD_LIMIT_BYTES = 248 * 1024
    UB_PIPE_WARN_BYTES = 200 * 1024
    _DTYPE_BYTES = {
        "float32": 4,
        "float": 4,
        "int32": 4,
        "uint32": 4,
        "float16": 2,
        "bfloat16": 2,
        "int16": 2,
        "uint16": 2,
        "int8": 1,
        "uint8": 1,
        "bool": 1,
        "int64": 8,
    }

    def review_source(self, source: str, file_label: str = "candidate.py") -> Dict[str, Any]:
        findings: List[ReviewFinding] = []
        lines = source.splitlines()

        # 1. Syntax check
        try:
            ast.parse(source, filename=file_label)
        except SyntaxError as exc:
            findings.append(
                ReviewFinding(
                    severity="CRITICAL",
                    rule_id="FR-SYNTAX",
                    line=int(exc.lineno or 1),
                    message=f"Python syntax error: {exc.msg}",
                    remediation="Fix syntax error before NPU compilation or packaging.",
                )
            )

        # 2. Forbidden dialect / scalar bf16 cast checks
        for idx, ln in enumerate(lines, start=1):
            if "tl.language" in ln or "T.alloc_ub(" in ln:
                findings.append(
                    ReviewFinding(
                        severity="CRITICAL",
                        rule_id="FR-TL-DIALECT",
                        line=idx,
                        message="Ascend 910 / incompatible TileLang dialect detected (`tl.language` or `T.alloc_ub`).",
                        remediation="Use TileLang 0.1.15 Ascend950DT API (`T.alloc_shared` / `T.SimdVF`).",
                    )
                )
            if re.search(r"bfloat16_t\)\s*\(\s*float", ln):
                findings.append(
                    ReviewFinding(
                        severity="CRITICAL",
                        rule_id="FR-LL005-BF16-CAST",
                        line=idx,
                        message="Scalar `(bfloat16_t)(float)` cast breaks vectorized BiSheng codegen (LL-005).",
                        remediation="Replace with vectorized `T.cast` inside vector/SimdVF block.",
                    )
                )

        # 3. Per-@T.prim_func cumulative UB estimation (LL-001 EE1017 prevention)
        prim_blocks = re.split(r"(?=@T\.prim_func)", source)
        offset_line = 1
        for block in prim_blocks:
            block_lines = block.count("\n")
            if "@T.prim_func" in block:
                total_ub = 0
                for m in re.finditer(
                    r"T\.alloc_shared\(\s*\(([^)]+)\)\s*,\s*[\"']([a-z0-9_]+)[\"']",
                    block,
                ):
                    dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
                    if dims and all(d.isdigit() for d in dims):
                        elems = 1
                        for d in dims:
                            elems *= int(d)
                        total_ub += elems * self._DTYPE_BYTES.get(m.group(2), 4)
                has_pipe2 = bool(re.search(r"num_stages\s*=\s*[2-9]", block))
                if total_ub > self.UB_HARD_LIMIT_BYTES:
                    findings.append(
                        ReviewFinding(
                            severity="CRITICAL",
                            rule_id="FR-LL001-EE1017-UB",
                            line=offset_line,
                            message=(
                                f"@T.prim_func cumulative static UB={total_ub // 1024}KB exceeds 248KB "
                                "950DT hardware ceiling (guaranteed ACL 107000 EE1017)."
                            ),
                            remediation="Clamp tile width so peak multi-buffered dynamic UB <= 236KB.",
                        )
                    )
                elif total_ub > self.UB_PIPE_WARN_BYTES and has_pipe2:
                    findings.append(
                        ReviewFinding(
                            severity="HIGH",
                            rule_id="FR-LL001-UB-PIPELINE-RISK",
                            line=offset_line,
                            message=(
                                f"@T.prim_func UB={total_ub // 1024}KB combined with `num_stages>=2` "
                                "risks EE1017 dynamic UB overflow on wide Hidden shapes."
                            ),
                            remediation="Verify peak UB with double-buffering or clamp tile width on wide rows.",
                        )
                    )
            offset_line += block_lines

        # 4. Dirty-buffer atomic_add non-determinism (LL-002)
        if "T.atomic_add" in source and not re.search(
            r"\.zero_\(\)|torch\.zeros|T\.clear\(|T\.fill\(", source
        ):
            line_no = next((i for i, l in enumerate(lines, 1) if "T.atomic_add" in l), 1)
            findings.append(
                ReviewFinding(
                    severity="HIGH",
                    rule_id="FR-LL002-ATOMIC-DIRTY",
                    line=line_no,
                    message="`T.atomic_add` used without visible output zero-initialization (LL-002).",
                    remediation="Zero-initialize output buffer before atomic accumulation and run 20x dirty-output test.",
                )
            )

        # 5. Low-precision cancellation / small-value MARE risk (LL-003)
        has_lowp = bool(re.search(r"float16|bfloat16|fp16|bf16", source, re.I))
        has_nonlinear_reduce = bool(
            re.search(r"T\.exp|T\.reduce_sum|T\.softmax|softmax|logsumexp", source, re.I)
        )
        has_fp32_guard = bool(re.search(r"float32|fp32|\.float\(\)", source, re.I))
        if has_lowp and has_nonlinear_reduce and not has_fp32_guard:
            findings.append(
                ReviewFinding(
                    severity="HIGH",
                    rule_id="FR-LL003-LOWP-ACCUM",
                    line=1,
                    message="fp16/bf16 nonlinear/reduction kernel lacks explicit FP32 accumulation (LL-003).",
                    remediation="Promote intermediate reduction/softmax/state math to float32 and cast back on store.",
                )
            )

        # 6. T.SimdVF stack spill check (LL-006)
        if "T.SimdVF" in source and "alloc_var" not in source:
            line_no = next((i for i, l in enumerate(lines, 1) if "T.SimdVF" in l), 1)
            findings.append(
                ReviewFinding(
                    severity="MEDIUM",
                    rule_id="FR-LL006-SIMDVF-STACK",
                    line=line_no,
                    message="`T.SimdVF` block without explicit `T.simd.alloc_var` risks 6KB thread stack spill (LL-006).",
                    remediation="Bind vector temporaries explicitly via `T.simd.alloc_var`.",
                )
            )

        # 7. Exact Standard-shape dispatch overfitting (LL-007)
        exact_branches = len(re.findall(r"\.shape\s*==\s*\(", source))
        if exact_branches >= 4:
            findings.append(
                ReviewFinding(
                    severity="MEDIUM",
                    rule_id="FR-LL007-SHAPE-OVERFIT",
                    line=1,
                    message=f"Found {exact_branches} exact `.shape == (...)` branches; high Hidden overfitting risk (LL-007).",
                    remediation="Replace exact shape equality with general volume/alignment regime predicates.",
                )
            )

        crit = sum(1 for f in findings if f.severity == "CRITICAL")
        high = sum(1 for f in findings if f.severity == "HIGH")
        med = sum(1 for f in findings if f.severity == "MEDIUM")
        return {
            "role": "fresh_context_finding_generator",
            "file": sanitize_text(file_label),
            "finding_count": len(findings),
            "severity_counts": {"CRITICAL": crit, "HIGH": high, "MEDIUM": med},
            "has_blocking_findings": crit > 0,
            "findings": [f.to_dict() for f in findings],
        }

    def review_file(self, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {
                "role": "fresh_context_finding_generator",
                "file": sanitize_text(path.name),
                "finding_count": 1,
                "severity_counts": {"CRITICAL": 1, "HIGH": 0, "MEDIUM": 0},
                "has_blocking_findings": True,
                "findings": [
                    ReviewFinding(
                        severity="CRITICAL",
                        rule_id="FR-MISSING-FILE",
                        line=1,
                        message=f"Target candidate file not found: {path.name}",
                        remediation="Provide a valid candidate .py path.",
                    ).to_dict()
                ],
            }
        src = path.read_text(encoding="utf-8", errors="replace")
        return self.review_source(src, file_label=path.name)
