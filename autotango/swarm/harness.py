"""AutoTango v3.0 Declarative SOP & Code-as-Harness Engine.

Operationalizes two core multi-agent engineering disciplines:
  1. Declarative SOP Lanes (`SOP_LANES`): explicit entry gates, exit gates, token budgets,
     and verification hooks for Standard RSI, Hidden P0 Repair, Expert Escalation, and Bundling.
  2. Code-as-Harness Friction Ledger (`FrictionLedger`): any recurring agent/platform friction
     seen `>= 2` times automatically promotes to `promote_to_harness` so recurring pitfalls are
     eliminated by code guardrails rather than repeated prompt prose.
  3. Reusable Bundle Import Verifier (`verify_bundle_imports`): pre-submission AST check over
     multi-operator submission ZIPs guaranteeing zero namespace collisions or missing imports.
"""
from __future__ import annotations

import ast
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, ensure_safe_write_path, sanitize_text

PROMOTION_THRESHOLD = 2

SOP_LANES: Dict[str, Dict[str, Any]] = {
    "standard_rsi": {
        "lane_id": "standard_rsi",
        "owner_role": "fast_worker",
        "priority": 2,
        "entry_gates": ["autotango_worker_hint_le_1200B", "npu_container_preflight"],
        "exit_gates": [
            "autotango_precheck_pass",
            "autotango_fresh_review_zero_critical",
            "npu_20_20_abba_keep_or_drop",
            "autotango_worker_feedback_e5",
        ],
        "escalation_trigger": "verdict == DROP and gap_to_top1 >= 2.0",
    },
    "hidden_repair_p0": {
        "lane_id": "hidden_repair_p0",
        "owner_role": "specialist_expert",
        "priority": 0,
        "entry_gates": ["hidden_fix_brief_present", "exact_failed_case_repro"],
        "exit_gates": [
            "autotango_precheck_pass",
            "autotango_fresh_review_zero_critical",
            "repro_hidden_case_pass_and_20x_dirty_ok",
            "npu_20_20_no_regression",
            "e4_failure_metabolized",
        ],
        "escalation_trigger": "none",
    },
    "expert_escalation_p0": {
        "lane_id": "expert_escalation_p0",
        "owner_role": "specialist_expert",
        "priority": 0,
        "entry_gates": ["structured_handoff_package_present", "specialist_quota_lt_92pct"],
        "exit_gates": [
            "autotango_precheck_pass",
            "autotango_fresh_review_zero_critical",
            "npu_20_20_abba_verified",
            "autotango_worker_feedback_e5",
        ],
        "escalation_trigger": "none",
    },
    "high_gain_p1": {
        "lane_id": "high_gain_p1",
        "owner_role": "specialist_expert",
        "priority": 1,
        "entry_gates": ["specialist_quota_lt_82pct", "top_hard_op_backlog"],
        "exit_gates": [
            "autotango_precheck_pass",
            "autotango_fresh_review_zero_critical",
            "npu_20_20_abba_verified",
            "autotango_worker_feedback_e5",
        ],
        "escalation_trigger": "none",
    },
    "bundle_submission": {
        "lane_id": "bundle_submission",
        "owner_role": "slot_filler",
        "priority": 0,
        "entry_gates": ["verify_bundle_imports_ast_pass", "risk_isolated_single_op_check"],
        "exit_gates": ["remote_submission_accepted", "hidden_watch_registered"],
        "escalation_trigger": "hidden_correctness_failed -> hidden_repair_p0",
    },
}


@dataclass
class FrictionRecord:
    """Tracked operational friction; auto-promotes to a code guardrail at >= 2 occurrences."""

    friction_key: str
    summary: str
    occurrences: int = 1
    status: str = "observed"  # observed | promote_to_harness | codified
    guardrail_proposal: str = ""
    codified_anchor: str = ""
    affected_ops: List[str] = field(default_factory=list)
    last_seen: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "friction_key": sanitize_text(self.friction_key),
            "summary": sanitize_text(self.summary),
            "occurrences": int(self.occurrences),
            "status": self.status,
            "guardrail_proposal": sanitize_text(self.guardrail_proposal),
            "codified_anchor": sanitize_text(self.codified_anchor),
            "affected_ops": [sanitize_text(x) for x in self.affected_ops[:12]],
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrictionRecord":
        return cls(
            friction_key=str(data["friction_key"]),
            summary=str(data.get("summary", "")),
            occurrences=int(data.get("occurrences", 1)),
            status=str(data.get("status", "observed")),
            guardrail_proposal=str(data.get("guardrail_proposal", "")),
            codified_anchor=str(data.get("codified_anchor", "")),
            affected_ops=list(data.get("affected_ops", [])),
            last_seen=str(data.get("last_seen", "")),
        )


def _default_codified_frictions() -> List[FrictionRecord]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return [
        FrictionRecord(
            friction_key="candidate_py_bundle_collision",
            summary="Packing >=2 ops using cann_bench/candidate.py caused ModuleNotFoundError on remote eval.",
            occurrences=4,
            status="codified",
            guardrail_proposal="Auto-namespace candidate.py -> _cand_<snake>.py and run AST verify_bundle_imports.",
            codified_anchor="autotango/swarm/harness.py:verify_bundle_imports",
            affected_ops=["Gather", "GroupedMatmul", "RmsNorm"],
            last_seen=today,
        ),
        FrictionRecord(
            friction_key="ee1017_dynamic_ub_overflow",
            summary="Wide Hidden shapes overflowed 248 KiB UB (ACL 107000 EE1017) despite 20/20 Standard pass.",
            occurrences=3,
            status="codified",
            guardrail_proposal="Enforce per-prim_func cumulative UB <= 248KB error and >200KB+num_stages>=2 warning in precheck.",
            codified_anchor="autotango/cli.py:_audit_candidate_file",
            affected_ops=["SwiGlu"],
            last_seen=today,
        ),
        FrictionRecord(
            friction_key="dirty_buffer_perf_nondeterminism",
            summary="Multi-invocation performance phase failed on stale output/accumulator buffers without host sync.",
            occurrences=3,
            status="codified",
            guardrail_proposal="Flag atomic_add without zero-init in precheck + enforce 20x consecutive dirty-output probe.",
            codified_anchor="autotango/swarm/handoff.py:FreshContextReviewer",
            affected_ops=["SparseFlashAttention", "Conv2D"],
            last_seen=today,
        ),
        FrictionRecord(
            friction_key="unverified_keep_memory_pollution",
            summary="Unverified self-reported KEEP claims risked polluting Tango-KIR and LongTermMemory posteriors.",
            occurrences=2,
            status="codified",
            guardrail_proposal="Gate LTM trajectory & KIR crystallization behind EvalGovernanceGate.verify_feedback_evidence (E5).",
            codified_anchor="autotango/kb/governance.py:EvalGovernanceGate",
            affected_ops=["all"],
            last_seen=today,
        ),
    ]


class FrictionLedger:
    """Persistent Code-as-Harness Friction Ledger (`>=2` repeats -> promote to code guardrail)."""

    def __init__(
        self,
        ledger_path: Path = ASSETS_DIR / "friction_ledger.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.ledger_path = ledger_path
        self.allowed_root = allowed_root
        self.records: Dict[str, FrictionRecord] = {}
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.ledger_path.is_file():
            try:
                raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                items = raw.get("frictions", raw) if isinstance(raw, dict) else raw
                for item in items:
                    if isinstance(item, dict) and item.get("friction_key"):
                        rec = FrictionRecord.from_dict(item)
                        self.records[rec.friction_key] = rec
                if self.records:
                    return
            except Exception:  # noqa: BLE001
                pass
        for rec in _default_codified_frictions():
            self.records[rec.friction_key] = rec
        self.save()

    def save(self) -> None:
        ensure_safe_write_path(self.ledger_path, self.allowed_root)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "3.0.0",
            "promotion_threshold": PROMOTION_THRESHOLD,
            "total_frictions": len(self.records),
            "frictions": [r.to_dict() for r in self.records.values()],
        }
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    def record(
        self,
        friction_key: str,
        summary: str,
        op_name: str = "",
        guardrail_proposal: str = "",
    ) -> FrictionRecord:
        now_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        key = sanitize_text(friction_key).strip()
        if key in self.records:
            rec = self.records[key]
            rec.occurrences += 1
            rec.last_seen = now_day
            if op_name and op_name not in rec.affected_ops:
                rec.affected_ops.append(sanitize_text(op_name))
            if guardrail_proposal and not rec.guardrail_proposal:
                rec.guardrail_proposal = sanitize_text(guardrail_proposal)
            if rec.status == "observed" and rec.occurrences >= PROMOTION_THRESHOLD:
                rec.status = "promote_to_harness"
        else:
            rec = FrictionRecord(
                friction_key=key,
                summary=sanitize_text(summary),
                occurrences=1,
                status="observed",
                guardrail_proposal=sanitize_text(guardrail_proposal),
                affected_ops=[sanitize_text(op_name)] if op_name else [],
                last_seen=now_day,
            )
            self.records[key] = rec
        self.save()
        return rec

    def mark_codified(self, friction_key: str, codified_anchor: str) -> Optional[FrictionRecord]:
        rec = self.records.get(friction_key)
        if rec is None:
            return None
        rec.status = "codified"
        rec.codified_anchor = sanitize_text(codified_anchor)
        self.save()
        return rec

    def pending_promotions(self) -> List[FrictionRecord]:
        return [r for r in self.records.values() if r.status == "promote_to_harness"]

    def summary_counts(self) -> Dict[str, int]:
        counts = {"observed": 0, "promote_to_harness": 0, "codified": 0}
        for r in self.records.values():
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts


def verify_bundle_imports(zip_path: Path) -> Tuple[bool, List[str]]:
    """Pre-submission AST verifier for multi-op `cann_bench/` ZIP bundles.

    Guarantees:
      1. Every `.py` file under `cann_bench/` parses cleanly via `ast.parse`.
      2. Every relative import (`from .mod import ...`) inside `cann_bench/` resolves
         to a file present in the same ZIP archive (preventing `candidate.py` collisions).
    """
    errors: List[str] = []
    if not zip_path.is_file():
        return False, [f"Bundle file does not exist: {zip_path.name}"]

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            py_files = [n for n in names if n.startswith("cann_bench/") and n.endswith(".py")]
            if not py_files:
                return False, ["Bundle contains no cann_bench/*.py modules."]

            for py_name in sorted(py_files):
                try:
                    src = zf.read(py_name).decode("utf-8")
                    tree = ast.parse(src, filename=py_name)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{py_name}: syntax/decode error: {exc}")
                    continue

                pkg_dir = str(Path(py_name).parent)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level >= 1 and node.module:
                        mod_path = node.module.replace(".", "/")
                        cand_py = f"{pkg_dir}/{mod_path}.py"
                        cand_pkg = f"{pkg_dir}/{mod_path}/__init__.py"
                        if cand_py not in names and cand_pkg not in names:
                            errors.append(
                                f"{py_name}:L{node.lineno} unresolved relative import `.{node.module}` "
                                f"(expected {cand_py} in bundle)"
                            )
    except zipfile.BadZipFile as exc:
        return False, [f"Corrupt ZIP archive: {exc}"]

    return len(errors) == 0, errors
