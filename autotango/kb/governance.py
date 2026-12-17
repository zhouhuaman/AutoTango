"""AutoTango v3.0 Knowledge Governance & Eval Philosophy Engine.

Absorbs industrial multi-agent engineering best practices into Ascend NPU RSI:
  1. Five-Level Knowledge Maturity Ladder (`L0 Episode` -> `L1 Pattern` -> `L2 Draft`
     -> `L3 Validated` -> `L4 Standard`) with static/dynamic metadata separation.
  2. Seven-Slot Failure-Oriented Lessons Ledger (`LL-XXX`) with strict admission gates
     (executable guard + verifiable source anchor + real-failure-backed first principle).
  3. Eval Governance Axioms (`E2` asymmetric multi-dimensional accounting, `E4` probe
     metabolism from real platform failures, `E5` anti-pollution gate blocking unverified
     self-reported claims from contaminating Long-Term Memory or Tango-KIR).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, ensure_safe_write_path, sanitize_text

MATURITY_LEVELS: Tuple[str, ...] = (
    "L0_EPISODE",
    "L1_PATTERN",
    "L2_DRAFT",
    "L3_VALIDATED",
    "L4_STANDARD",
)

MATURITY_WEIGHTS: Dict[str, float] = {
    "L0_EPISODE": 0.60,
    "L1_PATTERN": 0.78,
    "L2_DRAFT": 0.90,
    "L3_VALIDATED": 1.05,
    "L4_STANDARD": 1.18,
}


def evaluate_atom_maturity(
    *,
    trials: int,
    wins: int,
    distinct_ops: int = 1,
    verified_npu: bool = True,
    source_family: str = "",
) -> str:
    """Compute canonical L0-L4 maturity level from dynamic posterior statistics."""
    win_rate = (wins / trials) if trials > 0 else 0.0
    # Curated canonical ecosystem / KKB / skill baselines start at L2_DRAFT minimum
    curated = source_family in (
        "autotriton_v6_kkb",
        "cannbot_skill",
        "cannbot_knowledge",
        "deepinfer_tilelang",
        "tilelang_950_native",
        "deepseek_tilekernels",
        "deepgemm_flashmla_deepep",
        "cann_samples_950_stories",
        "cann_ops_transformer_nn_math_cv",
        "cannbot_dsl",
        "pypto_catlass",
        "triton_flaggems_vllm_mindspeed_atb",
    )
    if verified_npu and trials >= 12 and win_rate >= 0.90 and distinct_ops >= 3:
        return "L4_STANDARD"
    if verified_npu and trials >= 6 and win_rate >= 0.80 and distinct_ops >= 2:
        return "L3_VALIDATED"
    if (trials >= 3 and win_rate >= 0.60) or curated:
        return "L2_DRAFT"
    if trials >= 2:
        return "L1_PATTERN"
    return "L0_EPISODE"


@dataclass
class LessonCard:
    """Seven-slot failure-oriented lesson card (`LL-XXX`), strictly sanitized."""

    lesson_id: str
    title: str
    status: str  # draft | validated | archived
    updated_at: str
    pitfall: str
    root_cause: str
    trigger_condition: str
    fix: str
    executable_guard: str
    source_anchor: str
    first_principle: str = ""
    archetypes: List[str] = field(default_factory=lambda: ["all"])
    related_kir_ids: List[str] = field(default_factory=list)

    def validate(self) -> Tuple[bool, List[str]]:
        """Admission gate: no vague 'be careful' lessons without executable guard & anchor."""
        errs: List[str] = []
        if not re.match(r"^LL-\d{3,}$", self.lesson_id):
            errs.append(f"Invalid lesson_id format: {self.lesson_id}")
        if self.status not in ("draft", "validated", "archived"):
            errs.append(f"Invalid status: {self.status}")
        for fname in ("pitfall", "root_cause", "trigger_condition", "fix", "executable_guard", "source_anchor"):
            val = str(getattr(self, fname, "") or "").strip()
            if len(val) < 6:
                errs.append(f"Slot `{fname}` missing or too short (<6 chars).")
        vague = ("注意", "小心", "be careful", "remember to")
        guard_low = self.executable_guard.lower()
        if any(v in guard_low for v in vague) and not any(
            k in guard_low for k in ("precheck", "gate", "assert", "clamp", "test", "probe", "verify", "check", "guard", "ast")
        ):
            errs.append("`executable_guard` must name a concrete executable check/gate/probe, not prose advice.")
        return len(errs) == 0, errs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "title": sanitize_text(self.title),
            "status": self.status,
            "updated_at": self.updated_at,
            "pitfall": sanitize_text(self.pitfall),
            "root_cause": sanitize_text(self.root_cause),
            "trigger_condition": sanitize_text(self.trigger_condition),
            "fix": sanitize_text(self.fix),
            "executable_guard": sanitize_text(self.executable_guard),
            "source_anchor": sanitize_text(self.source_anchor),
            "first_principle": sanitize_text(self.first_principle),
            "archetypes": list(self.archetypes),
            "related_kir_ids": list(self.related_kir_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LessonCard":
        return cls(
            lesson_id=str(data["lesson_id"]),
            title=str(data["title"]),
            status=str(data.get("status", "validated")),
            updated_at=str(data.get("updated_at", "")),
            pitfall=str(data["pitfall"]),
            root_cause=str(data["root_cause"]),
            trigger_condition=str(data["trigger_condition"]),
            fix=str(data["fix"]),
            executable_guard=str(data["executable_guard"]),
            source_anchor=str(data["source_anchor"]),
            first_principle=str(data.get("first_principle", "")),
            archetypes=list(data.get("archetypes", ["all"])),
            related_kir_ids=list(data.get("related_kir_ids", [])),
        )


def default_ascend_lessons() -> List[LessonCard]:
    """Battle-tested Ascend 950DT production lessons (100% sanitized)."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return [
        LessonCard(
            lesson_id="LL-001",
            title="EE1017 Dynamic UB Overflow (>248 KiB on Wide Hidden Shapes)",
            status="validated",
            updated_at=today,
            pitfall="Kernel passed all 20 Standard shapes but crashed on wide Hidden shape with ACL error 107000 (EE1017, dyn_ubuf_bytes=264192 > 248 KiB).",
            root_cause="Tile size scaled with dynamic hidden dimension without clamping cumulative multi-buffered UB allocation below the 248 KiB hardware ceiling.",
            trigger_condition="Elementwise/norm/activation kernels using dynamic UB tiles or num_stages>=2 on wide Hidden rows.",
            fix="Clamp tile width for every dtype/stage combination so peak dynamic UB <= 236 KiB with hard upper-bound guard.",
            executable_guard="autotango precheck --file cumulative prim_func UB <= 248KB error + wide-shape Hidden stress probe.",
            source_anchor="autotango/cli.py:_audit_candidate_file",
            first_principle="Hardware SRAM ceilings are hard runtime invariants; capacity must be bounded analytically across the full input domain, not just benchmark sample shapes.",
            archetypes=["elementwise", "norm_quant", "reduction", "all"],
            related_kir_ids=["KIR-GENE-AP01_UB_248KB_OVERFLOW_GUARD"],
        ),
        LessonCard(
            lesson_id="LL-002",
            title="Performance-Phase Multi-Invocation Dirty-Buffer Non-Determinism",
            status="validated",
            updated_at=today,
            pitfall="Kernel passed single-shot correctness (20/20 or 80/80) but failed accuracy re-check on back-to-back performance invocation 7 or 8.",
            root_cause="Missing in-kernel output/accumulator zero-initialization or missing MTE2/VEC/MTE3 sync barrier across pipelined iterations caused stale UB/HBM reads.",
            trigger_condition="Pipelined Cube/Vector conv/attention kernels or atomic_add kernels run repeatedly without host sync or output clearing.",
            fix="Zero-initialize accumulators and partial output regions inside the kernel, pair pipeline sync flags, and verify 20x consecutive dirty-output invocations.",
            executable_guard="autotango precheck atomic_add zero-init check + Stage-2 20x back-to-back dirty-output determinism probe.",
            source_anchor="autotango/verification/preboard.py:PreBoardAccuracyVerifier",
            first_principle="Correctness under clean single execution is strictly weaker than determinism under dirty repeated execution.",
            archetypes=["matmul_conv", "attention", "routing_scatter", "all"],
            related_kir_ids=["KIR-GENE-AP03_DIRTY_OUTPUT_ZERO_INIT_GUARD"],
        ),
        LessonCard(
            lesson_id="LL-003",
            title="Low-Precision FP16/BF16 Cancellation & Small-Value MARE Collapse",
            status="validated",
            updated_at=today,
            pitfall="AttentionResidual / KimiDeltaAttention passed large-value tests but failed Hidden cases with catastrophic cancellation or small-value MARE > threshold.",
            root_cause="Softmax/residual weighted sums or recurrent state updates accumulated in fp16/bf16 or used approximate exp/rcp before final cast.",
            trigger_condition="Any fp16/bf16 softmax, residual sum, norm, or chunked recurrence state update with mixed-sign or 1e-4 magnitude inputs.",
            fix="Enforce strict FP32 accumulation and exact FP32 exp/normalization throughout intermediate stages; cast to fp16/bf16 only on final store.",
            executable_guard="autotango precheck low-precision fp32 accumulation check + synthetic cancellation & 1e-4 small-value stress probe.",
            source_anchor="autotango/verification/preboard.py:PreBoardAccuracyVerifier",
            first_principle="Associative floating-point cancellation amplifies rounding error inversely with residual magnitude; accumulate in >=FP32.",
            archetypes=["attention", "norm_quant", "reduction"],
            related_kir_ids=["KIR-GENE-AP02_BF16_FP16_CANCELLATION_FP32_ACCUM"],
        ),
        LessonCard(
            lesson_id="LL-004",
            title="Multi-Op Bundle Module Collision (`candidate.py` Import Failure)",
            status="validated",
            updated_at=today,
            pitfall="Multi-operator submission bundles failed at compile/import stage with ModuleNotFoundError when packing ops backed by `cann_bench/candidate.py`.",
            root_cause="Bundler assumed every operator lived in `cann_bench/<snake>.py` and overwrote colliding `candidate.py` files.",
            trigger_condition="Packing >=1 operator whose package exports from `.candidate` into a multi-op bundle.",
            fix="Auto-namespace `candidate.py` -> `_cand_<snake>.py`, rewrite relative imports, and run mandatory pre-upload AST import verification.",
            executable_guard="Bundle AST `_verify_bundle_imports()` gate prior to every submission upload.",
            source_anchor="autotango/swarm/harness.py:verify_bundle_imports",
            first_principle="Packaging composition must preserve module namespace isolation and be verified syntactically before remote dispatch.",
            archetypes=["all"],
        ),
        LessonCard(
            lesson_id="LL-005",
            title="Scalar `(bfloat16_t)(float)` Cast Pitfall in BiSheng/TileLang",
            status="validated",
            updated_at=today,
            pitfall="Kernel emitted scalar `(bfloat16_t)(float)` cast causing compilation or precision defects on Ascend950DT.",
            root_cause="Direct C-style scalar bf16 conversion bypasses vector conversion intrinsics.",
            trigger_condition="TileLang/AscendC codegen emitting explicit scalar bf16 casts.",
            fix="Use vectorized `T.cast` / `T.SimdVF` vector conversion instead of scalar casts.",
            executable_guard="autotango precheck --file regex error gate on `bfloat16_t)(float`.",
            source_anchor="autotango/cli.py:_audit_candidate_file",
            first_principle="Vector ISA type conversions must remain in SIMD vector pipes to avoid scalarization faults.",
            archetypes=["all"],
        ),
        LessonCard(
            lesson_id="LL-006",
            title="T.SimdVF Without Explicit `T.simd.alloc_var` Stack Overflow",
            status="validated",
            updated_at=today,
            pitfall="Vectorized TileLang kernel spilled registers onto thread stack inside `T.SimdVF`, risking stack overflow or severe slowdown.",
            root_cause="Temporary vector registers declared implicitly instead of via `T.simd.alloc_var`.",
            trigger_condition="Any TileLang 0.1.15 kernel using `with T.SimdVF():` blocks.",
            fix="Declare all vector temporaries explicitly with `T.simd.alloc_var` and keep live vector registers bounded.",
            executable_guard="autotango precheck --file `T.SimdVF` + `alloc_var` static warning gate.",
            source_anchor="autotango/cli.py:_audit_candidate_file",
            first_principle="Explicit vector register binding prevents compiler spill into slow thread-local stack memory.",
            archetypes=["elementwise", "norm_quant", "reduction", "routing_scatter"],
        ),
        LessonCard(
            lesson_id="LL-007",
            title="Hardcoded Standard-Shape Dispatch Overfitting Hidden Spectrum",
            status="validated",
            updated_at=today,
            pitfall="Operator gained on 20 Standard shapes but regressed sharply on 80 Hidden shapes (`Std - Hid > 15pt`).",
            root_cause="Fast-path dispatch matched exact `(B, M, N)` tuples from Standard cases instead of generalized hardware-regime thresholds.",
            trigger_condition="Adding `>=4` exact `shape == (...)` branches in Python dispatch wrappers.",
            fix="Replace exact shape equality with general volume/alignment/tile-fit inequalities (`total_elems <= tile`, `grid = min(64, blocks)`).",
            executable_guard="autotango precheck --file `exact shape == (...) >= 4` warning gate + Stage-1 12-shape synthetic Hidden sweep.",
            source_anchor="autotango/cli.py:_audit_candidate_file",
            first_principle="Eval Axiom E3: an optimizer left unconstrained will overfit the visible test slice unless dispatch predicates generalize across regimes.",
            archetypes=["all"],
        ),
        LessonCard(
            lesson_id="LL-008",
            title="Eval Axiom E5: Unverified Self-Assessment Polluting Long-Term Memory",
            status="validated",
            updated_at=today,
            pitfall="Theoretical or unmeasured optimization claims polluted knowledge posteriors without actual NPU speedup evidence.",
            root_cause="Feedback ingestion accepted `KEEP` verdicts without verifying concrete benchmark measurement markers.",
            trigger_condition="Worker writes `KEEP` summary lacking `20/20` / measured score / A/B delta evidence.",
            fix="Enforce E5 independent evidence gate in `worker-feedback`: only NPU-verified receipts may crystallize new `KIR-RSI-*` atoms or advance maturity past `L0`.",
            executable_guard="autotango.kb.governance.EvalGovernanceGate.verify_feedback_evidence() hard gate.",
            source_anchor="autotango/kb/governance.py:EvalGovernanceGate",
            first_principle="Eval Axiom E5: unverified self-assessments must never enter factual memory as ground truth.",
            archetypes=["all"],
        ),
    ]


class LessonsLedger:
    """Persistent store for 7-slot `LL-XXX` failure lessons."""

    def __init__(
        self,
        ledger_path: Path = ASSETS_DIR / "lessons_learned.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.ledger_path = ledger_path
        self.allowed_root = allowed_root
        self.lessons: List[LessonCard] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.ledger_path.is_file():
            try:
                raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                items = raw.get("lessons", raw) if isinstance(raw, dict) else raw
                self.lessons = [LessonCard.from_dict(x) for x in items if isinstance(x, dict)]
                if self.lessons:
                    return
            except Exception:  # noqa: BLE001
                pass
        self.lessons = default_ascend_lessons()
        self.save()

    def save(self) -> None:
        ensure_safe_write_path(self.ledger_path, self.allowed_root)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "3.0.0",
            "total_lessons": len(self.lessons),
            "lessons": [l.to_dict() for l in self.lessons],
        }
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    def add_or_update(self, card: LessonCard) -> Tuple[bool, List[str]]:
        ok, errs = card.validate()
        if not ok:
            return False, errs
        for idx, existing in enumerate(self.lessons):
            if existing.lesson_id == card.lesson_id:
                self.lessons[idx] = card
                self.save()
                return True, []
        self.lessons.append(card)
        self.save()
        return True, []

    def next_id(self) -> str:
        nums = []
        for l in self.lessons:
            m = re.match(r"^LL-(\d+)$", l.lesson_id)
            if m:
                nums.append(int(m.group(1)))
        nxt = (max(nums) + 1) if nums else 1
        return f"LL-{nxt:03d}"

    def query_for_archetype(self, archetype: str, limit: int = 3) -> List[LessonCard]:
        matched = [
            l for l in self.lessons
            if l.status == "validated" and (archetype in l.archetypes or "all" in l.archetypes)
        ]
        # Prefer archetype-specific lessons first, then global lessons
        matched.sort(key=lambda x: (0 if archetype in x.archetypes else 1, x.lesson_id))
        return matched[:limit]


class EvalGovernanceGate:
    """Operationalizes Clowder-AI Eval Axioms E2 (multi-dim), E4 (metabolism), E5 (anti-pollution)."""

    @staticmethod
    def evaluate_e2_multidim(
        *,
        std_passed: int,
        std_total: int,
        ab_delta_pts: float,
        determinism_20x_ok: bool,
        peak_ub_kb: float,
        ub_limit_kb: float = 248.0,
        hidden_probe_ok: bool = True,
    ) -> Dict[str, Any]:
        """E2: Asymmetric non-commensurable evaluation vector (no single scalar hides a critical breach)."""
        vetoes: List[str] = []
        if std_total <= 0 or std_passed < std_total:
            vetoes.append(f"std_accuracy_breach:{std_passed}/{std_total}")
        if not determinism_20x_ok:
            vetoes.append("determinism_20x_breach")
        if peak_ub_kb > ub_limit_kb:
            vetoes.append(f"ub_capacity_breach:{peak_ub_kb:.1f}KB>{ub_limit_kb:.0f}KB")
        if not hidden_probe_ok:
            vetoes.append("hidden_probe_breach")
        return {
            "admitted": len(vetoes) == 0 and ab_delta_pts >= 0.0,
            "vetoes": vetoes,
            "dimensions": {
                "std_pass_ratio": round(std_passed / max(1, std_total), 4),
                "ab_delta_pts": round(ab_delta_pts, 4),
                "determinism_20x_ok": determinism_20x_ok,
                "ub_headroom_kb": round(ub_limit_kb - peak_ub_kb, 1),
                "hidden_probe_ok": hidden_probe_ok,
            },
        }

    @staticmethod
    def verify_feedback_evidence(verdict: str, result_text: str) -> Tuple[bool, str]:
        """E5: Block unverified self-assessments from crystallizing into Long-Term Memory or KIR."""
        if verdict != "KEEP":
            return True, "non_keep_anti_pattern_allowed"
        txt = result_text or ""
        has_pass = bool(re.search(r"\b20/20\b|\b80/80\b|PASS|score_valid\s*=\s*True", txt, re.I))
        has_metric = bool(re.search(r"AB\s*Δ|AB_DELTA|\d{2,3}\.\d{2,4}|us\b|ms\b", txt, re.I))
        if has_pass and has_metric:
            return True, "npu_evidence_verified"
        return False, "e5_unverified_claim: missing concrete 20/20 pass & measured metric markers"

    @staticmethod
    def metabolize_platform_failure(
        *,
        op_name: str,
        case_id: str,
        error_msg: str,
        archetype: str,
        ledger: Optional[LessonsLedger] = None,
    ) -> Dict[str, Any]:
        """E4: Metabolize a real platform Hidden failure into an executable probe & lesson entry."""
        err_low = (error_msg or "").lower()
        if "ee1017" in err_low or "dyn_ubuf_bytes" in err_low or "shared memory exceeds" in err_low:
            category = "ub_overflow_ee1017"
            probe_spec = "wide_hidden_ub_clamp_probe(cols=[4096,8192,16384], dtypes=['fp32','fp16','bf16'])"
            guard = "autotango precheck UB <= 248KB gate + wide Hidden tile clamp test"
        elif "非确定性" in error_msg or "measured invocation" in err_low:
            category = "nondeterminism_dirty_buffer"
            probe_spec = "dirty_output_20x_consecutive_no_sync_probe(repeat=20, prefill=NaN/random)"
            guard = "Stage-2 20x consecutive dirty-output determinism assertion"
        elif "相消" in error_msg or "小值域" in error_msg or "mare" in err_low:
            category = "lowp_cancellation_or_small_val"
            probe_spec = "cancellation_and_small_value_probe(scale=1e-4, mixed_sign=True, dtypes=['fp16','bf16'])"
            guard = "autotango precheck FP32 accumulation check + small-value MARE < threshold probe"
        else:
            category = "general_hidden_edge_case"
            probe_spec = f"hidden_edge_regression_probe(case={sanitize_text(case_id)})"
            guard = "Stage-2 Hidden regression probe suite"

        lesson_id = None
        if ledger is not None:
            # Avoid duplicating existing validated lessons of same category unless new op
            dup = next((l for l in ledger.lessons if category in l.title.lower() or op_name.lower() in l.pitfall.lower()), None)
            if dup is None:
                lid = ledger.next_id()
                card = LessonCard(
                    lesson_id=lid,
                    title=f"{op_name} Hidden Regression ({category})",
                    status="validated",
                    updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    pitfall=f"{op_name} failed Hidden case {case_id}: {error_msg[:140]}",
                    root_cause=f"Detected via E4 metabolism ({category}) on {archetype} operator.",
                    trigger_condition=f"Hidden evaluation case {case_id} on {op_name}.",
                    fix=f"Apply {guard} and verify against {probe_spec}.",
                    executable_guard=guard,
                    source_anchor=f"ops/{op_name}/HIDDEN_FIX_BRIEF.md",
                    first_principle="Eval Axiom E4: every real platform failure must metabolize into an automated pre-submission regression probe.",
                    archetypes=[archetype],
                )
                ok, _ = ledger.add_or_update(card)
                if ok:
                    lesson_id = lid

        return {
            "op_name": op_name,
            "case_id": sanitize_text(case_id),
            "category": category,
            "synthesized_probe": probe_spec,
            "executable_guard": guard,
            "metabolized_lesson_id": lesson_id,
        }
