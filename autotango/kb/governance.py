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
        "ascend_history_fa",
        "ascend_950dt_field_kb",
        "ascend_infra_top",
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
        LessonCard(
            lesson_id="LL-009",
            title="FFTS Cross-Core Sync Counter/Flag-ID Overflow Hang",
            status="validated",
            updated_at=today,
            pitfall="Mixed cube/vector attention kernel with long sync loops intermittently hung or stalled silently once sync events exceeded the flag counter limit.",
            root_cause="ffts_cross_core_sync/wait_flag_dev flag_id slots are limited to [0,15) and the per-flag counter saturates at 15 outstanding events; unbounded loop-index flag ids or un-paced notify loops wrap/hang.",
            trigger_condition="Manual cross-core sync in long KV loops with flag_id derived from loop counters or more than 15 in-flight notify events.",
            fix="Bound flag_id with modulo 16 (or parity ping-pong pairs) and gate producers at 15 outstanding events (++sync_cnt >= 15 -> wait_flag_dev then sync_cnt -= 15), draining remaining flags at task end; prefer compiler graph sync solver where possible.",
            executable_guard="precheck AST gate: flag_id computation contains % 16 / parity and sync loop has a >= 15 drain gate; long-loop (>16 sync period) stress probe.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Hardware event counters are finite saturating resources; any unbounded producer must be flow-controlled by a bounded window with an end-of-task drain.",
            archetypes=["attention", "softmax", "all"],
            related_kir_ids=["KIR-HIST-SYNC-01-FFTS_FLAG_COUNTER_GUARD", "KIR-HIST-NPUIR-02-GRAPH_SYNC_SOLVER_DEBUG"],
        ),
        LessonCard(
            lesson_id="LL-010",
            title="FP16 Softmax RowSum/Approximate Exp Precision Collapse",
            status="validated",
            updated_at=today,
            pitfall="exp_m8_v2 fp16 gained ~1.45-1.52x throughput with accuracy 1.00 only when row-sum stayed fp32; exp_fast fp16 had maxDiff 0.00463 and accuracy 0.69/0.998; fp16 row-sum with fp16 exp was near-optimal even with higher-precision exp.",
            root_cause="Long reduction rows accumulated in fp16 lose significant bits and approximate exp error compounds before normalization; the bottleneck under fp16 rowsum is the accumulation, not exp precision.",
            trigger_condition="Softmax/attention kernels using fp16 exp output or fp16 row-sum over BLOCK_N >= 128.",
            fix="Keep row-sum and online m/l accumulators fp32; compute l_ij = tl.sum(p_fp32, 1) before casting p to fp16/fp8; reject exp_fast fp16 unless tolerance accepts maxDiff >= 4.6e-3.",
            executable_guard="precheck fp32 accumulation gate on softmax reduce + accuracy test asserting max|diff| on fp32 row-sum reference for long rows.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Reduction precision dominates approximation error; never trade accumulator width before measuring the accumulator itself.",
            archetypes=["attention", "softmax", "reduction"],
            related_kir_ids=["KIR-HIST-EXP-02-EXP_M8_V2_FP16_GUARD", "KIR-HIST-EXP-03-EXP_DTYPE_ROWSUM_MATCHING", "KIR-HIST-FP8-02-P_FP8_PV_FP32_ROWSUM"],
        ),
        LessonCard(
            lesson_id="LL-011",
            title="Mask Fill -Inf / Non-Finite Producing NaN in Attention Softmax",
            status="validated",
            updated_at=today,
            pitfall="Attention rows containing fully masked or out-of-range blocks produced NaN after exp/matmul when masking used raw -inf or out-of-range tile loads.",
            root_cause="exp(-inf) combined with running max/rescale or low-precision cast yields NaN through subtract (inf - inf) and dot; masked tile pointers reading beyond bounds inject Inf/NaN.",
            trigger_condition="Causal, sliding-window, or GQA-variable-seqlen attention with fully masked rows/blocks or block-pointer loops crossing the diagonal.",
            fix="Use finite additive mask fill -1e4 with tl.where/propagate_nan=ALL before softmax, clip masked blocks via loop bounds, and keep max/sum computations in fp32.",
            executable_guard="precheck mask constant != -inf gate + synthetic fully-masked-row probe asserting no NaN/Inf in output and lse.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="NaN is absorbing under IEEE arithmetic; masked/empty reductions must be represented by finite identities so every later operation stays finite.",
            archetypes=["attention", "softmax"],
            related_kir_ids=["KIR-HIST-SYNC-04-NUMERIC_GUARD_ATTN", "KIR-HIST-FP8-12-ATTN_MASK_BLOCK"],
        ),
        LessonCard(
            lesson_id="LL-012",
            title="Full-Row Softmax UB Overflow Above ~9K KV Tokens",
            status="validated",
            updated_at=today,
            pitfall="Short-sequence attention path that keeps the entire KV row in UB (no online-softmax accumulator) silently degrades or overflows when KV length exceeds ~9K tokens; ping-pong is disabled above 9*1024 and the AIV head step drops from 4 to 2.",
            root_cause="Full-row score + probability buffers (fp32/fp16 pair plus stats/masks) plus ping-pong copies exceed 192KB UB; the row length bound is kv_seqlen_max_with_pingpong = 9*1024.",
            trigger_condition="Attention kernel selecting a single-pass full-row softmax without online rescaling for seq_len > ~9K or with multiple ping-pong buffers.",
            fix="Gate single-pass full-row softmax on row byte budget <= 192KB (with ping-pong), else switch to online tiled softmax or the multi-core slice-and-merge path; keep buffer layout 256B/NZ aligned.",
            executable_guard="precheck UB byte-budget computation gate (rows*dtype bytes*2 <= 192KB) + stress probe at seq_len 9K/10K boundary.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="On-chip SRAM capacity bounds the maximum row evaluated in one pass; regime switches must be driven by explicit byte budgets.",
            archetypes=["attention", "softmax"],
            related_kir_ids=["KIR-HIST-SHORT-05-FINE_GRAIN_CV_SYNC", "KIR-HIST-LONG-02-EXACT_SEGMENTED_SOFTMAX_MERGE"],
        ),
        LessonCard(
            lesson_id="LL-013",
            title="Vector->Cube Offload Without UB->L0 Staging Path and Cost Gate",
            status="validated",
            updated_at=today,
            pitfall="Moving reductions or scalar muls to cube via ones/diagonal matrices regressed ~0.5-0.9x for small cols/tiles and failed when assuming a direct UB->L0 transfer.",
            root_cause="There is no UB->L0A/L0B path on Ascend (exchange goes through L1 or L2); cube offload only wins when cols >= 128 and rows >= 64 (measured ~2.8-3.5x) because staging + cube setup dominate small shapes.",
            trigger_condition="Cube offload of vector reductions/scaling with cols < 128, tiny tiles, or code attempting ub-to-l0 copies.",
            fix="Gate cube offload on cols >= 128 and rows >= 64 with cost model (vector ~128 fp16/cycle vs cube 16x16 matmul/cycle), stage via L1/GM/L2 workspace, and keep constructed ones/diagonal matrices resident across loop iterations.",
            executable_guard="precheck cube-offload cost gate (cols >= 128 && rows >= 64) + layout verifier rejecting UB->L0 copy paths.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Transform profitability is bounded by data-movement topology and staging cost, not by op-count reduction alone.",
            archetypes=["attention", "softmax", "reduction"],
            related_kir_ids=["KIR-HIST-V2C-04-COST_MODEL_THRESHOLDS", "KIR-HIST-V2C-05-UB_TO_L0_NOT_DIRECT", "KIR-HIST-V2C-01-REDUCTION_TO_GEMV_ONES"],
        ),
        LessonCard(
            lesson_id="LL-014",
            title="FP8 Backward dS Quant-Scale Saturation / Ratio Swap Silent Error",
            status="validated",
            updated_at=today,
            pitfall="FP8 attention backward dQ/dK accuracy collapsed silently when dS*ds_scale saturated FP8 range or dequant ratios (d_scale_k/ds_scale, d_scale_q/ds_scale) were swapped or omitted.",
            root_cause="Scalar-quantized dS is cast to fp8 (range 448 e4m3fn / 57344 e5m2); too-large ds_scale or wrong ratio reintroduces missing scaling in dQ/dK with no NaN.",
            trigger_condition="FP8 backward using scalar ds_scale (default ~3.5) with large dP-delta magnitudes or mismatched dequant scale tensors.",
            fix="Choose ds_scale to keep |ds*ds_scale| within dtype range, apply dq *= d_scale_k_scalar/ds_scale_scalar and dk *= d_scale_q_scalar/ds_scale_scalar, and validate both dtypes with golden/reference tolerance atol=rtol=1e-2.",
            executable_guard="test gate comparing dq/dk/dv against fag_fp8_reference with torch.testing.assert_close(atol=1e-2, rtol=1e-2) for both e4m3fn and e5m2.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Low-bit quantized backward gradients must preserve unit consistency through every dequant-quant boundary; verify both range saturation and scale ratios by golden comparison.",
            archetypes=["attention", "softmax"],
            related_kir_ids=["KIR-HIST-FP8-05-BWD_DS_QUANT_SCALE", "KIR-HIST-FP8-14-FP8_RANGE_GUARD", "KIR-HIST-FP8-09-GOLDEN_TOLERANCE"],
        ),
        LessonCard(
            lesson_id="LL-015",
            title="L0C Cannot Scalar-Multiply In Place; Buffering Needs Space-For-Time Budget",
            status="validated",
            updated_at=today,
            pitfall="Backward/attention kernels attempted per-block L0C rescale or multi-buffered L0C accumulators (dk/dv) and got fixp traffic blowup or compiler reversion to single-buffer.",
            root_cause="L0C has no in-place scalar multiply path and accumulators cannot be duplicated as multi-buffers (no-l0c); per-block fixp writes dominate unless outputs are accumulated in L0C across segments and rescaled via diagonal matmul or vector pass.",
            trigger_condition="Cube accumulator updates in a loop with per-block fixpipe writes, or launch flags enabling l0c multibuffer on accumulating outputs.",
            fix="Accumulate dV/dK/O in L0C across the inner loop with a single segment-end write, use L2 space-for-time N-block buffering (optimal N=32 -> 16x fewer fixp writes) with delayed cross-core sync M <= N, and keep limit_auto_multi_buffer_of_local_buffer='no-l0c' for backward.",
            executable_guard="precheck detects L0C rescale ops inside loops / l0c multi-buffer flags on accumulators + msprof cube/fixp ratio verification.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Space-for-time buffering trades L2 capacity for reduced result-pipe writes; choose the depth where fixp traffic and sync cost are minimized under SRAM capacity.",
            archetypes=["attention", "matmul_conv"],
            related_kir_ids=["KIR-HIST-BWD-01-SPACE_FOR_TIME_NBLOCK", "KIR-HIST-TSA-06-ONCHIP_L0C_ACCUM_UPDATE", "KIR-HIST-FP8-04-LAUNCH_HINT_MULTIBUFFER"],
        ),
        LessonCard(
            lesson_id="LL-016",
            title="Attention Shape/Stride Divisibility Contract Violations",
            status="validated",
            updated_at=today,
            pitfall="FP8/Triton attention kernels produced OOB tiles or reshape errors on non-divisible shapes when host did not enforce N_CTX % BLOCK == 0, HEAD_DIM % 16 == 0, HEAD_DIM in {16..256}, or equal strides.",
            root_cause="Block-pointer loops, per-block scale reshape (S//PER_BLOCK_SIZE), and fp32-to-fp8 tile casts assume tile-divisible dimensions and identical q/k/v/o/do strides.",
            trigger_condition="Attention launches with seq_len/head_dim not divisible by block sizes, mismatched tensor strides, or non-contiguous dO.",
            fix="Add explicit host asserts (N_CTX % PRE_BLOCK == 0, N_CTX % BM/BN == 0, HEAD_DIM % 16 == 0, HEAD_DIM in {16,32,64,128,256}, contiguous dO, matching strides) or implement tail masking; skip or reject non-divisible test cases explicitly.",
            executable_guard="precheck attention divisibility assert gate + test harness skip/reject for non-divisible shapes.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Kernel launch preconditions belong in host guards; block-tiling code must never silently read outside the true tensor bounds.",
            archetypes=["attention", "softmax"],
            related_kir_ids=["KIR-HIST-SYNC-05-ATTN_ALIGNMENT_CONTRACT", "KIR-HIST-FP8-11-SCALE_BLOCK_PTR_SHAPE"],
        ),
        LessonCard(
            lesson_id="LL-017",
            title="AscendNPU-IR Multibuffer PlanMemory Silent Fallback / L1 OOB Across Two Matmuls",
            status="validated",
            updated_at=today,
            pitfall="Raising multibuffer depth or chaining two dots (QK then PV) under auto multibuffer silently disabled multibuffer on PlanMemory overflow or hit L1 OOB because tiling fell back to a single tile shape across matmuls.",
            root_cause="bishengir auto-multibuffer retries by disabling buffer levels when PlanMemory overflows (unless --enable-tuning-mode), and mixed-kernel tiling for a second dot needs an explicit tile_mix_cube_num hint when the compiler cannot infer it.",
            trigger_condition="MIX/two-dot attention kernels with deep multi-buffer, ub/l0c slot increases, or chained tl.dot without tiling hints.",
            fix="Use multibuffer_mode per-level slots from measured SRAM budgets, keep workspace multibuffer depth for CV overlap, attach compile_hint(pv, 'hivm.tile_mix_cube_num', 2) on the second dot, and dump generated IR to confirm multibuffer slots and tile attrs.",
            executable_guard="compiler tuning-mode/IR check gate: --enable-tuning-mode for overflow probes + IR assertion that hivm.loop_multi_buffer and tile_mix_cube_num marks survived.",
            source_anchor="autotango/kb/history_ingestor.py:AscendHistoryIngestor",
            first_principle="Compiler auto-tuning passes may trade away concurrency silently on capacity overflow; always verify the generated schedule against intended resource levels.",
            archetypes=["attention", "matmul_conv", "softmax"],
            related_kir_ids=["KIR-HIST-NPUIR-01-MULTIBUFFER_MODE_DEFAULTS", "KIR-HIST-NPUIR-03-COMPILE_HINTS_AND_EXTENSION_OPS"],
        ),
        LessonCard(
            lesson_id="LL-018",
            title="TileLang AutoSchedule CrossCoreWaitFlag('PIPE_MTE2') Deadlock (ACL 507034) & 64-Core Stall",
            status="validated",
            updated_at=today,
            pitfall="Decoupled multi-core scan kernels using T.ascend_cross_core_wait_flag(0, 'PIPE_MTE2', flag) hit 100% deterministic ACL 507034 hang, and 64-core multi-barrier loops suffered 1.87s-35.3s stalls.",
            root_cause="set_flag('PIPE_MTE3') writes kPipeMTE3 while wait_flag('PIPE_MTE2') writes kPipeMTE2 (disjoint masks), allowing AutoSchedule to reorder inter_wait before ub2gm + inter_arrive; runtime flag_id also deadlocks hardware sync.",
            trigger_condition="TileLang kernels using T.ascend_cross_core_set_flag/wait_flag with PIPE_MTE2, runtime flag_id, or NCORES > 32 across repeated barriers.",
            fix="Always wait on 'PIPE_S' (kPipeScalar), use alternating compile-time constant flag_id pairs (e.g. 8/9), cap barrier-heavy decoupled scans to NCORES <= 32, and coalesce sync reads into one 64B-stride T.copy.",
            executable_guard="precheck AST gate rejecting ascend_cross_core_wait_flag with PIPE_MTE2 or non-constant flag_id + 32-core multi-barrier stress probe.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Cross-core synchronization primitives must share a scheduling dependency pipe with the scalar issuer and use compile-time constant event slots.",
            archetypes=["reduction", "stencil_vm", "attention", "all"],
            related_kir_ids=["KIR-FKB-COMP-01-CROSS_CORE_WAIT_PIPE_S_AND_NCORES32"],
        ),
        LessonCard(
            lesson_id="LL-019",
            title="S.mem_bar('VST_VLD') Does Not Synchronize PIPE_V -> PIPE_S (ACL 507035 Stale Read)",
            status="validated",
            updated_at=today,
            pitfall="Reading a SIMD-written UB index array from scalar PIPE_S after S.mem_bar('VST_VLD') inside the same T.SimdVF() read stale garbage and triggered ACL 507035 UB OOB crashes.",
            root_cause="S.mem_bar('VST_VLD') only orders vector store -> vector load within PIPE_V and inserts no PIPE_V -> PIPE_S barrier.",
            trigger_condition="TileLang kernels writing UB via S.vsts inside T.SimdVF() and immediately reading the same UB address from scalar control/indexing code.",
            fix="Close the `with T.SimdVF():` block and emit explicit `T.ascend_pipe_barrier('PIPE_ALL')` before any PIPE_S scalar read of SIMD-written UB.",
            executable_guard="precheck static check flagging scalar UB reads after S.vsts within the same SimdVF block + indirect-index bounds test.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Intra-pipe memory barriers never substitute for inter-pipe handoff barriers between vector and scalar execution units.",
            archetypes=["stencil_vm", "sort_select", "routing_scatter", "reduction"],
            related_kir_ids=["KIR-FKB-COMP-02-MEM_BAR_VST_VLD_PIPE_S_ISOLATION"],
        ),
        LessonCard(
            lesson_id="LL-020",
            title="S.vcvt(..., part=0/1) Even/Odd Lane Semantics & m32 Mask Silently Zeroing All 64 Odd Lanes",
            status="validated",
            updated_at=today,
            pitfall="Passing m32 to S.vcvt(v16, T.float32, mask, part=1) silently zeroed all 64 odd lanes, and pairing part=0/1 NORM_B16 stores with contiguous [0..63|64..127] vectors scrambled output into [0,64,1,65,...].",
            root_cause="S.vcvt part=0 extracts even lanes [0,2,...,126] and part=1 extracts odd lanes [1,3,...,127] using a 16-bit mask (m16); part=0/1 is NOT low-half/high-half.",
            trigger_condition="Any 128-lane fp16/bf16 TileLang SimdVF kernel calling S.vcvt with part=1 or NORM_B16 store.",
            fix="Always pass m16 = S.pset(16, 'PAT_ALL') to part=1, pair NORM_B16 part=0/1 stores strictly with even/odd NORM loads, and use S.vintlv + PK_B32 when converting contiguous [0..63|64..127] accumulators.",
            executable_guard="precheck regex gate flagging S.vcvt(..., m32, part=1) + unit test comparing odd/even ramp input against golden reference.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Vector unpack/pack lane permutations must form an exact algebraic inverse across load, compute, and store.",
            archetypes=["elementwise", "norm_quant", "stencil_vm", "reduction"],
            related_kir_ids=["KIR-FKB-SIMD-01-ZERO_VINTLV_NORM_B16_PAIR", "KIR-FKB-COMP-05-SIMDVF_FUSION_WAR_AND_VCVT_PART1_GUARDS"],
        ),
        LessonCard(
            lesson_id="LL-021",
            title="Pooled Workspace Reuse NaN Contamination & Conditional Cached-LUT Uninitialized Garbage",
            status="validated",
            updated_at=today,
            pitfall="Kernels passed 20/20 clean correctness but failed performance invocation 7 (32,768 NaNs) or Hidden case 72 (7e36 garbage) due to unzeroed over-read planes in pooled _WS or skipped LUT init on degenerate K=1.",
            root_cause="Freshly allocated zeroed buffers mask uninitialized slice reads until dirty reuse, and caching torch.empty LUTs when a degenerate call skips init poisons later calls.",
            trigger_condition="Operators maintaining global _WS/_WS_POOL buffers or cached device LUT/metadata tables.",
            fix="Run a mandatory NaN-Poison Gate (fill every pooled _WS tensor with float('nan') and assert nan==0, max_diff==0.0) and initialize every cached LUT unconditionally before storing in cache.",
            executable_guard="NaN-Poison Gate harness (fill _WS with NaN + assert torch.isfinite) + degenerate-first (K=1 then K>1) multi-case probe.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Reusable device memory must be invariant under arbitrary prior bit patterns including signaling NaNs.",
            archetypes=["matmul_conv", "attention", "routing_scatter", "all"],
            related_kir_ids=["KIR-FKB-VER-01-NAN_POISON_WORKSPACE_AND_UNCOND_LUT"],
        ),
        LessonCard(
            lesson_id="LL-022",
            title="TVM TIR `cur != cur` Static Fold-to-False NaN Bug & LetStmt 10x Compile Blowup",
            status="validated",
            updated_at=today,
            pitfall="Scalar NaN checks written as `if cur != cur:` silently folded to False in TIR, while chained T.if_then_else/T.min/T.max caused 302s cold compilation in TVM analyzer passes.",
            root_cause="TVM algebraic simplifier folds floating-point self-inequality to constant False, and IRVisitorWithAnalyzer expands LetStmt bindings exponentially across chained expressions.",
            trigger_condition="TileLang @T.prim_func kernels checking NaN via `x != x` or chaining >=4 T.if_then_else/min/max expressions.",
            fix="Detect FP32 NaN via raw IEEE-754 bits `(T.reinterpret('uint32', cur) & 0x7FFFFFFF) > 0x7F800000`, and materialize chain-head scalars via `T.alloc_var('int32')` (cuts cold compile 10.2x).",
            executable_guard="precheck AST gate flagging `var != var` in @T.prim_func + cold-compile wall-clock budget check (<60s/specialization).",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Compiler algebraic passes assume finite arithmetic and inline pure expressions aggressively; bit-level predicates and explicit var boundaries preserve semantics and compile complexity.",
            archetypes=["all"],
            related_kir_ids=["KIR-FKB-COMP-04-LETSTMT_AST_BLOWUP_ALLOC_VAR_10X", "KIR-FKB-COMP-05-SIMDVF_FUSION_WAR_AND_VCVT_PART1_GUARDS"],
        ),
        LessonCard(
            lesson_id="LL-023",
            title="T.Pipelined(num_stages>=2) Silent Single-Buffer Downgrade from Pre-Loop Writes or Shared UB",
            status="validated",
            updated_at=today,
            pitfall="Pipelined TileLang kernels silently dropped to stages=1 (0.74x-0.80x slowdown) when a pipelined UB buffer was written before the loop or shared across multi-mode runtime branches.",
            root_cause="AutoSchedule rejects multi-buffering for any UB buffer touched outside the single T.Pipelined loop or shared across disjoint runtime pipeline branches.",
            trigger_condition="TileLang kernels with T.Pipelined(num_stages>=2) reusing the same UB for pre-loop metadata/copy or sharing y_ub across multiple if/else modes.",
            fix="Allocate a tiny separate temporary UB for pre-loop loads, split multi-mode kernels into clean single-mode functions, and guard T.Pipelined with `if iters > 1 else T.serial`.",
            executable_guard="compile-log check asserting zero `did not enable multi-buffering for buffer` warnings + single-mode A/B timing check.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Hardware buffer versioning requires a clean single-loop lifetime without aliasing from pre-loop or cross-branch writes.",
            archetypes=["attention", "elementwise", "reduction", "routing_scatter"],
            related_kir_ids=["KIR-FKB-COMP-03-PIPELINED_PRELOOP_WRITE_AND_SHARED_UB"],
        ),
        LessonCard(
            lesson_id="LL-024",
            title="Mixing Implicit L1-GEMM & Explicit L0-GEMM Causes L0B Race + T.dual_copy 3D-Slice Corruption",
            status="validated",
            updated_at=today,
            pitfall="CV-Mix attention kernels mixing T.gemm(q_l1, k_l1) with T.gemm(p_l0a, v_l0b) produced MERE=0.0077 corruption, and T.dual_copy(UB->L1) into 3D s_l1[hl,...] produced 0.498 error.",
            root_cause="Implicit L1-GEMM hides L0A/L0B usage from AutoSchedule so PIPE_M->PIPE_MTE1 sync is omitted before v_l0b load; T.dual_copy(UB->L1) also mis-lowers 3D slices and reserves 16KB nd2nz UB per callsite.",
            trigger_condition="TileLang CV-Mix kernels combining L1-GEMM and L0-GEMM, or calling T.dual_copy(UB->L1) on 3D L1 tensors or at >2 callsites.",
            fix="Unify ALL GEMMs in a mixed kernel to explicit L0A/L0B staging, split 3D L1 buffers into separate 2D sh_l1/sl_l1, and consolidate T.dual_copy(UB->L1) to <=2 callsites.",
            executable_guard="precheck AST gate rejecting mixed L1/L0 T.gemm calls in one prim_func and flagging >2 T.dual_copy(UB->L1) callsites.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Explicit hardware buffer modeling must be uniform across every instruction sharing a scratchpad so dependency analysis remains sound.",
            archetypes=["attention", "matmul_conv"],
            related_kir_ids=["KIR-FKB-CUBE-05-DUAL_COPY_UB_L1_CALLSITE_BUDGET", "KIR-FKB-CUBE-06-L1_L0_GEMM_MIX_RACE_AND_NATIVE_FP32_CUBE"],
        ),
        LessonCard(
            lesson_id="LL-025",
            title="Triton-Ascend tl.minimum on tl.dot tl.load (860x Cliff) & Post-tl.trans tl.where (3x Stall)",
            status="validated",
            updated_at=today,
            pitfall="Clamping 2D tl.load indices with tl.minimum before tl.dot caused an 859.6x slowdown (58,476us -> 68us), 1D broadcast masks leaked NaNs, and placing tl.where after tl.trans caused a 3.05x CV stall.",
            root_cause="Non-affine tl.minimum destroys Triton-Ascend ND2NZ 2D block DMA lowering, 1D broadcast masks skip other=0 padding, and post-transpose tl.where forces CV serialization.",
            trigger_condition="Triton-Ascend kernels feeding 2D tl.load into tl.dot with tl.minimum, non-constexpr strides, 1D masks, or post-tl.trans tl.where.",
            fix="Use pure linear affine offsets with tl.constexpr strides and full 2D masks (m_mask[:,None] & k_mask[None,:]), apply tl.where BEFORE tl.trans, and move K%16!=0 zero-padding out of the main Cube loop.",
            executable_guard="precheck AST check rejecting tl.minimum inside 2D tl.load feeding tl.dot and verifying tl.where precedes tl.trans.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Hardware 2D block-DMA lowering requires pure affine address expressions; boundary semantics belong in 2D masks and pre-transpose predicates.",
            archetypes=["matmul_conv"],
            related_kir_ids=["KIR-FKB-TRITON-01-AFFINE_TL_LOAD_NO_MINIMUM_860X", "KIR-FKB-TRITON-02-CUBE_NONLINEAR_EPILOGUE_AND_WHERE_BEFORE_TRANS"],
        ),
        LessonCard(
            lesson_id="LL-026",
            title="Same-Trip-Count SimdVF Producer + S.vgather2 LLVM Mis-Fusion & Multi-Offset In-Place WAR Race",
            status="validated",
            updated_at=today,
            pitfall="Placing a producer loop and a same-length S.vgather2 consumer loop in one SimdVF caused LLVM to fuse them and read zeros; multi-offset in-place vld(0)+vld(64)->vsts(0)+vsts(64) under TL_DISABLE_DATA_RACE_CHECK corrupted RoPE outputs.",
            root_cause="LLVM alias analysis cannot see cross-row S.vgather2(buf_1d[0], lut) dependencies, and disabling data-race checks removes WAR protection for multi-offset overlapping UB writes.",
            trigger_condition="TileLang SimdVF blocks containing producer+vgather2 loops with equal trip counts, or multi-offset in-place UB overwrites with buffer_versions>=2.",
            fix="Split the S.vgather2 consumer into a separate `with T.SimdVF():` block, and gate in-place UB writes strictly to single-offset patterns (use separate output UB for multi-offset D>=128 half-rotation).",
            executable_guard="precheck AST check splitting producer/vgather2 SimdVF scopes + full 40/40 normal/uniform accuracy gate on D>=128 shapes.",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="Indirect gather instructions hide data dependencies from affine alias analyzers; isolate producer/consumer scopes whenever indirection crosses loop iterations.",
            archetypes=["attention", "stencil_vm", "norm_quant"],
            related_kir_ids=["KIR-FKB-COMP-05-SIMDVF_FUSION_WAR_AND_VCVT_PART1_GUARDS"],
        ),
        LessonCard(
            lesson_id="LL-027",
            title="S.vgather2 Power-of-2 Row-Width 12x Bank-Conflict Cliff & PerfIntegrityError aclrtMemcpy > 5",
            status="validated",
            updated_at=today,
            pitfall="Striding power-of-2 widths (W=32/64/128) with S.vgather2 hit a 12x UB bank-conflict cliff (326us vs 27us), and rebuilding small host metadata tensors per call triggered PerfIntegrityError (aclrtMemcpy > 5).",
            root_cause="Power-of-2 row strides map every lane to colliding UB banks under S.vgather2, and uncached .to(device) metadata allocations exceed the evaluator's 5-copy integrity budget.",
            trigger_condition="TileLang kernels using S.vgather2 on (W*elem_bytes)%32==0 rows or allocating host->device metadata tensors per forward call.",
            fix="Gate S.vgather2 strictly to non-32B-aligned prime widths (use 2D T.copy + S.vselr when (W*eb)%32==0) and cache all device metadata/LUT tensors by (meta_key, device) for 0 hot-path aclrtMemcpy.",
            executable_guard="precheck check gating S.vgather2 by width alignment + host->device memcpy count check (<=5, target 0 on hot calls).",
            source_anchor="autotango/kb/field_kb_ingestor.py:Ascend950FieldKBIngestor",
            first_principle="SRAM bank geometry penalizes power-of-two gather strides severely, and host-device metadata transfers must be amortized out of the hot execution path.",
            archetypes=["matmul_conv", "routing_scatter", "elementwise", "all"],
            related_kir_ids=["KIR-FKB-SIMD-03-VGATHER2_POW2_BANK_CONFLICT_BOUNDARY", "KIR-FKB-MEM-03-O_T_SPARSE_DEDUP_AND_META_CACHE"],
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
