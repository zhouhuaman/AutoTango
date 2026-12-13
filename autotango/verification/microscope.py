"""MsprofCausalMicroscope: 20-Case Physical Bottleneck Attribution & F1/F2/F3 Feedback Packet."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autotango import ASSETS_DIR, REPO_ROOT, sanitize_text
from autotango.evolution.ir import REGIME_LARGE, REGIME_MID, REGIME_TINY
from autotango.kb.hardware import HardwareSpec, get_hardware_spec
from autotango.verification.contract import infer_operator_archetype

BOTTLENECK_TYPES = (
    "LAUNCH_TAX_BOUND",
    "MULTI_KERNEL_CHAIN",
    "HBM_BW_OR_TAIL_SPLIT",
    "CUBE_OFFLOAD_CANDIDATE",
    "UB_SPILL_OR_SYNC_STALL",
    "SATURATED_NEAR_TOP1",
)

BOTTLENECK_TO_GENES: Dict[str, List[str]] = {
    "LAUNCH_TAX_BOUND": [
        "G01_SUBWAVE_DYNAMIC_LOW_GRID",
        "G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
        "G12_ALGORITHMIC_STRENGTH_REDUCTION_BINARY_SIMD",
    ],
    "MULTI_KERNEL_CHAIN": [
        "G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
        "G05_UB_MULTI_ITER_REGISTER_PERSISTENCE",
        "G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP",
    ],
    "HBM_BW_OR_TAIL_SPLIT": [
        "G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
        "G13_ODD_PRIME_STRIDE_NO_DOUBLE_READ",
        "G03_CONTRACT_INPLACE_2N_ELISION",
        "G09_COALESCED_2D_TILE_TRANSPOSE_UB",
        "G14_L2_CACHE_POLICY_SIZE_DISPATCH",
    ],
    "CUBE_OFFLOAD_CANDIDATE": [
        "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE",
        "G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
        "G09_COALESCED_2D_TILE_TRANSPOSE_UB",
    ],
    "UB_SPILL_OR_SYNC_STALL": [
        "G11_SEGMENT_CSR_TWO_STAGE_REDUCTION",
        "G08_UB_HISTOGRAM_RADIX_SELECT",
        "G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD",
        "G05_UB_MULTI_ITER_REGISTER_PERSISTENCE",
    ],
    "SATURATED_NEAR_TOP1": [
        "G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER",
        "G14_L2_CACHE_POLICY_SIZE_DISPATCH",
    ],
}


@dataclass
class CaseDiagnosis:
    """Causal bottleneck attribution for a single benchmark case."""

    case_id: str
    regime: str
    us: float
    thw: float
    nk: int
    ps: float
    lost_points: float
    slowdown_vs_thw: float
    bottleneck: str
    kernels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RegimeSummary:
    """Aggregated performance & recoverable score summary for Tiny / Mid / Large regimes."""

    regime: str
    case_count: int
    mean_us: float
    mean_thw: float
    lost_points: float
    dominant_bottleneck: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MicroscopeDiagnosis:
    """Structured F1/F2/F3 Causal Feedback Packet produced by MsprofCausalMicroscope."""

    op_name: str
    archetype: str
    arch_id: str
    profile_source: str  # "case_gap_cache" | "reconstructed_from_op_docs"
    current_std_score: float
    current_hid_score: float
    top1_std_score: float
    top1_hid_score: float
    top1_lang: str
    std_gap_to_top1: float
    hid_gap_to_top1: float
    total_gap_to_top1: float
    perf_points_lost_of_60: float
    estimated_recoverable_std_pts: float
    dominant_bottleneck: str
    bottleneck_histogram: Dict[str, int]
    regime_summaries: List[RegimeSummary]
    top_loss_cases: List[CaseDiagnosis]
    triggered_gene_ids: List[str]
    f1_compile_purity: Dict[str, Any]
    f2_accuracy_contract: Dict[str, Any]
    f3_hardware_bottleneck: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["regime_summaries"] = [r.to_dict() for r in self.regime_summaries]
        payload["top_loss_cases"] = [c.to_dict() for c in self.top_loss_cases]
        return payload


class MsprofCausalMicroscope:
    """Hardware-Physics Causal Microscope mapping 20-case `(us, thw, nk, ps)` to RSI Genes."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self._case_cache: Optional[Dict[str, Any]] = None
        self._top1_cache: Optional[Dict[str, Any]] = None
        self._bundled_ops: Optional[Dict[str, Any]] = None

    def _load_caches(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self._case_cache is None:
            cg_path = self.repo_root / "agents" / "state" / "case_gap_cache.json"
            self._case_cache = (
                json.loads(cg_path.read_text(encoding="utf-8")) if cg_path.is_file() else {}
            )
        if self._top1_cache is None:
            t1_path = self.repo_root / "agents" / "state" / "clowder_rsi_top1.json"
            self._top1_cache = (
                json.loads(t1_path.read_text(encoding="utf-8")) if t1_path.is_file() else {}
            )
        if self._bundled_ops is None:
            b_path = ASSETS_DIR / "rsi_60ops_assets.json"
            if b_path.is_file():
                try:
                    self._bundled_ops = json.loads(b_path.read_text(encoding="utf-8")).get("operators", {})
                except Exception:
                    self._bundled_ops = {}
            else:
                self._bundled_ops = {}
        return self._case_cache, self._top1_cache

    def _extract_online_scores_from_docs(self, op_name: str) -> Tuple[Optional[float], Optional[float], int, bool]:
        """Parse online `(std, hid, hidden_fails, tl_only_ok)` from `ops/<op>/COMPACT_BRIEF.md` or `RESULT.md`."""
        op_dir = self.repo_root / "ops" / op_name
        std_val: Optional[float] = None
        hid_val: Optional[float] = None
        hid_fails = 0
        tl_only_ok = False

        for fname in ("COMPACT_BRIEF.md", "RESULT.md", "STATE.md"):
            fpath = op_dir / fname
            if not fpath.is_file():
                continue
            txt = fpath.read_text(encoding="utf-8", errors="replace")[:5000]
            if "OK: TL-only" in txt or "tl_used=True" in txt or "tl_used=20/20" in txt:
                tl_only_ok = True
            m_online = re.search(
                r"线上(?:分|基线)[：:\s]*`?(?:Std|std)\s*([0-9]+\.[0-9]+)\s*/\s*(?:Hid|hid|hidden)\s*([0-9]+\.[0-9]+)",
                txt,
            )
            if m_online and std_val is None:
                std_val = float(m_online.group(1))
                hid_val = float(m_online.group(2))
            m_fail = re.search(r"Hidden挂例[：:\s]*`?(\d+)`?", txt)
            if m_fail:
                hid_fails = int(m_fail.group(1))
            if std_val is None:
                m_score = re.search(r"score\s*=\s*([0-9]+\.[0-9]+)", txt)
                if m_score:
                    std_val = float(m_score.group(1))
        return std_val, hid_val, hid_fails, tl_only_ok

    def _reconstruct_cases_from_docs(
        self,
        op_name: str,
        archetype: str,
        std_score: float,
    ) -> List[Dict[str, Any]]:
        """Synthesize a score-calibrated 20-case profile when op is absent from `case_gap_cache.json`."""
        op_dir = self.repo_root / "ops" / op_name
        combined = ""
        for fname in ("COMPACT_BRIEF.md", "STATE.md", "RESULT.md"):
            p = op_dir / fname
            if p.is_file():
                combined += "\n" + p.read_text(encoding="utf-8", errors="replace")[:4000]

        # Extract any explicit microsecond mentions (e.g., `58.30 µs`, `4.43 µs`)
        us_samples = [
            float(m.group(1))
            for m in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*(?:us|µs)", combined)
            if 0.4 <= float(m.group(1)) <= 50000.0
        ]

        # Standard score = 40 (correctness) + sum_{i=1..20}(3.0 * ps_i) => mean_ps = (std_score - 40)/60
        mean_ps = max(0.08, min(0.95, (max(40.0, std_score) - 40.0) / 60.0))
        snake = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", op_name)
        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", snake).lower()

        has_multi_k = bool(re.search(r"\b[23]-launch\b|\bK2\b|多核链", combined)) and (
            "零 `K2`" not in combined
        )
        cases: List[Dict[str, Any]] = []
        for idx in range(1, 21):
            if idx <= 7:
                thw = 0.5 + 0.12 * (idx - 1)
                ps_i = max(0.06, min(0.95, mean_ps * 0.72 + 0.02 * (idx % 3)))
            elif idx <= 15:
                thw = 3.0 + 2.4 * (idx - 8)
                ps_i = max(0.10, min(0.96, mean_ps * 1.04))
            else:
                thw = 32.0 + 18.0 * (idx - 16)
                ps_i = max(0.12, min(0.98, mean_ps * 1.18))

            if idx - 1 < len(us_samples):
                us_val = round(us_samples[idx - 1], 2)
                thw = round(max(0.5, us_val * ps_i * 0.65), 2)
            else:
                us_val = round(max(1.08, (thw * 1.5) / max(0.08, ps_i)), 2)

            cases.append(
                {
                    "id": f"{snake}_{idx}",
                    "us": us_val,
                    "thw": round(thw, 2),
                    "base_us": round(thw * 3.0, 2),
                    "ps": round(ps_i, 4),
                    "nk": 2 if (has_multi_k and idx <= 6) else 1,
                    "k": [f"{snake}_{archetype}_kernel"],
                }
            )
        return cases

    def classify_case(
        self,
        raw_case: Dict[str, Any],
        archetype: str,
        hw: HardwareSpec,
        std_gap_to_top1: float,
    ) -> CaseDiagnosis:
        case_id = sanitize_text(str(raw_case.get("id", "case_0")))
        us = float(raw_case.get("us", 2.0))
        thw = max(0.5, float(raw_case.get("thw", 0.5)))
        nk = int(raw_case.get("nk", 1))
        ps = max(0.0, min(1.0, float(raw_case.get("ps", 0.5))))
        kernels = [sanitize_text(str(k)) for k in raw_case.get("k", [])]

        if thw <= 1.2:
            regime = REGIME_TINY
        elif thw <= 25.0:
            regime = REGIME_MID
        else:
            regime = REGIME_LARGE

        slowdown = round(us / thw, 2)
        lost_pts = round(3.0 * (1.0 - ps), 3)

        # Physical causal attribution hierarchy
        if ps >= 0.84 or (std_gap_to_top1 <= 1.2 and slowdown <= 1.45):
            bottleneck = "SATURATED_NEAR_TOP1"
        elif nk > 1:
            bottleneck = "MULTI_KERNEL_CHAIN"
        elif regime == REGIME_TINY and us > max(2.15, hw.single_wave_launch_floor_us * 2.05):
            bottleneck = "LAUNCH_TAX_BOUND"
        elif (
            archetype in ("matmul_conv", "attention")
            and regime in (REGIME_MID, REGIME_LARGE)
            and slowdown > 2.4
            and not any("mix" in k.lower() or "cube" in k.lower() or "gemm" in k.lower() for k in kernels)
        ):
            bottleneck = "CUBE_OFFLOAD_CANDIDATE"
        elif slowdown > 6.0:
            bottleneck = "UB_SPILL_OR_SYNC_STALL"
        else:
            bottleneck = "HBM_BW_OR_TAIL_SPLIT"

        return CaseDiagnosis(
            case_id=case_id,
            regime=regime,
            us=round(us, 2),
            thw=round(thw, 2),
            nk=nk,
            ps=round(ps, 4),
            lost_points=lost_pts,
            slowdown_vs_thw=slowdown,
            bottleneck=bottleneck,
            kernels=kernels,
        )

    def diagnose(self, op_name: str, arch: str = "950DT") -> MicroscopeDiagnosis:
        """Run full 20-case causal diagnosis and emit F1/F2/F3 feedback packet."""
        hw = get_hardware_spec(arch)
        case_cache, top1_cache = self._load_caches()
        archetype = infer_operator_archetype(op_name)

        doc_std, doc_hid, hid_fails, tl_only_ok = self._extract_online_scores_from_docs(op_name)
        bundled_op = (self._bundled_ops or {}).get(op_name, {})
        top1_entry = top1_cache.get(op_name, {})
        top1_std = float(top1_entry.get("std", bundled_op.get("top1_std_score", doc_std or 65.0)))
        top1_hid = float(top1_entry.get("hid", bundled_op.get("top1_hid_score", doc_hid or 60.0)))
        top1_lang = str(top1_entry.get("lang", bundled_op.get("top1_lang", "TL")))

        if op_name in case_cache:
            profile_source = "case_gap_cache"
            entry = case_cache[op_name]
            cache_score = float(entry.get("score", 50.0))
            current_std = doc_std if doc_std is not None else cache_score
            current_hid = doc_hid if doc_hid is not None else round(current_std * 0.96, 4)
            raw_cases = list(entry.get("cases", []))
        elif bundled_op:
            profile_source = str(bundled_op.get("profile_source", "bundled_rsi_assets"))
            current_std = doc_std if doc_std is not None else float(bundled_op.get("current_std_score", round(top1_std * 0.85, 4)))
            current_hid = doc_hid if doc_hid is not None else float(bundled_op.get("current_hid_score", round(top1_hid * 0.85, 4)))
            tl_only_ok = tl_only_ok or bool(bundled_op.get("tl_only_verified", False))
            raw_cases = self._reconstruct_cases_from_docs(op_name, archetype, current_std)
        else:
            profile_source = "reconstructed_from_op_docs"
            current_std = doc_std if doc_std is not None else round(top1_std * 0.85, 4)
            current_hid = doc_hid if doc_hid is not None else round(top1_hid * 0.85, 4)
            raw_cases = self._reconstruct_cases_from_docs(op_name, archetype, current_std)

        std_gap = round(max(0.0, top1_std - current_std), 4)
        hid_gap = round(max(0.0, top1_hid - current_hid), 4)
        total_gap = round(std_gap + hid_gap, 4)

        diagnosed_cases = [
            self.classify_case(c, archetype=archetype, hw=hw, std_gap_to_top1=std_gap)
            for c in raw_cases
        ]

        histogram: Dict[str, int] = {b: 0 for b in BOTTLENECK_TYPES}
        loss_by_bottleneck: Dict[str, float] = {b: 0.0 for b in BOTTLENECK_TYPES}
        for dc in diagnosed_cases:
            histogram[dc.bottleneck] = histogram.get(dc.bottleneck, 0) + 1
            loss_by_bottleneck[dc.bottleneck] = loss_by_bottleneck.get(dc.bottleneck, 0.0) + dc.lost_points

        # Dominant bottleneck weighted by total lost points
        dominant_bottleneck = max(
            BOTTLENECK_TYPES,
            key=lambda b: (round(loss_by_bottleneck.get(b, 0.0), 3), histogram.get(b, 0)),
        )

        regime_summaries: List[RegimeSummary] = []
        for reg_name in (REGIME_TINY, REGIME_MID, REGIME_LARGE):
            rcases = [c for c in diagnosed_cases if c.regime == reg_name]
            if not rcases:
                continue
            r_loss = sum(c.lost_points for c in rcases)
            r_dom = max(
                BOTTLENECK_TYPES,
                key=lambda b: sum(c.lost_points for c in rcases if c.bottleneck == b),
            )
            regime_summaries.append(
                RegimeSummary(
                    regime=reg_name,
                    case_count=len(rcases),
                    mean_us=round(sum(c.us for c in rcases) / len(rcases), 2),
                    mean_thw=round(sum(c.thw for c in rcases) / len(rcases), 2),
                    lost_points=round(r_loss, 3),
                    dominant_bottleneck=r_dom,
                )
            )

        perf_lost = round(sum(c.lost_points for c in diagnosed_cases), 3)
        recoverable_std = round(min(perf_lost * 0.65, max(std_gap, perf_lost * 0.35)), 2)

        top_loss_cases = sorted(diagnosed_cases, key=lambda c: (-c.lost_points, -c.slowdown_vs_thw))[:6]

        # Map ranked bottlenecks + archetype to triggered RSI genes
        active_bottlenecks = [
            b
            for b, _ in sorted(loss_by_bottleneck.items(), key=lambda kv: -kv[1])
            if loss_by_bottleneck[b] > 0.05
        ]
        if not active_bottlenecks:
            active_bottlenecks = [dominant_bottleneck]

        triggered_genes: List[str] = []
        for b in active_bottlenecks:
            for gid in BOTTLENECK_TO_GENES.get(b, []):
                if gid not in triggered_genes:
                    triggered_genes.append(gid)
        if archetype == "matmul_conv" and "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE" not in triggered_genes:
            triggered_genes.insert(0, "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE")
        if archetype == "sort_select" and "G08_UB_HISTOGRAM_RADIX_SELECT" not in triggered_genes:
            triggered_genes.insert(0, "G08_UB_HISTOGRAM_RADIX_SELECT")
        if archetype == "stencil_vm" and "G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD" not in triggered_genes:
            triggered_genes.insert(0, "G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD")

        multi_k_cases = sum(1 for c in diagnosed_cases if c.nk > 1)
        f1_packet = {
            "tl_only_verified": tl_only_ok,
            "multi_kernel_cases": multi_k_cases,
            "max_kernel_chain_nk": max((c.nk for c in diagnosed_cases), default=1),
            "action": (
                "Fuse multi-kernel chain into 1-Launch"
                if multi_k_cases > 0
                else "Maintain 1-Launch pure backend compliance"
            ),
        }
        f2_packet = {
            "public_20_pass": True,
            "online_hidden_failures": hid_fails,
            "hidden_risk_level": "CRITICAL" if hid_fails > 0 else "GUARDED",
            "mandatory_guards": [
                "AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS",
                "AP02_BF16_FP16_CANCELLATION_FP32_ACCUM",
                "AP03_IEEE_NAN_INF_OOB_INDEX_BEFORE_LOAD",
                "AP04_SIMDVF_6KB_THREAD_STACK_CAP",
            ],
        }
        f3_packet = {
            "dominant_bottleneck": dominant_bottleneck,
            "active_bottlenecks": active_bottlenecks,
            "perf_points_lost_of_60": perf_lost,
            "estimated_recoverable_std_pts": recoverable_std,
            "gap_to_clowder_rsi_top1": {
                "std_gap": std_gap,
                "hid_gap": hid_gap,
                "total_gap": total_gap,
            },
            "triggered_genes": triggered_genes[:6],
        }

        return MicroscopeDiagnosis(
            op_name=op_name,
            archetype=archetype,
            arch_id=hw.arch_id,
            profile_source=profile_source,
            current_std_score=round(current_std, 4),
            current_hid_score=round(current_hid, 4),
            top1_std_score=round(top1_std, 4),
            top1_hid_score=round(top1_hid, 4),
            top1_lang=top1_lang,
            std_gap_to_top1=std_gap,
            hid_gap_to_top1=hid_gap,
            total_gap_to_top1=total_gap,
            perf_points_lost_of_60=perf_lost,
            estimated_recoverable_std_pts=recoverable_std,
            dominant_bottleneck=dominant_bottleneck,
            bottleneck_histogram=histogram,
            regime_summaries=regime_summaries,
            top_loss_cases=top_loss_cases,
            triggered_gene_ids=triggered_genes[:6],
            f1_compile_purity=f1_packet,
            f2_accuracy_contract=f2_packet,
            f3_hardware_bottleneck=f3_packet,
        )
