"""On-Board Ascend `msprof` Raw Artifact Parser -> Tango-KIR & Tango-EGIR Prescription Engine.

Natively parses:
  1. `msprof op` 8-CSV output directories (`OpBasicInfo.csv`, `PipeUtilization.csv`,
     `ArithmeticUtilization.csv`, `Memory.csv`, `MemoryL0.csv`, `MemoryUB.csv`,
     `L2Cache.csv`, `ResourceConflictRatio.csv`, with or without timestamp suffixes)
  2. `torch_npu.profiler` / standard `kernel_details.csv` (47-column `aic_mac_ratio`,
     `aiv_vec_ratio`, `aic_mte2_ratio`, `Duration(us)`, `Accelerator Core`, etc.)
  3. Standard `msprof` fallback `task_time*.csv` / `op_summary*.csv`
  4. Structured JSON telemetry payloads.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from autotango import sanitize_text
from autotango.kb.kir import KIRKnowledgeBase
from autotango.verification.contract import infer_operator_archetype


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    s = str(val).strip().rstrip("%")
    if not s or s.upper() in ("N/A", "NAN", "NONE", "-"):
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _normalize_ratio(val: float) -> float:
    """Normalize ratio whether reported as `[0..1]` (`0.62`) or percentage `[0..100]` (`62.0`)."""
    if val > 1.05:
        return round(val / 100.0, 4)
    return round(max(0.0, val), 4)


@dataclass
class MsprofDiagnosisReport:
    """Structured causal diagnosis & next-round Tango-KIR/EGIR prescription from real `msprof` data."""

    source_format: str  # "msprof_op_8csv" | "kernel_details_csv" | "task_time_csv" | "json_telemetry"
    kernel_name: str
    op_name: str
    archetype: str
    core_type: str  # "AIV" | "AIC" | "MIX"
    task_duration_us: float
    block_dim: int
    pipe_ratios: Dict[str, float]
    l2_hit_rate_pct: Optional[float]
    ub_conflict_ratio: float
    core_imbalance_ratio: float
    icache_miss_rate: float
    double_buffer_overlap_est: float
    dominant_bottleneck: str
    microscope_bottleneck_tag: str
    anomalies: List[str] = field(default_factory=list)
    misleading_metric_warnings: List[str] = field(default_factory=list)
    recommended_kir_atoms: List[str] = field(default_factory=list)
    recommended_egir_mutations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MsprofReportParser:
    """Parses raw `msprof` CSVs/directories and prescribes Tango-KIR atoms & EGIR mutations."""

    CANONICAL_8_CSVS = (
        "OpBasicInfo",
        "PipeUtilization",
        "ArithmeticUtilization",
        "Memory",
        "MemoryL0",
        "MemoryUB",
        "L2Cache",
        "ResourceConflictRatio",
    )

    def __init__(self, kir_kb: Optional[KIRKnowledgeBase] = None) -> None:
        self.kir_kb = kir_kb or KIRKnowledgeBase.load_or_default()

    def _read_csv_rows(self, path: Path) -> List[Dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            return [dict(row) for row in reader]

    def _find_8csv_files(self, directory: Path) -> Dict[str, Path]:
        found: Dict[str, Path] = {}
        for f in sorted(directory.rglob("*.csv")):
            for stem in self.CANONICAL_8_CSVS:
                if f.stem == stem or f.stem.startswith(stem + "_"):
                    found.setdefault(stem, f)
        return found

    def parse(
        self,
        input_source: Union[str, Path, Dict[str, Any]],
        op_name: str = "UnknownOp",
        expected_kernel: Optional[str] = None,
    ) -> MsprofDiagnosisReport:
        """Parse an `msprof op` directory, `kernel_details.csv`, `task_time.csv`, or dict."""
        if isinstance(input_source, dict):
            return self._analyze_normalized_metrics(input_source, op_name=op_name, fmt="json_telemetry")

        src_path = Path(input_source)
        if src_path.is_dir():
            csv_map = self._find_8csv_files(src_path)
            if csv_map:
                return self._parse_msprof_op_8csv(csv_map, op_name=op_name, expected_kernel=expected_kernel)
            # Check for kernel_details.csv or task_time*.csv inside directory
            kd = list(src_path.rglob("kernel_details*.csv"))
            if kd:
                return self._parse_single_csv(kd[0], op_name=op_name, expected_kernel=expected_kernel)
            tt = list(src_path.rglob("task_time*.csv")) + list(src_path.rglob("op_summary*.csv"))
            if tt:
                return self._parse_single_csv(tt[0], op_name=op_name, expected_kernel=expected_kernel)
            raise FileNotFoundError(f"No recognized msprof CSV files found inside directory: {src_path.name}")

        if src_path.suffix.lower() == ".json":
            raw_j = json.loads(src_path.read_text(encoding="utf-8"))
            return self._analyze_normalized_metrics(raw_j, op_name=op_name, fmt="json_telemetry")

        return self._parse_single_csv(src_path, op_name=op_name, expected_kernel=expected_kernel)

    def _filter_rows_by_kernel(
        self,
        rows: List[Dict[str, str]],
        expected_kernel: Optional[str],
    ) -> List[Dict[str, str]]:
        if not rows or not expected_kernel:
            return rows
        matched = [
            r
            for r in rows
            if expected_kernel in (r.get("Op Name") or r.get("Name") or r.get("Kernel Name") or "")
        ]
        return matched or rows

    def _parse_msprof_op_8csv(
        self,
        csv_map: Dict[str, Path],
        op_name: str,
        expected_kernel: Optional[str],
    ) -> MsprofDiagnosisReport:
        metrics: Dict[str, Any] = {}

        # 1. OpBasicInfo.csv
        if "OpBasicInfo" in csv_map:
            rows = self._filter_rows_by_kernel(self._read_csv_rows(csv_map["OpBasicInfo"]), expected_kernel)
            if rows:
                r0 = rows[0]
                metrics["kernel_name"] = r0.get("Op Name", op_name)
                metrics["op_type"] = r0.get("Op Type", "AIV")
                metrics["task_duration_us"] = _safe_float(r0.get("Task Duration(us)"), 0.0)
                metrics["block_dim"] = int(_safe_float(r0.get("Block Dim"), 1))
                metrics["mix_block_dim"] = r0.get("Mix Block Dim", "N/A")
                metrics["cur_freq"] = _safe_float(r0.get("Current Freq"), 0.0)
                metrics["rated_freq"] = _safe_float(r0.get("Rated Freq"), 0.0)

        # 2. PipeUtilization.csv (multi-row per core/sub-block!)
        if "PipeUtilization" in csv_map:
            p_rows = self._filter_rows_by_kernel(self._read_csv_rows(csv_map["PipeUtilization"]), expected_kernel)
            if p_rows:
                core_times: List[float] = []
                acc_fields = (
                    "aiv_vec_ratio",
                    "aic_cube_ratio",
                    "aic_mac_ratio",
                    "aiv_scalar_ratio",
                    "aic_scalar_ratio",
                    "aic_fixpipe_ratio",
                    "aic_mte1_ratio",
                    "aiv_mte2_ratio",
                    "aic_mte2_ratio",
                    "aiv_mte3_ratio",
                    "aic_mte3_ratio",
                    "aiv_icache_miss_rate",
                    "aic_icache_miss_rate",
                )
                sums = {k: 0.0 for k in acc_fields}
                for r in p_rows:
                    ct = max(_safe_float(r.get("aiv_time(us)")), _safe_float(r.get("aic_time(us)")))
                    if ct > 0:
                        core_times.append(ct)
                    for k in acc_fields:
                        if k in r:
                            sums[k] += _normalize_ratio(_safe_float(r.get(k)))
                n_r = float(len(p_rows))
                metrics["aiv_vec_ratio"] = sums["aiv_vec_ratio"] / n_r
                metrics["aic_mac_ratio"] = max(sums["aic_cube_ratio"], sums["aic_mac_ratio"]) / n_r
                metrics["scalar_ratio"] = max(sums["aiv_scalar_ratio"], sums["aic_scalar_ratio"]) / n_r
                metrics["fixpipe_ratio"] = sums["aic_fixpipe_ratio"] / n_r
                metrics["mte1_ratio"] = sums["aic_mte1_ratio"] / n_r
                metrics["mte2_ratio"] = max(sums["aiv_mte2_ratio"], sums["aic_mte2_ratio"]) / n_r
                metrics["mte3_ratio"] = max(sums["aiv_mte3_ratio"], sums["aic_mte3_ratio"]) / n_r
                metrics["icache_miss_rate"] = max(
                    sums["aiv_icache_miss_rate"], sums["aic_icache_miss_rate"]
                ) / n_r

                if core_times:
                    mean_ct = sum(core_times) / len(core_times)
                    metrics["kernel_core_time_us"] = max(core_times)
                    if metrics.get("task_duration_us", 0.0) <= 0:
                        metrics["task_duration_us"] = max(core_times)
                    if len(core_times) >= 2 and mean_ct > 0:
                        metrics["core_imbalance_ratio"] = (max(core_times) - min(core_times)) / mean_ct

        # 3. ArithmeticUtilization.csv
        if "ArithmeticUtilization" in csv_map:
            a_rows = self._read_csv_rows(csv_map["ArithmeticUtilization"])
            if a_rows:
                metrics["vec_fp32_ratio"] = _normalize_ratio(_safe_float(a_rows[0].get("aiv_vec_fp32_ratio")))

        # 4. Memory.csv
        if "Memory" in csv_map:
            m_rows = self._read_csv_rows(csv_map["Memory"])
            if m_rows:
                metrics["gm_bw_usage_pct"] = max(
                    _safe_float(m_rows[0].get("GM_to_UB_bw_usage_rate(%)")),
                    _safe_float(m_rows[0].get("GM_to_L1_bw_usage_rate(%)")),
                )

        # 5. L2Cache.csv
        if "L2Cache" in csv_map:
            l2_rows = self._read_csv_rows(csv_map["L2Cache"])
            if l2_rows:
                hit = max(
                    _safe_float(l2_rows[0].get("aiv_total_hit_rate(%)"), -1.0),
                    _safe_float(l2_rows[0].get("aic_total_hit_rate(%)"), -1.0),
                    _safe_float(l2_rows[0].get("L2Cache Hit Rate(%)"), -1.0),
                )
                if hit >= 0.0:
                    metrics["l2_hit_rate_pct"] = hit

        # 6. ResourceConflictRatio.csv
        if "ResourceConflictRatio" in csv_map:
            c_rows = self._read_csv_rows(csv_map["ResourceConflictRatio"])
            if c_rows:
                c0 = c_rows[0]
                metrics["ub_conflict_ratio"] = _normalize_ratio(
                    _safe_float(c0.get("aiv_vec_total_cflt_ratio"))
                )
                metrics["bank_conflict_ratio"] = max(
                    _normalize_ratio(_safe_float(c0.get("aiv_vec_bank_cflt_ratio"))),
                    _normalize_ratio(_safe_float(c0.get("aiv_vec_bankgroup_cflt_ratio"))),
                )
                metrics["wait_ratio"] = max(
                    _normalize_ratio(_safe_float(c0.get("aiv_mte2_wait_ratio"))),
                    _normalize_ratio(_safe_float(c0.get("aic_cube_wait_ratio"))),
                    _normalize_ratio(_safe_float(c0.get("aiv_vec_wait_ratio"))),
                )

        return self._analyze_normalized_metrics(metrics, op_name=op_name, fmt="msprof_op_8csv")

    def _parse_single_csv(
        self,
        csv_path: Path,
        op_name: str,
        expected_kernel: Optional[str],
    ) -> MsprofDiagnosisReport:
        rows = self._filter_rows_by_kernel(self._read_csv_rows(csv_path), expected_kernel)
        if not rows:
            raise ValueError(f"Empty msprof CSV file: {csv_path.name}")

        # Determine if this is PipeUtilization.csv directly, kernel_details.csv, or task_time.csv
        headers = set(rows[0].keys())
        if "aiv_time(us)" in headers or "aic_time(us)" in headers:
            return self._parse_msprof_op_8csv(
                {"PipeUtilization": csv_path}, op_name=op_name, expected_kernel=expected_kernel
            )

        r0 = rows[0]
        is_kd = "aic_mac_ratio" in headers or "Accelerator Core" in headers or "Duration(us)" in headers
        fmt = "kernel_details_csv" if is_kd else "task_time_csv"

        dur_us = (
            _safe_float(r0.get("Duration(us)"))
            or _safe_float(r0.get("Task Duration(us)"))
            or (_safe_float(r0.get("Duration(ns)")) / 1000.0)
        )
        metrics: Dict[str, Any] = {
            "kernel_name": r0.get("Name") or r0.get("Op Name") or r0.get("Kernel Name") or op_name,
            "op_type": r0.get("Accelerator Core") or r0.get("Op Type") or "AIV",
            "task_duration_us": dur_us,
            "block_dim": int(_safe_float(r0.get("Block Dim"), 1)),
            "aic_mac_ratio": _normalize_ratio(
                max(_safe_float(r0.get("aic_mac_ratio")), _safe_float(r0.get("aic_cube_ratio")))
            ),
            "cube_utilization_pct": _safe_float(r0.get("cube_utilization(%)"), -1.0),
            "aiv_vec_ratio": _normalize_ratio(_safe_float(r0.get("aiv_vec_ratio"))),
            "mte2_ratio": _normalize_ratio(
                max(_safe_float(r0.get("aic_mte2_ratio")), _safe_float(r0.get("aiv_mte2_ratio")), _safe_float(r0.get("mte2_ratio")))
            ),
            "mte3_ratio": _normalize_ratio(
                max(_safe_float(r0.get("aic_mte3_ratio")), _safe_float(r0.get("aiv_mte3_ratio")), _safe_float(r0.get("mte3_ratio")))
            ),
            "fixpipe_ratio": _normalize_ratio(_safe_float(r0.get("aic_fixpipe_ratio"))),
            "scalar_ratio": _normalize_ratio(
                max(_safe_float(r0.get("aic_scalar_ratio")), _safe_float(r0.get("aiv_scalar_ratio")))
            ),
            "ub_conflict_ratio": _normalize_ratio(_safe_float(r0.get("aiv_vec_total_cflt_ratio"))),
            "nk_launches": len(rows) if fmt == "task_time_csv" and len(rows) > 1 else 1,
        }
        if "l2_hit_rate(%)" in r0 or "aiv_total_hit_rate(%)" in r0:
            metrics["l2_hit_rate_pct"] = max(
                _safe_float(r0.get("l2_hit_rate(%)")),
                _safe_float(r0.get("aiv_total_hit_rate(%)")),
            )
        return self._analyze_normalized_metrics(metrics, op_name=op_name, fmt=fmt)

    def _analyze_normalized_metrics(
        self,
        m: Dict[str, Any],
        op_name: str,
        fmt: str,
    ) -> MsprofDiagnosisReport:
        k_name = sanitize_text(str(m.get("kernel_name", op_name)))
        eff_op = op_name if op_name != "UnknownOp" else k_name
        archetype = infer_operator_archetype(eff_op, k_name)

        raw_core = str(m.get("op_type", "AIV")).upper()
        if "MIX" in raw_core or str(m.get("mix_block_dim", "N/A")) not in ("N/A", "", "0"):
            core_type = "MIX"
        elif "AIC" in raw_core or "CUBE" in raw_core or "AI_CORE" in raw_core:
            core_type = "AIC"
        else:
            core_type = "AIV"

        dur_us = round(float(m.get("task_duration_us", 0.0)), 3)
        block_dim = max(1, int(m.get("block_dim", 1)))
        mte2 = round(float(m.get("mte2_ratio", 0.0)), 4)
        mte3 = round(float(m.get("mte3_ratio", 0.0)), 4)
        vec = round(float(m.get("aiv_vec_ratio", 0.0)), 4)
        mac = round(float(m.get("aic_mac_ratio", 0.0)), 4)
        fixp = round(float(m.get("fixpipe_ratio", 0.0)), 4)
        scalar = round(float(m.get("scalar_ratio", 0.0)), 4)

        l2_hit: Optional[float] = (
            round(float(m["l2_hit_rate_pct"]), 2) if m.get("l2_hit_rate_pct") is not None else None
        )
        ub_cflt = round(float(m.get("ub_conflict_ratio", 0.0)), 4)
        imbalance = round(float(m.get("core_imbalance_ratio", 0.0)), 4)
        icache_miss = round(float(m.get("icache_miss_rate", 0.0)), 4)
        wait_r = float(m.get("wait_ratio", 0.0))

        # Estimate double-buffer compute/memory overlap
        mem_active = max(mte2, mte3)
        comp_active = max(vec, mac)
        if mem_active > 0.10 and comp_active > 0.10:
            raw_sum = mem_active + comp_active
            # If pipelined well, sum of parallel pipe active ratios exceeds 1.0 (up to 1.8)
            overlap_est = round(max(0.0, min(1.0, (raw_sum - 0.85) / max(0.2, min(mem_active, comp_active)))), 3)
            if wait_r > 0.25:
                overlap_est = round(overlap_est * 0.5, 3)
        else:
            overlap_est = 0.50

        anomalies: List[str] = []
        warnings: List[str] = []
        egir_actions: List[str] = []
        msprof_tags: List[str] = []

        # CANNbot §5.4 Misleading Metric Trap Detectors!
        cube_util_pct = float(m.get("cube_utilization_pct", -1.0))
        if cube_util_pct > 50.0 and mac < 0.15:
            warnings.append(
                f"TRAP(§5.4): `cube_utilization(%)={cube_util_pct:.1f}%` is misleading while "
                f"`aic_mac_ratio={mac:.3f}` < 0.15; Cube MAC pipe is largely idle!"
            )
        if scalar > 0.30 and core_type in ("MIX", "AIC"):
            warnings.append(
                f"TRAP(§5.4): High `aic_scalar_ratio={scalar:.2f}` in MIX/AIC kernels usually reflects "
                "`set_flag/wait_flag/sync_block` synchronization stalls rather than scalar arithmetic."
            )

        # Frequency throttling check
        cur_f, rated_f = float(m.get("cur_freq", 0.0)), float(m.get("rated_freq", 0.0))
        if rated_f > 0 and 0 < cur_f < rated_f * 0.92:
            warnings.append(f"DVFS_THROTTLE: Current Freq {cur_f} < Rated {rated_f}; warm-up=10 required.")

        # Detailed Anomaly Detection
        core_t = float(m.get("kernel_core_time_us", dur_us))
        nk = int(m.get("nk_launches", 1))
        if nk > 1:
            anomalies.append(f"MULTI_KERNEL_CHAIN: {nk} sequential kernel launches detected")
            egir_actions.append("kir_guided_mutate(SingleLaunchDAGFusion: fuse nk->1)")
            msprof_tags.append("nk > 1")

        if (0 < dur_us <= 10.0 and block_dim >= 32) or (core_t > 0 and dur_us - core_t > 3.5):
            anomalies.append(
                f"LAUNCH_OVERHEAD_HIGH: Task Duration {dur_us}us with Block Dim={block_dim} (core={core_t:.2f}us)"
            )
            egir_actions.append("kir_guided_mutate(SubWaveDynamicGrid: shrink Tiny grid_cap to 1..8)")
            msprof_tags.append("task_duration_us")

        if imbalance > 0.30:
            anomalies.append(f"SEVERE_CORE_IMBALANCE: Per-core time spread {imbalance:.1%} (>30% critical)")
            egir_actions.append("regime_split_mutate(rebalance wave quanta & tail tile sizing)")
            msprof_tags.append("core_imbalance_ratio")
        elif imbalance > 0.10:
            anomalies.append(f"MODERATE_CORE_IMBALANCE: Per-core time spread {imbalance:.1%} (>10%)")
            egir_actions.append("kir_guided_mutate(MultiRegimeWaveBalancedDispatch)")

        if ub_cflt > 0.05:
            sev = "SEVERE" if ub_cflt > 0.15 else "ELEVATED"
            anomalies.append(f"{sev}_UB_BANK_CONFLICT: `aiv_vec_total_cflt_ratio={ub_cflt:.1%}` (>5% gate)")
            egir_actions.append("kir_guided_mutate(Coalesced2DTileTranspose + ub_bank_pad_bytes=32)")
            msprof_tags.append("aiv_vec_total_cflt_ratio")

        if l2_hit is not None and l2_hit < 80.0:
            sev = "CRITICAL" if l2_hit < 50.0 else "LOW"
            anomalies.append(f"{sev}_L2_HIT_RATE: L2 total hit rate {l2_hit:.1f}% (<80% target)")
            egir_actions.append("kir_guided_mutate(L2TileSwizzleResidency / SizeAwareL2PolicySwitch)")
            msprof_tags.append("l2")

        if overlap_est < 0.30 and mem_active > 0.20 and comp_active > 0.15:
            anomalies.append(
                f"POOR_DOUBLE_BUFFER_OVERLAP: Estimated MTE/Compute overlap {overlap_est:.0%} (<30%)"
            )
            egir_actions.append("kir_guided_mutate(PipeDoubleBuffer: stages=2 pingpong + unit_flag)")
            msprof_tags.append("mte2_ratio")

        if icache_miss > 0.05:
            anomalies.append(f"HIGH_ICACHE_MISS: ICache miss rate {icache_miss:.1%} (>5%)")
            egir_actions.append("occam_prune_mutate(trim unrolled loop bloat & redundant branches)")

        if fixp > 0.15:
            anomalies.append(f"FIXPIPE_BOTTLENECK: `aic_fixpipe_ratio={fixp:.1%}` (>15%); check L0C->GM alignment")

        # Dominant Bottleneck Determination
        if nk > 1:
            dom = "MULTI_KERNEL_LAUNCH_CHAIN"
            micro_tag = "MULTI_KERNEL_CHAIN"
        elif 0 < dur_us <= 9.0 and block_dim >= 32:
            dom = "LAUNCH_OVERHEAD_BOUND"
            micro_tag = "LAUNCH_TAX_BOUND"
        elif archetype in ("matmul_conv", "attention") and mac < 0.15 and max(vec, mte2) > 0.25:
            dom = "UNDERUTILIZED_CUBE_OFFLOAD"
            micro_tag = "CUBE_OFFLOAD_CANDIDATE"
            egir_actions.insert(0, "kir_guided_mutate(EngineOffload(AIV->AIC_CUBE) + AxisFold(G->M))")
            msprof_tags.append("aic_mac_ratio")
        elif ub_cflt > 0.12 or imbalance > 0.30:
            dom = "UB_CONFLICT_OR_IMBALANCE_STALL"
            micro_tag = "UB_SPILL_OR_SYNC_STALL"
        elif mte2 >= 0.50 and mte3 >= 0.35:
            dom = "GM_BIDIR_BANDWIDTH_BOUND"
            micro_tag = "HBM_BW_OR_TAIL_SPLIT"
            msprof_tags.append("mte2_ratio")
        elif mte2 >= max(vec, mac, mte3, scalar) and mte2 > 0.35:
            dom = "MTE2_LOAD_BOUND"
            micro_tag = "HBM_BW_OR_TAIL_SPLIT"
            msprof_tags.append("mte2_ratio")
        elif mte3 >= max(vec, mac, mte2, scalar) and mte3 > 0.35:
            dom = "MTE3_STORE_BOUND"
            micro_tag = "HBM_BW_OR_TAIL_SPLIT"
            msprof_tags.append("mte3_ratio")
        elif mac >= max(vec, mte2, mte3):
            dom = "CUBE_COMPUTE_BOUND"
            micro_tag = "CUBE_OFFLOAD_CANDIDATE"
        elif scalar > 0.30:
            dom = "SCALAR_OR_SYNC_WAIT_BOUND"
            micro_tag = "UB_SPILL_OR_SYNC_STALL"
        else:
            dom = "VEC_COMPUTE_BOUND"
            micro_tag = "UB_SPILL_OR_SYNC_STALL"

        if not egir_actions:
            egir_actions.append("kir_guided_mutate(PipeDoubleBuffer + ExactMainPeelClampedTail)")

        ranked_atoms = self.kir_kb.query(
            archetype=archetype,
            bottlenecks=[micro_tag],
            msprof_tags=msprof_tags,
            kind="optimization",
            top_k=5,
        )
        rec_atom_ids = [atom.atom_id for _, atom in ranked_atoms]

        pipe_ratios = {
            "mte2_ratio": mte2,
            "mte3_ratio": mte3,
            "aiv_vec_ratio": vec,
            "aic_mac_ratio": mac,
            "fixpipe_ratio": fixp,
            "scalar_ratio": scalar,
        }

        return MsprofDiagnosisReport(
            source_format=fmt,
            kernel_name=k_name,
            op_name=eff_op,
            archetype=archetype,
            core_type=core_type,
            task_duration_us=dur_us,
            block_dim=block_dim,
            pipe_ratios=pipe_ratios,
            l2_hit_rate_pct=l2_hit,
            ub_conflict_ratio=ub_cflt,
            core_imbalance_ratio=imbalance,
            icache_miss_rate=icache_miss,
            double_buffer_overlap_est=overlap_est,
            dominant_bottleneck=dom,
            microscope_bottleneck_tag=micro_tag,
            anomalies=anomalies,
            misleading_metric_warnings=warnings,
            recommended_kir_atoms=rec_atom_ids,
            recommended_egir_mutations=list(dict.fromkeys(egir_actions)),
        )
