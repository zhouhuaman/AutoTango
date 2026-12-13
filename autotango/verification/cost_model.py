"""Ascend Analytical Physics CostModel for Pre-Board RSIGenome Performance Ranking.

Calibrated against Ascend 950 (`DAV_3510` / `ascend950pr.json`) & Ascend 910B2 benchmarks:
  - L2-aware effective bandwidth curve (<=128MB L2 read 4.5TB/s, write 4.95TB/s, copy 2.84TB/s;
    >=256MB HBM sustained 1.50TB/s) + HBM read/write contention `max(mte2, mte3) + 0.3*min(mte2, mte3)`
  - Cube 432 TFLOPS FP16/BF16 with `16x16x16` fractal padding & `AxisFold(G->M)` utilization
  - Vector 47 TFLOPS FP16/BF16 (dual-issue RegBase) / 13.5..18.5 TFLOPS FP32 + SFU penalty
  - Software pipeline overlap (`stages=1` serial vs `stages>=2` overlapped) + wave quantization
    + single-wave `1.05..1.6us` floor vs full-grid `6.5us` / multi-kernel `nk * 6.5us` launch tax.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango.evolution.egir import RSIGenome
from autotango.kb.hardware import HardwareSpec, get_hardware_spec


@dataclass
class WorkloadCase:
    """Canonical tensor workload descriptor for analytical roofline & latency prediction."""

    case_id: str
    read_bytes: int
    write_bytes: int
    compute_flops: int
    m_dim: int = 128
    n_dim: int = 128
    k_dim: int = 128
    batch_or_group: int = 1
    row_bytes: int = 1024
    has_sfu_transcendentals: bool = False

    @property
    def working_set_bytes(self) -> int:
        return self.read_bytes + self.write_bytes


@dataclass
class CaseCostEstimate:
    """Analytical pre-board latency & pipeline utilization prediction for one shape."""

    case_id: str
    routed_regime: str
    predicted_us: float
    mte2_time_us: float
    mte3_time_us: float
    gm_combined_us: float
    compute_time_us: float
    launch_floor_us: float
    predicted_pipe_ratios: Dict[str, float]
    effective_bw_gbps: float
    mfu_pct: float
    dominant_pipe: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CostModelEvaluation:
    """Aggregated analytical performance report across Tiny / Mid / Large workloads."""

    op_name: str
    genome_id: str
    arch_id: str
    calibration_factor: float
    geomean_predicted_us: float
    mean_predicted_us: float
    predicted_speedup_vs_baseline: float
    dominant_pipe: str
    cases: List[CaseCostEstimate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["cases"] = [c.to_dict() for c in self.cases]
        return payload


def default_workloads_for_archetype(op_name: str, archetype: str) -> List[WorkloadCase]:
    """Generate 3 calibrated Tiny / Mid / Large representative workloads for an operator."""
    is_sfu = archetype in ("reduction", "attention", "norm_quant")
    if archetype in ("matmul_conv", "attention"):
        return [
            WorkloadCase(
                case_id=f"{op_name}_tiny",
                read_bytes=32 * 1024,
                write_bytes=16 * 1024,
                compute_flops=2 * 4 * 1024 * 512,
                m_dim=4,
                n_dim=1024,
                k_dim=512,
                batch_or_group=16,
                row_bytes=1024,
                has_sfu_transcendentals=is_sfu,
            ),
            WorkloadCase(
                case_id=f"{op_name}_mid",
                read_bytes=12 * 1024 * 1024,
                write_bytes=4 * 1024 * 1024,
                compute_flops=2 * 1024 * 2048 * 2048,
                m_dim=32,
                n_dim=2048,
                k_dim=2048,
                batch_or_group=32,
                row_bytes=4096,
                has_sfu_transcendentals=is_sfu,
            ),
            WorkloadCase(
                case_id=f"{op_name}_large",
                read_bytes=160 * 1024 * 1024,
                write_bytes=64 * 1024 * 1024,
                compute_flops=2 * 4096 * 4096 * 4096,
                m_dim=4096,
                n_dim=4096,
                k_dim=4096,
                batch_or_group=1,
                row_bytes=8192,
                has_sfu_transcendentals=is_sfu,
            ),
        ]

    return [
        WorkloadCase(
            case_id=f"{op_name}_tiny",
            read_bytes=16 * 1024,
            write_bytes=16 * 1024,
            compute_flops=64 * 1024,
            row_bytes=510,  # intentionally non-32B to reward alignment/unaligned-chunk transforms
            has_sfu_transcendentals=is_sfu,
        ),
        WorkloadCase(
            case_id=f"{op_name}_mid",
            read_bytes=16 * 1024 * 1024,
            write_bytes=16 * 1024 * 1024,
            compute_flops=64 * 1024 * 1024,
            row_bytes=2048,
            has_sfu_transcendentals=is_sfu,
        ),
        WorkloadCase(
            case_id=f"{op_name}_large",
            read_bytes=192 * 1024 * 1024,
            write_bytes=128 * 1024 * 1024,
            compute_flops=512 * 1024 * 1024,
            row_bytes=4096,
            has_sfu_transcendentals=is_sfu,
        ),
    ]


class AscendAnalyticalCostModel:
    """Physics-grounded Ascend 950DT / 910B2 analytical latency & pipe-ratio predictor."""

    RW_CONTENTION_ALPHA = 0.30

    def __init__(self, arch: str = "950DT") -> None:
        self.hw: HardwareSpec = get_hardware_spec(arch)
        self.calibration_factor: float = 1.0

    def _l2_aware_read_write_bw_bps(self, ws_bytes: int, l2_policy: str) -> Tuple[float, float]:
        """Compute L2-aware effective read & write bandwidth (Bytes/sec)."""
        l2_knee = self.hw.l2_size_bytes  # 128 MiB on 950DT
        hbm_knee = l2_knee * 2  # 256 MiB transition

        if self.hw.arch_id == "950DT":
            l2_rd, l2_wr = 4.50e12, 4.95e12
            hbm_rd, hbm_wr = 1.50e12, 1.50e12
        else:
            l2_rd, l2_wr = 3.40e12, 3.60e12
            hbm_rd, hbm_wr = 1.45e12, 1.45e12

        if l2_policy == "STREAMING_NO_ALLOC" and ws_bytes <= l2_knee:
            # No-allocate bypasses L2 reuse when working set could have fit
            return hbm_rd * 1.15, hbm_wr * 1.15
        if l2_policy in ("L2_RESIDENT", "L2_DOUBLE_BUFFER") and ws_bytes > hbm_knee:
            # L2 thrashing penalty on huge working set without streaming bypass
            return hbm_rd * 0.88, hbm_wr * 0.88

        if ws_bytes <= l2_knee:
            boost = 1.06 if l2_policy == "L2_DOUBLE_BUFFER" else 1.0
            return l2_rd * boost, l2_wr * boost
        if ws_bytes >= hbm_knee:
            return hbm_rd, hbm_wr

        t = float(ws_bytes - l2_knee) / float(max(1, hbm_knee - l2_knee))
        eff_rd = l2_rd * (1.0 - t) + hbm_rd * t
        eff_wr = l2_wr * (1.0 - t) + hbm_wr * t
        return eff_rd, eff_wr

    def _fractal_utilization(self, m: int, n: int, k: int) -> float:
        def _pad16(x: int) -> float:
            eff = max(1, x)
            return float(eff) / float(((eff + 15) // 16) * 16)

        return max(0.12, _pad16(m) * _pad16(n) * _pad16(k))

    def predict_case(self, genome: RSIGenome, wl: WorkloadCase) -> CaseCostEstimate:
        branch = genome.route_branch_for_bytes(wl.working_set_bytes)
        tm = branch.tiling_memory
        ps = branch.pipeline_sync
        transforms = set(branch.transform_names() + genome.all_transforms())

        # 1. Active core Scaling & Wave Quantization
        is_cube_engine = tm.engine in ("AIC", "MIX_CV")
        phys_cores = self.hw.aic_cores if is_cube_engine else self.hw.aiv_cores
        tile_bytes = max(2048, tm.peak_ub_bytes(1))
        needed_blocks = max(1, (wl.working_set_bytes + tile_bytes - 1) // tile_bytes)
        launched_grid = max(1, min(tm.grid_cap, needed_blocks))

        active_core_frac = min(1.0, float(launched_grid) / float(phys_cores))
        waves = math.ceil(float(launched_grid) / float(phys_cores))
        ideal_waves = float(launched_grid) / float(phys_cores)
        wave_quant_factor = waves / max(0.05, ideal_waves) if launched_grid > phys_cores else 1.0

        # 2. Memory Time (L2-aware + HBM R/W contention + alignment/coalescing)
        rd_bw, wr_bw = self._l2_aware_read_write_bw_bps(wl.working_set_bytes, tm.l2_policy)

        align_eff = 1.0
        if (wl.row_bytes % self.hw.dma_align_bytes != 0) and not (
            genome.router.unaligned_tail_split or "UnalignedRowChunkStream" in transforms
        ):
            align_eff *= 0.52  # 2x double-read penalty on unaligned ragged rows
        if "Coalesced2DTileTranspose(32B)" in transforms or "Coalesced2DTileLoad(32B)" in transforms:
            align_eff = min(1.08, align_eff * 1.12)
        if tm.ub_bank_pad_bytes > 0:
            align_eff = min(1.10, align_eff * 1.05)
        if "L1IBShareResidentPreload" in transforms and is_cube_engine:
            rd_bw *= 1.18  # stationary L1 operand eliminates redundant GM->L1 reloads

        read_vol = wl.read_bytes * (0.55 if "InPlaceAliasElision" in transforms else 1.0)
        write_vol = wl.write_bytes * (0.55 if "InPlaceAliasElision" in transforms else 1.0)
        # Multi-kernel intermediate HBM traffic amplification if nk > 1
        if ps.kernel_launches_nk > 1:
            read_vol = int(read_vol * (1.0 + 0.45 * (ps.kernel_launches_nk - 1)))
            write_vol = int(write_vol * (1.0 + 0.45 * (ps.kernel_launches_nk - 1)))

        bw_scale = max(0.15, active_core_frac) * align_eff
        t_mte2_us = (float(read_vol) / max(1e9, rd_bw * bw_scale)) * 1e6
        t_mte3_us = (float(write_vol) / max(1e9, wr_bw * bw_scale)) * 1e6
        t_gm_us = (
            max(t_mte2_us, t_mte3_us) + self.RW_CONTENTION_ALPHA * min(t_mte2_us, t_mte3_us)
        ) * wave_quant_factor

        # 3. Compute Time (Cube 432 TFLOPS vs Vector 47/18.5 TFLOPS)
        eff_flops = float(wl.compute_flops)
        if "OnlineRescaleCausalPrune" in transforms and genome.archetype == "attention":
            eff_flops *= 0.55  # causal triangle prune halves KV compute

        if is_cube_engine:
            peak_tflops = 432.0 if self.hw.arch_id == "950DT" else 320.0
            m_eff = (
                wl.m_dim * wl.batch_or_group
                if "AxisFold(BatchOrGroup->M)" in transforms
                else wl.m_dim
            )
            util = self._fractal_utilization(m_eff, wl.n_dim, wl.k_dim) * max(0.15, active_core_frac)
            achieved_flops_per_s = peak_tflops * 1e12 * util
        else:
            vec_peak_tflops = (
                (22.0 if tm.l0c_accum_fp32 else 47.0)
                if self.hw.arch_id == "950DT"
                else (12.0 if tm.l0c_accum_fp32 else 24.0)
            )
            sfu_factor = 0.55 if wl.has_sfu_transcendentals else 0.85
            if "AlgebraicStrengthReductionSIMD" in transforms or "ScalarEliminationSIMDVectorize" in transforms:
                sfu_factor = min(0.95, sfu_factor * 1.18)
            achieved_flops_per_s = vec_peak_tflops * 1e12 * sfu_factor * max(0.12, active_core_frac)
            peak_tflops = vec_peak_tflops

        t_comp_us = (eff_flops / max(1e9, achieved_flops_per_s)) * 1e6 * wave_quant_factor

        # 4. Pipeline Overlap & Launch Floor
        if ps.stages >= 2 and needed_blocks >= 2:
            overlap_eff = 0.82 if (ps.pingpong or ps.cv_overlap) else 0.65
            t_body_us = max(t_gm_us, t_comp_us) + (1.0 - overlap_eff) * min(t_gm_us, t_comp_us)
        else:
            t_body_us = t_gm_us + t_comp_us

        if ps.kernel_launches_nk > 1:
            launch_floor = ps.kernel_launches_nk * self.hw.full_grid_launch_tax_us
            total_raw_us = t_body_us + (ps.kernel_launches_nk - 1) * self.hw.full_grid_launch_tax_us
            total_raw_us = max(total_raw_us, launch_floor)
        elif launched_grid <= 8:
            # Calibrated sub-wave floor (1.05..1.60us used as max floor, not additive)
            sub_floor = self.hw.single_wave_launch_floor_us + 0.07 * (launched_grid - 1)
            launch_floor = sub_floor
            total_raw_us = max(t_body_us + 0.35, launch_floor)
        else:
            grid_ratio = float(launched_grid) / float(max(1, self.hw.aiv_cores))
            launch_floor = self.hw.single_wave_launch_floor_us + (
                self.hw.full_grid_launch_tax_us - self.hw.single_wave_launch_floor_us
            ) * min(1.0, grid_ratio)
            total_raw_us = max(t_body_us + 0.6, launch_floor)

        pred_us = round(total_raw_us * self.calibration_factor, 3)

        # Predicted pipe ratios for pre-board causal diagnostics
        denom = max(1e-6, pred_us)
        mte2_r = round(min(0.98, t_mte2_us / denom), 3)
        mte3_r = round(min(0.98, t_mte3_us / denom), 3)
        cube_r = round(min(0.98, t_comp_us / denom), 3) if is_cube_engine else 0.0
        vec_r = round(min(0.98, (t_comp_us * 0.22 if is_cube_engine else t_comp_us) / denom), 3)
        launch_r = round(max(0.0, 1.0 - min(1.0, t_body_us / denom)), 3)

        ratios = {
            "mte2_ratio": mte2_r,
            "mte3_ratio": mte3_r,
            "aic_mac_ratio": cube_r,
            "aiv_vec_ratio": vec_r,
            "launch_overhead_ratio": launch_r,
        }
        dom_pipe = max(ratios.items(), key=lambda kv: kv[1])[0]
        eff_bw_gbps = round((float(read_vol + write_vol) / (denom * 1e-6)) / 1e9, 2)
        mfu = round(min(99.0, ((eff_flops / (denom * 1e-6)) / (peak_tflops * 1e12)) * 100.0), 2)

        return CaseCostEstimate(
            case_id=wl.case_id,
            routed_regime=branch.regime_name,
            predicted_us=pred_us,
            mte2_time_us=round(t_mte2_us, 3),
            mte3_time_us=round(t_mte3_us, 3),
            gm_combined_us=round(t_gm_us, 3),
            compute_time_us=round(t_comp_us, 3),
            launch_floor_us=round(launch_floor, 3),
            predicted_pipe_ratios=ratios,
            effective_bw_gbps=eff_bw_gbps,
            mfu_pct=mfu,
            dominant_pipe=dom_pipe,
        )

    def evaluate_genome(
        self,
        genome: RSIGenome,
        workloads: Optional[Sequence[WorkloadCase]] = None,
        baseline_genome: Optional[RSIGenome] = None,
    ) -> CostModelEvaluation:
        wls = list(workloads) if workloads else default_workloads_for_archetype(genome.op_name, genome.archetype)
        estimates = [self.predict_case(genome, w) for w in wls]

        log_sum = sum(math.log(max(0.05, e.predicted_us)) for e in estimates)
        geomean_us = round(math.exp(log_sum / max(1, len(estimates))), 3)
        mean_us = round(sum(e.predicted_us for e in estimates) / max(1, len(estimates)), 3)

        speedup = 1.0
        if baseline_genome is not None:
            base_ests = [self.predict_case(baseline_genome, w) for w in wls]
            base_geomean = math.exp(
                sum(math.log(max(0.05, b.predicted_us)) for b in base_ests) / max(1, len(base_ests))
            )
            speedup = round(base_geomean / max(0.05, geomean_us), 4)

        pipe_counts: Dict[str, int] = {}
        for e in estimates:
            pipe_counts[e.dominant_pipe] = pipe_counts.get(e.dominant_pipe, 0) + 1
        dom_overall = max(pipe_counts.items(), key=lambda kv: kv[1])[0]

        return CostModelEvaluation(
            op_name=genome.op_name,
            genome_id=genome.genome_id,
            arch_id=self.hw.arch_id,
            calibration_factor=round(self.calibration_factor, 4),
            geomean_predicted_us=geomean_us,
            mean_predicted_us=mean_us,
            predicted_speedup_vs_baseline=speedup,
            dominant_pipe=dom_overall,
            cases=estimates,
        )

    def calibrate_from_msprof(self, measured_us: float, predicted_us: float) -> float:
        """Online EMA calibration from real on-board `msprof` task duration."""
        if measured_us > 0 and predicted_us > 0:
            obs_ratio = max(0.4, min(2.8, measured_us / predicted_us))
            self.calibration_factor = round(0.65 * self.calibration_factor + 0.35 * obs_ratio, 4)
        return self.calibration_factor
