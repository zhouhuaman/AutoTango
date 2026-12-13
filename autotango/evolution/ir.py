"""Language-Agnostic Canonical Schedule IR & Schedule Genetic Operators."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango.kb.genes import BaseGene
from autotango.kb.hardware import HardwareSpec

REGIME_TINY = "Tiny_SubWave"
REGIME_MID = "Mid_L2_Resident"
REGIME_LARGE = "Large_Streaming_Cube"


@dataclass
class RegimeSpec:
    """Hardware-aware schedule parameters for a specific tensor payload regime."""

    regime_name: str
    byte_range: Tuple[int, int]
    engine: str  # "AIV" | "AIC" | "MIX_CV"
    grid_policy: str  # "dynamic_subwave" | "wave_aligned_aiv" | "persistent_mix_cv"
    max_grid: int
    tile_sizes: Tuple[int, ...]
    ub_occupancy_ratio: float
    pipeline_stages: int
    l2_cache_policy: str  # "L2_RESIDENT" | "L2_DOUBLE_BUFFER" | "STREAMING_NO_ALLOC"
    tail_strategy: str  # "single_pass_clamped" | "exact_main_plus_masked_tail"
    accum_dtype: str = "fp32"
    zero_init_output: bool = True

    def estimated_ub_bytes(self) -> int:
        elem_bytes = 4 if self.accum_dtype == "fp32" else 2
        if self.engine in ("AIC", "MIX_CV") and len(self.tile_sizes) == 3:
            # For Cube MIX_CV (BM, BN, BK): A/B tiles reside in 512KB L1; AIV UB holds (BM, BN) epilogue tile
            bm, bn, _ = self.tile_sizes
            return bm * bn * elem_bytes
        tile_elems = 1
        for dim in self.tile_sizes:
            tile_elems *= max(1, dim)
        return tile_elems * elem_bytes * max(1, self.pipeline_stages)

    def estimated_l1_bytes(self) -> int:
        if self.engine in ("AIC", "MIX_CV") and len(self.tile_sizes) == 3:
            bm, bn, bk = self.tile_sizes
            return (bm * bk + bk * bn) * 2 * max(1, self.pipeline_stages)
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime_name": self.regime_name,
            "byte_range": [self.byte_range[0], self.byte_range[1]],
            "engine": self.engine,
            "grid_policy": self.grid_policy,
            "max_grid": self.max_grid,
            "tile_sizes": list(self.tile_sizes),
            "ub_occupancy_ratio": round(self.ub_occupancy_ratio, 3),
            "pipeline_stages": self.pipeline_stages,
            "l2_cache_policy": self.l2_cache_policy,
            "tail_strategy": self.tail_strategy,
            "accum_dtype": self.accum_dtype,
            "zero_init_output": self.zero_init_output,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegimeSpec":
        br = data.get("byte_range", [0, 65536])
        return cls(
            regime_name=str(data["regime_name"]),
            byte_range=(int(br[0]), int(br[1])),
            engine=str(data.get("engine", "AIV")),
            grid_policy=str(data.get("grid_policy", "wave_aligned_aiv")),
            max_grid=int(data.get("max_grid", 64)),
            tile_sizes=tuple(int(x) for x in data.get("tile_sizes", [1024])),
            ub_occupancy_ratio=float(data.get("ub_occupancy_ratio", 0.5)),
            pipeline_stages=int(data.get("pipeline_stages", 2)),
            l2_cache_policy=str(data.get("l2_cache_policy", "L2_RESIDENT")),
            tail_strategy=str(data.get("tail_strategy", "exact_main_plus_masked_tail")),
            accum_dtype=str(data.get("accum_dtype", "fp32")),
            zero_init_output=bool(data.get("zero_init_output", True)),
        )


@dataclass
class MultiRegimeDispatchPlan:
    """Host-level dynamic dispatch across Tiny / Mid / Large shape intervals."""

    tiny_threshold_bytes: int
    large_threshold_bytes: int
    regimes: List[RegimeSpec]
    unaligned_row_fallback: bool = True
    zero_extent_early_exit: bool = True

    def get_regime(self, name: str) -> RegimeSpec:
        for r in self.regimes:
            if r.regime_name == name:
                return r
        raise KeyError(f"Regime '{name}' not found in dispatch plan.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tiny_threshold_bytes": self.tiny_threshold_bytes,
            "large_threshold_bytes": self.large_threshold_bytes,
            "unaligned_row_fallback": self.unaligned_row_fallback,
            "zero_extent_early_exit": self.zero_extent_early_exit,
            "regimes": [r.to_dict() for r in self.regimes],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiRegimeDispatchPlan":
        return cls(
            tiny_threshold_bytes=int(data.get("tiny_threshold_bytes", 65536)),
            large_threshold_bytes=int(data.get("large_threshold_bytes", 50331648)),
            regimes=[RegimeSpec.from_dict(r) for r in data.get("regimes", [])],
            unaligned_row_fallback=bool(data.get("unaligned_row_fallback", True)),
            zero_extent_early_exit=bool(data.get("zero_extent_early_exit", True)),
        )


@dataclass
class CanonicalScheduleIR:
    """Language-agnostic schedule ontology projected onto TileLang, Triton, or AscendNPU-IR."""

    op_name: str
    archetype: str
    arch_id: str
    single_launch_fused: bool
    inplace_elision: bool
    dispatch_plan: MultiRegimeDispatchPlan
    selected_genes: List[str] = field(default_factory=list)
    guard_genes: List[str] = field(default_factory=list)
    schedule_primitives: List[str] = field(default_factory=list)
    parent_hash: Optional[str] = None
    generation: int = 0

    def compute_hash(self) -> str:
        """Compute deterministic 16-hex SHA-256 fingerprint of the canonical schedule."""
        canonical_payload = {
            "op_name": self.op_name,
            "archetype": self.archetype,
            "arch_id": self.arch_id,
            "single_launch_fused": self.single_launch_fused,
            "inplace_elision": self.inplace_elision,
            "dispatch_plan": self.dispatch_plan.to_dict(),
            "selected_genes": sorted(self.selected_genes),
            "guard_genes": sorted(self.guard_genes),
        }
        digest = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return digest[:16]

    def clone(self) -> "CanonicalScheduleIR":
        cloned = copy.deepcopy(self)
        cloned.parent_hash = self.compute_hash()
        cloned.generation = self.generation + 1
        return cloned

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ir_hash": self.compute_hash(),
            "parent_hash": self.parent_hash,
            "generation": self.generation,
            "op_name": self.op_name,
            "archetype": self.archetype,
            "arch_id": self.arch_id,
            "single_launch_fused": self.single_launch_fused,
            "inplace_elision": self.inplace_elision,
            "selected_genes": list(self.selected_genes),
            "guard_genes": list(self.guard_genes),
            "schedule_primitives": list(self.schedule_primitives),
            "dispatch_plan": self.dispatch_plan.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CanonicalScheduleIR":
        return cls(
            op_name=str(data["op_name"]),
            archetype=str(data.get("archetype", "elementwise")),
            arch_id=str(data.get("arch_id", "950DT")),
            single_launch_fused=bool(data.get("single_launch_fused", True)),
            inplace_elision=bool(data.get("inplace_elision", False)),
            dispatch_plan=MultiRegimeDispatchPlan.from_dict(data["dispatch_plan"]),
            selected_genes=list(data.get("selected_genes", [])),
            guard_genes=list(data.get("guard_genes", [])),
            schedule_primitives=list(data.get("schedule_primitives", [])),
            parent_hash=data.get("parent_hash"),
            generation=int(data.get("generation", 0)),
        )


def build_canonical_schedule_ir(
    op_name: str,
    archetype: str,
    hw: HardwareSpec,
    selected_genes: Sequence[BaseGene],
    guard_genes: Sequence[BaseGene],
    allow_inplace: bool = False,
    parent_hash: Optional[str] = None,
    generation: int = 0,
) -> CanonicalScheduleIR:
    """Synthesize a hardware-verified CanonicalScheduleIR from selected RSI genes."""
    gene_ids = [g.gene_id for g in selected_genes]
    guard_ids = [g.gene_id for g in guard_genes]

    primitives: List[str] = []
    for g in list(selected_genes) + list(guard_genes):
        for p in g.schedule_primitives:
            if p not in primitives:
                primitives.append(p)

    has_subwave = "G01_SUBWAVE_DYNAMIC_LOW_GRID" in gene_ids
    has_fusion = "G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION" in gene_ids
    has_inplace = allow_inplace and ("G03_CONTRACT_INPLACE_2N_ELISION" in gene_ids)
    has_multibuf = "G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER" in gene_ids
    has_cube = "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE" in gene_ids or archetype == "matmul_conv"
    has_odd_stride = "G13_ODD_PRIME_STRIDE_NO_DOUBLE_READ" in gene_ids
    zero_init = "AP01_DIRTY_OUTPUT_BUFFER_ACROSS_INVOCATIONS" in guard_ids or True

    tiny_max_grid = min(8, hw.aiv_cores) if has_subwave else min(16, hw.aiv_cores)
    tiny_spec = RegimeSpec(
        regime_name=REGIME_TINY,
        byte_range=(0, 65536),
        engine="AIV",
        grid_policy="dynamic_subwave",
        max_grid=tiny_max_grid,
        tile_sizes=(1024,),
        ub_occupancy_ratio=0.35,
        pipeline_stages=1,
        l2_cache_policy="L2_RESIDENT",
        tail_strategy="single_pass_clamped",
        accum_dtype="fp32",
        zero_init_output=zero_init,
    )

    mid_stages = 2 if has_multibuf else 1
    mid_tile = (2048,) if hw.ub_size_kb >= 240 else (1024,)
    if archetype in ("matmul_conv", "attention") and has_cube:
        mid_engine = "MIX_CV"
        mid_grid = hw.aic_cores
        mid_tile = (128, 128, 64)
    else:
        mid_engine = "AIV"
        mid_grid = hw.aiv_cores

    mid_spec = RegimeSpec(
        regime_name=REGIME_MID,
        byte_range=(65537, 48 * 1024 * 1024),
        engine=mid_engine,
        grid_policy="persistent_mix_cv" if mid_engine == "MIX_CV" else "wave_aligned_aiv",
        max_grid=mid_grid,
        tile_sizes=mid_tile,
        ub_occupancy_ratio=0.68,
        pipeline_stages=mid_stages,
        l2_cache_policy="L2_DOUBLE_BUFFER" if hw.l2_size_mb >= 128 else "L2_RESIDENT",
        tail_strategy="exact_main_plus_masked_tail",
        accum_dtype="fp32",
        zero_init_output=zero_init,
    )

    large_engine = "MIX_CV" if has_cube else "AIV"
    large_grid = hw.aic_cores if has_cube else hw.aiv_cores
    large_tile = (128, 256, 64) if has_cube else (4096,)
    large_spec = RegimeSpec(
        regime_name=REGIME_LARGE,
        byte_range=(48 * 1024 * 1024 + 1, (1 << 40)),
        engine=large_engine,
        grid_policy="persistent_mix_cv" if has_cube else "wave_aligned_aiv",
        max_grid=large_grid,
        tile_sizes=large_tile,
        ub_occupancy_ratio=0.76,
        pipeline_stages=2,
        l2_cache_policy="STREAMING_NO_ALLOC",
        tail_strategy="exact_main_plus_masked_tail",
        accum_dtype="fp32",
        zero_init_output=zero_init,
    )

    plan = MultiRegimeDispatchPlan(
        tiny_threshold_bytes=65536,
        large_threshold_bytes=48 * 1024 * 1024,
        regimes=[tiny_spec, mid_spec, large_spec],
        unaligned_row_fallback=has_odd_stride or True,
        zero_extent_early_exit=True,
    )

    return CanonicalScheduleIR(
        op_name=op_name,
        archetype=archetype,
        arch_id=hw.arch_id,
        single_launch_fused=has_fusion or True,
        inplace_elision=has_inplace,
        dispatch_plan=plan,
        selected_genes=gene_ids,
        guard_genes=guard_ids,
        schedule_primitives=primitives,
        parent_hash=parent_hash,
        generation=generation,
    )


# =========================================================================
# Schedule Genetic Mutation & Crossover Operators
# =========================================================================

def mutate_grid_wave(ir: CanonicalScheduleIR, hw: HardwareSpec, factor: float = 0.5) -> CanonicalScheduleIR:
    """Mutate sub-wave and full-wave grid counts along physical AIV/AIC wave quanta."""
    child = ir.clone()
    tiny = child.dispatch_plan.get_regime(REGIME_TINY)
    tiny.max_grid = max(1, min(16, int(round(tiny.max_grid * factor))))
    mid = child.dispatch_plan.get_regime(REGIME_MID)
    core_quantum = hw.aic_cores if mid.engine in ("AIC", "MIX_CV") else hw.aiv_cores
    if factor > 1.0:
        mid.max_grid = min(core_quantum * 2, mid.max_grid + core_quantum // 2)
    else:
        mid.max_grid = max(core_quantum // 4, mid.max_grid // 2)
    return child


def mutate_ub_tiling_ratio(
    ir: CanonicalScheduleIR,
    hw: HardwareSpec,
    target_ratio: float = 0.78,
) -> CanonicalScheduleIR:
    """Mutate UB occupancy ratio and tile sizes while respecting AP04 <=88% UB safety cap."""
    safe_ratio = max(0.25, min(0.85, target_ratio))
    child = ir.clone()
    mid = child.dispatch_plan.get_regime(REGIME_MID)
    scale = safe_ratio / max(0.2, mid.ub_occupancy_ratio)
    mid.ub_occupancy_ratio = round(safe_ratio, 3)
    if len(mid.tile_sizes) == 1:
        raw = int(mid.tile_sizes[0] * scale)
        aligned = max(256, min(8192, (raw // 128) * 128))
        # Ensure multi-buffered FP32 UB budget <= 220KB on 950DT (or 88% of UB)
        max_elems = int(hw.ub_size_bytes * 0.85) // (4 * max(1, mid.pipeline_stages))
        mid.tile_sizes = (min(aligned, (max_elems // 128) * 128),)
    return child


def mutate_pipeline_depth(ir: CanonicalScheduleIR, hw: HardwareSpec, stages: int = 2) -> CanonicalScheduleIR:
    """Mutate MTE2-Compute-MTE3 software pipeline depth (1=serial, 2=ping-pong, 3=triple)."""
    clamped_stages = max(1, min(3, stages))
    child = ir.clone()
    for name in (REGIME_MID, REGIME_LARGE):
        reg = child.dispatch_plan.get_regime(name)
        reg.pipeline_stages = clamped_stages
        # Shrink 1D tile if triple-buffering would exceed 85% UB
        if len(reg.tile_sizes) == 1 and reg.estimated_ub_bytes() > int(hw.ub_size_bytes * 0.85):
            reg.tile_sizes = (max(256, reg.tile_sizes[0] // 2),)
    return child


def mutate_engine_aiv_to_aic(ir: CanonicalScheduleIR, hw: HardwareSpec) -> CanonicalScheduleIR:
    """Switch Mid/Large regimes from pure AIV SIMD to MIX_CV (32-AIC Cube + 64-AIV epilogue)."""
    child = ir.clone()
    for name in (REGIME_MID, REGIME_LARGE):
        reg = child.dispatch_plan.get_regime(name)
        if reg.engine == "AIV":
            reg.engine = "MIX_CV" if hw.supports_cv_async_pipe else "AIC"
            reg.grid_policy = "persistent_mix_cv"
            reg.max_grid = hw.aic_cores
            reg.tile_sizes = (128, 128, 64)
        else:
            reg.engine = "AIV"
            reg.grid_policy = "wave_aligned_aiv"
            reg.max_grid = hw.aiv_cores
            reg.tile_sizes = (2048,)
    if "G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE" not in child.selected_genes:
        child.selected_genes.append("G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE")
    return child


def splice_multi_regime_dispatch(
    tiny_donor: CanonicalScheduleIR,
    bulk_donor: CanonicalScheduleIR,
) -> CanonicalScheduleIR:
    """Crossover operator splicing Tiny_SubWave specialist with Mid/Large throughput specialist."""
    child = bulk_donor.clone()
    donor_tiny = copy.deepcopy(tiny_donor.dispatch_plan.get_regime(REGIME_TINY))
    new_regimes = [
        donor_tiny if r.regime_name == REGIME_TINY else copy.deepcopy(r)
        for r in child.dispatch_plan.regimes
    ]
    child.dispatch_plan.regimes = new_regimes
    merged_genes = list(dict.fromkeys(tiny_donor.selected_genes + bulk_donor.selected_genes))
    child.selected_genes = merged_genes
    return child
