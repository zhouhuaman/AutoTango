"""Hardware Specification Models & Registry for Ascend NPU Architectures."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HardwareSpec:
    """Physical architectural invariants of an Ascend NPU target."""

    arch_id: str
    display_name: str
    bishengir_target: str
    aic_cores: int
    aiv_cores: int
    core_ratio_aic_to_aiv: Tuple[int, int]
    ub_size_kb: int
    l1_size_kb: int
    l0a_size_kb: int
    l0b_size_kb: int
    l0c_size_kb: int
    l2_size_mb: int
    dma_align_bytes: int
    cacheline_bytes: int
    single_wave_launch_floor_us: float
    full_grid_launch_tax_us: float
    simdvf_thread_stack_cap_kb: float
    supports_cv_async_pipe: bool
    supports_tla_regbase: bool
    hbm_peak_bw_gbps: float
    cube_fp16_tflops: float

    @property
    def ub_size_bytes(self) -> int:
        return self.ub_size_kb * 1024

    @property
    def l1_size_bytes(self) -> int:
        return self.l1_size_kb * 1024

    @property
    def l2_size_bytes(self) -> int:
        return self.l2_size_mb * 1024 * 1024

    def max_safe_ub_tile_bytes(self, multi_buffer: int = 2, reserve_kb: int = 16) -> int:
        """Compute maximum safe per-stage UB tile budget aligned to dma_align_bytes."""
        usable_kb = max(16, self.ub_size_kb - reserve_kb)
        raw_bytes = (usable_kb * 1024) // max(1, multi_buffer)
        return (raw_bytes // self.dma_align_bytes) * self.dma_align_bytes

    def recommend_subwave_grid(self, total_bytes: int, min_bytes_per_core: int = 4096) -> int:
        """Recommend dynamic sub-wave AIV grid count to pierce full-grid launch tax."""
        if total_bytes <= 0:
            return 1
        if total_bytes <= 65536:
            max_subwave = min(8, self.aiv_cores)
            needed = max(1, (total_bytes + min_bytes_per_core - 1) // min_bytes_per_core)
            return min(max_subwave, needed)
        needed = max(1, (total_bytes + (min_bytes_per_core * 4) - 1) // (min_bytes_per_core * 4))
        return min(self.aiv_cores, needed)

    def is_dma_aligned(self, row_bytes: int) -> bool:
        return row_bytes > 0 and (row_bytes % self.dma_align_bytes == 0)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


ASCEND_950DT = HardwareSpec(
    arch_id="950DT",
    display_name="Ascend 950DT (A5 RegBase / 32 AIC + 64 AIV)",
    bishengir_target="Ascend950DT_9582",
    aic_cores=32,
    aiv_cores=64,
    core_ratio_aic_to_aiv=(1, 2),
    ub_size_kb=248,
    l1_size_kb=512,
    l0a_size_kb=64,
    l0b_size_kb=64,
    l0c_size_kb=256,
    l2_size_mb=128,
    dma_align_bytes=32,
    cacheline_bytes=64,
    single_wave_launch_floor_us=1.05,
    full_grid_launch_tax_us=6.50,
    simdvf_thread_stack_cap_kb=6.0,
    supports_cv_async_pipe=True,
    supports_tla_regbase=True,
    hbm_peak_bw_gbps=1600.0,
    cube_fp16_tflops=400.0,
)

ASCEND_910B2 = HardwareSpec(
    arch_id="910B2",
    display_name="Ascend 910B2 (A2/A3 / 24 AIC + 48 AIV)",
    bishengir_target="Ascend910B2",
    aic_cores=24,
    aiv_cores=48,
    core_ratio_aic_to_aiv=(1, 2),
    ub_size_kb=192,
    l1_size_kb=512,
    l0a_size_kb=64,
    l0b_size_kb=64,
    l0c_size_kb=128,
    l2_size_mb=192,
    dma_align_bytes=32,
    cacheline_bytes=64,
    single_wave_launch_floor_us=2.20,
    full_grid_launch_tax_us=8.50,
    simdvf_thread_stack_cap_kb=4.0,
    supports_cv_async_pipe=True,
    supports_tla_regbase=False,
    hbm_peak_bw_gbps=1600.0,
    cube_fp16_tflops=320.0,
)

HARDWARE_REGISTRY: Dict[str, HardwareSpec] = {
    "950DT": ASCEND_950DT,
    "ASCEND950DT": ASCEND_950DT,
    "ASCEND950DT_9582": ASCEND_950DT,
    "910B2": ASCEND_910B2,
    "ASCEND910B2": ASCEND_910B2,
    "ASCEND910_9382": ASCEND_910B2,
}


def get_hardware_spec(arch: str = "950DT") -> HardwareSpec:
    """Resolve hardware specification by short ID or BiShengIR target name."""
    key = arch.strip().upper()
    if key not in HARDWARE_REGISTRY:
        supported = sorted({spec.arch_id for spec in HARDWARE_REGISTRY.values()})
        raise KeyError(f"Unsupported Ascend architecture '{arch}'. Supported: {supported}")
    return HARDWARE_REGISTRY[key]


def list_supported_hardware() -> List[HardwareSpec]:
    return [ASCEND_950DT, ASCEND_910B2]
