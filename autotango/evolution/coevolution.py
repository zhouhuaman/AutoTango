"""BiShengIR (AscendNPU-IR) Schedule IR x Compiler Pass Two-Level Co-Evolution Engine."""
from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from autotango.evolution.ir import (
    REGIME_MID,
    REGIME_TINY,
    CanonicalScheduleIR,
    mutate_engine_aiv_to_aic,
    mutate_grid_wave,
    mutate_pipeline_depth,
    mutate_ub_tiling_ratio,
)
from autotango.kb.hardware import HardwareSpec


@dataclass
class PassChromosome:
    """Evolvable BiShengIR (`bishengir-compile` + `bishengir-opt`) compiler pass chromosome.

    Grounded directly in AscendNPU-IR `bishengir/include/bishengir/Tools/bishengir-compile/Options.td`.
    """

    enable_hfusion_compile: bool = True
    enable_hivm_compile: bool = True
    enable_auto_multi_buffer: bool = True
    limit_auto_multi_buffer_only_for_local_buffer: bool = True
    enable_tla_mode: bool = True
    enable_tla_cv_pipelining: bool = False
    enable_hivm_graph_sync_solver: bool = True
    enable_hivm_unit_flag_sync: bool = True
    enable_hivm_cross_core_gss: bool = False
    disable_auto_inject_block_sync: bool = False
    enable_ops_reorder: bool = True
    enable_loop_invariant_promotion: bool = True
    enable_vf_unroll_and_forward: bool = True
    enable_layout_optimization: bool = True
    enable_fast_div: bool = False
    fuse_reduction_into_loop: bool = True
    hivm_auto_blockify_loop: bool = True
    hfusion_max_horizontal_fusion_size: int = 4
    hfusion_max_buffer_count_tuning: int = 4
    cube_tiling_tuning: Tuple[int, int, int] = (128, 128, 64)
    tile_mix_cube_loop: int = 2
    tile_mix_vector_loop: int = 2

    @classmethod
    def from_schedule_ir(cls, ir: CanonicalScheduleIR, hw: HardwareSpec) -> "PassChromosome":
        mid = ir.dispatch_plan.get_regime(REGIME_MID)
        is_mix_cv = mid.engine in ("AIC", "MIX_CV")
        genes = set(ir.selected_genes)
        return cls(
            enable_hfusion_compile=True,
            enable_hivm_compile=True,
            enable_auto_multi_buffer=(mid.pipeline_stages >= 2),
            limit_auto_multi_buffer_only_for_local_buffer=True,
            enable_tla_mode=hw.supports_tla_regbase,
            enable_tla_cv_pipelining=(hw.supports_tla_regbase and is_mix_cv),
            enable_hivm_graph_sync_solver=True,
            enable_hivm_unit_flag_sync=(mid.pipeline_stages >= 2),
            enable_hivm_cross_core_gss=("G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION" in genes),
            disable_auto_inject_block_sync=("G07_HALO_ZERO_BARRIER_DECOUPLED_SIMD" in genes),
            enable_ops_reorder=True,
            enable_loop_invariant_promotion=("G05_UB_MULTI_ITER_REGISTER_PERSISTENCE" in genes or True),
            enable_vf_unroll_and_forward=True,
            enable_layout_optimization=("G09_COALESCED_2D_TILE_TRANSPOSE_UB" in genes or is_mix_cv),
            enable_fast_div=("G12_ALGORITHMIC_STRENGTH_REDUCTION_BINARY_SIMD" in genes),
            fuse_reduction_into_loop=(
                ir.archetype in ("reduction", "norm_quant", "attention")
                or "G10_ONLINE_TILED_SOFTMAX_LOGSUMEXP" in genes
            ),
            hivm_auto_blockify_loop=True,
            hfusion_max_horizontal_fusion_size=8 if ir.single_launch_fused else 4,
            hfusion_max_buffer_count_tuning=4 if hw.ub_size_kb >= 240 else 2,
            cube_tiling_tuning=(
                (mid.tile_sizes[0], mid.tile_sizes[1], mid.tile_sizes[2])
                if len(mid.tile_sizes) == 3
                else (128, 128, 64)
            ),
            tile_mix_cube_loop=2 if is_mix_cv else 1,
            tile_mix_vector_loop=2,
        )

    def to_bishengir_compile_flags(self, hw: HardwareSpec, block_dim: int) -> List[str]:
        flags = [
            f"--target={hw.bishengir_target}",
            f"--block-dim={block_dim}",
            f"--enable-hfusion-compile={'true' if self.enable_hfusion_compile else 'false'}",
            f"--enable-hivm-compile={'true' if self.enable_hivm_compile else 'false'}",
            f"--enable-auto-multi-buffer={'true' if self.enable_auto_multi_buffer else 'false'}",
            (
                "--limit-auto-multi-buffer-only-for-local-buffer="
                f"{'true' if self.limit_auto_multi_buffer_only_for_local_buffer else 'false'}"
            ),
            f"--enable-hivm-graph-sync-solver={'true' if self.enable_hivm_graph_sync_solver else 'false'}",
            f"--enable-hivm-unit-flag-sync={'true' if self.enable_hivm_unit_flag_sync else 'false'}",
            f"--enable-ops-reorder={'true' if self.enable_ops_reorder else 'false'}",
            f"--enable-loop-invariant-promotion={'true' if self.enable_loop_invariant_promotion else 'false'}",
            f"--enable-vf-unroll-and-forward={'true' if self.enable_vf_unroll_and_forward else 'false'}",
            f"--hfusion-max-horizontal-fusion-size={self.hfusion_max_horizontal_fusion_size}",
            f"--hfusion-max-buffer-count-tuning={self.hfusion_max_buffer_count_tuning}",
        ]
        if hw.supports_tla_regbase and self.enable_tla_mode:
            flags.append("--enable-tla-mode=true")
            if self.enable_tla_cv_pipelining:
                flags.append("--enable-tla-cv-pipelining=true")
        if self.enable_hivm_cross_core_gss:
            flags.append("--enable-hivm-cross-core-gss=true")
        if self.disable_auto_inject_block_sync:
            flags.append("--disable-auto-inject-block-sync=true")
        if self.enable_layout_optimization:
            flags.append("--enable-layout-optimization=true")
        if self.enable_fast_div:
            flags.append("--enable-fast-div=true")
        m, n, k = self.cube_tiling_tuning
        flags.append(f"--cube-tiling-tuning={m},{n},{k}")
        return flags

    def to_bishengir_opt_pipeline(self) -> List[str]:
        passes: List[str] = []
        if self.fuse_reduction_into_loop:
            passes.append("--fuse-reduction-into-loop")
        if self.hivm_auto_blockify_loop:
            passes.append("--hivm-auto-blockify-loop")
        passes.append(
            f"--tile-cube-vector-loop=tile-mix-cube-loop={self.tile_mix_cube_loop} "
            f"tile-mix-vector-loop={self.tile_mix_vector_loop}"
        )
        passes.extend(["--hivm-infer-func-core-type", "--hivm-split-mix-kernel"])
        return passes

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cube_tiling_tuning"] = list(self.cube_tiling_tuning)
        return d


@dataclass
class CoEvoIndividual:
    """Joint Schedule-IR x BiShengIR-Compiler-Pass individual."""

    schedule_ir: CanonicalScheduleIR
    pass_chromosome: PassChromosome
    synergy_fitness: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "synergy_fitness": round(self.synergy_fitness, 4),
            "ir_hash": self.schedule_ir.compute_hash(),
            "schedule_ir": self.schedule_ir.to_dict(),
            "pass_chromosome": self.pass_chromosome.to_dict(),
            "notes": list(self.notes),
        }


class BiShengIRCoEvolutionEngine:
    """Two-level co-evolutionary optimizer aligning Schedule IR with BiShengIR Pass Pipeline."""

    CUBE_TILING_POOL: Tuple[Tuple[int, int, int], ...] = (
        (64, 128, 64),
        (128, 128, 64),
        (128, 256, 64),
        (256, 128, 32),
    )

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def evaluate_synergy(
        self,
        ind: CoEvoIndividual,
        hw: HardwareSpec,
        active_bottlenecks: Sequence[str],
    ) -> float:
        """Compute physical Schedule x Compiler Pass synergy fitness (higher is better)."""
        ir = ind.schedule_ir
        pc = ind.pass_chromosome
        b_set = set(active_bottlenecks)
        mid = ir.dispatch_plan.get_regime(REGIME_MID)
        tiny = ir.dispatch_plan.get_regime(REGIME_TINY)

        fitness = 1.0
        notes: List[str] = []

        # 1. Hardware legality check: A5_ONLY TLA flags illegal on 910B2 (A3)
        if not hw.supports_tla_regbase and (pc.enable_tla_mode or pc.enable_tla_cv_pipelining):
            fitness -= 0.65
            notes.append("PENALTY: A5_ONLY TLA pass enabled on non-regbase architecture")

        # 2. UB capacity conflict: manual 3-stage IR + compiler auto-multi-buffer => 2x3 UB explosion!
        effective_ub_bytes = mid.estimated_ub_bytes() * (
            2 if (pc.enable_auto_multi_buffer and mid.pipeline_stages >= 3) else 1
        )
        if effective_ub_bytes > int(hw.ub_size_bytes * 0.88):
            fitness -= 0.55
            notes.append("PENALTY: IR stages x auto-multi-buffer exceeds 88% UB ceiling")
        elif mid.pipeline_stages == 2 and pc.enable_auto_multi_buffer and pc.enable_hivm_unit_flag_sync:
            fitness += 0.28
            notes.append("SYNERGY: 2-stage UB ping-pong + HIVM unit-flag hardware sync")

        # 3. Cube MIX_CV + TLA CV Pipelining + Cube tiling alignment
        if mid.engine == "MIX_CV":
            if hw.supports_tla_regbase and pc.enable_tla_mode and pc.enable_tla_cv_pipelining:
                fitness += 0.34
                notes.append("SYNERGY: MIX_CV 1:2 AIC:AIV + A5 native TLA CV preload pipelining")
            if "CUBE_OFFLOAD_CANDIDATE" in b_set:
                fitness += 0.25
        else:
            if pc.enable_tla_cv_pipelining:
                fitness -= 0.15
                notes.append("WASTE: CV pipelining enabled on pure AIV vector schedule")

        # 4. Launch tax piercing synergy
        if "LAUNCH_TAX_BOUND" in b_set and tiny.max_grid <= 8:
            fitness += 0.22
            if pc.disable_auto_inject_block_sync:
                fitness += 0.08

        # 5. Multi-kernel fusion + HFusion horizontal fusion + Cross-Core GSS
        if "MULTI_KERNEL_CHAIN" in b_set and ir.single_launch_fused:
            if pc.hfusion_max_horizontal_fusion_size >= 6 and pc.enable_hivm_cross_core_gss:
                fitness += 0.26
                notes.append("SYNERGY: Single-launch DAG + HFusion horizontal fusion + CrossCore GSS")

        # 6. Reduction loop fusion synergy
        if ir.archetype in ("reduction", "norm_quant", "attention") and pc.fuse_reduction_into_loop:
            fitness += 0.18

        ind.synergy_fitness = round(max(0.01, fitness), 4)
        ind.notes = notes
        return ind.synergy_fitness

    def mutate_individual(self, ind: CoEvoIndividual, hw: HardwareSpec) -> CoEvoIndividual:
        new_ir = ind.schedule_ir.clone()
        new_pc = copy.deepcopy(ind.pass_chromosome)

        choice = self._rng.randint(0, 5)
        if choice == 0:
            new_ir = mutate_pipeline_depth(new_ir, hw, stages=self._rng.choice([1, 2, 3]))
            new_pc.enable_auto_multi_buffer = (
                new_ir.dispatch_plan.get_regime(REGIME_MID).pipeline_stages <= 2
            )
        elif choice == 1:
            new_ir = mutate_ub_tiling_ratio(new_ir, hw, target_ratio=self._rng.choice([0.55, 0.70, 0.80]))
            new_pc.hfusion_max_buffer_count_tuning = self._rng.choice([2, 4, 6])
        elif choice == 2:
            new_ir = mutate_grid_wave(new_ir, hw, factor=self._rng.choice([0.5, 1.5]))
            new_pc.disable_auto_inject_block_sync = not new_pc.disable_auto_inject_block_sync
        elif choice == 3 and new_ir.archetype in ("matmul_conv", "attention", "norm_quant"):
            new_ir = mutate_engine_aiv_to_aic(new_ir, hw)
            is_cv = new_ir.dispatch_plan.get_regime(REGIME_MID).engine == "MIX_CV"
            new_pc.enable_tla_cv_pipelining = hw.supports_tla_regbase and is_cv
        elif choice == 4:
            new_pc.hfusion_max_horizontal_fusion_size = self._rng.choice([4, 6, 8, 12])
            new_pc.enable_hivm_cross_core_gss = True
            new_pc.fuse_reduction_into_loop = True
        else:
            new_pc.cube_tiling_tuning = self._rng.choice(self.CUBE_TILING_POOL)
            new_pc.enable_hivm_unit_flag_sync = True
            if not hw.supports_tla_regbase:
                new_pc.enable_tla_mode = False
                new_pc.enable_tla_cv_pipelining = False

        return CoEvoIndividual(schedule_ir=new_ir, pass_chromosome=new_pc)

    def evolve(
        self,
        base_ir: CanonicalScheduleIR,
        hw: HardwareSpec,
        active_bottlenecks: Sequence[str],
        generations: int = 5,
        pop_size: int = 6,
    ) -> Tuple[CoEvoIndividual, List[float]]:
        """Run joint Schedule-IR x BiShengIR-Pass evolutionary search."""
        seed_ind = CoEvoIndividual(
            schedule_ir=base_ir,
            pass_chromosome=PassChromosome.from_schedule_ir(base_ir, hw),
        )
        self.evaluate_synergy(seed_ind, hw, active_bottlenecks)

        population: List[CoEvoIndividual] = [seed_ind]
        while len(population) < pop_size:
            cand = self.mutate_individual(seed_ind, hw)
            self.evaluate_synergy(cand, hw, active_bottlenecks)
            population.append(cand)

        population.sort(key=lambda x: -x.synergy_fitness)
        history: List[float] = [population[0].synergy_fitness]

        for _ in range(generations):
            survivors = population[: max(2, pop_size // 2)]
            offspring: List[CoEvoIndividual] = list(survivors)
            while len(offspring) < pop_size:
                parent = self._rng.choice(survivors)
                child = self.mutate_individual(parent, hw)
                self.evaluate_synergy(child, hw, active_bottlenecks)
                offspring.append(child)
            offspring.sort(key=lambda x: -x.synergy_fitness)
            population = offspring
            history.append(population[0].synergy_fitness)

        return population[0], history
