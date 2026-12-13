"""Tango-EGIR: Evolvable Genome Intermediate Representation & Meta-Evolution AOS for RSI.

Models operator schedules as hierarchical algebraic genome trees (`RSIGenome`) designed
for structure-aware genetic operators (`kir_guided_mutate`, `regime_subtree_crossover`,
`regime_split_mutate`, `occam_prune_mutate`), explicit `MutationEdge` lineage credit
tracking, and second-order Adaptive Operator Selection (`MetaEvolutionAOS`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, ensure_safe_write_path, sanitize_text
from autotango.evolution.coevolution import PassChromosome
from autotango.evolution.ir import (
    REGIME_LARGE,
    REGIME_MID,
    REGIME_TINY,
    CanonicalScheduleIR,
    MultiRegimeDispatchPlan,
    RegimeSpec,
)
from autotango.kb.hardware import HardwareSpec
from autotango.kb.kir import KnowledgeAtomIR

CANONICAL_IMMUTABLE_GUARDS: Tuple[str, ...] = (
    "InKernelBufferZeroInit",
    "FP32AccumCancellationGuard",
    "IndexClampBeforeLoad",
    "SimdVF6KBStackCap",
    "UnconditionalThreadSyncPhase",
    "ZeroExtentHostEarlyExit",
)

EGIR_OPERATOR_TYPES: Tuple[str, ...] = (
    "kir_guided_mutate",
    "regime_subtree_crossover",
    "regime_split_mutate",
    "occam_prune_mutate",
)


@dataclass
class RouterNode:
    """Evolvable multi-regime host dispatch threshold router."""

    ws_bytes_tiny_threshold: int = 65536
    ws_bytes_mid_split_threshold: Optional[int] = None
    ws_bytes_large_threshold: int = 48 * 1024 * 1024
    seq_or_row_threshold: int = 1024
    unaligned_tail_split: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RouterNode":
        return cls(
            ws_bytes_tiny_threshold=int(data.get("ws_bytes_tiny_threshold", 65536)),
            ws_bytes_mid_split_threshold=(
                int(data["ws_bytes_mid_split_threshold"])
                if data.get("ws_bytes_mid_split_threshold") is not None
                else None
            ),
            ws_bytes_large_threshold=int(data.get("ws_bytes_large_threshold", 48 * 1024 * 1024)),
            seq_or_row_threshold=int(data.get("seq_or_row_threshold", 1024)),
            unaligned_tail_split=bool(data.get("unaligned_tail_split", True)),
        )


@dataclass
class TopologyTransformNode:
    """Algebraic iteration-space or dataflow rewrite node inside a regime branch."""

    transform_name: str
    params: Dict[str, Any] = field(default_factory=dict)
    source_atom_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TopologyTransformNode":
        return cls(
            transform_name=str(data["transform_name"]),
            params=dict(data.get("params", {})),
            source_atom_id=str(data.get("source_atom_id", "")),
        )


@dataclass
class TilingMemoryNode:
    """Explicit Ascend memory-hierarchy binding (UB/L1/L0C/L2) & block sizing node."""

    engine: str  # "AIV" | "AIC" | "MIX_CV"
    grid_cap: int
    tile_shape: Tuple[int, ...]
    ub_buffer_factor: float = 0.65
    live_ub_queues: int = 2
    l1_resident_weight: bool = False
    l0c_accum_fp32: bool = True
    l2_policy: str = "L2_RESIDENT"
    ub_bank_pad_bytes: int = 0
    dma_align_bytes: int = 32
    thread_local_stack_bytes: int = 1024

    def peak_ub_bytes(self, stages: int) -> int:
        elem_bytes = 4 if self.l0c_accum_fp32 else 2
        if self.engine in ("AIC", "MIX_CV") and len(self.tile_shape) == 3:
            bm, bn, _ = self.tile_shape
            return bm * bn * elem_bytes + self.ub_bank_pad_bytes * bm
        elems = 1
        for d in self.tile_shape:
            elems *= max(1, d)
        row_pad = self.ub_bank_pad_bytes * max(1, elems // 128)
        return elems * elem_bytes * max(1, stages) * max(1, self.live_ub_queues // 2) + row_pad

    def peak_l1_bytes(self, stages: int) -> int:
        if self.engine in ("AIC", "MIX_CV") and len(self.tile_shape) == 3:
            bm, bn, bk = self.tile_shape
            a_bytes = bm * bk * 2 * max(1, stages)
            b_bytes = bk * bn * 2 * (1 if self.l1_resident_weight else max(1, stages))
            return a_bytes + b_bytes
        return 0

    def peak_l0c_bytes(self) -> int:
        if self.engine in ("AIC", "MIX_CV") and len(self.tile_shape) == 3:
            bm, bn, _ = self.tile_shape
            return bm * bn * 4
        return 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tile_shape"] = list(self.tile_shape)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TilingMemoryNode":
        return cls(
            engine=str(data.get("engine", "AIV")),
            grid_cap=int(data.get("grid_cap", 64)),
            tile_shape=tuple(int(x) for x in data.get("tile_shape", [1024])),
            ub_buffer_factor=float(data.get("ub_buffer_factor", 0.65)),
            live_ub_queues=int(data.get("live_ub_queues", 2)),
            l1_resident_weight=bool(data.get("l1_resident_weight", False)),
            l0c_accum_fp32=bool(data.get("l0c_accum_fp32", True)),
            l2_policy=str(data.get("l2_policy", "L2_RESIDENT")),
            ub_bank_pad_bytes=int(data.get("ub_bank_pad_bytes", 0)),
            dma_align_bytes=int(data.get("dma_align_bytes", 32)),
            thread_local_stack_bytes=int(data.get("thread_local_stack_bytes", 1024)),
        )


@dataclass
class PipelineSyncNode:
    """MTE-Compute-FixPipe asynchronous pipeline depth & synchronization mode."""

    stages: int = 2
    pingpong: bool = True
    cv_overlap: bool = False
    barrier_mode: str = "unit_flag"  # "unit_flag" | "cross_core_gss" | "pipe_all" | "none_halo"
    kernel_launches_nk: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineSyncNode":
        return cls(
            stages=int(data.get("stages", 2)),
            pingpong=bool(data.get("pingpong", True)),
            cv_overlap=bool(data.get("cv_overlap", False)),
            barrier_mode=str(data.get("barrier_mode", "unit_flag")),
            kernel_launches_nk=int(data.get("kernel_launches_nk", 1)),
        )


@dataclass
class BackendPassNode:
    """Backend-specific lowering knobs & BiShengIR compiler pass chromosome."""

    tilelang_mode: str = "pure_simd_vf"  # "pure_simd_vf" | "mixed_cv_gemm"
    triton_multibuffer: bool = True
    triton_num_warps: int = 1
    bisheng_chromosome: PassChromosome = field(default_factory=PassChromosome)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tilelang_mode": self.tilelang_mode,
            "triton_multibuffer": self.triton_multibuffer,
            "triton_num_warps": self.triton_num_warps,
            "bisheng_chromosome": self.bisheng_chromosome.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackendPassNode":
        pc_raw = dict(data.get("bisheng_chromosome", {}))
        if "cube_tiling_tuning" in pc_raw:
            pc_raw["cube_tiling_tuning"] = tuple(int(x) for x in pc_raw["cube_tiling_tuning"])
        pc = PassChromosome(**pc_raw) if pc_raw else PassChromosome()
        return cls(
            tilelang_mode=str(data.get("tilelang_mode", "pure_simd_vf")),
            triton_multibuffer=bool(data.get("triton_multibuffer", True)),
            triton_num_warps=int(data.get("triton_num_warps", 1)),
            bisheng_chromosome=pc,
        )


@dataclass
class RegimeBranchGenome:
    """Complete schedule subtree for one routed shape regime."""

    regime_name: str
    byte_bounds: Tuple[int, int]
    topology_nodes: List[TopologyTransformNode]
    tiling_memory: TilingMemoryNode
    pipeline_sync: PipelineSyncNode
    backend_pass: BackendPassNode
    immutable_guards: Tuple[str, ...] = CANONICAL_IMMUTABLE_GUARDS

    def __post_init__(self) -> None:
        # Enforce structural immutability of safety guardrails!
        merged = list(CANONICAL_IMMUTABLE_GUARDS)
        for g in self.immutable_guards:
            if g not in merged:
                merged.append(g)
        self.immutable_guards = tuple(merged)

    def transform_names(self) -> List[str]:
        return [n.transform_name for n in self.topology_nodes]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime_name": self.regime_name,
            "byte_bounds": [self.byte_bounds[0], self.byte_bounds[1]],
            "topology_nodes": [t.to_dict() for t in self.topology_nodes],
            "tiling_memory": self.tiling_memory.to_dict(),
            "pipeline_sync": self.pipeline_sync.to_dict(),
            "backend_pass": self.backend_pass.to_dict(),
            "immutable_guards": list(self.immutable_guards),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegimeBranchGenome":
        bb = data.get("byte_bounds", [0, 65536])
        return cls(
            regime_name=str(data["regime_name"]),
            byte_bounds=(int(bb[0]), int(bb[1])),
            topology_nodes=[
                TopologyTransformNode.from_dict(x) for x in data.get("topology_nodes", [])
            ],
            tiling_memory=TilingMemoryNode.from_dict(data.get("tiling_memory", {})),
            pipeline_sync=PipelineSyncNode.from_dict(data.get("pipeline_sync", {})),
            backend_pass=BackendPassNode.from_dict(data.get("backend_pass", {})),
            immutable_guards=tuple(data.get("immutable_guards", CANONICAL_IMMUTABLE_GUARDS)),
        )


@dataclass
class MutationEdge:
    """Explicit lineage edge linking parent -> child RSIGenome for RSI credit assignment."""

    parent_genome_id: str
    child_genome_id: str
    operator_type: str
    applied_kir_atom_id: Optional[str]
    target_regime: str
    delta_summary: str
    costmodel_prior_gain_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RSIGenome:
    """Hierarchical Evolvable Schedule Genome Tree (`Tango-EGIR`)."""

    op_name: str
    archetype: str
    arch_id: str
    router: RouterNode
    branches: List[RegimeBranchGenome]
    applied_kir_atoms: List[str] = field(default_factory=list)
    parent_ids: List[str] = field(default_factory=list)
    generation: int = 0

    @property
    def genome_id(self) -> str:
        payload = {
            "op_name": self.op_name,
            "archetype": self.archetype,
            "arch_id": self.arch_id,
            "router": self.router.to_dict(),
            "branches": [b.to_dict() for b in self.branches],
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return f"egir_{digest[:14]}"

    def get_branch(self, name: str) -> RegimeBranchGenome:
        for b in self.branches:
            if b.regime_name == name:
                return b
        return self.branches[min(1, len(self.branches) - 1)]

    def route_branch_for_bytes(self, ws_bytes: int) -> RegimeBranchGenome:
        for b in self.branches:
            lo, hi = b.byte_bounds
            if lo <= ws_bytes <= hi:
                return b
        return self.branches[-1]

    def all_transforms(self) -> List[str]:
        seen: List[str] = []
        for b in self.branches:
            for t in b.transform_names():
                if t not in seen:
                    seen.append(t)
        return seen

    def clone_for_mutation(self) -> "RSIGenome":
        parent_id = self.genome_id
        c = copy.deepcopy(self)
        c.parent_ids = [parent_id]
        c.generation = self.generation + 1
        # Re-verify immutable guards on every branch
        for b in c.branches:
            b.__post_init__()
        return c

    @classmethod
    def from_canonical_schedule_ir(
        cls,
        ir: CanonicalScheduleIR,
        hw: HardwareSpec,
    ) -> "RSIGenome":
        router = RouterNode(
            ws_bytes_tiny_threshold=ir.dispatch_plan.tiny_threshold_bytes,
            ws_bytes_large_threshold=ir.dispatch_plan.large_threshold_bytes,
            unaligned_tail_split=ir.dispatch_plan.unaligned_row_fallback,
        )
        base_pc = PassChromosome.from_schedule_ir(ir, hw)
        branches: List[RegimeBranchGenome] = []
        for reg in ir.dispatch_plan.regimes:
            is_cv = reg.engine in ("AIC", "MIX_CV")
            topo = [
                TopologyTransformNode(transform_name=p, source_atom_id="seed_ir")
                for p in ir.schedule_primitives[:3]
            ]
            if reg.regime_name == REGIME_TINY:
                topo.insert(
                    0,
                    TopologyTransformNode(
                        transform_name="SubWaveDynamicGrid(1..8)",
                        params={"max_grid": reg.max_grid},
                    ),
                )
            tm = TilingMemoryNode(
                engine=reg.engine,
                grid_cap=reg.max_grid,
                tile_shape=reg.tile_sizes,
                ub_buffer_factor=reg.ub_occupancy_ratio,
                live_ub_queues=2,
                l1_resident_weight=is_cv,
                l0c_accum_fp32=(reg.accum_dtype == "fp32"),
                l2_policy=reg.l2_cache_policy,
                ub_bank_pad_bytes=0,
                dma_align_bytes=hw.dma_align_bytes,
            )
            ps = PipelineSyncNode(
                stages=reg.pipeline_stages,
                pingpong=(reg.pipeline_stages >= 2),
                cv_overlap=(is_cv and hw.supports_cv_async_pipe),
                barrier_mode="cross_core_gss" if ir.single_launch_fused else "unit_flag",
                kernel_launches_nk=1 if ir.single_launch_fused else 2,
            )
            bp = BackendPassNode(
                tilelang_mode="mixed_cv_gemm" if is_cv else "pure_simd_vf",
                triton_multibuffer=(reg.pipeline_stages >= 2),
                triton_num_warps=1,
                bisheng_chromosome=copy.deepcopy(base_pc),
            )
            branches.append(
                RegimeBranchGenome(
                    regime_name=reg.regime_name,
                    byte_bounds=reg.byte_range,
                    topology_nodes=topo,
                    tiling_memory=tm,
                    pipeline_sync=ps,
                    backend_pass=bp,
                )
            )
        return cls(
            op_name=ir.op_name,
            archetype=ir.archetype,
            arch_id=hw.arch_id,
            router=router,
            branches=branches,
            applied_kir_atoms=[f"KIR-GENE-{g}" for g in ir.selected_genes],
            parent_ids=[ir.parent_hash] if ir.parent_hash else [],
            generation=ir.generation,
        )

    def to_canonical_schedule_ir(self) -> CanonicalScheduleIR:
        """Lower RSIGenome back to CanonicalScheduleIR for 3-backend projection."""
        canonical_regimes: Dict[str, RegimeSpec] = {}
        for b in self.branches:
            # Map split mid branches cleanly while preserving Tiny/Mid/Large slots for adapters
            slot_name = b.regime_name
            if slot_name.startswith("Mid_") and REGIME_MID in canonical_regimes:
                continue
            if slot_name.startswith("Mid_"):
                slot_name = REGIME_MID
            is_cv = b.tiling_memory.engine in ("AIC", "MIX_CV")
            canonical_regimes[slot_name] = RegimeSpec(
                regime_name=slot_name,
                byte_range=b.byte_bounds,
                engine=b.tiling_memory.engine,
                grid_policy=(
                    "dynamic_subwave"
                    if slot_name == REGIME_TINY
                    else ("persistent_mix_cv" if is_cv else "wave_aligned_aiv")
                ),
                max_grid=b.tiling_memory.grid_cap,
                tile_sizes=b.tiling_memory.tile_shape,
                ub_occupancy_ratio=b.tiling_memory.ub_buffer_factor,
                pipeline_stages=b.pipeline_sync.stages,
                l2_cache_policy=b.tiling_memory.l2_policy,
                tail_strategy=(
                    "single_pass_clamped"
                    if slot_name == REGIME_TINY
                    else "exact_main_plus_masked_tail"
                ),
                accum_dtype="fp32" if b.tiling_memory.l0c_accum_fp32 else "fp16",
                zero_init_output=True,
            )

        ordered_regs = [
            canonical_regimes[k]
            for k in (REGIME_TINY, REGIME_MID, REGIME_LARGE)
            if k in canonical_regimes
        ]
        plan = MultiRegimeDispatchPlan(
            tiny_threshold_bytes=self.router.ws_bytes_tiny_threshold,
            large_threshold_bytes=self.router.ws_bytes_large_threshold,
            regimes=ordered_regs,
            unaligned_row_fallback=unaligned_tail_split_fallback(self.router),
            zero_extent_early_exit=True,
        )
        all_Single = all(b.pipeline_sync.kernel_launches_nk == 1 for b in self.branches)
        return CanonicalScheduleIR(
            op_name=self.op_name,
            archetype=self.archetype,
            arch_id=self.arch_id,
            single_launch_fused=all_Single,
            inplace_elision=("InPlaceAliasElision" in self.all_transforms()),
            dispatch_plan=plan,
            selected_genes=list(self.applied_kir_atoms[:5]),
            guard_genes=list(CANONICAL_IMMUTABLE_GUARDS),
            schedule_primitives=self.all_transforms(),
            parent_hash=self.parent_ids[0] if self.parent_ids else None,
            generation=self.generation,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "op_name": self.op_name,
            "archetype": self.archetype,
            "arch_id": self.arch_id,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "applied_kir_atoms": list(self.applied_kir_atoms),
            "router": self.router.to_dict(),
            "branches": [b.to_dict() for b in self.branches],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RSIGenome":
        return cls(
            op_name=str(data["op_name"]),
            archetype=str(data.get("archetype", "elementwise")),
            arch_id=str(data.get("arch_id", "950DT")),
            router=RouterNode.from_dict(data.get("router", {})),
            branches=[RegimeBranchGenome.from_dict(b) for b in data.get("branches", [])],
            applied_kir_atoms=list(data.get("applied_kir_atoms", [])),
            parent_ids=list(data.get("parent_ids", [])),
            generation=int(data.get("generation", 0)),
        )


def unaligned_tail_split_fallback(router: RouterNode) -> bool:
    return router.unaligned_tail_split


# =========================================================================
# Structure-Aware Tango-EGIR Genetic Operators
# =========================================================================

def kir_guided_mutate(
    genome: RSIGenome,
    atom: KnowledgeAtomIR,
    hw: HardwareSpec,
) -> Tuple[RSIGenome, MutationEdge]:
    """Rewrite RSIGenome structural nodes guided by a Tango-KIR KnowledgeAtomIR."""
    parent_id = genome.genome_id
    child = genome.clone_for_mutation()
    if atom.atom_id not in child.applied_kir_atoms:
        child.applied_kir_atoms.append(atom.atom_id)

    t_blob = " ".join(atom.canonical_transforms)
    target_regime_name = REGIME_MID
    changes: List[str] = []

    # 1. Sub-wave / small-shape dispatch transform
    if any(k in t_blob for k in ("SubWave", "MultiRegimeWaveBalancedDispatch")):
        tiny = child.get_branch(REGIME_TINY)
        target_regime_name = tiny.regime_name
        tiny.tiling_memory.grid_cap = min(8, max(1, tiny.tiling_memory.grid_cap // 2 or 4))
        tiny.pipeline_sync.stages = 1
        tiny.pipeline_sync.kernel_launches_nk = 1
        child.router.ws_bytes_tiny_threshold = 98304
        changes.append(f"Tiny grid_cap->{tiny.tiling_memory.grid_cap}, threshold->96KB")

    # 2. Double-buffering / pipeline transform
    if "PipeDoubleBuffer" in t_blob or "TiledVectorPipelineOpt" in t_blob:
        for b in child.branches:
            if b.regime_name != REGIME_TINY:
                b.pipeline_sync.stages = 2
                b.pipeline_sync.pingpong = True
                b.backend_pass.triton_multibuffer = True
                b.backend_pass.bisheng_chromosome.enable_auto_multi_buffer = True
                b.backend_pass.bisheng_chromosome.enable_hivm_unit_flag_sync = True
                # Halve 1D tile if UB exceeds 82% ceiling
                if (
                    len(b.tiling_memory.tile_shape) == 1
                    and b.tiling_memory.peak_ub_bytes(2) > int(hw.ub_size_bytes * 0.82)
                ):
                    b.tiling_memory.tile_shape = (max(512, b.tiling_memory.tile_shape[0] // 2),)
        changes.append("Mid/Large stages->2 ping-pong + unit_flag sync")

    # 3. Single-launch DAG / UB resident chain fusion
    if any(k in t_blob for k in ("SingleLaunch", "UBResident", "OnlineRescale")):
        for b in child.branches:
            b.pipeline_sync.kernel_launches_nk = 1
            b.pipeline_sync.barrier_mode = "cross_core_gss"
            b.tiling_memory.ub_buffer_factor = min(0.80, max(0.68, b.tiling_memory.ub_buffer_factor))
            b.backend_pass.bisheng_chromosome.hfusion_max_horizontal_fusion_size = 8
            b.backend_pass.bisheng_chromosome.fuse_reduction_into_loop = True
            b.backend_pass.bisheng_chromosome.enable_hivm_cross_core_gss = True
        changes.append("Fused nk->1 + UBResidentChain + hfusion_horiz=8")

    # 4. Cube Offload / AxisFold(G->M) / Async CV Ring Pipeline / L1 IBShare
    if any(
        k in t_blob
        for k in ("EngineOffload", "AsyncCVRingPipeline", "AxisFold", "L1IBShare", "CompactGatherOrUBRadix")
    ):
        for r_name in (REGIME_MID, REGIME_LARGE):
            b = child.get_branch(r_name)
            target_regime_name = b.regime_name
            if child.archetype in ("matmul_conv", "attention", "norm_quant"):
                b.tiling_memory.engine = "MIX_CV" if hw.supports_cv_async_pipe else "AIC"
                b.tiling_memory.grid_cap = hw.aic_cores
                b.tiling_memory.tile_shape = (128, 128, 64) if r_name == REGIME_MID else (128, 256, 64)
                b.tiling_memory.l1_resident_weight = True
                b.pipeline_sync.cv_overlap = hw.supports_cv_async_pipe
                b.backend_pass.tilelang_mode = "mixed_cv_gemm"
                b.backend_pass.bisheng_chromosome.enable_tla_mode = hw.supports_tla_regbase
                b.backend_pass.bisheng_chromosome.enable_tla_cv_pipelining = hw.supports_tla_regbase
                b.backend_pass.bisheng_chromosome.cube_tiling_tuning = b.tiling_memory.tile_shape
                changes.append(f"{r_name}->MIX_CV({b.tiling_memory.tile_shape})+L1_IBShare")
            else:
                # Vector/Routing compact gather or larger aligned vector tile
                cur_t = b.tiling_memory.tile_shape[0]
                max_safe = (int(hw.ub_size_bytes * 0.75) // (4 * max(1, b.pipeline_sync.stages)) // 128) * 128
                b.tiling_memory.tile_shape = (min(max(1024, cur_t * 2), max(1024, max_safe)),)
                changes.append(f"{r_name} aligned vector tile->{b.tiling_memory.tile_shape}")

    # 5. L2 Swizzle / 32B Transpose / UB Bank Conflict Padding
    if any(k in t_blob for k in ("L2TileSwizzle", "Coalesced2DTile", "SizeAwareL2", "UnalignedRow")):
        mid = child.get_branch(REGIME_MID)
        mid.tiling_memory.l2_policy = "L2_DOUBLE_BUFFER"
        mid.tiling_memory.ub_bank_pad_bytes = 32
        mid.backend_pass.bisheng_chromosome.enable_layout_optimization = True
        child.router.unaligned_tail_split = True
        changes.append("L2_DOUBLE_BUFFER + 32B UB bank conflict pad")

    # Record topology transform node on target branch
    t_branch = child.get_branch(target_regime_name)
    primary_alg = atom.canonical_transforms[0] if atom.canonical_transforms else atom.atom_id
    if primary_alg not in t_branch.transform_names():
        t_branch.topology_nodes.append(
            TopologyTransformNode(
                transform_name=primary_alg,
                params={"atom_title": atom.title[:60]},
                source_atom_id=atom.atom_id,
            )
        )
        if not changes:
            changes.append(f"Injected topology transform {primary_alg}")

    edge = MutationEdge(
        parent_genome_id=parent_id,
        child_genome_id=child.genome_id,
        operator_type="kir_guided_mutate",
        applied_kir_atom_id=atom.atom_id,
        target_regime=target_regime_name,
        delta_summary="; ".join(changes) or f"Applied {atom.atom_id}",
        costmodel_prior_gain_pct=round(atom.posterior.mean_expected_gain_pct, 2),
    )
    return child, edge


def regime_subtree_crossover(
    parent_a: RSIGenome,
    parent_b: RSIGenome,
) -> Tuple[RSIGenome, MutationEdge]:
    """Splice Parent A's Tiny/low-latency branch subtree with Parent B's Mid/Large subtrees."""
    child = parent_b.clone_for_mutation()
    child.parent_ids = [parent_a.genome_id, parent_b.genome_id]

    tiny_a = copy.deepcopy(parent_a.get_branch(REGIME_TINY))
    new_branches: List[RegimeBranchGenome] = []
    replaced = False
    for b in child.branches:
        if b.regime_name == REGIME_TINY and not replaced:
            new_branches.append(tiny_a)
            replaced = True
        else:
            new_branches.append(copy.deepcopy(b))
    if not replaced:
        new_branches.insert(0, tiny_a)
    child.branches = new_branches
    child.router.ws_bytes_tiny_threshold = int(
        0.5 * (parent_a.router.ws_bytes_tiny_threshold + parent_b.router.ws_bytes_tiny_threshold)
    )
    child.applied_kir_atoms = list(
        dict.fromkeys(parent_a.applied_kir_atoms + parent_b.applied_kir_atoms)
    )

    edge = MutationEdge(
        parent_genome_id=parent_a.genome_id,
        child_genome_id=child.genome_id,
        operator_type="regime_subtree_crossover",
        applied_kir_atom_id=None,
        target_regime=REGIME_TINY,
        delta_summary=f"Spliced {parent_a.genome_id} Tiny subtree with {parent_b.genome_id} bulk subtrees",
        costmodel_prior_gain_pct=6.5,
    )
    return child, edge


def regime_split_mutate(
    genome: RSIGenome,
    hw: HardwareSpec,
) -> Tuple[RSIGenome, MutationEdge]:
    """Dynamically split `Mid_L2_Resident` into `Mid_Compact_L2` (<=4MB) and `Mid_Bulk_L2` (4..48MB)."""
    parent_id = genome.genome_id
    child = genome.clone_for_mutation()
    split_point = 4 * 1024 * 1024  # 4 MiB knee for multi-core wave saturation

    new_branches: List[RegimeBranchGenome] = []
    did_split = False
    for b in child.branches:
        if b.regime_name == REGIME_MID and len(child.branches) < 4:
            lo, hi = b.byte_bounds
            if hi > split_point > lo:
                b_compact = copy.deepcopy(b)
                b_compact.regime_name = "Mid_Compact_L2"
                b_compact.byte_bounds = (lo, split_point)
                b_compact.tiling_memory.grid_cap = max(8, min(32, hw.aiv_cores // 2))
                if len(b_compact.tiling_memory.tile_shape) == 1:
                    b_compact.tiling_memory.tile_shape = (1024,)

                b_bulk = copy.deepcopy(b)
                b_bulk.regime_name = REGIME_MID
                b_bulk.byte_bounds = (split_point + 1, hi)
                b_bulk.pipeline_sync.stages = 2
                b_bulk.tiling_memory.l2_policy = "L2_DOUBLE_BUFFER"
                if len(b_bulk.tiling_memory.tile_shape) == 1:
                    b_bulk.tiling_memory.tile_shape = (4096 if hw.ub_size_kb >= 240 else 2048,)

                new_branches.extend([b_compact, b_bulk])
                child.router.ws_bytes_mid_split_threshold = split_point
                did_split = True
                continue
        new_branches.append(b)

    if did_split:
        child.branches = new_branches
        summary = "Split Mid_L2_Resident at 4MB into Mid_Compact_L2 (half-wave) + Mid_L2_Resident (4K double-buf)"
    else:
        # Fine-tune router boundary if already split
        child.router.ws_bytes_tiny_threshold = min(131072, child.router.ws_bytes_tiny_threshold + 32768)
        summary = f"Shifted tiny router threshold to {child.router.ws_bytes_tiny_threshold}B"

    edge = MutationEdge(
        parent_genome_id=parent_id,
        child_genome_id=child.genome_id,
        operator_type="regime_split_mutate",
        applied_kir_atom_id=None,
        target_regime=REGIME_MID,
        delta_summary=summary,
        costmodel_prior_gain_pct=5.0,
    )
    return child, edge


def occam_prune_mutate(
    genome: RSIGenome,
    hw: HardwareSpec,
) -> Tuple[RSIGenome, MutationEdge]:
    """Occam's Razor structural pruner: removes UB-bloating stages & duplicate topology nodes."""
    parent_id = genome.genome_id
    child = genome.clone_for_mutation()
    actions: List[str] = []

    for b in child.branches:
        # Deduplicate topology nodes by transform_name
        deduped: List[TopologyTransformNode] = []
        seen_names: set = set()
        for tn in b.topology_nodes:
            if tn.transform_name not in seen_names:
                seen_names.add(tn.transform_name)
                deduped.append(tn)
            else:
                actions.append(f"Pruned duplicate {tn.transform_name} in {b.regime_name}")
        if len(deduped) > 4:
            deduped = deduped[:4]
            actions.append(f"Trimmed excess transform chain in {b.regime_name} to cut ICache miss")
        b.topology_nodes = deduped

        # Step down triple-buffering if peak UB > 80% hardware UB
        if b.pipeline_sync.stages >= 3 or b.tiling_memory.peak_ub_bytes(b.pipeline_sync.stages) > int(
            hw.ub_size_bytes * 0.80
        ):
            if b.pipeline_sync.stages > 2:
                b.pipeline_sync.stages = 2
                actions.append(f"Stepped down {b.regime_name} stages->2 to prevent UB spill")
            elif len(b.tiling_memory.tile_shape) == 1 and b.tiling_memory.tile_shape[0] > 2048:
                b.tiling_memory.tile_shape = (2048,)
                actions.append(f"Compacted {b.regime_name} tile->2048 within safe UB budget")

    if not actions:
        # Ensure clean single-stage fast path on Tiny regime
        tiny = child.get_branch(REGIME_TINY)
        tiny.pipeline_sync.stages = 1
        tiny.pipeline_sync.pingpong = False
        actions.append("Enforced zero-overhead single-stage fast path on Tiny_SubWave")

    edge = MutationEdge(
        parent_genome_id=parent_id,
        child_genome_id=child.genome_id,
        operator_type="occam_prune_mutate",
        applied_kir_atom_id=None,
        target_regime="ALL",
        delta_summary="; ".join(actions),
        costmodel_prior_gain_pct=3.5,
    )
    return child, edge


# =========================================================================
# Second-Order Meta-Evolution Policy: Adaptive Operator Selection (AOS)
# =========================================================================

@dataclass
class OperatorCreditStat:
    """Empirical credit record for a structural genetic operator on an operator archetype."""

    trials: int = 2
    keeps: int = 1
    ema_gain_pct: float = 6.0

    @property
    def success_rate(self) -> float:
        return self.keeps / max(1.0, float(self.trials))

    def score(self, total_trials: int) -> float:
        norm_gain = min(1.0, max(0.05, self.ema_gain_pct / 30.0))
        exploit = 0.55 * self.success_rate + 0.45 * norm_gain
        explore = 0.25 * math.sqrt(math.log(max(2.0, float(total_trials))) / max(1.0, float(self.trials)))
        return round(exploit + explore, 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trials": self.trials,
            "keeps": self.keeps,
            "ema_gain_pct": round(self.ema_gain_pct, 3),
            "success_rate": round(self.success_rate, 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OperatorCreditStat":
        return cls(
            trials=int(data.get("trials", 2)),
            keeps=int(data.get("keeps", 1)),
            ema_gain_pct=float(data.get("ema_gain_pct", 6.0)),
        )


class MetaEvolutionAOS:
    """Meta-Evolutionary Adaptive Operator Selector evolving mutation probabilities over RSI tasks."""

    DEFAULT_PRIORS: Dict[str, Tuple[int, int, float]] = {
        "kir_guided_mutate": (4, 3, 14.0),
        "regime_subtree_crossover": (2, 1, 7.5),
        "regime_split_mutate": (2, 1, 6.5),
        "occam_prune_mutate": (2, 1, 4.5),
    }

    def __init__(self, table: Optional[Dict[str, Dict[str, OperatorCreditStat]]] = None) -> None:
        self._table: Dict[str, Dict[str, OperatorCreditStat]] = table or {}

    def _ensure_archetype(self, archetype: str) -> Dict[str, OperatorCreditStat]:
        if archetype not in self._table:
            self._table[archetype] = {
                op_t: OperatorCreditStat(trials=tr, keeps=kp, ema_gain_pct=gm)
                for op_t, (tr, kp, gm) in self.DEFAULT_PRIORS.items()
            }
        return self._table[archetype]

    def operator_weights(self, archetype: str, allow_crossover: bool = True) -> Dict[str, float]:
        row = self._ensure_archetype(archetype)
        valid_ops = [
            op_t
            for op_t in EGIR_OPERATOR_TYPES
            if (allow_crossover or op_t != "regime_subtree_crossover")
        ]
        total_t = sum(row[o].trials for o in valid_ops)
        raw_scores = {o: max(0.05, row[o].score(total_t)) for o in valid_ops}
        denom = sum(raw_scores.values())
        return {o: round(s / denom, 4) for o, s in raw_scores.items()}

    def select_operator(
        self,
        archetype: str,
        allow_crossover: bool = True,
        rng: Optional[random.Random] = None,
    ) -> str:
        weights = self.operator_weights(archetype, allow_crossover=allow_crossover)
        r = (rng or random).random()
        acc = 0.0
        chosen = "kir_guided_mutate"
        for op_t, w in weights.items():
            acc += w
            if r <= acc:
                chosen = op_t
                break
        return chosen

    def record_credit(
        self,
        archetype: str,
        operator_type: str,
        verdict: str,
        gain_pct: float,
    ) -> OperatorCreditStat:
        row = self._ensure_archetype(archetype)
        if operator_type not in row:
            row[operator_type] = OperatorCreditStat()
        stat = row[operator_type]
        stat.trials += 1
        if verdict.strip().upper() == "KEEP" and gain_pct > 0:
            stat.keeps += 1
            stat.ema_gain_pct = round(0.70 * stat.ema_gain_pct + 0.30 * gain_pct, 3)
        else:
            stat.ema_gain_pct = round(max(1.0, 0.90 * stat.ema_gain_pct), 3)
        return stat

    def save(
        self,
        path: Path = ASSETS_DIR / "meta_evolution_policy.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> Path:
        safe_path = ensure_safe_write_path(path, allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "autotango.meta_evolution_aos.v2",
            "archetype_policies": {
                arch: {
                    "sampling_probabilities": self.operator_weights(arch, allow_crossover=True),
                    "credits": {op_t: st.to_dict() for op_t, st in ops_map.items()},
                }
                for arch, ops_map in sorted(self._table.items())
            },
        }
        safe_path.write_text(
            sanitize_text(json.dumps(payload, indent=2, ensure_ascii=False)),
            encoding="utf-8",
        )
        return safe_path

    @classmethod
    def load_or_default(
        cls,
        path: Path = ASSETS_DIR / "meta_evolution_policy.json",
    ) -> "MetaEvolutionAOS":
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        table: Dict[str, Dict[str, OperatorCreditStat]] = {}
        for arch, entry in raw.get("archetype_policies", {}).items():
            credits = entry.get("credits", {})
            table[arch] = {
                op_t: OperatorCreditStat.from_dict(st)
                for op_t, st in credits.items()
            }
        return cls(table)
