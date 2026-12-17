"""AscendNPU-IR (BiShengIR `hfusion` + `hivm` + `hacc`) MLIR & Pass Chromosome Adapter."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from autotango.evolution.asir import (
    PreBoardASIRVerifier,
    TangoASIR,
    build_fp8_fa_backward_asir,
    build_fp8_fa_forward_asir,
)
from autotango.evolution.coevolution import PassChromosome
from autotango.evolution.ir import REGIME_LARGE, REGIME_MID, REGIME_TINY, CanonicalScheduleIR
from autotango.kb.adapters.base import BackendAdapter, ProjectedArtifact
from autotango.kb.genes import BaseGene
from autotango.kb.hardware import HardwareSpec


def _snake_name(op_name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", op_name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


class AscendNPUIRAdapter(BackendAdapter):
    """Projects CanonicalScheduleIR into BiShengIR (`hfusion` + `hivm`) MLIR + Pass Chromosome."""

    backend_name = "ascend_npu_ir"

    def project(
        self,
        ir: CanonicalScheduleIR,
        hw: HardwareSpec,
        genes: Sequence[BaseGene],
        guards: Sequence[BaseGene],
        pass_chromosome: Optional[PassChromosome] = None,
    ) -> ProjectedArtifact:
        fn_stem = _snake_name(ir.op_name)
        tiny = ir.dispatch_plan.get_regime(REGIME_TINY)
        mid = ir.dispatch_plan.get_regime(REGIME_MID)
        large = ir.dispatch_plan.get_regime(REGIME_LARGE)
        pc = pass_chromosome or PassChromosome.from_schedule_ir(ir, hw)

        is_mix_cv = mid.engine == "MIX_CV" or large.engine == "MIX_CV"
        mod_core_type = "MIX" if is_mix_cv else "AIV"
        aic_r, aiv_r = hw.core_ratio_aic_to_aiv
        block_dim = hw.aic_cores if is_mix_cv else mid.max_grid
        ub_align_bits = hw.dma_align_bytes * 8
        l0c_bytes = hw.l0c_size_kb * 1024

        compile_flags = pc.to_bishengir_compile_flags(hw=hw, block_dim=block_dim)
        opt_passes = pc.to_bishengir_opt_pipeline()

        gene_banner: List[str] = []
        for g in genes:
            proj = g.get_projection("ascend_npu_ir")
            gene_banner.append(f"// [{g.gene_id}] {', '.join(proj.primitives)}")

        if is_mix_cv:
            bm, bn, bk = pc.cube_tiling_tuning
            compute_body = f"""  // MIX_CV Cube + Vector Pipeline (#hivm.tcore_type<CUBE_AND_VECTOR>)
  func.func @{fn_stem}_mix_cv_entry(
      %gm_a: memref<?x?xf16>,
      %gm_b: memref<?x?xf16>,
      %gm_out: memref<?x?xf16>,
      %M: index, %N: index, %K: index
  ) attributes {{
      hacc.entry,
      hacc.function_kind = #hacc.function_kind<DEVICE>,
      hivm.func_core_type = #hivm.func_core_type<MIX>,
      hivm.core_ratio = #hivm.core_ratio<{aic_r}, {aiv_r}>
  }} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cBM = arith.constant {bm} : index
    %cBN = arith.constant {bn} : index
    %cBK = arith.constant {bk} : index
    %true = arith.constant true

    // AP01: explicit zero-initialized L0C accumulator across 20x dirty output buffer re-entry
    %acc_init = tensor.empty() : tensor<{bm}x{bn}xf32>
    %k_tiles = arith.ceildivui %K, %cBK : index

    %l0c_final = scf.for %ko = %c0 to %k_tiles step %c1 iter_args(%acc = %acc_init) -> (tensor<{bm}x{bn}xf32>) {{
      %k_off = arith.muli %ko, %cBK : index
      %a_sub = memref.subview %gm_a[%c0, %k_off] [{bm}, {bk}] [1, 1]
          : memref<?x?xf16> to memref<{bm}x{bk}xf16, strided<[?, 1], offset: ?>>
      %b_sub = memref.subview %gm_b[%k_off, %c0] [{bk}, {bn}] [1, 1]
          : memref<?x?xf16> to memref<{bk}x{bn}xf16, strided<[?, 1], offset: ?>>
      %a_l1_buf = memref.alloc() : memref<{bm}x{bk}xf16>
      %b_l1_buf = memref.alloc() : memref<{bk}x{bn}xf16>
      hivm.hir.load {{hivm.pipe = #hivm.pipe<PIPE_MTE2>, hivm.tcore_type = #hivm.tcore_type<CUBE>}}
          ins(%a_sub : memref<{bm}x{bk}xf16, strided<[?, 1], offset: ?>>)
          outs(%a_l1_buf : memref<{bm}x{bk}xf16>) init_out_buffer = true
      hivm.hir.load {{hivm.pipe = #hivm.pipe<PIPE_MTE2>, hivm.tcore_type = #hivm.tcore_type<CUBE>}}
          ins(%b_sub : memref<{bk}x{bn}xf16, strided<[?, 1], offset: ?>>)
          outs(%b_l1_buf : memref<{bk}x{bn}xf16>) init_out_buffer = true
      %a_t = bufferization.to_tensor %a_l1_buf restrict writable : memref<{bm}x{bk}xf16>
      %b_t = bufferization.to_tensor %b_l1_buf restrict writable : memref<{bk}x{bn}xf16>
      %is_first = arith.cmpi eq, %ko, %c0 : index
      %mm = hivm.hir.mmadL1 {{
          hivm.pipe = #hivm.pipe<PIPE_M>,
          hivm.tcore_type = #hivm.tcore_type<CUBE>
      }} ins(%a_t, %b_t, %is_first, %cBM, %cBK, %cBN
          : tensor<{bm}x{bk}xf16>, tensor<{bk}x{bn}xf16>, i1, index, index, index)
         outs(%acc : tensor<{bm}x{bn}xf32>) -> tensor<{bm}x{bn}xf32>
      scf.yield %mm : tensor<{bm}x{bn}xf32>
    }} {{hivm.loop_multi_buffer = {large.pipeline_stages} : i32}}

    // Vector epilogue in FP32 (AP02) before downcast + MTE3 store
    %epi_empty = tensor.empty() : tensor<{bm}x{bn}xf32>
    %epi_f32 = hfusion.elemwise_unary {{
        fun = #hfusion.unary_fn<relu>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>
    }} ins(%l0c_final : tensor<{bm}x{bn}xf32>) outs(%epi_empty : tensor<{bm}x{bn}xf32>) -> tensor<{bm}x{bn}xf32>
    %epi_f16 = arith.truncf %epi_f32 : tensor<{bm}x{bn}xf32> to tensor<{bm}x{bn}xf16>
    %ub_out = bufferization.to_memref %epi_f16 : memref<{bm}x{bn}xf16>
    %out_sub = memref.subview %gm_out[%c0, %c0] [{bm}, {bn}] [1, 1]
        : memref<?x?xf16> to memref<{bm}x{bn}xf16, strided<[?, 1], offset: ?>>
    hivm.hir.store {{hivm.pipe = #hivm.pipe<PIPE_MTE3>, hivm.tcore_type = #hivm.tcore_type<VECTOR>}}
        ins(%ub_out : memref<{bm}x{bn}xf16>) outs(%out_sub : memref<{bm}x{bn}xf16, strided<[?, 1], offset: ?>>)
    return
  }}"""
        else:
            vec_blk = mid.tile_sizes[0]
            compute_body = f"""  // Sub-Wave Fast-Path Entry (<= {ir.dispatch_plan.tiny_threshold_bytes}B, --block-dim=1..{tiny.max_grid})
  func.func @{fn_stem}_subwave_entry(%gm_x: memref<?xf16>, %gm_out: memref<?xf16>, %N: index)
      attributes {{
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hivm.func_core_type = #hivm.func_core_type<AIV>
      }} {{
    %c0 = arith.constant 0 : index
    %ub_x = memref.alloc() : memref<{tiny.tile_sizes[0]}xf16>
    %gm_tile = memref.subview %gm_x[%c0] [{tiny.tile_sizes[0]}] [1]
        : memref<?xf16> to memref<{tiny.tile_sizes[0]}xf16, strided<[1], offset: ?>>
    // AP01 + AP03: init_out_buffer = true neutralizes OOB/dirty pad lanes
    hivm.hir.load {{hivm.pipe = #hivm.pipe<PIPE_MTE2>, hivm.tcore_type = #hivm.tcore_type<VECTOR>}}
        ins(%gm_tile : memref<{tiny.tile_sizes[0]}xf16, strided<[1], offset: ?>>)
        outs(%ub_x : memref<{tiny.tile_sizes[0]}xf16>) init_out_buffer = true
    %tx = bufferization.to_tensor %ub_x restrict writable : memref<{tiny.tile_sizes[0]}xf16>
    %tx_f32 = arith.extf %tx : tensor<{tiny.tile_sizes[0]}xf16> to tensor<{tiny.tile_sizes[0]}xf32>
    %ty_empty = tensor.empty() : tensor<{tiny.tile_sizes[0]}xf32>
    %ty_f32 = hfusion.elemwise_unary {{
        fun = #hfusion.unary_fn<abs>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>
    }} ins(%tx_f32 : tensor<{tiny.tile_sizes[0]}xf32>) outs(%ty_empty : tensor<{tiny.tile_sizes[0]}xf32>) -> tensor<{tiny.tile_sizes[0]}xf32>
    %ty_f16 = arith.truncf %ty_f32 : tensor<{tiny.tile_sizes[0]}xf32> to tensor<{tiny.tile_sizes[0]}xf16>
    %ub_out = bufferization.to_memref %ty_f16 : memref<{tiny.tile_sizes[0]}xf16>
    %out_tile = memref.subview %gm_out[%c0] [{tiny.tile_sizes[0]}] [1]
        : memref<?xf16> to memref<{tiny.tile_sizes[0]}xf16, strided<[1], offset: ?>>
    hivm.hir.store {{hivm.pipe = #hivm.pipe<PIPE_MTE3>, hivm.tcore_type = #hivm.tcore_type<VECTOR>}}
        ins(%ub_out : memref<{tiny.tile_sizes[0]}xf16>) outs(%out_tile : memref<{tiny.tile_sizes[0]}xf16, strided<[1], offset: ?>>)
    return
  }}

  // Main L2 Multi-Buffered Pipelined Entry (--block-dim={mid.max_grid})
  func.func @{fn_stem}_pipelined_entry(%gm_x: memref<?xf16>, %gm_out: memref<?xf16>, %N: index)
      attributes {{
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hivm.func_core_type = #hivm.func_core_type<AIV>
      }} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cBLK = arith.constant {vec_blk} : index
    %n_full = arith.divui %N, %cBLK : index
    scf.for %iv = %c0 to %n_full step %c1 {{
      %off = arith.muli %iv, %cBLK : index
      %in_sub = memref.subview %gm_x[%off] [{vec_blk}] [1]
          : memref<?xf16> to memref<{vec_blk}xf16, strided<[1], offset: ?>>
      %ub_in = memref.alloc() : memref<{vec_blk}xf16>
      hivm.hir.load {{
          hivm.data_layout = #hivm.data_layout<ND>,
          hivm.pipe = #hivm.pipe<PIPE_MTE2>,
          hivm.tcore_type = #hivm.tcore_type<VECTOR>
      }} ins(%in_sub : memref<{vec_blk}xf16, strided<[1], offset: ?>>)
         outs(%ub_in : memref<{vec_blk}xf16>) init_out_buffer = true
      %t_in = bufferization.to_tensor %ub_in restrict writable : memref<{vec_blk}xf16>
      %t_f32 = arith.extf %t_in : tensor<{vec_blk}xf16> to tensor<{vec_blk}xf32>
      %t_buf = tensor.empty() : tensor<{vec_blk}xf32>
      %t_res = hfusion.elemwise_binary {{
          fun = #hfusion.binary_fn<add>,
          hivm.pipe = #hivm.pipe<PIPE_V>,
          hivm.tcore_type = #hivm.tcore_type<VECTOR>,
          hivm.vf_mode = #hivm.vf_mode<SIMD>
      }} ins(%t_f32, %t_f32 : tensor<{vec_blk}xf32>, tensor<{vec_blk}xf32>)
         outs(%t_buf : tensor<{vec_blk}xf32>) -> tensor<{vec_blk}xf32>
      %t_out = arith.truncf %t_res : tensor<{vec_blk}xf32> to tensor<{vec_blk}xf16>
      %ub_out = bufferization.to_memref %t_out : memref<{vec_blk}xf16>
      %out_sub = memref.subview %gm_out[%off] [{vec_blk}] [1]
          : memref<?xf16> to memref<{vec_blk}xf16, strided<[1], offset: ?>>
      hivm.hir.store {{hivm.pipe = #hivm.pipe<PIPE_MTE3>, hivm.tcore_type = #hivm.tcore_type<VECTOR>}}
          ins(%ub_out : memref<{vec_blk}xf16>)
          outs(%out_sub : memref<{vec_blk}xf16, strided<[1], offset: ?>>)
    }} {{hivm.loop_multi_buffer = {mid.pipeline_stages} : i32}}
    return
  }}"""

        mlir_module = f"""// AutoTango Projected BiShengIR (`hfusion` + `hivm`) Module for `{ir.op_name}`
// Canonical Schedule IR Hash: `{ir.compute_hash()}`
// bishengir-opt pipeline: {' '.join(opt_passes)}
// bishengir-compile flags: {' '.join(compile_flags)}
{chr(10).join(gene_banner)}

module attributes {{
  hacc.target = #hacc.target<"{hw.bishengir_target}">,
  hivm.module_core_type = #hivm.module_core_type<{mod_core_type}>,
  dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<
    #dlti.dl_entry<"L0C_SIZE", {l0c_bytes} : i32>,
    #dlti.dl_entry<"UB_ALIGN_SIZE", {ub_align_bits} : i32>
  >>
}} {{
{compute_body}
}}
"""
        return ProjectedArtifact(
            op_name=ir.op_name,
            backend="ascend_npu_ir",
            arch_id=hw.arch_id,
            ir_hash=ir.compute_hash(),
            code_skeleton=mlir_module,
            compile_options=compile_flags,
            opt_pass_pipeline=opt_passes,
            tuning_space={
                "enable_auto_multi_buffer": [True, False],
                "hfusion_max_horizontal_fusion_size": [2, 4, 8, 12],
                "hfusion_max_buffer_count_tuning": [2, 4, 6],
                "cube_tiling_tuning": ["64,128,64", "128,128,64", "128,256,64"],
                "tile_mix_cube_loop": [1, 2, 4],
                "tile_mix_vector_loop": [1, 2, 4],
            },
            purity_constraints=[
                f"Target triple attribute `#hacc.target<\"{hw.bishengir_target}\">` must match `--target` CLI flag",
                "Set `init_out_buffer = true` on `hivm.hir.load` / L0C init to satisfy `AP01` 20x dirty-buffer gate",
                "Upcast `bf16`/`f16` via `arith.extf` to `f32` prior to `hfusion` reduction/subtraction (`AP02`)",
                "Never combine manual 3-stage UB unrolling with `--enable-auto-multi-buffer=true` if footprint > 88% UB (`AP04`)",
            ],
            applied_genes=[g.gene_id for g in genes],
            applied_guards=[g.gene_id for g in guards],
        )

    def project_asir(
        self,
        asir: TangoASIR,
        hw: HardwareSpec,
        schedule_file_path: str = "",
    ) -> ProjectedArtifact:
        """Project a first-class `TangoASIR` schedule into MLIR Transform IR + `bishengir-compile` flags."""
        verifier = PreBoardASIRVerifier()
        report = verifier.verify_and_score(asir, hw=hw)
        mlir_schedule = asir.to_mlir_transform()
        flags = asir.to_bishengir_flags()
        if schedule_file_path:
            flags.extend(
                [
                    f"--agent-schedule-file={schedule_file_path}",
                    f"--agent-schedule-entry={asir.schedule_name}",
                ]
            )
        return ProjectedArtifact(
            op_name=asir.kernel_symbol or asir.schedule_name,
            backend="ascend_npu_ir",
            arch_id=hw.arch_id,
            ir_hash=asir.compute_hash(),
            code_skeleton=mlir_schedule,
            compile_options=flags,
            opt_pass_pipeline=[
                "--hivm-verify-capability=strict=true",
                "--hivm-plan-memory",
                "--hivm-graph-sync-solver",
            ],
            tuning_space={
                "cv_mode": ["skew", "sms", "v2", "unroll"],
                "workspace_depth": [2, 3],
                "l0c_slots": [1, 2],
                "vf_fusion_mode": ["max-parallel", "ub-aware-op", "all-op"],
                "plan_memory_strategy": ["default", "largest-first"],
            },
            purity_constraints=[
                f"Pre-Board 8-Gate passed={report.passed} (II={report.estimated_ii_cycles} cycles, score={report.predicted_score})",
                "Zero modification to upstream Triton Python source",
                "Preserve native FP8 MmadL1 dots and FP32 accumulation invariants",
                "Never delete synchronization ops directly; prove disjointness and rerun GSS",
            ],
            applied_genes=list(asir.applied_kir_atoms),
            applied_guards=["G1_structure", "G2_capability", "G3_numeric", "G4_memory", "G6_cv_sync"],
        )
