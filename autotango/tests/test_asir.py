"""Unit tests for Tango-ASIR (Ascend Schedule & Verification IR) and Tango-KIR bidirectional mapping."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from autotango.evolution.asir import (
    BufferResidencyDirective,
    FixpipeFuseDirective,
    PreBoardASIRVerifier,
    RecurrenceEdge,
    TangoASIR,
    apply_kir_atom_to_asir,
    build_fp8_fa_backward_asir,
    build_fp8_fa_forward_asir,
    parse_compiler_schedule_report,
)
from autotango.kb.adapters.ascend_npu_ir_adapter import AscendNPUIRAdapter
from autotango.kb.hardware import get_hardware_spec
from autotango.kb.kir import BottleneckTrigger, KnowledgeAtomIR, SemanticSignature


class TestTangoASIR(unittest.TestCase):
    def test_fp8_fa_forward_and_backward_pass_preboard_and_roundtrip(self) -> None:
        verifier = PreBoardASIRVerifier()
        hw = get_hardware_spec("950DT")
        adapter = AscendNPUIRAdapter()

        for builder in (build_fp8_fa_forward_asir, build_fp8_fa_backward_asir):
            asir = builder(cv_mode="sms")
            rep = verifier.verify_and_score(asir, hw=hw)
            self.assertTrue(rep.passed, f"{asir.schedule_name} failed: {rep.errors}")
            self.assertEqual(rep.errors, [])

            # Roundtrip serialization preserves hash
            reloaded = TangoASIR.from_dict(asir.to_dict())
            self.assertEqual(asir.compute_hash(), reloaded.compute_hash())

            # MLIR transform + CLI projection
            art = adapter.project_asir(asir, hw=hw, schedule_file_path="/tmp/sched.mlir")
            self.assertIn("transform.named_sequence", art.code_skeleton)
            self.assertIn("transform.ascend.fixpipe_fuse", art.code_skeleton)
            self.assertIn("--inline-quant-scale-in-fixpipe=true", art.compile_options)
            self.assertIn("--agent-schedule-file=/tmp/sched.mlir", art.compile_options)
            self.assertIn("--enable-scheduler-alg=sms", art.compile_options)

    def test_preboard_rejects_l0c_overflow_and_zero_distance_cycle(self) -> None:
        verifier = PreBoardASIRVerifier()
        bad_mem = build_fp8_fa_backward_asir(l0c_slots=3)
        # 64KiB + 64KiB + 3*64KiB = 320KiB > 256KiB C310 L0C limit
        rep_mem = verifier.verify_and_score(bad_mem)
        self.assertFalse(rep_mem.passed)
        self.assertFalse(rep_mem.gate_results["G4_memory"])

        bad_cyc = build_fp8_fa_forward_asir()
        bad_cyc.cv_schedule.edges.append(RecurrenceEdge("fa.fwd.pv", "fa.fwd.qk", "illegal_backedge", distance=0))
        rep_cyc = verifier.verify_and_score(bad_cyc)
        self.assertFalse(rep_cyc.passed)
        self.assertFalse(rep_cyc.gate_results["G6_cv_sync"])

    def test_preboard_rejects_illegal_atomic_fixpipe_to_ub(self) -> None:
        verifier = PreBoardASIRVerifier()
        bad_fp = build_fp8_fa_backward_asir()
        bad_fp.fixpipe_fusions.append(FixpipeFuseDirective("fa.bwd.dq", dst_space="UB", atomic_mode="add"))
        rep = verifier.verify_and_score(bad_fp)
        self.assertFalse(rep.passed)
        self.assertFalse(rep.gate_results["G2_capability"])

    def test_kir_atom_projection_mutates_asir_lineage(self) -> None:
        base = build_fp8_fa_backward_asir(cv_mode="unroll")
        atom = KnowledgeAtomIR(
            atom_id="KIR-ASIR-TEST-SMS",
            title="Enable SMS CV Pipelining",
            kind="optimization",
            provenance={"source_family": "rsi_crystallized"},
            semantic_signature=SemanticSignature(compute_archetypes=["attention"], platforms=["950"]),
            bottleneck_trigger=BottleneckTrigger(microscope_bottlenecks=["UB_SPILL_OR_SYNC_STALL"]),
            canonical_transforms=["CVPipelineSkewPreload", "SMSRecMIISchedule"],
            falsification_boundary=["l0c_overflow"],
            principle_summary="Use SMS RecMII CV pipelining on 950DT.",
        )
        mutated = apply_kir_atom_to_asir(base, atom)
        self.assertEqual(mutated.generation, 1)
        self.assertEqual(mutated.parent_hash, base.compute_hash())
        self.assertEqual(mutated.cv_schedule.cv_mode, "sms")
        self.assertIn("KIR-ASIR-TEST-SMS", mutated.applied_kir_atoms)

    def test_driver_schedule_mlir_and_live_compiler_report_ingestion(self) -> None:
        fwd = build_fp8_fa_forward_asir(cv_mode="skew")
        mlir = fwd.to_driver_schedule_mlir(entry_name="main", structural=True, reassociate=True)
        self.assertIn('tango.pipeline = "skew"', mlir)
        self.assertIn("tango.structural", mlir)
        self.assertIn("tango.reassociate", mlir)

        mlir_bufs = fwd.to_driver_schedule_mlir(
            entry_name="main", structural=True, reassociate=True, include_buffers=True
        )
        self.assertIn('tango.buffers = [', mlir_bufs)
        self.assertIn('role = "l1_load"', mlir_bufs)
        self.assertIn('role = "l0c"', mlir_bufs)
        self.assertIn('role = "ub_load"', mlir_bufs)
        self.assertIn('elements = 16384 : i64', mlir_bufs)
        self.assertIn('depth = 2 : i64', mlir_bufs)

        plan_mlir = fwd.to_tango_plan_mlir(
            entry_name="main",
            structural=True,
            reassociate=True,
            fixpipe_ub=True,
            vectorize_v1=True,
            vf_fusion_mode="all-op",
            include_buffers=True,
        )
        self.assertIn("tango.plan @main {", plan_mlir)
        self.assertIn("pipeline = #tango.pipeline<skew>", plan_mlir)
        self.assertIn("fixpipe_ub", plan_mlir)
        self.assertIn("vectorize_v1", plan_mlir)
        self.assertIn('vf_fusion_mode = "all-op"', plan_mlir)
        self.assertIn('#tango.buffer_rule<role = "l1_load"', plan_mlir)

        sample_report = {
            "address_high_water_bytes": {"L0C": 262144, "L1": 294912, "UB": 246528},
            "cost": {"resource_ii_estimate_ns": 1490, "score": 2049, "model_errors": 0},
            "gates": {
                "cube": True, "entry": True, "fixpipe_hint_satisfied": True,
                "ir_verified": True, "planned_local_memory": True,
                "sync_site_balance": True, "target": True, "vector": True,
            },
        }
        rep = parse_compiler_schedule_report(sample_report)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.peak_bytes["UB"], 246528)
        self.assertEqual(rep.estimated_ii_cycles, 1490.0)


if __name__ == "__main__":
    unittest.main()
