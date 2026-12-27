"""Concise unit and integration tests for VR4: HardwareOpLUT and V15VirtualRuntimeVerifier."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from autotango.training.session import TrainingSession
from autotango.training.shadow_workloads import CASES
from autotango.training.storage import TrainingStore
from autotango.training.structural_lowering import (
    STRUCTURAL_OPERATORS,
    structural_patches,
)
from autotango.training.virtual_runtime import HardwareOpLUT, V15VirtualRuntimeVerifier
from autotango.training.virtual_runtime.contracts import (
    BottleneckAttribution,
    EventTape,
    MemoryReport,
    RuntimeConfig,
    TinyNumericalReport,
    VirtualAllocEvent,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualSyncEvent,
)
from autotango.training.virtual_runtime.op_lut import OP_FAMILIES


def _all_vr_peers_present() -> bool:
    return all(
        importlib.util.find_spec(f"autotango.training.virtual_runtime.{mod}") is not None
        for mod in (
            "npu_shim",
            "dispatch_interceptor",
            "fake_hccl",
            "allocator_replay",
            "virtual_profiler",
            "framework_runner",
            "tiny_numerical_gate",
        )
    )


class _RealPyTorchSliceHarness:
    """Self-contained rank-0 PyTorch BF16 runner & tape profiler for isolated VR4 verification."""

    def __init__(self, *, force_oom: bool = False) -> None:
        self.force_oom = force_oom

    def run(self, config: RuntimeConfig, steps: int = 2) -> EventTape:
        torch.manual_seed(config.seed)
        tape = EventTape()
        h = min(config.hidden, 128)
        s = min(config.seq_len, 64)
        w1 = torch.randn(h, h, dtype=torch.bfloat16)
        for step_idx in range(1, steps + 1):
            tape.step = step_idx
            with tape.scope("forward"):
                x = torch.randn(s, h, dtype=torch.bfloat16, requires_grad=True)
                tape.emit(
                    VirtualAllocEvent,
                    kind="alloc",
                    storage_id=step_idx * 10 + 1,
                    tensor_id=1,
                    nbytes=x.numel() * 2,
                )
                y = x @ w1
                prev_op = tape.emit(
                    VirtualOpEvent,
                    name="npu_rms_norm" if config.fused else "aten.pow",
                    shapes=((s, h),),
                    dtype="bfloat16",
                    flops=s * h * 5,
                    bytes_accessed=s * h * 4,
                    fusion="silent_eager_fallback"
                    if config.inject_fallback
                    else ("fused_hit" if config.fused else "none"),
                )
                mm_op = tape.emit(
                    VirtualOpEvent,
                    name="aten.mm",
                    shapes=((s, h), (h, h)),
                    dtype="bfloat16",
                    flops=2 * s * h * h,
                    bytes_accessed=2 * (s * h + h * h + s * h),
                    deps=(prev_op.id,),
                )
                if config.inject_sync:
                    _ = float(y[0, 0].item())
                    tape.emit(
                        VirtualSyncEvent,
                        name="Tensor.item",
                        implicit=True,
                        blocking=True,
                        deps=(mm_op.id,),
                        detail="host scalar read",
                    )
            with tape.scope("backward"):
                loss = y.float().square().mean()
                loss.backward()
                bwd_op = tape.emit(
                    VirtualOpEvent,
                    name="aten.mm_backward",
                    shapes=((s, h), (h, h)),
                    dtype="bfloat16",
                    flops=4 * s * h * h,
                    bytes_accessed=4 * (s * h + h * h),
                    deps=(mm_op.id,),
                )
                if config.world_size > 1:
                    tape.emit(
                        VirtualCommEvent,
                        stream="hccl" if config.overlap else "compute",
                        name="all_to_all" if config.moe else "reduce_scatter",
                        group="ep" if config.moe else "dp",
                        ranks=tuple(range(config.world_size)),
                        nbytes=h * h * 2,
                        async_op=config.overlap,
                        deps=(bwd_op.id,),
                    )
                tape.emit(
                    VirtualAllocEvent,
                    kind="free",
                    storage_id=step_idx * 10 + 1,
                    tensor_id=1,
                    nbytes=x.numel() * 2,
                )
        return tape


class _HealthyTinyGate:
    def check(self, config: RuntimeConfig) -> TinyNumericalReport:
        return TinyNumericalReport(True, 1e-6, 1e-5, 1e-6, 0.0, 0.0, "ok")


class TestVR4OpLUTAndVerifier(unittest.TestCase):
    def test_package_import_does_not_initialize_torch(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, autotango.training.virtual_runtime as vr; "
                "assert 'torch' not in sys.modules; "
                "_ = vr.HardwareOpLUT, vr.V15VirtualRuntimeVerifier; "
                "assert 'torch' not in sys.modules",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)

    def test_op_lut_architectures_families_and_roofline_fallback(self):
        lut_910 = HardwareOpLUT("Ascend910B2")
        lut_950 = HardwareOpLUT("Ascend950DT_9582")
        self.assertEqual(lut_910.arch, "Ascend910B2")
        self.assertEqual(lut_950.arch, "Ascend950DT_9582")
        self.assertEqual(HardwareOpLUT("910B2").arch, "Ascend910B2")
        self.assertEqual(HardwareOpLUT("950DT").arch, "Ascend950DT_9582")
        with self.assertRaises(ValueError):
            HardwareOpLUT("UnknownChip")

        events = {
            "MatMul": VirtualOpEvent(name="aten.mm", shapes=((1024, 2048), (2048, 4096)), dtype="bfloat16"),
            "GroupedGEMM": VirtualOpEvent(
                name="npu_grouped_matmul", shapes=((2048, 2048), (8, 2048, 4096)), dtype="bfloat16"
            ),
            "FA": VirtualOpEvent(
                name="npu_fusion_attention",
                shapes=((2, 16, 1024, 64), (2, 16, 1024, 64), (2, 16, 1024, 64)),
                dtype="bfloat16",
                fusion="fused_hit",
            ),
            "RMSNorm": VirtualOpEvent(name="npu_rms_norm", shapes=((1024, 4096),), dtype="bfloat16"),
            "RoPE": VirtualOpEvent(name="npu_rotary_mul", shapes=((2, 1024, 16, 64),), dtype="bfloat16"),
            "SwiGLU": VirtualOpEvent(name="npu_swiglu", shapes=((1024, 8192),), dtype="bfloat16"),
            "Elemwise": VirtualOpEvent(
                name="aten.silu", shapes=((1024, 4096), (1024, 4096)), dtype="bfloat16"
            ),
            "Roofline": VirtualOpEvent(
                name="custom::spectral_block_transform",
                shapes=((512, 2048),),
                dtype="bfloat16",
                flops=128_000_000,
                bytes_accessed=8_388_608,
            ),
        }
        self.assertEqual(set(events.keys()), set(OP_FAMILIES))
        for expected_family, ev in events.items():
            self.assertEqual(HardwareOpLUT.classify_op(ev.name), expected_family)
            t910 = lut_910.estimate_ms(ev)
            t950 = lut_950.estimate_ms(ev)
            self.assertTrue(math.isfinite(t910) and t910 > 0.0)
            self.assertTrue(math.isfinite(t950) and t950 > 0.0)
            self.assertLess(t950, t910, expected_family)

        # Silent eager fallback must incur decomposition launch + HBM penalty relative to fused hit.
        fa_fallback = replace(events["FA"], fusion="silent_eager_fallback")
        self.assertGreater(lut_910.estimate_ms(fa_fallback), lut_910.estimate_ms(events["FA"]))

        # Fused single-kernel RMSNorm must beat decomposed 5-kernel Elemwise sequence.
        decomposed_ms = sum(
            lut_910.estimate_ms(VirtualOpEvent(name=op, shapes=((1024, 4096),), dtype="bfloat16"))
            for op in ("aten.pow", "aten.mean", "aten.rsqrt", "aten.mul", "aten.mul")
        )
        self.assertLess(lut_910.estimate_ms(events["RMSNorm"]), decomposed_ms)

        # Collective model on both architectures.
        comm_ev = VirtualCommEvent(name="all_reduce", ranks=(0, 1, 2, 3), nbytes=33_554_432)
        c910 = lut_910.comm_ms(comm_ev)
        c950 = lut_950.comm_ms(comm_ev)
        self.assertGreater(c910, 0.0)
        self.assertLess(c950, c910)

    def test_op_lut_calibration_validation_and_load_roundtrip(self):
        lut = HardwareOpLUT("Ascend910B2")
        mm_ev = VirtualOpEvent(name="aten.mm", shapes=((1024, 1024), (1024, 2048)), dtype="bfloat16")
        ar_ev = VirtualCommEvent(name="all_reduce", ranks=(0, 1), nbytes=16_777_216)
        raw_mm = lut.estimate_ms(mm_ev)
        raw_ar = lut.comm_ms(ar_ev)

        # Reject invalid samples: negative, NaN, Inf, bool, empty, virtual/non-V2 level, unverified_npu.
        bad_payloads = [
            [],
            [{"kind": "op", "name": "aten.mm", "measured_ms": -0.1, "level": "V2"}],
            [{"kind": "op", "name": "aten.mm", "measured_ms": float("nan"), "level": "V2"}],
            [{"kind": "comm", "name": "all_reduce", "measured_ms": float("inf"), "level": "V2"}],
            [{"kind": "op", "name": "aten.mm", "measured_ms": True, "level": "V2"}],
            [{"kind": "op", "name": "aten.mm", "measured_ms": 0.2, "level": "V1.5"}],
            [{"kind": "op", "name": "aten.mm", "measured_ms": 0.2, "level": "V1"}],
            [{"kind": "op", "name": "aten.mm", "measured_ms": 0.2, "level": "V2", "verified_npu": False}],
        ]
        for bad in bad_payloads:
            with self.assertRaises(ValueError):
                lut.calibrate_from_real_measurements(bad)

        target_mm = round(raw_mm * 1.25, 6)
        target_ar = round(raw_ar * 0.80, 6)
        v2_samples = {
            "level": "V2",
            "verified_npu": True,
            "samples": [
                {
                    "kind": "op",
                    "name": "aten.mm",
                    "shapes": [[1024, 1024], [1024, 2048]],
                    "dtype": "bfloat16",
                    "measured_ms": target_mm,
                },
                {
                    "kind": "comm",
                    "name": "all_reduce",
                    "ranks": [0, 1],
                    "nbytes": 16_777_216,
                    "measured_ms": target_ar,
                },
                {
                    "kind": "op",
                    "name": "npu_rms_norm",
                    "measured_ms": 0.0,
                },
            ],
        }

        with TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "calibrated_910b2_lut.json"
            lut.calibrate_from_real_measurements(v2_samples, path=cal_path)
            self.assertTrue(cal_path.is_file())
            self.assertAlmostEqual(lut.estimate_ms(mm_ev), target_mm, places=6)
            self.assertAlmostEqual(lut.comm_ms(ar_ev), target_ar, places=6)
            self.assertEqual(lut.estimate_ms(VirtualOpEvent(name="npu_rms_norm")), 0.0)

            reloaded = HardwareOpLUT.load(cal_path)
            self.assertEqual(reloaded.arch, "Ascend910B2")
            self.assertAlmostEqual(reloaded.estimate_ms(mm_ev), lut.estimate_ms(mm_ev), places=9)
            self.assertAlmostEqual(reloaded.comm_ms(ar_ev), lut.comm_ms(ar_ev), places=9)
            self.assertEqual(reloaded.to_dict(), lut.to_dict())

    def test_fsir_and_structural_patch_mapping_bounded_two_layer_slice(self):
        verifier = V15VirtualRuntimeVerifier()

        # 1. Shadow workload T03.many_boundary -> segments=16, 2-layer bounded slice, Ascend910B2.
        cand_t03, ctx_t03 = CASES[2].prepare(42)
        cfg_base = verifier.build_runtime_config(cand_t03.fsir, None, ctx=ctx_t03)
        self.assertEqual(cfg_base.task, "T03")
        self.assertEqual(cfg_base.segments, 16)
        self.assertEqual(cfg_base.layers, 2)
        self.assertLessEqual(cfg_base.hidden, 512)
        self.assertLessEqual(cfg_base.seq_len, 512)
        self.assertEqual(cfg_base.seq_len % cfg_base.segments, 0)
        self.assertEqual(cfg_base.arch, "Ascend910B2")
        self.assertFalse(cfg_base.packed)

        # 2. All 6 structural operators across MindSpeed MoE & TorchTitan-NPU 950DT profiles.
        with TemporaryDirectory() as tmp:
            session = TrainingSession(TrainingStore(Path(tmp)))
            for prof_id, fw in (("ms_v3_moe", "mindspeed"), ("tt_v4_graph", "torchtitan_npu")):
                base_cand, ctx = session.prepare(prof_id, "a5_16", 17)
                for op in STRUCTURAL_OPERATORS:
                    transformed = session.transform(base_cand, op, ctx)
                    patch_bundle = structural_patches(transformed.fsir, ctx)
                    cfg = verifier.build_runtime_config(transformed.fsir, patch_bundle, ctx=ctx)
                    self.assertEqual(cfg.framework, fw)
                    self.assertEqual(cfg.layers, 2)
                    self.assertEqual(cfg.arch, "Ascend950DT_9582")
                    self.assertTrue(cfg.moe)
                    if op == "enable_fused_ascend_kernels":
                        self.assertTrue(cfg.fused)
                    elif op == "enable_varlen_thd_packing":
                        self.assertTrue(cfg.packed)
                    elif op == "enable_dist_opt_overlap":
                        self.assertTrue(cfg.overlap)
                    elif op == "enable_graph_auto_ep_overlap":
                        self.assertTrue(cfg.overlap)
                    elif op == "enable_selective_recompute_and_vopt":
                        self.assertTrue(cfg.recompute)

    def test_verifier_execution_evidence_isolation_and_bottleneck_hints(self):
        verifier = V15VirtualRuntimeVerifier(
            runner=_RealPyTorchSliceHarness(),
            tiny_gate=_HealthyTinyGate(),
        )

        # Baseline unfused DP config -> passes as V1.5 via real VirtualAscendProfiler + NPUCachingAllocatorReplay.
        trace_sink: dict = {}
        res_base = verifier.verify(
            config=RuntimeConfig(hidden=128, heads=4, seq_len=64, layers=2, fused=False, overlap=False),
            steps=2,
            tiny=True,
            export_trace=trace_sink,
        )
        self.assertTrue(res_base.passed)
        self.assertEqual(res_base.level, "V1.5")
        self.assertFalse(res_base.verified_npu)
        self.assertIsNotNone(res_base.tiny)
        self.assertIn("traceEvents", trace_sink)
        self.assertEqual(trace_sink["otherData"]["level"], "V1.5")
        self.assertTrue(set(res_base.hints.priorities).issubset(set(STRUCTURAL_OPERATORS)))
        self.assertIn("enable_dist_opt_overlap", res_base.hints.priorities[:2])

        # Silent fallback -> prioritizes enable_fused_ascend_kernels first.
        res_fb = verifier.verify(
            config=RuntimeConfig(
                hidden=128, heads=4, seq_len=64, layers=2, world_size=1, fused=True, inject_fallback=True
            ),
            steps=2,
            tiny=False,
        )
        self.assertTrue(res_fb.passed)
        self.assertIsNone(res_fb.tiny)
        self.assertEqual(res_fb.hints.priorities[0], "enable_fused_ascend_kernels")

        # Implicit sync (.item()) -> prioritizes enable_graph_auto_ep_overlap first.
        res_sync = verifier.verify(
            config=RuntimeConfig(
                hidden=128, heads=4, seq_len=64, layers=2, world_size=1, fused=True, inject_sync=True
            ),
            steps=2,
            tiny=False,
        )
        self.assertTrue(res_sync.passed)
        self.assertEqual(res_sync.hints.priorities[0], "enable_graph_auto_ep_overlap")

        # Tight HBM capacity causing OOM -> passed=False and top priority is enable_selective_recompute_and_vopt.
        res_oom = verifier.verify(
            config=RuntimeConfig(hidden=128, heads=4, seq_len=64, layers=2, capacity_bytes=128),
            steps=2,
            tiny=False,
        )
        self.assertFalse(res_oom.passed)
        self.assertTrue(res_oom.profile.memory.oom)
        self.assertEqual(res_oom.hints.priorities[0], "enable_selective_recompute_and_vopt")

        # High allocator fragmentation without OOM -> still prioritizes enable_selective_recompute_and_vopt.
        frag_profile = replace(
            res_base.profile,
            exposed_comm_ms=0.0,
            fused_hits=res_base.profile.op_count,
            fusion_hit_rate=1.0,
            memory=MemoryReport(
                peak_allocated_bytes=20 << 20,
                peak_reserved_bytes=44 << 20,
                fragmentation_ratio=0.545,
                oom=False,
                phase_peaks={"forward": 20 << 20},
            ),
            bottlenecks=BottleneckAttribution(),
        )
        frag_hints = verifier.derive_hints(
            frag_profile,
            RuntimeConfig(
                hidden=128, heads=4, seq_len=64, layers=2, fused=True, overlap=True, capacity_bytes=64 << 20
            ),
        )
        self.assertEqual(frag_hints.priorities[0], "enable_selective_recompute_and_vopt")

    @unittest.skipUnless(_all_vr_peers_present(), "Sibling VR1-VR3 runtime modules still building")
    def test_live_full_stack_v15_verifier_integration(self):
        verifier = V15VirtualRuntimeVerifier()
        cand, ctx = CASES[0].prepare(17)
        res_fsir = verifier.verify(cand.fsir, structural_patches(cand.fsir, ctx), ctx=ctx, steps=2, tiny=True)
        self.assertEqual(res_fsir.level, "V1.5")
        self.assertFalse(res_fsir.verified_npu)
        self.assertTrue(res_fsir.passed)
        self.assertGreater(res_fsir.profile.step_time_ms, 0.0)
        self.assertIsNotNone(res_fsir.tiny)
        self.assertTrue(res_fsir.tiny.passed)
        self.assertTrue(set(res_fsir.hints.priorities).issubset(set(STRUCTURAL_OPERATORS)))


if __name__ == "__main__":
    unittest.main()
