"""AutoTango v4.3 tests for real upstream TorchTitan Qwen3-4B + TorchTitan-NPU bridge."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from autotango.training.virtual_runtime import upstream_torchtitan_npu as bridge


def _assert_json_native_and_clean(test_case: unittest.TestCase, payload: object) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    test_case.assertEqual(decoded, payload)
    for forbidden in (str(Path.cwd().resolve()), str(Path.home().resolve())):
        if len(forbidden) > 1:
            test_case.assertNotIn(forbidden, encoded)


class UpstreamTorchtitanContractTests(unittest.TestCase):
    """Python 3.9+ tests that run even without torch or upstream mounts."""

    def test_patches_constant_and_validation(self) -> None:
        self.assertEqual(
            bridge.PATCHES,
            ("rmsnorm", "rope", "swiglu", "chunk_loss", "overlap", "checkpoint"),
        )
        for bad in ("attention", "varlen", "unknown_patch"):
            with self.assertRaises(ValueError):
                bridge.deployment([bad])
        with self.assertRaises(ValueError):
            bridge.deployment("rmsnorm")  # bare str rejected

    def test_import_never_loads_torch_in_fresh_process(self) -> None:
        code = (
            "import sys\n"
            "import autotango.training.virtual_runtime.upstream_torchtitan_npu as b\n"
            "assert 'torch' not in sys.modules, 'torch imported at module import time'\n"
            "assert isinstance(b.PATCHES, tuple) and len(b.PATCHES) == 6\n"
            "assert isinstance(b.available(), bool)\n"
            "assert 'torch' not in sys.modules, 'available() imported torch'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_deployment_recipe_json_native(self) -> None:
        empty_dep = bridge.deployment(())
        _assert_json_native_and_clean(self, empty_dep)
        self.assertEqual(empty_dep["framework"], "torchtitan_npu")
        self.assertEqual(empty_dep["patches"], [])
        self.assertEqual(empty_dep["overrides"], [])
        self.assertEqual(empty_dep["model"]["module"], "torchtitan.models.qwen3.model")
        self.assertEqual(empty_dep["model"]["class"], "Qwen3Model")
        self.assertEqual(empty_dep["model"]["hidden_size"], 2560)
        self.assertEqual(empty_dep["model"]["intermediate_size"], 9728)
        self.assertEqual(empty_dep["model"]["num_heads"], 32)
        self.assertEqual(empty_dep["model"]["num_kv_heads"], 8)
        self.assertEqual(empty_dep["model"]["head_dim"], 128)
        self.assertEqual(empty_dep["model"]["vocab_size"], 151936)
        self.assertTrue(empty_dep["model"]["tied_embeddings"])

        full_dep = bridge.deployment(reversed(bridge.PATCHES))
        _assert_json_native_and_clean(self, full_dep)
        self.assertEqual(full_dep["patches"], list(bridge.PATCHES))
        self.assertIn("torchtitan_npu.override.common.rms_norm.asc", full_dep["overrides"])
        self.assertIn("torchtitan_npu.override.common.rope.asc_cossin", full_dep["overrides"])
        self.assertIn("torchtitan_npu.override.common.swiglu_group.asc", full_dep["overrides"])
        self.assertEqual(
            full_dep["graph_regions"]["mechanism"],
            "torch.profiler.record_function",
        )
        self.assertEqual(
            full_dep["dependencies"],
            {"spmd_types": "0.3.1", "torch_remat": "0.2.3"},
        )

    def test_available_false_when_mount_missing(self) -> None:
        with patch.object(bridge, "_locate_package_dir", return_value=None):
            self.assertFalse(bridge.available())


@unittest.skipUnless(bridge.available(), "Upstream TorchTitan + TorchTitan-NPU mounts required")
class UpstreamTorchtitanExecutionTests(unittest.TestCase):
    """Real Qwen3-4B + TorchTitan-NPU virtual training, CPU FP64 gate, and hardware step tests."""

    def test_baseline_and_full_patches_virtual_step_2_layers(self) -> None:
        import torch

        from autotango.training.virtual_runtime import (
            VirtualAscendProfiler,
            VirtualCommEvent,
            VirtualOpEvent,
        )

        rng_before = torch.random.get_rng_state()
        npu_before = getattr(torch, "npu", None)
        sys_npu_before = sys.modules.get("torch_npu")
        dtype_before = torch.get_default_dtype()

        base_tape, base_info = bridge.run_step((), layers=2, seq_len=1024, world_size=8)
        _assert_json_native_and_clean(self, base_info)
        self.assertEqual(base_info["model_module"], "torchtitan.models.qwen3.model")
        self.assertEqual(base_info["model_class"], "Qwen3Model")
        # Tied embeddings: 151936*2560 + 2560 + 2 * 100930816 = 590,820,352
        self.assertEqual(base_info["param_count"], 590_820_352)
        self.assertEqual(base_info["layers"], 2)
        self.assertEqual(base_info["seq_len"], 1024)
        self.assertEqual(base_info["world_size"], 8)
        self.assertEqual(base_info["patches"], [])
        self.assertEqual(base_info["applied"], [])
        self.assertNotIn("graph", base_tape.info)

        # Verify step=0 setup and step=1 forward/backward/optimizer phases.
        self.assertTrue(any(e.step == 0 for e in base_tape.events))
        step1_phases = {
            e.phase for e in base_tape.events if isinstance(e, VirtualOpEvent) and e.step == 1
        }
        self.assertEqual(step1_phases, {"forward", "backward", "optimizer"})

        # Verify graph regions marked via record_function only.
        rec_ops = [
            e
            for e in base_tape.events
            if isinstance(e, VirtualOpEvent)
            and e.step == 1
            and e.name.startswith("profiler._record_function_")
        ]
        self.assertGreater(len(rec_ops), 0)

        # Baseline uses synchronous all_reduce (18 unique parameters in 2-layer tied Qwen3-4B).
        base_comms = [
            e for e in base_tape.events if isinstance(e, VirtualCommEvent) and e.step == 1
        ]
        self.assertEqual(len(base_comms), 18)
        self.assertTrue(all(e.name == "all_reduce" and not e.async_op for e in base_comms))

        # Now run with all 6 patches active on a brand-new EventTape (verifies no stale torch_npu!).
        full_tape, full_info = bridge.run_step(
            bridge.PATCHES, layers=2, seq_len=1024, world_size=8
        )
        _assert_json_native_and_clean(self, full_info)
        self.assertEqual(full_info["param_count"], 590_820_352)
        self.assertEqual(full_info["patches"], list(bridge.PATCHES))
        self.assertEqual(full_info["applied"], list(bridge.PATCHES))
        self.assertNotIn("graph", full_tape.info)

        # Verify base_tape was NOT mutated by full_tape's torch_npu calls (no stale shim leak).
        full_ops = [e for e in full_tape.events if isinstance(e, VirtualOpEvent) and e.step == 1]
        for op_name in (
            "npu_rms_norm",
            "npu_rms_norm_backward",
            "npu_rotary_mul",
            "npu_rotary_mul_backward",
            "npu_swiglu",
            "npu_swiglu_backward",
        ):
            self.assertTrue(
                any(e.name == op_name for e in full_ops),
                msg=f"expected {op_name} on full_tape",
            )
            self.assertFalse(
                any(
                    isinstance(e, VirtualOpEvent) and e.name == op_name
                    for e in base_tape.events
                ),
                msg=f"unexpected {op_name} on base_tape",
            )

        profiler = VirtualAscendProfiler()
        base_rep = profiler.profile(base_tape)
        full_rep = profiler.profile(full_tape)

        self.assertEqual(base_rep.fused_hits, 0)
        self.assertGreater(full_rep.fused_hits, 0)
        self.assertGreater(full_rep.comm_overlap_ratio, base_rep.comm_overlap_ratio)
        # Chunked loss avoids materializing the full [1024, 151936] fp32 logits buffer in forward.
        self.assertLess(
            full_rep.memory.phase_peaks.get("forward", full_rep.memory.peak_allocated_bytes),
            base_rep.memory.phase_peaks.get("forward", base_rep.memory.peak_allocated_bytes),
        )

        # Verify complete process state isolation.
        self.assertIs(getattr(torch, "npu", None), npu_before)
        self.assertIs(sys.modules.get("torch_npu"), sys_npu_before)
        self.assertFalse(torch.distributed.is_initialized())
        self.assertEqual(torch.get_default_dtype(), dtype_before)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

    def test_selective_checkpoint_and_chunk_loss_ablation(self) -> None:
        from autotango.training.virtual_runtime import VirtualAscendProfiler, VirtualOpEvent

        profiler = VirtualAscendProfiler()

        # Compare fused ops without vs with selective checkpoint: selective torch_remat
        # recomputes norms + SwiGLU in backward (increasing npu_rms_norm / npu_swiglu calls)
        # while keeping inner_attention, wo.linear, and w2.linear saved!
        no_ckpt_tape, no_ckpt_info = bridge.run_step(
            ("rmsnorm", "swiglu", "chunk_loss"), layers=2, seq_len=1024, world_size=8
        )
        ckpt_tape, ckpt_info = bridge.run_step(
            ("rmsnorm", "swiglu", "chunk_loss", "checkpoint"),
            layers=2,
            seq_len=1024,
            world_size=8,
        )
        self.assertEqual(no_ckpt_info["applied"], ["rmsnorm", "swiglu", "chunk_loss"])
        self.assertEqual(
            ckpt_info["applied"], ["rmsnorm", "swiglu", "chunk_loss", "checkpoint"]
        )

        def _count_op(tape, name: str) -> int:
            return sum(
                isinstance(e, VirtualOpEvent) and e.step == 1 and e.name == name
                for e in tape.events
            )

        # Recomputed regions run again during backward under selective checkpointing.
        self.assertGreater(_count_op(ckpt_tape, "npu_swiglu"), _count_op(no_ckpt_tape, "npu_swiglu"))
        self.assertGreater(
            _count_op(ckpt_tape, "npu_rms_norm"), _count_op(no_ckpt_tape, "npu_rms_norm")
        )
        # Saved region (inner_attention) is NOT recomputed during backward: forward SDPA count stays 2!
        sdpa_no_ckpt = _count_op(
            no_ckpt_tape, "aten._scaled_dot_product_flash_attention_for_cpu.default"
        )
        sdpa_ckpt = _count_op(
            ckpt_tape, "aten._scaled_dot_product_flash_attention_for_cpu.default"
        )
        self.assertEqual(sdpa_no_ckpt, 2)
        self.assertEqual(sdpa_ckpt, 2)

        # Multi-layer forward activation memory drops substantially under selective checkpoint.
        t6_plain, _ = bridge.run_step(
            ("chunk_loss", "overlap"), layers=6, seq_len=1024, world_size=8
        )
        t6_ckpt, _ = bridge.run_step(
            ("chunk_loss", "overlap", "checkpoint"), layers=6, seq_len=1024, world_size=8
        )
        r_plain = profiler.profile(t6_plain)
        r_ckpt = profiler.profile(t6_ckpt)
        self.assertLess(
            r_ckpt.memory.phase_peaks["forward"],
            r_plain.memory.phase_peaks["forward"],
        )

    def test_full_36_layer_qwen3_4b_virtual_step(self) -> None:
        from autotango.training.virtual_runtime import VirtualAscendProfiler

        tape, info = bridge.run_step(
            bridge.PATCHES, layers=36, seq_len=1024, world_size=8
        )
        _assert_json_native_and_clean(self, info)
        self.assertEqual(info["layers"], 36)
        # 151936*2560 + 2560 + 36 * 100930816 = 4,022,468,096
        self.assertEqual(info["param_count"], 4_022_468_096)
        self.assertEqual(info["applied"], list(bridge.PATCHES))
        self.assertNotIn("graph", tape.info)

        report = VirtualAscendProfiler().profile(tape)
        self.assertGreater(report.step_time_ms, 0.0)
        self.assertGreater(report.fused_hits, 500)
        self.assertGreater(report.comm_overlap_ratio, 0.0)

    def test_cpu_fp64_tiny_gate_positive_and_negative(self) -> None:
        import torch

        rng_before = torch.random.get_rng_state()

        # Positive gates: empty, individual patches, and all 6 patches together.
        for subset in (
            (),
            ("rmsnorm",),
            ("rope",),
            ("swiglu",),
            ("chunk_loss",),
            ("overlap",),
            ("checkpoint",),
            bridge.PATCHES,
        ):
            res = bridge.tiny_gate(subset, corrupt=False)
            _assert_json_native_and_clean(self, res)
            self.assertTrue(res["passed"], msg=f"tiny_gate failed for {subset}: {res}")
            self.assertEqual(res["applied"], list(subset))
            self.assertLess(res["loss_diff"], 1e-10)
            self.assertLess(res["grad_diff"], 1e-10)
            self.assertLess(res["update_diff"], 1e-10)
            self.assertEqual(res["dtype"], "float64")
            self.assertEqual(res["scope"], "cpu_fp64_single_rank_equivalent")
            self.assertFalse(res["verified_npu"])
            self.assertEqual(res["model_module"], "torchtitan.models.qwen3.model")
            self.assertEqual(res["model_class"], "Qwen3Model")

        # Negative gates: corrupt=True must veto both baseline and patched runs.
        for subset in ((), bridge.PATCHES):
            bad = bridge.tiny_gate(subset, corrupt=True)
            _assert_json_native_and_clean(self, bad)
            self.assertFalse(bad["passed"], msg=f"corrupt tiny_gate unexpectedly passed: {bad}")
            self.assertGreater(bad["loss_diff"], 1e-3)
            self.assertGreater(bad["grad_diff"], 1e-3)
            self.assertGreater(bad["update_diff"], 1e-5)

        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

    def test_hardware_step_runs_real_training_without_virtual_imports(self) -> None:
        code = (
            "import sys\n"
            "from types import ModuleType\n"
            "import torch\n"
            "import autotango.training.virtual_runtime.upstream_torchtitan_npu as b\n"
            "(qm, qf), _, _, _ = b._load_upstream_modules()\n"
            "with b.hardware_patches(('rmsnorm', 'rope', 'swiglu', 'chunk_loss', 'checkpoint')):\n"
            "    cfg = b._build_tiny_qwen3_config(qm, qf)\n"
            "    model = cfg.build()\n"
            "    model.init_states(buffer_device=torch.device('cpu'))\n"
            "before = [p.detach().clone() for p in model.parameters()]\n"
            "npu_stub = ModuleType('torch_npu')\n"
            "npu_stub.npu = ModuleType('torch_npu.npu')\n"
            "npu_stub.npu.is_available = lambda: False\n"
            "npu_stub.npu.current_device = lambda: 0\n"
            "npu_stub.npu_rms_norm = lambda x, w, eps=1e-6: (\n"
            "    x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * w,\n"
            "    torch.ones(*x.shape[:-1], 1),\n"
            ")\n"
            "def _rot(x, c, s, rotary_mode='half'):\n"
            "    h = x.shape[-1] // 2\n"
            "    r = torch.cat((-x[..., h:], x[..., :h]), dim=-1)\n"
            "    return x * c.to(x.dtype) + r * s.to(x.dtype)\n"
            "npu_stub.npu_rotary_mul = _rot\n"
            "sys.modules['torch_npu'] = npu_stub\n"
            "try:\n"
            "    tokens = torch.randint(0, 128, (1, 16), dtype=torch.int64)\n"
            "    labels = torch.randint(0, 128, (1, 16), dtype=torch.int64)\n"
            "    loss1 = b.hardware_step(\n"
            "        model, tokens, labels,\n"
            "        patches=('rmsnorm', 'rope', 'swiglu', 'chunk_loss', 'checkpoint'),\n"
            "    )\n"
            "    loss2 = b.hardware_step(\n"
            "        model, tokens, labels,\n"
            "        patches=('rmsnorm', 'rope', 'swiglu', 'chunk_loss', 'checkpoint'),\n"
            "    )\n"
            "finally:\n"
            "    sys.modules.pop('torch_npu', None)\n"
            "assert torch.isfinite(loss1) and torch.isfinite(loss2)\n"
            "assert loss2.item() < loss1.item(), f'expected loss decrease: {loss1.item()} -> {loss2.item()}'\n"
            "assert any(not torch.equal(a, p) for a, p in zip(before, model.parameters()))\n"
            "for vmod in ('npu_shim', 'fake_hccl', 'dispatch_interceptor', 'virtual_profiler'):\n"
            "    full = f'autotango.training.virtual_runtime.{vmod}'\n"
            "    assert full not in sys.modules, f'virtual module imported in hardware_step: {full}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
