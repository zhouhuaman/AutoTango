"""Unit tests for AutoTango v4.4 Pre-Training Track 2: T04 (Qwen3-8B Joint) & T05 (LFM2.5-1.2B Adapt)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase, skipUnless

from autotango.training.storage import safe_payload
from autotango.training.virtual_runtime import pretrain_t04_t05 as track2

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RULER_SHA256 = _REPO_ROOT / "agents" / "v44_pretrain_t01_t06" / "ruler.sha256"


class Track2MetadataAndRulerIntegrityTests(TestCase):
    def test_lazy_import_does_not_initialize_torch(self) -> None:
        cmd = [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, autotango.training.virtual_runtime.pretrain_t04_t05 as m; "
                "assert 'torch' not in sys.modules, 'torch loaded at import time'; "
                "assert m.qwen3_8b_global_param_count(36) == 8190735360; "
                "assert m.lfm25_param_count(m.make_lfm25_config(16)) == 1170340608"
            ),
        ]
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_frozen_ruler_sha256_untouched(self) -> None:
        if not _RULER_SHA256.is_file():
            self.skipTest("ruler.sha256 manifest not present")
        # Stage 2 keeps a byte-for-byte snapshot of the original seven
        # modules. The installed runtime must match the new manifest exactly.
        self.assertEqual(hashlib.sha256(_RULER_SHA256.read_bytes()).hexdigest(),
                         "faf691f9c6ecf082594337b674182c71989b300b46973e899e9644739b62368a")
        upgraded = _RULER_SHA256.with_name("ruler_v44_upgraded.sha256")
        def verify(manifest, root):
            files = {}
            for line in manifest.read_text(encoding="utf-8").splitlines():
                expected_sha, rel_path = line.split(None, 1)
                actual_sha = hashlib.sha256((root / rel_path).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, f"ruler modified: {rel_path}")
                files[rel_path] = expected_sha
            self.assertEqual(len(files), 7)
            return files

        frozen = verify(_RULER_SHA256, _RULER_SHA256.parent / "frozen_ruler")
        current = verify(upgraded, _REPO_ROOT)
        self.assertEqual(frozen.keys(), current.keys())
        self.assertEqual({Path(k).name for k in frozen if frozen[k] != current[k]},
                         {"dispatch_interceptor.py", "op_lut.py", "npu_shim.py"})

    def test_model_geometries_and_patch_normalizers(self) -> None:
        self.assertEqual(track2.qwen3_8b_global_param_count(2), 1_630_556_672)
        self.assertEqual(track2.qwen3_8b_global_param_count(36), 8_190_735_360)
        cfg16 = track2.make_lfm25_config(16)
        self.assertEqual(track2.lfm25_param_count(cfg16), 1_170_340_608)
        self.assertEqual(sum(1 for t in cfg16.layer_types if t == "conv"), 10)
        self.assertEqual(sum(1 for t in cfg16.layer_types if t == "full_attention"), 6)
        self.assertEqual(
            track2.normalize_t04_patches(["overlap", "rmsnorm"]),
            ("rmsnorm", "overlap"),
        )
        self.assertEqual(
            track2.normalize_t05_patches(["short_conv", "attention"]),
            ("mcore_pack", "short_conv", "attention"),
        )
        with self.assertRaises(ValueError):
            track2.normalize_t04_patches("rmsnorm")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            track2.normalize_t05_patches(["invalid_patch"])

    def test_persisted_v44_results_artifacts_invariants(self) -> None:
        results_root = _REPO_ROOT / "agents" / "v44_pretrain_t01_t06" / "results"
        if not (results_root / "T04" / "summary.json").is_file():
            self.skipTest("v44 Track 2 persisted results not yet generated")
        for task, exp_params, exp_depth_key in (
            ("T04", 8_190_735_360, "full_depth_36L_winner"),
            ("T05", 1_170_340_608, "full_depth_16L_winner"),
        ):
            tdir = results_root / task
            for req in ("summary.json", "generations.json", "ablations.json", "baseline_trace.json", "winner_trace.json"):
                fp = tdir / req
                self.assertTrue(fp.is_file(), f"missing {task}/{req}")
                payload = json.loads(fp.read_text(encoding="utf-8"))
                safe_payload(payload)
            summary = json.loads((tdir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["level"], "V1.5")
            self.assertFalse(summary["verified_npu"])
            self.assertEqual(summary["V2"], 0)
            self.assertTrue(summary["numerical_gate"]["positive"]["passed"])
            self.assertTrue(summary["numerical_gate"]["negative_corrupt_rejected"])
            fd_win = summary[exp_depth_key]
            self.assertTrue(fd_win["passed"])
            self.assertFalse(fd_win["profile"]["memory"]["oom"])
            got_p = fd_win.get("global_param_count", fd_win.get("param_count"))
            self.assertEqual(got_p, exp_params)
            if task == "T05":
                rt = summary["hf_mcore_weight_conversion"]
                self.assertEqual(rt["tp1_roundtrip_max_abs_diff"], 0.0)
                self.assertEqual(rt["tp2_roundtrip_max_abs_diff"], 0.0)


class T05HybridLFM25AdaptationTests(TestCase):
    @skipUnless(track2.t05_available(), "PyTorch required for T05 hybrid LFM2.5 tests")
    def test_hf_mcore_bidirectional_zero_error_roundtrip(self) -> None:
        report = track2.verify_lfm25_hf_mcore_roundtrip(layers=4, seq_len=24, check_tp2=True)
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["keys_exact_match"])
        self.assertEqual(report["tp1_roundtrip_max_abs_diff"], 0.0)
        self.assertEqual(report["tp2_roundtrip_max_abs_diff"], 0.0)
        self.assertGreater(report["naive_tp2_channel_scramble_diff"], 1e-3)
        self.assertLess(report["fp64_forward_max_abs_diff"], 1e-11)
        self.assertEqual(report["level"], "V1.5")
        self.assertFalse(report["verified_npu"])
        self.assertEqual(report["V2"], 0)

    @skipUnless(track2.t05_available(), "PyTorch required for T05 numerical gate")
    def test_t05_cpu_fp64_positive_and_negative_gates(self) -> None:
        pos = track2.t05_tiny_gate(track2.T05_PATCHES, corrupt=False)
        self.assertTrue(pos["passed"], pos)
        self.assertLess(pos["loss_diff"], 1e-10)
        self.assertLess(pos["grad_diff"], 1e-10)
        self.assertLess(pos["update_diff"], 1e-10)

        neg = track2.t05_tiny_gate(track2.T05_PATCHES, corrupt=True)
        self.assertFalse(neg["passed"], neg)
        self.assertGreater(max(neg["loss_diff"], neg["grad_diff"], neg["update_diff"]), 1e-6)

    @skipUnless(track2.t05_available(), "PyTorch required for T05 virtual step & RSI smoke")
    def test_t05_single_npu_rsi_loop_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = track2.run_t05_adapt_rsi(
                tmp,
                generations=3,
                search_layers=4,
                full_depth_layers=4,
                seq_len=512,
                gbs=4,
                run_ablations=True,
            )
            safe_payload(summary)
            self.assertTrue(summary["passed"], summary)
            self.assertEqual(summary["level"], "V1.5")
            self.assertFalse(summary["verified_npu"])
            self.assertEqual(summary["V2"], 0)
            self.assertGreater(summary["search_4L_speedup"], 1.15)
            self.assertEqual(summary["hf_mcore_weight_conversion"]["tp1_roundtrip_max_abs_diff"], 0.0)
            self.assertEqual(summary["search_winner"]["profile"]["comm_count"], 0)
            for fname in ("summary.json", "generations.json", "ablations.json", "baseline_trace.json", "winner_trace.json"):
                fpath = Path(tmp) / fname
                self.assertTrue(fpath.is_file(), f"missing output file {fname}")
                loaded = json.loads(fpath.read_text(encoding="utf-8"))
                safe_payload(loaded)


class T04Qwen3JointOptimizationTests(TestCase):
    @skipUnless(track2.t04_available(), "Mount MindSpeed, MindSpeed-LLM, and transformers for T04")
    def test_t04_topologies_and_registry_restoration(self) -> None:
        import torch
        from autotango.training.virtual_runtime import VirtualAscendProfiler
        from autotango.training.virtual_runtime.upstream_mindspeed_llm import _load_upstream

        _, _, modeling_qwen3, pm, _, _ = _load_upstream()
        orig_rms = modeling_qwen3.Qwen3RMSNorm.forward
        orig_info = pm.patches_info

        profiler = VirtualAscendProfiler()
        t_pp, i_pp = track2.run_t04_step("pp2_dp2_1f1b", (), layers=2, seq_len=512, gbs=16)
        r_pp = profiler.profile(t_pp)
        self.assertEqual(i_pp["global_param_count"], 1_630_556_672)
        self.assertFalse(i_pp["tied_embeddings"])
        self.assertFalse(r_pp.memory.oom)
        self.assertFalse(r_pp.bottlenecks.implicit_syncs)
        self.assertFalse(r_pp.bottlenecks.silent_fallbacks)

        t_tp, i_tp = track2.run_t04_step(
            "tp2_dp2_sp_mc2",
            ("rmsnorm", "rope", "swiglu", "attention", "overlap"),
            layers=2,
            seq_len=512,
            gbs=16,
        )
        r_tp = profiler.profile(t_tp)
        self.assertGreater(i_tp["mc2_calls"], 0)
        self.assertFalse(r_tp.memory.oom)

        t_dp, i_dp = track2.run_t04_step(
            "dp4_zero2_mbs4",
            track2.T04_PATCHES,
            layers=2,
            seq_len=512,
            gbs=16,
        )
        r_dp = profiler.profile(t_dp)
        self.assertEqual(set(i_dp["applied"]), set(track2.T04_PATCHES))
        self.assertLess(r_dp.step_time_ms, r_pp.step_time_ms)
        self.assertIs(modeling_qwen3.Qwen3RMSNorm.forward, orig_rms)
        self.assertIs(pm.patches_info, orig_info)
        self.assertFalse(torch.distributed.is_initialized())

    @skipUnless(track2.t04_available(), "Mount MindSpeed, MindSpeed-LLM, and transformers for T04")
    def test_t04_cpu_fp64_positive_and_negative_gates(self) -> None:
        for topo in ("pp2_dp2_1f1b", "tp2_dp2_sp_mc2", "dp4_zero2_mbs4"):
            pos = track2.t04_tiny_gate(topo, track2.T04_PATCHES, corrupt=False)
            self.assertTrue(pos["passed"], pos)
        neg = track2.t04_tiny_gate("dp4_zero2_mbs4", track2.T04_PATCHES, corrupt=True)
        self.assertFalse(neg["passed"], neg)
        self.assertGreater(max(neg["loss_diff"], neg["grad_diff"], neg["update_diff"]), 1e-6)

    @skipUnless(track2.t04_available(), "Mount MindSpeed, MindSpeed-LLM, and transformers for T04")
    def test_t04_joint_rsi_loop_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = track2.run_t04_joint_rsi(
                tmp,
                generations=3,
                search_layers=2,
                full_depth_layers=2,
                seq_len=512,
                gbs=16,
                run_ablations=False,
            )
            safe_payload(summary)
            self.assertTrue(summary["passed"], summary)
            self.assertEqual(summary["level"], "V1.5")
            self.assertFalse(summary["verified_npu"])
            self.assertEqual(summary["V2"], 0)
            self.assertNotEqual(summary["winner_topology"], "pp2_dp2_gpipe")
            self.assertGreater(summary["search_2L_speedup"], 1.3)
            for fname in ("summary.json", "generations.json", "ablations.json", "baseline_trace.json", "winner_trace.json"):
                self.assertTrue((Path(tmp) / fname).is_file(), f"missing {fname}")
