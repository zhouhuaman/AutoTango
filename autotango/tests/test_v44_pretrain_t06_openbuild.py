"""Unit and integration tests for AscendInfraBench T06 OpenBuild Qwen3-4B 2-NPU Training Stack.

Compatible with both ``refs_v4/.venv_real_rsi/bin/python -B`` (Python 3.12) and
base ``python3 -B`` (Python 3.9, zero upstream MindSpeed/TorchTitan dependencies).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango import REPO_ROOT, sanitize_text
from autotango.training.storage import safe_payload
from autotango.training.virtual_runtime.pretrain_t06_openbuild import (
    OFFICIAL_PROFILES,
    PROFILE_MAP,
    SCHEMA_VERSION,
    TASK_CODE,
    WINNER_DEFAULT_RECIPE,
    OpenBuildRecipe,
    Qwen3OpenBuildConfig,
    _build_parameter_specs,
    evaluate_veto_reasons,
    qwen3_4b_param_count,
    run_cpu_fp64_numerical_gate,
    run_fresh_step_31_gate,
    run_t06_rsi_campaign,
    run_virtual_openbuild_profile,
)


class PretrainT06OpenBuildTests(TestCase):
    def test_qwen3_4b_parameter_conservation_across_unfused_and_fused_projections(self) -> None:
        self.assertEqual(qwen3_4b_param_count(36), 4_022_468_096)
        for depth in (2, 4, 36):
            cfg = Qwen3OpenBuildConfig(num_layers=depth)
            unfused = _build_parameter_specs(cfg, fused_projections=False)
            fused = _build_parameter_specs(cfg, fused_projections=True)
            unfused_total = sum(math.prod(sh) for _, sh in unfused)
            fused_total = sum(math.prod(sh) for _, sh in fused)
            self.assertEqual(unfused_total, cfg.expected_param_count())
            self.assertEqual(fused_total, cfg.expected_param_count())
            self.assertLess(len(fused), len(unfused))

        for prof in OFFICIAL_PROFILES:
            self.assertEqual(prof.world_size, 2)
            self.assertEqual(prof.step_tokens, 32768)
            self.assertEqual(prof.scored_steps, 30)
            self.assertEqual(prof.resume_step, 31)

    def test_cpu_fp64_numerical_equivalence_and_negative_corruption_rejection(self) -> None:
        pos = run_cpu_fp64_numerical_gate(steps=2, seed=42, corrupt=False)
        safe_payload(pos)
        self.assertEqual(pos["level"], "V1.5")
        self.assertFalse(pos["verified_npu"])
        self.assertEqual(pos["V2"], 0)
        self.assertTrue(pos["passed"])
        self.assertLess(pos["loss_diff"], 1e-11)
        self.assertLess(pos["grad_max_diff"], 1e-11)
        self.assertLess(pos["param_max_diff"], 1e-11)
        self.assertEqual(pos["cross_rank_param_diff"], 0.0)

        neg = run_cpu_fp64_numerical_gate(steps=2, seed=42, corrupt=True)
        safe_payload(neg)
        self.assertTrue(neg["corrupt_injected"])
        self.assertFalse(neg["passed"])
        self.assertGreater(neg["loss_diff"], 1e-4)
        self.assertGreater(neg["param_max_diff"], 1e-4)

    def test_step_1_to_30_checkpoint_and_fresh_step_31_resume_with_negative_controls(self) -> None:
        res = run_fresh_step_31_gate(seed=2026)
        safe_payload(res)
        self.assertEqual(res["level"], "V1.5")
        self.assertEqual(res["V2"], 0)
        self.assertTrue(res["fresh_step_31"])
        self.assertTrue(res["passed"])

        for pname in ("long_seq", "update_heavy"):
            p_rep = res["profiles"][pname]
            self.assertTrue(p_rep["fresh_step_31"])
            self.assertTrue(p_rep["passed"])
            self.assertEqual(p_rep["scored_steps"], 30)
            self.assertEqual(p_rep["resume_step"], 31)
            self.assertEqual(p_rep["step_1_to_30_max_diff"], 0.0)
            self.assertEqual(p_rep["resume_loss_diff"], 0.0)
            self.assertEqual(p_rep["resume_param_diff"], 0.0)
            self.assertEqual(p_rep["resume_master_diff"], 0.0)
            self.assertGreater(p_rep["checkpoint_total_bytes"], 0)

        neg_opt = res["negative_controls"]["missing_optimizer_state"]
        self.assertFalse(neg_opt["passed"])
        self.assertTrue(neg_opt["defect_rejected"])
        self.assertGreater(neg_opt["resume_param_diff"], 0.0)

        neg_mst = res["negative_controls"]["missing_fp32_master_shards"]
        self.assertFalse(neg_mst["passed"])
        self.assertTrue(neg_mst["defect_rejected"])
        self.assertGreater(neg_mst["resume_master_diff"], 0.0)

    def test_veto_gates_reject_oom_implicit_sync_and_silent_fallback(self) -> None:
        prof = PROFILE_MAP["long_seq"]
        cases = (
            ("oom:", OpenBuildRecipe("bad_oom", 1, "oom", fused_projections=True, fused_ascend_ops=True, sync_mode="bucketed_async_zero2", inject_oom=True)),
            ("implicit_sync:", OpenBuildRecipe("bad_sync", 1, "sync", fused_projections=True, fused_ascend_ops=True, sync_mode="bucketed_async_zero2", inject_sync=True)),
            ("silent_fallback:", OpenBuildRecipe("bad_fb", 1, "fb", fused_projections=True, fused_ascend_ops=True, sync_mode="bucketed_async_zero2", inject_fallback=True)),
        )
        for prefix, bad_rec in cases:
            with self.subTest(veto=prefix):
                cap = (4 << 30) if prefix == "oom:" else (64 << 30)
                _, _, m = run_virtual_openbuild_profile(
                    bad_rec, prof, layers=2, steps=1, capacity_bytes=cap
                )
                reasons = evaluate_veto_reasons(m)
                self.assertTrue(
                    any(r.startswith(prefix) for r in reasons),
                    f"expected {prefix} in {reasons}",
                )

    def test_multi_gen_rsi_campaign_and_36l_full_depth_verification(self) -> None:
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "t06_out"
            summary = run_t06_rsi_campaign(
                out_dir,
                layers=2,
                steps=1,
                run_ablations=False,
                seed=2026,
            )
            safe_payload(summary)
            self.assertEqual(summary["schema"], SCHEMA_VERSION)
            self.assertEqual(summary["task"], TASK_CODE)
            self.assertEqual(summary["level"], "V1.5")
            self.assertFalse(summary["verified_npu"])
            self.assertEqual(summary["V2"], 0)
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["winner_recipe_id"], WINNER_DEFAULT_RECIPE.recipe_id)

            sp_naive = summary["metrics"]["speedup_vs_naive"]
            sp_strong = summary["metrics"]["speedup_vs_strong"]
            self.assertGreater(sp_naive["long_seq"], 1.15)
            self.assertGreater(sp_naive["update_heavy"], 2.0)
            self.assertGreater(sp_naive["geomean"], 1.6)
            self.assertGreater(sp_strong["geomean"], 1.05)

            fd = summary["full_depth_36l"]
            self.assertTrue(fd["verified"])
            self.assertEqual(fd["layers"], 36)
            self.assertEqual(fd["param_count"], 4_022_468_096)
            self.assertGreaterEqual(len(fd["attempts"]), 2)
            self.assertFalse(fd["attempts"][0]["accepted"])
            self.assertTrue(fd["attempts"][1]["accepted"])
            self.assertFalse(fd["winner"]["profiles"]["long_seq"]["oom"])
            self.assertFalse(fd["winner"]["profiles"]["update_heavy"]["oom"])

            for key, fname in summary["files"].items():
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"missing output file {key}: {fname}")
                raw_txt = fpath.read_text(encoding="utf-8")
                self.assertEqual(sanitize_text(raw_txt), raw_txt)
                obj = json.loads(raw_txt)
                safe_payload(obj)
                if "trace" in key:
                    self.assertGreater(len(obj.get("traceEvents", [])), 20)

    def test_persisted_36l_t06_results_directory_if_present(self) -> None:
        res_dir = REPO_ROOT / "agents" / "v44_pretrain_t01_t06" / "results" / "T06"
        summary_file = res_dir / "summary.json"
        if not summary_file.is_file():
            return

        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        safe_payload(summary)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["level"], "V1.5")
        self.assertEqual(summary["V2"], 0)
        self.assertEqual(summary["layers"], 36)
        self.assertEqual(summary["param_count"], 4_022_468_096)
        self.assertEqual(summary["winner_recipe_id"], WINNER_DEFAULT_RECIPE.recipe_id)
        self.assertGreater(summary["metrics"]["speedup_vs_naive"]["geomean"], 3.0)
        self.assertGreater(summary["metrics"]["speedup_vs_strong"]["geomean"], 1.8)
        self.assertTrue(summary["numerical_gate_cpu_fp64"]["passed"])
        self.assertTrue(summary["fresh_step_31_gate"]["passed"])
        self.assertEqual(summary["fresh_step_31_gate"]["long_seq_loss_diff"], 0.0)
        self.assertEqual(summary["fresh_step_31_gate"]["long_seq_param_diff"], 0.0)
        self.assertEqual(summary["fresh_step_31_gate"]["update_heavy_loss_diff"], 0.0)
        self.assertEqual(summary["fresh_step_31_gate"]["update_heavy_param_diff"], 0.0)

        for key, fname in summary["files"].items():
            fpath = res_dir / fname
            self.assertTrue(fpath.is_file(), f"missing persisted T06 artifact {key}: {fname}")
            if "trace" not in key:
                parsed = json.loads(fpath.read_text(encoding="utf-8"))
                safe_payload(parsed)

        gens = json.loads((res_dir / "generations.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(gens["generations"]), 5)
        self.assertTrue(
            any("oom:" in " ".join(v.get("veto_reasons", [])) for v in gens["vetoed_candidates"]),
            "expected aggressive 36L MBS=(4,16) without recompute to be recorded as OOM-vetoed",
        )
