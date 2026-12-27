"""AutoTango v4.3 tests for V1.5 upstream framework RSI loop (MindSpeed-LLM & TorchTitan-NPU).

Runs core evolutionary, profiler, TrainingHGR, Pareto archive, veto-gate, trace, HCCL tuner,
and deployment contract tests without requiring ``torch`` or upstream repository mounts
(compatible with Python 3.9 ``python3 -B -m unittest``), and exercises live upstream bridges
when available under ``refs_v4/.venv_real_rsi``.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from unittest import TestCase
from unittest.mock import patch

from autotango.training.hccl_vm_ext import simulate_tuner_first_hit
from autotango.training.storage import safe_payload
from autotango.training.virtual_runtime.contracts import (
    EventTape,
    VirtualAllocEvent,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualSyncEvent,
)
import autotango.training.virtual_runtime.upstream_rsi_loop as rsi_mod
from autotango.training.virtual_runtime.upstream_rsi_loop import (
    SCHEMA_VERSION,
    canonicalize_patches,
    run_rsi,
)


def _qwen3_4b_param_count(layers: int) -> int:
    """Exact tied-embedding Qwen3-4B parameter count for variable depth (2 or 36 layers)."""
    hidden = 2560
    intermediate = 9728
    heads = 32
    kv_heads = 8
    head_dim = 128
    vocab = 151936

    embed = vocab * hidden  # tied with LM head
    qkv_o = hidden * (heads * head_dim + 2 * kv_heads * head_dim) + (heads * head_dim) * hidden
    mlp = hidden * (2 * intermediate) + intermediate * hidden
    norms = 2 * hidden
    final_norm = hidden
    return embed + int(layers) * (qkv_o + mlp + norms) + final_norm


def _make_synthetic_upstream_bridge(
    framework: str,
    *,
    is_available: bool = True,
    inject_oom_patch: Optional[str] = None,
    inject_sync_patch: Optional[str] = None,
    inject_fallback_patch: Optional[str] = None,
    omit_applied_patch: Optional[str] = None,
    fail_tiny_patch: Optional[str] = None,
    drift_workload_patch: Optional[str] = None,
    inflate_graph_patch: Optional[str] = None,
    vacuous_negative_gate: bool = False,
    oom_at_36_without_checkpoint: bool = False,
) -> ModuleType:
    """Construct an in-memory contract-compliant upstream bridge producing real ``EventTape``s.

    Never imports ``torch`` so core tests execute identically in bare Python 3.9 and full venv.
    """
    is_ms = framework == "mindspeed-llm"
    mod_name = (
        "autotango.training.virtual_runtime.upstream_mindspeed_llm"
        if is_ms
        else "autotango.training.virtual_runtime.upstream_torchtitan_npu"
    )
    bridge = ModuleType(mod_name)
    bridge.PATCHES = (
        ("rmsnorm", "rope", "swiglu", "chunk_loss", "overlap", "checkpoint", "attention", "varlen")
        if is_ms
        else ("rmsnorm", "rope", "swiglu", "chunk_loss", "overlap", "checkpoint")
    )

    def available() -> bool:
        return bool(is_available)

    def run_step(
        patches: Iterable[str] = (),
        *,
        layers: int = 2,
        seq_len: int = 1024,
        world_size: int = 8,
    ) -> Tuple[EventTape, Dict[str, Any]]:
        pset: Set[str] = {str(p) for p in patches}
        applied: List[str] = []
        for name in bridge.PATCHES:
            if name in pset or (name == "attention" and "varlen" in pset and is_ms):
                if name != omit_applied_patch:
                    applied.append(name)

        param_count = _qwen3_4b_param_count(layers)
        if drift_workload_patch and drift_workload_patch in pset:
            param_count += 65536

        tape = EventTape()
        if inflate_graph_patch and inflate_graph_patch in pset:
            tape.info["graph"] = True

        hidden = 2560
        inter = 9728
        vocab = 151936
        next_sid = [1]

        def alloc(nbytes: int) -> int:
            sid = next_sid[0]
            next_sid[0] += 1
            tape.emit(VirtualAllocEvent, kind="alloc", storage_id=sid, tensor_id=sid, nbytes=nbytes)
            return sid

        def free(sid: int, nbytes: int) -> None:
            tape.emit(VirtualAllocEvent, kind="free", storage_id=sid, tensor_id=sid, nbytes=nbytes)

        # Step 0: model & optimizer resident setup allocations.
        tape.step = 0
        tape.phase = "setup"
        param_bytes = param_count * 2
        opt_bytes = (param_count * 8) // max(1, world_size) if "overlap" in applied else (param_count * 8)
        alloc(param_bytes)
        alloc(opt_bytes)

        # Step 1: causal forward / backward / optimizer step.
        tape.step = 1
        tape.phase = "forward"

        if inject_oom_patch and inject_oom_patch in pset:
            alloc(72 << 30)
        if oom_at_36_without_checkpoint and layers >= 36 and "checkpoint" not in applied:
            alloc(70 << 30)

        saved_layer_allocs: List[Tuple[int, int]] = []
        for _lyr in range(layers):
            # 1. Input RMSNorm
            if "rmsnorm" in applied:
                fb_mode = "silent_eager_fallback" if inject_fallback_patch == "rmsnorm" and "rmsnorm" in pset else "fused_hit"
                tape.emit(
                    VirtualOpEvent,
                    name="npu_rms_norm",
                    shapes=((1, seq_len, hidden), (hidden,)),
                    dtype="bfloat16",
                    fusion=fb_mode,
                )
            else:
                for op_n in ("aten::pow", "aten::mean", "aten::rsqrt", "aten::mul", "aten::mul"):
                    tape.emit(
                        VirtualOpEvent,
                        name=op_n,
                        shapes=((1, seq_len, hidden),),
                        dtype="float32",
                    )

            # 2. QKV Linear
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, hidden), (hidden, 6144)),
                dtype="bfloat16",
            )

            # 3. RoPE
            if "rope" in applied:
                fb_mode = "silent_eager_fallback" if inject_fallback_patch == "rope" and "rope" in pset else "fused_hit"
                tape.emit(
                    VirtualOpEvent,
                    name="npu_rotary_mul",
                    shapes=((1, seq_len, 32, 128), (1, seq_len, 1, 128), (1, seq_len, 1, 128)),
                    dtype="bfloat16",
                    fusion=fb_mode,
                )
            else:
                for op_n in ("aten::cat", "aten::mul", "aten::mul", "aten::add"):
                    tape.emit(
                        VirtualOpEvent,
                        name=op_n,
                        shapes=((1, seq_len, 32, 128),),
                        dtype="bfloat16",
                    )

            # 4. Causal Self-Attention
            if "varlen" in applied and is_ms:
                fb_mode = "silent_eager_fallback" if inject_fallback_patch == "varlen" and "varlen" in pset else "fused_hit"
                # TND packed varlen eliminates cross-document attention blocks (~0.62x effective quadratic work).
                eff_s = max(64, int(seq_len * 0.78))
                tape.emit(
                    VirtualOpEvent,
                    name="npu_fusion_attention",
                    shapes=((seq_len, 32, 128), (eff_s, 32, 128), (eff_s, 32, 128)),
                    dtype="bfloat16",
                    fusion=fb_mode,
                    detail="TND",
                )
            elif "attention" in applied and is_ms:
                fb_mode = "silent_eager_fallback" if inject_fallback_patch == "attention" and "attention" in pset else "fused_hit"
                tape.emit(
                    VirtualOpEvent,
                    name="npu_fusion_attention",
                    shapes=((1, seq_len, 32, 128), (1, seq_len, 32, 128), (1, seq_len, 32, 128)),
                    dtype="bfloat16",
                    fusion=fb_mode,
                    detail="BSND",
                )
            else:
                tape.emit(
                    VirtualOpEvent,
                    name="aten::bmm",
                    shapes=((32, seq_len, 128), (32, 128, seq_len)),
                    dtype="bfloat16",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::masked_fill",
                    shapes=((32, seq_len, seq_len),),
                    dtype="bfloat16",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::softmax",
                    shapes=((32, seq_len, seq_len),),
                    dtype="float32",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::bmm",
                    shapes=((32, seq_len, seq_len), (32, seq_len, 128)),
                    dtype="bfloat16",
                )

            # O-proj + post-attn RMSNorm + GateUp
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, 4096), (4096, hidden)),
                dtype="bfloat16",
            )
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, hidden), (hidden, 2 * inter)),
                dtype="bfloat16",
            )

            # 5. SwiGLU
            if "swiglu" in applied:
                fb_mode = "silent_eager_fallback" if inject_fallback_patch == "swiglu" and "swiglu" in pset else "fused_hit"
                tape.emit(
                    VirtualOpEvent,
                    name="npu_swiglu",
                    shapes=((1, seq_len, 2 * inter),),
                    dtype="bfloat16",
                    fusion=fb_mode,
                )
            else:
                for op_n in ("aten::silu", "aten::mul"):
                    tape.emit(
                        VirtualOpEvent,
                        name=op_n,
                        shapes=((1, seq_len, inter),),
                        dtype="bfloat16",
                    )

            # Down proj
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, inter), (inter, hidden)),
                dtype="bfloat16",
            )

            # Saved activations: full layer activations unless checkpointed.
            act_bytes = (
                seq_len * hidden * 2
                if "checkpoint" in applied
                else seq_len * (hidden * 6 + inter * 3) * 2
            )
            saved_layer_allocs.append((alloc(act_bytes), act_bytes))

        if inject_sync_patch and inject_sync_patch in pset:
            tape.emit(
                VirtualSyncEvent,
                name="aten::item",
                implicit=True,
                blocking=True,
                detail="illegal host scalar read",
            )

        # 6. Causal Cross-Entropy Loss (full vocab logits vs 4-chunk recomputed loss).
        if "chunk_loss" in applied:
            chunk_seq = max(1, seq_len // 4)
            chunk_bytes = chunk_seq * vocab * 4
            for _ in range(4):
                csid = alloc(chunk_bytes)
                tape.emit(
                    VirtualOpEvent,
                    name="aten::matmul",
                    shapes=((chunk_seq, hidden), (hidden, vocab)),
                    dtype="bfloat16",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::cross_entropy_loss",
                    shapes=((chunk_seq, vocab),),
                    dtype="float32",
                )
                free(csid, chunk_bytes)
            logits_alloc = None
        else:
            full_logits_bytes = seq_len * vocab * 6  # bf16 + fp32 materialized logits
            lsid = alloc(full_logits_bytes)
            logits_alloc = (lsid, full_logits_bytes)
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, hidden), (hidden, vocab)),
                dtype="bfloat16",
            )
            tape.emit(
                VirtualOpEvent,
                name="aten::cross_entropy_loss",
                shapes=((seq_len, vocab),),
                dtype="float32",
            )

        # Backward phase.
        tape.phase = "backward"
        if "chunk_loss" in applied:
            chunk_seq = max(1, seq_len // 4)
            for _ in range(4):
                tape.emit(
                    VirtualOpEvent,
                    name="aten::matmul",
                    shapes=((chunk_seq, hidden), (hidden, vocab)),
                    dtype="bfloat16",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::matmul",
                    shapes=((chunk_seq, vocab), (vocab, hidden)),
                    dtype="bfloat16",
                )
        else:
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, vocab), (vocab, hidden)),
                dtype="bfloat16",
            )
            if logits_alloc is not None:
                free(logits_alloc[0], logits_alloc[1])

        ranks_tuple = tuple(range(world_size))
        per_layer_comm_bytes = max(65536, ((param_count - vocab * hidden) * 2) // max(1, layers))
        rs_comm_ids: List[int] = []

        for lyr_idx in range(layers - 1, -1, -1):
            if "checkpoint" in applied:
                # Activation recomputation adds layer forward GEMMs during backward.
                tape.emit(
                    VirtualOpEvent,
                    name="aten::matmul",
                    shapes=((seq_len, hidden), (hidden, 6144)),
                    dtype="bfloat16",
                )
                tape.emit(
                    VirtualOpEvent,
                    name="aten::matmul",
                    shapes=((seq_len, hidden), (hidden, 2 * inter)),
                    dtype="bfloat16",
                )
            # Layer backward GEMMs.
            last_comp = tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((seq_len, hidden), (hidden, 2 * inter)),
                dtype="bfloat16",
            )
            tape.emit(
                VirtualOpEvent,
                name="aten::matmul",
                shapes=((2 * inter, seq_len), (seq_len, hidden)),
                dtype="bfloat16",
            )
            sid, abytes = saved_layer_allocs[lyr_idx]
            free(sid, abytes)

            if "overlap" in applied and world_size > 1:
                # Async reduce_scatter launched on comm stream concurrently with remaining backward!
                ev_comm = tape.emit(
                    VirtualCommEvent,
                    stream="comm",
                    name="hccl:reduce_scatter_tensor",
                    group="world",
                    ranks=ranks_tuple,
                    nbytes=per_layer_comm_bytes,
                    async_op=True,
                    deps=(last_comp.id,),
                )
                rs_comm_ids.append(ev_comm.id)

        # Optimizer phase.
        tape.phase = "optimizer"
        if "overlap" in applied and world_size > 1:
            shard_elems = max(1024, param_count // (world_size * max(1, layers)))
            ag_ids: List[int] = []
            for cid in rs_comm_ids:
                opt_ev = tape.emit(
                    VirtualOpEvent,
                    name="aten::_fused_adamw",
                    shapes=((shard_elems,),),
                    dtype="float32",
                    deps=(cid,),
                )
                ag_ev = tape.emit(
                    VirtualCommEvent,
                    stream="comm",
                    name="hccl:all_gather_into_tensor",
                    group="world",
                    ranks=ranks_tuple,
                    nbytes=per_layer_comm_bytes,
                    async_op=True,
                    deps=(opt_ev.id,),
                )
                ag_ids.append(ag_ev.id)
            if ag_ids:
                tape.emit(VirtualSyncEvent, name="work.wait", blocking=False, deps=tuple(ag_ids))
        else:
            if world_size > 1:
                ar_ev = tape.emit(
                    VirtualCommEvent,
                    stream="comm",
                    name="hccl:all_reduce",
                    group="world",
                    ranks=ranks_tuple,
                    nbytes=param_count * 2,
                    async_op=False,
                    deps=(tape.last["compute"],),
                )
                tape.emit(VirtualSyncEvent, name="all_reduce_sync", blocking=False, deps=(ar_ev.id,))
            tape.emit(
                VirtualOpEvent,
                name="aten::adamw",
                shapes=((param_count,),),
                dtype="float32",
            )

        info: Dict[str, Any] = {
            "model_module": (
                "mindspeed_llm.tasks.models.spec.qwen3_spec"
                if is_ms
                else "torchtitan.models.qwen3.model"
            ),
            "model_class": "GPTModel" if is_ms else "Qwen3Model",
            "param_count": param_count,
            "layers": layers,
            "seq_len": seq_len,
            "world_size": world_size,
            "patches": [str(p) for p in patches],
            "applied": applied,
        }
        return tape, info

    def tiny_gate(patches: Iterable[str] = (), *, corrupt: bool = False) -> Dict[str, Any]:
        pset = {str(p) for p in patches}
        if corrupt:
            if vacuous_negative_gate:
                return {
                    "passed": True,
                    "loss_diff": 0.0,
                    "grad_diff": 0.0,
                    "update_diff": 0.0,
                    "scope": "cpu_fp64_reference",
                }
            return {
                "passed": False,
                "loss_diff": 0.4821,
                "grad_diff": 1.1375,
                "update_diff": 0.0094,
                "scope": "cpu_fp64_reference_corrupted",
            }
        if fail_tiny_patch and fail_tiny_patch in pset:
            return {
                "passed": False,
                "loss_diff": 0.251,
                "grad_diff": 0.893,
                "update_diff": 0.012,
                "scope": "cpu_fp64_reference",
                "detail": f"numerical mismatch in {fail_tiny_patch}",
            }
        return {
            "passed": True,
            "loss_diff": 1.2e-4,
            "grad_diff": 3.5e-4,
            "update_diff": 4.1e-6,
            "scope": "cpu_fp64_reference",
        }

    def deployment(patches: Iterable[str] = ()) -> Dict[str, Any]:
        plist = [str(p) for p in patches]
        return {
            "framework": framework,
            "patches": plist,
            "recipe": {
                "model": "Qwen3-4B",
                "active_patches": plist,
                "bf16": True,
                "tied_embeddings": True,
            },
            "env": {
                "HCCL_BUFFSIZE": "256",
            },
        }

    def hardware_step(model: Any, tokens: Any, labels: Any, patches: Iterable[str] = (), **kwargs: Any) -> Any:
        return {"patches": list(patches), "kwargs": kwargs}

    bridge.available = available  # type: ignore[attr-defined]
    bridge.run_step = run_step  # type: ignore[attr-defined]
    bridge.tiny_gate = tiny_gate  # type: ignore[attr-defined]
    bridge.deployment = deployment  # type: ignore[attr-defined]
    bridge.hardware_step = hardware_step  # type: ignore[attr-defined]
    return bridge


class UpstreamRSILoopTests(TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_root = Path(tmp.name)

    def test_signature_patch_canonicalization_and_input_validation(self) -> None:
        sig = inspect.signature(run_rsi)
        self.assertEqual(
            list(sig.parameters.keys()),
            ["framework", "out_dir", "generations", "layers", "seq_len", "world_size", "full_depth"],
        )
        self.assertEqual(sig.parameters["generations"].default, 3)
        self.assertEqual(sig.parameters["layers"].default, 2)
        self.assertEqual(sig.parameters["seq_len"].default, 1024)
        self.assertEqual(sig.parameters["world_size"].default, 8)
        self.assertIs(sig.parameters["full_depth"].default, True)

        ms_allowed = ("rmsnorm", "rope", "swiglu", "chunk_loss", "overlap", "checkpoint", "attention", "varlen")
        self.assertEqual(
            canonicalize_patches(["varlen", "rmsnorm"], ms_allowed),
            ("rmsnorm", "attention", "varlen"),
        )
        tt_allowed = ("rmsnorm", "rope", "swiglu", "chunk_loss", "overlap", "checkpoint")
        self.assertEqual(
            canonicalize_patches(["overlap", "varlen", "rmsnorm"], tt_allowed),
            ("rmsnorm", "overlap"),
        )

        with self.assertRaises(ValueError):
            run_rsi("invalid-fw", self.tmp_root)
        with self.assertRaises(ValueError):
            run_rsi("both", self.tmp_root)
        with self.assertRaises(ValueError):
            run_rsi("mindspeed-llm", self.tmp_root, generations=0)
        with self.assertRaises(ValueError):
            run_rsi("mindspeed-llm", self.tmp_root, layers=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_rsi("torchtitan-npu", self.tmp_root, full_depth=1)  # type: ignore[arg-type]

        link_out = self.tmp_root / "symlink_out"
        real_target = self.tmp_root / "real_target"
        real_target.mkdir()
        link_out.symlink_to(real_target)
        with self.assertRaises(PermissionError):
            run_rsi("mindspeed-llm", link_out)

    def test_unavailable_bridge_returns_skipped_and_writes_summary(self) -> None:
        unavail_bridge = _make_synthetic_upstream_bridge("mindspeed-llm", is_available=False)
        with patch.object(
            rsi_mod,
            "_load_bridge",
            return_value=(None, "upstream repository mount unavailable"),
        ):
            res = run_rsi("mindspeed-llm", self.tmp_root / "skip_run")
        self.assertEqual(res["status"], "skipped")
        self.assertTrue(res["skipped"])
        self.assertFalse(res["available"])
        self.assertEqual(res["level"], "V1.5")
        self.assertFalse(res["verified_npu"])
        self.assertEqual(res["V2"], 0)
        summary_file = self.tmp_root / "skip_run" / "mindspeed-llm" / "summary.json"
        self.assertTrue(summary_file.is_file())
        loaded = json.loads(summary_file.read_text("utf-8"))
        self.assertEqual(loaded, safe_payload(res))
        self.assertNotIn(str(self.tmp_root), json.dumps(loaded))

        # Also test importlib returning a bridge whose available() is False.
        with patch("autotango.training.virtual_runtime.upstream_rsi_loop.importlib.import_module", return_value=unavail_bridge):
            res2 = run_rsi("mindspeed-llm", self.tmp_root / "skip_run2")
        self.assertTrue(res2["skipped"])
        self.assertEqual(res2["status"], "skipped")

    def test_core_three_generation_rsi_without_mounts_both_frameworks(self) -> None:
        for fw in ("mindspeed-llm", "torchtitan-npu"):
            with self.subTest(framework=fw):
                bridge = _make_synthetic_upstream_bridge(fw)
                out_dir = self.tmp_root / f"core_{fw}"
                with patch.object(rsi_mod, "_load_bridge", return_value=(bridge, "ready")):
                    summary = run_rsi(
                        fw,
                        out_dir,
                        generations=3,
                        layers=2,
                        seq_len=1024,
                        world_size=8,
                        full_depth=True,
                    )

                safe_payload(summary)
                raw_json = json.dumps(summary)
                self.assertNotIn(str(self.tmp_root), raw_json)

                # Strict V1.5 / V2=0 evidence isolation.
                self.assertEqual(summary["schema"], SCHEMA_VERSION)
                self.assertEqual(summary["framework"], fw)
                self.assertEqual(summary["status"], "ready")
                self.assertFalse(summary["skipped"])
                self.assertTrue(summary["passed"])
                self.assertEqual(summary["level"], "V1.5")
                self.assertFalse(summary["verified_npu"])
                self.assertEqual(summary["V2"], 0)
                self.assertEqual(summary["v2_receipts"], 0)

                # Fixed workload check.
                self.assertTrue(summary["workload"]["fixed_workload_verified"])
                self.assertEqual(summary["workload"]["param_count"], _qwen3_4b_param_count(2))

                # Multi-candidate dynamic generations baseline (0) -> 1, 2, 3 with TrainingHGR guidance.
                gens = summary["generations"]
                self.assertEqual(len(gens), 4)
                self.assertEqual(gens[0]["generation"], 0)
                for g_idx in (1, 2, 3):
                    g_rec = gens[g_idx]
                    self.assertEqual(g_rec["generation"], g_idx)
                    self.assertGreaterEqual(len(g_rec["candidates"]), 2)
                    self.assertIsNotNone(g_rec["hgr_retrieval"])
                    self.assertGreater(len(g_rec["hgr_retrieval"]["hits"]), 0)
                    self.assertGreater(len(g_rec["hgr_retrieval"]["guard_ids"]), 0)
                    for cand in g_rec["candidates"]:
                        # Exact profile & hotspots retained on EVERY candidate even if rejected.
                        self.assertIn("step_time_ms", cand["profile"])
                        self.assertIn("memory", cand["profile"])
                        self.assertIn("hot_ops", cand["hotspots"])
                        self.assertGreater(len(cand["hotspots"]["hot_ops"]), 0)

                # Real speedup, fusion hits, and comm overlap gains.
                self.assertGreater(summary["speedup"], 1.15)
                self.assertLess(
                    summary["best"]["profile"]["step_time_ms"],
                    summary["baseline"]["profile"]["step_time_ms"],
                )
                self.assertGreater(
                    summary["best"]["profile"]["fused_hits"],
                    summary["baseline"]["profile"]["fused_hits"],
                )
                self.assertGreater(
                    summary["best"]["profile"]["comm_overlap_ratio"],
                    summary["baseline"]["profile"]["comm_overlap_ratio"],
                )
                if fw == "mindspeed-llm":
                    self.assertIn("varlen", summary["winner_patches"])
                    self.assertIn("attention", summary["winner_patches"])

                # Pareto archive holds both throughput champion and lower-HBM chunk_loss/checkpoint elite(s).
                pareto = summary["pareto_archive"]
                self.assertEqual(pareto["level"], "V1.5")
                self.assertEqual(pareto["V2"], 0)
                self.assertGreater(pareto["hypervolume"], 0.0)
                self.assertGreaterEqual(pareto["frontier_size"], 2)

                # Rejections & lessons retained with exact profiles and hotspots, capped at L0/L1 maturity.
                self.assertGreaterEqual(len(summary["rejections"]), 1)
                self.assertGreaterEqual(len(summary["lessons"]), 1)
                for rej in summary["rejections"]:
                    self.assertFalse(rej["accepted"])
                    self.assertIn("step_time_ms", rej["profile"])
                    self.assertGreater(len(rej["hotspots"]["hot_ops"]), 0)
                self.assertIn(
                    summary["knowledge"]["max_posterior_maturity"],
                    ("L0_EPISODE", "L1_PATTERN"),
                )

                # Full-depth 36-layer smoke test with best patches.
                smoke = summary["full_depth_smoke"]
                self.assertTrue(smoke["enabled"])
                self.assertTrue(smoke["passed"])
                self.assertEqual(smoke["info"]["layers"], 36)
                self.assertEqual(smoke["info"]["param_count"], _qwen3_4b_param_count(36))
                self.assertGreater(smoke["profile"]["step_time_ms"], summary["best"]["profile"]["step_time_ms"])

                # Negative tiny numerical gate (corrupt=True rejected).
                neg = summary["negative_tiny_gate"]
                self.assertTrue(neg["corrupt_injected"])
                self.assertTrue(neg["corrupt_rejected"])
                self.assertFalse(neg["negative_result"]["passed"])
                self.assertTrue(neg["positive_winner_result"]["passed"])

                # HCCL tuner JSON verified via existing simulate_tuner_first_hit.
                tuner = summary["hccl_tuner"]
                self.assertTrue(tuner["first_hit_verified"])
                self.assertGreater(tuner["rule_count"], 0)
                tuner_cfg = tuner["config"]
                for kind, sec in tuner_cfg["op_types"].items():
                    for rule in sec["rules"]:
                        matched, modified, _ = simulate_tuner_first_hit(
                            tuner_cfg,
                            kind,
                            ranks=8,
                            nbytes=rule["match"]["min_bytes"],
                            dtype=rule["match"]["data_type"],
                        )
                        self.assertTrue(matched)
                        self.assertGreater(modified, 0)

                # Deployable patch recipe & hardware invocation.
                deploy = summary["deployment"]
                self.assertFalse(deploy["virtual_imports_at_runtime"])
                self.assertTrue(deploy["hardware_step_available"])
                self.assertEqual(deploy["env"]["HCCL_ALG_CONFIG_FILE"], "hccl_tuner_config.json")
                self.assertTrue(deploy["invocation"]["cli"])
                self.assertIn("hardware_step", deploy["invocation"]["python_hardware_step"])

                # Verify all files written on disk under Path(out_dir)/framework.
                fw_dir = out_dir / fw
                for key, rel_path in summary["files"].items():
                    disk_file = fw_dir / rel_path
                    self.assertTrue(disk_file.is_file(), f"missing {key} file {rel_path}")
                    parsed = json.loads(disk_file.read_text("utf-8"))
                    safe_payload(parsed)
                    if "trace" in key:
                        self.assertGreater(len(parsed.get("traceEvents", [])), 10)

    def test_veto_gates_oom_sync_fallback_missing_applied_numerical_and_36_layer_fallback(self) -> None:
        cases = (
            ("oom", {"inject_oom_patch": "rope"}, "oom:"),
            ("implicit_sync", {"inject_sync_patch": "swiglu"}, "implicit_sync:"),
            ("silent_fallback", {"inject_fallback_patch": "rmsnorm"}, "silent_fallback:"),
            ("missing_applied", {"omit_applied_patch": "rope"}, "missing_applied:"),
            ("numerical_gate", {"fail_tiny_patch": "swiglu"}, "numerical_gate:"),
            ("workload_mismatch", {"drift_workload_patch": "rope"}, "workload_mismatch:"),
            ("inflated_credit", {"inflate_graph_patch": "rope"}, "inflated_credit:"),
        )

        for label, kw, expected_prefix in cases:
            with self.subTest(veto=label):
                bad_patch = next(iter(kw.values()))
                bridge = _make_synthetic_upstream_bridge("torchtitan-npu", **kw)
                out_dir = self.tmp_root / f"veto_{label}"
                with patch.object(rsi_mod, "_load_bridge", return_value=(bridge, "ready")):
                    summary = run_rsi(
                        "torchtitan-npu",
                        out_dir,
                        generations=3,
                        layers=2,
                        seq_len=512,
                        world_size=8,
                        full_depth=False,
                    )

                # Bad patch must NEVER appear in the winner or Pareto frontier!
                self.assertNotIn(bad_patch, summary["winner_patches"])
                for pt in summary["pareto_archive"]["frontier"]:
                    self.assertNotIn(bad_patch, pt["patches"])

                # Fault isolation still finds a speedup from remaining healthy patches!
                self.assertGreater(summary["speedup"], 1.05)

                # Vetoed candidate is recorded in rejections with exact profile, hotspots, and lesson!
                matching_rejs = [
                    r
                    for r in summary["rejections"]
                    if r["verdict"] == "vetoed"
                    and any(reason.startswith(expected_prefix) for reason in r["reasons"])
                ]
                self.assertGreaterEqual(len(matching_rejs), 1)
                for r in matching_rejs:
                    self.assertIn("step_time_ms", r["profile"])
                    self.assertIn("hot_ops", r["hotspots"])
                    self.assertGreater(len(r["hotspots"]["hot_ops"]), 0)
                self.assertTrue(
                    any(expected_prefix.rstrip(":") in json.dumps(les) for les in summary["lessons"])
                )

        # Vacuous negative tiny gate (corrupt=True passing) must mark summary["passed"] == False!
        vacuous_bridge = _make_synthetic_upstream_bridge("torchtitan-npu", vacuous_negative_gate=True)
        with patch.object(rsi_mod, "_load_bridge", return_value=(vacuous_bridge, "ready")):
            vac_summary = run_rsi(
                "torchtitan-npu",
                self.tmp_root / "vacuous_neg",
                generations=1,
                layers=2,
                seq_len=512,
                world_size=8,
                full_depth=False,
            )
        self.assertFalse(vac_summary["negative_tiny_gate"]["corrupt_rejected"])
        self.assertFalse(vac_summary["passed"])

        # 36-layer full-depth OOM fallback promotes the 'checkpoint' memory-Pareto frontier elite!
        depth36_bridge = _make_synthetic_upstream_bridge(
            "torchtitan-npu", oom_at_36_without_checkpoint=True
        )
        with patch.object(rsi_mod, "_load_bridge", return_value=(depth36_bridge, "ready")):
            d36_summary = run_rsi(
                "torchtitan-npu",
                self.tmp_root / "depth36_fallback",
                generations=3,
                layers=2,
                seq_len=512,
                world_size=8,
                full_depth=True,
            )
        self.assertTrue(d36_summary["passed"])
        self.assertTrue(d36_summary["full_depth_smoke"]["passed"])
        self.assertIn("checkpoint", d36_summary["winner_patches"])
        self.assertGreaterEqual(len(d36_summary["full_depth_smoke"]["attempts"]), 2)

    def test_cli_and_studio_snapshot_projection_without_mounts(self) -> None:
        import argparse
        import io
        from contextlib import redirect_stdout
        from autotango.studio.training_snapshot import build_training_snapshot
        from autotango.training.commands import cmd_train_upstream_rsi
        from autotango.training.storage import TrainingStore

        ms_bridge = _make_synthetic_upstream_bridge("mindspeed-llm")
        tt_bridge = _make_synthetic_upstream_bridge("torchtitan-npu")

        def fake_loader(fw: str) -> Tuple[Optional[Any], str]:
            return (ms_bridge if fw == "mindspeed-llm" else tt_bridge), "ready"

        store_dir = self.tmp_root / "store"
        out_dir = self.tmp_root / "cli_out"
        args = argparse.Namespace(
            store=store_dir,
            framework="both",
            generations=2,
            layers=2,
            seq_len=512,
            world_size=8,
            slice_only=False,
            out_dir=out_dir,
        )
        buf = io.StringIO()
        with patch.object(rsi_mod, "_load_bridge", side_effect=fake_loader), redirect_stdout(buf):
            rc = cmd_train_upstream_rsi(args)
        self.assertEqual(rc, 0)
        cli_payload = json.loads(buf.getvalue())
        self.assertEqual(cli_payload["level"], "V1.5")
        self.assertEqual(cli_payload["V2"], 0)
        self.assertTrue(cli_payload["frameworks"]["mindspeed-llm"]["passed"])
        self.assertTrue(cli_payload["frameworks"]["torchtitan-npu"]["passed"])

        snap = build_training_snapshot(TrainingStore(store_dir))
        self.assertIsNotNone(snap.upstream_rsi)
        assert snap.upstream_rsi is not None
        for fw in ("mindspeed-llm", "torchtitan-npu"):
            card = snap.upstream_rsi[fw]
            self.assertEqual(card["level"], "V1.5")
            self.assertFalse(card["verified_npu"])
            self.assertEqual(card["V2"], 0)
            self.assertGreater(card["speedup"], 1.0)
            self.assertTrue(card["full_depth_passed"])

    def test_live_upstream_mindspeed_llm_or_skip(self) -> None:
        bridge, reason = rsi_mod._load_bridge("mindspeed-llm")
        if bridge is None:
            res = run_rsi("mindspeed-llm", self.tmp_root / "live_ms_skip")
            self.assertTrue(res["skipped"])
            self.skipTest(f"mindspeed-llm upstream bridge unavailable ({reason})")
        res = run_rsi(
            "mindspeed-llm",
            self.tmp_root / "live_ms",
            generations=3,
            layers=2,
            seq_len=1024,
            world_size=8,
            full_depth=True,
        )
        self.assertFalse(res["skipped"])
        self.assertEqual(res["level"], "V1.5")
        self.assertEqual(res["V2"], 0)
        self.assertTrue(res["passed"])
        self.assertGreater(res["speedup"], 1.0)

    def test_live_upstream_torchtitan_npu_or_skip(self) -> None:
        bridge, reason = rsi_mod._load_bridge("torchtitan-npu")
        if bridge is None:
            res = run_rsi("torchtitan-npu", self.tmp_root / "live_tt_skip")
            self.assertTrue(res["skipped"])
            self.skipTest(f"torchtitan-npu upstream bridge unavailable ({reason})")
        res = run_rsi(
            "torchtitan-npu",
            self.tmp_root / "live_tt",
            generations=3,
            layers=2,
            seq_len=1024,
            world_size=8,
            full_depth=True,
        )
        self.assertFalse(res["skipped"])
        self.assertEqual(res["level"], "V1.5")
        self.assertEqual(res["V2"], 0)
        self.assertTrue(res["passed"])
        self.assertGreater(res["speedup"], 1.0)
