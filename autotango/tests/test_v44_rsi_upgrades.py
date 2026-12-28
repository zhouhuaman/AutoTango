"""Small, offline regression probes for pre-training integration."""
import gc
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn import functional as F

from autotango.tests.training_fixtures import pair, sample_result
from autotango.training.archive import ParetoMapElites, behavior_cell
from autotango.training.contracts import TrainingGenome, fsir_id
from autotango.training.ports import Candidate
from autotango.training.virtual_runtime import (EventTape, HardwareOpLUT, VirtualAllocEvent,
    VirtualDispatchMode, VirtualNPUShim, VirtualOpEvent, VirtualSyncEvent)
from autotango.training.virtual_runtime.pretrain_suite import FROZEN, audit_task, run_pretrain_rsi
from autotango.training.virtual_runtime.rsi_upgrades import (WorkloadContract, project_full_depth,
    verify_checkpoint_resume_gate, verify_four_gate_doc_isolation, verify_weight_conversion_gate,
    verify_workload_lock)
from autotango.training.virtual_runtime.upstream_training import streaming_chunked_loss


class Dispatch(TestCase):
    def test_host_counter_and_device_sync(self):
        tape = EventTape()
        with VirtualDispatchMode(tape):
            p = torch.nn.Parameter(torch.ones(3))
            opt = torch.optim.AdamW([p], foreach=False)
            for i, phase in enumerate(("setup", "update", "forward"), 1):
                tape.phase = phase
                p.grad = torch.ones_like(p)
                opt.step()
                self.assertEqual(opt.state[p]["step"].item(), i)
            self.assertFalse(any(isinstance(e, VirtualSyncEvent) for e in tape.events))
            p.sum().item()
            self.assertEqual([e.name for e in tape.events if isinstance(e, VirtualSyncEvent) and e.implicit], ["item"])

    def test_swap_and_storage_lifetime(self):
        tape = EventTape()
        future = torch.__future__
        self.addCleanup(future.set_swap_module_params_on_conversion,
                        future.get_swap_module_params_on_conversion())
        future.set_swap_module_params_on_conversion(True)
        with VirtualDispatchMode(tape) as mode:
            model = torch.nn.Sequential(torch.nn.Conv1d(8, 8, 3), torch.nn.Linear(8, 8))
            model.to(torch.bfloat16)
            self.assertEqual(model[0].weight.dtype, torch.bfloat16)
            alias = model[1].weight.detach()
            key = alias.untyped_storage()._cdata
            del model
            gc.collect()
            self.assertIn(key, mode.storages)
            del alias
            gc.collect()
            self.assertFalse(mode.storages)
        events = [e for e in tape.events if isinstance(e, VirtualAllocEvent)]
        self.assertCountEqual([e.storage_id for e in events if e.kind == "alloc"],
                              [e.storage_id for e in events if e.kind == "free"])

    def test_conv_and_causal_meta(self):
        tape = EventTape()
        with VirtualNPUShim(tape) as shim, VirtualDispatchMode(tape):
            x = torch.empty(2, 4, 12, requires_grad=True)
            w = torch.empty(8, 2, 3, requires_grad=True)
            F.conv1d(x, w, groups=2).sum().backward()
            args = [torch.empty(*s, dtype=torch.bfloat16, requires_grad=True)
                    for s in ((24, 4), (4, 3), (4,))]
            y = shim.npu_causal_conv1d(*args, activation="silu", cu_seqlens=[0, 12, 24])
            y.sum().backward()
            self.assertEqual(y.shape, args[0].shape)
            self.assertTrue(all(x.grad.shape == x.shape for x in args))
            shim.npu_causal_conv1d(*args, cu_seqlens=[12, 12, 24])
        ops = [e for e in tape.events if isinstance(e, VirtualOpEvent)]
        conv = [e.flops for e in ops if e.name.startswith("aten.convolution")]
        self.assertEqual(conv, [1920, 3840])
        fused = [e for e in ops if "causal_conv" in e.name]
        self.assertEqual([e.flops for e in fused[:2]], [576, 1152])
        self.assertEqual([e.fusion for e in fused], ["fused_hit", "fused_hit", "silent_eager_fallback"])

    def test_lut_cpu_sdpa_and_convolutions(self):
        slow, fast = HardwareOpLUT("910B2"), HardwareOpLUT("950DT")
        for name in ("npu_causal_conv1d", "aten.convolution.default", "aten.convolution_backward.default"):
            e = VirtualOpEvent(name=name, flops=200000000, bytes_accessed=134217728, dtype="bfloat16")
            self.assertLess(fast.estimate_ms(e), slow.estimate_ms(e))
            self.assertGreater(slow.estimate_ms(e), slow.estimate_ms(replace(e, bytes_accessed=1024)))
        for suffix in ("", "_backward"):
            cpu = VirtualOpEvent(name="aten._scaled_dot_product_flash_attention_for_cpu" + suffix + ".default",
                                 shapes=((1, 8, 2048, 64),) * 3, dtype="bfloat16")
            fa = replace(cpu, name="npu_fusion_attention" + suffix, fusion="fused_hit")
            self.assertNotEqual(slow.classify_op(cpu.name), "FA")
            self.assertEqual(slow.classify_op(fa.name), "FA")
            self.assertGreater(slow.estimate_ms(cpu), slow.estimate_ms(fa))


class Training(TestCase):
    def test_streaming_head_calls_and_gradients(self):
        for bias in (None, torch.randn(19, dtype=torch.float64, requires_grad=True)):
            h = torch.randn(2, 7, 4, dtype=torch.float64, requires_grad=True)
            w = torch.randn(19, 4, dtype=h.dtype, requires_grad=True)
            y = torch.arange(14)
            y[::3] = -100
            inputs = (h, w) if bias is None else (h, w, bias)
            reference = 2.3 * F.cross_entropy(F.linear(h.flatten(0, 1), w, bias), y)
            with patch.object(F, "linear", wraps=F.linear) as head:
                result = 2.3 * streaming_chunked_loss(h, w, bias, y, chunks=4)
                actual = torch.autograd.grad(result, inputs)
                self.assertEqual(head.call_count, 4)
            torch.testing.assert_close(result, reference)
            for a, b in zip(actual, torch.autograd.grad(reference, inputs)):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_streaming_fake_gemm_budget(self):
        tape = EventTape(phase="forward")
        with VirtualDispatchMode(tape):
            h = torch.empty(8, 16, dtype=torch.bfloat16, requires_grad=True)
            w = torch.empty(30, 16, dtype=h.dtype, requires_grad=True)
            loss = streaming_chunked_loss(h, w, None, torch.zeros(8, dtype=torch.long))
            tape.phase = "backward"
            loss.backward()
        gemms = [e for e in tape.events if isinstance(e, VirtualOpEvent) and "mm" in e.name]
        self.assertEqual(sum(e.flops for e in gemms), 6 * 8 * 16 * 30)
        self.assertTrue(all(e.phase == "forward" for e in gemms))

    def test_archive_preserves_dominated_topology(self):
        f, _ = pair()
        archive = ParetoMapElites()
        for i, (tp, shard, ac) in enumerate(((2, 2, "none"), (1, 4, "none"), (1, 4, "selective"),
                                            (1, 2, "none"), (1, 1, "none"))):
            g = replace(f, parallel=replace(f.parallel, world_size=4, tp=tp, dp_shard=shard,
                                            dp_replicate=4 // (tp * shard)), sched=replace(f.sched, recompute=ac))
            genome = TrainingGenome("g" + str(i), fsir_id(g), (), "op", ("parallel",), 17, i)
            r = sample_result()
            archive.insert(Candidate(g, genome), replace(r, trial_id="t" + str(i), fsir_id=genome.fsir_id,
                           genome_id=genome.genome_id, metrics=replace(r.metrics, step_ns=100 + i)))
        self.assertEqual(len(archive.snapshot().cells), 5)
        self.assertEqual(len(archive.snapshot().frontier), 1)
        self.assertEqual(behavior_cell(f), ("0", "0", "eager", "none"))

    def test_dense_910b2(self):
        from autotango.training.virtual_runtime.pretrain_t01_t03 import _recall
        profile = dict(hotspots=dict(hot_ops=[("aten.mm.default", 1)]), exposed_ms=1,
                       memory=dict(peak_reserved_bytes=10 << 30))
        hits = _recall("T01", profile, [])["hits"]
        self.assertTrue(hits)
        for hit in hits:
            self.assertNotRegex(hit["atom"], "GRPO|MTP")


class Gates(TestCase):
    def test_workload_lock(self):
        ends = list(range(128, 2049, 128))
        c = WorkloadContract(4022468096, 2205810176, [["embed", "head"]], 1, 2, 1, 1,
                             16, 1, 16, ends, 2032)
        ends.clear()
        self.assertEqual(len(c.cu_seqlens), 16)
        self.assertTrue(verify_workload_lock(c, replace(c)))
        for change in (dict(dp=2, tp=1, accum=8), dict(tied_aliases=()), dict(rank_params=4022468096),
                       dict(logical_params=123), dict(cu_seqlens=(512, 1024, 1536, 2048)),
                       dict(valid_labels=2044), dict(mbs=2, accum=8), dict(ep=2), dict(pp=2)):
            self.assertFalse(verify_workload_lock(c, replace(c, **change)))
        with self.assertRaises(ValueError):
            replace(c, gbs=32)

    def test_affine_warning(self):
        a, b = dict(peak_gib=20.457695, step_ms=345), dict(peak_gib=23.981174, step_ms=458)
        p = project_full_depth(a, b)
        self.assertAlmostEqual(p["peak_gib"], 80.36, places=2)
        self.assertEqual(p["boundary"]["step_ms"], 232)
        self.assertTrue(p["oom"])
        self.assertIn("hbm_oom_projected", p["signals"])
        self.assertFalse(project_full_depth(a, b, 8)["signals"])
        for bad in (dict(layers=2), dict(peak_gib=float("nan")), dict(step_ms=0)):
            with self.assertRaises(ValueError):
                project_full_depth(a, dict(b, **bad))

    def test_independent_document_controls(self):
        tokens = torch.arange(9)
        labels = torch.tensor([1, 2, -100, 4, 5, -100, 7, 8, -100])
        pos = tokens % 3
        allow = torch.block_diag(*[torch.ones(3, 3, dtype=torch.bool).tril()] * 3)
        def check():
            return verify_four_gate_doc_isolation(tokens, labels, pos, allow, [3, 6, 9])
        self.assertTrue(check()["passed"])
        for i, j, key in ((1, 0, "no_leakage"), (3, 5, "future_isolated"), (6, 5, "documents_isolated")):
            allow[i, j].logical_not_()
            self.assertFalse(check()[key])
            self.assertFalse(check()["passed"])
            allow[i, j].logical_not_()
        labels[5] = 6
        self.assertFalse(check()["labels_aligned"])

    def test_sharded_checkpoint_and_omissions(self):
        class Trainer:
            def __init__(self, seed):
                self.state = dict(parameters=torch.tensor([seed], dtype=torch.bfloat16),
                                  fp32_master_shards=torch.tensor([float(seed)]), optimizer_states=[0], step=0)

            def run_one_step(self):
                s = self.state
                s["step"] += 1
                s["optimizer_states"][0] += s["step"]
                s["fp32_master_shards"].add_(0.001 * s["optimizer_states"][0])
                s["parameters"].copy_(s["fp32_master_shards"])
                return s["fp32_master_shards"].item()

            def state_dict(self):
                return self.state

            def load_state_dict(self, state):
                self.state.update(state)

        self.assertTrue(verify_checkpoint_resume_gate(Trainer)["passed"])
        for field in ("optimizer_states", "fp32_master_shards"):
            class Broken(Trainer):
                def state_dict(self):
                    return {k: v for k, v in self.state.items() if k != field}
            self.assertFalse(verify_checkpoint_resume_gate(Broken)["passed"])

    def test_hf_mcore_both_directions(self):
        hf = {"w": torch.arange(16).view(4, 4)}
        def split(state):
            return [{"col": x} for x in state["w"].chunk(2)]
        def merge(shards):
            return {"w": torch.cat([s["col"] for s in shards])}
        shards = split(hf)
        self.assertTrue(verify_weight_conversion_gate(hf, shards, split, merge)["passed"])
        self.assertFalse(verify_weight_conversion_gate(hf, shards[::-1], split, merge)["passed"])
        self.assertFalse(verify_weight_conversion_gate(hf, shards, split, lambda s: {"w": merge(s)["w"].float()})["passed"])

    def test_real_summaries_and_tampering(self):
        if not FROZEN.is_dir():
            self.skipTest("source-tree evidence not installed")
        result = run_pretrain_rsi()
        self.assertEqual(len(result["tasks"]), 6)
        self.assertEqual(result["V2"], 0)
        for task in ("T02", "T03", "T05", "T06"):
            data = json.loads((FROZEN / task / "summary.json").read_text())
            if task == "T02":
                data["workload"].update(tp=1, dp=2, accum=8)
            elif task == "T03":
                del data["cases"]["mixed_boundary"]
            elif task == "T05":
                data["hf_mcore_weight_conversion"]["tp2_roundtrip_max_abs_diff"] = 0.001
            else:
                data["fresh_step_31_gate"]["missing_opt_state_rejected"] = False
            with TemporaryDirectory() as tmp:
                root = Path(tmp) / task
                root.mkdir()
                (root / "summary.json").write_text(json.dumps(data))
                if task == "T06":
                    (root / "fresh_step_31.json").write_bytes((FROZEN / task / "fresh_step_31.json").read_bytes())
                with self.assertRaises(ValueError):
                    audit_task(tmp, task)
