"""Track 1 contracts and optional real-upstream regression checks."""
from dataclasses import replace
import unittest

from autotango.training.virtual_runtime import pretrain_t01_t03 as track


class FixedTaskTests(unittest.TestCase):
    def test_contracts(self):
        for task, cases in track.CASES.items():
            for case, segments in cases.items():
                p = track.Plan(task, case)
                self.assertEqual(p.accumulation * (1 if p.tp else 2), 16)
                cu = p.ends(2048)
                self.assertEqual(len(cu), segments)
                self.assertEqual(cu[-1], 2048)
                self.assertEqual(sorted(set(cu)), cu)
        for args in (("T01", "causal", "mc2"), ("T02", "causal", "zero2"),
                     ("T03", "causal"), ("T03", "many_boundary", "async", ("varlen",))):
            with self.assertRaises(ValueError):
                track.Plan(*args)


@unittest.skipUnless(track.ms.available(), "Requires real MindSpeed-LLM, MindSpeed, transformers and torch")
class RealUpstreamTests(unittest.TestCase):
    def test_dp_overlap_and_restore(self):
        torch, _, hf, manager, _, cls = track.ms._load_upstream()
        registry, rms = manager.patches_info, hf.Qwen3RMSNorm.forward
        for mode in ("sync", "async", "zero2"):
            p = track.Plan("T01", mode=mode, patches=track.FUSIONS)
            r = track._profile(p, 2)
            self.assertEqual(r["capture"]["model"], cls.__module__ + ".Qwen3ForCausalLM")
            self.assertEqual(r["capture"]["param_count"], 590820352)
            self.assertEqual(r["capture"]["cu_seqlens"], [2048])
            self.assertEqual(len(r["micro_ms"]), 8)
            self.assertAlmostEqual(r["update_ms"], sum(r["micro_ms"]))
            self.assertEqual(set(r["comm"]), {"reduce_scatter_tensor", "all_gather_into_tensor"}
                             if mode == "zero2" else {"all_reduce"})
            self.assertEqual(bool(r["async_comm"]), mode != "sync")
            self.assertIs(manager.patches_info, registry)
            self.assertIs(hf.Qwen3RMSNorm.forward, rms)
            self.assertFalse(torch.distributed.is_initialized())

    def test_chunk_and_checkpoint(self):
        p = track.Plan("T01", "causal", "zero2", track.FUSIONS+("chunk_loss", "checkpoint"), True)
        r = track._profile(p, 2)
        self.assertEqual(r["capture"]["chunk_calls"], 8)
        self.assertGreater(r["capture"]["checkpoint_calls"], 0)
        self.assertTrue(track.tiny_gate(p)["passed"])
        self.assertFalse(track.tiny_gate(p, True)["passed"])

    def test_tp_adjoint_and_group(self):
        for mode in ("sync", "async", "sp", "sp_async", "mc2"):
            plan = track.Plan("T02", mode=mode, patches=track.FUSIONS)
            r = track._profile(plan, 2)
            self.assertEqual(r["capture"]["rank_params"], 489894912)
            self.assertEqual(r["capture"]["hccl"]["groups"]["tp"], (0, 1))
            self.assertEqual(r["capture"]["hccl"]["groups"]["dp"], (0,))
            self.assertEqual(r["fa"][0][0], (1, 16, 2048, 128))
            if plan.sp:
                self.assertEqual(r["comm"]["all_gather_into_tensor"], 16*(4*2+2))
                self.assertEqual(r["comm"]["reduce_scatter_tensor"], 16*4*2)
            else:
                self.assertEqual(r["comm"], {"all_reduce": 16*4*2+4})
            if mode == "mc2":
                self.assertEqual(r["fused"]["npu_all_gather_base_mm"], 128)
                self.assertEqual(r["fused"]["npu_mm_reduce_scatter_base"], 128)
            self.assertEqual(len(r["micro_ms"]), 16)

    def test_two_rank_fp64(self):
        p = track.Plan("T02", mode="mc2", patches=track.FUSIONS)
        for mode in ("sync", "async", "sp", "sp_async", "mc2"):
            result = track.tiny_gate(replace(p, mode=mode))
            self.assertTrue(result["passed"], result)
        self.assertFalse(track.tiny_gate(p, True)["passed"])

    def test_packed_forward_and_reverse(self):
        for case in track.CASES["T03"]:
            p = track.Plan("T03", case, "zero2", track.FUSIONS+("varlen",), True)
            r = track._profile(p, 2)
            self.assertEqual(r["fa"][0][0], (2048, 32, 128))
            self.assertEqual(r["fused"]["npu_fusion_attention_backward"], 16)
            self.assertTrue(track.tiny_gate(p)["passed"])
            self.assertFalse(track.tiny_gate(p, True)["passed"])

    def test_document_isolation(self):
        for case in track.CASES["T03"]:
            for tnd in (False, True):
                with self.subTest(case=case, tnd=tnd):
                    good = track.leakage_probe(case, tnd)
                    bad = track.leakage_probe(case, tnd, True)
                    for key in ("doc_output_diff", "doc_grad_diff", "weight_grad_diff", "cross_grad"):
                        self.assertEqual(good[key], 0.)
                        self.assertGreater(bad[key], 0.)
                    self.assertFalse(bad["passed"])


if __name__ == "__main__":
    unittest.main()
