"""Optional upstream smoke, real class identity, gradients and registry restoration."""
from unittest import TestCase, skipUnless

from autotango.training.virtual_runtime import upstream_mindspeed_llm as bridge


class MindSpeedTests(TestCase):
    def test_deployment_import_without_mount(self):
        spec = bridge.deployment(("rmsnorm", "overlap"))
        self.assertTrue(spec["hardware_entrypoint"].endswith(":hardware_step"))
        self.assertIn("rmsnorm", spec["patches"])

    @skipUnless(bridge.available(), "mount MindSpeed and MindSpeed-LLM with transformers")
    def test_fusions_loss_and_restore(self):
        import torch
        from autotango.training.virtual_runtime import VirtualAscendProfiler
        _, _, hf, manager, _, cls = bridge._load_upstream()
        orig = hf.Qwen3RMSNorm.forward
        registry = manager.patches_info
        for flags in ((), bridge.PATCHES, ()):
            tape, info = bridge.run_step(flags)
            profile = VirtualAscendProfiler().profile(tape)
            self.assertEqual(info["model_class"], "Qwen3ForCausalLM")
            self.assertEqual(info["model_module"], cls.__module__)
            self.assertEqual(info["param_count"], 590820352)
            self.assertTrue(info["tied_embeddings"])
            self.assertEqual(set(flags), set(info["applied"]))
            self.assertFalse(profile.memory.oom)
            self.assertFalse(profile.bottlenecks.silent_fallbacks)
            self.assertFalse(profile.bottlenecks.implicit_syncs)
            self.assertGreater(profile.comm_count, 0)
            self.assertEqual(bool(profile.fused_hits), bool(flags))
            self.assertIs(hf.Qwen3RMSNorm.forward, orig)
            self.assertIs(manager.patches_info, registry)
            self.assertFalse(torch.distributed.is_initialized())

    @skipUnless(bridge.available(), "mount MindSpeed and MindSpeed-LLM with transformers")
    def test_true_tiny_forward_backward_adamw(self):
        gate = bridge.tiny_gate(bridge.PATCHES)
        self.assertTrue(gate["passed"], gate)
        bad = bridge.tiny_gate(bridge.PATCHES, corrupt=True)
        self.assertFalse(bad["passed"], bad)
        self.assertGreater(bad["grad_diff"], 1e-7)

    @skipUnless(bridge.available(), "mount MindSpeed and MindSpeed-LLM with transformers")
    def test_full_depth(self):
        from autotango.training.virtual_runtime import VirtualAscendProfiler
        tape, info = bridge.run_step(("overlap", "chunk_loss"), layers=36)
        self.assertEqual(info["param_count"], 4022468096)
        self.assertFalse(VirtualAscendProfiler().profile(tape).memory.oom)

