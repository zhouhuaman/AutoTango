"""Integration of rank-zero training patterns with the actual dispatcher."""

from dataclasses import replace
from unittest import TestCase

import torch

from autotango.training.virtual_runtime import (
    RealFrameworkVirtualRunner,
    RuntimeConfig,
    TinyNumericalGate,
    VirtualAscendProfiler,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualSyncEvent,
)


class FrameworkTests(TestCase):
    config = RuntimeConfig(hidden=128, heads=4, seq_len=128, fused=True, overlap=True)

    def test_titan_ep_and_region_markers(self):
        state = torch.random.get_rng_state()
        config = replace(self.config, framework="torchtitan_npu", graph=True, moe=True, ep=2, world_size=4)
        tape = RealFrameworkVirtualRunner().run(config)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(tape.info["sharded_params"] and tape.info["prefetch_count"])
        self.assertTrue(
            any(
                isinstance(e, VirtualCommEvent) and "all_to_all" in e.name and e.async_op for e in tape.events
            )
        )
        markers = [e for e in tape.events if getattr(e, "name", "").startswith("torchtitan.region")]
        self.assertTrue(markers and all(isinstance(e, VirtualSyncEvent) for e in markers))
        for step in (1, 2):
            self.assertEqual(
                {e.phase for e in tape.events if e.step == step and isinstance(e, VirtualOpEvent)},
                {"forward", "backward", "optimizer"},
            )

    def test_mindspeed_tp_sp_mc2_same_transfer_volume(self):
        base = replace(self.config, task="T02", tp=2, sequence_parallel=True, overlap=False)
        runner = RealFrameworkVirtualRunner()
        a, b = (runner.run(c, steps=1) for c in (base, replace(base, mc2=True, overlap=True)))

        def volume(tape):
            return sum(e.nbytes for e in tape.events if isinstance(e, VirtualCommEvent))

        self.assertEqual(volume(a), volume(b))
        self.assertGreater(volume(a), 0)
        self.assertGreater(
            VirtualAscendProfiler().profile(b).comm_overlap_ratio,
            VirtualAscendProfiler().profile(a).comm_overlap_ratio,
        )
        self.assertTrue(
            any(
                isinstance(e, VirtualOpEvent)
                and e.name == "npu_mm_reduce_scatter_base"
                and e.phase == "backward"
                for e in b.events
            )
        )

    def test_t04_bucket_and_pipeline(self):
        tape = RealFrameworkVirtualRunner().run(
            replace(self.config, task="T04", pp=2, world_size=4, mindspeed_patch=True)
        )
        self.assertTrue(tape.info["mindspeed_patch"]["validated"])
        self.assertGreater(tape.info["rs_launches"], 0)
        self.assertEqual(tape.info["rs_launches"], tape.info["ag_launches"])
        self.assertTrue(any(isinstance(e, VirtualCommEvent) and "send" in e.name for e in tape.events))

    def test_leaky_mask_is_vetoed(self):
        class NoBoundary(TinyNumericalGate):
            def _mask(self, docs):
                return torch.ones(len(docs), len(docs), dtype=torch.bool)

        config = replace(self.config, task="T03", packed=True)
        bad = NoBoundary().check(config)
        self.assertFalse(bad.passed)
        self.assertGreater(bad.doc_output_diff, 0)
        self.assertGreater(bad.doc_grad_diff, 0)
