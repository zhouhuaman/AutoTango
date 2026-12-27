"""Cross-module invariants for the single-process virtual runtime."""

import sys
from unittest import TestCase

import torch
from torch._subclasses.fake_tensor import FakeTensor

from autotango.training.virtual_runtime import (
    EventTape,
    FakeHCCLContext,
    HardwareOpLUT,
    NPUCachingAllocatorReplay,
    RealFrameworkVirtualRunner,
    RuntimeConfig,
    TinyNumericalGate,
    VirtualAllocEvent,
    VirtualAscendProfiler,
    VirtualCommEvent,
    VirtualDispatchMode,
    VirtualNPUShim,
    VirtualOpEvent,
    VirtualSyncEvent,
)


class RuntimeInvariants(TestCase):
    def test_no_monkeypatch_after_exception(self):
        tape = EventTape()

        def current():
            return (
                getattr(torch, "npu", None),
                sys.modules.get("torch_npu"),
                torch.distributed.all_reduce,
                torch.Tensor.cpu,
                torch.Tensor.item,
            )

        before = current()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with VirtualNPUShim(tape), FakeHCCLContext(tape, 8), VirtualDispatchMode(tape) as mode:
                x = torch.randn(16, 16)
                self.assertIsInstance(x, FakeTensor)
                self.assertEqual(mode.metadata([0, 3, 8]).tolist(), [0, 3, 8])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    marker = torch.npu.Event()
                    marker.record()
                torch.npu.current_stream().wait_event(marker)
                x.sum().item()
                x.cpu()
                raise RuntimeError("abort")
        self.assertEqual(before, current())
        syncs = [e for e in tape.events if isinstance(e, VirtualSyncEvent)]
        self.assertGreaterEqual(sum(e.implicit for e in syncs), 2)
        self.assertTrue(any(e.deps for e in syncs))

    def test_async_wait_and_disjoint_subgroups(self):
        d = torch.distributed
        for size in (2, 4, 8, 64):
            tape = EventTape(step=1)
            with FakeHCCLContext(tape, world_size=size):
                group = d.new_group(ranks=[0, size - 1])
                x = torch.ones(8)
                work = d.all_reduce(x, group=group, async_op=True)
                tape.emit(VirtualOpEvent, name="aten.mm.default", flops=2**32)
                work.wait()
                d.all_gather_into_tensor(torch.empty(16), x, group=group)
                d.reduce_scatter_tensor(x, torch.empty(16), group=group)
                d.all_to_all_single(torch.empty_like(x), x, group=group)
                d.broadcast(x, src=0, group=group)
                d.send(x, dst=size - 1)
                d.recv(x, src=size - 1)
            comm = [e for e in tape.events if isinstance(e, VirtualCommEvent)]
            self.assertGreaterEqual(len(comm), 7)
            self.assertTrue(all(e.duration_ms > 0 for e in comm))
            self.assertTrue(any(comm[0].id in e.deps for e in tape.events if isinstance(e, VirtualSyncEvent)))
            report = VirtualAscendProfiler(lut=HardwareOpLUT()).profile(tape)
            self.assertGreater(report.overlapped_comm_ms, 0)
            self.assertLessEqual(report.compute_ms + report.exposed_comm_ms, report.step_time_ms + 1e-8)

    def test_views_and_cache_reuse(self):
        tape = EventTape()
        for i in (1, 3):
            for action, tid in (("alloc", i), ("view", i + 1), ("free", i)):
                tape.emit(VirtualAllocEvent, storage_id=i, tensor_id=tid, kind=action, nbytes=4096)
        memory = NPUCachingAllocatorReplay(capacity_bytes=2 << 20).replay(tape.events)
        self.assertEqual(memory.peak_allocated_bytes, 4096)
        self.assertFalse(memory.oom)
        self.assertGreaterEqual(memory.peak_reserved_bytes, memory.peak_allocated_bytes)
        self.assertTrue(NPUCachingAllocatorReplay(capacity_bytes=2048).replay(tape.events).oom)

    def test_injected_sync_and_fallback_and_checkpoint(self):
        config = RuntimeConfig(
            hidden=128,
            heads=2,
            seq_len=64,
            fused=True,
            recompute=True,
            inject_sync=True,
            inject_fallback=True,
        )
        tape = RealFrameworkVirtualRunner().run(config, steps=1)
        report = VirtualAscendProfiler(lut=HardwareOpLUT()).profile(tape)
        self.assertTrue(report.bottlenecks.implicit_syncs)
        self.assertTrue(report.bottlenecks.silent_fallbacks)
        self.assertGreater(report.fused_hits, 0)

    def test_real_cpu_gate_does_not_advance_rng(self):
        state = torch.random.get_rng_state()
        tiny = TinyNumericalGate().check(RuntimeConfig(task="T03", packed=True, fused=True))
        self.assertTrue(tiny.passed)
        self.assertEqual((tiny.doc_grad_diff, tiny.doc_output_diff), (0.0, 0.0))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
