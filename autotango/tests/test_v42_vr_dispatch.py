"""Exercise real PyTorch dispatch, stream fences, alias lifetime and NPU schemas."""

import gc
from unittest import TestCase

import torch
from torch._subclasses.fake_tensor import FakeTensor

from autotango.training.virtual_runtime import (
    EventTape,
    VirtualAllocEvent,
    VirtualCommEvent,
    VirtualDispatchMode,
    VirtualNPUShim,
    VirtualOpEvent,
    VirtualSyncEvent,
)


class DispatchTests(TestCase):
    def test_alias_lifetime_and_scalar_metadata(self):
        tape = EventTape()
        with VirtualDispatchMode(tape):
            ends = torch.tensor([0, 4, 9], dtype=torch.int32)
            self.assertEqual(ends[-1].item(), 9)
            self.assertFalse(any(isinstance(e, VirtualSyncEvent) for e in tape.events))
            x = torch.ones(8, 16)
            self.assertIsInstance(x, FakeTensor)
            view = x[:, 2:]
            del x
            gc.collect()
            allocs = [e for e in tape.events if isinstance(e, VirtualAllocEvent)]
            self.assertEqual(allocs[0].nbytes, 512)
            self.assertIn("view", [e.kind for e in allocs])
            self.assertNotIn("free", [e.kind for e in allocs])
            del view
            gc.collect()
        self.assertEqual(sum(isinstance(e, VirtualAllocEvent) and e.kind == "free" for e in tape.events), 1)

    def test_event_record_wait_query_and_barrier(self):
        tape = EventTape()
        with VirtualNPUShim(tape):
            producer = torch.npu.Stream()
            marker = producer.record_event()
            self.assertFalse(marker.query())
            torch.npu.current_stream().wait_event(marker)
            self.assertEqual(tape.events[-1].deps, (tape.events[-2].id,))
            producer.synchronize()
            self.assertTrue(marker.query() and producer.query())
            marker.record()
            self.assertFalse(marker.query())
            torch.npu.synchronize()
            self.assertTrue(marker.query())
            self.assertTrue(tape.events[-1].implicit)

    def test_fused_signatures_tp_and_moe(self):
        tape = EventTape(step=1)
        with VirtualNPUShim(tape), VirtualDispatchMode(tape):
            import torch_npu as n

            x = torch.empty(8, 16, dtype=torch.bfloat16)
            w = torch.empty(16, 32, dtype=x.dtype)
            mm, gathered = n.npu_all_gather_base_mm(x, w, "tp", 2, gather_output=True)
            self.assertEqual((mm.shape, gathered.shape), ((16, 32), (16, 16)))
            self.assertEqual(n.npu_mm_reduce_scatter_base(x, w, "tp", 2, "sum").shape, (4, 32))
            self.assertEqual(n.npu_matmul_all_reduce(x, w, "tp").shape, (8, 32))
            self.assertEqual(n.npu_grouped_matmul([x], [w])[0].shape, (8, 32))
            ids = torch.empty(8, 2, dtype=torch.int32)
            routed, order = n.npu_moe_token_permute(x, ids)
            self.assertEqual(routed.shape, (16, 16))
            self.assertEqual(n.npu_moe_token_unpermute(routed, order, torch.ones(8, 2)).shape, x.shape)
            self.assertEqual(n.npu_swiglu(x).shape, (8, 8))
            self.assertEqual(torch.ops.npu.npu_rms_norm(x, x[0])[1].shape, (8, 1))
            self.assertEqual(n.npu_rotary_mul(x, x, x).shape, x.shape)
            q = x.reshape(8, 1, 16)
            self.assertEqual(
                n.npu_fusion_attention(q, q, q, 1, "TND", actual_seq_qlen=[4, 8], actual_seq_kvlen=[4, 8])[
                    0
                ].shape,
                q.shape,
            )
            n.npu_fusion_attention(q, q, q, 1, "TND", actual_seq_qlen=[4, 9], actual_seq_kvlen=[4, 8])
            n.npu_swiglu(x.float())
        self.assertEqual(sum(isinstance(e, VirtualCommEvent) for e in tape.events), 3)
        ops = [e for e in tape.events if isinstance(e, VirtualOpEvent)]
        self.assertEqual(sum(e.fusion == "fused_hit" for e in ops), 10)
        self.assertEqual(sum(e.fusion == "silent_eager_fallback" for e in ops), 2)
