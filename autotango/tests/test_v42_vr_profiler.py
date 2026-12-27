"""Unit tests for VR2: FakeHCCLContext, NPUCachingAllocatorReplay, and VirtualAscendProfiler."""

from __future__ import annotations

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from autotango.training.storage import safe_payload
from autotango.training.virtual_runtime import (
    EventTape,
    FakeHCCLContext,
    HardwareOpLUT,
    NPUCachingAllocatorReplay,
    VirtualAllocEvent,
    VirtualAscendProfiler,
    VirtualCommEvent,
    VirtualOpEvent,
    VirtualSyncEvent,
)
from autotango.training.virtual_runtime.fake_hccl import (
    FakeWork,
    build_virtual_topology,
)


# ---------------------------------------------------------------------------
# 1. FakeHCCLContext: reversibility, arbitrary topologies, FakeTensor & edges
# ---------------------------------------------------------------------------
def _build_two_step_tape(
    *, overlap: bool, inject_sync: bool = False, inject_fallback: bool = False
) -> EventTape:
    tape = EventTape()
    # Step 0: setup weights
    tape.step = 0
    with tape.scope("setup"):
        tape.emit(VirtualAllocEvent, kind="alloc", storage_id=100, nbytes=16 << 20)
        tape.emit(
            VirtualOpEvent,
            name="aten::uniform_",
            shapes=((2048, 4096),),
            dtype="bfloat16",
            bytes_accessed=16 << 20,
        )

    with FakeHCCLContext(tape, world_size=4, rank=0, tp=2, dp=2) as hccl:
        dp_pg = hccl.get_group("dp")
        with FakeTensorMode():
            grad_buf = torch.empty((2048, 2048), dtype=torch.bfloat16)

            for s in (1, 2):
                tape.step = s
                with tape.scope("forward"):
                    tape.emit(VirtualAllocEvent, kind="alloc", storage_id=100 + s, nbytes=8 << 20)
                    tape.emit(
                        VirtualOpEvent,
                        name="npu_rms_norm" if not inject_fallback else "aten::layer_norm",
                        shapes=((1024, 2048),),
                        dtype="bfloat16",
                        bytes_accessed=4 << 20,
                        fusion="silent_eager_fallback" if inject_fallback else "fused_hit",
                        detail="fallback to decomposed eager norm" if inject_fallback else "",
                    )
                    op_mm = tape.emit(
                        VirtualOpEvent,
                        name="aten::mm",
                        shapes=((1024, 2048), (2048, 2048)),
                        dtype="bfloat16",
                        flops=2 * 1024 * 2048 * 2048,
                        bytes_accessed=16 << 20,
                    )
                    if inject_sync:
                        tape.metadata_reads += 1
                        tape.emit(
                            VirtualSyncEvent,
                            name="aten::_local_scalar_dense",
                            implicit=True,
                            blocking=True,
                            deps=(op_mm.id,),
                            detail="loss.item() host readback",
                        )

                with tape.scope("backward"):
                    work = dist.all_reduce(grad_buf, group=dp_pg, async_op=overlap)
                    tape.emit(
                        VirtualOpEvent,
                        name="aten::mm",
                        shapes=((1024, 2048), (2048, 2048)),
                        dtype="bfloat16",
                        flops=2 * 1024 * 2048 * 2048,
                        bytes_accessed=16 << 20,
                    )
                    if work is not None:
                        work.wait()
                    tape.emit(VirtualAllocEvent, kind="free", storage_id=100 + s, nbytes=8 << 20)

    return tape


class ProfilerTests(TestCase):
    def test_fake_hccl_reversibility_and_nested_contexts(self) -> None:
        orig_all_reduce = dist.all_reduce
        orig_new_group = dist.new_group
        orig_is_init = dist.is_initialized
        c10d = dist.distributed_c10d
        orig_c10d_ar = c10d.all_reduce

        tape = EventTape()
        with FakeHCCLContext(tape, world_size=8, rank=0, tp=2, pp=2, cp=1, ep=2) as outer:
            assert dist.is_available() is True
            assert dist.is_initialized() is True
            assert dist.get_backend() == "hccl"
            assert dist.get_world_size() == 8
            assert dist.get_rank() == 0
            assert outer.get_group("tp").ranks == (0, 1)
            assert outer.get_group("dp").ranks == (0, 2)
            assert outer.get_group("ep").ranks == (0, 2)
            assert outer.get_group("pp").ranks == (0, 4)

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with FakeHCCLContext(tape, world_size=4, rank=1):
                    assert dist.get_world_size() == 4
                    assert dist.get_rank() == 1
                    raise RuntimeError("boom")

            assert dist.get_world_size() == 8
            assert dist.get_rank() == 0

        assert dist.all_reduce is orig_all_reduce
        assert dist.new_group is orig_new_group
        assert dist.is_initialized is orig_is_init
        assert c10d.all_reduce is orig_c10d_ar

    def test_fake_hccl_arbitrary_topologies_and_groups(self):
        for case in [(2, 2, 1, 1, 1), (4, 2, 1, 1, 2), (8, 2, 2, 1, 2), (64, 8, 2, 2, 2), (12, 3, 2, 1, 2)]:
            with self.subTest(mesh=case):
                self._check_mesh(*case)

    def _check_mesh(self, world_size, tp, pp, cp, ep):
        topo = build_virtual_topology(world_size, arch="Ascend910B2")
        assert topo.world_size == world_size

        tape = EventTape()
        with FakeHCCLContext(tape, world_size=world_size, rank=0, tp=tp, pp=pp, cp=cp, ep=ep) as hccl:
            tp_pg = dist.new_group(ranks=list(hccl.get_group("tp").ranks))
            assert dist.get_world_size(tp_pg) == tp
            assert dist.get_rank(tp_pg) == 0

            non_member = dist.new_group(ranks=list(range(world_size - tp, world_size)))
            if 0 not in non_member.ranks:
                assert dist.get_rank(non_member) == -1

            with FakeTensorMode():
                x = torch.empty((128, 256), dtype=torch.bfloat16, device="cpu")
                dist.all_reduce(x, group=tp_pg)

            assert hccl.validate_collectives() == []

        comm_evs = [e for e in tape.events if isinstance(e, VirtualCommEvent)]
        assert len(comm_evs) == 1
        assert comm_evs[0].duration_ms > 0.0
        assert len(comm_evs[0].ranks) == tp

    def test_fake_hccl_all_collectives_p2p_async_wait_and_conservation(self) -> None:
        tape = EventTape()
        tape.step = 1
        tape.phase = "forward"

        with FakeHCCLContext(tape, world_size=4, rank=0, tp=2, pp=2) as hccl:
            tp_pg = dist.new_group(ranks=[0, 1])
            pp_pg = dist.new_group(ranks=[0, 2])

            with FakeTensorMode():
                op0 = tape.emit(
                    VirtualOpEvent,
                    name="aten::mm",
                    shapes=((512, 512), (512, 512)),
                    dtype="bfloat16",
                    flops=2 * 512**3,
                )
                t_ar = torch.empty((512, 512), dtype=torch.bfloat16)
                work_ar = dist.all_reduce(t_ar, group=tp_pg, async_op=True)
                assert isinstance(work_ar, FakeWork)
                assert not work_ar.is_completed()

                # Compute op emitted BEFORE work.wait() does NOT depend on async comm.
                assert tape.last["compute"] == op0.id
                op1 = tape.emit(
                    VirtualOpEvent,
                    name="aten::mm",
                    shapes=((512, 512), (512, 512)),
                    dtype="bfloat16",
                    flops=2 * 512**3,
                    deps=(tape.last["compute"],),
                )
                assert work_ar.event.id not in op1.deps

                assert work_ar.wait() is True
                assert work_ar.is_completed() is True
                assert work_ar.wait_event is not None
                assert work_ar.event.id in work_ar.wait_event.deps
                # Repeated wait() is idempotent.
                ev_count_after_wait = len(tape.events)
                work_ar.wait()
                assert len(tape.events) == ev_count_after_wait

                # reduce_scatter_tensor & all_gather_into_tensor
                rs_in = torch.empty((1024, 256), dtype=torch.bfloat16)
                rs_out = torch.empty((512, 256), dtype=torch.bfloat16)
                dist.reduce_scatter_tensor(rs_out, rs_in, group=tp_pg)

                ag_out = torch.empty((1024, 256), dtype=torch.bfloat16)
                dist.all_gather_into_tensor(ag_out, rs_out, group=tp_pg)

                # all_to_all_single (uniform & split)
                a2a_in = torch.empty((512, 128), dtype=torch.bfloat16)
                a2a_out = torch.empty((512, 128), dtype=torch.bfloat16)
                dist.all_to_all_single(a2a_out, a2a_in, group=tp_pg)
                dist.all_to_all_single(
                    a2a_out,
                    a2a_in,
                    output_split_sizes=[200, 312],
                    input_split_sizes=[200, 312],
                    group=tp_pg,
                )

                # broadcast & P2P send/recv
                dist.broadcast(t_ar, src=0, group=tp_pg)
                dist.send(t_ar, dst=2, group=pp_pg)
                w_recv = dist.irecv(t_ar, src=2, group=pp_pg)
                w_recv.wait()

            # Real CPU bfloat16 buffer copy check without polluting op count
            real_in = torch.arange(8, dtype=torch.bfloat16)
            real_ag = torch.zeros(16, dtype=torch.bfloat16)
            dist.all_gather_into_tensor(real_ag, real_in, group=tp_pg)
            assert torch.equal(real_ag[:8], real_in)
            assert torch.equal(real_ag[8:], real_in)

            assert hccl.validate_collectives() == []

        comm_names = [e.name for e in tape.events if isinstance(e, VirtualCommEvent)]
        assert comm_names == [
            "all_reduce",
            "reduce_scatter_tensor",
            "all_gather_into_tensor",
            "all_to_all_single",
            "all_to_all_single",
            "broadcast",
            "send",
            "recv",
            "all_gather_into_tensor",
        ]

    def test_fake_hccl_topology_scaling_2_8_64(self) -> None:
        durations = {}
        for ws in (2, 8, 64):
            tape = EventTape()
            with FakeHCCLContext(tape, world_size=ws, rank=0):
                with FakeTensorMode():
                    buf = torch.empty((2048, 2048), dtype=torch.bfloat16)
                    dist.all_reduce(buf)
            comm = next(e for e in tape.events if isinstance(e, VirtualCommEvent))
            durations[ws] = comm.duration_ms
        assert 0.0 < durations[2] < durations[8] < durations[64]

    # ---------------------------------------------------------------------------
    # 2. NPUCachingAllocatorReplay: split, coalesce, rounding, views, OOM & O(N log N)
    # ---------------------------------------------------------------------------
    def test_allocator_split_coalesce_and_fragmentation(self) -> None:
        mib = 1 << 20
        alloc = NPUCachingAllocatorReplay(capacity_bytes=64 * mib)

        # Case A: two adjacent 1 MiB blocks inside one 2 MiB small segment freed then coalesced
        # to satisfy a 2 MiB small-pool request (with small_pool_limit_bytes=2 MiB).
        alloc_coal = NPUCachingAllocatorReplay(
            capacity_bytes=64 * mib,
            small_pool_limit_bytes=2 * mib,
            small_segment_bytes=2 * mib,
        )
        tape_coal = EventTape()
        with tape_coal.scope("forward"):
            tape_coal.emit(VirtualAllocEvent, kind="alloc", storage_id=1, nbytes=1 * mib)
            tape_coal.emit(VirtualAllocEvent, kind="alloc", storage_id=2, nbytes=1 * mib)
            tape_coal.emit(VirtualAllocEvent, kind="free", storage_id=1, nbytes=1 * mib)
            tape_coal.emit(VirtualAllocEvent, kind="free", storage_id=2, nbytes=1 * mib)
            # Reuses coalesced 2 MiB block in the same segment -> peak_reserved stays 2 MiB!
            tape_coal.emit(VirtualAllocEvent, kind="alloc", storage_id=3, nbytes=2 * mib)
        rep_coal = alloc_coal.replay(tape_coal.events)
        assert rep_coal.peak_allocated_bytes == 2 * mib
        assert rep_coal.peak_reserved_bytes == 2 * mib
        assert rep_coal.fragmentation_ratio == 0.0
        assert rep_coal.oom is False

        # Case B: non-adjacent frees leave pinned middle block -> forces second 20 MiB large segment.
        tape_frag = EventTape()
        with tape_frag.scope("setup"):
            tape_frag.emit(VirtualAllocEvent, kind="alloc", storage_id=10, nbytes=6 * mib)
        with tape_frag.scope("forward"):
            tape_frag.emit(VirtualAllocEvent, kind="alloc", storage_id=11, nbytes=6 * mib)
            tape_frag.emit(VirtualAllocEvent, kind="alloc", storage_id=12, nbytes=6 * mib)
            tape_frag.emit(VirtualAllocEvent, kind="free", storage_id=10, nbytes=6 * mib)
            tape_frag.emit(VirtualAllocEvent, kind="free", storage_id=12, nbytes=6 * mib)
        with tape_frag.scope("backward"):
            # 12 MiB free total in first 20 MiB segment, but split into 6 MiB + 8 MiB around pinned id=11.
            tape_frag.emit(VirtualAllocEvent, kind="alloc", storage_id=13, nbytes=10 * mib)
        rep_frag = alloc.replay(tape_frag.events)
        assert rep_frag.peak_reserved_bytes == 40 * mib
        assert rep_frag.peak_allocated_bytes == 18 * mib
        self.assertAlmostEqual(rep_frag.fragmentation_ratio, (40 - 18) / 40.0)
        assert rep_frag.phase_peaks["setup"] == 6 * mib
        assert rep_frag.phase_peaks["forward"] == 18 * mib
        assert rep_frag.phase_peaks["backward"] == 16 * mib

    def test_allocator_views_and_oom_with_cache_reclaim(self) -> None:
        mib = 1 << 20
        # 22 MiB capacity: fits one 20 MiB large segment OR one 2 MiB small segment + one 20 MiB large segment,
        # and tests reclaiming an idle 2 MiB small segment when a 22 MiB large allocation arrives.
        alloc_reclaim = NPUCachingAllocatorReplay(capacity_bytes=22 * mib)
        tape_ok = EventTape()
        tape_ok.emit(VirtualAllocEvent, kind="alloc", storage_id=1, tensor_id=1, nbytes=512 * 1024)
        tape_ok.emit(VirtualAllocEvent, kind="view", storage_id=1, tensor_id=2, nbytes=256 * 1024)
        tape_ok.emit(VirtualAllocEvent, kind="free", storage_id=1, tensor_id=2, nbytes=512 * 1024)
        tape_ok.emit(VirtualAllocEvent, kind="alloc", storage_id=2, tensor_id=3, nbytes=20 * mib)
        rep_ok = alloc_reclaim.replay(tape_ok.events)
        assert rep_ok.oom is False
        assert rep_ok.peak_allocated_bytes == 20 * mib

        # Exceeding 22 MiB capacity triggers OOM while still reporting peak demand.
        tape_oom = EventTape()
        tape_oom.emit(VirtualAllocEvent, kind="alloc", storage_id=1, nbytes=15 * mib)
        tape_oom.emit(VirtualAllocEvent, kind="alloc", storage_id=2, nbytes=15 * mib)
        rep_oom = alloc_reclaim.replay(tape_oom.events)
        assert rep_oom.oom is True
        assert rep_oom.peak_allocated_bytes == 30 * mib

    def test_allocator_nlogn_throughput(self) -> None:
        alloc = NPUCachingAllocatorReplay(capacity_bytes=64 << 30)
        events = []
        for idx in range(1, 5001):
            sz = ((idx * 37) % 128 + 1) * 4096
            events.append(
                VirtualAllocEvent(id=2 * idx - 1, phase="forward", kind="alloc", storage_id=idx, nbytes=sz)
            )
        for idx in range(1, 5001, 2):
            events.append(VirtualAllocEvent(id=10000 + idx, phase="backward", kind="free", storage_id=idx))
        for idx in range(5001, 7501):
            sz = ((idx * 53) % 64 + 1) * 4096
            events.append(
                VirtualAllocEvent(id=20000 + idx, phase="backward", kind="alloc", storage_id=idx, nbytes=sz)
            )

        t0 = time.perf_counter()
        rep = alloc.replay(events)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0
        assert rep.peak_allocated_bytes > 0
        assert 0.0 <= rep.fragmentation_ratio <= 1.0

    # ---------------------------------------------------------------------------
    # 3. VirtualAscendProfiler: multi-step means/totals, overlap, syncs & trace JSON
    # ---------------------------------------------------------------------------
    def test_profiler_two_step_overlap_sync_fallback_and_trace(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tmp_path = Path(folder.name)
        lut = HardwareOpLUT("Ascend910B2")
        profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)

        tape_sync_comm = _build_two_step_tape(overlap=False)
        rep_no_ov = profiler.profile(tape_sync_comm)

        trace_file = tmp_path / "vr_trace.json"
        tape_async_comm = _build_two_step_tape(overlap=True)
        rep_ov = profiler.profile(tape_async_comm, export_trace=trace_file)

        # Covers both steps: timing metrics are per-step means, counts are 2-step totals (excluding setup).
        assert rep_no_ov.steps == 2
        assert rep_ov.steps == 2
        assert rep_ov.op_count == 6  # 3 ops/step * 2 steps (setup excluded)
        assert rep_ov.comm_count == 2  # 1 all_reduce/step * 2 steps
        assert rep_ov.fused_hits == 2
        self.assertAlmostEqual(rep_ov.fusion_hit_rate, 2.0 / 6.0)

        # Exact interval union algebra check: compute + exposed_comm + bubble == step_time_ms
        for rep in (rep_no_ov, rep_ov):
            self.assertAlmostEqual(
                rep.compute_ms + rep.exposed_comm_ms + rep.bubble_ms, rep.step_time_ms, delta=1e-9
            )
            assert 0.0 <= rep.host_bound_ms <= rep.bubble_ms + 1e-12
            assert safe_payload(rep)

        # Asynchronous overlap improves step_time_ms and comm_overlap_ratio vs synchronous comm.
        self.assertAlmostEqual(rep_no_ov.overlapped_comm_ms, 0.0, delta=1e-9)
        self.assertAlmostEqual(rep_no_ov.comm_overlap_ratio, 0.0, delta=1e-9)
        assert rep_ov.overlapped_comm_ms > 0.0
        self.assertAlmostEqual(
            rep_ov.comm_overlap_ratio,
            rep_ov.overlapped_comm_ms / (rep_ov.overlapped_comm_ms + rep_ov.exposed_comm_ms),
        )
        self.assertAlmostEqual(rep_ov.exposed_comm_ms + rep_ov.overlapped_comm_ms, rep_no_ov.exposed_comm_ms)
        assert rep_ov.exposed_comm_ms < rep_no_ov.exposed_comm_ms
        assert rep_ov.step_time_ms < rep_no_ov.step_time_ms

        # Implicit sync & silent fallback attribution
        tape_bad = _build_two_step_tape(overlap=True, inject_sync=True, inject_fallback=True)
        rep_bad = profiler.profile(tape_bad)
        assert rep_bad.metadata_reads == 2
        assert len(rep_bad.bottlenecks.implicit_syncs) >= 1
        assert len(rep_bad.bottlenecks.silent_fallbacks) >= 1
        assert rep_bad.fused_hits == 0
        assert rep_bad.host_bound_ms > rep_ov.host_bound_ms
        assert rep_bad.step_time_ms > rep_ov.step_time_ms
        assert len(rep_bad.bottlenecks.hot_ops) >= 2
        assert rep_bad.bottlenecks.hot_ops[0][1] >= rep_bad.bottlenecks.hot_ops[1][1]

        # Chrome Trace JSON verification: separate Host and Device lanes + flow edges + both steps.
        assert trace_file.is_file()
        trace = json.loads(trace_file.read_text(encoding="utf-8"))
        assert "traceEvents" in trace
        events = trace["traceEvents"]
        host_slices = [e for e in events if e.get("ph") == "X" and e.get("pid") == 1]
        dev_slices = [e for e in events if e.get("ph") == "X" and e.get("pid") == 2]
        step_names = {e["name"] for e in host_slices if e.get("cat") == "step"}
        dev_tids = {e["tid"] for e in dev_slices}
        flow_starts = [e for e in events if e.get("ph") == "s"]
        assert {"Step 1", "Step 2"}.issubset(step_names)
        assert len(dev_tids) >= 2  # separate compute & comm stream lanes on device pid=2
        assert len(flow_starts) >= 2  # cross-stream dependency arrows

    def test_profiler_does_not_charge_faketensor_host_instrumentation_as_device_time(self) -> None:
        lut = HardwareOpLUT("Ascend910B2")
        profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)

        # Simulate 200 ms of Python FakeTensor / lazy compilation host wall-clock between two 1 ms ops.
        tape = EventTape()
        tape.step = 1
        tape.phase = "forward"
        op1 = tape.emit(
            VirtualOpEvent,
            name="aten::mm",
            shapes=((1024, 1024), (1024, 1024)),
            dtype="bfloat16",
            flops=2 * 1024**3,
            host_ns=1_000_000,
            host_duration_ns=80_000_000,  # 80 ms Python instrumentation
        )
        tape.emit(
            VirtualOpEvent,
            name="aten::mm",
            shapes=((1024, 1024), (1024, 1024)),
            dtype="bfloat16",
            flops=2 * 1024**3,
            host_ns=300_000_000,  # +220 ms host compilation gap
            host_duration_ns=90_000_000,
            deps=(op1.id,),
        )
        report = profiler.profile(tape)
        # Device step time must reflect modeled Ascend NPU execution (< 5 ms), NEVER 390 ms of Python overhead!
        assert report.step_time_ms < 5.0
        assert report.bubble_ms < 0.05

    def test_profiler_explicit_event_wait_cross_stream_dependency(self) -> None:
        lut = HardwareOpLUT("Ascend910B2")
        profiler = VirtualAscendProfiler(lut=lut, capacity_bytes=64 << 30)

        tape = EventTape()
        tape.step = 1
        tape.phase = "forward"
        c1 = tape.emit(
            VirtualOpEvent,
            name="aten::mm",
            stream="compute",
            shapes=((2048, 2048), (2048, 2048)),
            dtype="bfloat16",
            flops=2 * 2048**3,
        )
        rec = tape.emit(VirtualSyncEvent, name="npu_event_record", stream="compute", deps=(c1.id,))
        wait_ev = tape.emit(VirtualSyncEvent, name="npu_event_wait", stream="aux_stream", deps=(rec.id,))
        tape.emit(
            VirtualOpEvent,
            name="aten::mm",
            stream="aux_stream",
            shapes=((2048, 2048), (2048, 2048)),
            dtype="bfloat16",
            flops=2 * 2048**3,
            deps=(wait_ev.id,),
        )
        rep = profiler.profile(tape)
        single_mm_ms = lut.estimate_ms(c1)
        # Because aux_stream waited on rec after c1 finished, the two matmuls execute serially (~2x single_mm_ms).
        assert rep.step_time_ms >= 1.95 * single_mm_ms
