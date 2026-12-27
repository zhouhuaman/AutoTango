"""Run a user-supplied PyTorch module through the native c10d DDP reducer on one fake rank."""

from contextlib import contextmanager
from math import prod
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from .contracts import EventTape


class _BucketIndices(TorchDispatchMode):
    """DDP's C++ bucket rebuilder reads an int32 permutation on CPU at step two."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        factory = (
            func == torch.ops.aten.empty.memory_format
            and kw.get("dtype") == torch.int32
            and prod(args[0]) <= 65536
            and str(kw.get("device", "cpu")) == "cpu"
        )
        operands = [x for x in torch.utils._pytree.tree_leaves((args, kw)) if isinstance(x, torch.Tensor)]
        indices = operands and all(
            not isinstance(x, FakeTensor)
            and x.dtype == torch.int32
            and x.device.type == "cpu"
            and x.numel() <= 65536
            for x in operands
        )
        if factory or indices:
            with _disable_current_modes():
                return func(*args, **kw)
        return func(*args, **kw)


@contextmanager
def _single_rank(world_size):
    from torch.testing._internal.distributed.fake_pg import FakeStore

    if dist.is_initialized():
        raise RuntimeError("native DDP interception requires an isolated process")
    dist.init_process_group("fake", rank=0, world_size=world_size, store=FakeStore())
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def capture_ddp(model_factory, loss_fn, *, world_size=2, steps=2, bucket_cap_mb=1):
    """loss_fn(ddp, step) supplies inputs and returns a scalar loss inside FakeTensor mode.

    The sole rank represents homogeneous replicas. Initial cross-rank shape agreement
    is assumed and the C++ coalesced broadcast is routed through the virtual backend.
    The C++ reducer drives the bucket order and calls the public communication hook.
    """
    from .dispatch_interceptor import VirtualDispatchMode
    from .fake_hccl import FakeHCCLContext
    from .npu_shim import VirtualNPUShim

    tape = EventTape()
    pending = []
    buckets = []

    def broadcast(group, tensors, buffer_size, src=0):
        for tensor in tensors:
            dist.broadcast(tensor, src)

    def reduce_bucket(state, bucket):
        tensor = bucket.buffer()
        buckets.append((tape.step, bucket.index(), tensor.numel()))
        pending.append(dist.all_reduce(tensor, async_op=True))
        # No data exists on a fake device. The dependency joins before the update.
        done = torch.futures.Future()
        done.set_result(tensor)
        return done

    with (
        _single_rank(world_size) as group,
        VirtualNPUShim(tape),
        FakeHCCLContext(tape, world_size=world_size),
    ):
        with VirtualDispatchMode(tape):
            with (
                patch.object(dist, "_verify_params_across_processes", lambda *args: None),
                patch.object(dist, "_broadcast_coalesced", broadcast),
            ):
                model = DistributedDataParallel(
                    model_factory(), process_group=group, bucket_cap_mb=bucket_cap_mb, broadcast_buffers=False
                )
            model.register_comm_hook(None, reduce_bucket)
            opt = torch.optim.SGD(model.parameters(), lr=0.001)
            for tape.step in range(1, steps + 1):
                opt.zero_grad(set_to_none=True)
                with tape.scope("forward"), _BucketIndices():
                    loss = loss_fn(model, tape.step)
                with tape.scope("backward"):
                    loss.backward()
                    for work in pending:
                        work.wait()
                    pending.clear()
                with tape.scope("optimizer"):
                    opt.step()
    tape.info.update(native_ddp_buckets=buckets, world_size=world_size)
    return tape
