"""Observe dispatcher traffic without allocating device storage."""

from contextlib import ExitStack
from weakref import finalize, ref

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

from .contracts import VirtualAllocEvent, VirtualOpEvent, VirtualSyncEvent


class VirtualDispatchMode(TorchDispatchMode):
    def __init__(self, tape):
        super().__init__()
        self.tape = tape
        self.fake = FakeTensorMode()
        self.live = {}
        self.storages = {}
        self.sequence = 0
        self.stack = ExitStack()

    def __enter__(self):
        self.stack.enter_context(self.fake)
        super().__enter__()
        return self

    def __exit__(self, *exc):
        try:
            super().__exit__(*exc)
        finally:
            self.stack.close()

    def metadata(self, values):
        with _disable_current_modes():
            tensor = torch.as_tensor(values, dtype=torch.int32, device="cpu")
            if tensor.numel() > 65536:
                raise ValueError("metadata too large")
            self.tape.metadata_reads += 1
            return tensor

    def _release(self, obj, key, storage_id, tid):
        pair = self.live.get(obj)
        if pair and pair[1] == tid:
            self.live.pop(obj)
        record = self.storages[key]
        record[1] -= 1
        if not record[1]:
            self.storages.pop(key)
            self.tape.emit(
                VirtualAllocEvent, kind="free", tensor_id=tid, storage_id=storage_id, nbytes=record[2]
            )

    def _track(self, t):
        obj = id(t)
        if obj in self.live and self.live[obj][0]() is t:
            return
        self.sequence += 1
        tid = self.sequence
        self.live[obj] = ref(t), tid
        storage = t.untyped_storage()
        key = storage._cdata
        kind = "view" if key in self.storages else "alloc"
        record = self.storages.setdefault(key, [tid, 0, storage.nbytes()])
        record[1] += 1
        self.tape.emit(VirtualAllocEvent, kind=kind, tensor_id=tid, storage_id=record[0], nbytes=record[2])
        finalize(t, self._release, obj, key, record[0], tid).atexit = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        name = str(func)
        if name.startswith("prim."):
            return func(*args, **kw)
        inputs = [x for x in tree_leaves((args, kw)) if isinstance(x, torch.Tensor)]
        # Noncapturable AdamW keeps a host scalar step counter.
        if self.tape.phase in ("optimizer", "optim", "optimizer_step"):
            if (
                name == "aten.lift_fresh.default"
                and inputs
                and not isinstance(inputs[0], FakeTensor)
                and inputs[0].ndim == 0
            ):
                return inputs[0]
            if inputs and all(t.ndim == 0 and not isinstance(t, FakeTensor) for t in inputs):
                with _disable_current_modes():
                    return func(*args, **kw)
        if inputs and all(
            not isinstance(x, FakeTensor)
            and x.numel() <= 65536
            and x.dtype in (torch.int32, torch.int64, torch.bool)
            for x in inputs
        ):
            with _disable_current_modes():
                self.tape.metadata_reads += 1
                return func(*args, **kw)
        if name == "aten._local_scalar_dense.default":
            self.tape.emit(VirtualSyncEvent, name="item", blocking=True, implicit=True)
            return 0.0
        start = self.tape.now()
        result = func(*args, **kw)
        duration = self.tape.now() - start
        outputs = [x for x in tree_leaves(result) if isinstance(x, FakeTensor)]
        for t in inputs + outputs:
            if isinstance(t, FakeTensor):
                self._track(t)
        if getattr(self.tape, "fusing", False):
            return result
        if (
            func._schema.returns
            and all(ret.alias_info is not None for ret in func._schema.returns)
            and not func._schema.is_mutable
        ):
            return result
        if name.startswith(("aten.empty.", "aten.empty_like.", "aten.empty_strided.", "aten.new_empty.")):
            return result
        tensors = inputs + outputs
        flops = 0
        if name.startswith(("aten.mm.", "aten.bmm.", "aten.addmm.")) and outputs:
            flops = 2 * outputs[0].numel() * inputs[-1].shape[-2]
        size = sum(t.numel() * t.element_size() for t in tensors)
        self.tape.emit(
            VirtualOpEvent,
            name=name,
            host_ns=start,
            host_duration_ns=duration,
            shapes=tuple(tuple(x.shape) for x in inputs),
            flops=flops,
            bytes_accessed=size,
            dtype=str(tensors[0].dtype) if tensors else "",
        )
        return result
