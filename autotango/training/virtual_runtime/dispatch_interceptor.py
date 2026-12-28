"""Observe dispatcher traffic without allocating device storage."""

from contextlib import ExitStack
from math import prod
from weakref import finalize, getweakrefs

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

from .contracts import VirtualAllocEvent, VirtualOpEvent, VirtualSyncEvent


class _Lifetime:
    """Moves with the tensor's __dict__ during swap_tensors, without weakrefs on the tensor."""


def _conv_flops(name, args, outputs):
    # ATen weights already encode channels per group. For transposed conv
    # each input element contributes to a kernel-sized output neighbourhood.
    if "backward" in name:
        dy, x, weight = args[:3]
        transposed, mask = args[7], args[10]
        count = x.numel() if transposed else dy.numel()
        return 2 * count * prod(weight.shape[1:]) * sum(mask[:2]) + dy.numel() * mask[2]
    x, weight = args[:2]
    count = x.numel() if args[6] else outputs[0].numel()
    return 2 * count * prod(weight.shape[1:])


class VirtualDispatchMode(TorchDispatchMode):
    def __init__(self, tape):
        super().__init__()
        self.tape = tape
        self.fake = FakeTensorMode()
        self._owner = object()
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

    def _release(self, key, tid):
        record = self.storages[key]
        record[1] -= 1
        if not record[1]:
            self.storages.pop(key)
            self.tape.emit(
                VirtualAllocEvent, kind="free", tensor_id=tid, storage_id=record[0], nbytes=record[2]
            )

    def _track(self, t):
        storage = t.untyped_storage()
        key = storage._cdata
        token = getattr(t, "_autotango_lifetime", None)
        if token is not None and token.owner is self._owner and token.key == key:
            return
        self.sequence += 1
        tid = self.sequence
        kind = "view" if key in self.storages else "alloc"
        record = self.storages.setdefault(key, [tid, 0, storage.nbytes()])
        record[1] += 1
        self.tape.emit(VirtualAllocEvent, kind=kind, tensor_id=tid, storage_id=record[0], nbytes=record[2])
        token = _Lifetime()
        token.owner, token.key = self._owner, key
        finalize(token, self._release, key, tid).atexit = False
        t._autotango_lifetime = token

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        name = str(func)
        if name.startswith("prim."):
            return func(*args, **kw)
        inputs = [x for x in tree_leaves((args, kw)) if isinstance(x, torch.Tensor)]
        # Noncapturable AdamW keeps a host scalar step counter.
        if inputs and all(not isinstance(t, FakeTensor) and t.device.type == "cpu" and t.ndim == 0
                          for t in inputs):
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
                # Recent PyTorch also caches FakeTensor wrappers in a mode-local
                # WeakValueDictionary. Only evict the wrappers being converted
                # or detached for Parameter construction. Leave user refs intact.
                if name in ("aten._to_copy.default", "aten.detach.default"):
                    memo = self.fake.fake_tensor_converter.tensor_memo
                    for handle in getweakrefs(t):
                        key = getattr(handle, "key", None)
                        if key is not None and memo.get(key) is t:
                            del memo[key]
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
        if name.startswith(("aten.mm.", "aten.bmm.", "aten.addmm.", "aten.addmm_.")) and outputs:
            # out= is an output buffer, never the contraction operand. The
            # in-place weight-gradient addmm_ has an accumulator at args[0].
            rhs = args[2] if name.startswith("aten.addmm") else args[1]
            flops = 2 * outputs[0].numel() * rhs.shape[-2]
            if "out" in kw:
                tensors = [x for x in args if isinstance(x, torch.Tensor)] + outputs
        elif name.startswith(("aten.convolution.", "aten._convolution.", "aten.convolution_backward.")) and outputs:
            flops = _conv_flops(name, args, outputs)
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
