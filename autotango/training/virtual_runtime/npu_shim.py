"""Process-scoped virtual NPU streams and shape-only differentiable fusion operators."""

import sys
from contextlib import ExitStack, contextmanager
from importlib.machinery import ModuleSpec
from math import prod
from threading import Lock
from types import ModuleType
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensor

from .contracts import VirtualCommEvent, VirtualOpEvent, VirtualSyncEvent

_PATCH_LOCK = Lock()


class _Schema(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spec, shape, *xs):
        ctx.spec = spec
        ctx.save_for_backward(*xs)
        return xs[0].new_empty(shape)

    @staticmethod
    def backward(ctx, grad):
        # Only a genuine autograd callback can create a backward fusion event.
        tape, name, flops, valid = ctx.spec
        start = tape.now()
        xs = ctx.saved_tensors
        outputs = [
            x.new_empty(x.shape) if needed else None for x, needed in zip(xs, ctx.needs_input_grad[2:])
        ]
        tape.emit(
            VirtualOpEvent,
            name=name + "_backward",
            shapes=tuple(tuple(t.shape) for t in (grad, *xs)),
            dtype=str(grad.dtype),
            flops=2 * flops,
            bytes_accessed=sum(t.numel() * t.element_size() for t in (grad, *xs, *outputs) if t is not None),
            fusion="fused_hit" if valid else "silent_eager_fallback",
            host_ns=start,
            host_duration_ns=tape.now() - start,
        )
        return (None, None, *outputs)


class VirtualNPUShim:
    def __init__(self, tape):
        self.tape = tape
        self.stack = ExitStack()

    def __enter__(self):
        if not _PATCH_LOCK.acquire(blocking=False):
            raise RuntimeError("another process-wide virtual NPU context is active")
        self.stack.callback(_PATCH_LOCK.release)
        try:
            return self._install()
        except BaseException:
            self.stack.close()
            raise

    def _install(self):
        npu = ModuleType("torch.npu")
        ext = ModuleType("torch_npu")
        # Optional backend discovery (e.g. transformers) calls find_spec even
        # when the module is already in sys.modules.
        for mod in (npu, ext):
            mod.__spec__ = ModuleSpec(mod.__name__, loader=None)
        tape = self.tape
        if hasattr(torch, "npu") and torch.npu.is_available():
            raise RuntimeError("refusing to replace a live NPU")
        streams = {}
        completed = {}

        def finish(stream=None):
            targets = [stream.name] if stream is not None else list(tape.last)
            for name in targets:
                completed[name] = tape.last.get(name, 0)

        def barrier(device=None):
            tape.emit(VirtualSyncEvent, name="synchronize", implicit=True, blocking=True)
            finish()

        class Stream:
            def __init__(self, *args, **kw):
                self.stream_id = len(streams)
                self.name = "stream" + str(self.stream_id) if streams else "compute"
                streams[self.name] = self

            def query(self):
                return completed.get(self.name, 0) >= tape.last.get(self.name, 0)

            def record_event(self, event=None):
                event = event or Event()
                event.record(self)
                return event

            def wait_event(self, event):
                event.wait(self)

            def wait_stream(self, other):
                last = tape.last.get(other.name)
                tape.emit(
                    VirtualSyncEvent, name="wait_stream", stream=self.name, deps=(last,) if last else ()
                )

            def synchronize(self):
                last = tape.last.get(self.name)
                tape.emit(
                    VirtualSyncEvent,
                    name="stream.synchronize",
                    stream=self.name,
                    implicit=True,
                    blocking=True,
                    deps=(last,) if last else (),
                )

                finish(self)

        class Event:
            def __init__(self, *args, **kw):
                self.last = None
                self.done = False

            def record(self, stream=None):
                s = stream or npu.current_stream()
                self.owner = s.name
                self.last = tape.emit(VirtualSyncEvent, name="event.record", stream=s.name).id
                self.done = False

            def wait(self, stream=None):
                s = stream or npu.current_stream()
                tape.emit(
                    VirtualSyncEvent, name="event.wait", stream=s.name, deps=(self.last,) if self.last else ()
                )

            def synchronize(self):
                tape.emit(
                    VirtualSyncEvent,
                    name="event.synchronize",
                    implicit=True,
                    blocking=True,
                    deps=(self.last,) if self.last else (),
                )
                if self.last:
                    completed[self.owner] = max(completed.get(self.owner, 0), self.last)
                self.done = True

            def query(self):
                return self.done or not self.last or completed.get(self.owner, 0) >= self.last

        @contextmanager
        def stream(s):
            old = tape.stream
            tape.stream = s.name
            try:
                yield s
            finally:
                tape.stream = old

        default = Stream()
        npu.Stream, npu.Event, npu.stream = Stream, Event, stream
        npu.is_available = lambda: True
        npu.current_device = lambda: 0
        npu.device_count = lambda: 1
        npu.default_stream = lambda device=None: default
        npu.current_stream = lambda device=None: streams[tape.stream]
        npu.set_stream = lambda s: setattr(tape, "stream", s.name)
        npu.synchronize = barrier
        ext.npu = npu
        for name in dir(self):
            if name.startswith("npu_"):
                setattr(ext, name, getattr(self, name))
        self.stack.enter_context(patch.object(torch, "npu", npu, create=True))
        self.stack.enter_context(patch.object(torch.ops, "npu", ext, create=True))

        def to_npu(tensor, device=None, non_blocking=False, **kwargs):
            if not isinstance(tensor, FakeTensor):
                raise RuntimeError("virtual .npu() requires a FakeTensor")
            return tensor

        self.stack.enter_context(patch.object(torch.Tensor, "npu", to_npu, create=True))
        old_cpu = torch.Tensor.cpu

        def cpu(t, *args, **kw):
            if isinstance(t, FakeTensor):
                tape.emit(VirtualSyncEvent, name="cpu", implicit=True, blocking=True)
                return t
            return old_cpu(t, *args, **kw)

        self.stack.enter_context(patch.object(torch.Tensor, "cpu", cpu))
        for name, mod in (("torch_npu", ext), ("torch.npu", npu)):
            sentinel = object()
            old = sys.modules.get(name, sentinel)
            if old is sentinel:
                self.stack.callback(sys.modules.pop, name, None)
            else:
                self.stack.callback(sys.modules.__setitem__, name, old)
            sys.modules[name] = mod
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def _fuse(self, name, shape, *xs, valid=True, flops=0, comm=None, extra=()):
        valid = valid and xs[0].dtype in (torch.bfloat16, torch.float16)
        if name in (
            "npu_grouped_matmul",
            "npu_matmul_all_reduce",
            "npu_all_gather_base_mm",
            "npu_mm_reduce_scatter_base",
        ):
            valid = valid and xs[0].dtype == xs[1].dtype
        tape = self.tape
        before = tape.last.get(tape.stream)
        start = tape.now()
        tape.fusing = True
        try:
            out = _Schema.apply((tape, name, flops, valid), shape, *xs)
            aux = tuple(xs[0].new_empty(s, dtype=d) for s, d in extra)
        finally:
            tape.fusing = False
        event = tape.emit(
            VirtualOpEvent,
            name=name,
            shapes=tuple(tuple(x.shape) for x in xs),
            dtype=str(xs[0].dtype),
            fusion="fused_hit" if valid else "silent_eager_fallback",
            detail="" if valid else "unsupported dtype, shape or layout",
            flops=flops,
            bytes_accessed=sum(x.numel() * x.element_size() for x in (*xs, out, *aux)),
            host_ns=start,
            host_duration_ns=tape.now() - start,
        )
        if comm:
            name, nbytes, ranks = comm
            planner = getattr(self, "hccl", None)
            duration = (
                planner.fused_collective_ms(
                    name, tuple(range(ranks)), nbytes, "bf16" if xs[0].dtype == torch.bfloat16 else "fp16"
                )
                if planner
                else 0.0
            )
            c = tape.emit(
                VirtualCommEvent,
                name=name,
                group="tp",
                ranks=tuple(range(ranks)),
                nbytes=nbytes,
                async_op=True,
                duration_ms=duration,
                stream="comm:tp",
                deps=(before,) if before else (),
            )
            tape.emit(VirtualSyncEvent, name="mc2.join", deps=(c.id, event.id))
        return (out, *aux) if extra else out

    def npu_causal_conv1d(self, x, weight, bias=None, activation=None, cu_seqlens=None):
        """Depthwise BSH or packed TH meta op. Each exclusive end resets the FIR state."""
        if x.ndim not in (2, 3) or weight.ndim not in (2, 3):
            raise ValueError("expected BSH/TH and [H,K] or [H,1,K]")
        width = weight.size(-1)
        valid = (weight.size(0) == x.size(-1) and width > 0 and
                 (weight.ndim == 2 or weight.size(1) == 1) and weight.dtype == x.dtype
                 and activation in (None, "silu", "swish"))
        if cu_seqlens is not None:
            if isinstance(cu_seqlens, FakeTensor):
                raise ValueError("packed endpoints require host metadata")
            ends = tuple(cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens)
            if ends and ends[0] == 0:
                ends = ends[1:]
            valid = (valid and x.ndim == 2 and bool(ends) and ends[-1] == x.size(0)
                     and all(type(e) is int and e > start for start, e in zip((0,) + ends, ends)))
        xs = (x, weight)
        if bias is not None:
            valid = valid and bias.shape == (x.size(-1),) and bias.dtype == x.dtype
            xs += (bias,)
        return self._fuse("npu_causal_conv1d", x.shape, *xs, valid=valid,
                          flops=2 * width * x.numel())

    def npu_rms_norm(self, x, gamma, epsilon=1e-6):
        return self._fuse(
            "npu_rms_norm",
            x.shape,
            x,
            gamma,
            valid=gamma.shape == (x.size(-1),) and epsilon > 0,
            extra=[((*x.shape[:-1], 1), torch.float32)],
        )

    def npu_rotary_mul(self, x, r1, r2, *a, **kw):
        return self._fuse(
            "npu_rotary_mul",
            x.shape,
            x,
            r1,
            r2,
            valid=x.size(-1) % 2 == 0
            and r1.shape == r2.shape
            and r1.shape[-1] == x.shape[-1]
            and r1.dtype == r2.dtype == x.dtype,
        )

    def npu_swiglu(self, x, dim=-1):
        shape = list(x.shape)
        shape[dim] //= 2
        return self._fuse("npu_swiglu", shape, x, valid=x.shape[dim] % 2 == 0)

    def npu_fusion_attention(self, query, key, value, head_num, input_layout, *args, **kw):
        q = query
        valid = key.shape == value.shape and q.dtype == key.dtype == value.dtype and head_num > 0
        length = 0
        stats = (*q.shape[:-1], 8)
        if input_layout in ("BNSD", "BSND") and q.ndim == key.ndim == 4:
            axis = 1 if input_layout == "BNSD" else 2
            valid = (
                valid and q.size(axis) == head_num and key.size(axis) > 0 and head_num % key.size(axis) == 0
            )
            valid = valid and q.shape[0] == key.shape[0] and q.shape[-1] == key.shape[-1]
            length = key.size(3 - axis)
            stats = (q.size(0), head_num, q.size(3 - axis), 8)
        elif input_layout in ("TND", "THD") and q.ndim == key.ndim == 3:
            seq = list(kw.get("actual_seq_qlen") or ())
            kv = list(kw.get("actual_seq_kvlen") or ())

            def sizes(ends):
                return [b - a for a, b in zip([0] + ends, ends)]

            valid = (
                valid
                and q.size(1) == head_num
                and key.size(1) > 0
                and head_num % key.size(1) == 0
                and q.size(2) == key.size(2)
                and len(seq) == len(kv) > 0
                and seq[-1] == q.size(0)
                and kv[-1] == key.size(0)
                and min(sizes(seq) + sizes(kv)) > 0
            )
            length = sum(a * b for a, b in zip(sizes(seq), sizes(kv))) / max(1, q.size(0))
        elif input_layout in ("BSH", "SBH") and q.ndim == key.ndim == 3:
            axis = 1 if input_layout == "BSH" else 0
            valid = valid and q.size(-1) % head_num == 0 and q.size(1 - axis) == key.size(1 - axis)
            length = key.size(axis)
            stats = (q.size(1 - axis), head_num, q.size(axis), 8)
        else:
            valid = False
        o, m, s, d = self._fuse(
            "npu_fusion_attention",
            q.shape,
            q,
            key,
            value,
            valid=valid,
            flops=int(4 * q.numel() * length),
            extra=[(stats, torch.float32)] * 2 + [((0,), q.dtype)],
        )
        return o, m, s, d, 0, 0, 0

    def npu_grouped_matmul(self, x, weight, *a, **kw):
        if not x or len(x) != len(weight):
            raise ValueError("expected one group of weights per input")
        return [
            self._fuse(
                "npu_grouped_matmul",
                (*t.shape[:-1], w.shape[-1]),
                t,
                w,
                flops=2 * t.numel() * w.shape[-1],
                valid=t.shape[-1] == w.shape[-2],
            )
            for t, w in zip(x, weight)
        ]

    def npu_matmul_all_reduce(self, x1, x2, hcom, *a, **kw):
        shape = (*x1.shape[:-1], x2.shape[-1])
        return self._fuse(
            "npu_matmul_all_reduce",
            shape,
            x1,
            x2,
            flops=2 * x1.numel() * x2.shape[-1],
            valid=x1.size(-1) == x2.size(-2),
            comm=("all_reduce", prod(shape) * x1.element_size(), kw.get("world_size", 2)),
        )

    def npu_all_gather_base_mm(self, x1, x2, hcom, world_size, *a, **kw):
        if type(world_size) is not int or world_size < 1:
            raise ValueError("invalid TP group size")
        m, k = x1.shape
        n = x2.size(-1)
        return self._fuse(
            "npu_all_gather_base_mm",
            (m * world_size, n),
            x1,
            x2,
            valid=k == x2.size(0),
            flops=2 * m * k * n * world_size,
            extra=[((m * world_size, k), x1.dtype)],
            comm=("all_gather_into_tensor", x1.numel() * world_size * x1.element_size(), world_size),
        )

    def npu_mm_reduce_scatter_base(self, x1, x2, hcom, world_size, reduce_op="sum", **kw):
        if type(world_size) is not int or world_size < 1:
            raise ValueError("invalid TP group size")
        m, k = x1.shape
        n = x2.size(-1)
        return self._fuse(
            "npu_mm_reduce_scatter_base",
            (m // world_size, n),
            x1,
            x2,
            flops=2 * m * k * n,
            valid=k == x2.size(0) and m % world_size == 0 and reduce_op == "sum",
            comm=("reduce_scatter_tensor", m * n * x1.element_size(), world_size),
        )

    def npu_moe_token_permute(self, tokens, indices, num_out_tokens=-1, **kw):
        n = indices.numel() if num_out_tokens < 0 else num_out_tokens
        return self._fuse(
            "npu_moe_token_permute",
            (n, tokens.size(-1)),
            tokens,
            indices,
            valid=indices.dtype in (torch.int32, torch.int64),
            extra=[((indices.numel(),), torch.int32)],
        )

    def npu_moe_token_unpermute(self, permuted_tokens, sorted_indices, probs=None, **kw):
        x = permuted_tokens
        return self._fuse(
            "npu_moe_token_unpermute",
            (probs.size(0) if probs is not None else x.size(0), x.size(1)),
            x,
            sorted_indices,
            valid=sorted_indices.dtype in (torch.int32, torch.int64) and sorted_indices.numel() >= x.size(0),
        )
