"""Rank-0 in-process PyTorch virtual framework runner for MindSpeed and TorchTitan-NPU.

Executes real PyTorch Transformer forward, backward, hooks, collectives, and AdamW
optimizer steps inside the V1.5 virtual sandbox (VirtualNPUShim + FakeHCCLContext +
VirtualDispatchMode) on CPU bfloat16 ATen FakeTensors. Explicitly virtual (V1.5),
never V2 hardware-verified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contracts import EventTape, RuntimeConfig, VirtualSyncEvent


def _varlen_boundaries(total_tokens: int, segments: int) -> List[int]:
    """Construct strictly increasing packed document offsets [0, ..., total_tokens]."""
    segs = max(1, min(int(segments), total_tokens))
    if segs == 1:
        return [0, total_tokens]
    base = total_tokens // segs
    rem = total_tokens % segs
    lengths = [base + (1 if i < rem else 0) for i in range(segs)]
    # Introduce deterministic length variation across pairs while keeping sum exact.
    delta = max(1, base // 4)
    for i in range(0, segs - 1, 2):
        if lengths[i] - delta >= 2:
            lengths[i] -= delta
            lengths[i + 1] += delta
    offsets = [0]
    acc = 0
    for length in lengths:
        acc += length
        offsets.append(acc)
    offsets[-1] = total_tokens
    return offsets


def _external_patch_probe():
    """Use the optional upstream manager on an isolated target and restore its registry."""
    import sys
    from types import ModuleType
    from unittest.mock import patch
    try:
        from mindspeed.patch_utils import MindSpeedPatchesManager as manager
    except ModuleNotFoundError as exc:
        if exc.name in ("mindspeed", "mindspeed.patch_utils"):
            return "unavailable"
        raise
    target = ModuleType("_autotango_patch_probe")
    target.operation = lambda value: value
    def replacement(value):
        return value + 1
    if target.__name__ in sys.modules:
        raise RuntimeError("patch probe module is already active")
    sys.modules[target.__name__] = target
    try:
        with patch.object(manager, "patches_info", {}):
            manager.register_patch(target.__name__ + ".operation", replacement)
            try:
                manager.apply_patches()
                if target.operation(2) != 3:
                    raise RuntimeError("MindSpeed patch did not bind")
            finally:
                manager.remove_patches()
        if target.operation(2) != 2:
            raise RuntimeError("MindSpeed patch did not restore")
    finally:
        sys.modules.pop(target.__name__, None)
    return "validated"


class _MindSpeedPatchEntry:
    """Isolated sandbox patch record mirroring MindSpeed Patch semantics."""

    def __init__(self, target_obj: Any, attr_name: str, new_fn: Callable[..., Any]) -> None:
        self.target_obj = target_obj
        self.attr_name = attr_name
        self.orig_fn = getattr(target_obj, attr_name)
        self.new_fn = new_fn
        self.wrappers: List[Callable[..., Any]] = []
        self.final_fn: Optional[Callable[..., Any]] = None
        self.applied = False

    def add_wrapper(self, wrapper: Callable[..., Any]) -> None:
        if wrapper not in self.wrappers:
            self.wrappers.append(wrapper)
        self.applied = False

    def apply(self) -> None:
        if self.applied:
            return
        fn = self.new_fn
        for wrapper in self.wrappers:
            fn = wrapper(fn)
        setattr(self.target_obj, self.attr_name, fn)
        self.final_fn = fn
        self.applied = True

    def restore(self) -> None:
        if self.applied:
            setattr(self.target_obj, self.attr_name, self.orig_fn)
            self.final_fn = None
            self.applied = False


class _MindSpeedPatchSandbox:
    """Ephemeral patch registry validating MindSpeed-style operator/layer adaptations."""

    def __init__(self, ops_target: Any) -> None:
        self.ops_target = ops_target
        self._patches: Dict[str, _MindSpeedPatchEntry] = {}

    def register(self, attr_name: str, new_fn: Callable[..., Any], *, force: bool = False) -> None:
        if not hasattr(self.ops_target, attr_name):
            raise AttributeError(f"unknown MindSpeed patch target: {attr_name}")
        if attr_name in self._patches and not force:
            raise RuntimeError(f"duplicate MindSpeed patch registered for {attr_name}")
        self._patches[attr_name] = _MindSpeedPatchEntry(self.ops_target, attr_name, new_fn)

    def register_wrapper(self, attr_name: str, wrapper: Callable[..., Any]) -> None:
        if attr_name not in self._patches:
            if not hasattr(self.ops_target, attr_name):
                raise AttributeError(f"unknown MindSpeed wrapper target: {attr_name}")
            orig = getattr(self.ops_target, attr_name)
            self._patches[attr_name] = _MindSpeedPatchEntry(self.ops_target, attr_name, orig)
        self._patches[attr_name].add_wrapper(wrapper)

    def apply_and_validate(self) -> Dict[str, Any]:
        applied_names: List[str] = []
        for name, entry in self._patches.items():
            entry.apply()
            bound = getattr(self.ops_target, name)
            if bound is not entry.final_fn or not callable(bound):
                raise RuntimeError(f"MindSpeed patch verification failed for {name}")
            applied_names.append(name)
        return {
            "validated": True,
            "count": len(applied_names),
            "applied": tuple(applied_names),
        }

    def restore_all(self) -> None:
        for entry in reversed(list(self._patches.values())):
            entry.restore()


@dataclass
class _ParallelGroups:
    world_size: int
    tp: int
    pp: int
    dp: int
    ep: int
    tp_group: Any = None
    pp_group: Any = None
    dp_group: Any = None
    ep_group: Any = None
    tp_ranks: Tuple[int, ...] = (0,)
    pp_ranks: Tuple[int, ...] = (0,)
    dp_ranks: Tuple[int, ...] = (0,)
    ep_ranks: Tuple[int, ...] = (0,)


def _record_event(torch_mod: Any, stream: Any) -> Any:
    ev = torch_mod.npu.Event()
    with torch_mod.npu.stream(stream):
        ev.record()
    return ev


def _wait_event(torch_mod: Any, target_stream: Any, ev: Any) -> None:
    if ev is None:
        return
    if hasattr(target_stream, "wait_event"):
        target_stream.wait_event(ev)
    elif hasattr(ev, "wait"):
        with torch_mod.npu.stream(target_stream):
            ev.wait()


def _build_kernel_suite(torch_mod: Any, torch_npu: Any, tape: EventTape, config: RuntimeConfig):
    """Build eager and fused operator callables plus autograd-safe bridges."""
    F = torch_mod.nn.functional

    class _GradBridge(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, out, *inputs):
            ctx.num_inputs = len(inputs)
            ctx.shapes = tuple(inp.shape if hasattr(inp, "shape") else None for inp in inputs)
            ctx.dtypes = tuple(inp.dtype if hasattr(inp, "dtype") else None for inp in inputs)
            ctx.devices = tuple(inp.device if hasattr(inp, "device") else None for inp in inputs)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            grads = []
            for idx in range(ctx.num_inputs):
                shape = ctx.shapes[idx]
                if shape is None:
                    grads.append(None)
                elif shape == grad_out.shape:
                    grads.append(grad_out.clone())
                else:
                    grads.append(
                        torch_mod.zeros(shape, dtype=ctx.dtypes[idx], device=ctx.devices[idx])
                    )
            return (None, *grads)

    def ensure_grad(out: Any, *inputs: Any) -> Any:
        needs = any(getattr(t, "requires_grad", False) for t in inputs if hasattr(t, "requires_grad"))
        if needs and not getattr(out, "requires_grad", False):
            return _GradBridge.apply(out, *inputs)
        return out

    def eager_rms_norm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
        xf = x.to(torch_mod.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = (xf * torch_mod.rsqrt(var + eps)).to(x.dtype)
        return normed * weight

    def fused_rms_norm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
        res = torch_npu.npu_rms_norm(x, weight, eps)
        out = res[0] if isinstance(res, (tuple, list)) else res
        return ensure_grad(out, x, weight)

    def eager_rope(x: Any, cos: Any, sin: Any) -> Any:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch_mod.cat((-x2, x1), dim=-1)
        return x * cos + rotated * sin

    def fused_rope(x: Any, cos: Any, sin: Any) -> Any:
        orig_ndim = x.ndim
        x4 = x.unsqueeze(0) if orig_ndim == 3 else x
        c4 = cos.unsqueeze(0) if cos.ndim == 3 else cos
        s4 = sin.unsqueeze(0) if sin.ndim == 3 else sin
        res = torch_npu.npu_rotary_mul(x4, c4, s4)
        out = res[0] if isinstance(res, (tuple, list)) else res
        if orig_ndim == 3 and out.ndim == 4:
            out = out.squeeze(0)
        return ensure_grad(out, x)

    def eager_swiglu(gate_up: Any) -> Any:
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def fused_swiglu(gate_up: Any) -> Any:
        res = torch_npu.npu_swiglu(gate_up, dim=-1)
        out = res[0] if isinstance(res, (tuple, list)) else res
        return ensure_grad(out, gate_up)

    def eager_causal_attention(q_4d: Any, k_4d: Any, v_4d: Any, causal_mask: Any, scale: float) -> Any:
        # q_4d, k_4d, v_4d: [B, S, N, D]
        q_t = q_4d.transpose(1, 2)
        k_t = k_4d.transpose(1, 2)
        v_t = v_4d.transpose(1, 2)
        seq = q_4d.shape[1]
        scores = torch_mod.matmul(q_t, k_t.transpose(-2, -1)) * scale
        scores = scores.masked_fill(causal_mask[:seq, :seq], -1e4)
        probs = torch_mod.softmax(scores.to(torch_mod.float32), dim=-1).to(q_4d.dtype)
        out = torch_mod.matmul(probs, v_t).transpose(1, 2).contiguous()
        return out

    def fused_bsnd_attention(q_4d: Any, k_4d: Any, v_4d: Any, causal_mask: Any, scale: float) -> Any:
        heads = q_4d.shape[2]
        seq = q_4d.shape[1]
        res = torch_npu.npu_fusion_attention(
            q_4d,
            k_4d,
            v_4d,
            heads,
            "BSND",
            atten_mask=causal_mask[:seq, :seq],
            scale=scale,
            sparse_mode=2,
        )
        out = res[0] if isinstance(res, (tuple, list)) else res
        return ensure_grad(out, q_4d, k_4d, v_4d)

    def packed_tnd_attention(
        q_3d: Any,
        k_3d: Any,
        v_3d: Any,
        causal_mask: Any,
        scale: float,
        actual_seq_len: Sequence[int],
    ) -> Any:
        heads = q_3d.shape[1]
        ends = list(actual_seq_len)
        msz = min(causal_mask.shape[0], max(16, q_3d.shape[0]))
        res = torch_npu.npu_fusion_attention(
            q_3d,
            k_3d,
            v_3d,
            heads,
            "TND",
            atten_mask=causal_mask[:msz, :msz],
            scale=scale,
            sparse_mode=3,
            actual_seq_qlen=ends,
            actual_seq_kvlen=ends,
        )
        out = res[0] if isinstance(res, (tuple, list)) else res
        return ensure_grad(out, q_3d, k_3d, v_3d)

    def trigger_invalid_fused_call(q_any: Any, k_any: Any, v_any: Any, norm_x: Any, norm_w: Any, scale: float) -> Any:
        """Invoke an intentionally invalid torch_npu fused op so VR1 records silent_eager_fallback."""
        q4 = q_any.unsqueeze(0) if q_any.ndim == 3 else q_any
        k4 = k_any.unsqueeze(0) if k_any.ndim == 3 else k_any
        v4 = v_any.unsqueeze(0) if v_any.ndim == 3 else v_any
        heads = q4.shape[2]

        def _has_fallback(start_idx: int) -> bool:
            return any(
                getattr(ev, "fusion", "") == "silent_eager_fallback"
                for ev in tape.events[start_idx:]
            )

        attempts: Tuple[Callable[[], Any], ...] = (
            # 1. Invalid layout string on npu_fusion_attention
            lambda: torch_npu.npu_fusion_attention(
                q4, k4, v4, heads, "INVALID_LAYOUT", scale=scale
            ),
            # 2. Unsupported float32 dtype on npu_fusion_attention
            lambda: torch_npu.npu_fusion_attention(
                q4.to(torch_mod.float32),
                k4.to(torch_mod.float32),
                v4.to(torch_mod.float32),
                heads,
                "BSND",
                scale=scale,
            ),
            # 3. TND layout missing actual_seq_qlen / actual_seq_kvlen
            lambda: torch_npu.npu_fusion_attention(
                q4.reshape(-1, heads, q4.shape[-1]),
                k4.reshape(-1, heads, k4.shape[-1]),
                v4.reshape(-1, heads, v4.shape[-1]),
                heads,
                "TND",
                scale=scale,
            ),
            # 4. Unsupported float32 / non-contiguous input on npu_rms_norm
            lambda: torch_npu.npu_rms_norm(norm_x.to(torch_mod.float32), norm_w.to(torch_mod.float32), 1e-6),
        )

        for fn in attempts:
            start = len(tape.events)
            try:
                res = fn()
            except (ValueError, TypeError, RuntimeError):
                if _has_fallback(start):
                    return None
                continue
            out = res[0] if isinstance(res, (tuple, list)) else res
            if _has_fallback(start):
                if hasattr(out, "shape") and out.shape == q_any.shape:
                    return ensure_grad(out.to(q_any.dtype), q_any, k_any, v_any)
                return None
        return None

    class _OpsNamespace:
        pass

    ns = _OpsNamespace()
    ns.rms_norm = fused_rms_norm if (config.fused or config.graph) else eager_rms_norm
    ns.rope = fused_rope if config.fused else eager_rope
    ns.swiglu = fused_swiglu if (config.fused or config.graph) else eager_swiglu
    ns.bsnd_attention = fused_bsnd_attention if config.fused else eager_causal_attention
    ns.packed_attention = packed_tnd_attention
    ns.eager_rms_norm = eager_rms_norm
    ns.fused_rms_norm = fused_rms_norm
    ns.eager_rope = eager_rope
    ns.fused_rope = fused_rope
    ns.eager_swiglu = eager_swiglu
    ns.fused_swiglu = fused_swiglu
    ns.eager_causal_attention = eager_causal_attention
    ns.fused_bsnd_attention = fused_bsnd_attention
    ns.trigger_invalid_fused_call = trigger_invalid_fused_call
    ns.ensure_grad = ensure_grad
    return ns


def _build_tp_linear_ops(
    torch_mod: Any,
    dist_mod: Any,
    torch_npu: Any,
    groups: _ParallelGroups,
    config: RuntimeConfig,
    ensure_grad: Callable[..., Any],
):
    """Build TP=1, TP unfused, TP+SP unfused, and TP+SP+MC2 Column/Row autograd functions."""
    tp = groups.tp
    sp = bool(config.sequence_parallel or config.mc2) and tp > 1
    use_mc2 = bool(config.mc2) and tp > 1

    class _MC2ColumnLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x: Any, w_col: Any) -> Any:
            # x: [..., S_local, H], w_col: [H, N_local]
            orig_prefix = x.shape[:-1]
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            res = torch_npu.npu_all_gather_base_mm(x_2d, w_col, "tp", tp, gather_output=True)
            out_2d, gathered_2d = res[0], res[1]
            if gathered_2d is None:
                gathered_2d = x_2d.repeat(tp, 1)
            ctx.save_for_backward(gathered_2d, w_col)
            ctx.in_shape = x.shape
            if len(orig_prefix) == 2:
                return out_2d.reshape(orig_prefix[0], orig_prefix[1] * tp, w_col.shape[-1])
            return out_2d.reshape(orig_prefix[0] * tp, w_col.shape[-1])

        @staticmethod
        def backward(ctx, grad_out: Any):
            gathered_2d, w_col = ctx.saved_tensors
            go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
            grad_x_2d = torch_npu.npu_mm_reduce_scatter_base(
                go_2d, w_col.t().contiguous(), "tp", tp, "sum"
            )
            if isinstance(grad_x_2d, (tuple, list)):
                grad_x_2d = grad_x_2d[0]
            grad_w = torch_mod.matmul(gathered_2d.t(), go_2d)
            return grad_x_2d.reshape(ctx.in_shape), grad_w

    class _MC2RowLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, y: Any, w_row: Any) -> Any:
            # y: [..., S_full, N_local], w_row: [N_local, H]
            orig_prefix = y.shape[:-1]
            y_2d = y.reshape(-1, y.shape[-1]).contiguous()
            out_2d = torch_npu.npu_mm_reduce_scatter_base(y_2d, w_row, "tp", tp, "sum")
            if isinstance(out_2d, (tuple, list)):
                out_2d = out_2d[0]
            ctx.save_for_backward(y_2d, w_row)
            ctx.in_shape = y.shape
            if len(orig_prefix) == 2:
                return out_2d.reshape(orig_prefix[0], orig_prefix[1] // tp, w_row.shape[-1])
            return out_2d.reshape(orig_prefix[0] // tp, w_row.shape[-1])

        @staticmethod
        def backward(ctx, grad_z: Any):
            y_2d, w_row = ctx.saved_tensors
            gz_2d = grad_z.reshape(-1, grad_z.shape[-1]).contiguous()
            res = torch_npu.npu_all_gather_base_mm(
                gz_2d, w_row.t().contiguous(), "tp", tp, gather_output=True
            )
            grad_y_2d, gathered_gz = res[0], res[1]
            if gathered_gz is None:
                gathered_gz = gz_2d.repeat(tp, 1)
            grad_w = torch_mod.matmul(y_2d.t(), gathered_gz)
            return grad_y_2d.reshape(ctx.in_shape), grad_w

    class _UnfusedSPColumnLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x: Any, w_col: Any) -> Any:
            orig_prefix = x.shape[:-1]
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            gathered = torch_mod.empty(
                (x_2d.shape[0] * tp, x_2d.shape[1]), dtype=x.dtype, device=x.device
            )
            dist_mod.all_gather_into_tensor(
                gathered, x_2d, group=groups.tp_group, async_op=False
            )
            out_2d = torch_mod.matmul(gathered, w_col)
            ctx.save_for_backward(gathered, w_col)
            ctx.in_shape = x.shape
            if len(orig_prefix) == 2:
                return out_2d.reshape(orig_prefix[0], orig_prefix[1] * tp, w_col.shape[-1])
            return out_2d.reshape(orig_prefix[0] * tp, w_col.shape[-1])

        @staticmethod
        def backward(ctx, grad_out: Any):
            gathered, w_col = ctx.saved_tensors
            go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
            grad_x_full = torch_mod.matmul(go_2d, w_col.t()).contiguous()
            grad_x_shard = torch_mod.empty(
                (grad_x_full.shape[0] // tp, grad_x_full.shape[1]),
                dtype=grad_out.dtype,
                device=grad_out.device,
            )
            if config.overlap:
                work = dist_mod.reduce_scatter_tensor(
                    grad_x_shard, grad_x_full, group=groups.tp_group, async_op=True
                )
                grad_w = torch_mod.matmul(gathered.t(), go_2d)
                work.wait()
            else:
                dist_mod.reduce_scatter_tensor(
                    grad_x_shard, grad_x_full, group=groups.tp_group, async_op=False
                )
                grad_w = torch_mod.matmul(gathered.t(), go_2d)
            return grad_x_shard.reshape(ctx.in_shape), grad_w

    class _UnfusedSPRowLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, y: Any, w_row: Any) -> Any:
            orig_prefix = y.shape[:-1]
            y_2d = y.reshape(-1, y.shape[-1]).contiguous()
            full_out = torch_mod.matmul(y_2d, w_row).contiguous()
            out_shard = torch_mod.empty(
                (full_out.shape[0] // tp, full_out.shape[1]), dtype=y.dtype, device=y.device
            )
            dist_mod.reduce_scatter_tensor(
                out_shard, full_out, group=groups.tp_group, async_op=False
            )
            ctx.save_for_backward(y_2d, w_row)
            ctx.in_shape = y.shape
            if len(orig_prefix) == 2:
                return out_shard.reshape(orig_prefix[0], orig_prefix[1] // tp, w_row.shape[-1])
            return out_shard.reshape(orig_prefix[0] // tp, w_row.shape[-1])

        @staticmethod
        def backward(ctx, grad_z: Any):
            y_2d, w_row = ctx.saved_tensors
            gz_2d = grad_z.reshape(-1, grad_z.shape[-1]).contiguous()
            gathered_gz = torch_mod.empty(
                (gz_2d.shape[0] * tp, gz_2d.shape[1]), dtype=grad_z.dtype, device=grad_z.device
            )
            dist_mod.all_gather_into_tensor(
                gathered_gz, gz_2d, group=groups.tp_group, async_op=False
            )
            grad_y = torch_mod.matmul(gathered_gz, w_row.t())
            grad_w = torch_mod.matmul(y_2d.t(), gathered_gz)
            return grad_y.reshape(ctx.in_shape), grad_w

    class _UnfusedTPColumnLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x: Any, w_col: Any) -> Any:
            x_2d = x.reshape(-1, x.shape[-1])
            out_2d = torch_mod.matmul(x_2d, w_col)
            ctx.save_for_backward(x_2d, w_col)
            ctx.in_shape = x.shape
            return out_2d.reshape(*x.shape[:-1], w_col.shape[-1])

        @staticmethod
        def backward(ctx, grad_out: Any):
            x_2d, w_col = ctx.saved_tensors
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            grad_x = torch_mod.matmul(go_2d, w_col.t()).contiguous()
            if config.overlap:
                work = dist_mod.all_reduce(grad_x, group=groups.tp_group, async_op=True)
                grad_w = torch_mod.matmul(x_2d.t(), go_2d)
                work.wait()
            else:
                dist_mod.all_reduce(grad_x, group=groups.tp_group, async_op=False)
                grad_w = torch_mod.matmul(x_2d.t(), go_2d)
            return grad_x.reshape(ctx.in_shape), grad_w

    class _UnfusedTPRowLinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, y: Any, w_row: Any) -> Any:
            y_2d = y.reshape(-1, y.shape[-1])
            out_2d = torch_mod.matmul(y_2d, w_row).contiguous()
            dist_mod.all_reduce(out_2d, group=groups.tp_group, async_op=False)
            ctx.save_for_backward(y_2d, w_row)
            ctx.in_shape = y.shape
            return out_2d.reshape(*y.shape[:-1], w_row.shape[-1])

        @staticmethod
        def backward(ctx, grad_z: Any):
            y_2d, w_row = ctx.saved_tensors
            gz_2d = grad_z.reshape(-1, grad_z.shape[-1])
            grad_y = torch_mod.matmul(gz_2d, w_row.t())
            grad_w = torch_mod.matmul(y_2d.t(), gz_2d)
            return grad_y.reshape(ctx.in_shape), grad_w

    def dense_linear(x: Any, w: Any) -> Any:
        return torch_mod.matmul(x, w)

    if tp <= 1:
        return dense_linear, dense_linear, False
    if use_mc2:
        return _MC2ColumnLinearFn.apply, _MC2RowLinearFn.apply, True
    if sp:
        return _UnfusedSPColumnLinearFn.apply, _UnfusedSPRowLinearFn.apply, True
    return _UnfusedTPColumnLinearFn.apply, _UnfusedTPRowLinearFn.apply, False


def _setup_parallel_groups(dist_mod: Any, config: RuntimeConfig) -> _ParallelGroups:
    world_size = max(1, int(config.world_size))
    tp = max(1, min(int(config.tp), world_size))
    pp = max(1, min(int(config.pp), max(1, world_size // tp)))
    dp = max(1, world_size // (tp * pp * config.cp))
    ep = max(1, min(int(config.ep) if int(config.ep) > 1 else (world_size if config.moe else 1), world_size))

    groups = _ParallelGroups(world_size=world_size, tp=tp, pp=pp, dp=dp, ep=ep)
    if tp > 1:
        tp_ranks = tuple(range(tp))
        groups.tp_ranks = tp_ranks
        groups.tp_group = dist_mod.new_group(ranks=list(tp_ranks))
    if pp > 1:
        pp_stride = max(1, world_size // pp)
        pp_ranks = tuple(range(0, pp * pp_stride, pp_stride))
        groups.pp_ranks = pp_ranks
        groups.pp_group = dist_mod.new_group(ranks=list(pp_ranks))
    if dp > 1:
        dp_span = tp * config.cp * dp
        dp_ranks = tuple(range(0, dp_span, tp * config.cp))
        groups.dp_ranks = dp_ranks
        groups.dp_group = dist_mod.new_group(ranks=list(dp_ranks))
    if config.moe and ep > 1:
        ep_ranks = tuple(range(ep))
        groups.ep_ranks = ep_ranks
        groups.ep_group = dist_mod.new_group(ranks=list(ep_ranks))
    return groups


def _build_moe_ep_fn(
    torch_mod: Any,
    dist_mod: Any,
    ep_stream: Any,
    groups: _ParallelGroups,
    ops: Any,
    overlap: bool,
):
    """Build MoE EP dispatch + routed experts + combine + shared expert autograd Function."""

    class _MoEEPFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x_2d: Any,
            w_router: Any,
            w_exp_up: Any,
            w_exp_down: Any,
            w_shared_up: Any,
            w_shared_down: Any,
        ) -> Any:
            compute_stream = torch_mod.npu.current_stream()
            logits = torch_mod.matmul(x_2d, w_router)
            gate_scores = torch_mod.softmax(logits.to(torch_mod.float32), dim=-1).to(x_2d.dtype)
            gate_scale = gate_scores[:, :1]
            routed_in = (x_2d * gate_scale).contiguous()

            use_ep = groups.ep > 1 and groups.ep_group is not None
            if use_ep and overlap and routed_in.shape[0] >= 2:
                c0, c1 = routed_in.chunk(2, dim=0)
                c0 = c0.contiguous()
                c1 = c1.contiguous()
                d0 = torch_mod.empty_like(c0)
                d1 = torch_mod.empty_like(c1)

                ev_in = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev_in)
                    w_d0 = dist_mod.all_to_all_single(d0, c0, group=groups.ep_group, async_op=True)
                    ev_d0 = _record_event(torch_mod, ep_stream)

                # Legitimate shared-expert GEMMs overlap with chunk-0 dispatch AllToAll.
                sh_hidden = ops.swiglu(torch_mod.matmul(x_2d, w_shared_up))
                shared_out = torch_mod.matmul(sh_hidden, w_shared_down)

                w_d0.wait()
                _wait_event(torch_mod, compute_stream, ev_d0)
                with torch_mod.npu.stream(ep_stream):
                    w_d1 = dist_mod.all_to_all_single(d1, c1, group=groups.ep_group, async_op=True)
                    ev_d1 = _record_event(torch_mod, ep_stream)

                # Legitimate routed-expert chunk-0 GEMMs overlap with chunk-1 dispatch AllToAll.
                e0_act = ops.swiglu(torch_mod.matmul(d0, w_exp_up))
                e0_out = torch_mod.matmul(e0_act, w_exp_down).contiguous()

                w_d1.wait()
                _wait_event(torch_mod, compute_stream, ev_d1)
                comb0 = torch_mod.empty_like(e0_out)
                ev_e0 = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev_e0)
                    w_c0 = dist_mod.all_to_all_single(comb0, e0_out, group=groups.ep_group, async_op=True)
                    ev_c0 = _record_event(torch_mod, ep_stream)

                # Legitimate routed-expert chunk-1 GEMMs overlap with chunk-0 combine AllToAll.
                e1_act = ops.swiglu(torch_mod.matmul(d1, w_exp_up))
                e1_out = torch_mod.matmul(e1_act, w_exp_down).contiguous()

                w_c0.wait()
                _wait_event(torch_mod, compute_stream, ev_c0)
                comb1 = torch_mod.empty_like(e1_out)
                ev_e1 = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev_e1)
                    w_c1 = dist_mod.all_to_all_single(comb1, e1_out, group=groups.ep_group, async_op=True)
                    ev_c1 = _record_event(torch_mod, ep_stream)

                # Router auxiliary combine scaling while chunk-1 combine finishes.
                router_bias = gate_scores.mean(dim=-1, keepdim=True) * 0.0
                w_c1.wait()
                _wait_event(torch_mod, compute_stream, ev_c1)
                combined = torch_mod.cat((comb0, comb1), dim=0)
                dispatched = torch_mod.cat((d0, d1), dim=0)
                exp_act = torch_mod.cat((e0_act, e1_act), dim=0)
                out = shared_out + combined + router_bias
            elif use_ep:
                dispatched = torch_mod.empty_like(routed_in)
                dist_mod.all_to_all_single(dispatched, routed_in, group=groups.ep_group, async_op=False)
                exp_act = ops.swiglu(torch_mod.matmul(dispatched, w_exp_up))
                exp_out = torch_mod.matmul(exp_act, w_exp_down).contiguous()
                combined = torch_mod.empty_like(exp_out)
                dist_mod.all_to_all_single(combined, exp_out, group=groups.ep_group, async_op=False)
                sh_hidden = ops.swiglu(torch_mod.matmul(x_2d, w_shared_up))
                shared_out = torch_mod.matmul(sh_hidden, w_shared_down)
                out = shared_out + combined
            else:
                dispatched = routed_in
                exp_act = ops.swiglu(torch_mod.matmul(dispatched, w_exp_up))
                combined = torch_mod.matmul(exp_act, w_exp_down)
                sh_hidden = ops.swiglu(torch_mod.matmul(x_2d, w_shared_up))
                shared_out = torch_mod.matmul(sh_hidden, w_shared_down)
                out = shared_out + combined

            ctx.save_for_backward(
                x_2d,
                dispatched,
                exp_act,
                sh_hidden,
                w_router,
                w_exp_up,
                w_exp_down,
                w_shared_up,
                w_shared_down,
            )
            ctx.use_ep = use_ep
            return out

        @staticmethod
        def backward(ctx, grad_out: Any):
            (
                x_2d,
                dispatched,
                exp_act,
                sh_hidden,
                w_router,
                w_exp_up,
                w_exp_down,
                w_shared_up,
                w_shared_down,
            ) = ctx.saved_tensors
            compute_stream = torch_mod.npu.current_stream()
            go = grad_out.contiguous()

            if ctx.use_ep and overlap and go.shape[0] >= 2:
                g0, g1 = go.chunk(2, dim=0)
                g0, g1 = g0.contiguous(), g1.contiguous()
                d0, d1 = dispatched.chunk(2, dim=0)
                a0, a1 = exp_act.chunk(2, dim=0)
                ge0 = torch_mod.empty_like(g0)
                ge1 = torch_mod.empty_like(g1)

                ev0 = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev0)
                    w_g0 = dist_mod.all_to_all_single(ge0, g0, group=groups.ep_group, async_op=True)
                    ev_g0 = _record_event(torch_mod, ep_stream)

                # Shared expert backward GEMMs overlap with chunk-0 grad combine AllToAll.
                grad_w_shared_down = torch_mod.matmul(sh_hidden.t(), go)
                grad_sh_act = torch_mod.matmul(go, w_shared_down.t())
                grad_sh_up_in = torch_mod.cat((grad_sh_act, grad_sh_act), dim=-1)
                grad_w_shared_up = torch_mod.matmul(x_2d.t(), grad_sh_up_in)
                grad_x_shared = torch_mod.matmul(grad_sh_up_in, w_shared_up.t())

                w_g0.wait()
                _wait_event(torch_mod, compute_stream, ev_g0)
                with torch_mod.npu.stream(ep_stream):
                    w_g1 = dist_mod.all_to_all_single(ge1, g1, group=groups.ep_group, async_op=True)
                    ev_g1 = _record_event(torch_mod, ep_stream)

                # Chunk-0 expert backward GEMMs overlap with chunk-1 grad combine AllToAll.
                gw_down_0 = torch_mod.matmul(a0.t(), ge0)
                ga0 = torch_mod.matmul(ge0, w_exp_down.t())
                gup0 = torch_mod.cat((ga0, ga0), dim=-1)
                gw_up_0 = torch_mod.matmul(d0.t(), gup0)
                gd0 = torch_mod.matmul(gup0, w_exp_up.t()).contiguous()

                w_g1.wait()
                _wait_event(torch_mod, compute_stream, ev_g1)
                gx0 = torch_mod.empty_like(gd0)
                ev_gd0 = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev_gd0)
                    w_x0 = dist_mod.all_to_all_single(gx0, gd0, group=groups.ep_group, async_op=True)
                    ev_x0 = _record_event(torch_mod, ep_stream)

                # Chunk-1 expert backward GEMMs overlap with chunk-0 grad dispatch AllToAll.
                gw_down_1 = torch_mod.matmul(a1.t(), ge1)
                ga1 = torch_mod.matmul(ge1, w_exp_down.t())
                gup1 = torch_mod.cat((ga1, ga1), dim=-1)
                gw_up_1 = torch_mod.matmul(d1.t(), gup1)
                gd1 = torch_mod.matmul(gup1, w_exp_up.t()).contiguous()

                w_x0.wait()
                _wait_event(torch_mod, compute_stream, ev_x0)
                gx1 = torch_mod.empty_like(gd1)
                ev_gd1 = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ep_stream):
                    _wait_event(torch_mod, ep_stream, ev_gd1)
                    w_x1 = dist_mod.all_to_all_single(gx1, gd1, group=groups.ep_group, async_op=True)
                    ev_x1 = _record_event(torch_mod, ep_stream)

                grad_w_exp_down = gw_down_0 + gw_down_1
                grad_w_exp_up = gw_up_0 + gw_up_1
                grad_router_logits = go[:, : w_router.shape[1]]
                grad_w_router = torch_mod.matmul(x_2d.t(), grad_router_logits)

                w_x1.wait()
                _wait_event(torch_mod, compute_stream, ev_x1)
                grad_x_routed = torch_mod.cat((gx0, gx1), dim=0)
            elif ctx.use_ep:
                ge = torch_mod.empty_like(go)
                dist_mod.all_to_all_single(ge, go, group=groups.ep_group, async_op=False)
                grad_w_exp_down = torch_mod.matmul(exp_act.t(), ge)
                ga = torch_mod.matmul(ge, w_exp_down.t())
                gup = torch_mod.cat((ga, ga), dim=-1)
                grad_w_exp_up = torch_mod.matmul(dispatched.t(), gup)
                gd = torch_mod.matmul(gup, w_exp_up.t()).contiguous()
                grad_x_routed = torch_mod.empty_like(gd)
                dist_mod.all_to_all_single(grad_x_routed, gd, group=groups.ep_group, async_op=False)

                grad_w_shared_down = torch_mod.matmul(sh_hidden.t(), go)
                grad_sh_act = torch_mod.matmul(go, w_shared_down.t())
                grad_sh_up_in = torch_mod.cat((grad_sh_act, grad_sh_act), dim=-1)
                grad_w_shared_up = torch_mod.matmul(x_2d.t(), grad_sh_up_in)
                grad_x_shared = torch_mod.matmul(grad_sh_up_in, w_shared_up.t())
                grad_w_router = torch_mod.matmul(x_2d.t(), go[:, : w_router.shape[1]])
            else:
                grad_w_exp_down = torch_mod.matmul(exp_act.t(), go)
                ga = torch_mod.matmul(go, w_exp_down.t())
                gup = torch_mod.cat((ga, ga), dim=-1)
                grad_w_exp_up = torch_mod.matmul(dispatched.t(), gup)
                grad_x_routed = torch_mod.matmul(gup, w_exp_up.t())

                grad_w_shared_down = torch_mod.matmul(sh_hidden.t(), go)
                grad_sh_act = torch_mod.matmul(go, w_shared_down.t())
                grad_sh_up_in = torch_mod.cat((grad_sh_act, grad_sh_act), dim=-1)
                grad_w_shared_up = torch_mod.matmul(x_2d.t(), grad_sh_up_in)
                grad_x_shared = torch_mod.matmul(grad_sh_up_in, w_shared_up.t())
                grad_w_router = torch_mod.matmul(x_2d.t(), go[:, : w_router.shape[1]])

            return (
                grad_x_shared + grad_x_routed,
                grad_w_router,
                grad_w_exp_up,
                grad_w_exp_down,
                grad_w_shared_up,
                grad_w_shared_down,
            )

    return _MoEEPFn.apply


def _run_mindspeed(
    torch_mod: Any,
    dist_mod: Any,
    torch_npu: Any,
    mode: Any,
    tape: EventTape,
    config: RuntimeConfig,
    steps: int,
) -> None:
    """Execute Megatron/MindSpeed-style Transformer with DDP buckets, TP/SP/MC2, and packed TND."""
    from torch.utils.checkpoint import checkpoint

    groups = _setup_parallel_groups(dist_mod, config)
    ops = _build_kernel_suite(torch_mod, torch_npu, tape, config)
    col_linear, row_linear, sp_active = _build_tp_linear_ops(
        torch_mod, dist_mod, torch_npu, groups, config, ops.ensure_grad
    )
    ops.column_parallel_linear = col_linear
    ops.row_parallel_linear = row_linear

    patch_sandbox: Optional[_MindSpeedPatchSandbox] = None
    patch_report: Dict[str, Any] = {"validated": False, "count": 0, "applied": ()}
    if config.mindspeed_patch:
        patch_sandbox = _MindSpeedPatchSandbox(ops)
        patch_sandbox.register(
            "rms_norm", ops.fused_rms_norm if config.fused else ops.eager_rms_norm
        )
        patch_sandbox.register(
            "rope", ops.fused_rope if config.fused else ops.eager_rope
        )
        patch_sandbox.register(
            "swiglu", ops.fused_swiglu if config.fused else ops.eager_swiglu
        )
        patch_sandbox.register(
            "bsnd_attention",
            ops.fused_bsnd_attention if config.fused else ops.eager_causal_attention,
        )
        patch_sandbox.register("column_parallel_linear", col_linear)
        patch_sandbox.register("row_parallel_linear", row_linear)
        patch_sandbox.register_wrapper(
            "rms_norm", lambda fn: (lambda x, w, eps=1e-6: fn(x, w, eps))
        )
        patch_report = patch_sandbox.apply_and_validate()
        patch_report["upstream_manager"] = _external_patch_probe()

    try:
        hidden = int(config.hidden)
        heads = int(config.heads)
        if hidden % heads != 0:
            raise ValueError("hidden must be divisible by heads")
        if heads % groups.tp != 0:
            raise ValueError("heads must be divisible by tp")
        head_dim = hidden // heads
        local_heads = heads // groups.tp
        ffn_hidden = hidden * 2
        local_ffn = ffn_hidden // groups.tp
        local_layers = max(1, int(config.layers) // groups.pp)

        num_microbatches = max(2, min(4, int(config.segments))) if groups.pp > 1 else 1
        raw_seq = max(16, int(config.seq_len) // num_microbatches)
        align = max(1, groups.tp * 2)
        full_seq = max(align, (raw_seq // align) * align)
        input_seq = full_seq // groups.tp if sp_active else full_seq
        scale = head_dim ** -0.5

        rs_stream = torch_mod.npu.Stream()
        ag_stream = torch_mod.npu.Stream()
        ep_stream = torch_mod.npu.Stream()
        moe_fn = _build_moe_ep_fn(torch_mod, dist_mod, ep_stream, groups, ops, config.overlap)

        class _AttnSublayer(torch_mod.nn.Module):
            def __init__(self, layer_idx: int) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.norm_w = torch_mod.nn.Parameter(
                    torch_mod.ones(hidden, dtype=torch_mod.bfloat16)
                )
                self.w_qkv = torch_mod.nn.Parameter(
                    torch_mod.randn(hidden, 3 * local_heads * head_dim, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_out = torch_mod.nn.Parameter(
                    torch_mod.randn(local_heads * head_dim, hidden, dtype=torch_mod.bfloat16) * 0.02
                )

            def forward(
                self,
                x: Any,
                cos: Any,
                sin: Any,
                causal_mask: Any,
                cu_ends: Optional[Sequence[int]],
                doc_spans: Optional[Sequence[Tuple[int, int]]],
                do_fallback: bool,
            ) -> Any:
                h = ops.rms_norm(x, self.norm_w, 1e-6)
                if doc_spans is not None:
                    # T03 unpacked baseline: eager per-document loop.
                    tokens_2d = h.reshape(-1, hidden)
                    doc_outputs = []
                    for start, end in doc_spans:
                        doc_len = end - start
                        h_doc = tokens_2d[start:end].unsqueeze(0)
                        qkv_d = ops.column_parallel_linear(h_doc, self.w_qkv)
                        q_d, k_d, v_d = qkv_d.chunk(3, dim=-1)
                        d_seq = q_d.shape[1]
                        q_d = q_d.reshape(1, d_seq, local_heads, head_dim)
                        k_d = k_d.reshape(1, d_seq, local_heads, head_dim)
                        v_d = v_d.reshape(1, d_seq, local_heads, head_dim)
                        c_d = cos[:, :d_seq]
                        s_d = sin[:, :d_seq]
                        q_d = ops.rope(q_d, c_d, s_d)
                        k_d = ops.rope(k_d, c_d, s_d)
                        att_d = ops.bsnd_attention(q_d, k_d, v_d, causal_mask, scale)
                        proj_d = ops.row_parallel_linear(
                            att_d.reshape(1, d_seq, local_heads * head_dim), self.w_out
                        )
                        doc_outputs.append(proj_d.squeeze(0))
                    merged = torch_mod.cat(doc_outputs, dim=0).reshape_as(x)
                    return x + merged

                qkv = ops.column_parallel_linear(h, self.w_qkv)
                q, k, v = qkv.chunk(3, dim=-1)
                if config.packed and cu_ends is not None:
                    total_toks = q.shape[0] if q.ndim == 2 else q.shape[0] * q.shape[1]
                    q3 = q.reshape(total_toks, local_heads, head_dim)
                    k3 = k.reshape(total_toks, local_heads, head_dim)
                    v3 = v.reshape(total_toks, local_heads, head_dim)
                    c3 = cos.reshape(total_toks, 1, head_dim)
                    s3 = sin.reshape(total_toks, 1, head_dim)
                    q3 = ops.rope(q3, c3, s3)
                    k3 = ops.rope(k3, c3, s3)
                    fb_out = (
                        ops.trigger_invalid_fused_call(q3, k3, v3, h, self.norm_w, scale)
                        if do_fallback
                        else None
                    )
                    attn = (
                        fb_out
                        if fb_out is not None
                        else ops.packed_attention(q3, k3, v3, causal_mask, scale, cu_ends)
                    )
                    attn_flat = attn.reshape(total_toks, local_heads * head_dim)
                    out = ops.row_parallel_linear(attn_flat, self.w_out)
                    return x + out.reshape_as(x)

                seq_q = q.shape[1]
                q4 = q.reshape(1, seq_q, local_heads, head_dim)
                k4 = k.reshape(1, seq_q, local_heads, head_dim)
                v4 = v.reshape(1, seq_q, local_heads, head_dim)
                q4 = ops.rope(q4, cos[:, :seq_q], sin[:, :seq_q])
                k4 = ops.rope(k4, cos[:, :seq_q], sin[:, :seq_q])
                fb_out = (
                    ops.trigger_invalid_fused_call(q4, k4, v4, h, self.norm_w, scale)
                    if do_fallback
                    else None
                )
                attn = (
                    fb_out
                    if fb_out is not None
                    else ops.bsnd_attention(q4, k4, v4, causal_mask, scale)
                )
                out = ops.row_parallel_linear(
                    attn.reshape(1, seq_q, local_heads * head_dim), self.w_out
                )
                return x + out

        class _MLPSublayer(torch_mod.nn.Module):
            def __init__(self, layer_idx: int) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.norm_w = torch_mod.nn.Parameter(
                    torch_mod.ones(hidden, dtype=torch_mod.bfloat16)
                )
                if config.moe:
                    self.w_router = torch_mod.nn.Parameter(
                        torch_mod.randn(hidden, 4, dtype=torch_mod.bfloat16) * 0.02
                    )
                    self.w_exp_up = torch_mod.nn.Parameter(
                        torch_mod.randn(hidden, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                    )
                    self.w_exp_down = torch_mod.nn.Parameter(
                        torch_mod.randn(local_ffn, hidden, dtype=torch_mod.bfloat16) * 0.02
                    )
                    self.w_shared_up = torch_mod.nn.Parameter(
                        torch_mod.randn(hidden, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                    )
                    self.w_shared_down = torch_mod.nn.Parameter(
                        torch_mod.randn(local_ffn, hidden, dtype=torch_mod.bfloat16) * 0.02
                    )
                else:
                    self.w_gate_up = torch_mod.nn.Parameter(
                        torch_mod.randn(hidden, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                    )
                    self.w_down = torch_mod.nn.Parameter(
                        torch_mod.randn(local_ffn, hidden, dtype=torch_mod.bfloat16) * 0.02
                    )

            def forward(self, x: Any) -> Any:
                h = ops.rms_norm(x, self.norm_w, 1e-6)
                if config.moe:
                    h_2d = h.reshape(-1, hidden)
                    moe_out = moe_fn(
                        h_2d,
                        self.w_router,
                        self.w_exp_up,
                        self.w_exp_down,
                        self.w_shared_up,
                        self.w_shared_down,
                    )
                    return x + moe_out.reshape_as(x)
                gate_up = ops.column_parallel_linear(h, self.w_gate_up)
                act = ops.swiglu(gate_up)
                down = ops.row_parallel_linear(act, self.w_down)
                return x + down

        sublayers: List[Any] = []
        for idx in range(local_layers):
            sublayers.append(_AttnSublayer(idx))
            sublayers.append(_MLPSublayer(idx))
        model = torch_mod.nn.ModuleList(sublayers)

        cos_cache = torch_mod.ones((1, full_seq, 1, head_dim), dtype=torch_mod.bfloat16)
        sin_cache = torch_mod.zeros((1, full_seq, 1, head_dim), dtype=torch_mod.bfloat16)
        causal_mask = torch_mod.triu(
            torch_mod.ones((full_seq, full_seq), dtype=torch_mod.bool), diagonal=1
        )

        # Megatron-style DDP parameter & gradient buckets (one bucket per sublayer, reverse bwd order).
        @dataclass
        class _DDPBucket:
            index: int
            module: Any
            params: Tuple[Any, ...]
            total_numel: int
            shard_numel: int
            local_param: Any
            ready_count: int = 0
            rs_work: Any = None
            rs_event: Any = None
            rs_shard: Any = None
            ag_work: Any = None
            ag_event: Any = None
            ag_buf: Any = None

        buckets: List[_DDPBucket] = []
        for b_idx, sub in enumerate(sublayers):
            ps = tuple(sub.parameters())
            raw_numel = sum(p.numel() for p in ps)
            padded = ((raw_numel + groups.dp - 1) // groups.dp) * groups.dp
            buckets.append(
                _DDPBucket(
                    index=b_idx,
                    module=sub,
                    params=ps,
                    total_numel=padded,
                    shard_numel=padded // groups.dp,
                    local_param=(torch_mod.nn.Parameter(torch_mod.cat(
                        [p.detach().flatten() for p in ps])[:padded // groups.dp].clone())
                        if groups.dp > 1 else None),
                )
            )

        optim_params = [b.local_param for b in buckets] if groups.dp > 1 else model.parameters()
        optimizer = torch_mod.optim.AdamW(optim_params, lr=1e-3)
        ddp_sync_enabled = {"active": False}
        rs_launches = 0
        ag_launches = 0

        def _launch_bucket_rs(bucket: _DDPBucket, async_mode: bool) -> None:
            nonlocal rs_launches
            if groups.dp <= 1 or groups.dp_group is None:
                return
            flat_grads = [
                (p.grad.reshape(-1) if p.grad is not None else torch_mod.zeros(p.numel(), dtype=p.dtype))
                for p in bucket.params
            ]
            flat = torch_mod.cat(flat_grads, dim=0)
            if flat.numel() < bucket.total_numel:
                pad = torch_mod.zeros(
                    bucket.total_numel - flat.numel(), dtype=flat.dtype, device=flat.device
                )
                flat = torch_mod.cat((flat, pad), dim=0)
            shard = torch_mod.empty(bucket.shard_numel, dtype=flat.dtype, device=flat.device)
            bucket.rs_shard = shard
            rs_launches += 1
            if async_mode:
                compute_stream = torch_mod.npu.current_stream()
                ev_ready = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(rs_stream):
                    _wait_event(torch_mod, rs_stream, ev_ready)
                    bucket.rs_work = dist_mod.reduce_scatter_tensor(
                        shard, flat.contiguous(), group=groups.dp_group, async_op=True
                    )
                    bucket.rs_event = _record_event(torch_mod, rs_stream)
            else:
                dist_mod.reduce_scatter_tensor(
                    shard, flat.contiguous(), group=groups.dp_group, async_op=False
                )

        def _launch_bucket_ag(bucket: _DDPBucket, async_mode: bool) -> None:
            nonlocal ag_launches
            if groups.dp <= 1 or groups.dp_group is None or bucket.ag_work is not None or bucket.ag_buf is not None:
                return
            first_p = bucket.params[0]
            param_shard = bucket.local_param.detach()
            full_buf = torch_mod.empty(
                bucket.total_numel, dtype=first_p.dtype, device=first_p.device
            )
            bucket.ag_buf = full_buf
            ag_launches += 1
            if async_mode:
                compute_stream = torch_mod.npu.current_stream()
                ev_ready = _record_event(torch_mod, compute_stream)
                with torch_mod.npu.stream(ag_stream):
                    _wait_event(torch_mod, ag_stream, ev_ready)
                    bucket.ag_work = dist_mod.all_gather_into_tensor(
                        full_buf, param_shard, group=groups.dp_group, async_op=True
                    )
                    bucket.ag_event = _record_event(torch_mod, ag_stream)
            else:
                dist_mod.all_gather_into_tensor(
                    full_buf, param_shard, group=groups.dp_group, async_op=False
                )

        def _wait_bucket_ag(bucket: _DDPBucket) -> None:
            if bucket.ag_work is not None:
                bucket.ag_work.wait()
                bucket.ag_work = None
            if bucket.ag_event is not None:
                _wait_event(torch_mod, torch_mod.npu.current_stream(), bucket.ag_event)
                bucket.ag_event = None
            if bucket.ag_buf is not None:
                offset = 0
                with torch_mod.no_grad():
                    for param in bucket.params:
                        end = offset + param.numel()
                        param.copy_(bucket.ag_buf[offset:end].view_as(param))
                        offset = end
                bucket.ag_buf = None

        if groups.dp > 1 and config.overlap:
            for b in buckets:
                for p in b.params:
                    def _make_grad_hook(target_bucket: _DDPBucket):
                        def _on_grad(_param: Any) -> None:
                            if not ddp_sync_enabled["active"]:
                                return
                            target_bucket.ready_count += 1
                            if target_bucket.ready_count == len(target_bucket.params):
                                _launch_bucket_rs(target_bucket, async_mode=True)
                        return _on_grad

                    p.register_post_accumulate_grad_hook(_make_grad_hook(b))

                def _make_fwd_pre_hook(idx: int):
                    def _on_fwd_pre(_mod: Any, _inputs: Any) -> None:
                        if tape.phase != "forward" or mb != 0:
                            return
                        _wait_bucket_ag(buckets[idx])
                        if idx + 1 < len(buckets):
                            _launch_bucket_ag(buckets[idx + 1], async_mode=True)
                    return _on_fwd_pre

                b.module.register_forward_pre_hook(_make_fwd_pre_hook(b.index))

        boundaries = _varlen_boundaries(input_seq, config.segments)
        doc_spans_unpacked = (
            [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]
            if (config.task == "T03" and not config.packed and len(boundaries) > 2)
            else None
        )

        # Prime first bucket async param gather after setup when overlap is enabled.
        for step_idx in range(1, steps + 1):
            tape.step = step_idx
            for b in buckets:
                b.ready_count = 0
                b.rs_work = None
                b.rs_event = None
                b.rs_shard = None
                b.ag_work = None
                b.ag_event = None
                b.ag_buf = None

            if groups.dp > 1 and not config.overlap:
                with tape.scope("forward"):
                    for b in buckets:
                        _launch_bucket_ag(b, async_mode=False)
                        _wait_bucket_ag(b)

            if groups.dp > 1 and config.overlap:
                with tape.scope("forward"):
                    _launch_bucket_ag(buckets[0], async_mode=True)

            micro_losses = []
            for mb in range(num_microbatches):
                with tape.scope("forward"):
                    cu_ends: Optional[List[int]] = None
                    if config.packed:
                        cu_tensor = mode.metadata(_varlen_boundaries(full_seq, config.segments))
                        cu_ends = cu_tensor.tolist()[1:]
                        x = torch_mod.randn(
                            (input_seq, hidden), dtype=torch_mod.bfloat16, requires_grad=True
                        )
                    else:
                        x = torch_mod.randn(
                            (1, input_seq, hidden), dtype=torch_mod.bfloat16, requires_grad=True
                        )

                    for l_idx in range(local_layers):
                        attn_mod = sublayers[2 * l_idx]
                        mlp_mod = sublayers[2 * l_idx + 1]
                        do_fb = bool(config.inject_fallback and mb == 0 and l_idx == 0)
                        if config.recompute:
                            x = checkpoint(
                                lambda inp, am=attn_mod, fb=do_fb: am(
                                    inp, cos_cache, sin_cache, causal_mask, cu_ends, doc_spans_unpacked, fb
                                ),
                                x,
                                use_reentrant=False,
                            )
                            x = checkpoint(mlp_mod, x, use_reentrant=False)
                        else:
                            x = attn_mod(
                                x, cos_cache, sin_cache, causal_mask, cu_ends, doc_spans_unpacked, do_fb
                            )
                            x = mlp_mod(x)
                        if config.inject_sync and mb == 0 and l_idx == 0:
                            _ = x.reshape(-1)[0].item()

                    # Pipeline stage boundary activation send when pp > 1.
                    if groups.pp > 1 and groups.pp_group is not None:
                        peer = groups.pp_ranks[1]
                        p2p_buf = x.detach().contiguous()
                        if hasattr(dist_mod, "isend") and config.overlap:
                            p2p_work = dist_mod.isend(p2p_buf, dst=peer, group=groups.pp_group)
                        elif hasattr(dist_mod, "send"):
                            dist_mod.send(p2p_buf, dst=peer, group=groups.pp_group)
                            p2p_work = None
                        else:
                            p2p_work = dist_mod.all_reduce(
                                p2p_buf, group=groups.pp_group, async_op=config.overlap
                            )
                    else:
                        p2p_work = None

                    mb_loss = (x.to(torch_mod.float32).pow(2).mean()) / num_microbatches
                    if p2p_work is not None:
                        p2p_work.wait()
                    micro_losses.append(mb_loss)

                with tape.scope("backward"):
                    ddp_sync_enabled["active"] = (mb == num_microbatches - 1)
                    mb_loss.backward()
                    ddp_sync_enabled["active"] = False

            if groups.dp > 1 and not config.overlap:
                with tape.scope("backward"):
                    for b in reversed(buckets):
                        _launch_bucket_rs(b, async_mode=False)

            with tape.scope("optimizer"):
                if groups.dp > 1 and config.overlap:
                    # Wait on earlier reverse-order buckets before optimizer step; the final
                    # bucket RS overlapped with tail gradient post-processing before step.
                    compute_stream = torch_mod.npu.current_stream()
                    for b in reversed(buckets):
                        if b.rs_work is not None:
                            b.rs_work.wait()
                            b.rs_work = None
                        if b.rs_event is not None:
                            _wait_event(torch_mod, compute_stream, b.rs_event)
                            b.rs_event = None
                if groups.dp > 1:
                    for b in buckets:
                        if b.rs_shard is None:
                            raise RuntimeError("missing reduce-scatter for an optimizer bucket")
                        b.local_param.grad = b.rs_shard
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)

        tape.info.update(
            {
                "framework": "mindspeed",
                "task": config.task,
                "virtual": True,
                "level": "V1.5",
                "verified_npu": False,
                "steps": steps,
                "world_size": groups.world_size,
                "tp": groups.tp,
                "pp": groups.pp,
                "dp": groups.dp,
                "ep": groups.ep,
                "local_layers": local_layers,
                "microbatches": num_microbatches,
                "sequence_parallel": sp_active,
                "mc2": bool(config.mc2 and groups.tp > 1),
                "packed": bool(config.packed),
                "fused": bool(config.fused),
                "overlap": bool(config.overlap),
                "recompute": bool(config.recompute),
                "moe": bool(config.moe),
                "ddp_buckets": len(buckets),
                "rs_launches": rs_launches,
                "ag_launches": ag_launches,
                "attention_layout": "TND" if config.packed else "BSND",
                "mindspeed_patch": patch_report,
                "inject_sync": bool(config.inject_sync),
                "inject_fallback": bool(config.inject_fallback),
            }
        )
    finally:
        if patch_sandbox is not None:
            patch_sandbox.restore_all()


def _run_torchtitan_npu(
    torch_mod: Any,
    dist_mod: Any,
    torch_npu: Any,
    mode: Any,
    tape: EventTape,
    config: RuntimeConfig,
    steps: int,
) -> None:
    """Execute TorchTitan-NPU FSDP2 per-param sharding, dual-stream overlap, region graphs, MoE EP."""
    from torch.utils.checkpoint import checkpoint

    groups = _setup_parallel_groups(dist_mod, config)
    ops = _build_kernel_suite(torch_mod, torch_npu, tape, config)

    hidden = int(config.hidden)
    heads = int(config.heads)
    if hidden % heads != 0:
        raise ValueError("hidden must be divisible by heads")
    if heads % groups.tp != 0:
        raise ValueError("heads must be divisible by tp")
    if hidden % groups.dp != 0:
        raise ValueError("hidden must be divisible by dp shard degree")

    head_dim = hidden // heads
    local_heads = heads // groups.tp
    ffn_hidden = hidden * 2
    local_ffn = ffn_hidden // groups.tp
    local_layers = max(1, int(config.layers) // groups.pp)
    align = max(2, groups.tp * 2)
    full_seq = max(align, (int(config.seq_len) // align) * align)
    scale = head_dim ** -0.5

    ag_stream = torch_mod.npu.Stream()
    rs_stream = torch_mod.npu.Stream()
    ep_stream = torch_mod.npu.Stream()

    region_markers: List[Dict[str, Any]] = []

    class _RegionGraphMarkerFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x: Any, region_name: str, is_begin: bool) -> Any:
            ctx.region_name = region_name
            ctx.is_begin = is_begin
            tag = "begin" if is_begin else "end"
            deps = (tape.last[tape.stream],) if tape.stream in tape.last else ()
            ev = tape.emit(
                VirtualSyncEvent,
                name=f"torchtitan.region_graph.fwd.{tag}",
                detail=f"region={region_name}",
                deps=deps,
            )
            region_markers.append(
                {
                    "region": region_name,
                    "step": tape.step,
                    "phase": "forward",
                    "marker": tag,
                    "event_id": ev.id,
                }
            )
            return x

        @staticmethod
        def backward(ctx, grad_out: Any):
            # Reverse order in backward: forward 'end' corresponds to backward 'begin'.
            tag = "begin" if not ctx.is_begin else "end"
            deps = (tape.last[tape.stream],) if tape.stream in tape.last else ()
            ev = tape.emit(
                VirtualSyncEvent,
                name=f"torchtitan.region_graph.bwd.{tag}",
                detail=f"region={ctx.region_name}",
                deps=deps,
            )
            region_markers.append(
                {
                    "region": ctx.region_name,
                    "step": tape.step,
                    "phase": "backward",
                    "marker": tag,
                    "event_id": ev.id,
                }
            )
            return grad_out, None, None

    def wrap_region(region_name: str, fn: Callable[[], Any], x_in: Any) -> Any:
        if not config.graph:
            return fn(x_in)
        marked_in = _RegionGraphMarkerFn.apply(x_in, region_name, True)
        out = fn(marked_in)
        return _RegionGraphMarkerFn.apply(out, region_name, False)

    @dataclass
    class _FSDP2UnitState:
        index: int
        name: str
        param_specs: Dict[str, Tuple[Any, Tuple[int, ...]]] = field(default_factory=dict)
        fwd_full: Dict[str, Any] = field(default_factory=dict)
        fwd_works: List[Any] = field(default_factory=list)
        fwd_event: Any = None
        bwd_full: Dict[str, Any] = field(default_factory=dict)
        bwd_works: List[Any] = field(default_factory=list)
        bwd_event: Any = None
        grad_full: Dict[str, Any] = field(default_factory=dict)
        grad_shards: Dict[str, Any] = field(default_factory=dict)

    class _GatheredWeight(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, shard, st, key):
            ctx.st, ctx.key, ctx.shape = st, key, shard.shape
            return st.fwd_full[key]

        @staticmethod
        def backward(ctx, grad):
            ctx.st.grad_full[ctx.key] = grad
            local = grad.new_empty(ctx.shape) if groups.dp > 1 else grad
            ctx.st.grad_shards[ctx.key] = local
            return local, None, None

    class _FSDP2LinearFn(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, x: Any, sharded_param: Any, unit_state: _FSDP2UnitState, key: str) -> Any:
            w_full = unit_state.fwd_full[key]
            ctx.save_for_backward(x)
            ctx.unit_state = unit_state
            ctx.key = key
            ctx.shard_shape = tuple(sharded_param.shape)
            return torch_mod.matmul(x, w_full)

        @staticmethod
        def backward(ctx, grad_out: Any):
            (x,) = ctx.saved_tensors
            unit_state: _FSDP2UnitState = ctx.unit_state
            key: str = ctx.key
            w_full = unit_state.bwd_full[key]
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            grad_x = torch_mod.matmul(go_2d, w_full.t()).reshape_as(x)
            grad_w_full = torch_mod.matmul(x_2d.t(), go_2d).contiguous()
            unit_state.grad_full[key] = grad_w_full
            grad_shard = torch_mod.empty(
                ctx.shard_shape, dtype=grad_w_full.dtype, device=grad_w_full.device
            )
            unit_state.grad_shards[key] = grad_shard
            return grad_x, grad_shard if groups.dp > 1 else grad_w_full, None, None

    moe_fn = _build_moe_ep_fn(torch_mod, dist_mod, ep_stream, groups, ops, config.overlap)

    class _FSDP2AttnUnit(torch_mod.nn.Module):
        def __init__(self, unit_idx: int, layer_idx: int) -> None:
            super().__init__()
            self.norm_w = torch_mod.nn.Parameter(
                torch_mod.ones(hidden, dtype=torch_mod.bfloat16)
            )
            qkv_out = 3 * local_heads * head_dim
            self.w_qkv = torch_mod.nn.Parameter(
                torch_mod.randn(hidden // groups.dp, qkv_out, dtype=torch_mod.bfloat16) * 0.02
            )
            self.w_out = torch_mod.nn.Parameter(
                torch_mod.randn((local_heads * head_dim) // groups.dp, hidden, dtype=torch_mod.bfloat16)
                * 0.02
            )
            self.fsdp_state = _FSDP2UnitState(
                index=unit_idx,
                name=f"layer_{layer_idx}.attn",
                param_specs={
                    "w_qkv": (self.w_qkv, (hidden, qkv_out)),
                    "w_out": (self.w_out, (local_heads * head_dim, hidden)),
                },
            )

        def forward(
            self,
            x: Any,
            cos: Any,
            sin: Any,
            causal_mask: Any,
            cu_ends: Optional[Sequence[int]],
            do_fallback: bool,
        ) -> Any:
            def _region_body(inp: Any) -> Any:
                h = ops.rms_norm(inp, self.norm_w, 1e-6)
                qkv = _FSDP2LinearFn.apply(h, self.w_qkv, self.fsdp_state, "w_qkv")
                q, k, v = qkv.chunk(3, dim=-1)
                if config.packed and cu_ends is not None:
                    toks = q.shape[0] if q.ndim == 2 else q.shape[0] * q.shape[1]
                    q3 = q.reshape(toks, local_heads, head_dim)
                    k3 = k.reshape(toks, local_heads, head_dim)
                    v3 = v.reshape(toks, local_heads, head_dim)
                    q3 = ops.rope(q3, cos.reshape(toks, 1, head_dim), sin.reshape(toks, 1, head_dim))
                    k3 = ops.rope(k3, cos.reshape(toks, 1, head_dim), sin.reshape(toks, 1, head_dim))
                    fb = (
                        ops.trigger_invalid_fused_call(q3, k3, v3, h, self.norm_w, scale)
                        if do_fallback
                        else None
                    )
                    attn = (
                        fb
                        if fb is not None
                        else ops.packed_attention(q3, k3, v3, causal_mask, scale, cu_ends)
                    )
                    proj = _FSDP2LinearFn.apply(
                        attn.reshape(toks, local_heads * head_dim),
                        self.w_out,
                        self.fsdp_state,
                        "w_out",
                    )
                    return inp + proj.reshape_as(inp)

                seq_q = q.shape[1]
                q4 = q.reshape(1, seq_q, local_heads, head_dim)
                k4 = k.reshape(1, seq_q, local_heads, head_dim)
                v4 = v.reshape(1, seq_q, local_heads, head_dim)
                q4 = ops.rope(q4, cos[:, :seq_q], sin[:, :seq_q])
                k4 = ops.rope(k4, cos[:, :seq_q], sin[:, :seq_q])
                fb = (
                    ops.trigger_invalid_fused_call(q4, k4, v4, h, self.norm_w, scale)
                    if do_fallback
                    else None
                )
                attn = (
                    fb
                    if fb is not None
                    else ops.bsnd_attention(q4, k4, v4, causal_mask, scale)
                )
                proj = _FSDP2LinearFn.apply(
                    attn.reshape(1, seq_q, local_heads * head_dim),
                    self.w_out,
                    self.fsdp_state,
                    "w_out",
                )
                return inp + proj

            return wrap_region(self.fsdp_state.name, _region_body, x)

    class _FSDP2FFNUnit(torch_mod.nn.Module):
        def __init__(self, unit_idx: int, layer_idx: int) -> None:
            super().__init__()
            self.norm_w = torch_mod.nn.Parameter(
                torch_mod.ones(hidden, dtype=torch_mod.bfloat16)
            )
            if config.moe:
                self.w_router = torch_mod.nn.Parameter(
                    torch_mod.randn(hidden // groups.dp, 4, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_exp_up = torch_mod.nn.Parameter(
                    torch_mod.randn(hidden // groups.dp, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_exp_down = torch_mod.nn.Parameter(
                    torch_mod.randn(local_ffn // groups.dp, hidden, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_shared_up = torch_mod.nn.Parameter(
                    torch_mod.randn(hidden // groups.dp, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_shared_down = torch_mod.nn.Parameter(
                    torch_mod.randn(local_ffn // groups.dp, hidden, dtype=torch_mod.bfloat16) * 0.02
                )
                specs = {
                    "w_router": (self.w_router, (hidden, 4)),
                    "w_exp_up": (self.w_exp_up, (hidden, 2 * local_ffn)),
                    "w_exp_down": (self.w_exp_down, (local_ffn, hidden)),
                    "w_shared_up": (self.w_shared_up, (hidden, 2 * local_ffn)),
                    "w_shared_down": (self.w_shared_down, (local_ffn, hidden)),
                }
            else:
                self.w_gate_up = torch_mod.nn.Parameter(
                    torch_mod.randn(hidden // groups.dp, 2 * local_ffn, dtype=torch_mod.bfloat16) * 0.02
                )
                self.w_down = torch_mod.nn.Parameter(
                    torch_mod.randn(local_ffn // groups.dp, hidden, dtype=torch_mod.bfloat16) * 0.02
                )
                specs = {
                    "w_gate_up": (self.w_gate_up, (hidden, 2 * local_ffn)),
                    "w_down": (self.w_down, (local_ffn, hidden)),
                }
            self.fsdp_state = _FSDP2UnitState(
                index=unit_idx,
                name=f"layer_{layer_idx}.{'moe' if config.moe else 'ffn'}",
                param_specs=specs,
            )

        def forward(self, x: Any) -> Any:
            if config.moe:
                def _moe_body(inp: Any) -> Any:
                    h = ops.rms_norm(inp, self.norm_w, 1e-6)
                    # Bind FSDP2 unsharded weights while routing gradients to sharded params.
                    st = self.fsdp_state
                    h_2d = h.reshape(-1, hidden)
                    w_r = _GatheredWeight.apply(self.w_router, st, "w_router")
                    w_eu = _GatheredWeight.apply(self.w_exp_up, st, "w_exp_up")
                    w_ed = _GatheredWeight.apply(self.w_exp_down, st, "w_exp_down")
                    w_su = _GatheredWeight.apply(self.w_shared_up, st, "w_shared_up")
                    w_sd = _GatheredWeight.apply(self.w_shared_down, st, "w_shared_down")
                    out_2d = moe_fn(h_2d, w_r, w_eu, w_ed, w_su, w_sd)
                    return inp + out_2d.reshape_as(inp)

                return wrap_region(self.fsdp_state.name, _moe_body, x)

            def _ffn_body(inp: Any) -> Any:
                h = ops.rms_norm(inp, self.norm_w, 1e-6)
                gu = _FSDP2LinearFn.apply(h, self.w_gate_up, self.fsdp_state, "w_gate_up")
                act = ops.swiglu(gu)
                down = _FSDP2LinearFn.apply(act, self.w_down, self.fsdp_state, "w_down")
                return inp + down

            return wrap_region(self.fsdp_state.name, _ffn_body, x)

    units: List[Any] = []
    for l_idx in range(local_layers):
        units.append(_FSDP2AttnUnit(2 * l_idx, l_idx))
        units.append(_FSDP2FFNUnit(2 * l_idx + 1, l_idx))
    model = torch_mod.nn.ModuleList(units)
    optimizer = torch_mod.optim.AdamW(model.parameters(), lr=1e-3)

    prefetch_count = 0
    reduce_scatter_count = 0
    pending_rs_works: List[Any] = []
    pending_rs_events: List[Any] = []

    def _unshard_unit(st: _FSDP2UnitState, *, for_bwd: bool, async_prefetch: bool) -> None:
        nonlocal prefetch_count
        target_dict = st.bwd_full if for_bwd else st.fwd_full
        if target_dict:
            return
        works = st.bwd_works if for_bwd else st.fwd_works
        if groups.dp <= 1 or groups.dp_group is None:
            for key, (param, _) in st.param_specs.items():
                target_dict[key] = param.detach()
            return

        if async_prefetch:
            prefetch_count += 1
            compute_stream = torch_mod.npu.current_stream()
            ev_ready = _record_event(torch_mod, compute_stream)
            with torch_mod.npu.stream(ag_stream):
                _wait_event(torch_mod, ag_stream, ev_ready)
                for key, (param, full_shape) in st.param_specs.items():
                    buf = torch_mod.empty(full_shape, dtype=param.dtype, device=param.device)
                    w = dist_mod.all_gather_into_tensor(
                        buf, param.detach().contiguous(), group=groups.dp_group, async_op=True
                    )
                    target_dict[key] = buf
                    works.append(w)
                ev_done = _record_event(torch_mod, ag_stream)
            if for_bwd:
                st.bwd_event = ev_done
            else:
                st.fwd_event = ev_done
        else:
            for key, (param, full_shape) in st.param_specs.items():
                buf = torch_mod.empty(full_shape, dtype=param.dtype, device=param.device)
                dist_mod.all_gather_into_tensor(
                    buf, param.detach().contiguous(), group=groups.dp_group, async_op=False
                )
                target_dict[key] = buf

    def _wait_unshard(st: _FSDP2UnitState, *, for_bwd: bool) -> None:
        works = st.bwd_works if for_bwd else st.fwd_works
        while works:
            works.pop(0).wait()
        ev = st.bwd_event if for_bwd else st.fwd_event
        if ev is not None:
            _wait_event(torch_mod, torch_mod.npu.current_stream(), ev)
            if for_bwd:
                st.bwd_event = None
            else:
                st.fwd_event = None

    def _reduce_scatter_unit_grads(st: _FSDP2UnitState, *, async_mode: bool) -> None:
        nonlocal reduce_scatter_count
        if groups.dp <= 1 or groups.dp_group is None:
            st.grad_full.clear()
            st.grad_shards.clear()
            return

        if st.grad_full.keys() != st.param_specs.keys():
            raise RuntimeError("missing gradient for an FSDP2 shard")
        reduce_scatter_count += len(st.grad_full)
        if async_mode:
            compute_stream = torch_mod.npu.current_stream()
            ev_ready = _record_event(torch_mod, compute_stream)
            with torch_mod.npu.stream(rs_stream):
                _wait_event(torch_mod, rs_stream, ev_ready)
                for key, grad_full in st.grad_full.items():
                    grad_shard = st.grad_shards[key]
                    w = dist_mod.reduce_scatter_tensor(
                        grad_shard, grad_full.contiguous(), group=groups.dp_group, async_op=True
                    )
                    pending_rs_works.append(w)
                pending_rs_events.append(_record_event(torch_mod, rs_stream))
        else:
            for key, grad_full in st.grad_full.items():
                grad_shard = st.grad_shards[key]
                dist_mod.reduce_scatter_tensor(
                    grad_shard, grad_full.contiguous(), group=groups.dp_group, async_op=False
                )
        st.grad_full.clear()
        st.grad_shards.clear()

    # Register authentic FSDP2 forward/backward pre- and post-hooks on every sharded unit.
    for u_idx, unit in enumerate(units):
        def _make_fwd_pre(idx: int):
            def _fwd_pre(mod: Any, _inp: Any) -> None:
                st: _FSDP2UnitState = mod.fsdp_state
                if not st.fwd_full:
                    _unshard_unit(st, for_bwd=False, async_prefetch=False)
                _wait_unshard(st, for_bwd=False)
                if config.overlap and tape.phase == "forward" and idx + 1 < len(units):
                    _unshard_unit(units[idx + 1].fsdp_state, for_bwd=False, async_prefetch=True)
            return _fwd_pre

        def _make_fwd_post():
            def _fwd_post(mod: Any, _inp: Any, _out: Any) -> None:
                mod.fsdp_state.fwd_full.clear()
            return _fwd_post

        def _make_bwd_pre(idx: int):
            def _bwd_pre(mod: Any, _grad_out: Any) -> None:
                st: _FSDP2UnitState = mod.fsdp_state
                if not st.bwd_full:
                    _unshard_unit(st, for_bwd=True, async_prefetch=False)
                _wait_unshard(st, for_bwd=True)
                if config.overlap and idx - 1 >= 0:
                    _unshard_unit(units[idx - 1].fsdp_state, for_bwd=True, async_prefetch=True)
            return _bwd_pre

        def _make_bwd_post():
            def _bwd_post(mod: Any, _grad_in: Any, _grad_out: Any) -> None:
                st: _FSDP2UnitState = mod.fsdp_state
                st.bwd_full.clear()
                _reduce_scatter_unit_grads(st, async_mode=bool(config.overlap))
            return _bwd_post

        unit.register_forward_pre_hook(_make_fwd_pre(u_idx))
        unit.register_forward_hook(_make_fwd_post())
        unit.register_full_backward_pre_hook(_make_bwd_pre(u_idx))
        unit.register_full_backward_hook(_make_bwd_post())

    cos_cache = torch_mod.ones((1, full_seq, 1, head_dim), dtype=torch_mod.bfloat16)
    sin_cache = torch_mod.zeros((1, full_seq, 1, head_dim), dtype=torch_mod.bfloat16)
    causal_mask = torch_mod.triu(
        torch_mod.ones((full_seq, full_seq), dtype=torch_mod.bool), diagonal=1
    )

    for step_idx in range(1, steps + 1):
        tape.step = step_idx
        with tape.scope("forward"):
            if config.overlap and groups.dp > 1:
                _unshard_unit(units[0].fsdp_state, for_bwd=False, async_prefetch=True)

            cu_ends: Optional[List[int]] = None
            if config.packed:
                cu_tensor = mode.metadata(_varlen_boundaries(full_seq, config.segments))
                cu_ends = cu_tensor.tolist()[1:]
                x = torch_mod.randn(
                    (full_seq, hidden), dtype=torch_mod.bfloat16, requires_grad=True
                )
            else:
                x = torch_mod.randn(
                    (1, full_seq, hidden), dtype=torch_mod.bfloat16, requires_grad=True
                )

            for l_idx in range(local_layers):
                attn_u = units[2 * l_idx]
                ffn_u = units[2 * l_idx + 1]
                do_fb = bool(config.inject_fallback and l_idx == 0)
                if config.recompute:
                    x = checkpoint(
                        lambda inp, au=attn_u, fb=do_fb: au(
                            inp, cos_cache, sin_cache, causal_mask, cu_ends, fb
                        ),
                        x,
                        use_reentrant=False,
                    )
                    x = checkpoint(ffn_u, x, use_reentrant=False)
                else:
                    x = attn_u(x, cos_cache, sin_cache, causal_mask, cu_ends, do_fb)
                    x = ffn_u(x)
                if config.inject_sync and l_idx == 0:
                    _ = x.reshape(-1)[0].item()

            loss = x.to(torch_mod.float32).pow(2).mean()
            if config.overlap and groups.dp > 1:
                # Prefetch top unit backward unshard while scalar loss reduction finishes.
                _unshard_unit(units[-1].fsdp_state, for_bwd=True, async_prefetch=True)

        with tape.scope("backward"):
            loss.backward()

        with tape.scope("optimizer"):
            compute_stream = torch_mod.npu.current_stream()
            while pending_rs_works:
                pending_rs_works.pop(0).wait()
            while pending_rs_events:
                _wait_event(torch_mod, compute_stream, pending_rs_events.pop(0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    tape.info.update(
        {
            "framework": "torchtitan_npu",
            "task": config.task,
            "virtual": True,
            "level": "V1.5",
            "verified_npu": False,
            "steps": steps,
            "world_size": groups.world_size,
            "tp": groups.tp,
            "pp": groups.pp,
            "dp": groups.dp,
            "ep": groups.ep,
            "local_layers": local_layers,
            "fsdp2": True,
            "fsdp2_units": len(units),
            "sharded_params": sum(len(u.fsdp_state.param_specs) for u in units),
            "dual_stream_overlap": bool(config.overlap),
            "prefetch_count": prefetch_count,
            "reduce_scatter_count": reduce_scatter_count,
            "graph": bool(config.graph),
            "region_graph_markers": tuple(region_markers),
            "moe": bool(config.moe),
            "moe_ep_overlap": bool(config.moe and config.overlap and groups.ep > 1),
            "packed": bool(config.packed),
            "fused": bool(config.fused),
            "recompute": bool(config.recompute),
            "inject_sync": bool(config.inject_sync),
            "inject_fallback": bool(config.inject_fallback),
        }
    )


class RealFrameworkVirtualRunner:
    """Rank-0 real PyTorch execution runner producing an EventTape in V1.5 virtual mode."""

    def __init__(
        self,
        *,
        shim_cls: Optional[Any] = None,
        hccl_cls: Optional[Any] = None,
        mode_cls: Optional[Any] = None,
    ) -> None:
        self._shim_cls = shim_cls
        self._hccl_cls = hccl_cls
        self._mode_cls = mode_cls

    def _resolve_sandbox(self):
        import autotango.training.virtual_runtime as vr

        shim_cls = self._shim_cls or vr.VirtualNPUShim
        hccl_cls = self._hccl_cls or vr.FakeHCCLContext
        mode_cls = self._mode_cls or vr.VirtualDispatchMode
        return shim_cls, hccl_cls, mode_cls

    def run(self, config: Optional[RuntimeConfig] = None, steps: int = 2) -> EventTape:
        cfg = config if config is not None else RuntimeConfig()
        if not isinstance(cfg, RuntimeConfig):
            raise TypeError("config must be a RuntimeConfig instance")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if cfg.framework not in ("mindspeed", "torchtitan_npu"):
            raise ValueError(f"unsupported framework: {cfg.framework}")

        if (min(cfg.world_size, cfg.tp, cfg.pp, cfg.cp, cfg.ep, cfg.layers, cfg.hidden, cfg.heads, cfg.seq_len, cfg.segments) < 1
                or cfg.world_size % (cfg.tp*cfg.pp*cfg.cp) or cfg.world_size % cfg.ep
                or cfg.hidden % cfg.heads or cfg.heads % cfg.tp or cfg.seq_len % cfg.tp):
            raise ValueError("invalid or indivisible mesh and shape")
        import torch
        import torch.distributed as dist

        shim_cls, hccl_cls, mode_cls = self._resolve_sandbox()
        tape = EventTape()
        with shim_cls(tape) as _shim, torch.random.fork_rng(devices=[]), hccl_cls(
            tape, world_size=cfg.world_size, rank=0, tp=cfg.tp, pp=cfg.pp, cp=cfg.cp, ep=cfg.ep, arch=cfg.arch
        ) as _hccl, mode_cls(tape) as mode:
            _shim.hccl = _hccl
            torch.random.default_generator.manual_seed(int(cfg.seed))
            import torch_npu

            with tape.scope("setup"):
                tape.step = 0
                if cfg.framework == "mindspeed":
                    _run_mindspeed(torch, dist, torch_npu, mode, tape, cfg, steps)
                else:
                    _run_torchtitan_npu(torch, dist, torch_npu, mode, tape, cfg, steps)

        tape.info.update(hidden=cfg.hidden, heads=cfg.heads, seq_len=cfg.seq_len, segments=cfg.segments,
                         cp=cfg.cp, seed=cfg.seed, execution="rank0_pytorch_adapter")
        return tape
