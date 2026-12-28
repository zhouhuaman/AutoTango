"""Shared framework-side loss and data-parallel step for upstream adapters.

No virtual device APIs here. The same tensor operations and c10d calls execute
under the interceptor or on a process group initialized by the host application.
"""
from __future__ import annotations


def chunked_loss(hidden, weight, bias, labels, chunks=4):
    """Mean linear CE for already aligned targets, with bounded saved logits."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    x, y = hidden.flatten(0, -2), labels.reshape(-1)
    if len(x) != len(y) or chunks < 1 or not len(y):
        raise ValueError("expected aligned nonempty targets and positive chunks")

    def partial(h, target):
        logits = F.linear(h, weight, bias)
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        return F.cross_entropy(logits, target, reduction="sum")

    # Non-reentrant checkpoint also propagates gradients to captured weights.
    # Retain only scalar losses between chunks. Count non-padding tokens once.
    return sum(checkpoint(partial, h, target, use_reentrant=False, preserve_rng_state=False)
               for h, target in zip(x.chunk(chunks), y.chunk(chunks))) / y.ne(-100).sum()


def streaming_chunked_loss(hidden, weight, bias, labels, chunks=4):
    """Aligned mean CE, ignore -100. Cache first derivatives, never replay the head.

    One logits tile at a time. The weight gradient is accumulated directly
    with addmm_ to avoid allocating another vocabulary-sized matrix per tile.
    """
    import torch
    import torch.nn.functional as F
    from torch.autograd.function import once_differentiable

    class StreamingCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, target):
            dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            valid = target.ne(-100)
            count = valid.sum()
            total = x.new_zeros((), dtype=dtype)
            dx = torch.empty_like(x)
            dw = torch.zeros_like(w)
            db = torch.zeros_like(b) if b is not None else None
            for h, y, keep, dh in zip(*(t.chunk(chunks) for t in (x, target, valid, dx))):
                logp = F.log_softmax(F.linear(h, w, b), dim=-1, dtype=dtype)
                total.add_(F.nll_loss(logp, y, reduction="sum", ignore_index=-100))
                # dL/dlogits = (p - one_hot) / N. Mask before dividing
                # so all-padding batches retain zero gradients, like mean CE.
                logp.exp_().scatter_add_(1, y.clamp_min(0)[:, None], -keep[:, None].to(dtype))
                logp.mul_(keep[:, None]).div_(count.clamp_min(1))
                dz = logp.to(x.dtype)
                torch.mm(dz, w, out=dh)
                dw.addmm_(dz.T, h)
                if db is not None:
                    db.add_(dz.sum(0))
                del logp, dz
            ctx.save_for_backward(dx, dw, db)
            return total / count

        @staticmethod
        @once_differentiable
        def backward(ctx, scale):
            return tuple(g * scale if g is not None and need else None
                         for g, need in zip(ctx.saved_tensors, ctx.needs_input_grad)) + (None,)

    x, y = hidden.flatten(0, -2), labels.reshape(-1)
    if len(x) != len(y) or type(chunks) is not int or chunks < 1 or not len(y):
        raise ValueError("expected aligned nonempty targets and positive chunks")
    return StreamingCE.apply(x, weight, bias, y)


class _ParallelAdamW:
    """Synchronous DP or ZeRO-2 with one ready bucket per unique parameter.

    All ranks must start from identical weights, use the same static autograd
    graph, and have an initialized world group. No outer DDP/FSDP wrapper.
    Updated weights are gathered while the next shard is being optimized.
    """
    def __init__(self, model, overlap, size, rank):
        import torch
        self.params = tuple(p for p in model.parameters() if p.requires_grad)
        self.options = (overlap, size, rank)
        self.shards = {}
        if overlap:
            for p in self.params:
                if not p.is_contiguous() or p.numel() % size:
                    raise ValueError("parallel AdamW requires contiguous divisible parameters")
                local = p.detach().view(size, -1)[rank].clone()
                shard = torch.nn.Parameter(local)
                self.shards[p] = (shard, torch.optim.AdamW([shard], lr=1e-3, foreach=False))
        else:
            self.optimizer = torch.optim.AdamW(self.params, lr=1e-3, foreach=False)

    def update(self, loss, tape):
        import torch.distributed as dist
        overlap, size, _ = self.options
        pending = {}
        gathers = []

        def scatter(p):
            if p in pending:
                raise RuntimeError("a parameter became ready twice")
            grad = p.grad.contiguous().view(-1)
            shard, _ = self.shards[p]
            dst = shard.new_empty(shard.shape)
            work = dist.reduce_scatter_tensor(dst, grad, async_op=True)
            pending[p] = (work, grad, dst)
            p.grad = None

        handles = []
        try:
            if overlap:
                handles = [p.register_post_accumulate_grad_hook(scatter) for p in self.params]
            loss.backward()
            if tape is not None:
                tape.phase = "optimizer"
            if not overlap:
                for p in self.params:
                    if p.grad is None:
                        raise RuntimeError("missing gradient")
                    if size > 1:
                        dist.all_reduce(p.grad)
                        p.grad.div_(size)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                return

            if len(pending) != len(self.params):
                raise RuntimeError("missing gradient bucket")
            for p in tuple(pending):
                work, src, dst = pending.pop(p)
                work.wait()
                shard, optim = self.shards[p]
                shard.grad = dst.div_(size)
                optim.step()
                optim.zero_grad(set_to_none=True)
                gathers.append(dist.all_gather_into_tensor(
                    p.detach().view(-1), shard.detach(), async_op=True))
                del src, dst
        finally:
            for handle in handles:
                handle.remove()
            for work, _, _ in pending.values():
                work.wait()
            for work in gathers:
                work.wait()


def train_step(model, loss_fn, *, overlap, world_size, tape=None):
    """Own optimizer state per model across steps. Input is an unwrapped model."""
    import torch.distributed as dist
    size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if size != world_size or (overlap and size < 2):
        raise ValueError("incompatible data-parallel group")
    state = getattr(model, "_autotango_adamw", None)
    if state is None:
        state = model._autotango_adamw = _ParallelAdamW(model, overlap, size, rank)
    elif state.options != (overlap, size, rank):
        raise ValueError("cannot change sharding of an active optimizer")
    model.zero_grad(set_to_none=True)
    if tape is not None:
        tape.step += 1
        tape.phase = "forward"
    loss = loss_fn()
    if tape is not None:
        tape.phase = "backward"
    state.update(loss, tape)
    return loss.detach()


def shard_layers(model, layers, mesh, *, prefetch=True):
    """Native FSDP2 alternative for trainers that already own their optimizer.

    Apply before optimizer creation to a fresh model, never alongside train_step.
    Keep shared embedding/output weights at root. Use the backend's FSDP copy
    and all-gather streams; issue each next block's gather from its predecessor.
    """
    from torch.distributed.fsdp import fully_shard
    blocks = list(layers)
    if not blocks or len(set(blocks)) != len(blocks) or model in blocks:
        raise ValueError("expected distinct child transformer blocks")
    for block in blocks:
        fully_shard(block, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    if prefetch:
        for earlier, later in zip(blocks, blocks[1:]):
            earlier.set_modules_to_forward_prefetch([later])
            later.set_modules_to_backward_prefetch([earlier])
    return model
