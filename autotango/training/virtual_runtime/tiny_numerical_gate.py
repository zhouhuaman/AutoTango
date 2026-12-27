"""A tiny, independently executable CPU semantic oracle for the structural transforms."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .contracts import TinyNumericalReport


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(16, 48, bias=False)
        self.out = torch.nn.Linear(16, 16, bias=False)
        self.up = torch.nn.Linear(16, 64, bias=False)
        self.down = torch.nn.Linear(32, 16, bias=False)
        self.scale = torch.nn.Parameter(torch.ones(16))

    def forward(self, x, c, mask):
        norm = (
            F.rms_norm(x, (16,), self.scale, 1e-6)
            if c and c.fused
            else x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.scale
        )
        q, k, v = (t.reshape(-1, 2, 8).transpose(0, 1) for t in self.qkv(norm).chunk(3, -1))
        # Reset RoPE positions at each packed boundary, just as for separate docs.
        position = mask.long().cumsum(1).diagonal().sub(1).to(dtype=x.dtype)
        angles = position[:, None] * x.new_tensor([1.0, 0.1, 0.01, 0.001])

        def rotate(t):
            left, right = t.chunk(2, -1)
            if c and c.fused:
                return t * angles.cos().repeat(1, 2) + torch.cat((-right, left), -1) * angles.sin().repeat(
                    1, 2
                )
            return torch.cat(
                (left * angles.cos() - right * angles.sin(), right * angles.cos() + left * angles.sin()), -1
            )

        q, k = rotate(q), rotate(k)
        if c and c.fused:
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            scores = q @ k.transpose(-2, -1) / (8**0.5)
            context = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
        out = x + self.out(context.transpose(0, 1).reshape_as(x))
        a, b = self.up(out).chunk(2, -1)
        activated = (F.silu(a) if c and c.fused else a * torch.sigmoid(a)) * b
        if c and c.tp > 1:
            parts = [
                F.linear(z, w) for z, w in zip(activated.chunk(c.tp, -1), self.down.weight.chunk(c.tp, 1))
            ]
            return out + sum(parts)
        return out + self.down(activated)


class TinyNumericalGate:
    def _mask(self, docs):
        return docs[:, None] == docs[None, :]

    def check(self, config):
        from dataclasses import replace

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            model = torch.nn.ModuleList([_Block(), _Block()]).double()
            # Keep token identities explicit so the second probe is a document edit.
            embeddings = torch.randn(64, 16, dtype=torch.float64)
            token_ids = torch.arange(11)
            inputs = embeddings[token_ids]
            initial = {k: t.clone() for k, t in model.state_dict().items()}
            docs = torch.tensor([0] * 5 + [1] * 6)

            def forward(x, c):
                if c and c.packed:
                    pieces = [x]
                else:
                    pieces = list(x.split((5, 6)))
                for layer in model:
                    values = []
                    for z in pieces:
                        mask = (
                            self._mask(docs) if len(z) == 11 else torch.ones(len(z), len(z), dtype=torch.bool)
                        )
                        if c and c.recompute:
                            z = checkpoint(layer, z, c, mask, use_reentrant=False)
                        else:
                            z = layer(z, c, mask)
                        values.append(z)
                    pieces = values
                return torch.cat(pieces)

            def run(c):
                model.load_state_dict(initial)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                opt.zero_grad(set_to_none=True)
                loss = forward(inputs, c).square().mean()
                loss.backward()
                grads = [p.grad.clone() for p in model.parameters()]
                if c and (c.overlap or c.framework == "torchtitan_npu") and c.world_size > c.tp * c.pp * c.cp:
                    # Replay a partitioned AdamW update on the same reduced gradients.
                    # CPU shards share the parameter storage, including uneven tails.
                    partitions = c.world_size // (c.tp * c.pp * c.cp)
                    shards = []
                    for p in model.parameters():
                        for data, g in zip(
                            p.detach().flatten().chunk(partitions), p.grad.flatten().chunk(partitions)
                        ):
                            piece = torch.nn.Parameter(data)
                            piece.grad = g
                            shards.append(piece)
                    opt = torch.optim.AdamW(shards, lr=1e-3)
                opt.step()
                return loss.item(), grads, [p.detach().clone() for p in model.parameters()]

            def probe(x):
                x = x.detach().clone().requires_grad_(True)
                z = forward(x, replace(config, packed=True))[:5]
                return z, torch.autograd.grad(z.square().sum(), (x, *model.parameters()))

            def delta(a, b):
                return torch.stack([(x - y).abs().max() for x, y in zip(a, b)]).max().item()

            a, ga, pa = run(None)
            b, gb, pb = run(config)
            changed = embeddings[torch.cat([token_ids[:5], token_ids[5:] + 11])]
            z0, g0 = probe(inputs)
            z1, g1 = probe(changed)
            loss, grad, update = abs(a - b), delta(ga, gb), delta(pa, pb)
            out_diff, grad_diff = delta([z0], [z1]), delta(g0, g1)
            passed = all(v < 1e-9 for v in (loss, grad, update)) and out_diff == grad_diff == 0
            return TinyNumericalReport(passed, loss, grad, update, out_diff, grad_diff, "two-layer CPU fp64")
