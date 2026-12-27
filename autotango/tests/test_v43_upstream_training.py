"""CPU reference and real two-rank coverage for shared upstream training code."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from autotango.training.virtual_runtime.upstream_training import chunked_loss, train_step


def _worker(rank, rendezvous):
    import copy
    import torch
    import torch.distributed as dist
    from datetime import timedelta

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2,
                            rank=rank, timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(43)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.SiLU(),
                                    torch.nn.Linear(8, 4)).double()
        reference = copy.deepcopy(model)
        sync = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, foreach=False)
        for _ in range(2):
            batch = torch.randn(2, 5, 4, dtype=torch.float64)
            optimizer.zero_grad()
            reference(batch).square().mean().backward()
            optimizer.step()
            for m, overlap in ((sync, False), (model, True)):
                train_step(m, lambda: m(batch[rank]).square().mean(),
                           overlap=overlap, world_size=2)
                for left, right in zip(reference.parameters(), m.parameters()):
                    torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)
        import torch.distributed.fsdp as fsdp
        if hasattr(fsdp, "fully_shard") and hasattr(fsdp.FSDPModule, "set_modules_to_forward_prefetch"):
            from autotango.training.virtual_runtime.upstream_training import shard_layers
            from torch.distributed.device_mesh import init_device_mesh
            mesh = init_device_mesh("cpu", (2,))
            local = copy.deepcopy(reference)
            shard_layers(local, [local[0], local[2]], mesh)
            opt = torch.optim.AdamW(local.parameters(), lr=1e-3, foreach=False)
            ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3, foreach=False)
            for _ in range(2):
                batch = torch.randn(2, 5, 4, dtype=torch.float64)
                opt.zero_grad()
                ref_opt.zero_grad()
                local(batch[rank]).square().mean().backward()
                reference(batch).square().mean().backward()
                opt.step()
                ref_opt.step()
                for left, right in zip(reference.parameters(), local.parameters()):
                    torch.testing.assert_close(left, right.full_tensor(), atol=1e-12, rtol=1e-12)
    finally:
        dist.destroy_process_group()


@skipUnless(find_spec("torch"), "optional torch dependency")
class UpstreamStepTests(TestCase):
    def test_sharded_update(self):
        import torch
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as temp:
            torch.multiprocessing.spawn(_worker, args=((Path(temp)/"group").as_uri(),), nprocs=2)

    def test_chunked_loss(self):
        import torch
        import torch.nn.functional as F
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            x, w, b = [torch.randn(shape, dtype=torch.float64, requires_grad=True)
                       for shape in ((2, 7, 5), (13, 5), (13,))]
            y = torch.randint(0, 13, (2, 7))
            y[0, :4] = -100
            expected = F.cross_entropy(F.linear(x, w, b).reshape(-1, 13), y.flatten())
            actual = chunked_loss(x, w, b, y)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            for left, right in zip(*(torch.autograd.grad(loss, (x, w, b))
                                     for loss in (actual, expected))):
                torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)
