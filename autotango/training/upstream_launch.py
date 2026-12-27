"""Run the exported Qwen3 recipe on a real HCCL group. No virtual backend."""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
from unittest.mock import patch

from .contracts import digest, loads


def load_recipe(path):
    """Read a validated search result. Only local adapters are executable."""
    directory = Path(path)
    recipe = loads((directory / "deployment.json").read_bytes())
    summary = loads((directory / "summary.json").read_bytes())
    tuner = loads((directory / "hccl_tuner_config.json").read_bytes())
    framework = recipe["framework"]
    if (framework not in ("mindspeed-llm", "torchtitan-npu") or framework != summary["framework"]
            or summary["passed"] is not True or recipe["winner_patches"] != summary["winner_patches"]
            or digest(tuner) != recipe["hccl_tuner_id"] or recipe != summary["deployment"]
            or summary["level"] != "V1.5" or summary["V2"] != 0):
        raise ValueError("inconsistent upstream deployment")
    module = importlib.import_module(".virtual_runtime.upstream_" + framework.replace("-", "_"), __package__)
    if set(recipe["winner_patches"]) - set(module.PATCHES):
        raise ValueError("unsupported framework edit")
    return module, recipe, summary["workload"]


def build_model(framework, layers, seq_len):
    """Build real modules directly on the caller's default device and dtype."""
    if framework == "mindspeed-llm":
        from transformers import Qwen3Config
        with patch.dict(os.environ, TRAINING_BACKEND="fsdp2"):
            from mindspeed_llm.fsdp2.models.qwen3.qwen3 import Qwen3ForCausalLM
        config = Qwen3Config(hidden_size=2560, intermediate_size=9728, num_attention_heads=32,
                             num_key_value_heads=8, head_dim=128, num_hidden_layers=layers,
                             vocab_size=151936, tie_word_embeddings=True, use_cache=False,
                             attn_implementation="eager", rope_theta=1000000.)
        with patch.object(Qwen3ForCausalLM, "_tied_weights_keys",
                          {"lm_head.weight": "model.embed_tokens.weight"}):
            return Qwen3ForCausalLM(config)
    if framework != "torchtitan-npu":
        raise ValueError("unknown framework")
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.qwen3 import build_model_config
    config = build_model_config("4B", seq_len=seq_len, attn_backend="flex",
                                parallelism=ParallelismConfig())
    config.layers = config.layers[:layers]
    model = config.build()
    model.init_states()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--slice", action="store_true")
    args = parser.parse_args()
    bridge, recipe, shape = load_recipe(args.bundle)
    if args.steps < 1:
        parser.error("steps must be positive")
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    if not torch.npu.is_available():
        raise RuntimeError("requires real Ascend devices")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != shape["world_size"]:
            raise ValueError("world size differs from recipe")
        layers = shape["layers"] if args.slice else 36
        seq_len = shape["seq_len"]
        flags = () if args.baseline else tuple(recipe["winner_patches"])
        if recipe["framework"] == "torchtitan-npu":
            bridge._load_upstream_modules()
        torch.manual_seed(43)
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device(device):
                model = build_model(recipe["framework"], layers, seq_len).train()
        finally:
            torch.set_default_dtype(old)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p, src=0)
        torch.manual_seed(4300 + dist.get_rank())
        for _ in range(args.steps):
            data = torch.randint(0, 151936, (1, seq_len+1), device=device)
            tokens, labels = data[:, :-1], data[:, 1:]
            if recipe["framework"] == "mindspeed-llm":
                labels = bridge._build_aligned_causal_labels(torch, tokens, bridge._packed_cu_seqlens(seq_len))
            loss = bridge.hardware_step(model, tokens, labels, patches=flags,
                                        world_size=dist.get_world_size())
        torch.npu.synchronize()
        if dist.get_rank() == 0:
            print("Final rank-zero loss", float(loss))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
