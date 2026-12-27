"""Project a validated training intent onto runtime fields, without importing frameworks."""
from __future__ import annotations

from dataclasses import replace

from .contracts import FSIR, Patch, fsir_id


def launch_config(f: FSIR, patch: Patch) -> dict:
    """Separate deployable settings from simulation metadata and training semantics."""
    if (patch.status != "ready" or patch.unsupported or patch.fsir_id != fsir_id(f)
            or f.revision != patch.revision or f.framework != patch.framework):
        raise ValueError("unverified patch")
    data = {
        "argv": list(patch.argv),
        "env": {entry.name: entry.value for entry in patch.env},
        "world_size": f.parallel.world_size,
        "workload_profile": f.profile,
        "hardware_validation": "required",
        "assumed_dtype": f.sched.dtype,
    }
    if patch.tuner_id:
        data["env"]["HCCL_ALG_CONFIG_FILE"] = "hccl_tuner_config.json"
        data["required_external_env"] = ["HCCL_ALG_TUNER_PLUGIN"]
    if f.framework == "mindspeed":
        # Megatron's Adam optimizer implements decoupled weight decay.
        args = data["argv"]
        if "--optimizer" in args and args[args.index("--optimizer")+1] == "adamw":
            args[args.index("--optimizer")+1] = "adam"
        return data
    p = f.parallel
    data.update({
        "requires_python_overlay": True,
        "recipe_owns_model_and_precision": True,
        "parallelism": {
            "data_parallel_replicate_degree": p.dp_replicate,
            "data_parallel_shard_degree": p.dp_shard,
            "tensor_parallel_degree": p.tp,
            "pipeline_parallel_degree": p.pp,
            "context_parallel_degree": p.cp,
            "expert_parallel_degree": p.ep,
        },
        "training": {
            "num_tokens_per_microbatch_per_dp_rank": f.sched.micro_tokens,
            "num_tokens_per_train_step": f.workload.step_tokens,
        },
        "compile": {
            "enable_passes": f.options.enable_passes,
            "ep_overlap": f.graph.ep_overlap,
            "cp_overlap": f.graph.cp_overlap,
        },
    })
    return data


def overlay_graph_trainer(config, f: FSIR, patch: Patch, *, revision: str):
    """Return a derived TorchTitan config. Caller supplies its registered model and optimizer.

    An upstream recipe may have its own model shape and FP8 policy. This helper
    changes parallelism, batch size and graph scheduling only. A changed workload
    must get a fresh baseline before interpreting any performance or accuracy.
    """
    if revision != f.revision or f.framework != "torchtitan_npu" or f.graph.mode != "graph_trainer":
        raise ValueError("expected matching GraphTrainer revision")
    settings = launch_config(f, patch)
    graph = config.compile
    if not graph or not isinstance(graph.pass_pipeline, str):
        raise ValueError("missing pass pipeline")
    passes = [x for x in graph.pass_pipeline.split("+") if x != "npu_auto_overlap"]
    if f.graph.ep_overlap == "auto":
        passes.append("npu_auto_overlap")
    if not passes or not passes[0]:
        raise ValueError("missing base passes")
    changes = dict(enable_passes=f.options.enable_passes, pass_pipeline="+".join(passes),
                   ep_overlap=replace(graph.ep_overlap, enabled=f.graph.ep_overlap != "off"))
    if getattr(graph, "cp_overlap", None) is not None:
        changes["cp_overlap"] = replace(graph.cp_overlap, enabled=f.graph.cp_overlap)
    elif f.graph.cp_overlap:
        raise ValueError("missing CP overlap support")
    return replace(config, training=replace(config.training, **settings["training"]),
                   parallelism=replace(config.parallelism, **settings["parallelism"]),
                   compile=replace(graph, **changes))
