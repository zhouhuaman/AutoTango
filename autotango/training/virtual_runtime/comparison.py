"""Paired CPU interception experiments with one controlled set of transforms per task."""

from dataclasses import replace

from .contracts import RuntimeConfig
from .integration import make_verifier, save_profile


def compare(store, framework, task, export_trace=None, seed=17, arch="Ascend910B2"):
    if (task == "fsdp2") != (framework == "torchtitan-npu") or seed < 0:
        raise ValueError("framework/task mismatch or invalid seed")
    tp = task == "T02"
    base = RuntimeConfig(
        framework=framework.replace("-", "_"),
        task=task,
        seed=seed,
        arch=arch,
        tp=2 if tp else 1,
        segments=4 if task == "T03" else 1,
    )
    candidate = replace(
        base,
        fused=True,
        overlap=True,
        mc2=tp,
        sequence_parallel=tp,
        packed=task == "T03",
        graph=task == "fsdp2",
    )
    verifier = make_verifier(store, {"Ascend910B2": "910B2", "Ascend950DT_9582": "950DT"}[arch])
    report = {
        "framework": framework,
        "task": task,
        "level": "V1.5",
        "verified_npu": False,
        "v2_receipts": 0,
        "arch": arch,
        "seed": seed,
        "execution": "pytorch_rank0_adapter",
    }
    for arm, config in (("baseline", base), ("candidate", candidate)):
        path = export_trace
        if path is not None:
            if arm == "baseline":
                path = path.with_name(path.stem + ".baseline" + path.suffix)
            if path.is_symlink():
                raise PermissionError("symlink trace target")
            path.parent.mkdir(parents=True, exist_ok=True)
        report[arm] = verifier.verify(config=config, steps=2, tiny=True, export_trace=path)
        report[arm + "_config"] = config
    save_profile(store, report["candidate"], task=task)
    return report
