"""Extract bounded metadata and literal settings from revision-checked training sources."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from autotango.training.contracts import Atom, Edit, SourceRef, digest, loads
from autotango.training.storage import safe_payload


def _source(repo, rel):
    p = repo / rel
    if (not p.is_file() or p.is_symlink() or repo.is_symlink()
            or not p.resolve().is_relative_to(repo.resolve()) or p.stat().st_size > 2_000_000):
        raise ValueError("unsafe reference file")
    return p.read_text(encoding="utf-8")


def _entry(source, layer, framework, trigger, field, value, guard):
    key = "FSIR-SRC-" + digest([source.repo, source.path, source.symbol, field, value])[:20]
    a = Atom(key, layer, (framework,), tuple(dict.fromkeys(trigger)),
             (Edit(field, None, value),), (guard,), (), (), (source,), ())
    safe_payload(a)
    return a


def extract(refs: Path):
    """No imports, path-bearing literals, arbitrary expressions or source excerpts."""
    ms = refs / "MindSpeed"
    tt = refs / "torchtitan-npu"
    hccl = refs / "hccl"
    for root in (ms, tt, hccl):
        if root.is_symlink() or not root.resolve().is_relative_to(refs.resolve()):
            raise ValueError("unsafe repository root")
    features = {
        "moe/moe_alltoall_overlap.py": ("graph", "guard_ms_mc2_exclusivity"),
        "moe/moe_alltoall_mc2.py": ("comm", "guard_ms_mc2_exclusivity"),
        "pipeline_parallel/dualpipev_feature.py": ("sched", "guard_ms_dualpipev_bounds"),
        "tensor_parallel/mc2.py": ("parallel", "guard_ep_mesh_coverage"),
        "hccl_buffer/hccl_buffer_adaptive.py": ("comm", "guard_hccl_tuner_first_match"),
    }
    for path, (layer, guard) in features.items():
        relative = "features_manager/" + path
        tree = ast.parse(_source(ms, "mindspeed/" + relative))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            src = SourceRef("mindspeed", "b2d2e775865c", relative, node.name, node.lineno)
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or not call.args:
                    continue
                literal = call.args[0]
                if not isinstance(literal, ast.Constant) or not isinstance(literal.value, str):
                    continue
                value = literal.value
                if call.func.attr == "add_argument" and re.fullmatch(r"--[a-z0-9-]{1,80}", value):
                    tag = value[2:].replace("-", "_")
                    yield _entry(src, layer, "mindspeed", (tag, "argument"), "source.argument", value, guard)
                if call.func.attr == "register_patch" and re.fullmatch(r"[A-Za-z0-9_.]{1,120}", value):
                    yield _entry(src, layer, "mindspeed", ("patch", value.split(".")[-1]),
                                 "source.hook", value, guard)

    recipe = "torchtitan_npu_recipes/tests/graph_trainer/deepseek_v4.py"
    fields = {"expert_parallel_degree", "data_parallel_shard_degree", "data_parallel_replicate_degree",
              "context_parallel_degree", "tensor_parallel_degree", "pipeline_parallel_degree",
              "num_tokens_per_microbatch_per_dp_rank", "num_tokens_per_train_step"}
    for func in ast.parse(_source(tt, recipe)).body:
        if not isinstance(func, ast.FunctionDef):
            continue
        for item in ast.walk(func):
            if isinstance(item, ast.keyword):
                key, value = item.arg, item.value
            elif isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Attribute):
                key, value = item.targets[0].attr, item.value
            else:
                continue
            if key not in fields or not isinstance(value, ast.Constant) or type(value.value) is not int:
                continue
            sched = key.startswith("num_tokens")
            src = SourceRef("torchtitan_npu", "c8990d9ad56f", recipe, func.name, item.lineno)
            yield _entry(src, "sched" if sched else "parallel", "torchtitan_npu",
                         ("recipe", "deepseek_v4", key), "source." + key, value.value,
                         "guard_ep_mesh_coverage")
    cfg = "config/configs.py"
    for cls in ast.parse(_source(tt, "torchtitan_npu/" + cfg)).body:
        if not isinstance(cls, ast.ClassDef) or not cls.name.endswith("Config"):
            continue
        for field in cls.body:
            if (isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                    and isinstance(field.value, ast.Constant) and type(field.value.value) is bool
                    and re.search("expert|overlap|quantiz|dispatch", field.target.id)):
                src = SourceRef("torchtitan_npu", "c8990d9ad56f", cfg, cls.name, field.lineno)
                yield _entry(src, "graph", "torchtitan_npu", ("dataclass", field.target.id),
                             "source." + field.target.id, field.value.value, "guard_ep_dual_chunk_pass_order")

    for path in sorted((hccl / "examples/02_collectives").glob("*/README.md")):
        rel = path.relative_to(hccl).as_posix()
        text = _source(hccl, rel)
        match = re.search(r"^hccl-vm mock-comm (\d+)\b", text, re.M)
        if not match:
            continue
        kind = path.parent.name.split("_", 1)[-1]
        src = SourceRef("hccl", "3d8f1e57094f", rel, "mock-comm", text.count("\n", 0, match.start())+1)
        yield _entry(src, "comm", "all", ("hccl", kind, "checker"), "source.mock_comm",
                     int(match[1]), "guard_vm_checker_vs_self_check")
    rel = "examples/07_tuner_plugin/README.md"
    text = _source(hccl, rel)
    for block in re.finditer(r"^```json\s*(.*?)\n```", text, re.M | re.S):
        try:
            config = loads(block[1])
        except ValueError:
            continue
        if not isinstance(config, dict) or config.get("version") != 1:
            continue
        for kind, family in config["op_types"].items():
            src = SourceRef("hccl", "3d8f1e57094f", rel, "op_types", text.count("\n", 0, block.start())+1)
            for rule in family["rules"]:
                values = tuple(rule[k] for k in ("engine", "executor", "template"))
                if all(re.fullmatch("[a-z0-9_]{1,48}", v) for v in (kind, *values)):
                    yield _entry(src, "comm", "all", ("tuner", kind), "source.tuner", values,
                                 "guard_hccl_tuner_first_match")
