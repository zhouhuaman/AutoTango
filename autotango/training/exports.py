"""Data-only export bundles. No generated code, shell interpolation or external writes."""
from __future__ import annotations

import json
import re

from .contracts import (Episode, FSIR, Patch, Profile, Topology, canonical, digest,
                        encode, fsir_id, identifier)
from .launch import launch_config
from .ports import Calibration, RunContext
from .storage import safe_payload


def _toml_value(value):
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if type(value) not in (str, bool, int, float):
        raise ValueError("unsupported TOML literal")
    return json.dumps(value, allow_nan=False, ensure_ascii=False)


def recipe_toml(patch, launch):
    """TOML interchange view, preserving Python recipe paths and null removals."""
    rows = ["# AutoTango V1 prediction. Apply the registered recipe edits before launch.",
            "framework = " + _toml_value(patch.framework),
            "revision = " + _toml_value(patch.revision),
            "argv = " + _toml_value(launch["argv"]),
            "hooks = " + _toml_value(patch.hooks),
            "restart = " + _toml_value(patch.restart)]
    for key, value in launch.items():
        if key != "argv" and not isinstance(value, dict):
            rows.append(key + " = " + _toml_value(value))
    for section in ("env", "training", "parallelism", "compile"):
        if section not in launch:
            continue
        rows.extend(("", "[" + section + "]"))
        for key, value in launch[section].items():
            if not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", key):
                raise ValueError("unsafe field")
            rows.append(key + " = " + _toml_value(value))
    for edit in patch.recipe:
        rows += ["", "[[edits]]", "field = " + _toml_value(edit.field)]
        for key in ("before", "after"):
            value = getattr(edit, key)
            rows.append(key + ("_is_null = true" if value is None else " = " + _toml_value(value)))
    return ("\n".join(rows) + "\n").encode()


def apply_edits(values, patch, revision, reverse=False):
    """Compare and swap a flat mapping of recipe fields. Input is never mutated."""
    if patch.status != "ready" or revision != patch.revision:
        raise ValueError("incompatible recipe")
    result = dict(values)
    for item in reversed(patch.recipe) if reverse else patch.recipe:
        expected, target = (item.after, item.before) if reverse else (item.before, item.after)
        if canonical(result.get(item.field)) != canonical(expected):
            raise ValueError("recipe drift")
        if target is None:
            result.pop(item.field, None)
        else:
            result[item.field] = encode(target)
    return result


def export(store, manifest, target, *, arm="candidate"):
    from .session import adapter, summary
    if store.stale:
        raise LookupError("stale data")
    if arm not in ("baseline", "candidate"):
        raise ValueError("unknown export arm")
    trial = manifest.selected_trial
    if arm == "baseline":
        from .session import _selected
        trial = _selected(store, manifest)[0].trial_id
    result = store.get(manifest.episodes[trial], Episode).result
    f = store.get(result.fsir_id, FSIR)
    profile = store.get(manifest.profile_id, Profile)
    topo = store.get(manifest.topology_id, Topology)
    ctx = RunContext(manifest.run_id, trial, manifest.context_id, profile, topo,
                     Calibration("raw", {}, None), 0, "python")
    patches = [store.get(k, Patch) for k in manifest.patches.get(trial, ())]
    p = next((x for x in patches if x.framework == target and x.status == "ready"), None)
    if not p or not p.tuner_id or p.unsupported or result.verdict != "pass":
        raise LookupError("no verified recipe")
    if p.fsir_id != result.fsir_id or fsir_id(adapter(target).readback(p, ctx)) != p.fsir_id:
        raise ValueError("readback failed")
    out = ("exports", identifier(manifest.run_id), target)
    if arm == "baseline":
        out += ("baseline",)
    from .hccl_vm_ext import HCCLVMBridge
    bridge = HCCLVMBridge()
    plan = bridge.plan(f, ctx)
    yaml = bridge.render_topology(topo, profile)
    store.write((*out, "topo.yaml"), yaml.encode("utf-8"))
    data = {
        "hccl_vm_plan.json": plan, "launch.json": launch_config(f, p),
        "patch.json": p, "fsir.json": f, "topology.json": topo,
        "hccl_tuner_config.json": store.get(p.tuner_id, dict),
        "summary.json": (summary(store, manifest) if arm == "candidate" else
                         {"arm": arm, "metrics": result.metrics, "trial_id": trial, "level": result.level}),
        "frontier.json": manifest.frontier,
        "episodes.json": [store.get(k, Episode) for k in manifest.episodes.values()],
    }
    from .structural_lowering import structural_patches, active_transforms
    if active_transforms(f) or "ascend_infra_bench" in profile.rules:
        structural = structural_patches(f, ctx)
        if (not structural["readback_exact"] or not structural["hccl_tuner"]["first_hit_verified"]
                or structural["hccl_tuner"]["tuner_id"] != p.tuner_id):
            raise ValueError("unverified structural patch")
        data["structural_patch.json"] = structural
        launch = data["launch.json"]
        launch["structural_overlay"] = "structural_patch.json"
        if target == "mindspeed":
            launch["argv"] = list(structural[target]["cli_args"])
            launch["env"].update(structural[target]["env"])
        if "ascend_infra_bench" in profile.rules:
            launch["host_model_recipe_required"] = True
            launch["data_bucket"] = profile.data_bucket
            if profile.data_bucket.startswith("T03."):
                launch["document_boundary_mask_required"] = True
    for name, key in zip(("atoms", "posteriors", "lessons"), manifest.knowledge):
        data[name + ".json"] = store.get(key, list)
    recipe = recipe_toml(p, data["launch.json"])
    files = {"topo.yaml": digest(yaml), "recipe.toml": digest(recipe.decode())}
    for name, body in data.items():
        content = safe_payload(body)
        files[name] = digest(content)
        store.write((*out, name), json.dumps(content, ensure_ascii=False, indent=2,
                                             allow_nan=False).encode("utf-8"))
    store.write((*out, "recipe.toml"), recipe)
    bundle = {"run_id": manifest.run_id, "snapshot_id": digest(manifest), "trial_id": trial,
              "framework": target, "level": result.level, "verified_npu": False,
              "files": files, "patch_id": p.patch_id, "fsir_id": p.fsir_id}
    store.write((*out, "bundle.json"), canonical(bundle))
    return bundle
