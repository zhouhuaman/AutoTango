"""Read-only hardware executor boundary. Digest checks do not authenticate the producer.

The operator provisions a trusted read-only registry outside the writable run store.
No filesystem paths, measured values or success flags are accepted via HTTP.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from statistics import median
from math import isfinite

from .benchmark import BenchmarkSuite, Probes, source_audit
from .contracts import (Episode, FSIR, Metrics, Patch, Profile, Receipt, Topology,
                        canonical, decode, digest, identifier, loads)
from .storage import TrainingStore, safe_payload
from .shadow_workloads import case_for


def registered(store: TrainingStore, key: str):
    root = os.environ.get("AUTOTANGO_RECEIPTS")
    if not root:
        raise LookupError("no registered executor")
    registry = TrainingStore(Path(root))
    if registry.root.resolve() == store.root.resolve():
        raise ValueError("use independent registry")
    record = registry.path(identifier(key) + ".json")
    if record.stat().st_mode & 0o222 or record.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("receipt is writable or too large")
    raw = safe_payload(loads(record.read_bytes()))
    if set(raw) != {"receipt", "evidence"}:
        raise ValueError("invalid envelope")
    receipt = decode(Receipt, raw["receipt"])
    if (receipt.receipt_id != key or digest(raw["evidence"]) != receipt.evidence_digest
            or not receipt.independent):
        raise ValueError("untrusted evidence")
    return receipt, raw["evidence"]


def _arm(store, receipt, evidence):
    manifest = store.read(evidence["run_id"])
    if not manifest or store.stale:
        raise LookupError("unknown prediction")
    trial = identifier(evidence["trial_id"])
    ep = store.get(manifest.episodes[trial], Episode)
    prediction = ep.result
    fsir = store.get(receipt.fsir_id, FSIR)
    profile = store.get(manifest.profile_id, Profile)
    topology = store.get(manifest.topology_id, Topology)
    patches = [store.get(k, Patch) for k in manifest.patches.get(trial, ())]
    patch = next((p for p in patches if p.patch_id == receipt.effective_patch_id), None)
    case = case_for(profile)
    if case:
        baseline, expected = case.prepare(0, fsir.framework)
        from .structural_lowering import structural_patches
        if (evidence.get("structural_patch_digest") != digest(structural_patches(fsir, expected))
                or receipt.level != "V2" or profile != expected.profile or topology != expected.topology
                or evidence.get("task_id") != case.code or evidence.get("case") != case.name
                or fsir.workload != baseline.fsir.workload
                or (receipt.baseline_id is None and fsir != baseline.fsir)
                or (receipt.baseline_id is not None and trial != manifest.selected_trial)):
            raise ValueError("invalid benchmark arm")
    if (not patch or patch.status != "ready" or patch.fsir_id != receipt.fsir_id
            or patch.hooks != receipt.active_hooks or prediction.level != "V1"
            or prediction.verdict != "pass" or prediction.fsir_id != receipt.fsir_id
            or prediction.context_id != receipt.context_id or profile.stack_rev != receipt.stack_rev
            or receipt.topology_digest != manifest.topology_id
            or (receipt.level == "V2" and topology.world_size != (case.npus if case else 8))
            or (receipt.level == "V3" and (topology.world_size < 16 or not evidence["physical_planes"]))
            or not receipt.samples or max(m.peak_hbm_bytes for m in receipt.samples) > topology.hbm_bytes):
        raise ValueError("stale or inconsistent measurement")
    groups = evidence["groups"]
    if (len(groups) != 3 or [v for group in groups for v in group] != [s.step_ns for s in receipt.samples]
            or any(len(group) < 35 for group in groups)):
        raise ValueError("incomplete paired samples")
    if case:
        # The independent 3x35 paired calibration protocol remains mandatory.
        # Wall times are per arm and include startup, distinct from update times.
        elapsed = evidence["elapsed_s"]
        if type(elapsed) not in (int, float) or not isfinite(elapsed) or not 0 < elapsed <= 7200:
            raise ValueError("invalid benchmark time budget")
        if case.code != "T06":
            wall = evidence.get("wall_ns")
            if (not isinstance(wall, list) or len(wall) != len(groups)
                    or any(type(t) is not int or t < sum(group)
                           for t, group in zip(wall, groups))):
                raise ValueError("missing paired E2E times")
        elif evidence.get("fresh_step_31") is not True:
            raise ValueError("missing fresh restart")
    probes = decode(Probes, evidence["probes"])
    steady = []
    i = 0
    for group in groups:
        steady.extend(receipt.samples[i+5:i+len(group)])
        i += len(group)
    metrics = Metrics(median(m.mfu for m in steady), round(median(m.step_ns for m in steady)),
                      max(m.peak_hbm_bytes for m in receipt.samples),
                      median(m.bubble_ratio for m in steady), median(m.comm_exposed_ratio for m in steady))
    result = replace(prediction, trial_id=receipt.receipt_id, level=receipt.level, backend="npu",
                     metrics=metrics, trace_id=None, receipt_id=receipt.receipt_id)
    return ep, fsir, profile, patch, probes, groups, result


def import_pair(store, receipt: Receipt):
    """Admit a baseline and its challenger atomically, rejecting duplicate observations."""
    if not receipt.baseline_id:
        raise ValueError("challenger required")
    actual, evidence = registered(store, receipt.receipt_id)
    if actual != receipt:
        raise ValueError("changed registration")
    base, control = registered(store, receipt.baseline_id)
    if (base.baseline_id or base.family_id != actual.family_id or base.level != actual.level
            or base.context_id != actual.context_id or base.fsir_id == actual.fsir_id
            or base.evidence_digest == actual.evidence_digest or not base.numeric_ok
            or control["pair_order"] != evidence["pair_order"]
            or evidence["pair_order"] not in (["AB", "BA", "AB"], ["BA", "AB", "BA"])):
        raise ValueError("not a matched baseline")
    ep0, f0, _, p0, gold, groups0, a = _arm(store, base, control)
    ep, f, profile, patch, probes, groups, b = _arm(store, actual, evidence)
    case = case_for(profile)
    if case and control["run_id"] != evidence["run_id"]:
        raise ValueError("different benchmark runs")
    audited = (source_audit(f0, f, patch, f) and source_audit(f0, f0, p0, f0)
               and all(x["source_review"] == "pass" for x in (control, evidence)))
    card = BenchmarkSuite().score(profile.id + ".joint", a, b, profile, f.workload.step_tokens,
                                  audited, gold=gold, actual=probes, pairs=zip(groups0, groups),
                                  elapsed_s=evidence["elapsed_s"])
    if case:
        card = replace(card, task_id=profile.data_bucket)
    if case and card.verdict == "pass" and receipt.numeric_ok:
        # A local hardware comparison, never a submission. T03's two cases
        # each contribute half the task weight. T06 uses only steady state.
        speedup = card.speedup
        if case.code != "T06":
            wall_ratio = median(x / y for x, y in zip(control["wall_ns"], evidence["wall_ns"]))
            speedup = speedup ** 0.8 * wall_ratio ** 0.2
        card = replace(card, speedup=speedup)
    if not receipt.numeric_ok:
        card = replace(card, verdict="reject", speedup=None)
    if not receipt.numeric_ok or card.verdict != "pass":
        b = replace(b, metrics=None, verdict="reject" if not receipt.numeric_ok else card.verdict)
    root = ("hardware", receipt.context_id, "ledger")
    path = store.path(*root)
    ledger = loads(path.read_bytes()) if path.exists() else []
    ids = {x.receipt_id for x in (actual, base)}
    observations = {x.evidence_digest for x in (actual, base)}
    for item in ledger:
        if ids.intersection(item["ids"]) or observations.intersection(item["observations"]):
            raise ValueError("duplicate hardware observation")
    pending_lut = None
    if (b.level == "V2" and b.verdict == "pass"
            and any("op_measurements" in arm for arm in (control, evidence))):
        from .virtual_runtime.integration import prepare_calibration
        pending_lut = prepare_calibration(store, profile.arch, (control, evidence))
    measured = (replace(ep0, trial_id=a.trial_id, result=a, baseline_id=None, reward=0.),
                replace(ep, trial_id=b.trial_id, result=b, baseline_id=a.trial_id,
                        reward=card.speedup - 1 if b.verdict == "pass" else 0.))
    ledger.append({"ids": sorted(ids), "observations": sorted(observations),
                   "episodes": [store.put(x) for x in measured],
                   "receipts": [store.put(x) for x in (base, actual)],
                   "predictions": [store.put(x.result) for x in (ep0, ep)],
                   "score": store.put(card)})
    store.write(root, canonical(ledger))
    if pending_lut:
        lut, path = pending_lut
        lut.save(path)
    return b, ledger
