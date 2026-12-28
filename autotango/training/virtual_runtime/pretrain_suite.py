"""Execute the three pretraining adapters or audit their saved V1.5 evidence."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys
from unittest.mock import patch

from .rsi_upgrades import (WorkloadContract, project_full_depth, verify_four_gate_doc_isolation,
                           verify_workload_lock)

TASKS = ("T01", "T02", "T03", "T04", "T05", "T06")
FROZEN = Path(__file__).resolve().parents[3] / "agents/v44_pretrain_t01_t06/results"
TIED = (("model.embed_tokens.weight", "lm_head.weight"),)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _close(x, y):
    return math.isfinite(x) and x > 0 and math.isclose(x, y, rel_tol=1e-6)


def _eligible(memory):
    return memory["oom"] is False and 0 < memory["peak_allocated_bytes"] <= memory["peak_reserved_bytes"] <= 64 << 30


def _numerical(gate):
    pos, neg = gate["positive"], gate.get("negative", gate.get("negative_corruption_control"))
    keys = ("loss_diff", "grad_diff", "update_diff") if "grad_diff" in pos else (
        "loss_diff", "grad_max_diff", "param_max_diff", "cross_rank_param_diff")
    return (pos["passed"] is True and neg["passed"] is False and
            all(0 <= pos[k] <= pos["tolerance"] <= 1e-10 for k in keys)
            and any(math.isfinite(neg[k]) and neg[k] > neg["tolerance"] for k in keys))


def _fixed(data):
    from .upstream_mindspeed_llm import _packed_cu_seqlens
    task, w = data["task"], data["workload"]
    tp = task == "T02"
    cases = {"many_boundary": 16, "mixed_boundary": 4} if task == "T03" else {"causal": 1}
    _require(set(data["cases"]) == cases.keys() and w["world_size"] == 2 and w["seq"] == 2048
             and w["depth"] == 36 and w["reset_attention_mask"] == (task == "T03"), "fixed workload")
    scores, memory = [], []
    for case, segments in cases.items():
        row = data["cases"][case]
        full, gates = row["full_depth"], row["gates"]
        ends = tuple(_packed_cu_seqlens(2048, segments))
        expected = WorkloadContract(4022468096, 2205810176 if tp else 4022468096, TIED,
                                    1 if tp else 2, 2 if tp else 1, 1, 1, 16, 1, 16 if tp else 8,
                                    ends, 2048 - segments)
        _require(_numerical(gates), "numerical controls")
        if task == "T03":
            for layout in ("TND", "BNSD"):
                g, bad = gates[layout], gates[layout + "_broken"]
                _require(g["passed"] and not bad["passed"] and tuple(g["cu_seqlens"]) == ends
                         and g["ignored"] == [e - 1 for e in ends]
                         and all(g[k] == 0 and bad[k] > 0 for k in
                                 ("doc_output_diff", "doc_grad_diff", "cross_grad")), "document probe")
        _require(w["projected_updates"] == (20 if task == "T03" else 30), "update count")
        for plan, record in full.items():
            capture = record["capture"]
            groups = capture["hccl"]["groups"]
            cu = capture["cu_seqlens"]
            observed = WorkloadContract(capture["param_count"], capture["rank_params"],
                                        TIED if capture["tied"] else (), w["dp"], w["tp"],
                                        len(groups["pp"]), len(groups["ep"]), w["gbs"], w["mbs"],
                                        w["accum"], cu, capture.get("valid_labels", capture["seq_len"] - len(cu)))
            _require(verify_workload_lock(expected, observed) and capture["layers"] == 36
                     and capture["seq_len"] == 2048 and capture["plan"]["case"] == case
                     and capture["plan"]["task"] == task and len(groups["dp"]) == w["dp"]
                     and len(groups["tp"]) == w["tp"], "fixed plan changed")
            _require(len(record["micro_ms"]) == expected.accum
                     and _close(record["update_ms"], sum(record["micro_ms"])), "update window")
            if _eligible(record["memory"]):
                steady = 32768000 / record["update_ms"]
                e2e = 32768000 / (record["update_ms"] + record["setup_ms"] / w["projected_updates"])
                _require(_close(record["score_proxy"], steady**0.8 * e2e**0.2), "fixed score")
            else:
                _require(record["score_proxy"] is None and plan not in ("winner", "baseline", "strong"),
                         "ineligible comparator")
        scores.append([full["winner"]["score_proxy"] / full[key]["score_proxy"]
                       for key in ("baseline", "strong")])
        memory.append(full["winner"]["memory"])
    base, strong = map(geometric_mean, zip(*scores))
    _require(_close(base, data["speedup_vs_sync"]) and _close(strong, data["speedup_vs_strong"]),
             "fixed speedup")
    return base, strong, memory, "strong"


def _joint_or_adapt(data):
    joint = data["task"] == "T04"
    depth, count, seq, gbs = (36, 8190735360, 2048, 16) if joint else (16, 1170340608, 4096, 4)
    prefix = f"full_depth_{depth}L_"
    win, base = data[prefix + "winner"], data[prefix + "baseline"]
    _require(data["passed"] and _numerical(data["numerical_gate"]), "numerical controls")
    if joint:
        from .pretrain_t04_t05 import T04_TOPOLOGIES
        spec = T04_TOPOLOGIES[data["winner_topology"]]
        _require(win["topology"] == win["info"]["topology"] == spec.name
                 and all(win["info"][k] == getattr(spec, k) for k in ("tp", "pp", "dp", "mbs", "grad_accum")),
                 "joint topology changed")
    else:
        gate = data["hf_mcore_weight_conversion"]
        _require(gate["passed"] and gate["keys_exact_match"] and gate["param_count"] == count
                 and gate["naive_tp2_channel_scramble_diff"] > 0 and all(gate[k] == 0 for k in
                 ("tp1_roundtrip_max_abs_diff", "tp2_roundtrip_max_abs_diff", "fp64_forward_max_abs_diff"))
                 and data["numerical_gate"]["positive"]["packed_conv_boundary_verified"], "conversion")
    info = win["info"]
    _require(info["seq_len"] == seq and info["gbs"] == gbs and info["layers"] == depth
             and info["dp"] * info["tp"] * info["pp"] == info["world_size"] == (4 if joint else 1)
             and info["dp"] * info["mbs"] * info["grad_accum"] == gbs
             and info["tied_embeddings"] == (not joint) and info["param_count"] == count
             and info["patches"] == win["patches"] == data["winner_patches"], "deployment workload")
    def eligible(r):
        return (r["passed"] and r["layers"] == depth and r.get("global_param_count", r.get("param_count")) == count
                and _eligible(r["profile"]["memory"]) and r["throughput"]["tokens_per_update"] == seq * gbs)
    _require(eligible(win) and eligible(base), "deployment capacity")
    # No designated strong field. Use the fastest other admitted full-depth trial.
    rivals = [r for r in data[prefix + "frontier_attempts"] if r["trial_id"] != win["trial_id"] and eligible(r)]
    ms = win["profile"]["step_time_ms"]
    ratio = base["profile"]["step_time_ms"] / ms
    _require(_close(ratio, data[prefix + "speedup"]), "deployment speedup")
    other = min(rivals, key=lambda r: r["profile"]["step_time_ms"], default=None)
    return (ratio, other["profile"]["step_time_ms"] / ms if other else None,
            [win["profile"]["memory"]], other["trial_id"] if other else None)


def _openbuild(data, resume):
    full = data["full_depth_36l"]
    _require(data["passed"] and full["verified"] and data["world_size"] == 2
             and _numerical(data["numerical_gate_cpu_fp64"]), "openbuild verification")
    gate = data["fresh_step_31_gate"]
    _require(gate["passed"] and gate["missing_opt_state_rejected"] and gate["missing_fp32_master_rejected"]
             and resume["passed"] and resume["fresh_step_31"], "resume")
    scores = {}
    for arm in ("naive_baseline", "strong_baseline", "winner"):
        profiles = full[arm]["profiles"]
        for name, seq, gbs in (("long_seq", 2048, 16), ("update_heavy", 512, 64)):
            p = profiles[name]
            _require(p["accepted"] and _eligible(p) and p["param_count"] == 4022468096
                     and p["layers"] == 36 and p["seq_len"] == seq and p["gbs"] == gbs
                     and 2 * p["mbs"] * p["accum"] == gbs and _close(
                         p["steady_tok_per_s"], 1000 * seq * gbs / p["step_time_ms"]), "openbuild workload")
        scores[arm] = geometric_mean(profiles[k]["steady_tok_per_s"] for k in ("long_seq", "update_heavy"))
    for name in ("long_seq", "update_heavy"):
        p = resume["profiles"][name]
        _require(p["passed"] and p["fresh_step_31"] and p["resume_step"] == 31 and p["scored_steps"] == 30
                 and gate[name + "_loss_diff"] == gate[name + "_param_diff"] == 0
                 and p["resume_loss_diff"] == p["resume_param_diff"] == p["resume_master_diff"] == 0, "step 31")
    for key in ("missing_optimizer_state", "missing_fp32_master_shards"):
        bad = resume["negative_controls"][key]
        _require(bad["defect_rejected"] and not bad["passed"] and bad["resume_param_diff"] > 0, "resume controls")
    # The adapter captures a second winner run while exporting the traces.
    # Check each run against its own measurements, never mix timing windows.
    _require(full["winner"]["recipe_id"] == data["winner_recipe_id"]
             and full["winner"]["recipe"] == data["winner_recipe"], "winner identity")
    for key, arm in (("naive", "naive_baseline"), ("strong", "strong_baseline")):
        _require(_close(scores["winner"] / scores[arm],
                        full["winner"]["speedup_vs_" + key]["geomean"]), "search speedup")
    for arm in scores:
        metrics = data["metrics"][arm]
        rates = []
        for name in ("long_seq", "update_heavy"):
            rate = metrics[name + "_tok_per_s"]
            _require(_close(rate, 32768000 / metrics[name + "_step_ms"])
                     and 0 < metrics[name + "_peak_gib"] <= 64, "export profile")
            rates.append(rate)
        scores[arm] = geometric_mean(rates)
        _require(_close(scores[arm], metrics["geomean_tok_per_s"]), "export throughput")
    base, strong = (scores["winner"] / scores[k] for k in ("naive_baseline", "strong_baseline"))
    _require(_close(base, data["metrics"]["speedup_vs_naive"]["geomean"]) and
             _close(strong, data["metrics"]["speedup_vs_strong"]["geomean"]), "openbuild speedup")
    return base, strong, list(full["winner"]["profiles"].values()), "strong_baseline"


def audit_task(root, task):
    path = Path(root) / task
    data = json.loads((path / "summary.json").read_text())
    if data.get("status") == "skipped":
        raise LookupError("adapter unavailable")
    _require(data["task"] == task and data["level"] == "V1.5" and data["V2"] == 0
             and data["verified_npu"] is False, "evidence identity")
    if task in TASKS[:3]:
        result = _fixed(data)
    elif task in TASKS[3:5]:
        result = _joint_or_adapt(data)
    else:
        result = _openbuild(data, json.loads((path / "fresh_step_31.json").read_text()))
    base, strong, memory, comparator = result
    return dict(passed=True, speedup=base, strong_speedup=strong, strong_reference=comparator,
                peak_gib=max(m["peak_allocated_bytes"] for m in memory) / 2**30,
                reserved_gib=max(m["peak_reserved_bytes"] for m in memory) / 2**30)


def _packed_gate():
    """Exercise the upstream metadata builder on real CPU data for both regimes."""
    import torch
    from . import upstream_mindspeed_llm as ms
    reports = {}
    tokens = torch.arange(2048).view(1, -1)
    for segments in (4, 16):
        ends = ms._packed_cu_seqlens(2048, segments)
        labels = ms._build_aligned_causal_labels(torch, tokens, ends)
        pos, masks, _ = ms._build_packed_metadata(torch, 1, 2048, ends, dtype=torch.float64,
                                                  device="cpu", use_varlen=False, use_bool_4d=True)
        allow = masks["full_attention"][0, 0]
        gate = verify_four_gate_doc_isolation(tokens, labels, pos, allow, ends)
        _require(gate["passed"], "document isolation")
        reports[str(segments)] = gate
    return reports


def _probe_capacity(task):
    from . import pretrain_t04_t05 as track
    from .virtual_profiler import VirtualAscendProfiler
    from .op_lut import HardwareOpLUT
    profiler = VirtualAscendProfiler(lut=HardwareOpLUT("910B2"), capacity_bytes=64 << 30)
    probes = []
    for layers in (2, 4):
        if task == "T04":
            tape, _ = track.run_t04_step("dp4_zero2_mbs4", ("rmsnorm", "rope", "swiglu", "attention",
                                                           "overlap"), layers=layers)
        else:
            tape, _ = track.run_t05_step(("mcore_pack", "mbs4"), layers=layers)
        profile = profiler.profile(tape)
        probes.append(dict(layers=layers, step_ms=profile.step_time_ms,
                           peak_gib=profile.memory.peak_allocated_bytes / 2**30,
                           reserved_gib=profile.memory.peak_reserved_bytes / 2**30))
    prediction = project_full_depth(*probes, full_depth=36 if task == "T04" else 16)
    from ..contracts import Query
    hgr, _, ctx = track._build_hgr_context(task, "v44-capacity")
    ctx = replace(ctx, profile=replace(ctx.profile, arch="Ascend910B2", hardware_id="910b2",
                                       stack_rev="", model_digest="qwen3_8b" if task == "T04" else "lfm25"))
    query = Query("mindspeed", ctx.profile.id, None, ("activation", "memory"),
                  (task, *prediction["signals"]), (), 6)
    hits = hgr.retrieve(query, ctx).hits
    return dict(probes=probes, prediction=prediction, hgr_atoms=[h.atom_id for h in hits])


def _run(root, task):
    target = root / task
    target.mkdir(parents=True, exist_ok=False)
    (target / "provenance.json").write_text(json.dumps(dict(
        ruler="v4.4-upgraded", level="V1.5", V2=0, verified_npu=False,
        note="New adapter run. Legacy frozen-ruler descriptions in adapter output do not apply.")))
    if task in TASKS[:3]:
        from . import pretrain_t01_t03 as track
        if not track.ms.available():
            raise LookupError("MindSpeed-LLM unavailable")
        if task == "T03":
            (target / "doc_gate.json").write_text(json.dumps(_packed_gate(), indent=2))
        # The original adapter writes OUT/results/task. Scope that legacy
        # directory to a fresh campaign, leaving all frozen artifacts intact.
        with patch.object(track, "OUT", root.parent), redirect_stdout(sys.stderr):
            track.main([task])
    elif task in TASKS[3:5]:
        from . import pretrain_t04_t05 as track
        if not (track.t04_available() if task == "T04" else track.t05_available()):
            raise LookupError("adapter unavailable")
        risk = _probe_capacity(task)
        (target / "capacity.json").write_text(json.dumps(risk, indent=2))
        runner = track.run_t04_joint_rsi if task == "T04" else track.run_t05_adapt_rsi
        runner(target)
        return risk
    else:
        from .pretrain_t06_openbuild import run_t06_rsi_campaign
        run_t06_rsi_campaign(target)


def run_pretrain_rsi(tasks=TASKS, *, results=FROZEN, out_dir=None):
    """Audit without upstream, or explicitly run new V1.5 searches under out_dir/results."""
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError("expected unique pre-training tasks")
    root = Path(results) if out_dir is None else Path(out_dir).resolve() / "results"
    if out_dir is not None and (root.is_symlink() or FROZEN.resolve() in (root, *root.parents)
                                or any((root / t).exists() for t in tasks)):
        raise ValueError("expected fresh output directories")
    cards = {}
    for task in tasks:
        risk = _run(root, task) if out_dir is not None else None
        if out_dir is not None:
            # Legacy adapters label their standalone runs as frozen. Annotate
            # only the new campaign, never rewrite the original evidence.
            summary = root / task / "summary.json"
            raw = json.loads(summary.read_text())
            raw["ruler"] = "v4.4-upgraded"
            for record in [raw] + [r["capture"] for c in raw.get("cases", {}).values()
                                   for r in c["full_depth"].values()]:
                for key in ("measurement", "evidence_note"):
                    if key in record:
                        record[key] = "V1.5 upgraded-ruler virtual replay (V2 = 0)"
            summary.write_text(json.dumps(raw, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        cards[task] = audit_task(root, task)
        if risk:
            cards[task]["capacity"] = risk
    return dict(level="V1.5", V2=0, verified_npu=False, mode="audit" if out_dir is None else "run",
                tasks=cards, geomean=geometric_mean(c["speedup"] for c in cards.values()),
                strong_geomean=(geometric_mean(c["strong_speedup"] for c in cards.values())
                                if all(c["strong_speedup"] for c in cards.values()) else None))
