"""Keep V1 predictions immutable. Attach V1.5 observations by snapshot and trial."""

from __future__ import annotations

from dataclasses import replace

from ..contracts import canonical, digest, loads
from ..storage import safe_payload


def lut_path(store, arch):
    return store.path("hardware", "v15", arch + ".json")


def make_verifier(store, arch):
    from .op_lut import HardwareOpLUT, resolve_arch_name
    from .v15_verifier import V15VirtualRuntimeVerifier

    path = lut_path(store, arch) if store else None
    lut = HardwareOpLUT.load(path) if path and path.exists() else None
    if lut is not None and lut.arch != resolve_arch_name(arch):
        raise ValueError("calibration architecture mismatch")
    return V15VirtualRuntimeVerifier(lut=lut)


def _summary(result):
    p = result["profile"]
    b = p["bottlenecks"]
    return {
        "level": "V1.5",
        "verified_npu": False,
        "passed": result["passed"],
        "tiny_passed": result["tiny"]["passed"] if result["tiny"] else None,
        "step_time_ms": p["step_time_ms"],
        "op_count": p["op_count"],
        "comm_count": p["comm_count"],
        "fusion_hit_rate": p["fusion_hit_rate"],
        "fused_hits": p["fused_hits"],
        "comm_overlap_ratio": p["comm_overlap_ratio"],
        "exposed_comm_ratio": p["exposed_comm_ms"] / p["step_time_ms"] if p["step_time_ms"] else 0.0,
        "exposed_comm_ms": p["exposed_comm_ms"],
        "memory": p["memory"],
        "implicit_syncs": b["implicit_syncs"],
        "silent_fallbacks": b["silent_fallbacks"],
        "hot_ops": b["hot_ops"],
        "hints": result["hints"],
    }


def save_profile(store, result, *, snapshot="standalone", trial="latest", fid=None, task=None):
    envelope = dict(snapshot_id=snapshot, trial_id=trial, fsir_id=fid, task=task, result=result)
    key = store.put(envelope)
    store.write(("virtual", "v15", snapshot, trial), canonical(key))


def read_profile(store, snapshot="standalone", trial="latest", fid=None):
    """Read only a digest-checked record. A damaged optional card cannot hide a V1 snapshot."""
    try:
        path = store.path("virtual", "v15", snapshot, trial)
        record = store.get(loads(path.read_bytes()), dict)
        if (record["snapshot_id"], record["trial_id"], record["fsir_id"]) != (snapshot, trial, fid):
            return None
        result = record["result"]
        if result["level"] != "V1.5" or result["verified_npu"] is not False:
            return None
        return safe_payload(dict(_summary(result), trial_id=trial, fsir_id=fid, task=record["task"]))
    except (OSError, EOFError, ValueError, LookupError, TypeError, ArithmeticError):
        return None


class SearchGate:
    """Rank unique V1 passes. Reuse each FSIR observation only within this search."""

    def __init__(self, store, ctx, top_k):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("invalid V1.5 top-k")
        self.store = store
        self.verifier = make_verifier(store, ctx.topology.arch)
        self.top_k = top_k
        self.results = {}
        self.priorities = ()
        self.winner = None

    def evaluate(self, episodes, resolve, ctx):
        from ..structural_lowering import structural_patches

        ranked = sorted(
            (
                ep
                for ep in episodes
                if ep.result.level == "V1" and ep.result.verdict == "pass" and ep.result.metrics
            ),
            key=lambda ep: (
                ep.result.metrics.step_ns,
                ep.result.metrics.peak_hbm_bytes,
                ep.result.fsir_id,
                ep.trial_id,
            ),
        )
        seen = set()
        incumbent, self.winner = self.winner, None
        hints = []
        for ep in ranked:
            fid = ep.result.fsir_id
            if fid in seen:
                continue
            seen.add(fid)
            if fid not in self.results:
                f = resolve(fid)
                trial_ctx = replace(ctx, trial_id=ep.trial_id)
                patch = structural_patches(f, trial_ctx)
                self.results[fid] = self.verifier.verify(f, patch, ctx=trial_ctx, steps=2, tiny=True)
            result = self.results[fid]
            hints.extend(result.hints.priorities)
            if self.winner is None and result.passed and result.tiny and result.tiny.passed:
                self.winner = ep
            if len(seen) >= self.top_k:
                break
        self.priorities = tuple(dict.fromkeys(hints))
        self.winner = self.winner or incumbent
        if self.winner is None:
            raise ValueError("no top V1 candidate passed V1.5")

    def publish(self, manifest):
        snapshot = digest(manifest)
        for trial, fid in manifest.fsirs.items():
            if fid in self.results and trial in manifest.traces:
                save_profile(self.store, self.results[fid], snapshot=snapshot, trial=trial, fid=fid)


def prepare_calibration(store, arch, evidence_pair):
    """Only called after the paired V2 score and provenance checks. Never infer ops from steps."""
    from .op_lut import HardwareOpLUT, resolve_arch_name

    target = {"910B2": "Ascend910B2", "950DT": "Ascend950DT_9582"}[arch]
    path = lut_path(store, arch)
    lut = HardwareOpLUT.load(path) if path.exists() else HardwareOpLUT(target)
    if lut.arch != target:
        raise ValueError("calibration architecture mismatch")
    observations = []
    for evidence in evidence_pair:
        if "op_measurements" in evidence:
            rows = evidence["op_measurements"]
            if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
                raise ValueError("expected nonempty V2 operator observations")
            for row in rows:
                if row.get("level", "V2") != "V2" or resolve_arch_name(row.get("arch", target)) != target:
                    raise ValueError("measurements disagree with V2 receipt")
            observations.extend(rows)
    lut.calibrate_from_real_measurements(observations)
    return lut, path
