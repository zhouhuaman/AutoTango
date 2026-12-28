"""Reusable v4.4 pre-training gates. Importing this module does not load torch."""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple


def _ends(values):
    ends = tuple(values)
    if not ends or any(type(b) is not int or b <= a for a, b in zip((0,) + ends, ends)):
        raise ValueError("expected strictly increasing exclusive document ends")
    return ends


@dataclass(frozen=True)
class WorkloadContract:
    """Per-sequence endpoints and supervised count. Freeze one contract per allowed plan."""
    logical_params: int
    rank_params: int
    tied_aliases: Tuple[Tuple[str, str], ...]
    dp: int
    tp: int
    pp: int
    ep: int
    gbs: int
    mbs: int
    accum: int
    cu_seqlens: Tuple[int, ...]
    valid_labels: int

    def __post_init__(self):
        ends = _ends(self.cu_seqlens)
        aliases = tuple(tuple(pair) for pair in self.tied_aliases)
        if any(len(pair) != 2 or pair[0] == pair[1] or
               any(not isinstance(k, str) or not k for k in pair) for pair in aliases):
            raise ValueError("expected named tied parameter pairs")
        object.__setattr__(self, "tied_aliases", tuple(sorted(tuple(sorted(p)) for p in aliases)))
        object.__setattr__(self, "cu_seqlens", ends)
        sizes = (self.logical_params, self.rank_params, self.dp, self.tp, self.pp,
                 self.ep, self.gbs, self.mbs, self.accum, self.valid_labels)
        if any(type(n) is not int or n <= 0 for n in sizes) or self.valid_labels > ends[-1]:
            raise ValueError("invalid workload dimensions")
        if self.dp * self.mbs * self.accum != self.gbs:
            raise ValueError("GBS must equal DP times MBS times accumulation")


def verify_workload_lock(expected: WorkloadContract, observed: WorkloadContract) -> bool:
    return isinstance(expected, WorkloadContract) and expected == observed


def project_full_depth(probe2, probe4, full_depth=36, *, capacity_gib=64, warning_fraction=0.92):
    """Fit allocated GiB, optional reserved GiB and update ms to b + kL.

    Reserved GiB cannot fall below allocated GiB. The same plan must be probed twice. A pressure hint is advisory, never a
    replacement for replay at deployment depth, especially with hybrid layers.
    """
    def positive(x):
        return type(x) in (float, int) and math.isfinite(x) and x > 0

    if (type(full_depth) is not int or full_depth < 4 or not positive(capacity_gib)
            or not positive(warning_fraction) or warning_fraction > 1):
        raise ValueError("invalid depth or capacity")
    fields = ["peak_gib", "step_ms"]
    if "reserved_gib" in probe2 or "reserved_gib" in probe4:
        fields.append("reserved_gib")
    if probe2.get("plan") != probe4.get("plan"):
        raise ValueError("incompatible probes")
    for p, depth in ((probe2, 2), (probe4, 4)):
        if (p.get("layers", depth) != depth or not all(positive(p.get(k)) for k in fields)
                or p.get("reserved_gib", p["peak_gib"]) < p["peak_gib"]):
            raise ValueError("invalid depth probe")
    slopes = {k: (probe4[k] - probe2[k]) / 2 for k in fields}
    fixed = {k: probe2[k] - 2 * slopes[k] for k in fields}
    predicted = {k: fixed[k] + full_depth * slopes[k] for k in fields}
    if not all(positive(v) for v in predicted.values()):
        raise ValueError("nonphysical projection")
    peak = max(predicted["peak_gib"], predicted.get("reserved_gib", 0))
    if "reserved_gib" in predicted:
        predicted["reserved_gib"] = peak
    return dict(predicted, layers=full_depth, boundary=fixed, per_layer=slopes,
                oom=peak > capacity_gib,
                signals=("hbm_oom_projected",) if peak > capacity_gib * warning_fraction else ())


def verify_four_gate_doc_isolation(tokens, labels, position_ids, allow, cu_seqlens):
    """Check an actual packed sample, with True meaning visible (query, key).

    Compare every edge, including interior boundaries. Independent controls
    remove required history, reveal a future token, join documents, or shift
    supervision. Numerical model perturbations remain a complementary gate.
    """
    import torch
    ends = _ends(cu_seqlens)
    n = ends[-1]
    if (len(ends) < 2 or allow.dtype != torch.bool or tuple(allow.shape) != (n, n)
            or any(t.numel() != n for t in (tokens, labels, position_ids))):
        raise ValueError("expected one packed sample and its boolean visibility matrix")
    idx = torch.arange(n, device=allow.device)
    starts = torch.empty_like(idx)
    for a, b in zip((0,) + ends, ends):
        starts[a:b] = a
    same = starts[:, None] == starts[None, :]
    causal = idx[:, None] >= idx[None, :]
    expected = tokens.reshape(-1).roll(-1)
    expected[[b - 1 for b in ends]] = -100
    checks = dict(
        no_leakage=bool(allow[same & causal].all()) and torch.equal(position_ids.reshape(-1), idx - starts),
        future_isolated=not bool(allow[same & ~causal].any()),
        documents_isolated=not bool(allow[~same].any()),
        labels_aligned=torch.equal(labels.reshape(-1), expected),
    )
    return dict(checks, passed=all(checks.values()))


def _equal_state(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(_equal_state(v, right[k]) for k, v in left.items()))
    if isinstance(left, (tuple, list)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(_equal_state(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def verify_weight_conversion_gate(hf, mcore, to_mcore, to_hf):
    """Check both directions against independent, nonempty named states or TP shards."""
    import torch
    for state in (hf, mcore):
        shards = state if isinstance(state, (tuple, list)) else [state]
        if not shards or any(not isinstance(s, dict) or not s or
                             not all(isinstance(t, torch.Tensor) and t.numel() for t in s.values())
                             for s in shards):
            raise ValueError("empty or invalid weight state")
    converted = to_mcore(deepcopy(hf))
    restored = to_hf(deepcopy(mcore))
    forward = _equal_state(mcore, converted)
    reverse = _equal_state(hf, restored)
    hf_exact = forward and _equal_state(hf, to_hf(converted))
    mcore_exact = reverse and _equal_state(mcore, to_mcore(restored))
    return dict(hf_roundtrip=hf_exact, mcore_roundtrip=mcore_exact, passed=hf_exact and mcore_exact)


def verify_checkpoint_resume_gate(factory, *, seed=17):
    """Run a trainer factory(seed) with run_one_step/state_dict/load_state_dict.

    State contains step, parameters, optimizer_states and fp32_master_shards,
    plus any trainer-specific state such as the data cursor. Require exact
    equality after a disk round trip and a newly initialized step 31.
    """
    import torch
    required = ("parameters", "optimizer_states", "fp32_master_shards")

    def complete(state, step):
        return (state.get("step") == step and all(
            k in state and state[k] is not None and
            (state[k].numel() > 0 if torch.is_tensor(state[k]) else bool(state[k]))
            for k in required))

    with torch.random.fork_rng(devices=[]), TemporaryDirectory() as tmp:
        torch.manual_seed(seed)
        trainer = factory(seed)
        for _ in range(30):
            trainer.run_one_step()
        path = Path(tmp) / "resume.pt"
        torch.save(trainer.state_dict(), path)
        reference_loss = float(trainer.run_one_step())
        reference = trainer.state_dict()

        def resume(omit=None):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if omit:
                state.pop(omit, None)
            if not complete(state, 30):
                return False
            torch.manual_seed(seed + 999)
            fresh = factory(seed + 999)
            if fresh is trainer:
                return False
            fresh.load_state_dict(state)
            loss = float(fresh.run_one_step())
            return (math.isfinite(loss) and loss == reference_loss and complete(reference, 31)
                    and _equal_state(reference, fresh.state_dict()))

        exact = resume()
        opt = not resume("optimizer_states")
        master = not resume("fp32_master_shards")
        return dict(fresh_step_31=exact, missing_opt_state_rejected=opt,
                    missing_fp32_master_rejected=master, passed=exact and opt and master)
