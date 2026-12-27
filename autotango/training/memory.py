"""Short-term taboo memory, virtual/measured long-term memory, and RSI knowledge consolidation."""
from __future__ import annotations

import re
import statistics
from collections import deque
from dataclasses import fields, replace
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango import sanitize_text
from .archive import dominates
from .contracts import (
    LAYERS,
    Atom,
    Edge,
    Edit,
    Episode,
    FSIR,
    Issue,
    Layer,
    Lesson,
    MemorySummary,
    Options,
    Posterior,
    Query,
    Receipt,
    SourceRef,
    Value,
    digest,
    encode,
    fsir_id,
)
from .ports import RunContext
from .storage import TrainingStore

_ID_CLEAN = re.compile(r"[^a-zA-Z0-9_.-]+")

_PARALLEL_OPTION_FIELDS: Tuple[str, ...] = (
    "ulysses",
    "expert_shard",
    "expert_replicate",
    "sequence_parallel",
    "tp_extend_ep",
    "disable_expert_replication",
)
_GRAPH_OPTION_FIELDS: Tuple[str, ...] = (
    "moe_overlap",
    "enable_passes",
    "precompiled",
    "alloc_on_compute",
    "anticipatory",
    "max_rollbacks",
    "dw_detach",
    "virtual_optimizer",
)
_COMM_OPTION_FIELDS: Tuple[str, ...] = (
    "moe_mc2",
    "tp_mc2",
    "grouped_gemm",
    "async_permute",
    "hccl_adaptive",
    "dispatch_quant",
    "routing_bucket",
)
_KIR_OPTION_FIELDS: Tuple[str, ...] = ("quant_recipe",)


def _safe_id(raw: str, fallback: str = "unknown") -> str:
    cleaned = _ID_CLEAN.sub("_", str(raw).strip()).strip(".")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:128]


def _safe_prose(text: str, fallback: str = "recorded training constraint witness") -> str:
    cleaned = sanitize_text(str(text).replace("@", " at ").replace("..", ".")).strip()
    return cleaned[:240] if len(cleaned) >= 6 else fallback


def _validate_episode_identity(episode: Episode) -> None:
    res = episode.result
    if (
        episode.trial_id != res.trial_id
        or episode.run_id != res.run_id
        or episode.genome.fsir_id != res.fsir_id
        or episode.genome.genome_id != res.genome_id
    ):
        raise ValueError("inconsistent episode and result identity")


def _edit_layer(edit: Edit) -> Layer:
    prefix = edit.field.split(".", 1)[0]
    if prefix in LAYERS:
        return prefix  # type: ignore[return-value]
    if prefix == "options":
        opt_name = edit.field.split(".", 1)[1] if "." in edit.field else ""
        if opt_name in _PARALLEL_OPTION_FIELDS:
            return "parallel"
        if opt_name in _GRAPH_OPTION_FIELDS:
            return "graph"
        if opt_name in _KIR_OPTION_FIELDS:
            return "kir"
        return "comm"
    return "graph"


def _edit_key(edit: Edit) -> Tuple[str, Any, Any]:
    return (edit.field, edit.before, edit.after)


class TrainingSTM:
    """Rolling 64-episode Short-Term Memory with per-run (fsir_id, context_id, rule) taboos."""

    def __init__(self, capacity: int = 64, store: Optional[TrainingStore] = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.store = store
        self._window: Deque[Episode] = deque(maxlen=self.capacity)
        self._trial_digests: Dict[Tuple[str, str], str] = {}
        self._active_run_id: Optional[str] = None
        # Keyed by run_id -> set of (fsir_id, context_id, rule)
        self._run_taboos: Dict[str, Set[Tuple[str, str, str]]] = {}
        self._run_dead_end_rules: Dict[str, Set[str]] = {}

    def record(self, episode: Episode) -> None:
        """Idempotently record an episode by trial_id; raise on conflicting payload reuse."""
        _validate_episode_identity(episode)
        ep_hash = digest(episode)
        # Enforce strict trial_id idempotency within active run and cross-check conflicts
        for (r_id, t_id), prev_hash in list(self._trial_digests.items()):
            if t_id == episode.trial_id and (r_id == episode.run_id or self._active_run_id == r_id):
                if prev_hash != ep_hash:
                    raise ValueError(f"conflicting episode payload for trial_id {episode.trial_id}")
                return

        self._trial_digests[(episode.run_id, episode.trial_id)] = ep_hash
        self._active_run_id = episode.run_id
        if self.store is not None:
            self.store.put(episode)
        self._window.append(episode)

        res = episode.result
        if res.verdict != "pass":
            taboos = self._run_taboos.setdefault(episode.run_id, set())
            dead_rules = self._run_dead_end_rules.setdefault(episode.run_id, set())
            taboos.add((res.fsir_id, res.context_id, "*"))
            if res.issues:
                for issue in res.issues:
                    taboos.add((res.fsir_id, res.context_id, issue.rule))
                    taboos.add((res.fsir_id, res.context_id, issue.code))
                    dead_rules.add(issue.rule)
            else:
                taboos.add((res.fsir_id, res.context_id, res.verdict))

    def is_taboo(self, fsir_id: str, context_id: str, rule: str) -> bool:
        if self._active_run_id is None:
            return False
        taboos = self._run_taboos.get(self._active_run_id, set())
        if rule in ("*", ""):
            return (fsir_id, context_id, "*") in taboos
        return (fsir_id, context_id, rule) in taboos

    def recent(self) -> Tuple[Episode, ...]:
        return tuple(self._window)

    def dead_ends(self, run_id: Optional[str] = None) -> Tuple[str, ...]:
        target_run = run_id if run_id is not None else self._active_run_id
        if target_run is None:
            return ()
        return tuple(sorted(self._run_dead_end_rules.get(target_run, set())))


class TrainingLTM:
    """Long-Term Memory strictly partitioning virtual (V0/V1) and measured (V2/V3) trajectories."""

    def __init__(self, store: Optional[TrainingStore] = None) -> None:
        self.store = store
        self._trial_digests: Dict[Tuple[str, str], str] = {}
        self._virtual: Dict[Tuple[str, str], Episode] = {}
        self._measured: Dict[Tuple[str, str], Episode] = {}
        self._fsirs: Dict[str, FSIR] = {}
        self._counterfactual_anti_patterns: Set[Tuple[str, str]] = set()

    def _resolve_fsir(self, fid: str) -> Optional[FSIR]:
        cached = self._fsirs.get(fid)
        if cached is not None:
            return cached
        if self.store is not None:
            try:
                loaded = self.store.get(fid, FSIR)
                self._fsirs[fid] = loaded
                return loaded
            except (ValueError, OSError, EOFError):
                return None
        return None

    def _sync_from_store(self) -> None:
        if self.store is None:
            return
        try:
            manifest = self.store.read()
        except (ValueError, OSError):
            return
        if manifest is None:
            return
        for trial_id, ep_key in manifest.episodes.items():
            try:
                ep = self.store.get(ep_key, Episode)
                fid = manifest.fsirs.get(trial_id)
                fsir_obj = self.store.get(fid, FSIR) if fid else None
                if (ep.run_id, ep.trial_id) not in self._trial_digests:
                    self.record(ep, fsir=fsir_obj)
            except (ValueError, OSError):
                continue

    def record(
        self,
        episode: Episode,
        fsir: Optional[FSIR] = None,
        counterfactual: bool = False,
    ) -> str:
        """Persist episode into virtual or measured LTM partition."""
        _validate_episode_identity(episode)
        key = (episode.run_id, episode.trial_id)
        ep_hash = digest(episode)
        if key in self._trial_digests:
            if self._trial_digests[key] != ep_hash:
                raise ValueError("conflicting episode in TrainingLTM")
            return ep_hash
        self._trial_digests[key] = ep_hash

        if fsir is not None:
            if fsir_id(fsir) != episode.result.fsir_id:
                raise ValueError("FSIR digest mismatch with episode")
            self._fsirs[episode.result.fsir_id] = fsir
            if self.store is not None:
                self.store.put(fsir)

        if self.store is not None:
            ep_hash = self.store.put(episode)

        if episode.result.level in ("V2", "V3") and episode.result.backend == "npu" and episode.result.receipt_id:
            self._measured[key] = episode
        else:
            self._virtual[key] = episode

        if episode.result.verdict != "pass" and counterfactual:
            self._counterfactual_anti_patterns.add(key)
        return ep_hash

    def virtual_episodes(self) -> Tuple[Episode, ...]:
        return tuple(self._virtual.values())

    def measured_episodes(self) -> Tuple[Episode, ...]:
        return tuple(self._measured.values())

    def recall(self, query: Query, ctx: RunContext) -> List[Episode]:
        """Recall ranked episodes matching query scope while isolating virtual from measured evidence."""
        self._sync_from_store()
        dead = set(query.dead_ends)
        terms = {t.lower() for t in query.terms} | {s.lower() for s in query.signals}

        # On NPU measured backend, prioritize measured partition; never let virtual impersonate measured
        candidates: List[Tuple[int, Episode]] = []
        for ep in self._measured.values():
            candidates.append((1, ep))
        if ctx.backend != "npu":
            for ep in self._virtual.values():
                candidates.append((0, ep))
        else:
            # Even on npu context, only include virtual if explicitly signaled, ranked strictly below measured
            if "include_virtual" in terms:
                for ep in self._virtual.values():
                    candidates.append((0, ep))

        scored: List[Tuple[Tuple[int, int, int, float, float, str], Episode]] = []
        for is_measured, ep in candidates:
            res = ep.result
            if res.fsir_id in dead or ep.genome.operator in dead:
                continue
            if any(a in dead for a in ep.atom_ids) or any(l in dead for l in ep.lesson_ids):
                continue
            if any(iss.rule in dead or iss.code in dead for iss in res.issues):
                continue

            if query.layer is not None:
                layer_hit = (query.layer in ep.genome.touched) or any(
                    iss.layer == query.layer for iss in res.issues
                )
                if not layer_hit:
                    continue

            fsir_obj = self._resolve_fsir(res.fsir_id)
            if fsir_obj is not None and fsir_obj.framework != query.framework:
                continue

            profile_match = 0
            token_bag: Set[str] = {
                ep.genome.operator.lower(),
                res.level.lower(),
                res.verdict.lower(),
            }
            token_bag.update(t.lower() for t in ep.genome.touched)
            token_bag.update(a.lower() for a in ep.atom_ids)
            token_bag.update(l.lower() for l in ep.lesson_ids)
            for iss in res.issues:
                token_bag.add(iss.code.lower())
                token_bag.add(iss.rule.lower())

            if fsir_obj is not None:
                if fsir_obj.profile == query.profile or fsir_obj.profile == ctx.profile.id:
                    profile_match = 1
                token_bag.update(
                    {
                        fsir_obj.framework.lower(),
                        fsir_obj.profile.lower(),
                        fsir_obj.sched.schedule.lower(),
                        fsir_obj.sched.recompute.lower(),
                        fsir_obj.graph.mode.lower(),
                        fsir_obj.graph.ep_overlap.lower(),
                        fsir_obj.comm.dispatcher.lower(),
                        fsir_obj.parallel.fsdp.lower(),
                    }
                )
                for op in fsir_obj.comm.ops:
                    token_bag.add(op.kind.lower())
                    token_bag.add(op.engine.lower())
                    token_bag.add(op.algorithm.lower())
            elif res.context_id == ctx.context_id:
                profile_match = 1

            term_hits = len(terms & token_bag) if terms else 1
            pass_rank = 1 if res.verdict == "pass" else (0 if (ep.run_id, ep.trial_id) in self._counterfactual_anti_patterns else -1)
            mfu_bonus = float(res.metrics.mfu) if res.metrics is not None else 0.0
            rank_key = (
                is_measured,
                pass_rank,
                profile_match * 10 + term_hits,
                float(ep.reward),
                mfu_bonus,
                ep.trial_id,
            )
            scored.append((rank_key, ep))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [ep for _, ep in scored[: max(1, int(query.top_k))]]


class TrainingKnowledgeConsolidator:
    """Derives minimal FSIR edit atoms, level-isolated posteriors, and LL-TRAIN failure lessons."""

    def __init__(
        self,
        store: Optional[TrainingStore] = None,
        fsirs: Optional[Mapping[str, FSIR]] = None,
        existing_atoms: Optional[Sequence[Atom]] = None,
    ) -> None:
        self.store = store
        self._fsirs: Dict[str, FSIR] = dict(fsirs) if fsirs else {}
        self._existing_atoms: Dict[str, Atom] = {a.atom_id: a for a in (existing_atoms or ())}
        self._last_atoms: List[Atom] = []
        self._last_posteriors: List[Posterior] = []
        self._last_lessons: List[Lesson] = []

    def register_fsir(self, fsir: FSIR) -> str:
        fid = fsir_id(fsir)
        self._fsirs[fid] = fsir
        if self.store is not None:
            self.store.put(fsir)
        return fid

    def _resolve_fsir(self, fid: str) -> Optional[FSIR]:
        cached = self._fsirs.get(fid)
        if cached is not None:
            return cached
        if self.store is not None:
            try:
                loaded = self.store.get(fid, FSIR)
                self._fsirs[fid] = loaded
                return loaded
            except (ValueError, OSError, EOFError):
                return None
        return None

    def _resolve_baseline_episode(
        self,
        baseline_id: Optional[str],
        by_trial: Mapping[str, Episode],
    ) -> Optional[Episode]:
        if not baseline_id:
            return None
        direct = by_trial.get(baseline_id)
        if direct is not None:
            return direct
        if self.store is not None:
            try:
                manifest = self.store.read()
                if manifest is not None and baseline_id in manifest.episodes:
                    return self.store.get(manifest.episodes[baseline_id], Episode)
            except (ValueError, OSError):
                return None
        return None

    @staticmethod
    def derive_minimal_edits(baseline: FSIR, candidate: FSIR) -> Tuple[Tuple[Layer, ...], Tuple[Edit, ...]]:
        """Compute canonical minimal Edit tuple between baseline and candidate FSIRs."""
        edits: List[Edit] = []

        # 1. SchedIR minimal edits (omit algebraically dependent accum if micro_tokens changed under same D)
        b_dp = baseline.parallel.dp_shard * baseline.parallel.dp_replicate
        c_dp = candidate.parallel.dp_shard * candidate.parallel.dp_replicate
        micro_changed = baseline.sched.micro_tokens != candidate.sched.micro_tokens
        for fname in ("schedule", "micro_tokens", "accum", "recompute", "optimizer", "dtype"):
            if fname == "accum" and micro_changed and b_dp == c_dp:
                expected_accum = candidate.workload.step_tokens // max(1, c_dp * candidate.sched.micro_tokens)
                if candidate.sched.accum == expected_accum:
                    continue
            b_val = getattr(baseline.sched, fname)
            c_val = getattr(candidate.sched, fname)
            if b_val != c_val:
                edits.append(Edit(f"sched.{fname}", b_val, c_val))
        if (
            baseline.sched.pipeline_stages != candidate.sched.pipeline_stages
            and baseline.parallel.pp == candidate.parallel.pp
        ):
            b_counts = tuple(len(s) for s in baseline.sched.pipeline_stages)
            c_counts = tuple(len(s) for s in candidate.sched.pipeline_stages)
            if b_counts != c_counts:
                edits.append(Edit("sched.stage_layers", b_counts, c_counts))

        # 2. ParallelIR minimal edits (omit dependent dp_replicate if dp_shard changed with constant D)
        dp_shard_changed = baseline.parallel.dp_shard != candidate.parallel.dp_shard
        for fname in ("dp_shard", "dp_replicate", "tp", "pp", "cp", "ep", "etp", "fsdp", "mesh"):
            if fname == "dp_replicate" and dp_shard_changed and b_dp == c_dp:
                continue
            b_val = getattr(baseline.parallel, fname)
            c_val = getattr(candidate.parallel, fname)
            if b_val != c_val:
                edits.append(Edit(f"parallel.{fname}", b_val, c_val))
        if baseline.parallel.rank_order != candidate.parallel.rank_order:
            edits.append(Edit("parallel.rank_order", baseline.parallel.rank_order, candidate.parallel.rank_order))

        # 3. GraphIR minimal edits
        for fname in ("mode", "backend", "passes", "ep_overlap", "cp_overlap"):
            b_val = getattr(baseline.graph, fname)
            c_val = getattr(candidate.graph, fname)
            if b_val != c_val:
                edits.append(Edit(f"graph.{fname}", b_val, c_val))
        b_streams = tuple(sorted({n.stream for n in baseline.graph.nodes}))
        c_streams = tuple(sorted({n.stream for n in candidate.graph.nodes}))
        if b_streams != c_streams and not any(e.field.startswith("graph.") for e in edits):
            edits.append(Edit("graph.streams", b_streams, c_streams))

        # 4. CommIR minimal edits (normalized by collective kind for cross-config pattern portability)
        if baseline.comm.dispatcher != candidate.comm.dispatcher:
            edits.append(Edit("comm.dispatcher", baseline.comm.dispatcher, candidate.comm.dispatcher))

        b_ops_by_kind: Dict[str, List[Any]] = {}
        for op in baseline.comm.ops:
            b_ops_by_kind.setdefault(op.kind, []).append(op)
        c_ops_by_kind: Dict[str, List[Any]] = {}
        for op in candidate.comm.ops:
            c_ops_by_kind.setdefault(op.kind, []).append(op)

        shared_kinds = sorted(set(b_ops_by_kind.keys()) & set(c_ops_by_kind.keys()))
        for kind in shared_kinds:
            b_list = b_ops_by_kind[kind]
            c_list = c_ops_by_kind[kind]
            for attr in ("algorithm", "engine", "chunks", "netlayers", "dtype"):
                b_vals = {getattr(x, attr) for x in b_list}
                c_vals = {getattr(x, attr) for x in c_list}
                if len(b_vals) == 1 and len(c_vals) == 1:
                    bv = next(iter(b_vals))
                    cv = next(iter(c_vals))
                    if bv != cv:
                        edits.append(Edit(f"comm.{_safe_id(kind)}.{attr}", bv, cv))
                elif b_vals != c_vals and len(b_list) == len(c_list):
                    for b_op, c_op in zip(b_list, c_list):
                        bv = getattr(b_op, attr)
                        cv = getattr(c_op, attr)
                        if bv != cv:
                            edits.append(Edit(f"comm.op.{_safe_id(c_op.id)}.{attr}", bv, cv))

        # 5. KIR minimal edits
        b_kir_by_op = {k.id: k for k in baseline.kir}
        for c_k in candidate.kir:
            b_k = b_kir_by_op.get(c_k.id)
            if b_k is None:
                matches = [k for k in baseline.kir if k.op == c_k.op]
                b_k = matches[0] if len(matches) == 1 else None
            if b_k is None:
                continue
            tag = _safe_id(c_k.op)
            if b_k.atoms != c_k.atoms:
                edits.append(Edit(f"kir.{tag}.atoms", b_k.atoms, c_k.atoms))
            elif b_k.asir != c_k.asir:
                edits.append(Edit(f"kir.{tag}.asir", b_k.asir, c_k.asir))
            if b_k.hbm_bytes != c_k.hbm_bytes and b_k.atoms == c_k.atoms:
                edits.append(Edit(f"kir.{tag}.hbm_bytes", b_k.hbm_bytes, c_k.hbm_bytes))
            if b_k.workspace_bytes != c_k.workspace_bytes and b_k.atoms == c_k.atoms and b_k.hbm_bytes == c_k.hbm_bytes:
                edits.append(Edit(f"kir.{tag}.workspace_bytes", b_k.workspace_bytes, c_k.workspace_bytes))

        # 6. Options minimal edits (chunks handled structurally via sched/parallel; compare registered flags)
        for f in fields(Options):
            if f.name == "chunks":
                continue
            b_val = getattr(baseline.options, f.name)
            c_val = getattr(candidate.options, f.name)
            if b_val != c_val:
                edits.append(Edit(f"options.{f.name}", b_val, c_val))

        # Deduplicate preserving deterministic field order
        deduped_map: Dict[str, Edit] = {}
        for e in sorted(edits, key=lambda x: x.field):
            deduped_map[e.field] = e
        final_edits = tuple(deduped_map.values())
        touched_layers: List[Layer] = []
        for e in final_edits:
            lyr = _edit_layer(e)
            if lyr not in touched_layers:
                touched_layers.append(lyr)
        touched_layers.sort(key=lambda l: LAYERS.index(l))
        return tuple(touched_layers), final_edits

    @staticmethod
    def _derive_guards_and_links(
        atom_id: str,
        primary_layer: Layer,
        edits: Sequence[Edit],
        cand_fsir: Optional[FSIR],
    ) -> Tuple[Tuple[str, ...], Tuple[Edge, ...]]:
        guards: List[str] = ["guard_step_tokens_invariant", "rollback_reverse_edits"]
        links: List[Edge] = []
        edit_fields = {e.field: e.after for e in edits}

        if edit_fields.get("options.moe_overlap") is True or edit_fields.get("graph.ep_overlap") in ("fixed", "auto"):
            guards.append("guard_ep_gt_1")
            if cand_fsir is not None and cand_fsir.framework == "mindspeed":
                guards.append("guard_grouped_gemm_no_mc2")
            elif cand_fsir is not None and cand_fsir.framework == "torchtitan_npu":
                guards.append("guard_graph_trainer_passes")

        if any(f.startswith("parallel.ep") for f in edit_fields):
            guards.append("guard_experts_divisible_by_ep")

        if any(f.startswith("comm.") and f.endswith(".algorithm") and edit_fields[f] == "hd" for f in edit_fields):
            guards.append("guard_power_of_two_group")

        involved_layers: List[Layer] = []
        for e in edits:
            lyr = _edit_layer(e)
            if lyr not in involved_layers:
                involved_layers.append(lyr)
        for lyr in involved_layers:
            if lyr != primary_layer:
                links.append(Edge(src=atom_id, dst=lyr, kind="requires", rule="cross_layer_closure"))

        return tuple(dict.fromkeys(guards)), tuple(links)

    @staticmethod
    def _is_episode_win(
        ep: Episode,
        baseline_ep: Optional[Episode],
        receipt: Optional[Receipt] = None,
    ) -> bool:
        res = ep.result
        if res.verdict != "pass" or res.level == "V0" or res.metrics is None:
            return False
        if receipt is not None:
            if not receipt.independent or not receipt.numeric_ok or not receipt.samples:
                return False
            if baseline_ep is not None and baseline_ep.result.metrics is not None:
                base_m = baseline_ep.result.metrics
                med_step = statistics.median([s.step_ns for s in receipt.samples])
                max_hbm = max(s.peak_hbm_bytes for s in receipt.samples)
                # >=2% median speedup or strict 5D Pareto dominance with acceptable HBM
                if med_step <= base_m.step_ns * 0.98:
                    return True
                return dominates(res.metrics, base_m) and max_hbm <= max(base_m.peak_hbm_bytes, res.metrics.peak_hbm_bytes)
            return ep.reward > 0.0 or res.metrics.mfu > 0.0

        if baseline_ep is not None and baseline_ep.result.metrics is not None:
            base_m = baseline_ep.result.metrics
            return (
                dominates(res.metrics, base_m)
                or res.metrics.step_ns < base_m.step_ns
                or ep.reward > 0.0
            )
        return ep.reward > 0.0

    @staticmethod
    def _compute_measured_maturity(
        trials: int,
        wins: int,
        distinct_workloads: int,
        has_v3_win: bool,
        quarantined: bool,
    ) -> str:
        if quarantined or trials <= 0:
            return "L0_EPISODE"
        win_rate = wins / float(trials)
        if trials >= 12 and win_rate >= 0.90 and distinct_workloads >= 3 and has_v3_win:
            return "L4_STANDARD"
        if trials >= 6 and win_rate >= 0.80 and distinct_workloads >= 2:
            return "L3_VALIDATED"
        if trials >= 3 and win_rate >= 0.60:
            return "L2_DRAFT"
        if trials >= 2:
            return "L1_PATTERN"
        return "L0_EPISODE"

    def consolidate(
        self,
        episodes: Sequence[Episode],
        receipts: Sequence[Receipt],
    ) -> Tuple[List[Atom], List[Posterior], List[Lesson]]:
        """Consolidate episodes & verified receipts into minimal FSIR-RSI atoms, posteriors, and lessons."""
        by_trial: Dict[str, Episode] = {}
        for ep in episodes:
            _validate_episode_identity(ep)
            if ep.trial_id in by_trial:
                if digest(by_trial[ep.trial_id]) != digest(ep):
                    raise ValueError(f"conflicting episode for trial_id {ep.trial_id}")
                continue
            by_trial[ep.trial_id] = ep

        # Validate & deduplicate receipts by receipt_id AND evidence_digest
        valid_receipts: Dict[str, Receipt] = {}
        quarantined_receipt_keys: Dict[str, Receipt] = {}
        seen_receipt_digests: Dict[str, str] = {}
        seen_evidence_digests: Set[str] = set()

        for rcpt in receipts:
            rcpt_hash = digest(rcpt)
            if rcpt.receipt_id in seen_receipt_digests:
                if seen_receipt_digests[rcpt.receipt_id] != rcpt_hash:
                    raise ValueError(f"conflicting receipt payload for {rcpt.receipt_id}")
                continue
            seen_receipt_digests[rcpt.receipt_id] = rcpt_hash
            if rcpt.level not in ("V2", "V3"):
                continue
            # Reject duplicate evidence_digest reuse across distinct receipt_ids
            if rcpt.evidence_digest in seen_evidence_digests:
                continue
            seen_evidence_digests.add(rcpt.evidence_digest)
            if not rcpt.numeric_ok:
                quarantined_receipt_keys[rcpt.receipt_id] = rcpt
                continue
            if not rcpt.independent or not rcpt.samples:
                continue
            valid_receipts[rcpt.receipt_id] = rcpt

        # Extract per-episode diff, workload scope, failure signals
        # Deduplicate virtual observations by (fsir_id, context_id, level) to avoid counting cache hits
        seen_obs_keys: Set[Tuple[str, str, str]] = set()
        obs_records: List[Dict[str, Any]] = []
        failed_edit_sets: Dict[str, List[Tuple[Set[Tuple[str, Any, Any]], Episode, Tuple[Issue, ...]]]] = {}
        failure_groups: Dict[Tuple[str, Layer, str], List[Tuple[Episode, Issue, Optional[FSIR]]]] = {}
        passing_scopes: Set[Tuple[str, Layer]] = set()
        quarantined_scopes_atoms: Set[Tuple[str, str]] = set()
        quarantined_patterns: Set[Tuple[str, Tuple[Tuple[str, Any, Any], ...]]] = set()

        # Index unique init baselines per (context_id, level) and per context_id for V0 diffing
        init_baselines: Dict[Tuple[str, str], Episode] = {}
        init_by_context: Dict[str, Episode] = {}
        for ep in by_trial.values():
            if ep.baseline_id is None and (ep.genome.operator == "init" or not ep.genome.touched):
                b_key = (ep.result.context_id, ep.result.level)
                init_baselines.setdefault(b_key, ep)
                init_by_context.setdefault(ep.result.context_id, ep)

        for ep in by_trial.values():
            res = ep.result
            cand_fsir = self._resolve_fsir(res.fsir_id)
            rcpt_hint = valid_receipts.get(res.receipt_id or "") or quarantined_receipt_keys.get(res.receipt_id or "")
            eff_base_id = ep.baseline_id or (rcpt_hint.baseline_id if rcpt_hint is not None else None)
            base_ep = self._resolve_baseline_episode(eff_base_id, by_trial)
            if base_ep is None and (ep.genome.operator != "init" or ep.genome.touched):
                candidate_init = init_baselines.get((res.context_id, res.level))
                if candidate_init is None and res.level == "V0":
                    candidate_init = init_by_context.get(res.context_id)
                if candidate_init is not None and candidate_init.trial_id != ep.trial_id:
                    base_ep = candidate_init
            base_fsir = self._resolve_fsir(base_ep.result.fsir_id) if base_ep is not None else None

            framework = cand_fsir.framework if cand_fsir is not None else "mindspeed"
            profile_id = cand_fsir.profile if cand_fsir is not None else _safe_id(res.context_id[:16], "default")
            workload_id = (
                cand_fsir.workload.model
                if cand_fsir is not None
                else _safe_id(res.context_id[:16], "workload")
            )
            revision = cand_fsir.revision if cand_fsir is not None else "v4.0"
            scope_id = _safe_id(f"{framework}.{profile_id}")

            # Derive minimal edits vs baseline
            edits: Tuple[Edit, ...] = ()
            edit_layers: Tuple[Layer, ...] = ep.genome.touched
            if cand_fsir is not None and base_fsir is not None and res.fsir_id != base_ep.result.fsir_id:  # type: ignore[union-attr]
                derived_layers, derived_edits = self.derive_minimal_edits(base_fsir, cand_fsir)
                if derived_edits:
                    edits = derived_edits
                    edit_layers = derived_layers
            elif ep.genome.touched and ep.genome.operator != "init":
                # Fallback structural edit when baseline FSIR is not supplied
                edits = tuple(
                    Edit(f"{lyr}.operator", "baseline", _safe_id(ep.genome.operator))
                    for lyr in dict.fromkeys(ep.genome.touched)
                )
                edit_layers = tuple(dict.fromkeys(ep.genome.touched))

            edit_sig = tuple(_edit_key(e) for e in edits)

            # Check negative / numerical failure quarantine
            has_numeric_issue = any(iss.code == "PRECISION_OVERFLOW" for iss in res.issues)
            bad_rcpt = quarantined_receipt_keys.get(res.receipt_id or "")
            if bad_rcpt is not None and (
                bad_rcpt.fsir_id == res.fsir_id and bad_rcpt.context_id == res.context_id
            ):
                has_numeric_issue = True

            if has_numeric_issue:
                for aid in ep.atom_ids:
                    quarantined_scopes_atoms.add((scope_id, aid))
                if edit_sig:
                    quarantined_patterns.add((scope_id, edit_sig))
                synth_layer: Layer = edit_layers[0] if edit_layers else "kir"
                synth_issue = Issue(
                    code="PRECISION_OVERFLOW",
                    layer=synth_layer,
                    rule="numeric_ok",
                    refs=(res.trial_id,),
                    ranks=(),
                    lesson_id=None,
                )
                failure_groups.setdefault(
                    ("PRECISION_OVERFLOW", synth_layer, "numeric_ok"), []
                ).append((ep, synth_issue, cand_fsir))

            if res.verdict != "pass":
                if edit_sig:
                    failed_edit_sets.setdefault(scope_id, []).append((set(edit_sig), ep, res.issues))
                for iss in res.issues:
                    failure_groups.setdefault((iss.code, iss.layer, iss.rule), []).append(
                        (ep, iss, cand_fsir)
                    )
            elif res.level != "V0":
                for lyr in (edit_layers or LAYERS):
                    passing_scopes.add((scope_id, lyr))

            # Deduplicate identical configuration evaluations for statistical counting
            if res.level in ("V2", "V3"):
                if not res.receipt_id:
                    continue
                if res.receipt_id in quarantined_receipt_keys:
                    rcpt_q = quarantined_receipt_keys[res.receipt_id]
                    if (rcpt_q.fsir_id, rcpt_q.context_id, rcpt_q.level) != (
                        res.fsir_id,
                        res.context_id,
                        res.level,
                    ):
                        continue
                    obs_records.append(
                        {
                            "ep": ep,
                            "fsir": cand_fsir,
                            "framework": framework,
                            "profile_id": profile_id,
                            "workload_id": rcpt_q.family_id or workload_id,
                            "revision": revision,
                            "scope_id": scope_id,
                            "edits": edits,
                            "edit_layers": edit_layers,
                            "is_measured": True,
                            "receipt": None,
                            "quarantined": True,
                            "is_win": False,
                        }
                    )
                    continue
                rcpt = valid_receipts.get(res.receipt_id)
                if rcpt is None:
                    continue
                if (rcpt.fsir_id, rcpt.context_id, rcpt.level) != (
                    res.fsir_id,
                    res.context_id,
                    res.level,
                ):
                    continue
                # Check baseline stack_rev compatibility if baseline receipt exists
                if base_ep is not None and base_ep.result.receipt_id in valid_receipts:
                    base_rcpt = valid_receipts[base_ep.result.receipt_id]
                    if (
                        base_rcpt.stack_rev != rcpt.stack_rev
                        or base_rcpt.topology_digest != rcpt.topology_digest
                    ):
                        continue
                obs_key = (rcpt.receipt_id, res.context_id, res.level)
                if obs_key in seen_obs_keys:
                    continue
                seen_obs_keys.add(obs_key)
                is_win = self._is_episode_win(ep, base_ep, receipt=rcpt) and not has_numeric_issue
                obs_records.append(
                    {
                        "ep": ep,
                        "fsir": cand_fsir,
                        "framework": framework,
                        "profile_id": profile_id,
                        "workload_id": rcpt.family_id or workload_id,
                        "revision": revision,
                        "scope_id": scope_id,
                        "edits": edits,
                        "edit_layers": edit_layers,
                        "is_measured": True,
                        "receipt": rcpt,
                        "quarantined": has_numeric_issue,
                        "is_win": is_win,
                    }
                )
            elif res.level == "V1":
                obs_key = (res.fsir_id, res.context_id, "V1")
                if obs_key in seen_obs_keys:
                    continue
                seen_obs_keys.add(obs_key)
                if ep.baseline_id is None and not edits and not ep.atom_ids:
                    # Pure baseline reference trial
                    continue
                is_win = self._is_episode_win(ep, base_ep, receipt=None) and not has_numeric_issue
                obs_records.append(
                    {
                        "ep": ep,
                        "fsir": cand_fsir,
                        "framework": framework,
                        "profile_id": profile_id,
                        "workload_id": workload_id,
                        "revision": revision,
                        "scope_id": scope_id,
                        "edits": edits,
                        "edit_layers": edit_layers,
                        "is_measured": False,
                        "receipt": None,
                        "quarantined": has_numeric_issue,
                        "is_win": is_win,
                    }
                )

        # 1. Feedback posteriors for explicitly referenced existing atom_ids (partitioned virtual vs measured)
        atoms_out: Dict[str, Atom] = {}
        posteriors_out: Dict[Tuple[str, str, str], Posterior] = {}

        ref_virtual: Dict[Tuple[str, str], Dict[str, Any]] = {}
        ref_measured: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for rec in obs_records:
            ep = rec["ep"]
            scope_id = rec["scope_id"]
            for aid in ep.atom_ids:
                # Never mutate v3 KIR-RSI-* atoms from virtual runs
                if aid.startswith("KIR-RSI-") and not rec["is_measured"]:
                    continue
                target_map = ref_measured if rec["is_measured"] else ref_virtual
                bucket = target_map.setdefault(
                    (aid, scope_id),
                    {
                        "trials": 0,
                        "wins": 0,
                        "workloads": set(),
                        "receipt_ids": [],
                        "has_v3_win": False,
                        "highest_level": ep.result.level,
                        "quarantined": (scope_id, aid) in quarantined_scopes_atoms,
                    },
                )
                if rec["quarantined"]:
                    bucket["quarantined"] = True
                    continue
                bucket["trials"] += 1
                if rec["is_win"]:
                    bucket["wins"] += 1
                    bucket["workloads"].add(rec["workload_id"])
                    if ep.result.level == "V3":
                        bucket["has_v3_win"] = True
                if rec["receipt"] is not None:
                    bucket["receipt_ids"].append(rec["receipt"].receipt_id)
                if ep.result.level == "V3":
                    bucket["highest_level"] = "V3"

        for (aid, scope_id), stat in ref_virtual.items():
            q_flag = stat["quarantined"] or (scope_id, aid) in quarantined_scopes_atoms
            maturity = (
                "L1_PATTERN"
                if (not q_flag and stat["trials"] >= 2 and stat["wins"] >= 2)
                else "L0_EPISODE"
            )
            posteriors_out[(aid, scope_id, "V1")] = Posterior(
                atom_id=aid,
                scope_id=scope_id,
                level="V1",
                trials=stat["trials"],
                wins=0 if q_flag else stat["wins"],
                maturity=maturity,
                receipt_ids=(),
            )
            if aid in self._existing_atoms and q_flag:
                old = self._existing_atoms[aid]
                neg = tuple(dict.fromkeys((*old.negatives, "revoked_numeric_failure")))
                atoms_out[aid] = replace(old, negatives=neg)

        for (aid, scope_id), stat in ref_measured.items():
            q_flag = stat["quarantined"] or (scope_id, aid) in quarantined_scopes_atoms
            lvl = stat["highest_level"] if stat["highest_level"] in ("V2", "V3") else "V2"
            maturity = self._compute_measured_maturity(
                trials=stat["trials"],
                wins=stat["wins"],
                distinct_workloads=len(stat["workloads"]),
                has_v3_win=stat["has_v3_win"],
                quarantined=q_flag,
            )
            posteriors_out[(aid, scope_id, lvl)] = Posterior(
                atom_id=aid,
                scope_id=scope_id,
                level=lvl,
                trials=stat["trials"],
                wins=0 if q_flag else stat["wins"],
                maturity=maturity,
                receipt_ids=tuple(dict.fromkeys(stat["receipt_ids"])),
            )
            if aid in self._existing_atoms:
                old = self._existing_atoms[aid]
                if q_flag:
                    neg = tuple(dict.fromkeys((*old.negatives, "revoked_numeric_failure")))
                    atoms_out[aid] = replace(old, negatives=neg)
                else:
                    atoms_out[aid] = old

        # 2. Crystallize minimal FSIR-RSI-* edit patterns across distinct configurations
        # Group observations by framework
        by_framework: Dict[str, List[Dict[str, Any]]] = {}
        for rec in obs_records:
            if rec["edits"]:
                by_framework.setdefault(rec["framework"], []).append(rec)

        for framework, fw_records in sorted(by_framework.items()):
            # Build candidate edit patterns:
            # (a) each winning record's full minimal edit set
            # (b) single-layer projections of winning records
            # (c) non-empty intersections across distinct winning fsir_ids
            edit_lookup: Dict[Tuple[str, Any, Any], Edit] = {}
            candidate_patterns: Set[Tuple[Tuple[str, Any, Any], ...]] = set()
            win_edit_sets: List[Set[Tuple[str, Any, Any]]] = []

            for rec in fw_records:
                for e in rec["edits"]:
                    edit_lookup[_edit_key(e)] = e
                sig = tuple(sorted((_edit_key(e) for e in rec["edits"]), key=lambda k: k[0]))
                if rec["is_win"] or rec["quarantined"]:
                    candidate_patterns.add(sig)
                if rec["is_win"]:
                    win_edit_sets.append(set(sig))
                    # Single-layer atomic edit subsets
                    by_lyr: Dict[Layer, List[Tuple[str, Any, Any]]] = {}
                    for e in rec["edits"]:
                        by_lyr.setdefault(_edit_layer(e), []).append(_edit_key(e))
                    for lyr_keys in by_lyr.values():
                        candidate_patterns.add(tuple(sorted(lyr_keys, key=lambda k: k[0])))

            for i in range(len(win_edit_sets)):
                for j in range(i + 1, len(win_edit_sets)):
                    inter = win_edit_sets[i] & win_edit_sets[j]
                    if inter:
                        candidate_patterns.add(tuple(sorted(inter, key=lambda k: k[0])))

            # Counterfactual check: discard sub-patterns that failed standalone in rejected episodes
            valid_patterns: List[Tuple[Tuple[str, Any, Any], ...]] = []
            for pat in sorted(candidate_patterns, key=lambda p: (len(p), [x[0] for x in p])):
                pat_set = set(pat)
                standalone_failed = False
                for scope_failures in failed_edit_sets.values():
                    for fail_set, _, _ in scope_failures:
                        if fail_set == pat_set:
                            standalone_failed = True
                            break
                    if standalone_failed:
                        break
                if standalone_failed and any(pat_set < set(other) for other in candidate_patterns):
                    continue
                valid_patterns.append(pat)

            # Occam minimality: prune redundant supersets unless superset brings strictly higher measured tier
            pattern_stats: Dict[Tuple[Tuple[str, Any, Any], ...], Dict[str, Any]] = {}
            for pat in valid_patterns:
                pat_set = set(pat)
                v_records = [
                    r for r in fw_records if not r["is_measured"] and pat_set.issubset({_edit_key(e) for e in r["edits"]})
                ]
                m_records = [
                    r for r in fw_records if r["is_measured"] and pat_set.issubset({_edit_key(e) for e in r["edits"]})
                ]
                v_distinct_fsirs: Dict[str, bool] = {}
                v_quarantined = False
                for r in v_records:
                    fid = r["ep"].result.fsir_id
                    if r["quarantined"] or (r["scope_id"], pat) in quarantined_patterns:
                        v_quarantined = True
                    v_distinct_fsirs[fid] = v_distinct_fsirs.get(fid, False) or bool(r["is_win"])

                m_trials = 0
                m_wins = 0
                m_workloads: Set[str] = set()
                m_receipts: List[str] = []
                m_has_v3_win = False
                m_highest_lvl = "V2"
                m_quarantined = False
                for r in m_records:
                    if r["quarantined"] or (r["scope_id"], pat) in quarantined_patterns:
                        m_quarantined = True
                        continue
                    m_trials += 1
                    if r["receipt"] is not None:
                        m_receipts.append(r["receipt"].receipt_id)
                        if r["receipt"].level == "V3":
                            m_highest_lvl = "V3"
                    if r["is_win"]:
                        m_wins += 1
                        m_workloads.add(r["workload_id"])
                        if r["ep"].result.level == "V3":
                            m_has_v3_win = True

                pattern_stats[pat] = {
                    "v_trials": len(v_distinct_fsirs),
                    "v_wins": sum(1 for w in v_distinct_fsirs.values() if w),
                    "v_quarantined": v_quarantined,
                    "m_trials": m_trials,
                    "m_wins": m_wins,
                    "m_workloads": m_workloads,
                    "m_receipts": m_receipts,
                    "m_has_v3_win": m_has_v3_win,
                    "m_highest_lvl": m_highest_lvl,
                    "m_quarantined": m_quarantined,
                    "sample_rec": (m_records[0] if m_records else (v_records[0] if v_records else fw_records[0])),
                }

            kept_patterns: List[Tuple[Tuple[str, Any, Any], ...]] = []
            for pat in valid_patterns:
                st = pattern_stats[pat]
                if st["v_wins"] == 0 and st["m_wins"] == 0 and not st["v_quarantined"] and not st["m_quarantined"]:
                    continue
                pat_set = set(pat)
                redundant = False
                for smaller in kept_patterns:
                    if set(smaller) < pat_set:
                        sm_st = pattern_stats[smaller]
                        if sm_st["v_wins"] >= st["v_wins"] and sm_st["m_wins"] >= st["m_wins"] and not st["m_quarantined"]:
                            redundant = True
                            break
                if not redundant:
                    kept_patterns.append(pat)

            for pat in kept_patterns:
                st = pattern_stats[pat]
                sample_rec = st["sample_rec"]
                pat_edits = tuple(edit_lookup[k] for k in pat)
                layers_for_pat = sorted({_edit_layer(e) for e in pat_edits}, key=lambda l: LAYERS.index(l))
                primary_layer: Layer = layers_for_pat[0] if layers_for_pat else "graph"

                sem_hash = digest(
                    {
                        "framework": framework,
                        "layer": primary_layer,
                        "edits": encode(pat_edits),
                    }
                )[:12]
                atom_id = f"FSIR-RSI-{sem_hash}"
                scope_id = sample_rec["scope_id"]
                profile_id = sample_rec["profile_id"]
                revision = sample_rec["revision"]
                cand_fsir = sample_rec["fsir"]

                is_quarantined = bool(st["v_quarantined"] or st["m_quarantined"])
                has_measured = st["m_trials"] > 0 or st["m_quarantined"]
                partition_tag = "partition.measured" if (has_measured and not is_quarantined) else "partition.virtual"

                guards, links = self._derive_guards_and_links(atom_id, primary_layer, pat_edits, cand_fsir)
                negatives: List[str] = []
                if is_quarantined:
                    negatives.append("revoked_numeric_failure")
                for fail_list in failed_edit_sets.get(scope_id, []):
                    _, _, issues = fail_list
                    for iss in issues:
                        if iss.layer == primary_layer:
                            negatives.append(_safe_id(f"avoid_{iss.rule}"))

                triggers: List[str] = [f"layer.{primary_layer}"]
                if has_measured and not is_quarantined:
                    triggers.append("verified_npu")
                else:
                    triggers.append("virtual_draft")
                for e in pat_edits[:3]:
                    triggers.append(_safe_id(e.field))

                kir_ids: Tuple[str, ...] = ()
                if primary_layer == "kir" and cand_fsir is not None:
                    kir_ids = tuple(k.id for k in cand_fsir.kir[:4])

                atom = Atom(
                    atom_id=atom_id,
                    layer=primary_layer,
                    applies=(framework, _safe_id(profile_id), partition_tag),
                    triggers=tuple(dict.fromkeys(triggers)),
                    edits=pat_edits,
                    guards=guards,
                    negatives=tuple(dict.fromkeys(negatives[:8])),
                    links=links,
                    sources=(
                        SourceRef(
                            repo="autotango",
                            revision=_safe_id(revision, "v4.0"),
                            path="autotango/training/memory.py",
                            symbol="TrainingKnowledgeConsolidator.consolidate",
                            line=1,
                        ),
                    ),
                    kir_ids=kir_ids,
                )
                atoms_out[atom_id] = atom

                if st["v_trials"] > 0 or (st["v_quarantined"] and not has_measured):
                    v_mat = (
                        "L1_PATTERN"
                        if (not is_quarantined and st["v_trials"] >= 2 and st["v_wins"] >= 2)
                        else "L0_EPISODE"
                    )
                    posteriors_out[(atom_id, scope_id, "V1")] = Posterior(
                        atom_id=atom_id,
                        scope_id=scope_id,
                        level="V1",
                        trials=max(1, st["v_trials"]) if st["v_quarantined"] else st["v_trials"],
                        wins=0 if is_quarantined else st["v_wins"],
                        maturity=v_mat,
                        receipt_ids=(),
                    )

                if has_measured:
                    m_lvl = st["m_highest_lvl"]
                    m_mat = self._compute_measured_maturity(
                        trials=st["m_trials"],
                        wins=st["m_wins"],
                        distinct_workloads=len(st["m_workloads"]),
                        has_v3_win=st["m_has_v3_win"],
                        quarantined=is_quarantined,
                    )
                    posteriors_out[(atom_id, scope_id, m_lvl)] = Posterior(
                        atom_id=atom_id,
                        scope_id=scope_id,
                        level=m_lvl,
                        trials=max(1, st["m_trials"]) if st["m_quarantined"] else st["m_trials"],
                        wins=0 if is_quarantined else st["m_wins"],
                        maturity=m_mat,
                        receipt_ids=tuple(dict.fromkeys(st["m_receipts"])),
                    )

        # 3. Distill LL-TRAIN-[0-9]{3,} failure lessons from rejected/quarantined episodes
        lessons_out: Dict[str, Lesson] = {}
        for (code, layer, rule), items in sorted(failure_groups.items()):
            sample_ep, sample_issue, sample_fsir = items[0]
            fw = sample_fsir.framework if sample_fsir is not None else "mindspeed"
            prof = sample_fsir.profile if sample_fsir is not None else _safe_id(sample_ep.result.context_id[:16], "default")
            rev = sample_fsir.revision if sample_fsir is not None else "v4.0"
            scope_id = _safe_id(f"{fw}.{prof}")

            if sample_issue.lesson_id and re.fullmatch(r"LL-TRAIN-[0-9]{3,}", sample_issue.lesson_id):
                lesson_id = sample_issue.lesson_id
            else:
                num = 100 + (int(digest([code, layer, rule])[:6], 16) % 900)
                lesson_id = f"LL-TRAIN-{num:03d}"

            # Promote to validated iff we have both failure witness and passing repair in same scope & layer
            has_repair = (scope_id, layer) in passing_scopes
            status = "validated" if has_repair else "draft"

            related_atoms: List[str] = []
            evidence_ids: List[str] = []
            for ep_item, _, _ in items:
                evidence_ids.append(ep_item.trial_id)
                if ep_item.result.receipt_id:
                    evidence_ids.append(ep_item.result.receipt_id)
                related_atoms.extend(ep_item.atom_ids)
            for aid, a_obj in atoms_out.items():
                if a_obj.layer == layer and ("revoked_numeric_failure" in a_obj.negatives or code == "PRECISION_OVERFLOW"):
                    related_atoms.append(aid)

            guard_id = _safe_id(f"guard_{layer}_{rule}", "guard_constraint_check")
            lesson = Lesson(
                lesson_id=lesson_id,
                status=status,  # type: ignore[arg-type]
                pitfall=_safe_prose(f"Rejected {layer} configuration under rule {rule} with code {code}"),
                root_cause=_safe_prose(f"Constraint {rule} failed validation with error code {code} on {fw}"),
                trigger_condition=_safe_prose(f"Layer {layer} mutation violating {rule} in profile {prof}"),
                fix=_safe_prose(f"Enforce executable guard {guard_id} and restore closure invariants before simulation"),
                guard=guard_id,
                source=SourceRef(
                    repo="autotango",
                    revision=_safe_id(rev, "v4.0"),
                    path="autotango/training/memory.py",
                    symbol="TrainingKnowledgeConsolidator.consolidate",
                    line=1,
                ),
                atom_ids=tuple(dict.fromkeys(related_atoms[:8])),
                evidence_ids=tuple(dict.fromkeys(evidence_ids[:16])),
            )
            lessons_out[lesson_id] = lesson

        atoms_list = sorted(atoms_out.values(), key=lambda a: a.atom_id)
        posteriors_list = sorted(
            posteriors_out.values(),
            key=lambda p: (p.atom_id, p.scope_id, p.level),
        )
        lessons_list = sorted(lessons_out.values(), key=lambda l: l.lesson_id)

        if self.store is not None:
            for a in atoms_list:
                self.store.put(a)
            for p in posteriors_list:
                self.store.put(p)
            for l in lessons_list:
                self.store.put(l)

        self._last_atoms = atoms_list
        self._last_posteriors = posteriors_list
        self._last_lessons = lessons_list
        return atoms_list, posteriors_list, lessons_list

    def feedback(self, hgr: Optional[Any] = None, include_virtual: bool = True) -> Tuple[List[Atom], List[Posterior]]:
        """Feed consolidated knowledge back into HGR retriever or search loop without polluting measured stats."""
        if include_virtual:
            atoms = list(self._last_atoms)
            posteriors = list(self._last_posteriors)
        else:
            atoms = [a for a in self._last_atoms if "partition.measured" in a.applies]
            allowed_ids = {a.atom_id for a in atoms}
            posteriors = [
                p for p in self._last_posteriors if p.level in ("V2", "V3") and p.atom_id in allowed_ids
            ]
        if hgr is not None and hasattr(hgr, "refresh"):
            hgr.refresh(atoms, posteriors)
        return atoms, posteriors

    def virtual_drafts(self) -> List[Atom]:
        virtual_l1_ids = {
            p.atom_id for p in self._last_posteriors if p.level == "V1" and p.maturity == "L1_PATTERN"
        }
        return [
            a
            for a in self._last_atoms
            if "partition.virtual" in a.applies and a.atom_id in virtual_l1_ids
        ]

    def summary(
        self,
        total_episodes: int,
        calibration_id: Optional[str] = None,
        holdout_mape: Optional[float] = None,
    ) -> MemorySummary:
        counts = {"L0": 0, "L1": 0, "L2": 0, "L3": 0, "L4": 0}
        for post in self._last_posteriors:
            prefix = post.maturity.split("_", 1)[0]
            if prefix in counts:
                counts[prefix] += 1
        return MemorySummary(
            episodes=max(0, int(total_episodes)),
            lessons=len(self._last_lessons),
            virtual_drafts=len(self.virtual_drafts()),
            maturity=counts,
            calibration_id=calibration_id,
            holdout_mape=holdout_mape,
        )
