"""Composition root for full-stack training. No framework imports or evaluation of recipes."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from autotango import ASSETS_DIR
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_ingestor import TrainingIngestor, load_lessons, load_profile
from autotango.kb.training_hgr import TrainingHGR
from .benchmark import BenchmarkSuite, Score, source_audit
from .calibration import Sim2RealCalibrationMemory, make_calibration_bucket, size_bucket
from .constraints import ConstraintEngine
from .contracts import (Agent, Atom, Episode, FSIR, Issue, Lesson, MemorySummary, Patch, Posterior,
                        Profile, Query, Receipt, Result, Topology, TrainingGenome, VM,
                        canonical, decode, digest, encode, fsir_id, identifier, loads)
from .evidence import import_pair
from .evolution import EvoTrain
from .framework_adapters import MindSpeedAdapter, TorchTitanNPUAdapter
from .fsir import rebuild
from .hccl_vm_ext import emit_tuner
from .memory import TrainingKnowledgeConsolidator, TrainingSTM
from .ports import Archive, Budget, Calibration, Candidate, Manifest, RunContext, Services, Simulation
from .storage import TrainingStore
from .topology import builtin_topology, load_topology
from .virtual_env import VirtualTrainingEnv
from .vm_deployment import DeploymentBridge

SEEDS = ASSETS_DIR / "training" / "seeds"
PROFILES = {"mindspeed": "ms_v3_moe", "torchtitan_npu": "tt_v4_graph"}


def adapter(name):
    return {"mindspeed": MindSpeedAdapter, "torchtitan_npu": TorchTitanNPUAdapter}[name]()


def ingest(store, refs):
    if refs is not None and not refs.is_dir():
        raise ValueError("missing reference root")
    atoms = TrainingIngestor().ingest(refs)
    key = store.put(atoms)
    store.write(("index.json",), canonical(key))
    gpu = [a for a in atoms if a.atom_id.startswith("ATOM-GPU2ASCEND-")]
    return {"gpu_atoms": len(gpu), "index": key, "atoms": len(atoms), "lessons": len(load_lessons()),
            "source": "seeds" if refs is None else "repositories",
            "repositories": sorted({src.repo for a in atoms for src in a.sources})}


def _knowledge(store, keys):
    return tuple([decode(cls, obj) for obj in store.get(key, list)]
                 for cls, key in zip((Atom, Posterior, Lesson), keys))


def _retriever(store, scope, include_history=True):
    atoms = {a.atom_id: a for a in TrainingIngestor().ingest(None)}
    index = store.path("index.json")
    if index.exists():
        for raw in store.get(loads(index.read_bytes()), list):
            a = decode(Atom, raw)
            atoms[a.atom_id] = a
    lessons = {x.lesson_id: x for x in load_lessons()}
    stats = {}
    if include_history:
        for section in ("virtual", "hardware"):
            pointer = store.path(section, scope, "knowledge")
            if pointer.exists():
                new, post, ll = _knowledge(store, loads(pointer.read_bytes()))
                atoms.update({a.atom_id: a for a in new})
                lessons.update({x.lesson_id: x for x in ll})
                stats.update({(p.atom_id, p.scope_id, p.level): p for p in post})
    hgr = TrainingHGR(list(atoms.values()), list(lessons.values()), KIRKnowledgeBase.load_or_default())
    if stats:
        hgr.refresh(list(atoms.values()), list(stats.values()))
    return hgr


def _candidate(f, seed):
    fields = dict(fsir_id=fsir_id(f), parent_ids=(), operator="baseline", touched=(), seed=seed, generation=0)
    return Candidate(f, TrainingGenome(genome_id=digest(fields), **fields))


def _fastest(episodes):
    eligible = [ep for ep in episodes if ep.result.verdict == "pass" and ep.result.metrics]
    if not eligible:
        raise LookupError("no eligible trial")
    return min(eligible, key=lambda ep: (ep.result.metrics.step_ns, ep.result.metrics.peak_hbm_bytes,
                                         ep.result.fsir_id, ep.trial_id))


def _selected(store, manifest):
    episodes = [store.get(key, Episode) for key in manifest.episodes.values()]
    base = next(ep for ep in episodes if ep.baseline_id is None and ep.result.level == "V1"
                and ep.result.metrics)
    selected = store.get(manifest.episodes[manifest.selected_trial], Episode)
    return base, selected, episodes


def summary(store, manifest):
    base, selected, episodes = _selected(store, manifest)
    report = {"run_id": manifest.run_id, "generation": manifest.generation, "snapshot_id": digest(manifest),
            "state": "stale" if store.stale else "ready", "level": selected.result.level,
            "baseline": base.result.metrics, "best": selected.result.metrics,
            "speedup": base.result.metrics.step_ns / selected.result.metrics.step_ns,
            "selected_trial": selected.trial_id, "fsir_id": selected.result.fsir_id,
            "rejects": sum(e.result.verdict != "pass" for e in episodes),
            "frontier": manifest.frontier, "memory": manifest.memory, "credits": manifest.credits}
    from .virtual_runtime.integration import read_profile
    observation = read_profile(store, report["snapshot_id"], selected.trial_id, selected.result.fsir_id)
    if observation:
        report["v15_virtual_runtime"] = observation
    return report


def benchmark(store, manifest, domain):
    base, selected, _ = _selected(store, manifest)
    f0, f = (store.get(ep.result.fsir_id, FSIR) for ep in (base, selected))
    profile = store.get(manifest.profile_id, Profile)
    patches = [store.get(k, Patch) for k in manifest.patches[selected.trial_id]]
    p = next(p for p in patches if p.framework == f.framework)
    ctx = RunContext(manifest.run_id, selected.trial_id, manifest.context_id, profile,
                     store.get(manifest.topology_id, Topology), Calibration("raw", {}, None),
                     selected.genome.seed, "python")
    ok = p.status == "ready" and source_audit(f0, f, p, adapter(f.framework).readback(p, ctx))
    card = BenchmarkSuite().score(profile.id + "." + domain, base.result, selected.result,
                                  profile, f.workload.step_tokens, ok)
    rows = [card]
    ledger = store.path("hardware", manifest.context_id, "ledger")
    if ledger.exists():
        for item in loads(ledger.read_bytes()):
            score = store.get(item["score"], Score)
            if score.task_id == card.task_id:
                rows.append(score)
    return rows


class Runtime:
    """Services own the transaction, search only sees immutable values."""

    structural_search = True

    def __init__(self, store):
        self.store = store
        self.checker = ConstraintEngine()
        self.env = VirtualTrainingEnv(bridge=DeploymentBridge())
        self.stm = TrainingSTM()
        self.hgr = None
        self.episodes = {}
        self.candidates = {}
        self.patches = {}
        self.retrievals = {}
        self.traces = {}
        self.last = None
        self.pending = {}
        self.sequence = 0
        self.v15_gate = None
        self.persist = False
        status = store.path("build.json")
        self.agents = tuple(decode(Agent, item) for item in loads(status.read_bytes())) if status.exists() else ()
        self.saved = {}

    def new_trial(self, ctx, slot):
        self.sequence += 1
        return replace(ctx, trial_id=f"{ctx.run_id}-t{self.sequence:05d}")

    def rebuild(self, fsir, dirty, ctx):
        return rebuild(fsir, dirty, ctx)

    def transfer(self, fsir, target):
        return adapter(fsir.framework).transfer(fsir, target)

    def lower(self, fsir, ctx):
        impl = adapter(fsir.framework)
        patch = impl.lower(fsir, ctx)
        if (patch.fsir_id != fsir_id(fsir) or patch.revision != fsir.revision
                or patch.framework != fsir.framework):
            raise ValueError("patch identity mismatch")
        if patch.status == "ready":
            effective = impl.readback(patch, ctx)
            if fsir_id(effective) != patch.fsir_id:
                return replace(patch, status="blocked", unsupported=("readback",))
            try:
                tuner = emit_tuner(fsir.comm.ops, ctx.profile)
            except ValueError:
                return replace(patch, status="blocked", unsupported=("tuner_conflict",))
            tuner_id = self.store.put(tuner) if self.persist else digest(tuner)
            patch = replace(patch, tuner_id=tuner_id)
        return patch

    def validate(self, candidate, ctx):
        f = candidate.fsir
        key = fsir_id(f)
        if key != candidate.genome.fsir_id:
            raise ValueError("candidate identity mismatch")
        self.candidates[key] = f
        result = self.checker.check(candidate, ctx)
        if result.verdict != "pass":
            return result
        if (f.workload != self.initial.workload or f.sched.optimizer != self.initial.sched.optimizer
                or f.sched.dtype != self.initial.sched.dtype or f.framework != self.initial.framework
                or f.profile != self.initial.profile or f.topology_id != self.initial.topology_id):
            return replace(result, verdict="reject", issues=(
                Issue("WORKLOAD_CHANGED", "sched", "work", (key,), (), None),))
        if "ascend_infra_bench" in ctx.profile.rules:
            from .shadow_workloads import case_for
            case = case_for(ctx.profile)
            p, ref = f.parallel, self.initial.parallel
            if ((case.code in ("T01", "T02", "T03") and (
                    (p.pp, p.tp, p.cp, p.dp_shard, p.dp_replicate, p.rank_order, f.sched.micro_tokens)
                    != (ref.pp, ref.tp, ref.cp, ref.dp_shard, ref.dp_replicate, ref.rank_order,
                        self.initial.sched.micro_tokens)))
                    or f.sched.micro_tokens % f.workload.seq_len
                    or any(op.engine.startswith("CCU") for op in f.comm.ops)):
                return replace(result, verdict="reject", issues=(
                    Issue("CAPABILITY", "parallel", "benchmark_scope", (case.code,), (), None),))
        patch = self.lower(f, ctx)
        if patch.status == "ready":
            self.patches[key] = patch
        if "tuner_conflict" in patch.unsupported:
            return replace(result, verdict="reject", issues=(
                Issue("CAPABILITY", "comm", "tuner_conflict", (key,), (), None),))
        if patch.status != "ready":
            return replace(result, verdict="unsupported", issues=(
                Issue("CAPABILITY", "graph", "readback", patch.unsupported, (), None),))
        return result

    def simulate(self, candidate, ctx):
        sim = self.env.simulate(candidate, ctx)
        result = sim.result
        if sim.events and self.persist:
            key = self.store.put(sim.events)
            result = replace(result, trace_id=key)
            self.traces[result.trial_id] = key
        return Simulation(result, sim.events)

    def retrieve(self, query, ctx):
        if self.hgr is None:
            self.hgr = _retriever(self.store, ctx.context_id)
        key = digest(query)
        if key not in self.pending:
            self.pending[key] = self.hgr.retrieve(query, ctx)
        hits = self.pending[key]
        self.retrievals[ctx.trial_id] = hits
        return hits

    def record(self, episode):
        trial, r = episode.trial_id, episode.result
        if trial in self.episodes:
            if self.episodes[trial] != episode:
                raise ValueError("trial reused")
            return
        if r.fsir_id not in self.candidates:
            raise ValueError("unvalidated genotype")
        self.store.put(self.candidates[r.fsir_id])
        self.stm.record(episode)
        self.episodes[trial] = episode

    def freeze(self, generation: int, archive: Archive):
        episodes = list(self.episodes.values())
        best = self.v15_gate.winner if self.v15_gate else _fastest(episodes)
        trial = best.trial_id
        ctx = self.ctx
        generation = max(generation, max(e.genome.generation for e in episodes))
        if self.last and generation <= self.last.generation:
            return
        fsirs = {e.trial_id: e.result.fsir_id for e in episodes}
        def saved(record):
            key = id(record)
            if key not in self.saved:
                self.saved[key] = (record, self.store.put(record))
            return self.saved[key][1]

        ep_ids = {e.trial_id: saved(e) for e in episodes}
        patches = {}
        retrievals = {}
        for e in episodes:
            t = e.trial_id
            if fsirs[t] in self.patches:
                patches[t] = (saved(self.patches[fsirs[t]]),)
            if t in self.retrievals:
                retrievals[t] = saved(self.retrievals[t])
        if trial not in retrievals:
            q = Query(self.initial.framework, ctx.profile.id, None, ("moe",), ("incast",), (), 8)
            retrievals[trial] = self.store.put(self.retrieve(q, replace(ctx, trial_id=trial)))
        consolidator = TrainingKnowledgeConsolidator(self.store)
        atoms, post, lessons = consolidator.consolidate(episodes, ())
        draft = consolidator.virtual_drafts()
        knowledge = tuple(self.store.put(v) for v in (draft, post, lessons))
        maturity = {f"L{i}": sum(p.maturity.startswith(f"L{i}") for p in post) for i in range(5)}
        memory = MemorySummary(len(episodes), len(load_lessons()) + len(lessons), len(draft), maturity,
                               None if ctx.calibration.calibration_id == "raw" else ctx.calibration.calibration_id,
                               ctx.calibration.holdout_mape)
        agents = (Agent("Astra", "controller", "done", "generation-" + str(generation), fsirs[trial]), *self.agents)
        m = Manifest("autotango.run.v1", ctx.run_id, generation, ctx.context_id,
                     digest(self.last) if self.last else None, self.store.put(ctx.profile),
                     self.store.put(ctx.topology), trial, ep_ids, fsirs, dict(self.traces), retrievals,
                     patches, tuple(archive.frontier), tuple(archive.credits), agents, memory, knowledge)
        if self.v15_gate:
            self.v15_gate.publish(m)
        self.store.commit(ctx.run_id, generation, m)
        self.last = m
        if draft or lessons or post:
            self.store.write(("virtual", ctx.context_id, "knowledge"), canonical(knowledge))
            if self.hgr:
                if lessons:
                    self.hgr = _retriever(self.store, ctx.context_id)
                self.hgr.refresh(draft, post)
                self.pending.clear()


class TrainingSession:
    def __init__(self, store: TrainingStore, services: Optional[Services] = None, backend="python",
                 *, enable_v15=False, v15_top_k=2):
        self.enable_v15 = enable_v15
        self.v15_top_k = v15_top_k
        self.store = store
        self.services = services or Runtime(store)
        self.backend = backend

    def prepare(self, profile_id: str, topology_id: str, seed: int) -> Tuple[Candidate, RunContext]:
        if seed < 0 or self.backend not in ("python", "auto", "hccl-vm"):
            raise ValueError("invalid context")
        profile = load_profile(identifier(profile_id))
        path = SEEDS / (identifier(topology_id) + ".yaml")
        topology = load_topology(path) if path.exists() else builtin_topology(topology_id)
        framework = next((key for key in PROFILES if "framework." + key in profile.capabilities), None)
        if not framework or topology.arch != profile.arch:
            raise ValueError("unsupported profile")
        raw = Calibration("raw", {}, None)
        scope = digest([profile, topology, "fsir-v1", "vm-v1", raw, seed, self.backend,
                        "structural-v4.1",
                        [digest(loads((SEEDS / (name + ".json")).read_bytes())) for name in
                         ("atoms", "lessons", "gpu_ecosystem_atoms", "gpu_ecosystem_lessons")],
                        digest(loads((ASSETS_DIR / "kir_knowledge_base.json").read_bytes()))])
        path = self.store.path("hardware", scope, "calibration")
        cal = self.store.get(loads(path.read_bytes()), Calibration) if path.exists() else raw
        ctx = RunContext("preview", "baseline", digest([scope, cal]) if cal != raw else scope,
                         profile, topology, cal, seed, self.backend)
        f = adapter(framework).normalize({}, ctx)
        decode(FSIR, encode(f))
        if isinstance(self.services, Runtime):
            self.services.initial = f
            self.services.ctx = ctx
            self.services.persist = False
        return _candidate(f, seed), ctx

    def run(self, candidate: Candidate, ctx: RunContext, budget: Budget) -> Manifest:
        if len(identifier(ctx.run_id)) > 96 or min(budget.generations, budget.proposals,
                                                  budget.replays, budget.patience) < 1:
            raise ValueError("invalid budget or run")
        existing = self.store.read(ctx.run_id)
        if self.store.stale:
            raise ValueError("recover damaged generation before appending")
        if existing and existing.context_id != ctx.context_id:
            raise ValueError("run ID in use")
        if existing and existing.generation >= budget.generations:
            if self.enable_v15:
                from .virtual_runtime.integration import SearchGate
                gate = SearchGate(self.store, ctx, self.v15_top_k)
                _, _, episodes = _selected(self.store, existing)
                gate.evaluate(episodes, lambda fid: self.store.get(fid, FSIR), ctx)
                gate.publish(existing)
                if gate.winner.trial_id != existing.selected_trial:
                    raise ValueError("cached V1 selection did not pass V1.5")
            return existing
        runtime = self.services
        if isinstance(runtime, Runtime):
            runtime.last = existing
            runtime.ctx = ctx
            runtime.persist = True
            runtime.initial = candidate.fsir
            runtime.v15_gate = None
        archive = EvoTrain(runtime, budget, ctx.seed, enable_v15=self.enable_v15,
                           v15_top_k=self.v15_top_k).run(candidate, ctx)
        if isinstance(runtime, Runtime) and runtime.last is None:
            runtime.freeze(budget.generations, archive)
        return self.store.read(ctx.run_id)

    def transform(self, candidate: Candidate, operator: str, ctx: RunContext) -> Candidate:
        """Lower a named structural proposal with the same validation as search."""
        from .evolution import make_genome
        from .structural_lowering import apply_structural
        change = apply_structural(candidate.fsir, operator, ctx)
        if change.issues or change.fsir == candidate.fsir:
            raise ValueError("inapplicable structural transform")
        child = Candidate(change.fsir, make_genome(change.fsir, (candidate.genome.genome_id,),
                          operator, change.touched, ctx.seed, candidate.genome.generation + 1))
        if self.services.validate(child, ctx).verdict != "pass":
            raise ValueError("structural candidate failed V0")
        return child

    def compare(self, fsir: FSIR, targets: Sequence[Profile]) -> List[Patch]:
        out = []
        for target in targets:
            _, ctx = TrainingSession(self.store).prepare(target.id, fsir.topology_id, 0)
            change = self.services.transfer(fsir, target)
            if change.issues or change.fsir.workload != fsir.workload:
                framework = next(k for k, v in PROFILES.items() if v == target.id)
                out.append(Patch(digest([fsir, target]), fsir_id(change.fsir), framework, target.stack_rev,
                                 "blocked", (), (), (), (), None, ("transfer",), True))
            else:
                out.append(self.services.lower(change.fsir, ctx))
        return out

    def import_receipt(self, receipt: Receipt) -> Result:
        result, ledger = import_pair(self.store, receipt)
        pairs, episodes, receipts = [], [], []
        for entry in ledger:
            real = [self.store.get(k, Receipt) for k in entry["receipts"]]
            predicted = [self.store.get(k, Result) for k in entry["predictions"]]
            eps = [self.store.get(k, Episode) for k in entry["episodes"]]
            episodes.extend(eps)
            receipts.extend(real)
            pairs.extend((v, r) for e, v, r in zip(eps, predicted, real) if e.result.verdict == "pass")
        scope = ("hardware", receipt.context_id)
        knowledge = TrainingKnowledgeConsolidator(self.store).consolidate(episodes, receipts)
        keys = [self.store.put(v) for v in knowledge]
        self.store.write((*scope, "knowledge"), canonical(keys))
        path = self.store.path(*scope, "calibration")
        previous = self.store.get(loads(path.read_bytes()), Calibration) if path.exists() else Calibration("raw", {}, None)
        fitter = Sim2RealCalibrationMemory()
        for v, r in pairs:
            f = self.store.get(r.fsir_id, FSIR)
            topology = self.store.get(r.topology_digest, Topology)
            bucket = make_calibration_bucket(
                arch=topology.arch, stack_rev=r.stack_rev, framework=f.framework,
                topology_digest=r.topology_digest, netlayer="step", kind="e2e",
                engine="mixed", algorithm="mixed", dtype=f.sched.dtype,
                size_bin=size_bucket(sum(op.bytes for op in f.comm.ops)), skew_bin="uniform",
                concurrency=1)
            fitter.register_bucket(r.fsir_id, r.context_id, bucket)
        updated = fitter.fit(pairs, previous)
        if updated != previous:
            self.store.write((*scope, "calibration"), canonical(self.store.put(updated)))
        return result
