"""Unit and integration tests for Carbon B: EvoTrain, ParetoMapElites, LayerMetaAOS, and Memory."""
from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence, Tuple

from autotango.tests.training_fixtures import fake_services, pair, sample_result
from autotango.training.archive import ParetoMapElites, behavior_cell, dominates
from autotango.training.contracts import (
    LAYERS,
    Atom,
    CommIR,
    Edge,
    Edit,
    Episode,
    FSIR,
    GraphIR,
    Group,
    Issue,
    KIR,
    MemorySummary,
    Metrics,
    Node,
    Op,
    Options,
    ParallelIR,
    Plane,
    Point,
    Posterior,
    Profile,
    Query,
    Receipt,
    Resource,
    Result,
    SchedIR,
    Shape,
    Topology,
    VM,
    Workload,
    decode,
    digest,
    encode,
    fsir_id,
)
from autotango.training.credit import LayerMetaAOS
from autotango.training.evolution import EvoTrain, Surrogate, make_genome
from autotango.training.memory import (
    TrainingKnowledgeConsolidator,
    TrainingLTM,
    TrainingSTM,
)
from autotango.training.ports import (
    Archive,
    Budget,
    Calibration,
    Candidate,
    Change,
    Manifest,
    RunContext,
    Simulation,
)
from autotango.training.storage import TrainingStore


def _make_candidate(
    fsir: FSIR,
    operator: str = "init",
    touched: Sequence[str] = (),
    parent_ids: Sequence[str] = (),
    seed: int = 17,
    generation: int = 0,
) -> Candidate:
    genome = make_genome(
        fsir=fsir,
        parent_ids=parent_ids,
        operator=operator,
        touched=touched,  # type: ignore[arg-type]
        seed=seed,
        generation=generation,
    )
    return Candidate(fsir=fsir, genome=genome)


def _make_result(
    cand: Candidate,
    ctx: RunContext,
    metrics: Optional[Metrics],
    level: str = "V1",
    backend: str = "python",
    verdict: str = "pass",
    issues: Tuple[Issue, ...] = (),
    receipt_id: Optional[str] = None,
) -> Result:
    return Result(
        schema="autotango.result.v1",
        run_id=ctx.run_id,
        trial_id=ctx.trial_id,
        genome_id=cand.genome.genome_id,
        fsir_id=fsir_id(cand.fsir),
        context_id=ctx.context_id,
        level=level,  # type: ignore[arg-type]
        backend=backend,  # type: ignore[arg-type]
        verdict=verdict,  # type: ignore[arg-type]
        metrics=metrics if (verdict == "pass" and level != "V0") else None,
        issues=issues,
        trace_id=None,
        receipt_id=receipt_id,
        calibration_id=ctx.calibration.calibration_id if ctx.calibration else None,
        vm=VM("skip", "skip", "skip", (), None),
    )


def _build_moe_fixture(framework: str) -> Tuple[FSIR, RunContext]:
    """Construct realistic MoE FSIR & RunContext for ms_v3_moe (64-rank) or tt_v4_graph (16-rank)."""
    if framework == "mindspeed":
        w = 64
        ep = 4
        dp_shard = 1
        dp_rep = 64
        fsdp = "none"
        mesh = "ms_cp_ep"
        g_mode = "eager"
        g_backend = "none"
        prof_id = "ms_v3_moe"
        topo_id = "a5_64"
        rev = "b2d2e775865c"
        opts = Options(grouped_gemm=True)
    else:
        w = 16
        ep = 4
        dp_shard = 16
        dp_rep = 1
        fsdp = "fsdp2"
        mesh = "tt_expert"
        g_mode = "graph_trainer"
        g_backend = "npugraph_ex"
        prof_id = "tt_v4_graph"
        topo_id = "a5_16"
        rev = "c8990d9ad56f"
        opts = Options(enable_passes=True)

    workload = Workload(
        model="deepseek_moe",
        layers=4,
        hidden=1024,
        heads=16,
        experts=16,
        top_k=2,
        seq_len=512,
        step_tokens=w * 1024,
        useful_flops=w * 500_000,
    )
    sched = SchedIR(
        schedule="serial",
        micro_tokens=512,
        accum=2 if framework == "mindspeed" else 1,
        recompute="full",
        optimizer="adamw",
        dtype="bf16",
        pipeline_stages=((0, 1, 2, 3),),
    )
    if framework != "mindspeed":
        sched = replace(sched, micro_tokens=1024, accum=1)

    ranks = tuple(range(w))
    ep_groups = tuple(
        Group(id=f"ep{idx}", axis="ep", ranks=tuple(range(start, start + ep)))
        for idx, start in enumerate(range(0, w, ep))
    )
    dp_group = Group(id="dp0", axis="dp", ranks=ranks)
    groups = (dp_group,) + ep_groups + (
        (Group(id="dps0", axis="dp_shard", ranks=ranks),) if dp_shard > 1 else ()
    )
    parallel = ParallelIR(
        world_size=w,
        dp_shard=dp_shard,
        dp_replicate=dp_rep,
        tp=1,
        pp=1,
        cp=1,
        ep=ep,
        etp=1,
        fsdp=fsdp,  # type: ignore[arg-type]
        mesh=mesh,  # type: ignore[arg-type]
        rank_order=ranks,
        groups=groups,
    )
    nodes = (
        Node("f_attn", "forward", 0, "compute", "k_attn", "micro", ()),
        Node("c_disp", "forward", 0, "comm", "op_a2a", "micro", ("f_attn",)),
        Node("f_moe", "forward", 0, "compute", "k_moe", "micro", ("c_disp",)),
        Node("b_moe", "backward", 0, "compute", "k_bwd", "micro", ("f_moe",)),
        Node("c_ar", "backward", 0, "comm", "op_ar", "step", ("b_moe",)),
        Node("u_opt", "update", 0, "compute", "k_opt", "step", ("c_ar",)),
    )
    graph = GraphIR(
        mode=g_mode,  # type: ignore[arg-type]
        backend=g_backend,  # type: ignore[arg-type]
        passes=(),
        ep_overlap="off",
        cp_overlap=False,
        nodes=nodes,
    )
    comm = CommIR(
        dispatcher="alltoall",
        ops=(
            Op("op_a2a", "ep0", "alltoall", "bf16", "none", 65536, (), "direct", "AI_CPU", (0,), 1),
            Op("op_ar", "dp0", "allreduce", "bf16", "sum", 131072, (), "ring", "AI_CPU", (1,), 1),
        ),
    )
    kir = (
        KIR("k_attn", "fa_fwd", (), None, 120_000, 32768, 0, ()),
        KIR("k_moe", "grouped_matmul", (), None, 220_000, 65536, 0, ()),
        KIR("k_bwd", "moe_bwd", (), None, 320_000, 65536, 0, ()),
        KIR("k_opt", "adamw_step", (), None, 40_000, 16384, 0, ()),
    )
    edges = (
        Edge("c_disp", "ep0", "binds", "domain"),
        Edge("c_ar", "dp0", "binds", "domain"),
    )
    fsir = FSIR(
        schema="autotango.fsir.v1",
        phase="train",
        framework=framework,  # type: ignore[arg-type]
        revision=rev,
        profile=prof_id,
        topology_id=topo_id,
        workload=workload,
        sched=sched,
        parallel=parallel,
        graph=graph,
        comm=comm,
        kir=kir,
        edges=edges,
        options=opts,
    )
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=topo_id,
        arch="950DT",
        world_size=w,
        hbm_bytes=64 * 1024**3,
        peak_flops_s=400_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=(
            Plane(0, "nd_fullmesh", (8,), 8, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (w // 8, 2), w, 2000, 100_000_000_000, "leaf_uplink", ()),
        ),
    )
    shapes = tuple(Shape(i, 1048576, 1048576, 2097152, 524288, 262144, 512, 512) for i in range(4))
    resources = tuple(Resource(k.op, 16, 32, 0.85, 100, 4096) for k in kir)
    caps = (
        ("moe_overlap", "grouped_gemm", "hccl_adaptive", "dualpipev", "compile")
        if framework == "mindspeed"
        else ("graph_trainer", "npugraph_ex", "deepep", "ep_overlap")
    )
    profile = Profile(
        id=prof_id,
        arch="950DT",
        hardware_id="a5_950dt",
        stack_rev=rev,
        model_digest="deepseek_moe_v1",
        data_bucket="packed_4k",
        optimizer_digest="adamw_bf16",
        precision_policy="bf16_mixed",
        atol=1e-3,
        rtol=1e-3,
        capabilities=caps,
        rules=("work", "mesh", "domain", "adapter"),
        shapes=shapes,
        aic=32,
        aiv=64,
        reserve_bytes=1024 * 1024,
        launch_ns=200,
        resources=resources,
    )
    ctx = RunContext(
        run_id=f"run_{prof_id}",
        trial_id="t0",
        context_id=digest([profile, topo]),
        profile=profile,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=17 if framework == "mindspeed" else 23,
        backend="python",
    )
    return fsir, ctx


class RealisticAnalyticalServices:
    """Deterministic constraint-enforcing and analytical performance service with Store commit verification."""

    def __init__(self, store: Optional[TrainingStore] = None, profile: Optional[Profile] = None, topo: Optional[Topology] = None) -> None:
        self.store = store
        self.profile_key = store.put(profile) if (store and profile) else None
        self.topo_key = store.put(topo) if (store and topo) else None
        self.slots_seen: List[int] = []
        self.validated_trials: List[str] = []
        self.simulated_trials: List[str] = []
        self.recorded_episodes: List[Episode] = []
        self.frozen_generations: List[Tuple[int, Archive]] = []
        self._fsirs_by_trial: Dict[str, FSIR] = {}
        self._retrievals_by_trial: Dict[str, str] = {}
        self._prev_manifest_id: Optional[str] = None
        self._run_id: Optional[str] = None
        self._context_id: Optional[str] = None

    def new_trial(self, ctx: RunContext, slot: int) -> RunContext:
        if slot in self.slots_seen:
            raise AssertionError(f"duplicate slot allocated: {slot}")
        self.slots_seen.append(slot)
        self._run_id = ctx.run_id
        self._context_id = ctx.context_id
        return replace(ctx, trial_id=f"t{slot}")

    def retrieve(self, query: Query, ctx: RunContext):
        ret = fake_services().retrieve(query, ctx)
        if self.store is not None:
            self._retrievals_by_trial[ctx.trial_id] = self.store.put(ret)
        return ret

    def rebuild(self, fsir: FSIR, dirty: Sequence[str], ctx: RunContext) -> Change:
        _ = ctx
        return Change(fsir=fsir, parent_ids=(), operator="rebuild", touched=tuple(dirty))  # type: ignore[arg-type]

    def transfer(self, fsir: FSIR, target: Profile) -> Change:
        target_fw = "torchtitan_npu" if "tt" in target.id else "mindspeed"
        moved = replace(fsir, framework=target_fw, profile=target.id, revision=target.stack_rev)  # type: ignore[arg-type]
        return Change(fsir=moved, parent_ids=(), operator="transfer", touched=("parallel", "graph"))

    def lower(self, fsir: FSIR, ctx: RunContext):
        return fake_services().lower(fsir, ctx)

    def validate(self, candidate: Candidate, ctx: RunContext) -> Result:
        self.validated_trials.append(ctx.trial_id)
        self._fsirs_by_trial[ctx.trial_id] = candidate.fsir
        f = candidate.fsir
        issues: List[Issue] = []

        dp = f.parallel.dp_shard * f.parallel.dp_replicate
        if f.parallel.world_size != dp * f.parallel.tp * f.parallel.pp * f.parallel.cp:
            issues.append(Issue("WORLD_SIZE", "parallel", "work", (f.profile,), (), "LL-TRAIN-001"))
        if f.workload.step_tokens != f.sched.micro_tokens * dp * f.sched.accum:
            issues.append(Issue("COUNT_MISMATCH", "sched", "work", ("step_tokens",), (), None))
        if f.workload.experts == 0 and f.parallel.ep > 1:
            issues.append(Issue("GROUP_MISMATCH", "parallel", "work", ("ep",), (), None))
        if f.workload.experts > 0 and f.workload.experts % f.parallel.ep != 0:
            issues.append(Issue("GROUP_MISMATCH", "parallel", "mesh", ("ep",), (), "LL-TRAIN-001"))

        if f.framework == "mindspeed":
            if f.options.moe_mc2 and f.options.moe_overlap:
                issues.append(Issue("CAPABILITY", "comm", "mc2_overlap_conflict", ("moe_mc2",), (), None))
            if f.options.tp_mc2 and (f.parallel.tp <= 1 or not f.options.sequence_parallel):
                issues.append(Issue("CAPABILITY", "comm", "tp_mc2_requires_sp", ("tp_mc2",), (), None))
            if (dp * f.parallel.cp) % f.parallel.ep != 0:
                issues.append(Issue("GROUP_MISMATCH", "parallel", "ms_ep_div", ("ep",), (), None))
        else:
            if f.comm.dispatcher == "moonep" and f.options.dispatch_quant:
                issues.append(Issue("CAPABILITY", "comm", "moonep_bf16_only", ("moonep",), (), None))
            if f.comm.dispatcher == "hmc" and f.graph.ep_overlap != "off":
                issues.append(Issue("CAPABILITY", "graph", "hmc_no_ext_overlap", ("hmc",), (), None))
            if f.graph.ep_overlap == "auto" and f.options.precompiled:
                issues.append(Issue("CAPABILITY", "graph", "auto_no_precompiled", ("precompiled",), (), None))
            if f.parallel.tp == 1 and f.parallel.cp == 1 and f.parallel.dp_shard % f.parallel.ep != 0:
                issues.append(Issue("GROUP_MISMATCH", "parallel", "tt_ep_div", ("ep",), (), None))

        verdict = "reject" if issues else "pass"
        return _make_result(
            candidate,
            ctx,
            metrics=None,
            level="V0",
            backend="static",
            verdict=verdict,
            issues=tuple(issues),
        )

    def simulate(self, candidate: Candidate, ctx: RunContext) -> Simulation:
        if ctx.trial_id not in self.validated_trials:
            raise AssertionError(f"simulate called before validate on {ctx.trial_id}")
        self.simulated_trials.append(ctx.trial_id)
        f = candidate.fsir

        recomp_factor = {"none": 1.0, "selective": 1.14, "full": 1.32}[f.sched.recompute]
        act_mem_factor = {"none": 1.0, "selective": 0.68, "full": 0.45}[f.sched.recompute]

        kir_compute_ns = sum(k.flops for k in f.kir) * recomp_factor / 100.0
        kir_mem_ns = sum(k.hbm_bytes for k in f.kir) * recomp_factor / 20.0
        compute_ns = max(kir_compute_ns, kir_mem_ns) + 12.0 * f.sched.accum

        comm_ns = 0.0
        for op in f.comm.ops:
            eng_mult = {"CCU_MS": 0.68, "CCU_SCHED": 0.72, "AIV": 0.84, "AI_CPU": 1.15}[op.engine]
            algo_mult = {"hd": 0.78, "hierarchical": 0.75, "mesh": 0.82, "direct": 0.86, "ring": 1.0}[op.algorithm]
            chunk_mult = 1.0 / (1.0 + 0.14 * min(3, max(1, op.chunks).bit_length() - 1))
            plane_mult = 0.85 if op.netlayers == (0,) else 1.0
            ep_scale = (4.0 / max(1.0, float(f.parallel.ep))) ** 0.15 if op.kind == "alltoall" else 1.0
            comm_ns += (50.0 + op.bytes / 120.0) * eng_mult * algo_mult * chunk_mult * plane_mult * ep_scale

        overlap_mult = 0.92
        if f.graph.ep_overlap == "auto":
            overlap_mult = 0.42
        elif f.graph.ep_overlap == "fixed" or f.options.moe_overlap:
            overlap_mult = 0.54
        elif f.options.dw_detach:
            overlap_mult = 0.82

        exposed_comm = comm_ns * overlap_mult
        pp = f.parallel.pp
        bubble_ratio = (float(pp - 1) / float(pp - 1 + f.sched.accum)) * 0.5 if pp > 1 else 0.0
        step_ns = max(10, int(round((compute_ns + exposed_comm) / (1.0 - 0.4 * bubble_ratio))))
        mfu = min(0.95, max(0.05, float(f.workload.useful_flops) / float(f.parallel.world_size * 100 * step_ns)))
        comm_ratio = min(0.95, max(0.01, exposed_comm / float(step_ns)))

        shard_div = max(1, f.parallel.dp_shard * f.parallel.tp * f.parallel.pp)
        base_param_bytes = sum(k.hbm_bytes for k in f.kir) * 4 // shard_div
        act_bytes = int(sum(k.hbm_bytes for k in f.kir) * 2 * act_mem_factor / max(1, f.sched.accum))
        ws_bytes = sum(k.workspace_bytes for k in f.kir)
        peak_hbm = max(64, base_param_bytes + act_bytes + ws_bytes)

        metrics = Metrics(
            mfu=mfu,
            step_ns=step_ns,
            peak_hbm_bytes=peak_hbm,
            bubble_ratio=bubble_ratio,
            comm_exposed_ratio=comm_ratio,
        )
        res = _make_result(candidate, ctx, metrics=metrics, level="V1", backend="python", verdict="pass")
        return Simulation(result=res, events=())

    def record(self, episode: Episode) -> None:
        self.recorded_episodes.append(episode)
        if self.store is not None:
            f = self._fsirs_by_trial[episode.trial_id]
            self.store.put(f)
            self.store.put(episode)

    def freeze(self, generation: int, archive: Archive) -> None:
        self.frozen_generations.append((generation, archive))
        if self.store is not None and self.profile_key and self.topo_key and self.recorded_episodes:
            episodes_map = {ep.trial_id: self.store.put(ep) for ep in self.recorded_episodes}
            fsirs_map = {
                ep.trial_id: self.store.put(self._fsirs_by_trial[ep.trial_id])
                for ep in self.recorded_episodes
            }
            ret_map = {
                t_id: r_key
                for t_id, r_key in self._retrievals_by_trial.items()
                if t_id in episodes_map
            }
            selected = archive.frontier[0].trial_id if archive.frontier else self.recorded_episodes[0].trial_id
            manifest = Manifest(
                schema="autotango.run.v1",
                run_id=self._run_id or "run",
                generation=generation,
                context_id=self._context_id or "ctx",
                previous_id=self._prev_manifest_id,
                profile_id=self.profile_key,
                topology_id=self.topo_key,
                selected_trial=selected,
                episodes=episodes_map,
                fsirs=fsirs_map,
                traces={},
                retrievals=ret_map,
                patches={},
                frontier=archive.frontier,
                credits=archive.credits,
                agents=(),
                memory=MemorySummary(
                    episodes=len(episodes_map),
                    lessons=0,
                    virtual_drafts=0,
                    maturity={"L0": 0, "L1": 0, "L2": 0, "L3": 0, "L4": 0},
                    calibration_id="raw",
                    holdout_mape=None,
                ),
                knowledge=(),
            )
            self._prev_manifest_id = self.store.commit(manifest.run_id, generation, manifest)


class TestArchiveAndDominance(unittest.TestCase):
    def test_five_dimensional_mutual_nondominance_and_equal_dedup(self) -> None:
        base_fsir, ctx = pair()
        # 5 extreme points, each strictly best on one objective
        five_metrics = [
            Metrics(0.85, 120, 2000, 0.20, 0.25),  # best mfu
            Metrics(0.60, 70, 2000, 0.20, 0.25),   # best step_ns
            Metrics(0.60, 120, 500, 0.20, 0.25),   # best peak_hbm_bytes
            Metrics(0.60, 120, 2000, 0.01, 0.25),  # best bubble_ratio
            Metrics(0.60, 120, 2000, 0.20, 0.02),  # best comm_exposed_ratio
        ]
        for i, ma in enumerate(five_metrics):
            self.assertFalse(dominates(ma, ma))
            for j, mb in enumerate(five_metrics):
                if i != j:
                    self.assertFalse(dominates(ma, mb))

        pme = ParetoMapElites(seed=17)
        cands: List[Tuple[Candidate, Result]] = []
        for idx, m in enumerate(five_metrics):
            f_i = replace(
                base_fsir,
                comm=replace(
                    base_fsir.comm,
                    ops=(replace(base_fsir.comm.ops[0], bytes=100 + idx * 8),),
                ),
            )
            c_i = _make_candidate(f_i, operator="comm_engine_algo", touched=("comm",), generation=1)
            r_i = _make_result(c_i, replace(ctx, trial_id=f"t{idx + 1}"), m)
            cands.append((c_i, r_i))
            gain = pme.insert(c_i, r_i)
            self.assertGreaterEqual(gain, 0.0)

        snap = pme.snapshot()
        self.assertIsInstance(snap.frontier, tuple)
        self.assertEqual(len(snap.frontier), 5)

        # Equal-metrics candidate with different fsir_id deduplicated deterministically by min fsir_id
        dup_fsir = replace(
            base_fsir,
            comm=replace(base_fsir.comm, ops=(replace(base_fsir.comm.ops[0], bytes=999),)),
        )
        dup_cand = _make_candidate(dup_fsir, operator="comm_engine_algo", touched=("comm",), generation=2)
        dup_res = _make_result(dup_cand, replace(ctx, trial_id="t99"), five_metrics[0])
        gain_dup = pme.insert(dup_cand, dup_res)
        self.assertEqual(gain_dup, 0.0)
        snap_after = pme.snapshot()
        self.assertEqual(len(snap_after.frontier), 5)
        expected_keep = min(fsir_id(cands[0][0].fsir), fsir_id(dup_fsir))
        kept_for_m0 = [p.fsir_id for p in snap_after.frontier if p.metrics == five_metrics[0]]
        self.assertEqual(kept_for_m0, [expected_keep])

    def test_cell_capacity_crowding_and_order_invariance(self) -> None:
        base_fsir, ctx = pair()
        items: List[Tuple[Candidate, Result]] = []
        # Create 12 mutually non-dominated points in the SAME cell ("0", "0", "eager", "none")
        for idx in range(12):
            f_i = replace(
                base_fsir,
                comm=replace(
                    base_fsir.comm,
                    ops=(replace(base_fsir.comm.ops[0], bytes=128 + idx * 16),),
                ),
            )
            c_i = _make_candidate(f_i, operator="comm_chunks_plane", touched=("comm",), generation=1)
            # Trade step_ns down vs peak_hbm_bytes up so all 12 are mutually non-dominated
            m_i = Metrics(
                mfu=0.50 + idx * 0.02,
                step_ns=80 + idx * 5,
                peak_hbm_bytes=10_000 - idx * 500,
                bubble_ratio=0.0,
                comm_exposed_ratio=0.30 - idx * 0.01,
            )
            r_i = _make_result(c_i, replace(ctx, trial_id=f"t{idx + 1}"), m_i)
            items.append((c_i, r_i))

        pme_forward = ParetoMapElites(seed=42)
        for cand, res in items:
            pme_forward.insert(cand, res)

        shuffled = list(items)
        random.Random(999).shuffle(shuffled)
        pme_shuffled = ParetoMapElites(seed=42)
        for cand, res in shuffled:
            pme_shuffled.insert(cand, res)

        snap_a = pme_forward.snapshot()
        snap_b = pme_shuffled.snapshot()
        cell = behavior_cell(base_fsir)
        self.assertEqual(cell, ("0", "0", "eager", "none"))
        self.assertEqual(len(snap_a.cells[cell]), 8)
        self.assertEqual(len(snap_a.frontier), 12)
        self.assertEqual(snap_a.frontier, snap_b.frontier)
        self.assertEqual(snap_a.cells, snap_b.cells)

    def test_evidence_level_isolation_and_calibration_invalidation(self) -> None:
        base_fsir, ctx = pair()
        pme = ParetoMapElites(seed=7)

        # Insert V2 measured result
        c_v2 = _make_candidate(base_fsir, operator="init", generation=0)
        r_v2 = _make_result(
            c_v2,
            replace(ctx, trial_id="t_v2"),
            Metrics(0.55, 110, 4096, 0.0, 0.25),
            level="V2",
            backend="npu",
            receipt_id="rcpt_v2_base",
        )
        self.assertGreater(pme.insert(c_v2, r_v2), 0.0)

        # Insert optimistic V1 virtual result that numerically "dominates" V2
        f_v1 = replace(base_fsir, sched=replace(base_fsir.sched, recompute="selective"))
        c_v1 = _make_candidate(f_v1, operator="sched_recompute", touched=("sched",), generation=1)
        r_v1 = _make_result(
            c_v1,
            replace(ctx, trial_id="t_v1"),
            Metrics(0.90, 50, 1024, 0.0, 0.05),
            level="V1",
            backend="python",
        )
        self.assertGreater(pme.insert(c_v1, r_v1), 0.0)

        # V0 and rejected results must never enter frontier
        r_v0 = _make_result(c_v1, replace(ctx, trial_id="t_v0"), None, level="V0", backend="static")
        self.assertEqual(pme.insert(c_v1, r_v0), 0.0)

        # V2 measured frontier must remain intact and isolated from V1 virtual candidate
        v2_snap = pme.snapshot(level="V2")
        self.assertEqual(len(v2_snap.frontier), 1)
        self.assertEqual(v2_snap.frontier[0].trial_id, "t_v2")
        combined = pme.snapshot()
        self.assertEqual({p.level for p in combined.frontier}, {"V1", "V2"})

        # Calibration update invalidates V1 virtual predictions while keeping V2 immutable
        pme.invalidate_virtual(calibration_id="cal_v2")
        self.assertEqual(len(pme.snapshot(level="V1").frontier), 0)
        self.assertEqual(len(pme.snapshot(level="V2").frontier), 1)


class TestLayerMetaAOSCredit(unittest.TestCase):
    def test_untried_priority_reward_conservation_and_idempotent_replay(self) -> None:
        base_fsir, ctx = pair()
        aos = LayerMetaAOS(exploration_c=0.5)
        rng = random.Random(17)
        ops = ["op_sched", "op_comm", "op_joint"]

        # Untried operators selected before any repeat
        picked = {aos.choose("tiny:mindspeed:V1", ops, rng) for _ in range(3)}
        # Record after each pull to verify exact untried-first behavior
        aos2 = LayerMetaAOS(exploration_c=0.5)
        seen_ops: List[str] = []
        for idx in range(3):
            chosen = aos2.choose("tiny:mindspeed:V1", ops, rng)
            self.assertNotIn(chosen, seen_ops)
            seen_ops.append(chosen)
            cand = _make_candidate(base_fsir, operator=chosen, touched=("sched",), seed=idx, generation=1)
            res = _make_result(cand, replace(ctx, trial_id=f"u{idx}"), Metrics(0.6, 90, 100, 0.0, 0.2))
            aos2.record(cand.genome, res, 0.01 * idx, {}, scope="tiny:mindspeed:V1")
        _ = picked

        # Multi-layer ablation conservation: sum across touched layers == gain
        c_ablate = _make_candidate(
            base_fsir,
            operator="op_joint",
            touched=("parallel", "graph", "comm"),
            seed=11,
            generation=2,
        )
        r_ablate = _make_result(c_ablate, replace(ctx, trial_id="t_ablate"), Metrics(0.75, 72, 100, 0.0, 0.12))
        gain = 0.37
        credits = aos.record(
            c_ablate.genome,
            r_ablate,
            gain,
            {"parallel": 0.20, "graph": 0.10, "comm": 0.10},
            scope="tiny:mindspeed:V1",
        )
        self.assertAlmostEqual(sum(c.reward_sum for c in credits), gain, places=12)
        self.assertTrue(all(c.method == "ablation" for c in credits))

        # Replay of identical trial_id must NOT double-add reward or trials
        credits_replay = aos.record(
            c_ablate.genome,
            r_ablate,
            gain,
            {"parallel": 0.20, "graph": 0.10, "comm": 0.10},
            scope="tiny:mindspeed:V1",
        )
        self.assertAlmostEqual(sum(c.reward_sum for c in credits_replay), gain, places=12)
        self.assertTrue(all(c.trials == 1 for c in credits_replay))

        # Illegal undo (missing layer in ablations) falls back to "equal" while conserving reward
        c_eq = _make_candidate(
            base_fsir,
            operator="op_eq",
            touched=("sched", "kir"),
            seed=12,
            generation=3,
        )
        r_eq = _make_result(c_eq, replace(ctx, trial_id="t_eq"), Metrics(0.78, 68, 90, 0.0, 0.10))
        credits_eq = aos.record(c_eq.genome, r_eq, 0.24, {"sched": 0.15}, scope="tiny:mindspeed:V1")
        eq_entries = [c for c in credits_eq if c.operator == "op_eq"]
        self.assertEqual(len(eq_entries), 2)
        self.assertTrue(all(c.method == "equal" for c in eq_entries))
        self.assertAlmostEqual(sum(c.reward_sum for c in eq_entries), 0.24, places=12)

        # Rejects record feasibility only (0.0 reward, never negative penalty)
        c_rej = _make_candidate(base_fsir, operator="op_bad", touched=("comm",), seed=13, generation=4)
        r_rej = _make_result(
            c_rej,
            replace(ctx, trial_id="t_rej"),
            None,
            level="V0",
            backend="static",
            verdict="reject",
            issues=(Issue("CAPABILITY", "comm", "mc2", ("ar",), (), None),),
        )
        aos.record(c_rej.genome, r_rej, 0.99, {}, scope="tiny:mindspeed:V0")
        v0_creds = aos.credits(level="V0")
        self.assertEqual(len(v0_creds), 1)
        self.assertEqual(v0_creds[0].rejects, 1)
        self.assertEqual(v0_creds[0].wins, 0)
        self.assertEqual(v0_creds[0].reward_sum, 0.0)


class TestMemoryAndConsolidator(unittest.TestCase):
    def test_stm_rolling_window_taboo_and_conflict_rejection(self) -> None:
        base_fsir, ctx = pair()
        stm = TrainingSTM(capacity=64)
        c0 = _make_candidate(base_fsir)
        iss = Issue("CAPABILITY", "comm", "mc2_conflict", ("ar",), (0, 1), "LL-TRAIN-001")
        r_fail = _make_result(
            c0,
            replace(ctx, trial_id="t_fail"),
            None,
            level="V0",
            backend="static",
            verdict="reject",
            issues=(iss,),
        )
        ep_fail = Episode("t_fail", ctx.run_id, c0.genome, r_fail, None, (), ("LL-TRAIN-001",), 0.0)
        stm.record(ep_fail)
        # Idempotent exact re-record
        stm.record(ep_fail)
        self.assertTrue(stm.is_taboo(r_fail.fsir_id, ctx.context_id, "mc2_conflict"))
        self.assertFalse(stm.is_taboo(r_fail.fsir_id, ctx.context_id, "other_rule"))

        # Conflicting content on same trial_id raises ValueError
        conflicting = replace(ep_fail, reward=0.5)
        with self.assertRaises(ValueError):
            stm.record(conflicting)

        # Capacity capped at 64
        for idx in range(70):
            t_id = f"t_cap_{idx}"
            r_i = _make_result(c0, replace(ctx, trial_id=t_id), Metrics(0.6, 90, 0, 0.0, 0.2))
            stm.record(Episode(t_id, ctx.run_id, c0.genome, r_i, None, (), (), 0.0))
        self.assertEqual(len(stm.recent()), 64)

    def test_ltm_virtual_measured_partition_and_store_lookup_minimal_edits(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            base_fsir, ctx = pair()
            store.put(base_fsir)

            # Baseline episode
            c_base = _make_candidate(base_fsir, operator="init", generation=0)
            r_base = _make_result(c_base, replace(ctx, trial_id="t0"), Metrics(0.55, 90, 1000, 0.0, 0.22))
            ep_base = Episode("t0", ctx.run_id, c_base.genome, r_base, None, (), (), 0.0)

            # Distinct Configuration 1: changes comm.allreduce.engine -> CCU_SCHED
            f_win1 = replace(
                base_fsir,
                comm=replace(base_fsir.comm, ops=(replace(base_fsir.comm.ops[0], engine="CCU_SCHED"),)),
            )
            store.put(f_win1)
            c_win1 = _make_candidate(f_win1, operator="comm_engine_algo", touched=("comm",), parent_ids=(c_base.genome.genome_id,), generation=1)
            r_win1 = _make_result(c_win1, replace(ctx, trial_id="t1"), Metrics(0.72, 72, 1000, 0.0, 0.14))
            ep_win1 = Episode("t1", ctx.run_id, c_win1.genome, r_win1, "t0", (), (), 0.12)

            # Duplicate replay of exact same fsir_id f_win1 (must NOT inflate alone to L1_PATTERN)
            c_dup = _make_candidate(f_win1, operator="comm_engine_algo", touched=("comm",), parent_ids=(c_base.genome.genome_id,), seed=99, generation=2)
            r_dup = _make_result(c_dup, replace(ctx, trial_id="t1_dup"), Metrics(0.72, 72, 1000, 0.0, 0.14))
            ep_dup = Episode("t1_dup", ctx.run_id, c_dup.genome, r_dup, "t0", (), (), 0.0)

            # Consolidate with only 1 distinct winning configuration (+ its duplicate) -> stays L0_EPISODE
            consolidator = TrainingKnowledgeConsolidator(store=store)
            atoms_1, posts_1, _ = consolidator.consolidate([ep_base, ep_win1, ep_dup], [])
            self.assertEqual(len(atoms_1), 1)
            self.assertTrue(atoms_1[0].atom_id.startswith("FSIR-RSI-"))
            self.assertEqual(atoms_1[0].edits, (Edit("comm.allreduce.engine", "AI_CPU", "CCU_SCHED"),))
            self.assertEqual(posts_1[0].trials, 1)
            self.assertEqual(posts_1[0].maturity, "L0_EPISODE")

            # Distinct Configuration 2: f_win1 + sched.recompute="selective" (also wins!)
            f_win2 = replace(f_win1, sched=replace(f_win1.sched, recompute="selective"))
            store.put(f_win2)
            c_win2 = _make_candidate(
                f_win2,
                operator="sched_recompute",
                touched=("sched",),
                parent_ids=(c_win1.genome.genome_id,),
                generation=2,
            )
            r_win2 = _make_result(c_win2, replace(ctx, trial_id="t2"), Metrics(0.70, 75, 680, 0.0, 0.15))
            ep_win2 = Episode("t2", ctx.run_id, c_win2.genome, r_win2, "t0", (), (), 0.08)

            # Consolidate across 2 distinct winning configurations sharing comm.allreduce.engine=CCU_SCHED
            atoms_2, posts_2, _ = consolidator.consolidate([ep_base, ep_win1, ep_dup, ep_win2], [])
            v_drafts = consolidator.virtual_drafts()
            self.assertEqual(len(v_drafts), 1)
            self.assertEqual(v_drafts[0].edits, (Edit("comm.allreduce.engine", "AI_CPU", "CCU_SCHED"),))
            self.assertIn("partition.virtual", v_drafts[0].applies)
            self.assertIn("virtual_draft", v_drafts[0].triggers)

            p_map = {p.atom_id: p for p in posts_2}
            self.assertEqual(p_map[v_drafts[0].atom_id].maturity, "L1_PATTERN")
            self.assertEqual(p_map[v_drafts[0].atom_id].trials, 2)
            self.assertEqual(p_map[v_drafts[0].atom_id].wins, 2)

            # Verify wire decoding of consolidated Atom & Posterior
            for a in atoms_2:
                self.assertEqual(decode(Atom, encode(a)), a)
            for p in posts_2:
                self.assertEqual(decode(Posterior, encode(p)), p)

            # LTM partition check: NPU backend does not recall virtual episodes as measured
            ltm = TrainingLTM(store=store)
            ltm.record(ep_win1, fsir=f_win1)
            q = Query("mindspeed", "synthetic2", "comm", ("comm_engine_algo",), (), (), 5)
            self.assertEqual(len(ltm.recall(q, ctx)), 1)
            self.assertEqual(len(ltm.recall(q, replace(ctx, backend="npu"))), 0)

    def test_virtual_cap_duplicate_receipt_rejection_l3_promotion_and_negative_revocation(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            base_fsir, ctx = pair()
            store.put(base_fsir)
            c_base = _make_candidate(base_fsir)
            ep_base = Episode(
                "t0",
                ctx.run_id,
                c_base.genome,
                _make_result(c_base, replace(ctx, trial_id="t0"), Metrics(0.50, 100, 2000, 0.0, 0.25)),
                None,
                (),
                (),
                0.0,
            )

            # 10 distinct V1 virtual winning configs must STILL cap at L1_PATTERN (never L2 or L3)
            v1_eps: List[Episode] = [ep_base]
            for idx in range(10):
                f_v = replace(
                    base_fsir,
                    comm=replace(
                        base_fsir.comm,
                        ops=(replace(base_fsir.comm.ops[0], engine="CCU_MS", bytes=100 + idx * 4),),
                    ),
                )
                store.put(f_v)
                c_v = _make_candidate(f_v, operator="comm_engine_algo", touched=("comm",), seed=idx, generation=1)
                r_v = _make_result(c_v, replace(ctx, trial_id=f"tv_{idx}"), Metrics(0.75, 70, 1800, 0.0, 0.12))
                v1_eps.append(Episode(f"tv_{idx}", ctx.run_id, c_v.genome, r_v, "t0", (), (), 0.1))

            cons = TrainingKnowledgeConsolidator(store=store)
            _, v1_posts, _ = cons.consolidate(v1_eps, [])
            self.assertTrue(all(p.maturity in ("L0_EPISODE", "L1_PATTERN") for p in v1_posts))
            self.assertTrue(any(p.maturity == "L1_PATTERN" for p in v1_posts))

            # Duplicate receipts (reusing evidence_digest under distinct receipt_ids) must be rejected
            dup_eps: List[Episode] = []
            dup_receipts: List[Receipt] = []
            for idx in range(6):
                f_m = replace(
                    base_fsir,
                    comm=replace(
                        base_fsir.comm,
                        ops=(replace(base_fsir.comm.ops[0], engine="CCU_SCHED", bytes=100 + idx * 4),),
                    ),
                )
                store.put(f_m)
                c_m = _make_candidate(f_m, operator="comm_engine_algo", touched=("comm",), seed=idx, generation=1)
                rcpt_id = f"rcpt_dup_{idx}"
                r_m = _make_result(
                    c_m,
                    replace(ctx, trial_id=f"tm_dup_{idx}"),
                    Metrics(0.78, 68, 1800, 0.0, 0.10),
                    level="V2",
                    backend="npu",
                    receipt_id=rcpt_id,
                )
                dup_eps.append(Episode(f"tm_dup_{idx}", ctx.run_id, c_m.genome, r_m, None, (), (), 0.15))
                dup_receipts.append(
                    Receipt(
                        receipt_id=rcpt_id,
                        fsir_id=r_m.fsir_id,
                        context_id=ctx.context_id,
                        level="V2",
                        baseline_id=None,
                        family_id=f"fam_{idx % 2}",
                        stack_rev=base_fsir.revision,
                        topology_digest="topo_d",
                        independent=True,
                        numeric_ok=True,
                        effective_patch_id="p1",
                        active_hooks=(),
                        samples=(Metrics(0.78, 68, 1800, 0.0, 0.10),),
                        evidence_digest="SAME_EVIDENCE_DIGEST",
                    )
                )
            _, dup_posts, _ = cons.consolidate(dup_eps, dup_receipts)
            self.assertTrue(all(p.trials == 1 and p.maturity == "L0_EPISODE" for p in dup_posts))

            # 6 independent V2 receipts with unique evidence_digests across 2 workloads reach L3_VALIDATED
            m_base_metrics = Metrics(0.50, 100, 2000, 0.0, 0.25)
            r_m_base = _make_result(
                c_base,
                replace(ctx, trial_id="tm_base"),
                m_base_metrics,
                level="V2",
                backend="npu",
                receipt_id="rcpt_base",
            )
            ep_m_base = Episode("tm_base", ctx.run_id, c_base.genome, r_m_base, None, (), (), 0.0)
            rcpt_m_base = Receipt(
                receipt_id="rcpt_base",
                fsir_id=r_m_base.fsir_id,
                context_id=ctx.context_id,
                level="V2",
                baseline_id=None,
                family_id="workload_family_0",
                stack_rev=base_fsir.revision,
                topology_digest="topo_d",
                independent=True,
                numeric_ok=True,
                effective_patch_id="patch_base",
                active_hooks=(),
                samples=(m_base_metrics,),
                evidence_digest="unique_evidence_base",
            )
            l3_eps: List[Episode] = [ep_m_base]
            l3_receipts: List[Receipt] = [rcpt_m_base]
            for idx in range(6):
                f_m = replace(
                    base_fsir,
                    comm=replace(
                        base_fsir.comm,
                        ops=(replace(base_fsir.comm.ops[0], engine="CCU_SCHED", bytes=200 + idx * 8),),
                    ),
                )
                store.put(f_m)
                c_m = _make_candidate(f_m, operator="comm_engine_algo", touched=("comm",), seed=idx, generation=1)
                rcpt_id = f"rcpt_ok_{idx}"
                m_win = Metrics(0.80, 66, 1700, 0.0, 0.10)
                r_m = _make_result(
                    c_m,
                    replace(ctx, trial_id=f"tm_ok_{idx}"),
                    m_win,
                    level="V2",
                    backend="npu",
                    receipt_id=rcpt_id,
                )
                l3_eps.append(Episode(f"tm_ok_{idx}", ctx.run_id, c_m.genome, r_m, "tm_base", (), (), 0.20))
                l3_receipts.append(
                    Receipt(
                        receipt_id=rcpt_id,
                        fsir_id=r_m.fsir_id,
                        context_id=ctx.context_id,
                        level="V2",
                        baseline_id="tm_base",
                        family_id=f"workload_family_{idx % 2}",
                        stack_rev=base_fsir.revision,
                        topology_digest="topo_d",
                        independent=True,
                        numeric_ok=True,
                        effective_patch_id=f"patch_{idx}",
                        active_hooks=(),
                        samples=(m_win,),
                        evidence_digest=f"unique_evidence_{idx}",
                    )
                )
            atoms_l3, posts_l3, _ = cons.consolidate(l3_eps, l3_receipts)
            self.assertTrue(any(p.maturity == "L3_VALIDATED" for p in posts_l3))

            # Feedback into mock HGR in measured-only mode excludes virtual atoms
            refreshed: List[Tuple[List[Atom], List[Posterior]]] = []

            class DummyHGR:
                def refresh(self, a_list, p_list):
                    refreshed.append((list(a_list), list(p_list)))

            cons.feedback(DummyHGR(), include_virtual=False)
            self.assertEqual(len(refreshed), 1)
            self.assertTrue(all("partition.measured" in a.applies for a in refreshed[0][0]))
            _ = atoms_l3

            # Negative numerical receipt (numeric_ok=False) immediately revokes atom to L0_EPISODE and emits Lesson
            bad_f = replace(
                base_fsir,
                comm=replace(base_fsir.comm, ops=(replace(base_fsir.comm.ops[0], engine="CCU_SCHED", bytes=999),)),
            )
            store.put(bad_f)
            bad_c = _make_candidate(bad_f, operator="comm_engine_algo", touched=("comm",), seed=77, generation=2)
            bad_r = _make_result(
                bad_c,
                replace(ctx, trial_id="tm_bad"),
                Metrics(0.85, 60, 1700, 0.0, 0.08),
                level="V2",
                backend="npu",
                receipt_id="rcpt_bad",
            )
            bad_ep = Episode("tm_bad", ctx.run_id, bad_c.genome, bad_r, None, (), (), 0.0)
            bad_rcpt = Receipt(
                receipt_id="rcpt_bad",
                fsir_id=bad_r.fsir_id,
                context_id=ctx.context_id,
                level="V2",
                baseline_id=None,
                family_id="workload_family_0",
                stack_rev=base_fsir.revision,
                topology_digest="topo_d",
                independent=True,
                numeric_ok=False,
                effective_patch_id="patch_bad",
                active_hooks=(),
                samples=(Metrics(0.85, 60, 1700, 0.0, 0.08),),
                evidence_digest="unique_evidence_bad",
            )
            atoms_rev, posts_rev, lessons_rev = cons.consolidate(l3_eps + [bad_ep], l3_receipts + [bad_rcpt])
            self.assertTrue(all(p.maturity == "L0_EPISODE" and p.wins == 0 for p in posts_rev))
            self.assertTrue(any("revoked_numeric_failure" in a.negatives for a in atoms_rev))
            self.assertTrue(any(l.lesson_id.startswith("LL-TRAIN-") for l in lessons_rev))


class TestSurrogateAndEvoTrain(unittest.TestCase):
    def test_surrogate_retains_novel_cell_in_cold_and_warm_modes(self) -> None:
        fsir_moe, _ = _build_moe_fixture("mindspeed")
        sur = Surrogate(cold_start_threshold=12, neighbors=5, exploration_ratio=0.20)
        known_cell = behavior_cell(fsir_moe)
        sur.mark_cell(known_cell)

        # 10 candidates in known cell (ep=4 -> ep_bin="2") + 1 candidate in novel cell (ep=8 -> ep_bin="3")
        pool: List[Candidate] = []
        for idx in range(10):
            f_k = replace(
                fsir_moe,
                comm=replace(
                    fsir_moe.comm,
                    ops=(
                        replace(fsir_moe.comm.ops[0], bytes=32768 + idx * 1024),
                        fsir_moe.comm.ops[1],
                    ),
                ),
            )
            pool.append(_make_candidate(f_k, operator="comm_engine_algo", touched=("comm",), seed=idx, generation=1))

        f_novel = replace(fsir_moe, parallel=replace(fsir_moe.parallel, ep=8))
        c_novel = _make_candidate(f_novel, operator="parallel_ep_scale", touched=("parallel",), seed=99, generation=1)
        self.assertNotEqual(behavior_cell(f_novel), known_cell)
        pool.append(c_novel)

        # Cold-start (<12 observations) must keep novel cell
        picked_cold = sur.select(pool, 5, random.Random(17))
        self.assertEqual(len(picked_cold), 5)
        self.assertIn(fsir_id(c_novel.fsir), {fsir_id(c.fsir) for c in picked_cold})

        # Warm mode (>=12 observations in known cell) must also keep novel cell
        for idx in range(14):
            f_obs = replace(
                fsir_moe,
                comm=replace(
                    fsir_moe.comm,
                    ops=(
                        replace(fsir_moe.comm.ops[0], bytes=16384 + idx * 512),
                        fsir_moe.comm.ops[1],
                    ),
                ),
            )
            sur.observe(f_obs, Metrics(0.75, 4000 + idx * 10, 800_000, 0.0, 0.15))
        self.assertGreaterEqual(sur.sample_count, 12)
        picked_warm = sur.select(pool, 5, random.Random(23))
        self.assertEqual(len(picked_warm), 5)
        self.assertIn(fsir_id(c_novel.fsir), {fsir_id(c.fsir) for c in picked_warm})

    def test_default_5x16_runs_across_profiles_store_persistence_and_all_five_layers(self) -> None:
        for fw in ("mindspeed", "torchtitan_npu"):
            with self.subTest(framework=fw), TemporaryDirectory() as tmp:
                store = TrainingStore(Path(tmp))
                init_fsir, ctx = _build_moe_fixture(fw)
                init_cand = _make_candidate(init_fsir, operator="init", generation=0, seed=ctx.seed)
                svc = RealisticAnalyticalServices(store=store, profile=ctx.profile, topo=ctx.topology)
                budget = Budget(generations=5, proposals=16, replays=8, patience=5)

                evo = EvoTrain(services=svc, budget=budget, seed=ctx.seed, store=store)
                archive = evo.run(init_cand, ctx)

                # 1. Baseline slot 0 and globally distinct monotonically increasing slots
                self.assertEqual(svc.slots_seen[0], 0)
                self.assertEqual(len(svc.slots_seen), len(set(svc.slots_seen)))
                self.assertEqual(svc.slots_seen, list(range(len(svc.slots_seen))))

                # 2. Validate called before simulate for EVERY candidate incl baseline; all evaluated recorded
                self.assertIn("t0", svc.validated_trials)
                self.assertIn("t0", svc.simulated_trials)
                self.assertTrue(set(svc.simulated_trials).issubset(set(svc.validated_trials)))
                self.assertEqual(len(svc.recorded_episodes), len(svc.validated_trials))

                # 3. Baseline and V0 rejects have baseline_id=None; V1 children reference "t0"
                ep_by_id = {ep.trial_id: ep for ep in svc.recorded_episodes}
                self.assertIsNone(ep_by_id["t0"].baseline_id)
                v0_rejects = [
                    ep for ep in svc.recorded_episodes if ep.result.level == "V0" and ep.result.verdict == "reject"
                ]
                self.assertGreaterEqual(len(v0_rejects), 1)
                for rej in v0_rejects:
                    self.assertIsNone(rej.baseline_id)
                    self.assertGreaterEqual(len(rej.result.issues), 1)

                v1_children = [
                    ep for ep in svc.recorded_episodes if ep.trial_id != "t0" and ep.result.level == "V1"
                ]
                self.assertGreaterEqual(len(v1_children), 10)
                for vc in v1_children:
                    self.assertEqual(vc.baseline_id, "t0")

                # 4. Identity references preserved across ALL proposals
                for ep in svc.recorded_episodes:
                    f_ep = store.get(ep.result.fsir_id, FSIR)
                    self.assertEqual(f_ep.profile, init_fsir.profile)
                    self.assertEqual(f_ep.topology_id, init_fsir.topology_id)
                    self.assertEqual(f_ep.framework, init_fsir.framework)
                    self.assertEqual(f_ep.revision, init_fsir.revision)
                    self.assertEqual(f_ep.workload, init_fsir.workload)

                # 5. Archive.frontier is tuple of Point with positive speedups over baseline
                self.assertIsInstance(archive.frontier, tuple)
                self.assertTrue(all(isinstance(p, Point) for p in archive.frontier))
                base_step = ep_by_id["t0"].result.metrics.step_ns  # type: ignore[union-attr]
                best_step = min(p.metrics.step_ns for p in archive.frontier)
                self.assertLess(best_step, base_step)

                # 6. All FIVE layers credited in 5x16 run
                credited_layers = {c.layer for c in archive.credits if c.level == "V1"}
                self.assertEqual(credited_layers, set(LAYERS))

                # 7. services.freeze called per generation and verified by TrainingStore.read()
                self.assertEqual([g for g, _ in svc.frozen_generations], [0, 1, 2, 3, 4])
                latest_manifest = store.read(ctx.run_id)
                self.assertIsNotNone(latest_manifest)
                self.assertEqual(latest_manifest.generation, 4)  # type: ignore[union-attr]

                # 8. Consolidator extracts minimal edits from store and forms L1_PATTERN virtual drafts & lessons
                cons = TrainingKnowledgeConsolidator(store=store)
                atoms, posts, lessons = cons.consolidate(svc.recorded_episodes, [])
                self.assertGreaterEqual(len(atoms), 1)
                self.assertGreaterEqual(len(cons.virtual_drafts()), 1)
                self.assertGreaterEqual(len(lessons), 1)
                self.assertTrue(all(p.maturity in ("L0_EPISODE", "L1_PATTERN") for p in posts))

    def test_pair_5x16_reproducibility_patience_cycle_rollback_crossover_and_transfer(self) -> None:
        base_fsir, ctx = pair()
        init_cand = _make_candidate(base_fsir, operator="init", generation=0, seed=17)

        # Deterministic reproducibility across two independent 5x16 runs on synthetic2 pair
        svc1 = RealisticAnalyticalServices()
        arch1 = EvoTrain(svc1, Budget(5, 16, 8, patience=5), seed=17).run(init_cand, ctx)

        svc2 = RealisticAnalyticalServices()
        arch2 = EvoTrain(svc2, Budget(5, 16, 8, patience=5), seed=17).run(init_cand, replace(ctx, run_id="pair_copy"))

        self.assertEqual(
            [(p.fsir_id, p.metrics, p.cell) for p in arch1.frontier],
            [(p.fsir_id, p.metrics, p.cell) for p in arch2.frontier],
        )
        self.assertEqual({c.layer for c in arch1.credits if c.level == "V1"}, set(LAYERS))

        # Patience early exit when fake_services returns identical flat Metrics every trial
        flat_svc = fake_services()
        frozen_gens: List[int] = []
        orig_freeze = flat_svc.freeze

        def track_freeze(gen: int, arch: Archive) -> None:
            frozen_gens.append(gen)
            orig_freeze(gen, arch)

        flat_svc.freeze = track_freeze  # type: ignore[method-assign]
        EvoTrain(flat_svc, Budget(generations=8, proposals=4, replays=2, patience=2), seed=17).run(init_cand, ctx)
        self.assertEqual(frozen_gens, [0, 1])

        # Oscillating rebuild cycle must terminate within 8 rounds and roll back to parent FSIR
        cycle_svc = fake_services()
        toggle_state = {"step": 0}

        def oscillating_rebuild(f: FSIR, dirty: Sequence[str], r_ctx: RunContext) -> Change:
            _ = r_ctx
            toggle_state["step"] += 1
            mode = "selective" if toggle_state["step"] % 2 == 1 else "full"
            return Change(replace(f, sched=replace(f.sched, recompute=mode)), (), "cycle", ("sched",))

        cycle_svc.rebuild = oscillating_rebuild  # type: ignore[method-assign]
        evo_cycle = EvoTrain(cycle_svc, Budget(1, 1, 1), seed=17)
        raw_chg = evo_cycle.mutate(init_cand, "sched_recompute", random.Random(5))
        rolled_back = evo_cycle._rebuild_closure(raw_chg, init_cand.fsir, ctx, limit=8)
        self.assertEqual(fsir_id(rolled_back.fsir), fsir_id(init_cand.fsir))

        # Crossover & cross-framework transfer preserve lineage
        evo_ops = EvoTrain(RealisticAnalyticalServices(), Budget(1, 2, 1), seed=17)
        chg_a = evo_ops.mutate(init_cand, "comm_engine_algo", random.Random(1))
        cand_a = _make_candidate(chg_a.fsir, chg_a.operator, chg_a.touched, chg_a.parent_ids, generation=1)
        chg_b = evo_ops.mutate(init_cand, "kir_guided_mutate", random.Random(2))
        cand_b = _make_candidate(chg_b.fsir, chg_b.operator, chg_b.touched, chg_b.parent_ids, generation=1)

        x_chg = evo_ops.crossover(cand_a, cand_b, random.Random(3))
        self.assertEqual(x_chg.parent_ids, (cand_a.genome.genome_id, cand_b.genome.genome_id))
        self.assertFalse(x_chg.issues)

        _, tt_ctx = _build_moe_fixture("torchtitan_npu")
        t_chg = evo_ops.transfer(cand_a, tt_ctx.profile)
        self.assertEqual(t_chg.parent_ids, (cand_a.genome.genome_id,))
        self.assertEqual(t_chg.fsir.profile, tt_ctx.profile.id)

        # Incompatible workload crossover emits structured GROUP_MISMATCH issue without corrupting FSIR
        tt_fsir, _ = _build_moe_fixture("torchtitan_npu")
        tt_cand = _make_candidate(tt_fsir, operator="init", generation=0)
        bad_x = evo_ops.crossover(cand_a, tt_cand, random.Random(4))
        self.assertEqual(len(bad_x.issues), 1)
        self.assertEqual(bad_x.issues[0].code, "GROUP_MISMATCH")

    def test_baseline_rejection_zero_generations_and_live_multilayer_ablation(self) -> None:
        base_fsir, ctx = pair()
        init_cand = _make_candidate(base_fsir, operator="init", generation=0)

        # 0-generation budget evaluates baseline at slot 0 and freezes generation 0 once
        svc_zero = RealisticAnalyticalServices()
        arch_zero = EvoTrain(svc_zero, Budget(0, 4, 2), seed=17).run(init_cand, ctx)
        self.assertEqual(svc_zero.slots_seen, [0])
        self.assertEqual([g for g, _ in svc_zero.frozen_generations], [0])
        self.assertEqual(len(arch_zero.frontier), 1)

        # Baseline V0 failure records V0 reject with baseline_id=None and raises ValueError
        bad_base_fsir = replace(base_fsir, sched=replace(base_fsir.sched, micro_tokens=999))
        bad_base_cand = _make_candidate(bad_base_fsir, operator="init", generation=0)
        svc_fail = RealisticAnalyticalServices()
        with self.assertRaises(ValueError):
            EvoTrain(svc_fail, Budget(1, 4, 2), seed=17).run(bad_base_cand, ctx)
        self.assertEqual(len(svc_fail.recorded_episodes), 1)
        self.assertIsNone(svc_fail.recorded_episodes[0].baseline_id)
        self.assertEqual(svc_fail.recorded_episodes[0].result.level, "V0")
        self.assertEqual(svc_fail.recorded_episodes[0].result.verdict, "reject")

        # Generous replay budget triggers live single-layer undo ablations on multi-layer wins
        moe_fsir, moe_ctx = _build_moe_fixture("mindspeed")
        moe_cand = _make_candidate(moe_fsir, operator="init", generation=0)
        svc_abl = RealisticAnalyticalServices()
        arch_abl = EvoTrain(svc_abl, Budget(generations=1, proposals=9, replays=16, patience=5), seed=17).run(
            moe_cand, moe_ctx
        )
        ablation_credits = [c for c in arch_abl.credits if c.method == "ablation"]
        self.assertGreaterEqual(len(ablation_credits), 2)

    def test_l4_standard_requires_v3_and_counterfactual_guard_preservation(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            moe_fsir, ctx = _build_moe_fixture("mindspeed")
            moe_fsir = replace(moe_fsir, options=replace(moe_fsir.options, grouped_gemm=False, moe_overlap=False))
            store.put(moe_fsir)
            c_base = _make_candidate(moe_fsir, operator="init", generation=0)
            base_m = Metrics(0.45, 5000, 900_000, 0.0, 0.35)

            # Counterfactual failure: moe_overlap=True WITHOUT grouped_gemm=True fails V0
            f_bad_ov = replace(moe_fsir, options=replace(moe_fsir.options, moe_overlap=True, grouped_gemm=False))
            store.put(f_bad_ov)
            c_bad_ov = _make_candidate(f_bad_ov, operator="graph_ep_overlap", touched=("graph",), generation=1)
            r_bad_ov = _make_result(
                c_bad_ov,
                replace(ctx, trial_id="t_fail_ov"),
                None,
                level="V0",
                backend="static",
                verdict="reject",
                issues=(Issue("CAPABILITY", "graph", "moe_overlap_needs_gmm", ("moe_overlap",), (), None),),
            )
            ep_fail_ov = Episode("t_fail_ov", ctx.run_id, c_bad_ov.genome, r_bad_ov, None, (), (), 0.0)

            # Two distinct winning configurations with BOTH moe_overlap=True AND grouped_gemm=True
            ep_base_v1 = Episode(
                "t0",
                ctx.run_id,
                c_base.genome,
                _make_result(c_base, replace(ctx, trial_id="t0"), base_m),
                None,
                (),
                (),
                0.0,
            )
            f_ok1 = replace(moe_fsir, options=replace(moe_fsir.options, moe_overlap=True, grouped_gemm=True))
            f_ok2 = replace(
                f_ok1,
                sched=replace(f_ok1.sched, recompute="selective"),
            )
            store.put(f_ok1)
            store.put(f_ok2)
            c_ok1 = _make_candidate(f_ok1, operator="graph_ep_overlap", touched=("graph", "comm"), generation=1)
            c_ok2 = _make_candidate(f_ok2, operator="sched_recompute", touched=("sched", "graph", "comm"), generation=2)
            ep_ok1 = Episode(
                "t_ok1",
                ctx.run_id,
                c_ok1.genome,
                _make_result(c_ok1, replace(ctx, trial_id="t_ok1"), Metrics(0.65, 3800, 850_000, 0.0, 0.18)),
                "t0",
                (),
                (),
                0.15,
            )
            ep_ok2 = Episode(
                "t_ok2",
                ctx.run_id,
                c_ok2.genome,
                _make_result(c_ok2, replace(ctx, trial_id="t_ok2"), Metrics(0.68, 3600, 920_000, 0.0, 0.17)),
                "t0",
                (),
                (),
                0.18,
            )

            cons = TrainingKnowledgeConsolidator(store=store)
            atoms_cf, _, _ = cons.consolidate([ep_base_v1, ep_fail_ov, ep_ok1, ep_ok2], [])
            # Sub-edit {options.moe_overlap=True} alone MUST NOT be emitted without grouped_gemm=True
            for atom in atoms_cf:
                fields_map = {e.field: e.after for e in atom.edits}
                if fields_map.get("options.moe_overlap") is True:
                    self.assertIs(fields_map.get("options.grouped_gemm"), True)

            # L4_STANDARD requires >=12 measured trials, >=90% win rate, >=3 workloads, AND V3 reproduction
            r_m_base = _make_result(c_base, replace(ctx, trial_id="m0"), base_m, level="V2", backend="npu", receipt_id="rb0")
            ep_m_base = Episode("m0", ctx.run_id, c_base.genome, r_m_base, None, (), (), 0.0)
            rc_m_base = Receipt("rb0", r_m_base.fsir_id, ctx.context_id, "V2", None, "wf_0", moe_fsir.revision, "td", True, True, "p0", (), (base_m,), "ev_b0")

            eps_12_v2: List[Episode] = [ep_m_base]
            rcs_12_v2: List[Receipt] = [rc_m_base]
            for idx in range(12):
                f_i = replace(
                    moe_fsir,
                    comm=replace(
                        moe_fsir.comm,
                        ops=(
                            replace(moe_fsir.comm.ops[0], engine="CCU_SCHED", bytes=65536 + idx * 64),
                            moe_fsir.comm.ops[1],
                        ),
                    ),
                )
                store.put(f_i)
                c_i = _make_candidate(f_i, operator="comm_engine_algo", touched=("comm",), seed=idx, generation=1)
                win_m = Metrics(0.70, 3500, 800_000, 0.0, 0.15)
                r_i = _make_result(c_i, replace(ctx, trial_id=f"m_{idx}"), win_m, level="V2", backend="npu", receipt_id=f"rc_{idx}")
                eps_12_v2.append(Episode(f"m_{idx}", ctx.run_id, c_i.genome, r_i, "m0", (), (), 0.2))
                rcs_12_v2.append(Receipt(f"rc_{idx}", r_i.fsir_id, ctx.context_id, "V2", "m0", f"wf_{idx % 3}", moe_fsir.revision, "td", True, True, f"p_{idx}", (), (win_m,), f"ev_{idx}"))

            _, posts_v2_only, _ = cons.consolidate(eps_12_v2, rcs_12_v2)
            # Without V3 reproduction, capped at L3_VALIDATED
            self.assertTrue(all(p.maturity == "L3_VALIDATED" for p in posts_v2_only))

            # Promote one trial to V3 cross-domain reproduction -> reaches L4_STANDARD
            last_ep = eps_12_v2[-1]
            last_rc = rcs_12_v2[-1]
            eps_with_v3 = eps_12_v2[:-1] + [replace(last_ep, result=replace(last_ep.result, level="V3"))]
            rcs_with_v3 = rcs_12_v2[:-1] + [replace(last_rc, level="V3")]
            _, posts_with_v3, _ = cons.consolidate(eps_with_v3, rcs_with_v3)
            self.assertTrue(any(p.maturity == "L4_STANDARD" for p in posts_with_v3))

    def test_explicit_expert_mesh_invariant_and_wire_sanitization(self) -> None:
        from autotango.training.contracts import Credit, Lesson, TrainingGenome
        from autotango.training.storage import safe_payload

        moe_fsir, ctx = _build_moe_fixture("torchtitan_npu")
        # Enable explicit expert_shard / expert_replicate (1 * 1 * 4 * 4 * 1 == 16)
        explicit_fsir = replace(
            moe_fsir,
            parallel=replace(moe_fsir.parallel, mesh="explicit"),
            options=replace(moe_fsir.options, expert_shard=4, expert_replicate=1),
        )
        init_cand = _make_candidate(explicit_fsir, operator="init", generation=0)
        evo = EvoTrain(RealisticAnalyticalServices(), Budget(1, 4, 2), seed=23)
        chg = evo.mutate(init_cand, "parallel_ep_scale", random.Random(7))
        f_mut = chg.fsir
        self.assertIsNotNone(f_mut.options.expert_shard)
        self.assertIsNotNone(f_mut.options.expert_replicate)
        self.assertEqual(
            f_mut.parallel.pp
            * (f_mut.options.expert_replicate or 1)
            * (f_mut.options.expert_shard or 1)
            * f_mut.parallel.ep
            * f_mut.parallel.etp,
            f_mut.parallel.world_size,
        )

        # Full wire roundtrip & safe_payload audit on all Carbon B emitted wire objects
        svc = RealisticAnalyticalServices()
        arch = EvoTrain(svc, Budget(2, 10, 5), seed=23).run(init_cand, ctx)
        for pt in arch.frontier:
            self.assertEqual(decode(Point, encode(pt)), pt)
            safe_payload(pt)
        for cred in arch.credits:
            self.assertEqual(decode(Credit, encode(cred)), cred)
            safe_payload(cred)
        for ep in svc.recorded_episodes:
            self.assertEqual(decode(Episode, encode(ep)), ep)
            self.assertEqual(decode(TrainingGenome, encode(ep.genome)), ep.genome)
            safe_payload(ep)

        cons = TrainingKnowledgeConsolidator()
        for ep in svc.recorded_episodes:
            cons.register_fsir(svc._fsirs_by_trial[ep.trial_id])
        atoms, posts, lessons = cons.consolidate(svc.recorded_episodes, [])
        summary = cons.summary(total_episodes=len(svc.recorded_episodes), calibration_id="raw")
        self.assertEqual(decode(MemorySummary, encode(summary)), summary)
        safe_payload(summary)
        for atom in atoms:
            self.assertEqual(decode(Atom, encode(atom)), atom)
            safe_payload(atom)
        for post in posts:
            self.assertEqual(decode(Posterior, encode(post)), post)
            safe_payload(post)
        for lesson in lessons:
            self.assertEqual(decode(Lesson, encode(lesson)), lesson)
            safe_payload(lesson)


if __name__ == "__main__":
    unittest.main()
