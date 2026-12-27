"""Unit tests for Carbon A deliverables: FSIR, Constraints, Framework Adapters, TrainingIngestor & TrainingHGR."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from autotango import REPO_ROOT
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY,
    TrainingIngestor,
    load_lessons,
    load_profile,
)
from autotango.tests.training_fixtures import pair
from autotango.training.constraints import (
    ConstraintEngine,
    check_dependencies,
    check_domains,
)
from autotango.training.contracts import (
    Atom,
    Chunk,
    Edge,
    Edit,
    FSIR,
    Group,
    KIR,
    Node,
    Op,
    Plane,
    Posterior,
    Profile,
    Query,
    Topology,
    TrainingGenome,
    decode,
    digest,
    encode,
    fsir_id,
)
from autotango.training.framework_adapters import (
    MindSpeedAdapter,
    TorchTitanNPUAdapter,
    get_adapter,
)
from autotango.training.fsir import build_groups, normalize, rebuild
from autotango.training.ports import Calibration, Candidate, RunContext
from autotango.training.storage import TrainingStore, safe_payload


def _make_topology(world_size: int = 16, hbm_bytes: int = 64_000_000_000) -> Topology:
    if world_size <= 8:
        planes = (
            Plane(0, "nd_fullmesh", (world_size,), world_size, 500, 200_000_000_000, "directed_link", ()),
        )
    elif world_size == 16:
        planes = (
            Plane(0, "nd_fullmesh", (8,), 8, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (2, 2), 16, 2000, 100_000_000_000, "leaf_uplink", ()),
        )
    elif world_size == 64:
        planes = (
            Plane(0, "nd_fullmesh", (8,), 8, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (8, 4), 64, 2000, 100_000_000_000, "leaf_uplink", ()),
        )
    else:
        planes = (
            Plane(0, "nd_fullmesh", (8, 8), 64, 500, 200_000_000_000, "directed_link", ()),
            Plane(1, "clos", (16, 8), world_size, 2500, 100_000_000_000, "leaf_uplink", ()),
        )
    return Topology(
        schema="autotango.topology.v1",
        topology_id=f"a5_{world_size}",
        arch="950DT",
        world_size=world_size,
        hbm_bytes=hbm_bytes,
        peak_flops_s=400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=planes,
    )


def _make_ctx(profile: Profile, world_size: int = 16, hbm_bytes: int = 64_000_000_000) -> RunContext:
    topo = _make_topology(world_size=world_size, hbm_bytes=hbm_bytes)
    return RunContext(
        run_id="run_a",
        trial_id="trial_0",
        context_id=digest([profile, topo]),
        profile=profile,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=17,
        backend="python",
    )


def _make_candidate(fsir: FSIR, operator: str = "baseline") -> Candidate:
    fid = fsir_id(fsir)
    g_body = {
        "fsir_id": fid,
        "parent_ids": (),
        "operator": operator,
        "touched": ("graph",),
        "seed": 17,
        "generation": 0,
    }
    genome = TrainingGenome(
        genome_id=digest(g_body),
        fsir_id=fid,
        parent_ids=(),
        operator=operator,
        touched=("graph",),
        seed=17,
        generation=0,
    )
    return Candidate(fsir=fsir, genome=genome)


class TestCarbonASeedsAndIngestion(unittest.TestCase):
    def test_profiles_lessons_and_offline_atoms_load_cleanly(self) -> None:
        ms_prof = load_profile("ms_v3_moe")
        tt_prof = load_profile("tt_v4_graph")
        survey_prof = load_profile("ms_v3_moe_survey36")

        self.assertEqual(ms_prof.arch, "950DT")
        self.assertEqual(tt_prof.arch, "950DT")
        self.assertEqual(ms_prof.hardware_id, "ascend_950dt_32c64v")
        self.assertNotEqual(ms_prof.hardware_id, survey_prof.hardware_id)
        self.assertEqual((ms_prof.aic, ms_prof.aiv), (32, 64))
        self.assertEqual((survey_prof.aic, survey_prof.aiv), (36, 72))
        self.assertEqual(len(ms_prof.shapes), 8)
        self.assertEqual(len(tt_prof.shapes), 8)
        self.assertIsNotNone(safe_payload(ms_prof))
        self.assertIsNotNone(safe_payload(tt_prof))

        with self.assertRaises(KeyError):
            load_profile("nonexistent_profile")

        lessons = load_lessons()
        self.assertGreaterEqual(len(lessons), 8)
        ll_ids = {l.lesson_id for l in lessons}
        for req in ("LL-TRAIN-001", "LL-TRAIN-002", "LL-TRAIN-003", "LL-TRAIN-004"):
            self.assertIn(req, ll_ids)
        for l in lessons:
            self.assertIn(l.guard, TRAINING_GUARD_REGISTRY)
            self.assertIsNotNone(safe_payload(l))

        ingestor = TrainingIngestor()
        atoms_1 = ingestor.ingest(None)
        atoms_2 = ingestor.ingest(None)
        self.assertEqual(atoms_1, atoms_2)
        self.assertGreaterEqual(len(atoms_1), 18)
        layers_covered = {a.layer for a in atoms_1}
        self.assertEqual(layers_covered, {"sched", "parallel", "graph", "comm", "kir"})

    def test_live_refs_verification_and_missing_source_rejection(self) -> None:
        ingestor = TrainingIngestor()
        refs_dir = REPO_ROOT / "refs_v4"
        if refs_dir.is_dir():
            verified = ingestor.ingest(refs_dir)
            self.assertGreaterEqual(len(verified), 18)
            ms_inspected = MindSpeedAdapter().inspect(refs_dir / "MindSpeed")
            tt_inspected = TorchTitanNPUAdapter().inspect(refs_dir / "torchtitan-npu")
            self.assertIn("opt.moe_overlap", ms_inspected.capabilities)
            self.assertIn("comm.hmc", tt_inspected.capabilities)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                ingestor.ingest(tmp_p / "does_not_exist")

            # Missing required sub-repositories must raise FileNotFoundError
            (tmp_p / "MindSpeed").mkdir()
            with self.assertRaises(FileNotFoundError):
                ingestor.ingest(tmp_p)

            # Atom missing SourceRef provenance must fail validation
            bad_seed = tmp_p / "bad_atoms.json"
            good_atom = encode(ingestor.ingest(None)[0])
            good_atom["sources"] = []
            bad_seed.write_text(json.dumps({"atoms": [good_atom]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                TrainingIngestor(seed_path=bad_seed).ingest(None)


class TestCarbonABaselinesAndScale(unittest.TestCase):
    def test_pair_reference_vector_preserved_and_passes_v0(self) -> None:
        f, ctx = pair()
        self.assertEqual(fsir_id(f), "94091364eb35922b13ec41a5e52d6e9e8fe8d48a228b55b3040f1f8154dd41f9")
        norm_f = normalize(f, ctx.profile)
        self.assertEqual(fsir_id(norm_f), fsir_id(f))
        res = ConstraintEngine().check(_make_candidate(norm_f), ctx)
        self.assertEqual(res.verdict, "pass")
        self.assertEqual(res.issues, ())

    def test_ms_and_tt_baselines_across_16_64_1024_scales(self) -> None:
        engine = ConstraintEngine()
        ms_prof = load_profile("ms_v3_moe")
        tt_prof = load_profile("tt_v4_graph")
        ms_adapter = MindSpeedAdapter()
        tt_adapter = TorchTitanNPUAdapter()

        for w in (16, 64, 1024):
            # Fit even 32GB/64GB a5_16 cleanly
            hbm_cap = 32_000_000_000 if w == 16 else 64_000_000_000
            ms_ctx = _make_ctx(ms_prof, world_size=w, hbm_bytes=hbm_cap)
            tt_ctx = _make_ctx(tt_prof, world_size=w, hbm_bytes=hbm_cap)

            ms_fsir = ms_adapter.normalize({}, ms_ctx)
            tt_fsir = tt_adapter.normalize({}, tt_ctx)

            # Verify structural baseline properties
            self.assertEqual(ms_fsir.parallel.ep, 8)
            self.assertEqual(ms_fsir.parallel.pp, 1)
            self.assertEqual(tt_fsir.parallel.ep, 8)
            self.assertEqual(tt_fsir.parallel.pp, 1)
            self.assertEqual(tt_fsir.sched.accum, 1)
            self.assertEqual(ms_fsir.workload, tt_fsir.workload)

            # Ensure no giant 1024-rank collective groups exist at 1024 scale
            ms_max_grp = max(len(g.ranks) for g in ms_fsir.parallel.groups)
            tt_max_grp = max(len(g.ranks) for g in tt_fsir.parallel.groups)
            self.assertLessEqual(ms_max_grp, 32)
            self.assertLessEqual(tt_max_grp, 32)

            # Stage-aggregated KIR count stays compact (<= 6 KIRs for PP=1)
            self.assertLessEqual(len(ms_fsir.kir), 6)
            self.assertLessEqual(len(tt_fsir.kir), 6)

            # Every Op has its own bound Node on 'comm' stream
            self.assertTrue(all(n.stream in ("compute", "comm") for n in ms_fsir.graph.nodes))
            self.assertTrue(all(n.stream in ("compute", "comm") for n in tt_fsir.graph.nodes))

            # V0 check must pass with zero issues and wire-valid Result
            ms_res = engine.check(_make_candidate(ms_fsir), ms_ctx)
            tt_res = engine.check(_make_candidate(tt_fsir), tt_ctx)
            self.assertEqual(ms_res.verdict, "pass", msg=f"MS failed at W={w}: {ms_res.issues}")
            self.assertEqual(tt_res.verdict, "pass", msg=f"TT failed at W={w}: {tt_res.issues}")
            decode(FSIR, encode(ms_fsir))
            decode(FSIR, encode(tt_fsir))


class TestCarbonARebuildAndMutations(unittest.TestCase):
    def test_rebuild_preserves_b_op_and_kir_tuning(self) -> None:
        ms_prof = load_profile("ms_v3_moe")
        ctx = _make_ctx(ms_prof, world_size=16)
        base = MindSpeedAdapter().normalize({}, ctx)

        # Mutate Op.engine, Op.algorithm, Op.chunks and KIR.atoms, KIR.asir, KIR.workspace_bytes, KIR.flops
        op0 = base.comm.ops[0]
        tuned_op0 = replace(op0, engine="CCU_SCHED", algorithm="hd", chunks=4)
        mut_ops = (tuned_op0, *base.comm.ops[1:])

        kir0 = base.kir[0]
        tuned_kir0 = replace(
            kir0,
            atoms=("KIR-GENE-AP01_UB_248KB_OVERFLOW_GUARD",),
            asir="asir_tile_128x64",
            workspace_bytes=25_165_824,
            flops=kir0.flops + 1024,
        )
        mut_kirs = (tuned_kir0, *base.kir[1:])
        mut_fsir = replace(base, comm=replace(base.comm, ops=mut_ops), kir=mut_kirs)

        chg = rebuild(mut_fsir, ("comm", "kir"), ctx)
        rebuilt = chg.fsir
        res = ConstraintEngine().check(_make_candidate(rebuilt), ctx)
        self.assertEqual(res.verdict, "pass", msg=str(res.issues))

        rb_op0 = next(o for o in rebuilt.comm.ops if o.id == op0.id)
        self.assertEqual(rb_op0.engine, "CCU_SCHED")
        self.assertEqual(rb_op0.algorithm, "hd")
        self.assertEqual(rb_op0.chunks, 4)

        rb_kir0 = next(k for k in rebuilt.kir if k.id == kir0.id)
        self.assertEqual(rb_kir0.atoms, ("KIR-GENE-AP01_UB_248KB_OVERFLOW_GUARD",))
        self.assertEqual(rb_kir0.asir, "asir_tile_128x64")
        self.assertEqual(rb_kir0.workspace_bytes, 25_165_824)
        self.assertEqual(rb_kir0.flops, kir0.flops + 1024)

    def test_rebuild_enables_real_compute_comm_overlap_and_recompute_and_ep_change(self) -> None:
        engine = ConstraintEngine()
        # 1. MindSpeed moe_overlap creates concurrent 'compute' and 'comm' branches sharing predecessor
        ms_ctx = _make_ctx(load_profile("ms_v3_moe"), world_size=16)
        ms_base = MindSpeedAdapter().normalize({}, ms_ctx)
        ms_mut = replace(ms_base, options=replace(ms_base.options, moe_overlap=True))
        ms_ovlp = rebuild(ms_mut, ("graph", "comm"), ms_ctx).fsir
        self.assertEqual(engine.check(_make_candidate(ms_ovlp), ms_ctx).verdict, "pass")

        nodes_by_id = {n.id: n for n in ms_ovlp.graph.nodes}
        self.assertIn("s0_ovlp_fwd", nodes_by_id)
        self.assertEqual(nodes_by_id["s0_ovlp_fwd"].stream, "compute")
        disp_node = nodes_by_id["n_s0_disp_fwd_ep0"]
        self.assertEqual(disp_node.stream, "comm")
        # Both share exact same predecessor ('s0_attn_fwd',) so C schedules them concurrently!
        self.assertEqual(nodes_by_id["s0_ovlp_fwd"].deps, disp_node.deps)

        # 2. TorchTitan GraphTrainer ep_overlap='auto' & recompute='selective' & EP=4 mutation
        tt_ctx = _make_ctx(load_profile("tt_v4_graph"), world_size=16)
        tt_base = TorchTitanNPUAdapter().normalize({}, tt_ctx)
        tt_mut = replace(
            tt_base,
            sched=replace(tt_base.sched, recompute="selective"),
            parallel=replace(tt_base.parallel, ep=4),
            graph=replace(tt_base.graph, ep_overlap="auto"),
        )
        tt_rebuilt = rebuild(tt_mut, ("sched", "parallel", "graph"), tt_ctx).fsir
        tt_res = engine.check(_make_candidate(tt_rebuilt), tt_ctx)
        self.assertEqual(tt_res.verdict, "pass", msg=str(tt_res.issues))
        self.assertEqual(tt_rebuilt.graph.passes, ("moe_metadata_pass", "npu_moe_auto_overlap_pass"))
        self.assertTrue(any(n.phase == "recompute" for n in tt_rebuilt.graph.nodes))
        self.assertTrue(any(e.kind == "invalidates" for e in tt_rebuilt.edges))
        ep_groups = [g for g in tt_rebuilt.parallel.groups if g.axis == "ep"]
        self.assertEqual(len(ep_groups), 4)
        self.assertTrue(all(len(g.ranks) == 4 for g in ep_groups))


class TestCarbonAAdaptersRoundtripAndTransfer(unittest.TestCase):
    def test_mindspeed_lower_readback_and_rollback(self) -> None:
        ms_prof = load_profile("ms_v3_moe")
        ctx = _make_ctx(ms_prof, world_size=16)
        adapter = MindSpeedAdapter()

        base = adapter.normalize({}, ctx)
        p_base = adapter.lower(base, ctx)
        self.assertEqual(p_base.status, "ready")
        self.assertEqual(p_base.recipe, ())
        self.assertEqual(fsir_id(adapter.readback(p_base, ctx)), fsir_id(base))

        # Mutated MindSpeed candidate (moe_overlap + selective recompute + tuned Op & KIR)
        mut = replace(
            base,
            sched=replace(base.sched, recompute="selective"),
            options=replace(base.options, moe_overlap=True, hccl_adaptive=True),
        )
        mut = rebuild(mut, ("sched", "graph", "comm"), ctx).fsir
        op0 = mut.comm.ops[0]
        mut = replace(
            mut,
            comm=replace(mut.comm, ops=(replace(op0, algorithm="hd", engine="CCU_SCHED"), *mut.comm.ops[1:])),
        )
        patch = adapter.lower(mut, ctx)
        self.assertEqual(patch.status, "ready")
        self.assertIn("--moe-alltoall-overlap-comm", patch.argv)
        self.assertIn("--hccl-group-buffer-adaptive", patch.argv)
        rb = adapter.readback(patch, ctx)
        self.assertEqual(fsir_id(rb), fsir_id(mut))

        # Stale edit.before or mismatched revision must reject on readback
        bad_rev_patch = replace(patch, revision="000000000000")
        with self.assertRaises(ValueError):
            adapter.readback(bad_rev_patch, ctx)

        bad_before = replace(patch.recipe[0], before="corrupted_before_value")
        bad_edit_patch = replace(patch, recipe=(bad_before, *patch.recipe[1:]))
        with self.assertRaises(ValueError):
            adapter.readback(bad_edit_patch, ctx)

    def test_torchtitan_lower_readback_auto_overlap_hmc_and_minus_one_step(self) -> None:
        tt_prof = load_profile("tt_v4_graph")
        ctx = _make_ctx(tt_prof, world_size=16)
        adapter = TorchTitanNPUAdapter()

        # -1 single-batch normalization in TorchTitan recipe
        norm_neg1 = adapter.normalize(
            {
                "training.num_tokens_per_microbatch_per_dp_rank": 8192,
                "training.num_tokens_per_train_step": -1,
            },
            ctx,
        )
        self.assertEqual(norm_neg1.sched.accum, 1)
        self.assertEqual(norm_neg1.workload.step_tokens, 8192 * 16)

        # Auto overlap candidate with benchmarker env & alloc_on_compute
        base = adapter.normalize({}, ctx)
        auto_f = rebuild(
            replace(
                base,
                graph=replace(base.graph, ep_overlap="auto"),
                comm=replace(base.comm, dispatcher="deepep"),
                options=replace(base.options, alloc_on_compute=True),
            ),
            ("graph", "comm"),
            ctx,
        ).fsir
        p_auto = adapter.lower(auto_f, ctx)
        self.assertEqual(p_auto.status, "ready")
        env_map = {pair_item.name: pair_item.value for pair_item in p_auto.env}
        self.assertEqual(env_map.get("TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER"), "1")
        self.assertEqual(env_map.get("TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER"), "0")
        self.assertEqual(env_map.get("TORCHTITAN_NPU_FSDP_ALLOC_ON_COMPUTE_STREAM"), "1")
        self.assertTrue(p_auto.restart)
        self.assertEqual(fsir_id(adapter.readback(p_auto, ctx)), fsir_id(auto_f))

        # HMC MegaMoE fused Megakernel candidate roundtrip
        hmc_f = rebuild(
            replace(base, comm=replace(base.comm, dispatcher="hmc")),
            ("comm", "kir"),
            ctx,
        ).fsir
        self.assertEqual(ConstraintEngine().check(_make_candidate(hmc_f), ctx).verdict, "pass")
        p_hmc = adapter.lower(hmc_f, ctx)
        self.assertEqual(p_hmc.status, "ready")
        self.assertIn("graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_hmc_megamoe", p_hmc.argv)
        self.assertEqual(fsir_id(adapter.readback(p_hmc, ctx)), fsir_id(hmc_f))

    def test_cross_framework_transfer_preserves_workload_and_blocks_moonep(self) -> None:
        engine = ConstraintEngine()
        ms_prof = load_profile("ms_v3_moe")
        tt_prof = load_profile("tt_v4_graph")
        ms_ctx = _make_ctx(ms_prof, world_size=16)
        tt_ctx = _make_ctx(tt_prof, world_size=16)
        ms_adapter = MindSpeedAdapter()
        tt_adapter = TorchTitanNPUAdapter()

        # 1. MindSpeed moe_overlap -> TorchTitan GraphTrainer fixed EP overlap
        ms_ovlp = rebuild(
            replace(ms_adapter.normalize({}, ms_ctx), options=replace(ms_adapter.normalize({}, ms_ctx).options, moe_overlap=True)),
            ("graph", "comm"),
            ms_ctx,
        ).fsir
        chg_m2t = ms_adapter.transfer(ms_ovlp, tt_prof)
        self.assertEqual(chg_m2t.fsir.workload, ms_ovlp.workload)
        self.assertEqual(chg_m2t.fsir.framework, "torchtitan_npu")
        self.assertEqual(chg_m2t.fsir.graph.ep_overlap, "fixed")
        res_m2t = engine.check(_make_candidate(chg_m2t.fsir, "transfer"), tt_ctx)
        self.assertEqual(res_m2t.verdict, "pass", msg=str(res_m2t.issues))

        # 2. TorchTitan auto_overlap -> MindSpeed moe_overlap
        tt_auto = rebuild(
            replace(tt_adapter.normalize({}, tt_ctx), graph=replace(tt_adapter.normalize({}, tt_ctx).graph, ep_overlap="auto")),
            ("graph",),
            tt_ctx,
        ).fsir
        chg_t2m = tt_adapter.transfer(tt_auto, ms_prof)
        self.assertEqual(chg_t2m.fsir.workload, tt_auto.workload)
        self.assertTrue(chg_t2m.fsir.options.moe_overlap)
        res_t2m = engine.check(_make_candidate(chg_t2m.fsir, "transfer"), ms_ctx)
        self.assertEqual(res_t2m.verdict, "pass", msg=str(res_t2m.issues))

        # 3. TorchTitan MoonEP -> MindSpeed MUST NOT silently degrade to alltoall; must be blocked!
        tt_moon = rebuild(
            replace(tt_adapter.normalize({}, tt_ctx), comm=replace(tt_adapter.normalize({}, tt_ctx).comm, dispatcher="moonep")),
            ("comm",),
            tt_ctx,
        ).fsir
        self.assertEqual(engine.check(_make_candidate(tt_moon), tt_ctx).verdict, "pass")
        chg_moon = tt_adapter.transfer(tt_moon, ms_prof)
        self.assertEqual(chg_moon.fsir.workload, tt_moon.workload)
        self.assertTrue(len(chg_moon.issues) > 0)
        ms_patch = ms_adapter.lower(chg_moon.fsir, ms_ctx)
        self.assertEqual(ms_patch.status, "blocked")
        self.assertIn("comm.dispatcher=moonep", ms_patch.unsupported)


class TestCarbonAConstraintCounterexamples(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ConstraintEngine()
        self.ms_prof = load_profile("ms_v3_moe")
        self.tt_prof = load_profile("tt_v4_graph")
        self.ms_ctx = _make_ctx(self.ms_prof, world_size=16)
        self.tt_ctx = _make_ctx(self.tt_prof, world_size=16)

    def test_ep_dp_double_count_and_stale_group_rejected(self) -> None:
        base = MindSpeedAdapter().normalize({}, self.ms_ctx)
        # Mutating EP from 8 to 4 WITHOUT rebuilding groups leaves size-8 EP groups -> must fail!
        stale_ep = replace(base, parallel=replace(base.parallel, ep=4))
        res = self.engine.check(_make_candidate(stale_ep), self.ms_ctx)
        self.assertEqual(res.verdict, "reject")
        self.assertTrue(any(i.code == "GROUP_MISMATCH" and i.lesson_id == "LL-TRAIN-001" for i in res.issues))

        # Multiplying EP into world_size (double-counting ranks) -> WORLD_SIZE reject
        double_cnt = replace(base, parallel=replace(base.parallel, dp_replicate=16))
        res_dc = self.engine.check(_make_candidate(double_cnt), self.ms_ctx)
        self.assertEqual(res_dc.verdict, "reject")
        self.assertTrue(any(i.code == "WORLD_SIZE" for i in res_dc.issues))

    def test_dualpipev_critical_accum_boundary_and_exclusions(self) -> None:
        adapter = MindSpeedAdapter()
        # PP=2 requires accum >= 2*PP - 1 = 3 and fsdp != 'custom'
        # accum=2 (< 3) must fail with LL-TRAIN-006
        dpv_bad = adapter.normalize(
            {"pp": 2, "fsdp": "fsdp2", "schedule": "dualpipev", "micro_tokens": 8192, "accum": 2},
            self.ms_ctx,
        )
        res_bad = self.engine.check(_make_candidate(dpv_bad), self.ms_ctx)
        self.assertEqual(res_bad.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-006" for i in res_bad.issues))

        # accum=4 (>= 3), PP=2, fsdp='fsdp2', dw_detach=True must PASS!
        dpv_ok = adapter.normalize(
            {
                "pp": 2,
                "fsdp": "fsdp2",
                "schedule": "dualpipev",
                "micro_tokens": 4096,
                "accum": 4,
                "options": {"dw_detach": True, "grouped_gemm": True},
            },
            self.ms_ctx,
        )
        res_ok = self.engine.check(_make_candidate(dpv_ok), self.ms_ctx)
        self.assertEqual(res_ok.verdict, "pass", msg=str(res_ok.issues))

        # DualPipeV + custom FSDP or VPP chunks must fail
        dpv_custom = replace(dpv_ok, parallel=replace(dpv_ok.parallel, fsdp="custom"))
        self.assertEqual(self.engine.check(_make_candidate(dpv_custom), self.ms_ctx).verdict, "reject")
        dpv_vpp = replace(
            dpv_ok,
            options=replace(dpv_ok.options, chunks=(Chunk(0, (0, 1, 2, 3)), Chunk(1, (4, 5, 6, 7)))),
        )
        self.assertEqual(self.engine.check(_make_candidate(dpv_vpp), self.ms_ctx).verdict, "reject")

    def test_mc2_exclusivity_conflicts(self) -> None:
        base = MindSpeedAdapter().normalize({}, self.ms_ctx)
        # moe_mc2 + moe_overlap conflict -> LL-TRAIN-005
        conflict_1 = replace(base, options=replace(base.options, moe_mc2=True, moe_overlap=True))
        res_1 = self.engine.check(_make_candidate(conflict_1), self.ms_ctx)
        self.assertEqual(res_1.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-005" for i in res_1.issues))

        # tp_mc2 without tp > 1 and sequence_parallel -> reject
        conflict_2 = replace(base, options=replace(base.options, tp_mc2=True))
        res_2 = self.engine.check(_make_candidate(conflict_2), self.ms_ctx)
        self.assertEqual(res_2.verdict, "reject")

    def test_graph_trainer_precompiled_fallback_and_pass_order_checks(self) -> None:
        adapter = TorchTitanNPUAdapter()
        base = adapter.normalize({}, self.tt_ctx)
        auto_ok = rebuild(replace(base, graph=replace(base.graph, ep_overlap="auto")), ("graph",), self.tt_ctx).fsir
        self.assertEqual(self.engine.check(_make_candidate(auto_ok), self.tt_ctx).verdict, "pass")

        # 1. Precompiled=True skips auto schedule -> must reject attribution (LL-TRAIN-002)
        precomp = replace(auto_ok, options=replace(auto_ok.options, precompiled=True))
        res_pre = self.engine.check(_make_candidate(precomp), self.tt_ctx)
        self.assertEqual(res_pre.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-002" for i in res_pre.issues))

        # 2. Reversed pass order (schedule before metadata) -> must reject (LL-TRAIN-002)
        rev_passes = replace(
            auto_ok,
            graph=replace(auto_ok.graph, passes=("npu_moe_auto_overlap_pass", "moe_metadata_pass")),
        )
        res_rev = self.engine.check(_make_candidate(rev_passes), self.tt_ctx)
        self.assertEqual(res_rev.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-002" for i in res_rev.issues))

        # 3. Single chunk (chunks=1) on EP op under ep_overlap -> must reject
        ep_op = next(o for o in auto_ok.comm.ops if "ep" in o.group)
        bad_chunks = replace(
            auto_ok,
            comm=replace(
                auto_ok.comm,
                ops=tuple(replace(o, chunks=1) if o.id == ep_op.id else o for o in auto_ok.comm.ops),
            ),
        )
        self.assertEqual(self.engine.check(_make_candidate(bad_chunks), self.tt_ctx).verdict, "reject")

    def test_hmc_moonep_and_expert_dedup_limits(self) -> None:
        adapter = TorchTitanNPUAdapter()
        base = adapter.normalize({}, self.tt_ctx)

        # HMC rejects external ep_overlap != 'off' and TP > 1
        hmc_ok = rebuild(replace(base, comm=replace(base.comm, dispatcher="hmc")), ("comm",), self.tt_ctx).fsir
        self.assertEqual(self.engine.check(_make_candidate(hmc_ok), self.tt_ctx).verdict, "pass")
        hmc_bad = replace(hmc_ok, graph=replace(hmc_ok.graph, ep_overlap="fixed"))
        res_hmc = self.engine.check(_make_candidate(hmc_bad), self.tt_ctx)
        self.assertEqual(res_hmc.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-007" for i in res_hmc.issues))

        # MoonEP rejects dispatch_quant=True
        moon_bad = rebuild(
            replace(
                base,
                comm=replace(base.comm, dispatcher="moonep"),
                options=replace(base.options, dispatch_quant=True),
            ),
            ("comm",),
            self.tt_ctx,
        ).fsir
        self.assertEqual(self.engine.check(_make_candidate(moon_bad), self.tt_ctx).verdict, "reject")

        # disable_expert_replication: passes at W=16 (shard=2 * EP=8 = 16 <= 32 experts) in eager explicit mesh,
        # rejects at W=64 (shard=8 * EP=8 = 64 > 32 experts)!
        dedup_16 = adapter.normalize(
            {"mode": "eager", "backend": "none", "mesh": "explicit", "options": {"disable_expert_replication": True}},
            self.tt_ctx,
        )
        self.assertEqual(self.engine.check(_make_candidate(dedup_16), self.tt_ctx).verdict, "pass")

        ctx_64 = _make_ctx(self.tt_prof, world_size=64)
        dedup_64 = adapter.normalize(
            {"mode": "eager", "backend": "none", "mesh": "explicit", "options": {"disable_expert_replication": True}},
            ctx_64,
        )
        res_64 = self.engine.check(_make_candidate(dedup_64), ctx_64)
        self.assertEqual(res_64.verdict, "reject")
        self.assertTrue(any(i.rule == "tt_expert_replication" for i in res_64.issues))

    def test_misordered_ranks_duplicate_megakernel_ownership_and_deadlocks(self) -> None:
        base = TorchTitanNPUAdapter().normalize({}, self.tt_ctx)

        # 1. Misordered ranks inside a group -> RANK_ORDER
        g0 = base.parallel.groups[0]
        rev_g0 = replace(g0, ranks=tuple(reversed(g0.ranks)))
        bad_grp_fsir = replace(base, parallel=replace(base.parallel, groups=(rev_g0, *base.parallel.groups[1:])))
        dom_issues = check_domains(bad_grp_fsir)
        self.assertTrue(any(i.code == "RANK_ORDER" for i in dom_issues))

        # 2. Invalid rank_order permutation -> RANK_ORDER
        bad_perm = replace(base, parallel=replace(base.parallel, rank_order=(0, 0, *range(2, 16))))
        self.assertTrue(any(i.code == "RANK_ORDER" for i in check_domains(bad_perm)))

        # 3. Megakernel duplicate Op ownership (held by both external Node AND KIR.internal_comm) -> LL-TRAIN-007
        op_id = base.comm.ops[0].id
        dup_kir = replace(base.kir[0], internal_comm=(op_id,))
        dup_fsir = replace(
            base,
            kir=(dup_kir, *base.kir[1:]),
            edges=(*base.edges, Edge(dup_kir.id, op_id, "fuses", "megakernel")),
        )
        dep_issues = check_dependencies(dup_fsir)
        self.assertTrue(any(i.rule == "op_ownership" and i.lesson_id == "LL-TRAIN-007" for i in dep_issues))

        # 4. Cross-stream FIFO + wait cycle deadlock detection
        f_pair, pair_ctx = pair()
        # Add c1, c2 on compute and m1, m2 on comm where m2 -> c1 and c2 -> m1 (cycle with stream FIFO c1->c2 & m1->m2)
        op_ar2 = replace(f_pair.comm.ops[0], id="ar2")
        deadlock_nodes = (
            Node("c1", "forward", 0, "compute", "kf", "step", ("m2",)),
            Node("c2", "backward", 0, "compute", "kb", "step", ()),
            Node("m1", "backward", 0, "comm", "ar", "step", ("c2",)),
            Node("m2", "backward", 0, "comm", "ar2", "step", ()),
        )
        deadlock_fsir = replace(
            f_pair,
            comm=replace(f_pair.comm, ops=(f_pair.comm.ops[0], op_ar2)),
            graph=replace(f_pair.graph, nodes=deadlock_nodes),
            edges=(Edge("m1", "dp0", "binds", "domain"), Edge("m2", "dp0", "binds", "domain")),
        )
        dl_issues = check_dependencies(deadlock_fsir)
        self.assertTrue(any(i.code == "DEADLOCK" for i in dl_issues))

        # 5. Static HBM OOM & FP8 precision overflow
        oom_ctx = _make_ctx(self.tt_prof, world_size=16, hbm_bytes=512_000_000)
        res_oom = self.engine.check(_make_candidate(base), oom_ctx)
        self.assertEqual(res_oom.verdict, "reject")
        self.assertTrue(any(i.code == "HBM_OOM" for i in res_oom.issues))

        fp8_ar = replace(
            f_pair,
            comm=replace(f_pair.comm, ops=(replace(f_pair.comm.ops[0], dtype="fp8"),)),
        )
        res_fp8 = self.engine.check(_make_candidate(fp8_ar), pair_ctx)
        self.assertEqual(res_fp8.verdict, "reject")
        self.assertTrue(any(i.code == "PRECISION_OVERFLOW" for i in res_fp8.issues))


class TestCarbonATrainingHGR(unittest.TestCase):
    def test_offline_retrieval_mandatory_guards_and_posterior_idempotence(self) -> None:
        atoms = TrainingIngestor().ingest(None)
        lessons = load_lessons()
        kir_kb = KIRKnowledgeBase.load_or_default()
        hgr = TrainingHGR(atoms, lessons, kir_kb)

        ms_prof = load_profile("ms_v3_moe")
        ctx = _make_ctx(ms_prof, world_size=64)

        # CLI acceptance query: --profile ms_v3_moe --layer comm --signal incast --top-k 5
        q = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="comm",
            terms=("ep", "alltoall"),
            signals=("incast",),
            dead_ends=(),
            top_k=5,
        )
        ret = hgr.retrieve(q, ctx)
        self.assertGreaterEqual(len(ret.hits), 3)
        self.assertLessEqual(len(ret.hits), 5)
        self.assertTrue(all(h.layer == "comm" for h in ret.hits))
        self.assertGreater(ret.diversity, 0.0)
        self.assertIn("guard_ep_mesh_coverage", ret.guard_ids)
        self.assertIn("guard_hccl_tuner_first_match", ret.guard_ids)

        # Mandatory guards MUST NOT be truncated even when top_k == 1
        q_top1 = replace(q, top_k=1)
        ret_top1 = hgr.retrieve(q_top1, ctx)
        self.assertEqual(len(ret_top1.hits), 1)
        self.assertEqual(ret_top1.guard_ids, ret.guard_ids)

        # Taboo hard dead-end removes hit; soft negative applies 0.5 penalty
        top_aid = ret.hits[0].atom_id
        ret_taboo = hgr.retrieve(replace(q, dead_ends=(top_aid,)), ctx)
        self.assertNotIn(top_aid, {h.atom_id for h in ret_taboo.hits})

        q_mc2_clean = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="comm",
            terms=("moe", "mc2"),
            signals=(),
            dead_ends=(),
            top_k=6,
        )
        ret_clean = hgr.retrieve(q_mc2_clean, ctx)
        mc2_clean = next(h for h in ret_clean.hits if h.atom_id == "ATOM-MS-COMM-MOE-MC2")
        self.assertEqual(mc2_clean.penalty, 1.0)

        q_mc2_soft = Query(
            framework="mindspeed",
            profile="ms_v3_moe",
            layer="comm",
            terms=("moe", "mc2"),
            signals=(),
            dead_ends=("moe_overlap",),  # soft negative of ATOM-MS-COMM-MOE-MC2 without altering query terms
            top_k=6,
        )
        ret_soft = hgr.retrieve(q_mc2_soft, ctx)
        mc2_hit = next(h for h in ret_soft.hits if h.atom_id == "ATOM-MS-COMM-MOE-MC2")
        self.assertEqual(mc2_hit.penalty, 0.5)
        self.assertAlmostEqual(mc2_hit.score, mc2_clean.score * 0.5, places=5)

        # Refresh with V1 virtual posterior must cap maturity at L1_PATTERN (LL-TRAIN-004)
        # and repeated refresh(atoms, ()) must NOT alter existing posterior stats!
        v1_stat = Posterior(
            atom_id=top_aid,
            scope_id="ms_v3_moe",
            level="V1",
            trials=20,
            wins=19,
            maturity="L3_VALIDATED",  # deliberately over-claimed virtual maturity
            receipt_ids=(),
        )
        hgr.refresh(atoms, (v1_stat,))
        ret_after_v1 = hgr.retrieve(q, ctx)
        hit_v1 = next(h for h in ret_after_v1.hits if h.atom_id == top_aid)
        self.assertEqual(hit_v1.maturity, "L1_PATTERN")
        ucb_snapshot = hit_v1.ucb

        # Repeated ingestion refresh with empty stats preserves existing posterior stats
        re_ingested = TrainingIngestor().ingest(None)
        hgr.refresh(re_ingested, ())
        ret_idempotent = hgr.retrieve(q, ctx)
        hit_idem = next(h for h in ret_idempotent.hits if h.atom_id == top_aid)
        self.assertEqual(hit_idem.ucb, ucb_snapshot)
        self.assertEqual(hit_idem.maturity, "L1_PATTERN")

        # True V2 NPU receipt posterior can legitimately reach L3_VALIDATED
        v2_stat = Posterior(
            atom_id=top_aid,
            scope_id="ms_v3_moe",
            level="V2",
            trials=8,
            wins=7,
            maturity="L3_VALIDATED",
            receipt_ids=("rcpt_001", "rcpt_002"),
        )
        hgr.refresh((), (v2_stat,))
        ret_after_v2 = hgr.retrieve(q, ctx)
        hit_v2 = next(h for h in ret_after_v2.hits if h.atom_id == top_aid)
        self.assertEqual(hit_v2.maturity, "L3_VALIDATED")

    def test_get_adapter_helper(self) -> None:
        self.assertIsInstance(get_adapter("mindspeed"), MindSpeedAdapter)
        self.assertIsInstance(get_adapter("ms_v3_moe"), MindSpeedAdapter)
        self.assertIsInstance(get_adapter("torchtitan_npu"), TorchTitanNPUAdapter)
        self.assertIsInstance(get_adapter("tt_v4_graph"), TorchTitanNPUAdapter)
        with self.assertRaises(ValueError):
            get_adapter("unknown_fw")

    def test_kir_leaf_retrieval_and_coupling_channels(self) -> None:
        atoms = TrainingIngestor().ingest(None)
        lessons = load_lessons()
        kir_kb = KIRKnowledgeBase.load_or_default()
        hgr = TrainingHGR(atoms, lessons, kir_kb)
        tt_prof = load_profile("tt_v4_graph")
        ctx = _make_ctx(tt_prof, world_size=16)

        q_kir = Query(
            framework="torchtitan_npu",
            profile="tt_v4_graph",
            layer="kir",
            terms=("hmc", "megakernel", "grouped_gemm"),
            signals=("launch_tax",),
            dead_ends=(),
            top_k=5,
        )
        ret_kir = hgr.retrieve(q_kir, ctx)
        self.assertGreaterEqual(len(ret_kir.hits), 2)
        hmc_hit = next(h for h in ret_kir.hits if h.atom_id == "ATOM-TT-KIR-HMC-MEGAMOE")
        self.assertIn("LL-TRAIN-007", hmc_hit.lesson_ids)
        self.assertIn("guard_tt_hmc_megakernel_ownership", ret_kir.guard_ids)

    def test_ccu_layer0_alltoallv_asymmetry_p2p_and_anticipatory_rules(self) -> None:
        engine = ConstraintEngine()
        tt_prof = load_profile("tt_v4_graph")
        ctx = _make_ctx(tt_prof, world_size=16)
        adapter = TorchTitanNPUAdapter()
        base = adapter.normalize({}, ctx)

        # 1. CCU_SCHED on reduce_scatter without netlayer 0 must fail with LL-TRAIN-003
        rs_op = next(o for o in base.comm.ops if o.kind == "reduce_scatter")
        bad_ccu = replace(
            base,
            comm=replace(
                base.comm,
                ops=tuple(
                    replace(o, engine="CCU_SCHED", netlayers=(1,)) if o.id == rs_op.id else o
                    for o in base.comm.ops
                ),
            ),
        )
        res_ccu = engine.check(_make_candidate(bad_ccu), ctx)
        self.assertEqual(res_ccu.verdict, "reject")
        self.assertTrue(any(i.lesson_id == "LL-TRAIN-003" for i in res_ccu.issues))

        # 2. DeepEP AllToAllV with asymmetric matrix must fail domain check
        deepep_f = rebuild(
            replace(base, comm=replace(base.comm, dispatcher="deepep")),
            ("comm",),
            ctx,
        ).fsir
        self.assertEqual(engine.check(_make_candidate(deepep_f), ctx).verdict, "pass")
        a2av_op = next(o for o in deepep_f.comm.ops if o.kind == "alltoallv")
        bad_mat = [list(r) for r in a2av_op.matrix]
        bad_mat[0][1] += 32
        bad_mat[1][2] -= 32  # total sum unchanged, symmetry broken!
        bad_a2av = replace(
            deepep_f,
            comm=replace(
                deepep_f.comm,
                ops=tuple(
                    replace(o, matrix=tuple(tuple(r) for r in bad_mat)) if o.id == a2av_op.id else o
                    for o in deepep_f.comm.ops
                ),
            ),
        )
        self.assertTrue(any(i.code == "COUNT_MISMATCH" for i in check_domains(bad_a2av)))

        # 3. Anticipatory routing requires PP == 1; VirtualOptimizer rejects Muon
        antic_bad = adapter.normalize(
            {"pp": 2, "mode": "eager", "backend": "none", "options": {"anticipatory": True, "max_rollbacks": 2}},
            ctx,
        )
        self.assertEqual(engine.check(_make_candidate(antic_bad), ctx).verdict, "reject")

        virt_muon_bad = adapter.normalize(
            {"optimizer": "muon", "options": {"virtual_optimizer": True}},
            ctx,
        )
        self.assertEqual(engine.check(_make_candidate(virt_muon_bad), ctx).verdict, "reject")

        # 4. P2P forward/backward byte mismatch rejected in check_domains
        pp2_f = adapter.normalize({"pp": 2, "mode": "eager", "backend": "none"}, ctx)
        self.assertEqual(engine.check(_make_candidate(pp2_f), ctx).verdict, "pass")
        p2p_op = next(o for o in pp2_f.comm.ops if o.kind == "p2p")
        bad_p2p = replace(
            pp2_f,
            comm=replace(
                pp2_f.comm,
                ops=tuple(replace(o, bytes=o.bytes + 64) if o.id == p2p_op.id else o for o in pp2_f.comm.ops),
            ),
        )
        self.assertTrue(any(i.code == "COUNT_MISMATCH" for i in check_domains(bad_p2p)))

    def test_tp_extend_ep_ulysses_cp_overlap_and_training_store_roundtrip(self) -> None:
        engine = ConstraintEngine()
        ms_prof = load_profile("ms_v3_moe")
        ms_ctx = _make_ctx(ms_prof, world_size=16)
        ms_adapter = MindSpeedAdapter()

        # MindSpeed TP=2 + tp_extend_ep (effective EP = 2*8 = 16, divides 32 experts and W=16!) + alltoall_seq + async_permute + moe_overlap
        ms_ext = ms_adapter.normalize(
            {
                "tp": 2,
                "ep": 8,
                "dispatcher": "alltoall_seq",
                "options": {
                    "grouped_gemm": True,
                    "tp_extend_ep": True,
                    "async_permute": True,
                    "moe_overlap": True,
                    "sequence_parallel": True,
                },
            },
            ms_ctx,
        )
        res_ext = engine.check(_make_candidate(ms_ext), ms_ctx)
        self.assertEqual(res_ext.verdict, "pass", msg=str(res_ext.issues))
        p_ext = ms_adapter.lower(ms_ext, ms_ctx)
        self.assertEqual(p_ext.status, "ready")
        self.assertEqual(fsir_id(ms_adapter.readback(p_ext, ms_ctx)), fsir_id(ms_ext))

        # MindSpeed Ulysses CP factor roundtrip
        ms_uly = ms_adapter.normalize({"cp": 2, "ulysses": 2}, ms_ctx)
        self.assertEqual(engine.check(_make_candidate(ms_uly), ms_ctx).verdict, "pass")
        p_uly = ms_adapter.lower(ms_uly, ms_ctx)
        self.assertEqual(p_uly.status, "ready")
        self.assertEqual(fsir_id(ms_adapter.readback(p_uly, ms_ctx)), fsir_id(ms_uly))

        # TorchTitan CP=2 + cp_overlap + V4.1 outer accum=2 with ep_overlap='fixed'
        tt_prof = load_profile("tt_v4_graph")
        tt_ctx = _make_ctx(tt_prof, world_size=16)
        tt_adapter = TorchTitanNPUAdapter()
        tt_cp = tt_adapter.normalize(
            {"cp": 2, "accum": 2, "ep_overlap": "fixed", "cp_overlap": True},
            tt_ctx,
        )
        res_cp = engine.check(_make_candidate(tt_cp), tt_ctx)
        self.assertEqual(res_cp.verdict, "pass", msg=str(res_cp.issues))
        p_cp = tt_adapter.lower(tt_cp, tt_ctx)
        self.assertEqual(p_cp.status, "ready")
        self.assertEqual(fsir_id(tt_adapter.readback(p_cp, tt_ctx)), fsir_id(tt_cp))

        # Verify all Carbon A records persist and reload cleanly in Astra's TrainingStore
        atoms = TrainingIngestor().ingest(None)
        lessons = load_lessons()
        hgr = TrainingHGR(atoms, lessons, KIRKnowledgeBase())
        retrieval = hgr.retrieve(
            Query("torchtitan_npu", "tt_v4_graph", "graph", ("overlap",), ("comm_exposed",), (), 3),
            tt_ctx,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            k_prof = store.put(tt_prof)
            k_fsir = store.put(tt_cp)
            k_res = store.put(res_cp)
            k_patch = store.put(p_cp)
            k_ret = store.put(retrieval)
            k_atom = store.put(atoms[0])
            k_les = store.put(lessons[0])
            self.assertEqual(store.get(k_prof, Profile), tt_prof)
            self.assertEqual(store.get(k_fsir, FSIR), tt_cp)
            self.assertEqual(store.get(k_res, type(res_cp)), res_cp)
            self.assertEqual(store.get(k_patch, type(p_cp)), p_cp)
            self.assertEqual(store.get(k_ret, type(retrieval)), retrieval)
            self.assertEqual(store.get(k_atom, Atom), atoms[0])
            self.assertEqual(store.get(k_les, type(lessons[0])), lessons[0])

    def test_offline_synthetic_repo_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ms_fm = root / "ms_repo" / "mindspeed" / "features_manager"
            (ms_fm / "moe").mkdir(parents=True)
            (ms_fm / "__init__.py").write_text("def add_megatron_basic_features():\n    return None\n", encoding="utf-8")
            (ms_fm / "moe" / "moe_alltoall_overlap.py").write_text(
                "class MoEAlltoAllOverLapFeature:\n    pass\n", encoding="utf-8"
            )
            prof_ms = MindSpeedAdapter().inspect(root / "ms_repo")
            self.assertIn("opt.moe_overlap", prof_ms.capabilities)
            self.assertNotIn("sched.dualpipev", prof_ms.capabilities)

            tt_pkg = root / "tt_repo" / "torchtitan_npu"
            (tt_pkg / "config").mkdir(parents=True)
            (tt_pkg / "override" / "common").mkdir(parents=True)
            (tt_pkg / "config" / "configs.py").write_text(
                "class QuantizationExtensionConfig:\n    pass\n", encoding="utf-8"
            )
            (tt_pkg / "override" / "common" / "hmc_megamoe.py").write_text(
                "class MegaMoeRoutedExperts:\n    pass\n", encoding="utf-8"
            )
            prof_tt = TorchTitanNPUAdapter().inspect(root / "tt_repo")
            self.assertIn("comm.hmc", prof_tt.capabilities)
            self.assertIn("dtype.fp8", prof_tt.capabilities)


if __name__ == "__main__":
    unittest.main()
