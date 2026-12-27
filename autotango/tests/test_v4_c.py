"""Unit tests for Carbon C: topology, extended HCCL-VM, Chip-to-System virtual env, and calibration."""
from __future__ import annotations

import math
import os
import stat
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

from autotango.tests.training_fixtures import PAIR, pair, sample_result
from autotango.training.calibration import (
    Sim2RealCalibrationMemory,
    default_pair_bucket,
    make_calibration_bucket,
    size_bucket,
    skew_bucket,
)
from autotango.training.contracts import (
    FSIR,
    CommIR,
    Edge,
    Event,
    GraphIR,
    Group,
    KIR,
    Metrics,
    Node,
    Op,
    Options,
    ParallelIR,
    Plane,
    Profile,
    Receipt,
    Resource,
    Result,
    SchedIR,
    Shape,
    Topology,
    TrainingGenome,
    VM,
    Workload,
    decode,
    digest,
    encode,
    fsir_id,
)
from autotango.training.hccl_vm_ext import (
    HCCLVMBridge,
    Launch,
    ManagedVMExecutor,
    check_collectives,
    emit_tuner,
    plan_collective,
    simulate_tuner_first_hit,
)
from autotango.training.ports import Calibration, Candidate, RunContext, VMPlan
from autotango.training.storage import TrainingStore, safe_payload
from autotango.training.topology import (
    UnreachableRouteError,
    builtin_topology,
    load_topology,
    parse_topology_text,
    route,
    validate_topology,
)
from autotango.training.virtual_env import (
    ChipToSystemComponentTree,
    StatefulL2CacheSimulator,
    VirtualTrainingEnv,
)

SEEDS_DIR = Path(__file__).resolve().parents[1] / "assets" / "training" / "seeds"


def _make_candidate(fsir: FSIR, operator: str = "init") -> Candidate:
    fid = fsir_id(fsir)
    g_body = {
        "fsir_id": fid,
        "parent_ids": (),
        "operator": operator,
        "touched": ("comm",),
        "seed": 17,
        "generation": 0,
    }
    genome = TrainingGenome(
        genome_id=digest(g_body),
        fsir_id=fid,
        parent_ids=(),
        operator=operator,
        touched=("comm",),
        seed=17,
        generation=0,
    )
    return Candidate(fsir=fsir, genome=genome)


def _write_fake_hvm_cli(directory: Path, mode: str) -> Path:
    """Create a real executable Python CLI script speaking the `(hvm)$>` protocol over a pty."""
    script_path = directory / f"fake_hccl_vm_{mode}.py"
    body = f"""#!/usr/bin/env python3
import sys
import time

mode = {mode!r}
if len(sys.argv) < 3 or sys.argv[1] != "start":
    sys.exit(2)

while True:
    sys.stdout.write("(hvm)$> ")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        break
    cmd = line.strip()
    if cmd == "exit":
        sys.stdout.write("bye\\n")
        sys.stdout.flush()
        sys.exit(0)
    elif cmd.startswith("hccl-vm plugin install"):
        sys.stdout.write("plugin runner installed\\n")
    elif cmd.startswith("hccl-vm mock-comm"):
        sys.stdout.write("mock domain ready\\n")
    elif cmd == "hccl-vm plugin run @checker":
        if mode == "timeout":
            time.sleep(10.0)
        elif mode == "checker_fail":
            sys.stdout.write("Checker detected rank mismatch\\n")
        elif mode == "silent_no_checker":
            sys.stdout.write("Checker skipped output\\n")
        else:
            sys.stdout.write("Checker Result: All Success\\n")
    else:
        ranks = 2 if "2p" in mode else 8
        for r in range(ranks):
            sys.stdout.write(f"rankId: {{r}}, output: [ 0 8 16 24 ]\\n")
        if mode == "self_fail":
            sys.stdout.write("verify failed on rank 0\\n")
    sys.stdout.flush()
"""
    script_path.write_text(body, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
    return script_path


class TestTopologyAndSeeds(unittest.TestCase):
    def test_seed_topologies_950dt_and_validation(self) -> None:
        expected = {"a5_16": 16, "a5_64": 64, "a5_1024": 1024}
        for name, ws in expected.items():
            path = SEEDS_DIR / f"{name}.yaml"
            self.assertTrue(path.is_file(), f"missing seed file {name}.yaml")
            topo = load_topology(path)
            self.assertEqual(topo.topology_id, name)
            self.assertEqual(topo.arch, "950DT")
            self.assertEqual(topo.world_size, ws)
            self.assertEqual(validate_topology(topo), [])
            safe_payload(topo)

        # Builtin scenario presets (single-domain 8x8, Clos, 1024 4D UB-Mesh).
        for preset in ("a5_16", "a5_64", "a5_64_single_mesh", "a5_64_clos", "a5_1024", "a5_1024_ubmesh"):
            t = builtin_topology(preset)
            self.assertEqual(t.arch, "950DT")
            self.assertEqual(validate_topology(t), [])

    def test_restricted_yaml_rejects_unsafe_constructs(self) -> None:
        bad_docs = [
            # Duplicate key
            "schema: autotango.topology.v1\nschema: autotango.topology.v1\n",
            # Anchor & alias
            "schema: &a autotango.topology.v1\ntopology_id: *a\n",
            # Tag
            "schema: !custom autotango.topology.v1\n",
            # Merge key
            "schema: autotango.topology.v1\n<<: base\n",
            # Tab indentation
            "schema: autotango.topology.v1\n\ttopology_id: bad\n",
            # Undeclared field
            (
                "schema: autotango.topology.v1\ntopology_id: t1\narch: 950DT\nworld_size: 2\n"
                "hbm_bytes: 1000\npeak_flops_s: 1000\nhbm_bytes_s: 1000\nextra_field: 1\n"
                "planes:\n  - netlayer: 0\n    kind: nd_fullmesh\n    dims: [2]\n"
                "    group_size: 2\n    alpha_ns: 5\n    bytes_s: 100\n    sharing: directed_link\n"
            ),
        ]
        for doc in bad_docs:
            with self.assertRaises(ValueError):
                parse_topology_text(doc)

        # Invalid structural topology rules flagged by validate_topology.
        bad_topo = Topology(
            "autotango.topology.v1",
            "bad16",
            "950DT",
            16,
            10**9,
            10**12,
            10**11,
            (
                Plane(0, "nd_fullmesh", (3, 3), 8, 500, 10**11, "directed_link", ((0, 0),)),
                Plane(0, "clos", (3, 2), 10, 1000, 10**11, "leaf_uplink", ()),
            ),
        )
        issues = validate_topology(bad_topo)
        rules = {i.rule for i in issues}
        self.assertIn("mesh_dims_product", rules)
        self.assertIn("disabled_pairs", rules)
        self.assertIn("unique_netlayer", rules)
        self.assertIn("plane_group_size", rules)
        self.assertIn("clos_dims", rules)

    def test_intra_domain_cross_domain_and_disabled_pair_routing(self) -> None:
        topo = load_topology(SEEDS_DIR / "a5_16.yaml")
        # Intra-domain (ranks 0 and 5 are in block 0 of netlayer 0 fullmesh).
        intra_links = route(topo, 0, 5, (0, 1), flow=0)
        self.assertEqual(intra_links, ("nl0:link:0->5",))
        self.assertEqual(route(topo, 3, 3, (0, 1), flow=0), ())

        # Cross-domain (rank 0 in leaf 0, rank 9 in leaf 1 -> must route over netlayer 1 Clos).
        cross_f0 = route(topo, 0, 9, (0, 1), flow=0)
        cross_f1 = route(topo, 0, 9, (0, 1), flow=1)
        self.assertEqual(
            cross_f0,
            ("nl1:ep_tx:0", "nl1:up:b0:l0->s0", "nl1:down:b0:s0->l1", "nl1:ep_rx:9"),
        )
        self.assertEqual(
            cross_f1,
            ("nl1:ep_tx:0", "nl1:up:b0:l0->s1", "nl1:down:b0:s1->l1", "nl1:ep_rx:9"),
        )

        # Cross-domain fails on netlayer 0 alone.
        with self.assertRaises(UnreachableRouteError):
            route(topo, 0, 9, (0,), flow=0)

        # Disabled directed pair detection & multi-layer failover.
        p0_broken = replace(topo.planes[0], disabled_pairs=((0, 5),))
        topo_broken = replace(topo, planes=(p0_broken, topo.planes[1]))
        with self.assertRaises(UnreachableRouteError):
            route(topo_broken, 0, 5, (0,), flow=0)
        # Failover to netlayer 1 same-leaf Clos when netlayer 1 is permitted.
        failover = route(topo_broken, 0, 5, (0, 1), flow=0)
        self.assertEqual(failover, ("nl1:ep_tx:0", "nl1:ep_rx:5"))

    def test_1024_on_demand_and_4d_ubmesh_routing(self) -> None:
        topo_clos = load_topology(SEEDS_DIR / "a5_1024.yaml")
        # Intra-rack 2D mesh [8, 8]: 0 -> 9 traverses 0->8 then 8->9.
        self.assertEqual(route(topo_clos, 0, 9, (0, 1), flow=0), ("nl0:link:0->8", "nl0:link:8->9"))
        # Inter-rack Clos [16, 8]: 0 (leaf 0) -> 1023 (leaf 15) on spine (flow % 8).
        inter = route(topo_clos, 0, 1023, (0, 1), flow=5)
        self.assertEqual(
            inter,
            ("nl1:ep_tx:0", "nl1:up:b0:l0->s5", "nl1:down:b0:s5->l15", "nl1:ep_rx:1023"),
        )

        topo_4d = builtin_topology("a5_1024_ubmesh")
        hops_4d = route(topo_4d, 0, 1023, (0, 1), flow=0)
        self.assertEqual(len(hops_4d), 4)
        self.assertTrue(all(h.startswith("nl1:link:") for h in hops_4d))


class TestReferenceVectorAndReplay(unittest.TestCase):
    def test_pair_golden_reference_90ns(self) -> None:
        f, ctx = pair()
        self.assertEqual(
            fsir_id(f),
            "94091364eb35922b13ec41a5e52d6e9e8fe8d48a228b55b3040f1f8154dd41f9",
        )
        env = VirtualTrainingEnv()
        cand = _make_candidate(f)
        sim = env.simulate(cand, ctx)

        expected = sample_result()
        self.assertEqual(sim.result.verdict, "pass")
        self.assertEqual(sim.result.level, "V1")
        self.assertEqual(sim.result.backend, "python")
        self.assertIsNotNone(sim.result.metrics)
        assert sim.result.metrics is not None
        self.assertEqual(sim.result.metrics.step_ns, 90)
        self.assertEqual(sim.result.metrics.mfu, expected.metrics.mfu)  # type: ignore[union-attr]
        self.assertEqual(sim.result.metrics.peak_hbm_bytes, 0)
        self.assertEqual(sim.result.metrics.bubble_ratio, 0.0)
        self.assertEqual(sim.result.metrics.comm_exposed_ratio, expected.metrics.comm_exposed_ratio)  # type: ignore[union-attr]
        self.assertEqual(sim.result.vm, VM("skip", "skip", "skip", (), None))

        # Check exact per-rank event intervals [0,20), [20,60), [60,80), [80,90).
        for rank in (0, 1):
            r_evs = [e for e in sim.events if e.rank == rank]
            intervals = [(e.node_id, e.start_ns, e.end_ns, e.kind) for e in r_evs]
            self.assertEqual(
                intervals,
                [
                    ("f", 0, 20, "compute"),
                    ("b", 20, 60, "compute"),
                    ("r", 60, 80, "comm"),
                    ("u", 80, 90, "compute"),
                ],
            )

        # Verify wire decode/encode & content-addressed TrainingStore trace compatibility.
        decoded_res = decode(Result, encode(sim.result))
        self.assertEqual(decoded_res, sim.result)
        for ev in sim.events:
            self.assertEqual(decode(Event, encode(ev)), ev)
        with tempfile.TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            trace_key = store.put(list(sim.events))
            self.assertEqual(trace_key, sim.result.trace_id)

        # Direct expand -> replay -> measure pipeline matches simulate().
        tasks = env.expand(f, ctx)
        replayed = env.replay(tasks, ctx)
        measured = env.measure(replayed, f, ctx)
        self.assertEqual(measured, sim.result.metrics)

    def test_same_stream_vs_cross_stream_overlap_and_hbm_contention(self) -> None:
        f, ctx = pair()
        # Add an independent backward compute node `b2` that runs alongside comm `r`.
        kir_b2 = KIR("kb2", "linear_bwd2", (), None, 3000, 50, 0, ())
        res_b2 = Resource("linear_bwd2", 1, 0, 1.0, 0, 0)
        prof = replace(ctx.profile, resources=(*ctx.profile.resources, res_b2))
        ctx_ext = replace(ctx, profile=prof)

        # 1. Same stream ('compute' for both b2 and r): serialized, comm fully exposed.
        nodes_same = (
            Node("f", "forward", 0, "compute", "kf", "step", ()),
            Node("b", "backward", 0, "compute", "kb", "step", ("f",)),
            Node("r", "backward", 0, "compute", "ar", "step", ("b",)),
            Node("b2", "backward", 0, "compute", "kb2", "step", ("b",)),
            Node("u", "update", 0, "compute", "ku", "step", ("r", "b2")),
        )
        f_same = replace(f, kir=(*f.kir, kir_b2), graph=replace(f.graph, nodes=nodes_same))

        # 2. Cross stream ('comm' for r, 'compute' for b2): r overlaps behind 30ns b2!
        nodes_cross = (
            Node("f", "forward", 0, "compute", "kf", "step", ()),
            Node("b", "backward", 0, "compute", "kb", "step", ("f",)),
            Node("r", "backward", 0, "comm", "ar", "step", ("b",)),
            Node("b2", "backward", 0, "compute", "kb2", "step", ("b",)),
            Node("u", "update", 0, "compute", "ku", "step", ("r", "b2")),
        )
        f_cross = replace(f, kir=(*f.kir, kir_b2), graph=replace(f.graph, nodes=nodes_cross))

        env = VirtualTrainingEnv()
        sim_same = env.simulate(_make_candidate(f_same), ctx_ext)
        sim_cross = env.simulate(_make_candidate(f_cross), ctx_ext)
        assert sim_same.result.metrics is not None and sim_cross.result.metrics is not None

        self.assertEqual(sim_same.result.metrics.step_ns, 120)
        self.assertLess(sim_cross.result.metrics.step_ns, sim_same.result.metrics.step_ns)
        self.assertEqual(sim_cross.result.metrics.comm_exposed_ratio, 0.0)
        self.assertGreater(sim_same.result.metrics.comm_exposed_ratio, 0.0)

        # 3. Heavy HBM memory-bound b2 + comm overlap contends on shared rank HBM bandwidth.
        kir_mem_heavy = KIR("kb2", "linear_bwd2", (), None, 100, 300, 0, ())
        f_mem_overlap = replace(f_cross, kir=(*f.kir, kir_mem_heavy))
        sim_mem = env.simulate(_make_candidate(f_mem_overlap), ctx_ext)
        assert sim_mem.result.metrics is not None
        # Solo b2 would take 30ns (60..90) + u 10ns = 100ns if HBM were doubled,
        # but shared HBM contention stretches the overlapped window beyond 100ns!
        self.assertGreater(sim_mem.result.metrics.step_ns, 100)

    def test_aiv_contention_degradation_delay_and_overcommit(self) -> None:
        f, ctx = pair()
        # 64-AIV chip where pure vector compute runs concurrently with AIV-engine AllReduce.
        kir_vec = KIR("kvec", "rmsnorm_bwd", (), None, 6400, 64, 0, ())
        ar_aiv = replace(f.comm.ops[0], engine="AIV", bytes=400)
        nodes_ov = (
            Node("f", "forward", 0, "compute", "kf", "step", ()),
            Node("b", "backward", 0, "compute", "kb", "step", ("f",)),
            Node("r", "backward", 0, "comm", "ar", "step", ("b",)),
            Node("v", "backward", 0, "vec_stream", "kvec", "step", ("b",)),
            Node("u", "update", 0, "compute", "ku", "step", ("r", "v")),
        )
        f_base = replace(
            f,
            kir=(*f.kir, kir_vec),
            comm=replace(f.comm, ops=(ar_aiv,)),
            graph=replace(f.graph, nodes=nodes_ov),
        )

        def make_ctx_with_comm_aiv(comm_q: int, engine: str = "AIV") -> Tuple[FSIR, RunContext]:
            op_mod = replace(ar_aiv, engine=engine)  # type: ignore[arg-type]
            fsir_mod = replace(f_base, comm=replace(f_base.comm, ops=(op_mod,)))
            prof = replace(
                ctx.profile,
                aic=32,
                aiv=64,
                resources=(
                    Resource("linear_fwd", 32, 0, 1.0, 0, 0),
                    Resource("linear_bwd", 32, 0, 1.0, 0, 0),
                    Resource("adamw", 32, 0, 1.0, 0, 0),
                    Resource("rmsnorm_bwd", 0, 64, 1.0, 0, 0),
                    Resource("ar", 0, comm_q, 1.0, 0, 0),
                ),
            )
            return fsir_mod, replace(ctx, profile=prof)

        env = VirtualTrainingEnv()
        # Baseline: CCU_MS uses 0 AIV -> vector compute gets 100% of 64 AIVs.
        f_ccu, ctx_ccu = make_ctx_with_comm_aiv(0, engine="CCU_MS")
        sim_ccu = env.simulate(_make_candidate(f_ccu), ctx_ccu)

        # Partial AIV contention: comm occupies 32/64 AIVs -> vector throughput halved during overlap.
        f_half, ctx_half = make_ctx_with_comm_aiv(32, engine="AIV")
        sim_half = env.simulate(_make_candidate(f_half), ctx_half)

        # Full AIV saturation: comm occupies all 64/64 AIVs -> vector task delayed until comm finishes!
        f_full, ctx_full = make_ctx_with_comm_aiv(64, engine="AIV")
        sim_full = env.simulate(_make_candidate(f_full), ctx_full)

        assert sim_ccu.result.metrics and sim_half.result.metrics and sim_full.result.metrics
        v_ccu = next(e for e in sim_ccu.events if e.node_id == "v" and e.rank == 0)
        v_half = next(e for e in sim_half.events if e.node_id == "v" and e.rank == 0)
        v_full = next(e for e in sim_full.events if e.node_id == "v" and e.rank == 0)
        r_full = next(e for e in sim_full.events if e.node_id == "r" and e.rank == 0)

        self.assertGreater(v_half.end_ns - v_half.start_ns, v_ccu.end_ns - v_ccu.start_ns)
        self.assertGreaterEqual(v_full.start_ns, r_full.end_ns)
        self.assertIn(r_full.event_id, v_full.predecessors)

        # Overcommit: comm requests 72 AIVs on a 64-AIV profile -> rejected with CAPABILITY.
        f_over, ctx_over = make_ctx_with_comm_aiv(72, engine="AIV")
        sim_over = env.simulate(_make_candidate(f_over), ctx_over)
        self.assertEqual(sim_over.result.verdict, "reject")
        self.assertEqual(sim_over.result.issues[0].code, "CAPABILITY")


class TestMemoryOffloadPipelineAnd1024Scale(unittest.TestCase):
    def _build_memory_fsir(
        self,
        *,
        virtual_optimizer: bool = False,
        activation_offload: bool = False,
        hbm_budget: int = 80_000_000_000,
        accum: int = 4,
        optimizer: str = "adamw",
    ) -> Tuple[FSIR, RunContext]:
        topo = Topology(
            "autotango.topology.v1",
            "pair_mem",
            "950DT",
            2,
            hbm_budget,
            400_000_000_000_000,
            4_000_000_000_000,
            (Plane(0, "nd_fullmesh", (2,), 2, 500, 360_000_000_000, "directed_link", ()),),
        )
        shapes = tuple(
            Shape(
                layer=lid,
                params_bytes=500_000_000,
                grads_bytes=500_000_000,
                optimizer_bytes=3_000_000_000,
                activation_bytes=400_000_000,
                saved_bytes=1_200_000_000,
                local_tokens=1024,
                route_capacity=0,
            )
            for lid in range(4)
        )
        profile = Profile(
            id="mem_prof",
            arch="950DT",
            hardware_id="950DT_32_64",
            stack_rev="b2d2e775865c",
            model_digest="m0",
            data_bucket="d0",
            optimizer_digest="opt0",
            precision_policy="bf16",
            atol=1e-3,
            rtol=1e-3,
            capabilities=(),
            rules=(),
            shapes=shapes,
            aic=32,
            aiv=64,
            reserve_bytes=1_000_000_000,
            launch_ns=1500,
            resources=(
                Resource("stage_fwd", 32, 0, 0.85, 1500, 0),
                Resource("stage_bwd", 32, 0, 0.85, 1500, 0),
                Resource("adamw_step", 0, 64, 0.85, 1500, 0),
            ),
        )
        passes = ("activation_offload",) if activation_offload else ()
        fsir = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="torchtitan_npu",
            revision="c8990d9ad56f",
            profile="mem_prof",
            topology_id="pair_mem",
            workload=Workload("dense4", 4, 4096, 32, 0, 0, 1024, 1024 * 2 * accum, 8_000_000_000_000),
            sched=SchedIR("serial", 1024, accum, "none", optimizer, "bf16", ((0, 1, 2, 3),)),  # type: ignore[arg-type]
            parallel=ParallelIR(2, 1, 2, 1, 1, 1, 1, 1, "none", "dense", (0, 1), (Group("dp0", "dp", (0, 1)),)),
            graph=GraphIR(
                "eager",
                "none",
                passes,
                "off",
                False,
                (
                    Node("fwd", "forward", 0, "compute", "kf", "micro", ()),
                    Node("bwd", "backward", 0, "compute", "kb", "micro", ("fwd",)),
                    Node("grad_ar", "backward", 0, "comm", "ar", "step", ("bwd",)),
                    Node("upd", "update", 0, "compute", "ku", "step", ("grad_ar",)),
                ),
            ),
            comm=CommIR("none", (Op("ar", "dp0", "allreduce", "bf16", "sum", 2_000_000_000, (), "ring", "CCU_SCHED", (0,), 4),)),
            kir=(
                KIR("kf", "stage_fwd", (), None, 500_000_000_000, 1_000_000_000, 64_000_000, ()),
                KIR("kb", "stage_bwd", (), None, 1_000_000_000_000, 2_000_000_000, 128_000_000, ()),
                KIR("ku", "adamw_step", (), None, 20_000_000_000, 4_000_000_000, 32_000_000, ()),
            ),
            edges=(Edge("grad_ar", "dp0", "binds", "domain"),),
            options=Options(virtual_optimizer=virtual_optimizer),
        )
        ctx = RunContext("mem_run", "t0", digest([profile, topo]), profile, topo, Calibration("raw", {}, None), 17, "python")
        return fsir, ctx

    def test_virtual_optimizer_activation_offload_and_oom(self) -> None:
        env = VirtualTrainingEnv()
        f_base, ctx_base = self._build_memory_fsir()
        sim_base = env.simulate(_make_candidate(f_base), ctx_base)
        assert sim_base.result.metrics is not None

        # 1. `options.virtual_optimizer=True` swaps optimizer states over Host-Device DMA & drops peak HBM.
        f_vopt, ctx_vopt = self._build_memory_fsir(virtual_optimizer=True)
        sim_vopt = env.simulate(_make_candidate(f_vopt), ctx_vopt)
        assert sim_vopt.result.metrics is not None
        self.assertLess(sim_vopt.result.metrics.peak_hbm_bytes, sim_base.result.metrics.peak_hbm_bytes)
        dma_swap_evs = [e for e in sim_vopt.events if e.stream == "dma_swap"]
        self.assertTrue(len(dma_swap_evs) >= 4)

        # `virtual_optimizer` with Muon is rejected per §4.1.
        f_muon, ctx_muon = self._build_memory_fsir(virtual_optimizer=True, optimizer="muon")
        sim_muon = env.simulate(_make_candidate(f_muon), ctx_muon)
        self.assertEqual(sim_muon.result.verdict, "reject")
        self.assertEqual(sim_muon.result.issues[0].code, "CAPABILITY")

        # 2. `activation_offload` graph pass offloads saved activations across serial microbatches.
        f_off, ctx_off = self._build_memory_fsir(activation_offload=True)
        sim_off = env.simulate(_make_candidate(f_off), ctx_off)
        assert sim_off.result.metrics is not None
        self.assertLess(sim_off.result.metrics.peak_hbm_bytes, sim_base.result.metrics.peak_hbm_bytes)
        dma_off_evs = [e for e in sim_off.events if e.stream == "dma_offload"]
        self.assertTrue(len(dma_off_evs) >= 16)

        # 3. Tight HBM budget triggers HBM_OOM reject on baseline, while virtual_optimizer + offload fits!
        tight_budget = sim_vopt.result.metrics.peak_hbm_bytes - 2_000_000_000
        f_oom, ctx_oom = self._build_memory_fsir(hbm_budget=tight_budget)
        sim_oom = env.simulate(_make_candidate(f_oom), ctx_oom)
        self.assertEqual(sim_oom.result.verdict, "reject")
        self.assertIsNone(sim_oom.result.metrics)
        self.assertEqual(sim_oom.result.issues[0].code, "HBM_OOM")

        f_fit, ctx_fit = self._build_memory_fsir(
            virtual_optimizer=True, activation_offload=True, hbm_budget=tight_budget
        )
        sim_fit = env.simulate(_make_candidate(f_fit), ctx_fit)
        self.assertEqual(sim_fit.result.verdict, "pass")

    def test_component_tree_and_l2_cache_traffic_simulator(self) -> None:
        _, ctx = self._build_memory_fsir()
        tree = ChipToSystemComponentTree.build(ctx.profile, ctx.topology)
        self.assertEqual(tree.arch, "950DT")
        self.assertEqual(tree.aic_cores, 32)
        self.assertEqual(tree.aiv_cores, 64)
        self.assertEqual(tree.l2_capacity_bytes, 128 * 1024 * 1024)
        self.assertEqual(len(tree.root.children), 3)

        l2 = StatefulL2CacheSimulator(capacity_bytes=1024)
        hit0, miss0, wb0 = l2.access("act_a", 512, is_write=True)
        self.assertEqual((hit0, miss0, wb0), (0, 512, 0))
        # Second read hits resident L2 line.
        hit1, miss1, wb1 = l2.access("act_a", 512, is_write=False)
        self.assertEqual((hit1, miss1, wb1), (512, 0, 0))
        # Streaming write larger than L2 evicts dirty `act_a` and causes writeback traffic.
        hit2, miss2, wb2 = l2.access("big_comm", 2048, is_write=True)
        self.assertEqual((hit2, miss2, wb2), (0, 2048, 512))

    def test_pipeline_1f1b_bubble_ratio_and_dualpipev_constraints(self) -> None:
        topo = Topology(
            "autotango.topology.v1",
            "pp2",
            "950DT",
            2,
            80_000_000_000,
            100_000_000_000,
            10_000_000_000,
            (Plane(0, "nd_fullmesh", (2,), 2, 5, 10_000_000_000, "directed_link", ()),),
        )
        prof = Profile(
            "pp_prof",
            "950DT",
            "pp2",
            "b2d2e775865c",
            "m",
            "d",
            "o",
            "bf16",
            1e-3,
            1e-3,
            (),
            (),
            (Shape(0, 1000, 1000, 2000, 500, 2000, 8, 0), Shape(1, 1000, 1000, 2000, 500, 2000, 8, 0)),
            1,
            1,
            0,
            0,
            (
                Resource("fwd_op", 1, 0, 1.0, 0, 0),
                Resource("bwd_op", 1, 0, 1.0, 0, 0),
                Resource("upd_op", 1, 0, 1.0, 0, 0),
            ),
        )
        fsir_pp = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="mindspeed",
            revision="b2d2e775865c",
            profile="pp_prof",
            topology_id="pp2",
            workload=Workload("pp_tiny", 2, 16, 1, 0, 0, 8, 32, 40000),
            sched=SchedIR("1f1b", 8, 4, "none", "adamw", "bf16", ((0,), (1,))),
            parallel=ParallelIR(
                2,
                1,
                1,
                1,
                2,
                1,
                1,
                1,
                "none",
                "dense",
                (0, 1),
                (
                    Group("pp0", "pp", (0, 1)),
                    Group("p2p_f", "p2p", (0, 1)),
                    Group("p2p_b", "p2p", (1, 0)),
                ),
            ),
            graph=GraphIR(
                "eager",
                "none",
                (),
                "off",
                False,
                (
                    Node("f0", "forward", 0, "compute", "kf", "micro", ()),
                    Node("send_f", "forward", 0, "comm", "op_pf", "micro", ("f0",)),
                    Node("f1", "forward", 1, "compute", "kf", "micro", ("send_f",)),
                    Node("b1", "backward", 1, "compute", "kb", "micro", ("f1",)),
                    Node("send_b", "backward", 1, "comm", "op_pb", "micro", ("b1",)),
                    Node("b0", "backward", 0, "compute", "kb", "micro", ("send_b",)),
                    Node("u0", "update", 0, "compute", "ku", "step", ("b0",)),
                    Node("u1", "update", 1, "compute", "ku", "step", ("b1",)),
                ),
            ),
            comm=CommIR(
                "none",
                (
                    Op("op_pf", "p2p_f", "p2p", "bf16", "none", 50, (), "direct", "CCU_MS", (0,), 1),
                    Op("op_pb", "p2p_b", "p2p", "bf16", "none", 50, (), "direct", "CCU_MS", (0,), 1),
                ),
            ),
            kir=(
                KIR("kf", "fwd_op", (), None, 2000, 100, 0, ()),
                KIR("kb", "bwd_op", (), None, 4000, 100, 0, ()),
                KIR("ku", "upd_op", (), None, 1000, 100, 0, ()),
            ),
            edges=(),
            options=Options(),
        )
        ctx = RunContext("pp_run", "t0", digest([prof, topo]), prof, topo, Calibration("raw", {}, None), 17, "python")
        env = VirtualTrainingEnv()
        sim = env.simulate(_make_candidate(fsir_pp), ctx)
        self.assertEqual(sim.result.verdict, "pass")
        assert sim.result.metrics is not None
        self.assertGreater(sim.result.metrics.bubble_ratio, 0.0)
        self.assertTrue(any(e.kind == "bubble" for e in sim.events))

        # DualPipeV rejects accum < 2*PP - 1 (with PP=2, accum=2 < 3).
        bad_dpv = replace(
            fsir_pp,
            workload=replace(fsir_pp.workload, layers=4, step_tokens=16),
            sched=replace(fsir_pp.sched, schedule="dualpipev", accum=2, pipeline_stages=((0, 1), (2, 3))),
        )
        sim_bad_dpv = env.simulate(_make_candidate(bad_dpv), ctx)
        self.assertEqual(sim_bad_dpv.result.verdict, "reject")

    def test_1024_rank_sparse_alltoallv_and_full_step_replay_speed(self) -> None:
        topo_1024 = load_topology(SEEDS_DIR / "a5_1024.yaml")
        # 16 EP groups of 64 ranks + 64 DP groups of 16 ranks -> realistic 1024-card MoE step!
        groups: List[Group] = []
        comm_ops: List[Op] = []
        comm_nodes: List[Node] = []

        # Sparse top-2 routing matrix inside each 64-rank EP group (only 2 non-zero peers per rank!).
        p_ep = 64
        sparse_rows: List[Tuple[int, ...]] = []
        for i in range(p_ep):
            row = [0] * p_ep
            row[(i + 1) % p_ep] = 65536
            row[(i + 8) % p_ep] = 65536
            sparse_rows.append(tuple(row))
        sparse_mat = tuple(sparse_rows)
        mat_bytes = sum(sum(r) for r in sparse_mat)

        for ep_idx in range(16):
            ep_ranks = tuple(range(ep_idx * 64, (ep_idx + 1) * 64))
            gid = f"ep_{ep_idx}"
            oid = f"a2av_{ep_idx}"
            nid = f"moe_comm_{ep_idx}"
            groups.append(Group(gid, "ep", ep_ranks))
            comm_ops.append(Op(oid, gid, "alltoallv", "bf16", "none", mat_bytes, sparse_mat, "direct", "CCU_MS", (0, 1), 1))
            comm_nodes.append(Node(nid, "forward", 0, "comm", oid, "step", ("fwd",)))

        # World 1024-rank DP AllReduce exercising folded O(P) ring/HD over Clos!
        groups.append(Group("dp_world", "dp", tuple(range(1024))))
        comm_ops.append(
            Op("dp_ar", "dp_world", "allreduce", "bf16", "sum", 134_217_728, (), "ring", "CCU_SCHED", (0, 1), 2)
        )

        prof = Profile(
            "ms_1024_prof",
            "950DT",
            "a5_1024_hw",
            "b2d2e775865c",
            "dsv3",
            "b0",
            "adamw",
            "bf16",
            1e-3,
            1e-3,
            (),
            (),
            (Shape(0, 2_000_000_000, 2_000_000_000, 4_000_000_000, 500_000_000, 1_000_000_000, 4096, 65536),),
            32,
            64,
            2_000_000_000,
            1500,
            (
                Resource("moe_fwd", 32, 0, 0.80, 1500, 0),
                Resource("moe_bwd", 32, 0, 0.80, 1500, 0),
                Resource("adamw", 0, 64, 0.85, 1500, 0),
            ),
        )
        ep_nids = tuple(n.id for n in comm_nodes)
        nodes = (
            Node("fwd", "forward", 0, "compute", "kf", "step", ()),
            *comm_nodes,
            Node("bwd", "backward", 0, "compute", "kb", "step", ep_nids),
            Node("grad_sync", "backward", 0, "comm", "dp_ar", "step", ("bwd",)),
            Node("upd", "update", 0, "compute", "ku", "step", ("grad_sync",)),
        )
        fsir_1024 = FSIR(
            schema="autotango.fsir.v1",
            phase="train",
            framework="mindspeed",
            revision="b2d2e775865c",
            profile="ms_1024_prof",
            topology_id="a5_1024",
            workload=Workload("dsv3_1024", 1, 7168, 56, 64, 2, 4096, 4096 * 1024, 1_000_000_000_000_000),
            sched=SchedIR("serial", 4096, 1, "selective", "adamw", "bf16", ((0,),)),
            parallel=ParallelIR(1024, 64, 16, 1, 1, 1, 64, 1, "fsdp2", "ms_cp_ep", tuple(range(1024)), tuple(groups)),
            graph=GraphIR("eager", "none", (), "off", False, nodes),
            comm=CommIR("alltoall", tuple(comm_ops)),
            kir=(
                KIR("kf", "moe_fwd", (), None, 800_000_000_000, 4_000_000_000, 64_000_000, ()),
                KIR("kb", "moe_bwd", (), None, 1_600_000_000_000, 8_000_000_000, 128_000_000, ()),
                KIR("ku", "adamw", (), None, 50_000_000_000, 2_000_000_000, 32_000_000, ()),
            ),
            edges=(),
            options=Options(grouped_gemm=True),
        )
        ctx = RunContext(
            "run1024", "t1024", digest([prof, topo_1024]), prof, topo_1024, Calibration("raw", {}, None), 17, "python"
        )
        t0 = time.monotonic()
        sim = VirtualTrainingEnv().simulate(_make_candidate(fsir_1024), ctx)
        elapsed_s = time.monotonic() - t0

        self.assertEqual(sim.result.verdict, "pass")
        self.assertEqual(len(sim.events), 1024 * 5)
        self.assertLess(elapsed_s, 3.0, f"1024-rank replay took too long: {elapsed_s:.2f}s")


class TestCollectivesLivenessPrecisionAndVM(unittest.TestCase):
    def test_collective_algorithms_striping_and_ag_bytes(self) -> None:
        topo = load_topology(SEEDS_DIR / "a5_16.yaml")
        # Non-power-of-2 HD on 6 ranks exercises fold + 4-rank XOR HD + restore.
        grp6 = Group("g6", "dp", (0, 1, 2, 3, 4, 5))
        op_hd6 = Op("ar_hd6", "g6", "allreduce", "bf16", "sum", 6000, (), "hd", "CCU_SCHED", (0,), 1)
        trs_hd6 = plan_collective(op_hd6, grp6, topo)
        self.assertTrue(len(trs_hd6) > 0)

        # Multi-plane striping across netlayer (0, 1) for large intra-domain payload: exact byte conservation.
        grp2 = Group("g2", "tp", (0, 1))
        op_stripe = Op("ag_stripe", "g2", "allgather", "bf16", "none", 16_000_000, (), "ring", "CCU_MS", (0, 1), 1)
        trs_ag = plan_collective(op_stripe, grp2, topo)
        used_nls = {t.netlayer for t in trs_ag}
        self.assertEqual(used_nls, {0, 1})
        # Architecture §2.1 & §6.2: AllGather op.bytes is per-rank shard (0->1 sends exact 16_000_000 B total).
        sent_0_to_1 = sum(t.bytes for t in trs_ag if t.src == 0 and t.dst == 1)
        self.assertEqual(sent_0_to_1, 16_000_000)

        # Hierarchical AllReduce across 16 ranks uses both intra-8 mesh (nl0) and cross-leaf Clos (nl1).
        grp16 = Group("g16", "dp", tuple(range(16)))
        op_hier = Op("ar_hier", "g16", "allreduce", "bf16", "sum", 16_000_000, (), "hierarchical", "CCU_SCHED", (0, 1), 1)
        trs_hier = plan_collective(op_hier, grp16, topo)
        self.assertEqual({t.netlayer for t in trs_hier}, {0, 1})

    def test_conservation_wrong_group_and_wait_cycles(self) -> None:
        # 1. AllToAllV send/recv non-conservation (`send[0,1]=128 != recv_col_1[0]=64`).
        bad_a2av = [
            Launch("a2av", "n0", "ep0", (0, 1), 0, 0, "alltoallv", "bf16", "none", 256, send_matrix_row=(64, 128), recv_matrix_col=(64, 64)),
            Launch("a2av", "n0", "ep0", (0, 1), 1, 0, "alltoallv", "bf16", "none", 256, send_matrix_row=(64, 0), recv_matrix_col=(64, 0)),
        ]
        issues_a2av = check_collectives(bad_a2av)
        self.assertTrue(any(i.code == "COUNT_MISMATCH" for i in issues_a2av))

        # 2. Absent rank in collective rendezvous -> DEADLOCK.
        absent = [Launch("ar0", "n0", "dp0", (0, 1), 0, 0, "allreduce", "bf16", "sum", 100)]
        issues_abs = check_collectives(absent)
        self.assertEqual(issues_abs[0].code, "DEADLOCK")

        # 3. Cross-group opposite stream launch order (Rank 0: gA -> gB; Rank 1: gB -> gA) -> DEADLOCK.
        cross_deadlock = [
            Launch("opA", "nA", "gA", (0, 1), 0, 0, "allreduce", "bf16", "sum", 100, stream="comm"),
            Launch("opB", "nB", "gB", (0, 1), 0, 0, "allreduce", "bf16", "sum", 100, stream="comm"),
            Launch("opB", "nB", "gB", (0, 1), 1, 0, "allreduce", "bf16", "sum", 100, stream="comm"),
            Launch("opA", "nA", "gA", (0, 1), 1, 0, "allreduce", "bf16", "sum", 100, stream="comm"),
        ]
        issues_ord = check_collectives(cross_deadlock)
        self.assertTrue(any(i.code == "DEADLOCK" and i.rule == "collective_order_cycle" for i in issues_ord))

        # 4. Wrong group & node dependency wait cycle in VirtualTrainingEnv.simulate.
        f, ctx = pair()
        env = VirtualTrainingEnv()

        f_bad_grp = replace(f, edges=(Edge("r", "nonexistent_group", "binds", "domain"),))
        sim_grp = env.simulate(_make_candidate(f_bad_grp), ctx)
        self.assertEqual(sim_grp.result.verdict, "reject")
        self.assertEqual(sim_grp.result.issues[0].code, "GROUP_MISMATCH")

        cyc_nodes = (
            Node("f", "forward", 0, "compute", "kf", "step", ("b",)),
            Node("b", "backward", 0, "compute", "kb", "step", ("f",)),
        )
        f_cyc = replace(f, graph=replace(f.graph, nodes=cyc_nodes), edges=())
        sim_cyc = env.simulate(_make_candidate(f_cyc), ctx)
        self.assertEqual(sim_cyc.result.verdict, "reject")
        self.assertEqual(sim_cyc.result.issues[0].code, "DEADLOCK")

        # `invalidates` edge does NOT form a DAG deadlock cycle.
        f_inv = replace(f, edges=(*f.edges, Edge("b", "f", "invalidates", "recompute_closure")))
        self.assertEqual(env.simulate(_make_candidate(f_inv), ctx).result.verdict, "pass")

    def test_precision_overflow_and_inconclusive_gates(self) -> None:
        f, ctx = pair()
        env = VirtualTrainingEnv()

        # Proven overflow: FP8 sum allreduce across ranks -> reject with PRECISION_OVERFLOW.
        op_fp8_sum = replace(f.comm.ops[0], dtype="fp8", reduce="sum")
        f_fp8_sum = replace(f, comm=replace(f.comm, ops=(op_fp8_sum,)))
        sim_ov = env.simulate(_make_candidate(f_fp8_sum), ctx)
        self.assertEqual(sim_ov.result.verdict, "reject")
        self.assertEqual(sim_ov.result.issues[0].code, "PRECISION_OVERFLOW")

        # Non-finite tolerance -> reject with PRECISION_OVERFLOW.
        ctx_nan = replace(ctx, profile=replace(ctx.profile, atol=float("nan")))
        sim_nan = env.simulate(_make_candidate(f), ctx_nan)
        self.assertEqual(sim_nan.result.verdict, "reject")
        self.assertEqual(sim_nan.result.issues[0].code, "PRECISION_OVERFLOW")

        # Unverified FP8 training without quant_recipe (comm uses BF16) -> inconclusive, metrics=None.
        f_unverified_fp8 = replace(f, sched=replace(f.sched, dtype="fp8"))
        sim_inc = env.simulate(_make_candidate(f_unverified_fp8), ctx)
        self.assertEqual(sim_inc.result.verdict, "inconclusive")
        self.assertIsNone(sim_inc.result.metrics)
        self.assertEqual(sim_inc.result.issues[0].code, "PRECISION_OVERFLOW")

    def test_tuner_emission_and_first_hit_zero_modified_semantics(self) -> None:
        f, ctx = pair()
        ag_op = Op("ag1", "dp0", "allgather", "fp16", "none", 65536, (), "mesh", "AIV", (0,), 1)
        ar_op = Op("ar1", "dp0", "allreduce", "bf16", "sum", 1048576, (), "hierarchical", "CCU_SCHED", (0,), 1)
        cfg = emit_tuner((ag_op, ar_op), ctx.profile)
        self.assertEqual(cfg["version"], 1)
        # AG bytes preserved as per-rank shard (65536, NOT divided by 2).
        ag_rule = cfg["op_types"]["allgather"]["rules"][0]
        self.assertEqual(ag_rule["match"]["min_bytes"], 65536)
        self.assertEqual(ag_rule["engine"], "aiv")

        # Conflicting overlapping rules on same op_kind/bytes/dtype rejected.
        ar_conflict = replace(ar_op, id="ar2", engine="AI_CPU")
        with self.assertRaises(ValueError):
            emit_tuner((ar_op, ar_conflict), ctx.profile)

        # First-hit 0-modified terminal semantics (`07_tuner_plugin/plugin.cpp:1138-1166`):
        # Rule 0 targets absent engine 'dpu'; Rule 1 targets valid 'aicpu'.
        # Runtime hits Rule 0 predicate, modifies 0 candidates, and TERMINATES without checking Rule 1!
        manual_cfg = {
            "version": 1,
            "op_types": {
                "allreduce": {
                    "rules": [
                        {
                            "match": {"min_ranks": 2, "max_ranks": 16, "min_bytes": 0, "max_bytes": 4096, "data_type": "fp16"},
                            "engine": "dpu",
                            "executor": "sole",
                            "template": "nhr",
                            "cost": 0.0,
                        },
                        {
                            "match": {"min_ranks": 2, "max_ranks": 16, "min_bytes": 0, "max_bytes": 65536, "data_type": "fp16"},
                            "engine": "aicpu",
                            "executor": "sole",
                            "template": "nhr",
                            "cost": 0.0,
                        },
                    ]
                }
            },
        }
        matched, modified, hit_idx = simulate_tuner_first_hit(
            manual_cfg, "allreduce", ranks=8, nbytes=1024, dtype="fp16"
        )
        self.assertFalse(matched)
        self.assertEqual(modified, 0)
        self.assertEqual(hit_idx, 0)

        # Profile disabling `aiv` tuner candidate causes `emit_tuner` readback check to reject 0-modified rule.
        prof_no_aiv = replace(ctx.profile, capabilities=("no_tuner_engine_aiv",))
        with self.assertRaises(ValueError):
            emit_tuner((ag_op,), prof_no_aiv)

    def test_pty_interactive_vm_bridge_checker_timeout_and_backends(self) -> None:
        # Build an 8-rank FSIR matching `hccl_ar_8p_std` (`mock-comm 118`).
        topo8 = Topology(
            "autotango.topology.v1",
            "t8",
            "950DT",
            8,
            80_000_000_000,
            100_000_000_000,
            10_000_000_000,
            (Plane(0, "nd_fullmesh", (8,), 8, 5, 10_000_000_000, "directed_link", ()),),
        )
        f2, ctx2 = pair()
        prof8 = replace(ctx2.profile, id="prof8", hardware_id="t8")
        f8 = replace(
            f2,
            profile="prof8",
            topology_id="t8",
            workload=replace(f2.workload, step_tokens=64),
            parallel=ParallelIR(8, 1, 8, 1, 1, 1, 1, 1, "none", "dense", tuple(range(8)), (Group("dp0", "dp", tuple(range(8))),)),
            graph=replace(
                f2.graph,
                nodes=tuple(replace(n, ref="ar8") if n.id == "r" else n for n in f2.graph.nodes),
            ),
            comm=CommIR("none", (Op("ar8", "dp0", "allreduce", "bf16", "sum", 800, (), "ring", "CCU_SCHED", (0,), 1),)),
        )
        ctx8 = RunContext("r8", "t0", digest([prof8, topo8]), prof8, topo8, Calibration("raw", {}, None), 17, "hccl-vm")
        cand8 = _make_candidate(f8)

        # 1. Topology YAML restricted rendering & readback verification.
        bridge_unavail = HCCLVMBridge(executable="/nonexistent/hccl-vm-binary")
        rendered = bridge_unavail.render_topology(topo8, prof8)
        self.assertEqual(digest(parse_topology_text(rendered)), digest(topo8))
        with self.assertRaises(ValueError):
            bridge_unavail.render_topology(topo8, replace(prof8, arch="910B2"))

        # 2. Honest unavailable behavior across `python`, `auto`, and strict `hccl-vm` backends.
        env_unavail = VirtualTrainingEnv(bridge=bridge_unavail)
        sim_py = env_unavail.simulate(cand8, replace(ctx8, backend="python"))
        self.assertEqual(sim_py.result.verdict, "pass")
        self.assertEqual(sim_py.result.backend, "python")
        self.assertEqual(sim_py.result.vm.runner, "skip")

        sim_auto = env_unavail.simulate(cand8, replace(ctx8, backend="auto"))
        self.assertEqual(sim_auto.result.verdict, "pass")
        self.assertEqual(sim_auto.result.backend, "python")
        self.assertEqual(sim_auto.result.vm.runner, "unavailable")
        self.assertTrue(any(i.code == "VM_UNAVAILABLE" for i in sim_auto.result.issues))

        sim_strict = env_unavail.simulate(cand8, replace(ctx8, backend="hccl-vm"))
        self.assertEqual(sim_strict.result.verdict, "unsupported")
        self.assertEqual(sim_strict.result.backend, "python_hccl_vm")
        self.assertIsNone(sim_strict.result.metrics)
        self.assertEqual(sim_strict.result.vm.runner, "unavailable")

        # 3. Wrong / unregistered VM template rejected cleanly.
        ctx_bad_tpl = replace(ctx8, profile=replace(prof8, capabilities=("vm_template:nonexistent_tpl",)))
        plan_bad = bridge_unavail.plan(f8, ctx_bad_tpl)
        self.assertEqual(plan_bad.steps, ())
        self.assertEqual(plan_bad.issues[0].code, "CAPABILITY")

        # 4. Real `pty` interactive session tests: pass, Checker fail, self-check-only fail (LL-TRAIN-003),
        #    custom CCU `checker='unsupported'`, and process-group timeout!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Standard 8p AllReduce pass (`mock-comm 118` + `All Success`).
            cli_ok = _write_fake_hvm_cli(tmp_dir, "ok")
            bridge_ok = HCCLVMBridge(executable=str(cli_ok), qemu_available=True)
            plan_ok = bridge_ok.plan(f8, ctx8)
            self.assertIn("hccl-vm mock-comm 118", plan_ok.steps)
            sim_ok = VirtualTrainingEnv(bridge=bridge_ok, vm_timeout_s=3).simulate(cand8, ctx8)
            self.assertEqual(sim_ok.result.verdict, "pass")
            self.assertEqual(sim_ok.result.backend, "python_hccl_vm")
            self.assertEqual(sim_ok.result.vm.runner, "pass")
            self.assertEqual(sim_ok.result.vm.checker, "pass")
            self.assertEqual(sim_ok.result.vm.self_check, "pass")

            # Standard Checker failure (self-check passes, Checker lacks `All Success` -> LL-TRAIN-003 reject!).
            cli_cfail = _write_fake_hvm_cli(tmp_dir, "checker_fail")
            sim_cfail = VirtualTrainingEnv(
                bridge=HCCLVMBridge(executable=str(cli_cfail)), vm_timeout_s=3
            ).simulate(cand8, ctx8)
            self.assertEqual(sim_cfail.result.verdict, "reject")
            self.assertEqual(sim_cfail.result.vm.self_check, "pass")
            self.assertEqual(sim_cfail.result.vm.checker, "fail")
            self.assertTrue(any(i.code == "CHECKER_FAILED" for i in sim_cfail.result.issues))

            # Custom CCU AllGather (`hccl_ag_8p_custom_ccu`): `checker='unsupported'` + `self_check='pass'`.
            prof_ccu = replace(prof8, capabilities=("vm_template:hccl_ag_8p_custom_ccu",))
            f_ccu = replace(
                f8,
                comm=CommIR("none", (Op("ag8", "dp0", "allgather", "bf16", "none", 800, (), "ring", "CCU_SCHED", (0,), 1),)),
                graph=replace(
                    f8.graph,
                    nodes=tuple(
                        replace(n, ref="ag8") if n.id == "r" else n for n in f8.graph.nodes
                    ),
                ),
            )
            ctx_ccu = replace(ctx8, profile=prof_ccu)
            sim_custom = VirtualTrainingEnv(
                bridge=HCCLVMBridge(executable=str(cli_ok)), vm_timeout_s=3
            ).simulate(_make_candidate(f_ccu), ctx_ccu)
            self.assertEqual(sim_custom.result.verdict, "pass")
            self.assertEqual(sim_custom.result.vm.checker, "unsupported")
            self.assertEqual(sim_custom.result.vm.self_check, "pass")

            # Interactive session hang -> killed cleanly by timeout!
            cli_hang = _write_fake_hvm_cli(tmp_dir, "timeout")
            t_start = time.monotonic()
            sim_timeout = VirtualTrainingEnv(
                bridge=HCCLVMBridge(executable=str(cli_hang)), vm_timeout_s=1
            ).simulate(cand8, ctx8)
            self.assertLess(time.monotonic() - t_start, 4.0)
            self.assertEqual(sim_timeout.result.verdict, "reject")
            self.assertEqual(sim_timeout.result.vm.runner, "fail")

    def test_external_hccl_vm_capability_and_integration_if_installed(self) -> None:
        bridge = HCCLVMBridge()
        exe = bridge.detect()
        if exe is None:
            # The external integration requires a vendor installation. Exercise
            # actual PATH discovery and both policies when this host lacks one.
            import shutil
            self.assertIsNone(shutil.which("hccl-vm"))
            f, ctx = pair()
            env = VirtualTrainingEnv(bridge=bridge)
            strict = env.simulate(_make_candidate(f), replace(ctx, backend="hccl-vm"))
            self.assertEqual(strict.result.verdict, "unsupported")
            self.assertIsNone(strict.result.metrics)
            auto = env.simulate(_make_candidate(f), replace(ctx, backend="auto"))
            self.assertEqual(auto.result.vm.runner, "unavailable")
            self.assertEqual(auto.result.backend, "python")
            self.assertEqual(auto.result.metrics.step_ns, 90)
            return
        f, ctx = pair()
        plan = bridge.plan(f, ctx)
        vm = bridge.run(plan, timeout_s=10)
        self.assertIn(vm.runner, ("pass", "skip"))


class TestSim2RealCalibrationMemory(unittest.TestCase):
    def _make_pair(
        self,
        idx: int,
        family_id: str,
        raw_step_ns: int,
        measured_step_ns: int,
        *,
        independent: bool = True,
        numeric_ok: bool = True,
    ) -> Tuple[Result, Receipt]:
        fid = f"fsir_{idx:03d}"
        cid = "ctx_a5_950dt_rev1"
        res = Result(
            schema="autotango.result.v1",
            run_id="r_cal",
            trial_id=f"t_{idx}",
            genome_id=f"g_{idx}",
            fsir_id=fid,
            context_id=cid,
            level="V1",
            backend="python",
            verdict="pass",
            metrics=Metrics(0.5, raw_step_ns, 1000, 0.0, 0.2),
            issues=(),
            trace_id=None,
            receipt_id=None,
            calibration_id=None,
            vm=VM("skip", "skip", "skip", (), None),
        )
        rec = Receipt(
            receipt_id=f"rec_{idx:03d}",
            fsir_id=fid,
            context_id=cid,
            level="V2",
            baseline_id=None,
            family_id=family_id,
            stack_rev="cann_9.2",
            topology_digest="topo_a5_8p",
            independent=independent,
            numeric_ok=numeric_ok,
            effective_patch_id=f"p_{idx}",
            active_hooks=(),
            samples=(
                Metrics(0.45, measured_step_ns - 10, 1000, 0.0, 0.2),
                Metrics(0.44, measured_step_ns, 1000, 0.0, 0.2),
                Metrics(0.43, measured_step_ns + 15, 1000, 0.0, 0.2),
            ),
            evidence_digest=f"ev_{idx}",
        )
        return res, rec

    def test_fit_holdout_no_cross_bucket_borrowing_and_drift_rollback(self) -> None:
        self.assertEqual(size_bucket(2048), "le4KiB")
        self.assertEqual(skew_bucket(4.0), "incast")

        mem = Sim2RealCalibrationMemory()
        raw_cal = Calibration("raw", {}, None)

        # Reject tainted / non-independent / numerically invalid / duplicate receipt pairs.
        bad_ind = self._make_pair(0, "fam0", 1000, 1200, independent=False)
        with self.assertRaises(ValueError):
            mem.fit([bad_ind], raw_cal)
        bad_num = self._make_pair(1, "fam0", 1000, 1200, numeric_ok=False)
        with self.assertRaises(ValueError):
            mem.fit([bad_num], raw_cal)

        # 6 consistent pairs across 3 independent run families (true factor ~1.20x, holdout MAPE ~1%).
        good_pairs = [
            self._make_pair(1, "fam_a", 1000, 1200),
            self._make_pair(2, "fam_a", 2000, 2410),
            self._make_pair(3, "fam_b", 1500, 1795),
            self._make_pair(4, "fam_b", 3000, 3600),
            self._make_pair(5, "fam_c", 2500, 3010),
            self._make_pair(6, "fam_c", 4000, 4790),
        ]
        cal_v1 = mem.fit(good_pairs, raw_cal)
        self.assertNotEqual(cal_v1.calibration_id, "raw")
        self.assertIsNotNone(cal_v1.holdout_mape)
        assert cal_v1.holdout_mape is not None
        self.assertLessEqual(cal_v1.holdout_mape, 0.15)
        self.assertEqual(mem.confidence_of(cal_v1.calibration_id), "validated")

        bucket = default_pair_bucket(*good_pairs[0])
        pred_1000 = mem.predict(1000, bucket, cal_v1)
        self.assertTrue(1190 <= pred_1000 <= 1210)

        # Prohibit borrowing across different netlayer / topology / stack buckets!
        other_bucket = make_calibration_bucket(
            arch="950DT",
            stack_rev="cann_9.2",
            framework="mindspeed",
            topology_digest="other_topo",
            netlayer="1",
            kind="alltoallv",
            engine="CCU_MS",
            algorithm="direct",
            dtype="bf16",
            size_bin="le16MiB",
            skew_bin="incast",
            concurrency=2,
        )
        self.assertEqual(mem.predict(1000, other_bucket, cal_v1), 1000)

        # Drift batch 1 (holdout differs wildly from train: train 1.1x vs holdout 2.5x -> MAPE > 15%):
        # Retains `cal_v1` and degrades confidence without freezing yet.
        drift_batch_1 = [
            self._make_pair(10, "fam_a", 1000, 1100),
            self._make_pair(11, "fam_a", 2000, 2200),
            self._make_pair(12, "fam_b", 1500, 1650),
            self._make_pair(13, "fam_c", 1000, 2500),
            self._make_pair(14, "fam_c", 2000, 5000),
        ]
        after_d1 = mem.fit(drift_batch_1, cal_v1)
        self.assertEqual(after_d1.calibration_id, cal_v1.calibration_id)
        self.assertEqual(mem.confidence_of(cal_v1.calibration_id), "degraded")
        self.assertFalse(mem.frozen)

        # Drift batch 2 (second consecutive >15% failure): freezes & rolls back to prior stable (`raw`)!
        drift_batch_2 = [
            self._make_pair(20, "fam_a", 1000, 1050),
            self._make_pair(21, "fam_a", 2000, 2100),
            self._make_pair(22, "fam_b", 1500, 1575),
            self._make_pair(23, "fam_c", 1000, 2800),
            self._make_pair(24, "fam_c", 2000, 5600),
        ]
        after_d2 = mem.fit(drift_batch_2, cal_v1)
        self.assertTrue(mem.frozen)
        self.assertEqual(after_d2.calibration_id, "raw")

        # Explicit rollback restores `cal_v1` and unfreezes memory.
        restored = mem.rollback(cal_v1.calibration_id)
        self.assertEqual(restored.calibration_id, cal_v1.calibration_id)
        self.assertFalse(mem.frozen)


if __name__ == "__main__":
    unittest.main()
