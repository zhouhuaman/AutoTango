"""AutoTango v5.1 Wave 8 end-to-end verification of full-stack xxIR, KB, HGR & closed-loop evolution."""
from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from autotango.kb.rl_ecosystem_ingestor import (
    RL_ECOSYSTEM_GUARDS,
    RLEcosystemIngestor,
    evaluate_rl_guards,
)
from autotango.kb.serving_ecosystem_ingestor import (
    SERVING_ECOSYSTEM_GUARDS,
    ServingEcosystemIngestor,
    evaluate_serving_guards,
)
from autotango.kb.training_hgr import TrainingHGR
from autotango.kb.training_ingestor import (
    TRAINING_GUARD_REGISTRY,
    TrainingIngestor,
    load_lessons,
    load_profile,
)
from autotango.rl.contracts import RLFSIR, RLWorkloadSpec
from autotango.rl.rl_evo import apply_rl_atom, evolve_rl_with_trace
from autotango.serving.contracts import ServingFSIR, ServingWorkloadSpec
from autotango.serving.serving_evo import apply_serving_atom, evolve_serving_with_trace
from autotango.training.contracts import Plane, Query, Topology, digest
from autotango.training.ports import Calibration, RunContext


def _ctx(profile_id: str, world_size: int = 8) -> RunContext:
    prof = load_profile(profile_id)
    topo = Topology(
        schema="autotango.topology.v1",
        topology_id=f"topo_{profile_id}_{world_size}",
        arch=prof.arch,
        world_size=world_size,
        hbm_bytes=64_000_000_000,
        peak_flops_s=376_000_000_000_000 if "910" in prof.arch else 400_000_000_000_000,
        hbm_bytes_s=1_600_000_000_000,
        planes=(Plane(0, "nd_fullmesh", (world_size,), world_size, 500, 200_000_000_000, "directed_link", ()),),
    )
    return RunContext(
        run_id=f"test_v51_{profile_id}",
        trial_id="t00001",
        context_id=digest([prof, topo]),
        profile=prof,
        topology=topo,
        calibration=Calibration("raw", {}, None),
        seed=42,
        backend="virtual",
    )


class TestV51FullStackKBAndClosedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hgr = TrainingHGR()

    def test_unified_kb_counts_and_seven_profiles(self) -> None:
        offline_atoms = TrainingIngestor().ingest(None)
        lessons = load_lessons()
        self.assertEqual(len(offline_atoms), 289)
        self.assertEqual(len(lessons), 133)
        self.assertEqual(len(TRAINING_GUARD_REGISTRY), 171)
        for pid in (
            "ms_v3_moe",
            "tt_v4_graph",
            "ms_v3_moe_survey36",
            "vllm_ascend_910b2",
            "sglang_910b2",
            "verl_910b2_rl",
            "mindspeed_rl_910b2",
        ):
            prof = load_profile(pid)
            self.assertEqual(prof.id, pid)

    def test_strict_phase_isolation_and_zero_stack_rev_lockout(self) -> None:
        # Pre-training query must not leak Serving or RL atoms/guards
        ret_ms = self.hgr.retrieve(
            Query(
                framework="mindspeed",
                profile="ms_v3_moe",
                layer=None,
                terms=("swap_attention", "ulysses", "hccl"),
                signals=("oom",),
                dead_ends=(),
                top_k=10,
            ),
            _ctx("ms_v3_moe"),
        )
        self.assertTrue(ret_ms.hits)
        for h in ret_ms.hits:
            self.assertFalse(
                h.atom_id.startswith(("ATOM-SERVING-", "ATOM-RL-", "ATOM-GPU2ASCEND-SERVE-", "ATOM-GPU2ASCEND-RL-")),
                f"cross-domain leak in mindspeed query: {h.atom_id}",
            )
        for g in ret_ms.guard_ids:
            self.assertFalse(g.startswith(("guard_serving_", "guard_rl_")), f"cross-domain guard leak: {g}")

        # Serving query must not leak RL atoms even on fallback pretraining profile
        for prof_id in ("vllm_ascend_910b2", "ms_v3_moe"):
            ret_srv = self.hgr.retrieve(
                Query(
                    framework="vllm_ascend",
                    profile=prof_id,
                    layer=None,
                    terms=("w8a8", "quantization", "kv_cache_cpu_offload"),
                    signals=("S08",),
                    dead_ends=(),
                    top_k=10,
                ),
                _ctx(prof_id, world_size=2),
            )
            self.assertGreaterEqual(len(ret_srv.hits), 5)
            for h in ret_srv.hits:
                self.assertFalse(
                    h.atom_id.startswith(("ATOM-RL-", "ATOM-GPU2ASCEND-RL-")),
                    f"RL atom leaked into vllm_ascend query: {h.atom_id}",
                )

        # RL queries must NOT suffer stack_rev lockout on native OR fallback profiles
        for fw, prof_id in (
            ("verl", "verl_910b2_rl"),
            ("verl", "ms_v3_moe"),
            ("mindspeed_rl", "mindspeed_rl_910b2"),
            ("mindspeed_rl", "ms_v3_moe"),
        ):
            ret_rl = self.hgr.retrieve(
                Query(
                    framework=fw,
                    profile=prof_id,
                    layer=None,
                    terms=("dapo", "six_bucket", "zero2", "resident", "eplb"),
                    signals=("R02",),
                    dead_ends=(),
                    top_k=10,
                ),
                _ctx(prof_id, world_size=2),
            )
            self.assertGreaterEqual(len(ret_rl.hits), 5, f"RL lockout for {fw}/{prof_id}")
            for h in ret_rl.hits:
                self.assertFalse(
                    h.atom_id.startswith(("ATOM-SERVING-", "ATOM-GPU2ASCEND-SERVE-")),
                    f"Serving atom leaked into RL query: {h.atom_id}",
                )

    def test_fifteen_audit_benchmark_queries_hit_top5(self) -> None:
        cases = (
            # Pre-Training (5 previously-missing/failing queries)
            ("torchtitan_npu", "tt_v4_graph", ("muon", "optimizer", "newton_schulz"), ("ATOM-TRAIN-SCHED-MUON-OPTIMIZER",)),
            ("torchtitan_npu", "tt_v4_graph", ("unaligned_ulysses", "ulysses", "cp"), ("ATOM-TT-PAR-UNALIGNED-ULYSSES-CP",)),
            ("mindspeed", "ms_v3_moe", ("swap_attention", "offload", "attention"), ("ATOM-MS-SCHED-SWAP-ATTENTION",)),
            ("torchtitan_npu", "tt_v4_graph", ("anticipatory", "routing", "moe"), ("ATOM-TT-SCHED-ANTICIPATORY-ROUTING",)),
            ("torchtitan_npu", "tt_v4_graph", ("torchft", "last_words", "preemption"), ("ATOM-TT-SCHED-TORCHFT-LAST-WORDS",)),
            # Serving (5 previously-missing/failing queries)
            ("vllm_ascend", "vllm_ascend_910b2", ("pd", "disaggregation", "mooncake"), ("ATOM-SERVING-PAR-07-PD-DISAGGREGATION-MOONCAKE-P2P", "ATOM-GPU2ASCEND-SERVE-03-PD-DISAGGREGATION-KV-XFER", "ATOM-SERVING-PAR-10-MOONCAKE-V2-LAYERWISE-PUSH")),
            ("vllm_ascend", "vllm_ascend_910b2", ("kv_cache_cpu_offload", "offload", "cpu"), ("ATOM-SERVING-RADIX-07-KV-CACHE-CPU-OFFLOAD-CONNECTOR",)),
            ("vllm_ascend", "vllm_ascend_910b2", ("w8a8", "modelslim", "quantization"), ("ATOM-SERVING-OPMEM-10-MODELSLIM-W8A8-QUANT",)),
            ("sglang", "sglang_910b2", ("slot_partitioned_radix", "radix", "S06"), ("ATOM-SERVING-RADIX-06-S06-SLOT-PARTITIONED-RADIX",)),
            ("vllm_ascend", "vllm_ascend_910b2", ("moe_dual_path", "allgather", "aclgraph", "S11"), ("ATOM-SERVING-PAR-09-S11-DUAL-PATH-ALLGATHER-ALLTOALL-ACLGRAPH", "ATOM-SERVING-PAR-05-MOE-MC2-ALLTOALLV-DISPATCHER")),
            # RL (5 previously-missing/failing queries)
            ("verl", "verl_910b2_rl", ("dapo", "clip_ratio_high", "overlong_buffer", "filter_groups"), ("ATOM-RL-32-DAPO-ASYMMETRIC-CLIP-OVERLONG-TOKEN-MEAN", "ATOM-RL-30-MSRL-DYNAMIC-SAMPLING-ZERO-VAR-FILTER")),
            ("verl", "verl_910b2_rl", ("rollout_corr", "importance_sampling", "rollout_is_corr"), ("ATOM-RL-33-ROLLOUT-CORRECTION-TRUNCATED-IS-MASK",)),
            ("verl", "verl_910b2_rl", ("six_bucket", "zero2", "resident", "data_ptr"), ("ATOM-RL-31-WAVE2A-SIX-BUCKET-ZERO2-RESIDENT-FLAT",)),
            ("verl", "verl_910b2_rl", ("multi_turn", "sandbox", "agentic"), ("ATOM-RL-43-AGENTIC-MULTI-TURN-RESPONSE-LOSS-MASK", "ATOM-RL-44-SANDBOX-FUSION-ASYNC-REWARD-EXECUTION")),
            ("mindspeed_rl", "mindspeed_rl_910b2", ("eplb", "rollout", "expert_map_path", "mindspeed_rl"), ("ATOM-RL-48-MSRL-EPLB-EXPERT-REBALANCE-ROLLOUT",)),
        )
        for fw, pid, terms, expected_any in cases:
            ret = self.hgr.retrieve(
                Query(framework=fw, profile=pid, layer=None, terms=terms, signals=(), dead_ends=(), top_k=5),
                _ctx(pid, world_size=2 if "910b2" in pid else 8),
            )
            top5 = [h.atom_id for h in ret.hits]
            self.assertTrue(
                any(eid in top5 for eid in expected_any),
                f"Query {fw}/{terms} missed {expected_any}; got top5={top5}",
            )

    def test_dual_target_guards_and_executable_atom_lowering(self) -> None:
        # Serving: all 27 guards pass on S01..S13 baselines with 0 AttributeError
        for code in tuple(f"S{i:02d}" for i in range(1, 14)):
            spec = ServingWorkloadSpec.for_task(code)
            plan = ServingFSIR.baseline(code)
            ok, failed = evaluate_serving_guards(plan, tuple(SERVING_ECOSYSTEM_GUARDS), spec)
            self.assertTrue(ok, f"Serving baseline {code} failed guards: {failed}")

        # Negative Serving guard: HiSparse + Radix mutual exclusion
        bad_srv = ServingFSIR.baseline("S06")
        bad_srv = replace(bad_srv, kv=replace(bad_srv.kv, radix=True, kv_tier="hisparse"))
        ok_bad, failed_bad = evaluate_serving_guards(bad_srv, tuple(SERVING_ECOSYSTEM_GUARDS), ServingWorkloadSpec.for_task("S06"))
        self.assertFalse(ok_bad)
        self.assertTrue(failed_bad)

        # All 70 ATOM-SERVING-* atoms lower cleanly on at least one S01..S13 task
        srv_atoms = ServingEcosystemIngestor().ingest(None)
        lowered_srv = 0
        for a in srv_atoms:
            for code in ("S01", "S05", "S06", "S08", "S10", "S11", "S12", "S13"):
                if apply_serving_atom(ServingFSIR.baseline(code), a, ServingWorkloadSpec.for_task(code)) is not None:
                    lowered_srv += 1
                    break
        self.assertEqual(lowered_srv, len(srv_atoms))

        # RL: all 30 guards pass on R01..R05 baselines with 0 AttributeError
        for code in ("R01", "R02", "R03", "R04", "R05"):
            spec = RLWorkloadSpec.for_task(code)
            plan = RLFSIR.baseline(code)
            ok, failed = evaluate_rl_guards(plan, tuple(RL_ECOSYSTEM_GUARDS), spec)
            self.assertTrue(ok, f"RL baseline {code} failed guards: {failed}")

        # Negative RL invariant: npu_deterministic + guarantee_order vs partial_rollout_max_split > 1
        bad_rl = RLFSIR.baseline("R02")
        bad_rl = replace(
            bad_rl,
            train=replace(bad_rl.train, npu_deterministic=True, guarantee_order=True),
            rollout=replace(bad_rl.rollout, partial_rollout_max_split=4),
        )
        with self.assertRaises(ValueError):
            bad_rl.validate(RLWorkloadSpec.for_task("R02"))

        # All 53 ATOM-RL-* atoms lower cleanly on at least one R01..R05 task
        rl_atoms = RLEcosystemIngestor().ingest(None)
        lowered_rl = 0
        for a in rl_atoms:
            for code in ("R01", "R02", "R03", "R04", "R05"):
                if apply_rl_atom(RLFSIR.baseline(code), a, RLWorkloadSpec.for_task(code)) is not None:
                    lowered_rl += 1
                    break
        self.assertEqual(lowered_rl, len(rl_atoms))

    def test_closed_loop_serving_and_rl_evolution_with_posterior_writeback(self) -> None:
        hgr_srv = TrainingHGR()
        frontier_s, trace_s = evolve_serving_with_trace("S06", generations=2, width=3, hgr=hgr_srv)
        self.assertTrue(frontier_s)
        self.assertTrue(trace_s["retrieved_atom_ids"])
        self.assertTrue(trace_s["applied_atom_ids"])
        post_s = trace_s["posteriors_updated"]
        self.assertGreater(len(post_s) if isinstance(post_s, (tuple, list)) else post_s, 0)
        self.assertTrue(hgr_srv._posteriors)
        # Strict LL-TRAIN-004 check: every virtual V1 posterior capped at L1_PATTERN
        for post in hgr_srv._posteriors.values():
            self.assertEqual(post.level, "V1")
            self.assertIn(post.maturity, ("L0_EPISODE", "L1_PATTERN"))

        hgr_rl = TrainingHGR()
        frontier_r, trace_r = evolve_rl_with_trace("R02", generations=2, width=3, hgr=hgr_rl)
        self.assertTrue(frontier_r)
        self.assertIn("ATOM-RL-31-WAVE2A-SIX-BUCKET-ZERO2-RESIDENT-FLAT", trace_r["retrieved_atom_ids"])
        self.assertTrue(trace_r["applied_atom_ids"])
        post_r = trace_r["posteriors_updated"]
        self.assertGreater(len(post_r) if isinstance(post_r, (tuple, list)) else post_r, 0)
        self.assertTrue(hgr_rl._posteriors)
        for post in hgr_rl._posteriors.values():
            self.assertEqual(post.level, "V1")
            self.assertIn(post.maturity, ("L0_EPISODE", "L1_PATTERN"))


if __name__ == "__main__":
    unittest.main()
