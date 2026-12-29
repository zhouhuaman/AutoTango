"""Deterministic V5 acceptance suite, no device, network or upstream import."""

import json
import math
import unittest
from dataclasses import replace

from autotango import ASSETS_DIR
from autotango.rl import (
    RLFSIR,
    MemoryLifecycleIR,
    RLWorkloadSpec,
    RolePlacementIR,
    TrainUpdateIR,
    WeightRefitIR,
    check_equivalence,
    evolve_rl,
    grpo_advantages,
    kl_divergence,
    lane_loads,
    packed_short_conv,
    ppo_gae,
    probe,
    simulate_rl,
)
from autotango.serving import (
    BatchGraphIR,
    KVCacheIR,
    ParallelMoEIR,
    RadixTree,
    RequestSchedIR,
    ServingFSIR,
    ServingKirIR,
    ServingWorkloadSpec,
    check_guardrails,
    evolve_serving,
    simulate_serving,
)
from autotango.serving.des_simulator import calibration


class ServingCore(unittest.TestCase):
    def test_lut(self):
        data = json.loads((ASSETS_DIR / "training/calibration/ascend910b2_v2_lut.json").read_text())
        lut = calibration()
        self.assertEqual(lut.samples, data["calibrated_samples"])
        self.assertEqual(lut.ops["mm"], data["op_scales"]["mm"])
        for key, value in data["comm_fixed_ms"].items():
            op, world, size = key.split("|")
            self.assertAlmostEqual(lut.comm_ms(op, int(world), int(size)), value)
        self.assertEqual(lut.comm_ms("all_reduce", 1, 8388608), 0)

    def test_all_serving(self):
        for i, profiles in enumerate((2, 3, 2, 1, 1, 3, 3, 3, 12, 2, 5, 2, 6), 1):
            code = f"S{i:02d}"
            with self.subTest(code=code):
                result = simulate_serving(code)
                self.assertFalse(result.oom)
                self.assertEqual(len(result.profiles), profiles)
                self.assertAlmostEqual(sum(x.weight for x in result.spec.objectives), 1)
                self.assertEqual(check_guardrails(code, result, result).score, 1)
                for p in result.spec.profiles:
                    m = result.profiles[p.name]
                    self.assertEqual(m.scored_requests, p.requests * p.waves)
                    self.assertAlmostEqual(m.output_tok_s * m.elapsed_s, m.output_tokens)
                    self.assertLessEqual(m.median_ttft, m.p90_ttft)
                    self.assertLessEqual(m.p90_ttft, m.p95_e2e)
                    self.assertGreater(m.peak_hbm_gib, 0)
        self.assertEqual(simulate_serving("S10").profiles["mixed"].output_tokens, 128 * (64 + 512))
        self.assertEqual(
            simulate_serving("S05").profiles["mixed"].output_tokens, 8 * (64 + 64 * 128)
        )
        self.assertEqual(simulate_serving("S13").spec.profiles[-1].weight, 0.25)

    def test_all_hard_floors_in_both_directions(self):
        for k, count in (("S01", 2), ("S02", 3), ("S03", 2), ("S05", 3), ("S06", 1), ("S09", 15)):
            spec = ServingWorkloadSpec.for_task(k)
            base = dict.fromkeys((o.key for o in spec.objectives), 1.0)
            floors = [o for o in spec.objectives if o.floor]
            self.assertEqual(len(floors), count)
            for obj in floors:
                with self.subTest(key=obj.key):
                    candidate = {o.key: (0.5 if o.minimize else 2.0) for o in spec.objectives}
                    candidate[obj.key] = 1 / 0.95 if obj.minimize else 0.95
                    self.assertTrue(check_guardrails(k, base, candidate).passed)
                    candidate[obj.key] = 1 / 0.949 if obj.minimize else 0.949
                    report = check_guardrails(k, base, candidate)
                    self.assertEqual(report.violations, (obj.key,))
                    self.assertEqual(report.score, 0)
                    del candidate[obj.key]
                    self.assertFalse(check_guardrails(k, base, candidate).passed)
        self.assertFalse(
            check_guardrails(
                "S04", {"slo.slo_attainment_req_s": 1}, {"slo.slo_attainment_req_s": float("nan")}
            ).passed
        )

    def test_s09_shared_plan_and_nested_mean(self):
        result = simulate_serving("S09")
        self.assertEqual(sum(o.weight == 0 for o in result.spec.objectives), 4)
        for i in range(1, 7):
            code = f"S{i:02d}"
            for key, value in simulate_serving(code).values.items():
                self.assertEqual(result.values[code + "/" + key], value)
        changed = result.values
        changed["S05/mixed.req_s"] *= 10
        changed["S03/short.median_ttft"] /= 4
        self.assertAlmostEqual(check_guardrails("S09", result, changed).score, 4 ** (1 / 12))

    def test_fixed_arrival_queue_and_slo_ramp(self):
        spec = ServingWorkloadSpec.for_task("S04")
        p = spec.profiles[0]
        self.assertEqual((p.rate, p.slo_s, p.ramp, p.requests), (10, 3.2, 300, 1200))
        m = simulate_serving(spec).profiles["slo"]
        self.assertEqual(m.output_tokens, 1200 * 128)
        self.assertEqual(m.prefill_tokens, 1500 * 512)
        self.assertAlmostEqual(m.slo_attainment_req_s, m.slo_met / m.elapsed_s)
        slow = simulate_serving(spec, ServingFSIR(sched=RequestSchedIR(max_sequences=1)))
        self.assertLess(slow.profiles["slo"].slo_met, m.slo_met)
        self.assertGreater(slow.profiles["slo"].p95_e2e, 3.2)

    def test_s05_starvation_veto(self):
        ref = simulate_serving("S05")
        fast = simulate_serving("S05", ServingFSIR(sched=RequestSchedIR(short_first=True)))
        self.assertLess(fast.values["mixed.p90_ttft"], ref.values["mixed.p90_ttft"])
        self.assertIn("mixed.max_long_e2e", check_guardrails("S05", ref, fast).violations)
        chunks = simulate_serving("S05", ServingFSIR(sched=RequestSchedIR(chunk_tokens=1024)))
        self.assertLess(chunks.values["mixed.p90_ttft"], ref.values["mixed.p90_ttft"])
        self.assertEqual(chunks.profiles["mixed"].prefill_tokens, 8 * (16384 + 64 * 512))

    def test_radix_split_reuse_and_control(self):
        tree = RadixTree()
        tree.insert((1, 2, 3, 4))
        tree.insert((1, 2, 5))
        tree.insert((1, 2))
        self.assertEqual(tree.blocks, 5)
        self.assertEqual(tree.match((1, 2, 3, 0)), 3)
        self.assertEqual(tree.match((1, 2, 5)), 3)
        self.assertEqual(tree.match((0,)), 0)
        result = simulate_serving("S06", ServingFSIR(kv=KVCacheIR(radix=True)))
        m = result.profiles
        self.assertGreater(m["shared"].prefix_hit_tokens, m["tree"].prefix_hit_tokens)
        self.assertGreater(m["tree"].prefix_hit_tokens, 0)
        self.assertEqual(m["independent"].prefix_hit_tokens, 0)
        for profile in m.values():
            self.assertEqual(profile.prefill_tokens + profile.prefix_hit_tokens, 1024 * 2304)
        self.assertTrue(check_guardrails("S06", simulate_serving("S06"), result).passed)

    def test_capture_fusion_and_speculation(self):
        ref = simulate_serving("S02")
        for mode in ("aclgraph", "piecewise"):
            result = simulate_serving("S02", ServingFSIR(graph=BatchGraphIR(mode)))
            self.assertGreater(
                result.values["decode.output_tok_s"], ref.values["decode.output_tok_s"]
            )
        self.assertGreater(
            simulate_serving("S02", ServingFSIR(kir=ServingKirIR(True))).values[
                "prefill.output_tok_s"
            ],
            ref.values["prefill.output_tok_s"],
        )
        good, bad = (
            simulate_serving("S13", ServingFSIR(graph=BatchGraphIR("aclgraph", 3, a))).profiles[
                "single_decode"
            ]
            for a in (1.0, 0.0)
        )
        self.assertGreater(good.accepted_tokens, 0)
        self.assertEqual(bad.accepted_tokens, 0)
        self.assertEqual(good.output_tokens, bad.output_tokens)
        self.assertLess(good.batches, bad.batches)

    def test_batching_topology_moe_and_hybrid(self):
        base = simulate_serving("S10")
        static = simulate_serving("S10", replace(base.plan, sched=RequestSchedIR(continuous=False)))
        self.assertGreater(base.values["mixed.req_s"], static.values["mixed.req_s"])
        dp = simulate_serving("S10", ServingFSIR(parallel=ParallelMoEIR("dp2")))
        self.assertGreater(dp.peak_hbm_gib, base.peak_hbm_gib)
        with self.assertRaises(ValueError):
            simulate_serving("S07", dp.plan)
        with self.assertRaises(ValueError):
            simulate_serving("S10", ServingFSIR(parallel=ParallelMoEIR("ep2")))
        ep = simulate_serving("S11", ServingFSIR(parallel=ParallelMoEIR("ep2")))
        self.assertGreater(ep.values["domain0.output_tok_s"], ep.values["domain3.output_tok_s"])
        balanced = simulate_serving("S11", ServingFSIR(parallel=ParallelMoEIR("ep2", True)))
        self.assertGreater(
            balanced.values["domain3.output_tok_s"], ep.values["domain3.output_tok_s"]
        )
        hybrid = simulate_serving("S12", ServingFSIR(kv=KVCacheIR(conv_state=True)))
        self.assertGreater(
            hybrid.values["decode.output_tok_s"],
            simulate_serving("S12").values["decode.output_tok_s"],
        )

    def test_search_serving(self):
        for k in ("S05", "S09"):
            ref = simulate_serving(k)
            front = evolve_serving(k, generations=2 if k == "S05" else 1)
            self.assertTrue(front)
            scores = [check_guardrails(k, ref, r).score for r in front]
            self.assertGreater(scores[0], 1.0)
            self.assertTrue(all(score > 0 for score in scores))
        self.assertFalse(evolve_serving("S01", 1, capacity_gib=1))


class RLCore(unittest.TestCase):
    def test_all_rl(self):
        for i in range(1, 6):
            k = f"R{i:02d}"
            with self.subTest(k=k):
                result = simulate_rl(k)
                self.assertEqual(result.spec.batch_size * result.spec.updates, 256)
                self.assertEqual(len(result.timeline), 48)
                self.assertTrue(check_equivalence(result).passed)
                self.assertGreater(result.straggler_ms, 0)
                self.assertEqual(len(result.stage_peaks), 6)
                self.assertTrue(
                    all(
                        a.end_ms == b.start_ms for a, b in zip(result.timeline, result.timeline[1:])
                    )
                )
                self.assertAlmostEqual(
                    result.elapsed_ms,
                    sum(
                        (
                            result.rollout_ms,
                            result.weight_refit_ms,
                            result.ref_rm_logprob_ms,
                            result.actor_critic_update_ms,
                            result.sleep_wake_ms,
                        )
                    ),
                )
                self.assertAlmostEqual(
                    result.pooled_response_tok_s, result.response_tokens * 1000 / result.elapsed_ms
                )
                self.assertTrue(all(len(x.hbm_gib) == result.spec.npus for x in result.timeline))
                self.assertEqual(result.versions[-1].installed, 8)

    def test_rl_placement_locks_and_memory(self):
        for k in ("R01", "R04"):
            base = RLFSIR.baseline(k)
            with self.assertRaises(ValueError):
                simulate_rl(k, replace(base, train=TrainUpdateIR(fsdp2=False)))
        plan = RLFSIR.baseline("R03")
        split = replace(plan, placement=RolePlacementIR((0,), (1,), (1,), (1,), (1,)))
        self.assertFalse(split.placement.colocated)
        self.assertTrue(check_equivalence(simulate_rl("R03", split)).passed)
        with self.assertRaises(ValueError):
            simulate_rl("R03", replace(split, refit=WeightRefitIR("ipc")))
        with self.assertRaises(ValueError):
            simulate_rl("R03", replace(plan, placement=RolePlacementIR()))
        tiny = simulate_rl("R03", capacity_gib=25)
        self.assertIn("actor_critic_update", tiny.oom_stages)
        self.assertIn("oom", check_equivalence(tiny).violations)
        off = simulate_rl("R03", replace(plan, memory=MemoryLifecycleIR(optimizer_offload=True)))
        self.assertLess(off.stage_peaks["rollout"], tiny.stage_peaks["rollout"])
        self.assertGreater(off.sleep_wake_ms, tiny.sleep_wake_ms)
        awake = simulate_rl("R03", replace(plan, memory=MemoryLifecycleIR(sleep_kv=False)))
        self.assertEqual(awake.sleep_wake_ms, 0)
        self.assertGreater(
            awake.stage_peaks["actor_critic_update"], tiny.stage_peaks["actor_critic_update"]
        )

    def test_refit_and_lpt(self):
        self.assertEqual(lane_loads((2, 2, 2, 6), 2, True), (6, 6))
        base = simulate_rl("R02")
        for mode in ("hybrid3d", "ipc", "hccl"):
            r = simulate_rl("R02", replace(base.plan, refit=WeightRefitIR(mode)))
            self.assertLess(r.weight_refit_ms, base.weight_refit_ms)
            self.assertEqual(r.versions, base.versions)
        spec = replace(RLWorkloadSpec.for_task("R02"), response_lengths=((32,) * 31 + (384,)) * 8)
        candidate = replace(base.plan, rollout=replace(base.plan.rollout, lpt=True))
        self.assertLess(simulate_rl(spec, candidate).straggler_ms, simulate_rl(spec).straggler_ms)
        self.assertEqual(simulate_rl(spec, candidate).response_tokens, (31 * 32 + 384) * 8)
        stale = simulate_rl("R02", replace(base.plan, refit=WeightRefitIR("hccl", 2)))
        self.assertIn("policy_version", check_equivalence(stale).violations)
        self.assertFalse(check_equivalence(replace(base, versions=base.versions[:-1])).passed)

    def test_numerics(self):
        adv = grpo_advantages((1, 2, 3, 4, 10, 10, 10, 10))
        self.assertEqual(adv[-4:], (0.0,) * 4)
        self.assertAlmostEqual(adv[0], -1.5 / (math.sqrt(5 / 3) + 1e-6))
        self.assertAlmostEqual(sum(adv), 0)
        self.assertEqual(ppo_gae((1, 2), (0, 0)), (2.9, 2.0))
        self.assertEqual(ppo_gae((1, 2), (0, 0), (True, True)), (1.0, 2.0))
        self.assertEqual(ppo_gae((1,), (2, 3)), (2.0,))
        self.assertAlmostEqual(kl_divergence((1, 0), (0.5, 0.5)), math.log(2))
        self.assertEqual(kl_divergence((0, 1), (0, 1)), 0)
        self.assertTrue(math.isinf(kl_divergence((1, 0), (0, 1))))
        for f, args in (
            (grpo_advantages, ([1, 2, 3],)),
            (ppo_gae, ([1], [math.nan])),
            (kl_divergence, ([0.2, 0.4], [0.5, 0.5])),
        ):
            with self.assertRaises(ValueError):
                f(*args)

    def test_negative_replay(self):
        for k, reason in (("R01", "grpo"), ("R03", "ppo_gae")):
            r = simulate_rl(k)
            evidence = probe(r.plan, r.spec)
            bad = replace(evidence, advantages=(0.0,) + evidence.advantages[1:])
            self.assertIn(reason, check_equivalence(r, bad).violations)
            self.assertIn("kl", check_equivalence(r, replace(evidence, kl=math.nan)).violations)
        plan = RLFSIR.baseline("R04")
        broken = replace(plan, train=TrainUpdateIR(packed_rmpad=True, reset_conv_state=False))
        self.assertIn("conv_reset", check_equivalence(simulate_rl("R04", broken)).violations)
        self.assertEqual(packed_short_conv(((1.0, 2.0), (0.0,)))[-1], 0.0)
        self.assertNotEqual(packed_short_conv(((1.0, 2.0), (0.0,)), False)[-1], 0.0)

    def test_evolution(self):
        for i in range(1, 6):
            k = f"R{i:02d}"
            front = evolve_rl(k, generations=2)
            self.assertGreater(front[0].pooled_response_tok_s, simulate_rl(k).pooled_response_tok_s)
            self.assertTrue(all(check_equivalence(r).passed for r in front))
        self.assertFalse(
            evolve_rl("R01", 1, replay=lambda plan, spec: replace(probe(plan, spec), kl=0.0))
        )
        self.assertFalse(evolve_rl("R02", 1, capacity_gib=1))


if __name__ == "__main__":
    unittest.main()
