import unittest
from dataclasses import replace
from autotango.tests.training_fixtures import pair, sample_result
from autotango.training.benchmark import (BenchmarkSuite, Probes, TaskSpec, TASKS, paired_speedup,
                                          continuity, numerical)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.suite = BenchmarkSuite()
        self.p = replace(pair()[1].profile, id=TASKS[0].profile)
        self.probe = Probes((1., 2.), (1.,), (0.2,), "params", "moments", "rng", 0, 16)
        self.pairs = [([1] * 5 + [104] * 30, [999] * 5 + [100] * 30)] * 3

    def test_three_gates(self):
        self.assertEqual(paired_speedup(self.pairs), (1.04, True))
        self.assertEqual(paired_speedup(self.pairs[:1]), (None, None))
        self.assertFalse(numerical(self.probe, replace(self.probe, loss=(1., float("nan"))), self.p))
        for change in (dict(optimizer="reset"), dict(document_leaks=1), dict(step_tokens=8)):
            self.assertFalse(continuity(self.probe, replace(self.probe, **change), 16))

    def test_separate_tracks(self):
        v = sample_result()
        task = TASKS[0].task_id
        pred = self.suite.score(task, v, v, self.p, 16, True)
        a = replace(v, level="V2", backend="npu", receipt_id="a")
        b = replace(a, receipt_id="b")
        self.assertEqual(self.suite.score(task, a, b, self.p, 16, True).verdict, "inconclusive")
        real = self.suite.score(task, a, b, self.p, 16, True, gold=self.probe,
                                actual=self.probe, pairs=self.pairs)
        summary = self.suite.summarize([pred, real])
        self.assertEqual(summary["virtual"]["passed"], 0)
        self.assertEqual(summary["npu"]["passed"], 1)
        self.assertEqual(self.suite.score(task, a, b, self.p, 16, False).verdict, "reject")

    def test_extensions(self):
        self.assertEqual(len(TASKS), 8)
        for framework in ("vllm_ascend", "sglang", "verl"):
            t = TaskSpec(framework, "rl" if framework == "verl" else "serving",
                         "model_adaptation", framework, "demo", "a5_16")
            self.suite.register(t, self)
        with self.assertRaises(ValueError):
            TaskSpec("bad", "rl", "joint", "sglang", "demo", "a5_16")
