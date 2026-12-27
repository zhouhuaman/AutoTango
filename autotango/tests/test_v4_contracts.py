import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from autotango.tests.training_fixtures import pair, sample_result, PAIR
from autotango.training.contracts import FSIR, decode, encode, fsir_id, loads, Result
from autotango.training.storage import TrainingStore


class Contracts(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(encode(pair()[0]), PAIR)
        self.assertEqual(fsir_id(pair()[0]), "94091364eb35922b13ec41a5e52d6e9e8fe8d48a228b55b3040f1f8154dd41f9")
        self.assertEqual(decode(Result, encode(sample_result())), sample_result())

    def test_strict(self):
        for update in ({"schema": "v2"}, {"extra": True}, {"phase": "infer"}, {"profile": ".."},
                       {"sched": dict(PAIR["sched"], accum=True)}, {"options": {"ulysses": 0}}):
            with self.assertRaises(ValueError):
                decode(FSIR, dict(PAIR, **update))
        for raw in ('{"x":0,"x":1}', '[NaN]', '[1e999]'):
            with self.assertRaises(ValueError):
                loads(raw)

    def test_storage(self):
        with TemporaryDirectory() as d:
            store = TrainingStore(Path(d))
            f = pair()[0]
            self.assertEqual(store.get(store.put(f), FSIR), f)
            self.assertIsNone(store.read())
            with self.assertRaises(ValueError):
                store.read("..")


class ArchiveIntegration(unittest.TestCase):
    def test_global_dominance_preserves_other_behavior_cells(self):
        from dataclasses import replace
        from autotango.training.archive import ParetoMapElites
        from autotango.training.ports import Candidate
        from autotango.training.contracts import TrainingGenome
        for order in ((0, 1), (1, 0)):
            archive = ParetoMapElites()
            f, _ = pair()
            for i in order:
                g = replace(f, graph=replace(f.graph, mode="compile" if i else "eager"))
                genome = TrainingGenome("g" + str(i), fsir_id(g), (), "op", ("graph",), 17, i)
                r = sample_result()
                result = replace(r, trial_id="t" + str(i), fsir_id=genome.fsir_id,
                                 genome_id=genome.genome_id, metrics=replace(r.metrics, step_ns=90-i))
                archive.insert(Candidate(g, genome), result)
            self.assertEqual(len(archive.known_cells()), 2)
            self.assertEqual([p.trial_id for p in archive.snapshot().frontier], ["t1"])
