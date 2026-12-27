"""Negative coverage for untrusted payloads and immutable store."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango.training.contracts import (Episode, MemorySummary, TrainingGenome, digest,
                                          fsir_id, loads, Edit, Patch)
from autotango.training.exports import apply_edits
from autotango.training.ports import Manifest
from autotango.training.storage import TrainingStore, safe_payload
from autotango.tests.training_fixtures import pair, sample_result


class StorageTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TrainingStore(Path(tmp.name))
        put = self.store.put
        f, ctx = pair()
        result = sample_result()
        genome = TrainingGenome("g0", fsir_id(f), (), "baseline", (), 17, 0)
        ep = Episode("t0", "pair", genome, result, None, (), (), 0.0)
        self.m = Manifest("autotango.run.v1", "pair", 0, ctx.context_id, None,
                          put(ctx.profile), put(ctx.topology), "t0", {"t0": put(ep)},
                          {"t0": put(f)}, {}, {}, {}, (), (), (),
                          MemorySummary(1, 0, 0, {f"L{i}": 0 for i in range(5)}, None, None), ())

    def test_tampered_snapshot(self):
        store = self.store
        key = store.commit("pair", 0, self.m)
        self.assertEqual(key, store.commit("pair", 0, self.m))
        second = replace(self.m, generation=1, previous_id=key)
        bad = store.commit("pair", 1, second)
        self.assertEqual(store.read(), second)
        store.path("objects", bad[:2], bad + ".json.gz").write_bytes(b"damaged")
        self.assertEqual(store.read(), self.m)
        self.assertTrue(store.stale)
        with self.assertRaises((ValueError, OSError)):
            store.get(bad, dict)

    def test_dangling_reference(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.store.commit("pair", 0, replace(self.m, episodes={"t0": digest("missing")}))
        self.assertIsNone(self.store.read())

    def test_link_escape(self):
        self.store.path("runs").symlink_to(self.store.root.parent)
        with self.assertRaises(PermissionError):
            self.store.read("pair")

    def test_personal_and_secret_fields(self):
        for text in ("/" + "Users" + "/someone/file", "api_" + "key", "Bearer " + "fixture",
                     ".".join(["192", "168", "0", "1"]), "private " + "key", "../x"):
            with self.assertRaises(ValueError):
                safe_payload({"nested": [{"text": text}]})

    def test_transactional_recipe(self):
        p = Patch("p", "f", "mindspeed", "r", "ready", (), (),
                  (Edit("x", 1, 2), Edit("feature", None, True)), (), None, (), True)
        before = {"x": 1}
        after = apply_edits(before, p, "r")
        self.assertEqual(after, {"x": 2, "feature": True})
        self.assertEqual(apply_edits(after, p, "r", reverse=True), before)
        with self.assertRaises(ValueError):
            apply_edits(after, p, "r")
        with self.assertRaises(ValueError):
            apply_edits(before, p, "stale")
