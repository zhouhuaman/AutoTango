"""The optional upstream card is independent of V1 and hardware-verified trials."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango.studio.training_snapshot import build_training_snapshot
from autotango.training.contracts import canonical, encode
from autotango.training.storage import TrainingStore


class UpstreamSnapshotTests(TestCase):
    def test_optional_and_digest_checked(self):
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            self.assertNotIn("upstream_rsi", encode(build_training_snapshot(store)))
            name = "torchtitan-npu"
            parts = ("virtual", "upstream", name)
            card = {"framework": name, "verified_npu": False, "level": "V1.5", "V2": 0}
            key = store.put(card)
            store.write(parts, canonical(key))
            snapshot = build_training_snapshot(store)
            self.assertEqual(snapshot.upstream_rsi, {name: card})
            self.assertEqual(snapshot.state, "empty")
            for changes in ({"level": "V2"}, {"V2": 1}, {"verified_npu": True},
                            {"framework": "mindspeed-llm"}):
                store.write(parts, canonical(store.put(dict(card, **changes))))
                self.assertIsNone(build_training_snapshot(store).upstream_rsi)
            store.write(parts, canonical(key))
            store.path("objects", key[:2], key + ".json.gz").write_bytes(b"corrupt")
            self.assertIsNone(build_training_snapshot(store).upstream_rsi)
