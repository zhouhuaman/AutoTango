"""Exercise deployment boundaries with isolated local executables."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os

from autotango.tests.test_v4_c import _write_fake_hvm_cli
from autotango.training.contracts import canonical, digest
from autotango.training.session import TrainingSession
from autotango.training.storage import TrainingStore
from autotango.training.vm_deployment import DeploymentBridge, _file_digest


class DeploymentTests(TestCase):
    def test_pin_and_recheck_vendor_artifacts(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            s = TrainingSession(TrainingStore(root / "data"))
            candidate, ctx = s.prepare("ms_v3_moe", "a5_64", 17)
            vm = _write_fake_hvm_cli(root, "ok").rename(root / "hccl-vm")
            vm.write_text(vm.read_text().replace("import time", """import time
import os
assert sys.argv[2] == "topo.yaml"
assert os.path.isfile("topo.yaml") and os.path.isfile("hccl_tuner_config.json")"""))
            ref = DeploymentBridge()
            plan = ref.plan(candidate.fsir, ctx)
            tpl = ref._template_by_id[plan.profile_id]
            binary = root / tpl.binary_relpath
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"sample")
            binary.chmod(0o700)
            yaml = root / tpl.cluster_yaml
            yaml.write_text("scene: testcase")
            with patch.dict(os.environ, {"PATH": d, "AUTOTANGO_HCCL_ROOT": d}):
                bridge = DeploymentBridge()
                plan = bridge.plan(candidate.fsir, ctx)
                self.assertTrue(plan.steps)
                self.assertEqual(bridge.run(plan, 4).runner, "unavailable")
                (root / "autotango_vm.json").write_bytes(canonical({plan.profile_id: {
                    "yaml_sha256": _file_digest(yaml), "binary_sha256": _file_digest(binary),
                    "topology_digest": digest(ctx.topology)}}))
                self.assertEqual(bridge.run(plan, 4).checker, "pass")
                binary.write_bytes(b"changed")
                self.assertEqual(bridge.run(plan, 4).runner, "unavailable")
                self.assertFalse((root / "topo.yaml").exists())

    def test_graph_overlay_uses_recipe_config(self):
        from dataclasses import make_dataclass
        from autotango.training.launch import launch_config, overlay_graph_trainer
        from autotango.training.exports import recipe_toml

        def config(**fields):
            return make_dataclass("Settings", list(fields))(**fields)

        with TemporaryDirectory() as d:
            s = TrainingSession(TrainingStore(Path(d)))
            candidate, ctx = s.prepare("tt_v4_graph", "a5_16", 23)
            f = candidate.fsir
            p = s.services.lower(f, ctx)
            launch = launch_config(f, p)
            original = config(parallelism=config(**{k: 1 for k in launch["parallelism"]}),
                              training=config(**{k: -1 for k in launch["training"]}),
                              compile=config(enable_passes=False, pass_pipeline="orig+npu_auto_overlap",
                                             ep_overlap=config(enabled=True), cp_overlap=config(enabled=False)))
            derived = overlay_graph_trainer(original, f, p, revision=f.revision)
            self.assertEqual(derived.training.num_tokens_per_train_step, f.workload.step_tokens)
            self.assertEqual(derived.parallelism.expert_parallel_degree, f.parallel.ep)
            self.assertEqual(derived.compile.ep_overlap.enabled, f.graph.ep_overlap != "off")
            self.assertEqual(original.training.num_tokens_per_train_step, -1)
            self.assertIn(b"[parallelism]", recipe_toml(p, launch))
            with self.assertRaises(ValueError):
                overlay_graph_trainer(original, f, p, revision="unknown")
