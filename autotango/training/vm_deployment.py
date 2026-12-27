"""Bind HCCL-VM plans to a trusted deployment without interpreting shell commands.

Vendor YAML is opaque and must be pinned by a deployment operator. AutoTango's
topology is exported alongside it for inspection, never passed as vendor YAML.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from .contracts import Issue, VM, canonical, digest, loads
from .hccl_vm_ext import HCCLVMBridge, ManagedVMExecutor, emit_tuner


def _file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _remote(executable, topology, tuner):
    """A managed launcher on PATH owns remote authentication and template pinning."""
    def invoke(plan, timeout_s):
        payload = canonical({"schema": "autotango.vm.request.v1", "plan": plan,
                             "topology": topology, "tuner": tuner})
        with tempfile.TemporaryFile() as output:
            proc = subprocess.Popen([executable, "--stdin"], stdin=subprocess.PIPE,
                                    stdout=output, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                proc.communicate(payload, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return -9, ""
            output.seek(0)
            return proc.returncode, output.read(65536).decode("utf-8", "replace")
    return invoke


class DeploymentBridge(HCCLVMBridge):
    """Attach trusted local runtime paths or a managed remote launcher to a plan."""

    def __init__(self):
        self.remote = shutil.which("hccl-vm-remote")
        root = os.environ.get("AUTOTANGO_HCCL_ROOT")
        self.runtime = Path(root).resolve() if root else None
        self._bundle = {}
        super().__init__(hccl_root=self.runtime)

    def detect(self):
        return super().detect() or self.remote

    def plan(self, fsir, ctx):
        p = super().plan(fsir, ctx)
        if not p.steps:
            return p
        self._bundle[p] = (ctx.topology, emit_tuner(fsir.comm.ops, ctx.profile))
        return p

    def run(self, plan, timeout_s):
        if not plan.steps or plan not in self._bundle:
            return VM("unavailable", "skip", "skip", (), plan.profile_id)
        topo, tuner = self._bundle[plan]
        if self.remote and (not self.runtime or not super().detect()):
            bridge = HCCLVMBridge(executor=ManagedVMExecutor(remote_runner=_remote(self.remote, topo, tuner)))
            return bridge.run(plan, timeout_s)
        exe = super().detect()
        if not exe:
            return VM("unavailable", "skip", "skip", (), plan.profile_id)
        root = self.runtime or Path(exe).resolve().parent
        template = self._template_by_id[plan.profile_id]
        yaml = root / template.cluster_yaml
        binary = root / template.binary_relpath
        # Pin vendor templates and samples with an operator-managed capability manifest.
        registry = root / "autotango_vm.json"
        if not all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)
                   for p in (registry, yaml, binary)) or not os.access(binary, os.X_OK):
            return VM("unavailable", "skip", "skip", (), plan.profile_id)
        registered = loads(registry.read_bytes()).get(template.template_id)
        if registered != {"yaml_sha256": _file_digest(yaml), "binary_sha256": _file_digest(binary),
                          "topology_digest": digest(topo)}:
            return VM("unavailable", "skip", "skip", (), plan.profile_id)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "topo.yaml").write_bytes(yaml.read_bytes())
            (work / "hccl_tuner_config.json").write_bytes(canonical(tuner))
            sample = work / template.binary_relpath
            sample.parent.mkdir(parents=True, exist_ok=True)
            sample.symlink_to(binary)
            launch = ("hccl-vm start topo.yaml --level 1", *plan.steps[1:])
            with_runner = HCCLVMBridge(executable=exe, executor=ManagedVMExecutor(workdir=work))
            return with_runner.run(replace(plan, steps=launch), timeout_s)
