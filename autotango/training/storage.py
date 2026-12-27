"""Content-addressed immutable records and single-writer commit points."""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import tempfile
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Optional, Type, TypeVar

from autotango import ensure_safe_write_path, sanitize_text
from .contracts import (Episode, Event, FSIR, Patch, Profile, Retrieval, Topology, canonical,
                        decode, digest, encode, identifier, loads)
from .ports import Manifest

T = TypeVar("T")
_SECRET = re.compile(r"(?i)(?:bearer\s+\S|private key|ssh-(?:rsa|ed25519)|"
                     r"(?:password|passwd|credential|secret|api[_-]?key|access[_-]?token|authorization)"
                     r"(?:$|\s*[:=])|\S+@\S+\.\w+|[a-z]:\\users\\|(?:^|/)\.\.(?:/|$)|[\x00-\x1f])")


@lru_cache(maxsize=8192)
def _safe_string(text):
    if _SECRET.search(text) or sanitize_text(text) != text:
        raise ValueError("unsafe text")


def safe_payload(value: object) -> object:
    """Reject tainted objects before hashing. Redaction would change their identity."""
    def check(v):
        if isinstance(v, dict):
            for key, item in v.items():
                if not isinstance(key, str):
                    raise ValueError("invalid object key")
                check(key)
                check(item)
        elif isinstance(v, list):
            for item in v:
                check(item)
        elif isinstance(v, str):
            _safe_string(v)
        elif v is not None and type(v) not in (bool, int, float):
            raise ValueError("unsupported object")
    obj = encode(value)
    check(obj)
    return obj


def _unpack(key, compressed):
    try:
        data = gzip.decompress(compressed)
    except (zlib.error, EOFError, OSError) as exc:
        raise ValueError("bad compressed object") from exc
    if hashlib.sha256(data).hexdigest() != key:
        raise ValueError("corrupt object")
    return loads(data)


@lru_cache(maxsize=512)
def _verified(key, compressed, cls):
    # Only frozen records with immutable fields are shared across readers.
    return decode(cls, _unpack(key, compressed))


@lru_cache(maxsize=64)
def _trace(key, compressed):
    raw = _unpack(key, compressed)
    if not isinstance(raw, list):
        raise ValueError("invalid trace")
    seen = set()
    for item in raw:
        ev = decode(Event, item)
        if ev.event_id in seen or set(ev.predecessors) - seen:
            raise ValueError("inconsistent trace")
        seen.add(ev.event_id)


class TrainingStore:
    def __init__(self, root: Path):
        self.root = Path(root).absolute()
        if self.root.is_symlink():
            raise PermissionError("unsafe root")
        self.stale = False

    def path(self, *parts):
        path = self.root
        for part in parts:
            path = path / identifier(part)
            if path.is_symlink():
                raise PermissionError("unsafe path")
        return ensure_safe_write_path(path, self.root)

    def write(self, parts, data):
        target = self.path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(stream.name, target)
            finally:
                Path(stream.name).unlink(missing_ok=True)

    def put(self, record: object) -> str:
        data = canonical(safe_payload(record))
        key = hashlib.sha256(data).hexdigest()
        parts = ("objects", key[:2], key + ".json.gz")
        target = self.path(*parts)
        if target.exists():
            if gzip.decompress(target.read_bytes()) != data:
                raise ValueError("object collision")
        else:
            self.write(parts, gzip.compress(data, compresslevel=3, mtime=0))
        return key

    def _compressed(self, key):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid object key")
        return self.path("objects", key[:2], key + ".json.gz").read_bytes()

    def get(self, key: str, cls: Type[T]) -> T:
        data = self._compressed(key)
        if cls in (Episode, Profile, FSIR, Topology, Patch, Retrieval):
            return _verified(key, data, cls)
        raw = _unpack(key, data)
        return raw if cls is object else decode(cls, raw)

    def verify(self, m: Manifest):
        profile = self.get(m.profile_id, Profile)
        topo = self.get(m.topology_id, Topology)
        if (m.selected_trial not in m.episodes or m.episodes.keys() != m.fsirs.keys()
                or (m.traces.keys() | m.retrievals.keys() | m.patches.keys()) - m.episodes.keys()):
            raise ValueError("dangling trial")
        results = {}
        for trial, key in m.episodes.items():
            ep = self.get(key, Episode)
            r = ep.result
            fsir = self.get(m.fsirs[trial], FSIR)
            if (ep.trial_id != trial or r.trial_id != trial or r.run_id != m.run_id
                    or ep.run_id != m.run_id or r.context_id != m.context_id
                    or r.fsir_id != m.fsirs[trial] or ep.genome.fsir_id != r.fsir_id
                    or ep.genome.genome_id != r.genome_id or r.trace_id != m.traces.get(trial)
                    or fsir.profile != profile.id or fsir.topology_id != topo.topology_id
                    or ep.baseline_id is not None and ep.baseline_id not in m.episodes):
                raise ValueError("inconsistent episode")
            results[trial] = r
        for p in m.frontier:
            r = results.get(p.trial_id)
            if not r or (p.metrics, p.level, p.fsir_id) != (r.metrics, r.level, r.fsir_id):
                raise ValueError("inconsistent frontier")
        for key in set(m.traces.values()):
            _trace(key, self._compressed(key))
        for key in set(m.retrievals.values()):
            self.get(key, Retrieval)
        for trial, keys in m.patches.items():
            for key in keys:
                patch = self.get(key, Patch)
                if patch.status == "ready" and patch.fsir_id != m.fsirs[trial]:
                    raise ValueError("patch identity mismatch")
                if patch.tuner_id:
                    self.get(patch.tuner_id, dict)
        for key in m.knowledge:
            self.get(key, object)

    def commit(self, run_id: str, generation: int, manifest: Manifest) -> str:
        if (run_id, generation) != (manifest.run_id, manifest.generation) or generation < 0:
            raise ValueError("wrong generation")
        decode(Manifest, encode(manifest))
        self.verify(manifest)
        key = self.put(manifest)
        parts = ("runs", run_id, str(generation) + ".json")
        if self.path(*parts).exists():
            if loads(self.path(*parts).read_bytes()) != key:
                raise ValueError("immutable generation")
        head = self.path("runs", run_id, "latest")
        previous = loads(head.read_bytes()) if head.exists() else []
        if key in previous:
            if previous[0] == key:
                self.write(("latest",), canonical(run_id))
            return key
        if manifest.previous_id != (previous[0] if previous else None):
            raise ValueError("stale writer")
        if previous:
            old = self.get(previous[0], Manifest)
            if old.generation >= generation or old.context_id != manifest.context_id:
                raise ValueError("nonmonotonic generation")
        self.write(parts, canonical(key))
        self.write(("runs", run_id, "latest"), canonical([key, *previous]))
        self.write(("latest",), canonical(run_id))
        return key

    def read(self, run_id: Optional[str] = None) -> Optional[Manifest]:
        self.stale = False
        if run_id is None:
            if not self.path("latest").exists():
                return None
            run_id = loads(self.path("latest").read_bytes())
        head = self.path("runs", run_id, "latest")
        if not head.exists():
            return None
        for key in loads(head.read_bytes()):
            try:
                m = self.get(key, Manifest)
                if m.run_id != run_id:
                    raise ValueError("wrong run")
                self.verify(m)
                return m
            except (ValueError, OSError, EOFError, TypeError):
                self.stale = True
        raise ValueError("no intact snapshot")
