"""Read-only Studio v4 snapshot projection, verification, caching and pagination."""
from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

from autotango.training import STUDIO_SCHEMA
from autotango.training.contracts import (
    LAYERS,
    Agent,
    Credit,
    Episode,
    Event,
    FSIR,
    Issue,
    MemorySummary,
    Page,
    Patch,
    Point,
    Retrieval,
    Snapshot,
    Topology,
    decode,
    digest,
    fsir_id,
    identifier,
)
from autotango.training.ports import Manifest
from autotango.training.storage import TrainingStore, safe_payload

T = TypeVar("T")

PAGE_SCHEMA = "autotango.page.v1"
MANIFEST_SCHEMA = "autotango.run.v1"
MAX_SNAPSHOT_ITEMS = 100
DEFAULT_PAGE_LIMIT = 100
MAX_PAGE_LIMIT = 1000
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UINT_RE = re.compile(r"^[0-9]+$")
_CURSOR_RE = re.compile(r"^c1\.([0-9a-f]{16})\.([0-9a-f]{16})\.([1-9][0-9]*)$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

_EVENT_KINDS = frozenset(("compute", "comm", "bubble", "other"))
_EVIDENCE_LEVELS = frozenset(("V0", "V1", "V2", "V3"))
_FRONTIER_LEVELS = frozenset(("V1", "V2", "V3"))
_FRAMEWORKS = frozenset(("mindspeed", "torchtitan_npu"))
_PAGE_RESOURCES = frozenset(("timeline", "frontier", "credits", "patches", "agents", "trials"))

_ALLOWED_PAGE_PARAMS: Dict[str, frozenset[str]] = {
    "timeline": frozenset(
        ("snapshot_id", "run_id", "trial_id", "cursor", "limit", "rank", "start_ns", "end_ns",
         "stream", "group_id", "netlayer", "kind")
    ),
    "frontier": frozenset(("snapshot_id", "run_id", "cursor", "limit", "level")),
    "credits": frozenset(("snapshot_id", "run_id", "cursor", "limit", "layer", "level")),
    "patches": frozenset(("snapshot_id", "run_id", "trial_id", "cursor", "limit", "framework")),
    "trials": frozenset(("snapshot_id", "run_id", "cursor", "limit")),
    "agents": frozenset(("snapshot_id", "run_id", "cursor", "limit")),
}

_ALLOWED_OBJECT_PARAMS: Dict[str, frozenset[str]] = {
    "fsir": frozenset(("snapshot_id", "run_id", "trial_id")),
    "retrieval": frozenset(("snapshot_id", "run_id", "trial_id")),
    "topology": frozenset(("snapshot_id", "run_id")),
    "memory": frozenset(("snapshot_id", "run_id")),
    "patch_detail": frozenset(("snapshot_id", "run_id", "trial_id")),
}


class InvalidRequestError(ValueError):
    """Raised when request identifiers, fields or parameter ranges are invalid (HTTP 400)."""


class SnapshotNotFoundError(LookupError):
    """Raised when a requested run, trial, snapshot, patch or subresource does not exist (HTTP 404)."""


class CursorConflictError(ValueError):
    """Raised when a pagination cursor belongs to another snapshot or filter scope (HTTP 409)."""


class SnapshotUnavailableError(ValueError):
    """Raised when storage contains no intact verifiable snapshot to serve or fall back to (HTTP 503)."""


class _DiskVerifiedCache:
    """Bounded LRU cache keyed by on-disk compressed SHA-256 so broken links never hit stale cache."""

    def __init__(self, maxsize: int = 256) -> None:
        self._maxsize = maxsize
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Tuple[str, str, str, str], Any]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def load(self, store: TrainingStore, key: str, tag: str, loader: Callable[[], T]) -> T:
        if not isinstance(key, str) or not _HEX64_RE.fullmatch(key):
            raise InvalidRequestError("invalid object key")
        target = store.path("objects", key[:2], key + ".json.gz")
        compressed = target.read_bytes()
        disk_digest = hashlib.sha256(compressed).hexdigest()
        cache_key = (str(target), key, disk_digest, tag)
        with self._lock:
            if cache_key in self._entries:
                self._entries.move_to_end(cache_key)
                return self._entries[cache_key]
        value = loader()
        safe_payload(value)
        with self._lock:
            self._entries[cache_key] = value
            self._entries.move_to_end(cache_key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
        return value


_OBJECT_CACHE = _DiskVerifiedCache(maxsize=256)


def clear_snapshot_cache() -> None:
    """Clear decoded object cache (primarily for deterministic testing)."""
    _OBJECT_CACHE.clear()


def _validate_id(value: str, label: str = "identifier") -> str:
    try:
        return identifier(value)
    except ValueError as exc:
        raise InvalidRequestError(f"invalid {label}") from exc


def _validate_uint(raw: str, label: str) -> int:
    if not isinstance(raw, str) or not _UINT_RE.fullmatch(raw):
        raise InvalidRequestError(f"invalid {label}")
    return int(raw)


def _validate_params_map(params: Mapping[str, str], allowed: frozenset[str]) -> None:
    if not isinstance(params, Mapping):
        raise InvalidRequestError("invalid query mapping")
    for k, v in params.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise InvalidRequestError("query parameters must be strings")
        if _CONTROL_RE.search(k) or _CONTROL_RE.search(v):
            raise InvalidRequestError("control characters forbidden")
        if k not in allowed:
            raise InvalidRequestError(f"unknown parameter: {k}")


def _upstream_overview(store):
    """Independent latest upstream runs, never upgrade a manifest's evidence."""
    from autotango.training.contracts import loads
    cards = {}
    for framework in ("mindspeed-llm", "torchtitan-npu"):
        try:
            path = store.path("virtual", "upstream", framework)
            card = safe_payload(store.get(loads(path.read_bytes()), dict))
            if (card["framework"] == framework and card["level"] == "V1.5"
                    and card["verified_npu"] is False and card["V2"] == 0):
                cards[framework] = card
        except (OSError, EOFError, ValueError, LookupError, TypeError, ArithmeticError):
            continue
    return cards or None


def _training_overview(store, *identity):
    from autotango.training.virtual_runtime.integration import read_profile
    from autotango.kb.gpu_ecosystem_ingestor import GPUEcosystemIngestor
    from autotango.training.ascend_infra_bench import AscendInfraBenchRunner
    gpu = GPUEcosystemIngestor()
    stats = {"atoms": len(gpu.ingest()), "lessons": len(gpu.lessons())}
    try:
        report = AscendInfraBenchRunner(store).summary()
        bench = {k: report[k] for k in ("benchmark", "tasks_total", "stage", "seed", "isolation", "official_top1")}
        for key in ("virtual_shadow_track", "hardware_verified_track"):
            track = report[key]
            bench[key] = {field: track[field] for field in (
                "level", "verified_npu", "official_leaderboard_eligible", "training_geomean", "scores")}
            bench[key]["training"] = {code: item["ratio"] for code, item in track["task_results"].items()
                                      if code.startswith("T")}
        safe_payload(bench)
    except (ValueError, LookupError, OSError, TypeError):
        # Damage to an optional summary must not mask a valid v4.0 manifest.
        bench = {"state": "unavailable"}
    return {"ascend_infra_bench": bench, "gpu_ecosystem": stats,
            "upstream_rsi": _upstream_overview(store),
            "v15_virtual_runtime": read_profile(store, *identity)}


def _empty_snapshot(store) -> Snapshot:
    snap = Snapshot(
        schema=STUDIO_SCHEMA,
        **_training_overview(store),
        state="empty",
        snapshot_id=None,
        run_id=None,
        trial_id=None,
        fsir=None,
        result=None,
        retrieval=None,
        topology=None,
        timeline=(),
        frontier=(),
        credits=(),
        patches=(),
        agents=(),
        memory=MemorySummary(
            episodes=0,
            lessons=0,
            virtual_drafts=0,
            maturity={"L0": 0, "L1": 0, "L2": 0, "L3": 0, "L4": 0},
            calibration_id=None,
            holdout_mape=None,
        ),
        issues=(),
    )
    safe_payload(snap)
    return snap


def _load_trace_events(store: TrainingStore, trace_key: str) -> Tuple[Event, ...]:
    def _decode_and_sort() -> Tuple[Event, ...]:
        raw_items = store.get(trace_key, list)
        seen_ids = set()
        decoded: List[Event] = []
        for item in raw_items:
            ev = decode(Event, item)
            if ev.event_id in seen_ids:
                raise ValueError("duplicate event_id in trace")
            seen_ids.add(ev.event_id)
            decoded.append(ev)
        decoded.sort(key=lambda e: (e.start_ns, e.rank, e.event_id))
        return tuple(decoded)

    return _OBJECT_CACHE.load(store, trace_key, "trace_events", _decode_and_sort)


def _get_cached(store: TrainingStore, key: str, cls: Any, tag: str) -> Any:
    return _OBJECT_CACHE.load(store, key, tag, lambda: store.get(key, cls))


def _verify_manifest_deep(store: TrainingStore, manifest: Manifest) -> str:
    """Verify manifest integrity, safe payload sanitization and content digest identity."""
    store.verify(manifest)
    safe_payload(manifest)
    snap_id = digest(manifest)
    # Confirm content-addressed manifest itself is retrievable by snapshot_id
    stored_manifest = _get_cached(store, snap_id, Manifest, "manifest")
    if stored_manifest != manifest:
        raise ValueError("manifest digest mismatch")
    return snap_id


def _load_pinned_manifest(store: TrainingStore, snapshot_id: str) -> Manifest:
    _validate_id(snapshot_id, "snapshot_id")
    if not _HEX64_RE.fullmatch(snapshot_id):
        raise InvalidRequestError("snapshot_id must be sha256 hex")
    obj_path = store.path("objects", snapshot_id[:2], snapshot_id + ".json.gz")
    if not obj_path.exists():
        raise SnapshotNotFoundError("snapshot not found")
    try:
        raw = store.get(snapshot_id, object)
    except (ValueError, OSError, EOFError, TypeError) as exc:
        raise SnapshotUnavailableError("corrupt snapshot object") from exc
    if not isinstance(raw, dict) or raw.get("schema") != MANIFEST_SCHEMA:
        raise InvalidRequestError("object is not a run manifest")
    try:
        manifest = decode(Manifest, raw)
        _verify_manifest_deep(store, manifest)
    except (ValueError, OSError, EOFError, TypeError) as exc:
        raise SnapshotUnavailableError("broken manifest references") from exc
    return manifest


def resolve_manifest(
    store: TrainingStore,
    snapshot_id: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Tuple[Optional[str], Optional[Manifest], bool]:
    """Resolve either a pinned snapshot_id or the latest intact manifest for run_id."""
    if snapshot_id is not None:
        if run_id is not None:
            _validate_id(run_id, "run_id")
        manifest = _load_pinned_manifest(store, snapshot_id)
        if run_id is not None and manifest.run_id != run_id:
            raise CursorConflictError("snapshot_id does not belong to run_id")
        return snapshot_id, manifest, False

    if run_id is not None:
        _validate_id(run_id, "run_id")
        run_dir = store.path("runs", run_id)
        head_path = store.path("runs", run_id, "latest")
        if not head_path.exists():
            if run_dir.exists() and any(run_dir.iterdir()):
                raise SnapshotUnavailableError("corrupt run head")
            raise SnapshotNotFoundError(f"run not found: {run_id}")
    else:
        latest_ptr = store.path("latest")
        if not latest_ptr.exists():
            return None, None, False

    try:
        manifest = store.read(run_id)
    except (ValueError, OSError, EOFError, TypeError) as exc:
        raise SnapshotUnavailableError("no intact snapshot") from exc

    if manifest is None:
        raise SnapshotUnavailableError("dangling latest run pointer")

    is_stale = bool(store.stale)
    current: Optional[Manifest] = manifest
    while current is not None:
        try:
            snap_id = _verify_manifest_deep(store, current)
            return snap_id, current, is_stale
        except (ValueError, OSError, EOFError, TypeError):
            is_stale = True
            prev_id = current.previous_id
            if not prev_id:
                break
            try:
                nxt = store.get(prev_id, Manifest)
                if nxt.run_id != current.run_id or nxt.generation >= current.generation:
                    break
                current = nxt
            except (ValueError, OSError, EOFError, TypeError):
                break
    raise SnapshotUnavailableError("no intact snapshot")


def _assemble_snapshot_for_manifest(
    store: TrainingStore,
    manifest: Manifest,
    snap_id: str,
    is_stale: bool,
    requested_trial_id: Optional[str],
) -> Snapshot:
    active_trial = manifest.selected_trial if requested_trial_id is None else requested_trial_id
    if active_trial not in manifest.episodes:
        raise SnapshotNotFoundError(f"trial not found: {active_trial}")

    episode: Episode = _get_cached(store, manifest.episodes[active_trial], Episode, "episode")
    selected_fsir: FSIR = _get_cached(store, manifest.fsirs[active_trial], FSIR, "fsir")
    selected_result = episode.result

    if fsir_id(selected_fsir) != selected_result.fsir_id or selected_result.fsir_id != manifest.fsirs[active_trial]:
        raise ValueError("FSIR digest mismatch")

    topology: Topology = _get_cached(store, manifest.topology_id, Topology, "topology")

    retrieval: Optional[Retrieval] = None
    if active_trial in manifest.retrievals:
        retrieval = _get_cached(store, manifest.retrievals[active_trial], Retrieval, "retrieval")

    # Load trace strictly on-demand for active_trial only
    timeline: Tuple[Event, ...] = ()
    trace_key = manifest.traces.get(active_trial)
    if trace_key is not None:
        all_events = _load_trace_events(store, trace_key)
        timeline = all_events[:MAX_SNAPSHOT_ITEMS]

    patch_keys = manifest.patches.get(active_trial, ())
    loaded_patches: List[Patch] = []
    for p_key in patch_keys[:MAX_SNAPSHOT_ITEMS]:
        patch_obj: Patch = _get_cached(store, p_key, Patch, "patch")
        if patch_obj.tuner_id:
            _get_cached(store, patch_obj.tuner_id, dict, "tuner")
        loaded_patches.append(patch_obj)

    snap = Snapshot(
        schema=STUDIO_SCHEMA,
        **_training_overview(store, snap_id, active_trial, selected_result.fsir_id),
        state="stale" if is_stale else "ready",
        snapshot_id=snap_id,
        run_id=manifest.run_id,
        trial_id=active_trial,
        fsir=selected_fsir,
        result=selected_result,
        retrieval=retrieval,
        topology=topology,
        timeline=timeline,
        frontier=manifest.frontier[:MAX_SNAPSHOT_ITEMS],
        credits=manifest.credits[:MAX_SNAPSHOT_ITEMS],
        patches=tuple(loaded_patches),
        agents=manifest.agents[:MAX_SNAPSHOT_ITEMS],
        memory=manifest.memory,
        issues=selected_result.issues[:MAX_SNAPSHOT_ITEMS],
    )
    safe_payload(snap)
    decode(Snapshot, _encode_check(snap))
    return snap


def _encode_check(snap: Snapshot) -> dict:
    from autotango.training.contracts import encode

    return encode(snap)


def build_training_snapshot(
    store: TrainingStore,
    run_id: Optional[str] = None,
    trial_id: Optional[str] = None,
) -> Snapshot:
    """Project an immutable Studio Snapshot from committed manifest storage without recomputing metrics."""
    if run_id is not None:
        _validate_id(run_id, "run_id")
    if trial_id is not None:
        _validate_id(trial_id, "trial_id")

    snap_id, manifest, is_stale = resolve_manifest(store, snapshot_id=None, run_id=run_id)
    if manifest is None or snap_id is None:
        if trial_id is not None:
            raise SnapshotNotFoundError(f"trial not found: {trial_id}")
        return _empty_snapshot(store)

    current: Optional[Manifest] = manifest
    current_id: str = snap_id
    stale_flag = is_stale

    while current is not None:
        if trial_id is not None and trial_id not in current.episodes:
            raise SnapshotNotFoundError(f"trial not found: {trial_id}")
        try:
            return _assemble_snapshot_for_manifest(store, current, current_id, stale_flag, trial_id)
        except SnapshotNotFoundError:
            raise
        except (ValueError, OSError, EOFError, TypeError):
            stale_flag = True
            prev_id = current.previous_id
            if not prev_id:
                break
            try:
                nxt = store.get(prev_id, Manifest)
                if nxt.run_id != current.run_id or nxt.generation >= current.generation:
                    break
                current_id = _verify_manifest_deep(store, nxt)
                current = nxt
            except (ValueError, OSError, EOFError, TypeError):
                break
    raise SnapshotUnavailableError("no intact snapshot")


def _parse_limit(params: Mapping[str, str]) -> int:
    if "limit" not in params:
        return DEFAULT_PAGE_LIMIT
    limit = _validate_uint(params["limit"], "limit")
    if limit < 1 or limit > MAX_PAGE_LIMIT:
        raise InvalidRequestError("limit must be in 1..1000")
    return limit


def _parse_cursor(
    cursor: Optional[str],
    snapshot_id: str,
    filter_sig: str,
    total_items: int,
) -> int:
    if cursor is None:
        return 0
    _validate_id(cursor, "cursor")
    match = _CURSOR_RE.fullmatch(cursor)
    if not match:
        raise InvalidRequestError("invalid cursor format")
    snap_prefix, cursor_filter_sig, offset_str = match.groups()
    if snap_prefix != snapshot_id[:16]:
        raise CursorConflictError("cross-generation cursor conflict")
    if cursor_filter_sig != filter_sig:
        raise CursorConflictError("cursor filter scope mismatch")
    offset = int(offset_str)
    if offset >= total_items and total_items > 0:
        raise InvalidRequestError("cursor offset out of range")
    if total_items == 0 and offset > 0:
        raise InvalidRequestError("cursor offset out of range")
    return offset


def _make_cursor(snapshot_id: str, filter_sig: str, next_offset: int) -> str:
    return f"c1.{snapshot_id[:16]}.{filter_sig}.{next_offset}"


def page(
    snapshot_id: str,
    resource: str,
    params: Mapping[str, str],
    store: TrainingStore,
) -> Page:
    """Paginate timeline, frontier, credits, patches or agents pinned to an immutable snapshot_id."""
    _validate_id(snapshot_id, "snapshot_id")
    if not isinstance(resource, str) or _CONTROL_RE.search(resource):
        raise InvalidRequestError("invalid resource")
    if resource not in _PAGE_RESOURCES:
        raise SnapshotNotFoundError(f"unknown page resource: {resource}")

    _validate_params_map(params, _ALLOWED_PAGE_PARAMS[resource])

    if "snapshot_id" in params and params["snapshot_id"] != snapshot_id:
        _validate_id(params["snapshot_id"], "snapshot_id")
        raise CursorConflictError("conflicting snapshot_id parameter")

    run_param = params.get("run_id")
    if run_param is not None:
        _validate_id(run_param, "run_id")

    manifest = _load_pinned_manifest(store, snapshot_id)
    if run_param is not None and manifest.run_id != run_param:
        raise CursorConflictError("snapshot_id does not belong to run_id")

    limit = _parse_limit(params)
    filter_Basis: List[Tuple[str, str]] = []
    items_all: Sequence[Any]

    try:
        if resource == "timeline":
            active_trial = manifest.selected_trial
            if "trial_id" in params:
                active_trial = _validate_id(params["trial_id"], "trial_id")
                filter_Basis.append(("trial_id", active_trial))
            if active_trial not in manifest.episodes:
                raise SnapshotNotFoundError(f"trial not found: {active_trial}")

            rank_filter: Optional[int] = None
            if "rank" in params:
                rank_filter = _validate_uint(params["rank"], "rank")
                filter_Basis.append(("rank", str(rank_filter)))

            start_filter: Optional[int] = None
            if "start_ns" in params:
                start_filter = _validate_uint(params["start_ns"], "start_ns")
                filter_Basis.append(("start_ns", str(start_filter)))

            end_filter: Optional[int] = None
            if "end_ns" in params:
                end_filter = _validate_uint(params["end_ns"], "end_ns")
                filter_Basis.append(("end_ns", str(end_filter)))

            if start_filter is not None and end_filter is not None and end_filter < start_filter:
                raise InvalidRequestError("end_ns must be >= start_ns")

            stream_filter: Optional[str] = None
            if "stream" in params:
                stream_filter = _validate_id(params["stream"], "stream")
                filter_Basis.append(("stream", stream_filter))

            group_filter: Optional[str] = None
            if "group_id" in params:
                group_filter = _validate_id(params["group_id"], "group_id")
                filter_Basis.append(("group_id", group_filter))

            netlayer_filter: Optional[int] = None
            if "netlayer" in params:
                netlayer_filter = _validate_uint(params["netlayer"], "netlayer")
                filter_Basis.append(("netlayer", str(netlayer_filter)))

            kind_filter: Optional[str] = None
            if "kind" in params:
                if params["kind"] not in _EVENT_KINDS:
                    raise InvalidRequestError("invalid event kind")
                kind_filter = params["kind"]
                filter_Basis.append(("kind", kind_filter))

            trace_key = manifest.traces.get(active_trial)
            events: Sequence[Event] = _load_trace_events(store, trace_key) if trace_key else ()
            filtered_events: List[Event] = []
            for ev in events:
                if rank_filter is not None and ev.rank != rank_filter:
                    continue
                if start_filter is not None and ev.end_ns <= start_filter:
                    continue
                if end_filter is not None and ev.start_ns >= end_filter:
                    continue
                if stream_filter is not None and ev.stream != stream_filter:
                    continue
                if group_filter is not None and ev.group_id != group_filter:
                    continue
                if netlayer_filter is not None and ev.netlayer != netlayer_filter:
                    continue
                if kind_filter is not None and ev.kind != kind_filter:
                    continue
                filtered_events.append(ev)
            items_all = filtered_events

        elif resource == "frontier":
            level_filter = params.get("level")
            if level_filter is not None:
                if level_filter not in _FRONTIER_LEVELS:
                    raise InvalidRequestError("invalid frontier level")
                filter_Basis.append(("level", level_filter))
                items_all = [pt for pt in manifest.frontier if pt.level == level_filter]
            else:
                items_all = manifest.frontier

        elif resource == "credits":
            layer_filter = params.get("layer")
            if layer_filter is not None:
                if layer_filter not in LAYERS:
                    raise InvalidRequestError("invalid layer")
                filter_Basis.append(("layer", layer_filter))
            level_filter = params.get("level")
            if level_filter is not None:
                if level_filter not in _EVIDENCE_LEVELS:
                    raise InvalidRequestError("invalid level")
                filter_Basis.append(("level", level_filter))
            items_all = [
                cr for cr in manifest.credits
                if (layer_filter is None or cr.layer == layer_filter)
                and (level_filter is None or cr.level == level_filter)
            ]

        elif resource == "patches":
            active_trial = manifest.selected_trial
            if "trial_id" in params:
                active_trial = _validate_id(params["trial_id"], "trial_id")
                filter_Basis.append(("trial_id", active_trial))
            if active_trial not in manifest.episodes:
                raise SnapshotNotFoundError(f"trial not found: {active_trial}")

            fw_filter = params.get("framework")
            if fw_filter is not None:
                if fw_filter not in _FRAMEWORKS:
                    raise InvalidRequestError("invalid framework")
                filter_Basis.append(("framework", fw_filter))

            loaded: List[Patch] = []
            for p_key in manifest.patches.get(active_trial, ()):
                patch_obj = _get_cached(store, p_key, Patch, "patch")
                if patch_obj.tuner_id:
                    _get_cached(store, patch_obj.tuner_id, dict, "tuner")
                if fw_filter is not None and patch_obj.framework != fw_filter:
                    continue
                loaded.append(patch_obj)
            items_all = loaded

        elif resource == "trials":
            rows = []
            for key in manifest.episodes.values():
                ep = store.get(key, Episode)
                r = ep.result
                rows.append({"trial_id": ep.trial_id, "generation": ep.genome.generation,
                             "operator": ep.genome.operator, "baseline_id": ep.baseline_id,
                             "verdict": r.verdict, "level": r.level, "metrics": r.metrics,
                             "issue": r.issues[0].code if r.issues else None})
            items_all = sorted(rows, key=lambda row: (row["generation"], row["trial_id"]))
        else:  # agents
            items_all = manifest.agents

    except (InvalidRequestError, SnapshotNotFoundError, CursorConflictError, SnapshotUnavailableError):
        raise
    except (ValueError, OSError, EOFError, TypeError) as exc:
        raise SnapshotUnavailableError("corrupt subresource object") from exc

    filter_sig = digest([resource, filter_Basis])[:16]
    offset = _parse_cursor(params.get("cursor"), snapshot_id, filter_sig, len(items_all))
    sliced = tuple(items_all[offset : offset + limit])
    next_offset = offset + limit
    next_cursor = _make_cursor(snapshot_id, filter_sig, next_offset) if next_offset < len(items_all) else None

    result_page = Page(
        schema=PAGE_SCHEMA,
        snapshot_id=snapshot_id,
        items=sliced,
        next_cursor=next_cursor,
    )
    safe_payload(result_page)
    decode(Page, _encode_any(result_page))
    return result_page


def _encode_any(record: object) -> dict:
    from autotango.training.contracts import encode

    return encode(record)


def read_subresource(
    store: TrainingStore,
    resource: str,
    params: Mapping[str, str],
    patch_id: Optional[str] = None,
) -> object:
    """Resolve non-paginated or paginated Studio v4 subresources with strict parameter validation."""
    if resource in _PAGE_RESOURCES and patch_id is None:
        _validate_params_map(params, _ALLOWED_PAGE_PARAMS[resource])
        snap_param = params.get("snapshot_id")
        run_param = params.get("run_id")
        snap_id, manifest, _ = resolve_manifest(store, snapshot_id=snap_param, run_id=run_param)
        if snap_id is None or manifest is None:
            raise SnapshotNotFoundError("no committed snapshot")
        return page(snap_id, resource, params, store)

    key_name = "patch_detail" if (resource == "patches" and patch_id is not None) else resource
    if key_name not in _ALLOWED_OBJECT_PARAMS:
        raise SnapshotNotFoundError(f"unknown resource: {resource}")

    _validate_params_map(params, _ALLOWED_OBJECT_PARAMS[key_name])
    if patch_id is not None:
        _validate_id(patch_id, "patch_id")

    snap_id, manifest, _ = resolve_manifest(
        store,
        snapshot_id=params.get("snapshot_id"),
        run_id=params.get("run_id"),
    )
    if snap_id is None or manifest is None:
        raise SnapshotNotFoundError("no committed snapshot")

    try:
        if key_name == "topology":
            topo = _get_cached(store, manifest.topology_id, Topology, "topology")
            safe_payload(topo)
            return topo

        if key_name == "memory":
            safe_payload(manifest.memory)
            return manifest.memory

        if key_name == "fsir":
            active_trial = manifest.selected_trial
            if "trial_id" in params:
                active_trial = _validate_id(params["trial_id"], "trial_id")
            if active_trial not in manifest.episodes:
                raise SnapshotNotFoundError(f"trial not found: {active_trial}")
            obj = _get_cached(store, manifest.fsirs[active_trial], FSIR, "fsir")
            safe_payload(obj)
            return obj

        if key_name == "retrieval":
            active_trial = manifest.selected_trial
            if "trial_id" in params:
                active_trial = _validate_id(params["trial_id"], "trial_id")
            if active_trial not in manifest.episodes:
                raise SnapshotNotFoundError(f"trial not found: {active_trial}")
            if active_trial not in manifest.retrievals:
                raise SnapshotNotFoundError(f"retrieval not recorded for trial: {active_trial}")
            obj = _get_cached(store, manifest.retrievals[active_trial], Retrieval, "retrieval")
            safe_payload(obj)
            return obj

        # patch_detail: only serve sanitized patches registered in the verified manifest
        assert patch_id is not None
        if "trial_id" in params:
            trial = _validate_id(params["trial_id"], "trial_id")
            if trial not in manifest.episodes:
                raise SnapshotNotFoundError(f"trial not found: {trial}")
            trial_keys = (manifest.patches.get(trial, ()),)
        else:
            trial_keys = tuple(manifest.patches[t] for t in sorted(manifest.patches.keys()))

        for keys in trial_keys:
            for p_key in keys:
                patch_obj: Patch = _get_cached(store, p_key, Patch, "patch")
                if patch_obj.tuner_id:
                    _get_cached(store, patch_obj.tuner_id, dict, "tuner")
                if patch_obj.patch_id == patch_id or p_key == patch_id:
                    safe_payload(patch_obj)
                    return patch_obj
        raise SnapshotNotFoundError(f"patch not found: {patch_id}")

    except (InvalidRequestError, SnapshotNotFoundError, CursorConflictError, SnapshotUnavailableError):
        raise
    except (ValueError, OSError, EOFError, TypeError) as exc:
        raise SnapshotUnavailableError("corrupt subresource object") from exc
