"""Stage 2 Carbon D verification suite for Studio v4 snapshot, HTTP router and web assets."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import http.client
import json
import re
import threading
import unittest
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Tuple

from autotango import AUTOTANGO_ROOT, sanitize_text
from autotango.studio.training_http import (
    WEB_V4_DIR,
    dispatch,
    make_standalone_v4_handler,
    parse_request_target,
)
from autotango.studio.training_snapshot import (
    CursorConflictError,
    InvalidRequestError,
    MAX_SNAPSHOT_ITEMS,
    SnapshotNotFoundError,
    SnapshotUnavailableError,
    build_training_snapshot,
    clear_snapshot_cache,
    page,
)
from autotango.tests.training_fixtures import pair
from autotango.training.contracts import (
    LAYERS,
    Agent,
    Credit,
    Edit,
    Episode,
    Error,
    Event,
    FSIR,
    Hit,
    Issue,
    MemorySummary,
    Metrics,
    Page,
    Pair,
    Patch,
    Point,
    Query,
    Result,
    Retrieval,
    Snapshot,
    SourceRef,
    Topology,
    TrainingGenome,
    VM,
    canonical,
    decode,
    digest,
    encode,
    fsir_id,
    loads,
)
from autotango.training.ports import Manifest
from autotango.training.storage import TrainingStore


def _make_genome(target_fsir_id: str, parents: Tuple[str, ...], op: str,
                 touched: Tuple[str, ...], seed: int, gen: int) -> TrainingGenome:
    body = {
        "fsir_id": target_fsir_id,
        "parent_ids": list(parents),
        "operator": op,
        "touched": list(touched),
        "seed": seed,
        "generation": gen,
    }
    gid = digest(body)
    return TrainingGenome(gid, target_fsir_id, parents, op, touched, seed, gen)


def _populate_run(
    store: TrainingStore,
    run_id: str = "ms17",
    framework: str = "mindspeed",
    generation: int = 0,
    previous_id: str = None,
    event_count: int = 8,
    extra_bulk: bool = False,
) -> Tuple[str, Manifest]:
    """Build and commit a realistic multi-trial Manifest with real content-addressed references."""
    base_fsir, base_ctx = pair()
    if framework == "torchtitan_npu":
        prof = replace(base_ctx.profile, id="tt_v4_graph", stack_rev="c8990d9ad56f")
        topo = replace(base_ctx.topology, topology_id="demo16", world_size=2)
        f0 = replace(
            base_fsir,
            framework="torchtitan_npu",
            revision="c8990d9ad56f",
            profile=prof.id,
            topology_id=topo.topology_id,
        )
    else:
        prof = base_ctx.profile
        topo = base_ctx.topology
        f0 = base_fsir

    prof_key = store.put(prof)
    topo_key = store.put(topo)
    context_id = digest([prof, topo])

    # Trial t0: baseline pass with overlap events
    f0_key = store.put(f0)
    assert f0_key == fsir_id(f0)
    g0 = _make_genome(f0_key, (), "init_baseline", ("sched",), 17, 0)

    t0_events: List[dict] = []
    for idx in range(event_count):
        rank = idx % 2
        start = (idx // 2) * 20
        end = start + 18
        is_comm = idx % 3 == 1
        ev = Event(
            event_id=f"ev_{generation}_{idx:04d}",
            node_id="r" if is_comm else "f",
            rank=rank,
            stream="comm" if is_comm else "compute",
            start_ns=start + (4 if is_comm else 0),
            end_ns=end + (6 if is_comm else 0),
            predecessors=(f"ev_{generation}_{idx - 2:04d}",) if idx >= 2 else (),
            kind="comm" if is_comm else "compute",
            group_id="dp0" if is_comm else None,
            netlayer=0 if is_comm else None,
            bytes=100 if is_comm else 0,
            hbm_bytes=4096 + idx * 64,
        )
        t0_events.append(encode(ev))
    trace0_key = store.put(t0_events)

    res0 = Result(
        schema="autotango.result.v1",
        run_id=run_id,
        trial_id="t0",
        genome_id=g0.genome_id,
        fsir_id=f0_key,
        context_id=context_id,
        level="V1",
        backend="python",
        verdict="pass",
        metrics=Metrics(0.62, 90, 65536, 0.05, 0.22),
        issues=(),
        trace_id=trace0_key,
        receipt_id=None,
        calibration_id=None,
        vm=VM("skip", "skip", "skip", (), None),
    )
    ep0 = Episode("t0", run_id, g0, res0, None, ("atom_overlap_01",), (), 0.12)
    ep0_key = store.put(ep0)

    # Trial t1: evolved pass child (selected_trial)
    f1 = replace(f0, options=replace(f0.options, hccl_adaptive=True))
    f1_key = store.put(f1)
    g1 = _make_genome(f1_key, (g0.genome_id,), "mut_comm_overlap", ("comm", "graph"), 17, generation)

    t1_raw_events: List[dict] = []
    total_t1_events = 135 if extra_bulk else event_count
    # Deliberately store in reverse index order to verify Snapshot/page sort by (start_ns, rank, event_id)
    for idx in reversed(range(total_t1_events)):
        rank = idx % 2
        slot = idx // 2
        is_comm = slot % 2 == 1
        ev1 = Event(
            event_id=f"e1_{generation}_{idx:04d}",
            node_id="r" if is_comm else "b",
            rank=rank,
            stream="comm" if is_comm else "compute",
            start_ns=slot * 10,
            end_ns=slot * 10 + (14 if is_comm else 12),
            predecessors=(),
            kind="comm" if is_comm else "compute",
            group_id="dp0" if is_comm else None,
            netlayer=0 if is_comm else None,
            bytes=200 if is_comm else 0,
            hbm_bytes=8192 + idx * 32,
        )
        t1_raw_events.append(encode(ev1))
    trace1_key = store.put(t1_raw_events)

    res1 = Result(
        schema="autotango.result.v1",
        run_id=run_id,
        trial_id="t1",
        genome_id=g1.genome_id,
        fsir_id=f1_key,
        context_id=context_id,
        level="V1",
        backend="python",
        verdict="pass",
        metrics=Metrics(0.71 if generation == 0 else 0.75, 78 if generation == 0 else 72, 61440, 0.03, 0.14),
        issues=(),
        trace_id=trace1_key,
        receipt_id=None,
        calibration_id=None,
        vm=VM("skip", "skip", "skip", (), None),
    )
    ep1 = Episode("t1", run_id, g1, res1, "t0", ("atom_overlap_01",), ("LL-TRAIN-001",), 0.28)
    ep1_key = store.put(ep1)

    # Trial t_reject: V0 static gate rejection with structured witness and no trace
    f_rej = replace(f0, options=replace(f0.options, moe_mc2=True, moe_overlap=True))
    f_rej_key = store.put(f_rej)
    g_rej = _make_genome(f_rej_key, (g0.genome_id,), "mut_mc2_conflict", ("comm",), 19, generation)
    rej_issue = Issue("CAPABILITY", "comm", "mc2_excludes_overlap", ("ar", "dp0"), (0, 1), "LL-TRAIN-002")
    res_rej = Result(
        schema="autotango.result.v1",
        run_id=run_id,
        trial_id="t_reject",
        genome_id=g_rej.genome_id,
        fsir_id=f_rej_key,
        context_id=context_id,
        level="V0",
        backend="static",
        verdict="reject",
        metrics=None,
        issues=(rej_issue,),
        trace_id=None,
        receipt_id=None,
        calibration_id=None,
        vm=VM("skip", "skip", "skip", (), None),
    )
    ep_rej = Episode("t_reject", run_id, g_rej, res_rej, "t0", (), ("LL-TRAIN-002",), 0.0)
    ep_rej_key = store.put(ep_rej)

    # Retrieval, Patches (with tuner object), Knowledge
    src_ref = SourceRef("MindSpeed", "b2d2e775865c", "mindspeed/core/parallel_state.py", "init_model_parallel", 312)
    ret = Retrieval(
        query=Query(f1.framework, prof.id, "comm", ("overlap", "ring"), ("incast",), (), 5),
        hits=(
            Hit("atom_overlap_01", "comm", 0.84, 0.31, 0.16, 0.22, 0.15, 1.0, "L2_DRAFT", ("LL-TRAIN-001",), (src_ref,)),
        ),
        guard_ids=("guard_ep_domain_unique",),
        latency_ns=42000,
        diversity=0.88,
    )
    ret_key = store.put(ret)

    tuner_key = store.put({"version": 1, "op_types": {"allreduce": {"rules": []}}})
    patch_ms = Patch(
        patch_id=f"patch_{run_id}_ms_g{generation}",
        fsir_id=f1_key,
        framework="mindspeed",
        revision="b2d2e775865c",
        status="ready",
        argv=("--seq-length", "8", "--hccl-group-buffer-adaptive"),
        env=(Pair("HCCL_BUFFSIZE", "256"),),
        recipe=(Edit("hccl_adaptive", False, True),),
        hooks=("mindspeed.features_manager.hccl_buffer",),
        tuner_id=tuner_key,
        unsupported=(),
        restart=True,
    )
    patch_tt = Patch(
        patch_id=f"patch_{run_id}_tt_g{generation}",
        fsir_id=f1_key,
        framework="torchtitan_npu",
        revision="c8990d9ad56f",
        status="partial",
        argv=("--module", "torchtitan_npu_recipes.deepseek_v4"),
        env=(Pair("TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER", "1"),),
        recipe=(Edit("training.num_tokens_per_train_step", 16, 16),),
        hooks=(),
        tuner_id=None,
        unsupported=("hccl_adaptive_buffer_hook",),
        restart=False,
    )
    p_ms_key = store.put(patch_ms)
    p_tt_key = store.put(patch_tt)
    know_key = store.put({"atoms": ["atom_overlap_01"], "lessons": ["LL-TRAIN-001", "LL-TRAIN-002"]})

    frontier_pts = [
        Point("t0", f0_key, "V1", 0, ("0", "0", "eager", "none"), res0.metrics),
        Point("t1", f1_key, "V1", generation, ("0", "0", "eager", "none"), res1.metrics),
    ]

    credit_list: List[Credit] = [
        Credit(layer, f"op_{layer}_{idx}", "V1", 6, 3, 1, 0.15 * (idx + 1), "ablation")
        for idx in range(24 if extra_bulk else 1)
        for layer in LAYERS
    ]

    agent_list: List[Agent] = [
        Agent("astra_coordinator", "orchestrator", "done", "task_stage2_init", None),
        Agent("carbon_a_fsir", "carbon_high", "done", "task_adapters", None),
        Agent("carbon_b_evotrain", "carbon_high", "done", "task_search", None),
        Agent("carbon_c_sim", "carbon_high", "done", "task_hccl_sim", None),
        Agent("carbon_d_studio", "carbon_high", "running", "task_studio_ui", None),
    ]
    if extra_bulk:
        for extra_idx in range(110):
            agent_list.append(Agent(f"worker_{extra_idx}", "carbon_high", "done", f"task_{extra_idx}", None))

    manifest = Manifest(
        schema="autotango.run.v1",
        run_id=run_id,
        generation=generation,
        context_id=context_id,
        previous_id=previous_id,
        profile_id=prof_key,
        topology_id=topo_key,
        selected_trial="t1",
        episodes={"t0": ep0_key, "t1": ep1_key, "t_reject": ep_rej_key},
        fsirs={"t0": f0_key, "t1": f1_key, "t_reject": f_rej_key},
        traces={"t0": trace0_key, "t1": trace1_key},
        retrievals={"t1": ret_key},
        patches={"t1": (p_ms_key, p_tt_key)},
        frontier=tuple(frontier_pts),
        credits=tuple(credit_list),
        agents=tuple(agent_list),
        memory=MemorySummary(
            episodes=3,
            lessons=2,
            virtual_drafts=1,
            maturity={"L0": 1, "L1": 1, "L2": 1, "L3": 0, "L4": 0},
            calibration_id=None,
            holdout_mape=None,
        ),
        knowledge=(know_key,),
    )
    committed_key = store.commit(run_id, generation, manifest)
    return committed_key, manifest


class StudioV4SnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_snapshot_cache()

    def test_empty_store_returns_clean_empty_snapshot(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            snap = build_training_snapshot(store)
            self.assertEqual(snap.state, "empty")
            self.assertIsNone(snap.snapshot_id)
            self.assertIsNone(snap.run_id)
            self.assertIsNone(snap.trial_id)
            self.assertIsNone(snap.fsir)
            self.assertIsNone(snap.result)
            self.assertEqual(snap.timeline, ())
            self.assertEqual(snap.frontier, ())
            self.assertEqual(snap.credits, ())
            self.assertEqual(snap.patches, ())
            self.assertEqual(snap.agents, ())
            self.assertEqual(snap.memory.episodes, 0)
            self.assertEqual(decode(Snapshot, encode(snap)), snap)

            with self.assertRaises(SnapshotNotFoundError):
                build_training_snapshot(store, run_id="ms17")
            with self.assertRaises(SnapshotNotFoundError):
                build_training_snapshot(store, trial_id="t0")

    def test_populated_manifest_projection_identity_and_separate_experiments(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            ms_key, ms_manifest = _populate_run(store, run_id="ms17", framework="mindspeed", generation=0)
            tt_key, tt_manifest = _populate_run(store, run_id="tt23", framework="torchtitan_npu", generation=0)

            # Verify raw trace contract: store.get(key, list) + decode(Event, item)
            raw_trace = store.get(ms_manifest.traces["t1"], list)
            self.assertIsInstance(raw_trace, list)
            decoded_first = decode(Event, raw_trace[0])
            self.assertIsInstance(decoded_first, Event)

            # Latest run is tt23; verify snapshot_id == digest(manifest) and store.get(snapshot_id, Manifest)
            latest_snap = build_training_snapshot(store)
            self.assertEqual(latest_snap.state, "ready")
            self.assertEqual(latest_snap.run_id, "tt23")
            self.assertEqual(latest_snap.snapshot_id, digest(tt_manifest))
            self.assertEqual(latest_snap.snapshot_id, tt_key)
            self.assertEqual(store.get(latest_snap.snapshot_id, Manifest), tt_manifest)
            self.assertEqual(fsir_id(latest_snap.fsir), latest_snap.result.fsir_id)

            # Explicit ms17 experiment comparison keeps distinct framework, profile and metrics unaltered
            ms_snap = build_training_snapshot(store, run_id="ms17")
            self.assertEqual(ms_snap.run_id, "ms17")
            self.assertEqual(ms_snap.snapshot_id, ms_key)
            self.assertEqual(ms_snap.fsir.framework, "mindspeed")
            self.assertEqual(latest_snap.fsir.framework, "torchtitan_npu")
            self.assertEqual(ms_snap.result.metrics.step_ns, 78)

            # Timeline sorted strictly by (start_ns, rank, event_id)
            keys = [(e.start_ns, e.rank, e.event_id) for e in ms_snap.timeline]
            self.assertEqual(keys, sorted(keys))

            # Inspecting rejected trial returns structured issues, null metrics and empty timeline
            rej_snap = build_training_snapshot(store, run_id="ms17", trial_id="t_reject")
            self.assertEqual(rej_snap.result.verdict, "reject")
            self.assertIsNone(rej_snap.result.metrics)
            self.assertEqual(rej_snap.timeline, ())
            self.assertEqual(len(rej_snap.issues), 1)
            self.assertEqual(rej_snap.issues[0].code, "CAPABILITY")

    def test_first_screen_cap_and_full_cursor_pagination(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            snap_id, _ = _populate_run(store, run_id="ms17", extra_bulk=True)
            snap = build_training_snapshot(store, run_id="ms17")

            self.assertEqual(len(snap.timeline), MAX_SNAPSHOT_ITEMS)
            self.assertEqual(len(snap.credits), MAX_SNAPSHOT_ITEMS)
            self.assertEqual(len(snap.agents), MAX_SNAPSHOT_ITEMS)
            self.assertLess(len(canonical(snap)), 200_000)

            # Walk all timeline pages with limit=40
            collected: List[Event] = []
            cursor = None
            pages = 0
            while True:
                params: Dict[str, str] = {"limit": "40", "trial_id": "t1"}
                if cursor is not None:
                    params["cursor"] = cursor
                pg = page(snap_id, "timeline", params, store)
                self.assertEqual(pg.snapshot_id, snap_id)
                collected.extend(pg.items)
                pages += 1
                if pg.next_cursor is None:
                    break
                cursor = pg.next_cursor

            self.assertEqual(pages, 4)
            self.assertEqual(len(collected), 135)
            self.assertEqual(
                [(e.start_ns, e.rank, e.event_id) for e in collected],
                sorted((e.start_ns, e.rank, e.event_id) for e in collected),
            )

            # Server-side timeline filtering by rank, start_ns, end_ns
            filtered_pg = page(
                snap_id,
                "timeline",
                {"rank": "1", "start_ns": "15", "end_ns": "45", "limit": "50"},
                store,
            )
            self.assertTrue(len(filtered_pg.items) > 0)
            for ev in filtered_pg.items:
                self.assertEqual(ev.rank, 1)
                self.assertGreater(ev.end_ns, 15)
                self.assertLess(ev.start_ns, 45)

    def test_cross_generation_cursor_conflict_and_fallback_on_broken_links(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            g0_id, g0_m = _populate_run(store, run_id="ms17", generation=0, extra_bulk=True)
            first_page_g0 = page(g0_id, "timeline", {"limit": "30"}, store)
            self.assertIsNotNone(first_page_g0.next_cursor)

            g1_id, g1_m = _populate_run(
                store, run_id="ms17", generation=1, previous_id=g0_id, extra_bulk=True
            )
            self.assertNotEqual(g0_id, g1_id)

            # Old cursor against new generation snapshot_id -> 409 CursorConflictError
            with self.assertRaises(CursorConflictError):
                page(g1_id, "timeline", {"limit": "30", "cursor": first_page_g0.next_cursor}, store)

            # Cursor replay with changed filter scope -> 409 CursorConflictError
            with self.assertRaises(CursorConflictError):
                page(g0_id, "timeline", {"limit": "30", "rank": "0", "cursor": first_page_g0.next_cursor}, store)

            # Pinned old snapshot_id continues to paginate cleanly
            second_page_g0 = page(g0_id, "timeline", {"limit": "30", "cursor": first_page_g0.next_cursor}, store)
            self.assertEqual(len(second_page_g0.items), 30)

            # Populate cache for generation 1, then delete generation 1's exclusive trace object (broken link)
            ready_snap = build_training_snapshot(store, run_id="ms17")
            self.assertEqual(ready_snap.state, "ready")
            self.assertEqual(ready_snap.snapshot_id, g1_id)

            g1_trace_key = g1_m.traces["t1"]
            self.assertNotEqual(g1_trace_key, g0_m.traces["t1"])
            store.path("objects", g1_trace_key[:2], g1_trace_key + ".json.gz").unlink()

            # Pinned page on broken g1_id must NOT serve stale cache; raises SnapshotUnavailableError (503)
            with self.assertRaises(SnapshotUnavailableError):
                page(g1_id, "timeline", {"limit": "10"}, store)

            # Latest snapshot automatically falls back to generation 0 and marks state="stale"
            stale_snap = build_training_snapshot(store, run_id="ms17")
            self.assertEqual(stale_snap.state, "stale")
            self.assertEqual(stale_snap.snapshot_id, g0_id)

            # Now break generation 0 as well -> no intact snapshot remains -> SnapshotUnavailableError (503)
            g0_trace_key = g0_m.traces["t1"]
            store.path("objects", g0_trace_key[:2], g0_trace_key + ".json.gz").unlink()
            with self.assertRaises(SnapshotUnavailableError):
                build_training_snapshot(store, run_id="ms17")


class StudioV4HttpAndSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_snapshot_cache()

    def test_non_v4_routes_return_none_untouched(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            for legacy_path in ("/", "/v3", "/v3/index.html", "/api/autotango/studio", "/api/autotango/v3", "/v40"):
                self.assertIsNone(dispatch("GET", legacy_path, {}, store))

    def test_standalone_http_server_status_codes_and_subresources(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            g0_id, _ = _populate_run(store, run_id="ms17", generation=0, extra_bulk=True)
            g1_id, g1_m = _populate_run(
                store, run_id="ms17", generation=1, previous_id=g0_id, extra_bulk=True
            )
            _populate_run(store, run_id="tt23", framework="torchtitan_npu", generation=0)

            server = ThreadingHTTPServer(("localhost", 0), make_standalone_v4_handler(store))
            bind_host, port = server.server_address[0], server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def req(method: str, target: str) -> Tuple[int, Dict[str, str], bytes]:
                conn = http.client.HTTPConnection(bind_host, port, timeout=5)
                try:
                    conn.request(method, target)
                    resp = conn.getresponse()
                    data = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                    return resp.status, hdrs, data
                finally:
                    conn.close()

            try:
                # 1. Static assets 200 + strict security headers
                for route, expected_ct in (
                    ("/v4", "text/html"),
                    ("/v4/app.js", "application/javascript"),
                    ("/v4/style.css", "text/css"),
                ):
                    st, hdrs, body = req("GET", route)
                    self.assertEqual(st, 200, route)
                    self.assertIn(expected_ct, hdrs["content-type"])
                    self.assertEqual(hdrs["x-content-type-options"], "nosniff")
                    self.assertEqual(hdrs["cache-control"], "no-store")
                    self.assertIn("default-src 'self'", hdrs["content-security-policy"])
                    self.assertLess(len(body), 120_000)

                # 2. Training snapshot + all 10 subresources 200
                st, _, body = req("GET", "/api/autotango/v4/training?run_id=ms17")
                self.assertEqual(st, 200)
                snap = decode(Snapshot, loads(body))
                self.assertEqual(snap.snapshot_id, g1_id)

                st, _, body = req("GET", f"/api/autotango/v4/training/fsir?snapshot_id={g1_id}")
                self.assertEqual(st, 200)
                self.assertEqual(fsir_id(decode(FSIR, loads(body))), snap.result.fsir_id)

                st, _, body = req("GET", f"/api/autotango/v4/training/retrieval?snapshot_id={g1_id}")
                self.assertEqual(st, 200)
                self.assertEqual(len(decode(Retrieval, loads(body)).hits), 1)

                st, _, body = req("GET", f"/api/autotango/v4/training/topology?snapshot_id={g1_id}")
                self.assertEqual(st, 200)
                self.assertEqual(decode(Topology, loads(body)).topology_id, "pair")

                st, _, body = req("GET", f"/api/autotango/v4/training/memory?snapshot_id={g1_id}")
                self.assertEqual(st, 200)
                self.assertEqual(decode(MemorySummary, loads(body)).episodes, 3)

                for paged_sub in ("timeline", "frontier", "credits", "patches", "agents"):
                    st, _, body = req("GET", f"/api/autotango/v4/training/{paged_sub}?snapshot_id={g1_id}&limit=5")
                    self.assertEqual(st, 200, paged_sub)
                    pg_obj = decode(Page, loads(body))
                    self.assertEqual(pg_obj.snapshot_id, g1_id)
                    self.assertGreater(len(pg_obj.items), 0)

                    # Unpinned subresource access also resolves latest intact snapshot cleanly
                    st_latest, _, body_latest = req("GET", f"/api/autotango/v4/training/{paged_sub}?limit=5")
                    self.assertEqual(st_latest, 200, paged_sub)
                    self.assertGreaterEqual(len(decode(Page, loads(body_latest)).items), 0)

                patch_id = snap.patches[0].patch_id
                st, _, body = req("GET", f"/api/autotango/v4/training/patches/{patch_id}?snapshot_id={g1_id}")
                self.assertEqual(st, 200)
                self.assertEqual(decode(Patch, loads(body)).patch_id, patch_id)

                # 3. 405 Method Not Allowed on write methods
                for write_method in ("POST", "PUT", "DELETE", "PATCH"):
                    st, hdrs, body = req(write_method, "/api/autotango/v4/training")
                    self.assertEqual(st, 405)
                    self.assertEqual(hdrs.get("allow"), "GET")
                    self.assertEqual(decode(Error, loads(body)).code, "METHOD_NOT_ALLOWED")

                    st2, _, _ = req(write_method, "/v4")
                    self.assertEqual(st2, 405)

                # 4. 400 Bad Request: unknown fields, bad IDs, limits, encoded path traversal & XSS text
                bad_targets = (
                    "/api/autotango/v4/training?unknown_field=1",
                    "/api/autotango/v4/training?run_id=..",
                    "/api/autotango/v4/training?run_id=ms17&run_id=tt23",
                    f"/api/autotango/v4/training/timeline?snapshot_id={g1_id}&limit=0",
                    f"/api/autotango/v4/training/timeline?snapshot_id={g1_id}&limit=1001",
                    f"/api/autotango/v4/training/timeline?snapshot_id={g1_id}&start_ns=50&end_ns=10",
                    "/api/autotango/v4/training/timeline?snapshot_id=not_hex_64",
                    "/v4/%2e%2e/server.py",
                    "/v4/..%2findex.html",
                    "/v4/../index.html",
                    "/v4//app.js",
                    "/v4/app.js?unexpected=1",
                    "/api/autotango/v4/%2e%2e/v3",
                    "/api/autotango/v4/training/patches/%2e%2e",
                    "/api/autotango/v4/training?run_id=%3Cscript%3Ealert(1)%3C%2Fscript%3E",
                )
                for bad in bad_targets:
                    st, _, body = req("GET", bad)
                    self.assertEqual(st, 400, bad)
                    err = decode(Error, loads(body))
                    self.assertEqual(err.schema, "autotango.error.v1")
                    self.assertNotIn(b"<script>", body)

                # 5. 404 Not Found: unknown static files, unknown subresources, unknown runs/trials/patches
                missing_targets = (
                    "/v4/",
                    "/v4/index.html",
                    "/v4/other.js",
                    "/api/autotango/v4",
                    "/api/autotango/v4/training/nonexistent",
                    "/api/autotango/v4/training?run_id=no_such_run",
                    "/api/autotango/v4/training?run_id=ms17&trial_id=no_such_trial",
                    f"/api/autotango/v4/training/patches/no_such_patch?snapshot_id={g1_id}",
                    f"/api/autotango/v4/training/retrieval?snapshot_id={g1_id}&trial_id=t0",
                )
                for miss in missing_targets:
                    st, _, body = req("GET", miss)
                    self.assertEqual(st, 404, miss)
                    self.assertEqual(decode(Error, loads(body)).code, "NOT_FOUND")

                # 6. 409 Conflict: cross-generation cursor
                _, _, g0_pg_raw = req("GET", f"/api/autotango/v4/training/timeline?snapshot_id={g0_id}&limit=10")
                g0_cursor = decode(Page, loads(g0_pg_raw)).next_cursor
                self.assertIsNotNone(g0_cursor)
                st, _, body = req(
                    "GET",
                    f"/api/autotango/v4/training/timeline?snapshot_id={g1_id}&limit=10&cursor={g0_cursor}",
                )
                self.assertEqual(st, 409)
                self.assertEqual(decode(Error, loads(body)).code, "CURSOR_CONFLICT")

                # 7. 200 stale fallback then 503 when all generations of ms17 are broken
                g1_trace = g1_m.traces["t1"]
                store.path("objects", g1_trace[:2], g1_trace + ".json.gz").unlink()
                st, _, body = req("GET", "/api/autotango/v4/training?run_id=ms17")
                self.assertEqual(st, 200)
                self.assertEqual(decode(Snapshot, loads(body)).state, "stale")

                st, _, body = req("GET", f"/api/autotango/v4/training/timeline?snapshot_id={g1_id}")
                self.assertEqual(st, 503)
                self.assertEqual(decode(Error, loads(body)).code, "SNAPSHOT_UNAVAILABLE")

                # Corrupt remaining runs/ms17/latest completely -> 503
                store.path("runs", "ms17", "latest").write_bytes(b"{corrupt_json")
                st, _, body = req("GET", "/api/autotango/v4/training?run_id=ms17")
                self.assertEqual(st, 503)
                self.assertEqual(decode(Error, loads(body)).code, "SNAPSHOT_UNAVAILABLE")
            finally:
                server.shutdown()
                server.server_close()

    def test_malicious_tainted_disk_object_blocked_before_response(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            snap_id, manifest = _populate_run(store, run_id="ms17", generation=0)

            # Craft a valid-SHA256 gzipped trace object on disk containing secret/host path payload
            marker = hashlib.sha256(b'forbidden stream label').hexdigest()[:24]
            evil_event = encode(
                Event("ev_bad", "f", 0, "Bearer " + marker, 0, 10, (), "compute", None, None, 0, 0)
            )
            evil_bytes = json.dumps([evil_event], separators=(",", ":")).encode("utf-8")
            evil_hash = hashlib.sha256(evil_bytes).hexdigest()
            evil_path = store.path("objects", evil_hash[:2], evil_hash + ".json.gz")
            evil_path.parent.mkdir(parents=True, exist_ok=True)
            evil_path.write_bytes(gzip.compress(evil_bytes, mtime=0))

            # Point tampered manifest directly at evil trace with matching sha256
            ep1 = store.get(manifest.episodes["t1"], Episode)
            tampered_ep1 = replace(ep1, result=replace(ep1.result, trace_id=evil_hash))
            ep1_bytes = canonical(tampered_ep1)
            ep1_hash = hashlib.sha256(ep1_bytes).hexdigest()
            ep1_path = store.path("objects", ep1_hash[:2], ep1_hash + ".json.gz")
            ep1_path.parent.mkdir(parents=True, exist_ok=True)
            ep1_path.write_bytes(gzip.compress(ep1_bytes, mtime=0))

            tampered_m = replace(
                manifest,
                episodes=dict(manifest.episodes, t1=ep1_hash),
                traces=dict(manifest.traces, t1=evil_hash),
            )
            m_bytes = canonical(tampered_m)
            m_hash = hashlib.sha256(m_bytes).hexdigest()
            m_path = store.path("objects", m_hash[:2], m_hash + ".json.gz")
            m_path.parent.mkdir(parents=True, exist_ok=True)
            m_path.write_bytes(gzip.compress(m_bytes, mtime=0))
            store.path("runs", "ms17", "latest").write_bytes(canonical([m_hash]))

            st, _, body = dispatch("GET", "/api/autotango/v4/training", {"run_id": "ms17"}, store)
            self.assertEqual(st, 503)
            self.assertNotIn(marker.encode(), body)
            self.assertEqual(decode(Error, loads(body)).code, "SNAPSHOT_UNAVAILABLE")


class StudioV4FrontendContractAndHygieneTests(unittest.TestCase):
    def test_frontend_layers_metrics_functions_and_zero_unsafe_patterns(self) -> None:
        html_text = (WEB_V4_DIR / "index.html").read_text(encoding="utf-8")
        js_text = (WEB_V4_DIR / "app.js").read_text(encoding="utf-8")
        css_text = (WEB_V4_DIR / "style.css").read_text(encoding="utf-8")

        # 1. Exact 5 contract layers & 5 Metrics keys match contracts.py 1-to-1
        layer_match = re.search(r"CONTRACT_LAYERS\s*=\s*\[([^\]]+)\]", js_text)
        self.assertIsNotNone(layer_match)
        js_layers = tuple(json.loads("[" + layer_match.group(1) + "]"))
        self.assertEqual(js_layers, LAYERS)

        metric_match = re.search(r"METRIC_KEYS\s*=\s*\[([^\]]+)\]", js_text)
        self.assertIsNotNone(metric_match)
        js_metrics = tuple(json.loads("[" + metric_match.group(1) + "]"))
        contract_metrics = tuple(f.name for f in dataclasses.fields(Metrics))
        self.assertEqual(js_metrics, contract_metrics)
        for m_key in contract_metrics:
            self.assertIn(m_key, html_text)

        # 2. Required functions, 5 views, v3 return link and ms17 vs tt23 comparison controls
        for fn_name in (
            "loadSnapshot",
            "renderGraph",
            "renderTimeline",
            "renderFrontier",
            "renderPatches",
            "renderAgents",
        ):
            self.assertIn(f"function {fn_name}(", js_text)
            self.assertIn(f"window.{fn_name} = {fn_name};", js_text)

        for view_id in ("view-graph", "view-timeline", "view-frontier", "view-patches", "view-agents"):
            self.assertIn(f'id="{view_id}"', html_text)

        self.assertIn('href="/"', html_text)
        self.assertIn("ms17", html_text)
        self.assertIn("tt23", html_text)
        self.assertIn("@media", css_text)
        self.assertIn(":focus-visible", css_text)

        # 3. Forbidden unsafe DOM / remote / inline-style patterns
        forbidden = (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
            "http://",
            "https://",
        )
        for asset_name, text in (("index.html", html_text), ("app.js", js_text), ("style.css", css_text)):
            for pattern in forbidden:
                self.assertNotIn(pattern, text, f"{pattern} found in {asset_name}")
        self.assertNotIn("style=", html_text)
        self.assertNotIn(".style.", js_text)

    def test_all_carbon_d_files_pass_sanitize_text_audit(self) -> None:
        owned_files = (
            AUTOTANGO_ROOT / "studio" / "training_snapshot.py",
            AUTOTANGO_ROOT / "studio" / "training_http.py",
            WEB_V4_DIR / "index.html",
            WEB_V4_DIR / "app.js",
            WEB_V4_DIR / "style.css",
            AUTOTANGO_ROOT / "tests" / "test_v4_d.py",
        )
        for file_path in owned_files:
            content = file_path.read_text(encoding="utf-8")
            self.assertEqual(sanitize_text(content), content, f"sanitization diff in {file_path.name}")

    def test_parse_request_target_strict(self) -> None:
        path, params = parse_request_target("/api/autotango/v4/training?run_id=ms17&trial_id=t1")
        self.assertEqual(path, "/api/autotango/v4/training")
        self.assertEqual(params, {"run_id": "ms17", "trial_id": "t1"})
        for invalid in ("/v4?a=1&a=2", "/v4?no_equals", "/v4#frag"):
            with self.assertRaises(InvalidRequestError):
                parse_request_target(invalid)

    def test_subresource_filters_and_cache_hit_consistency(self) -> None:
        with TemporaryDirectory() as tmp:
            store = TrainingStore(Path(tmp))
            snap_id, manifest = _populate_run(store, run_id="ms17", generation=0)

            # Repeated reads hit verified object cache and return identical immutable records
            s1 = build_training_snapshot(store, run_id="ms17")
            s2 = build_training_snapshot(store, run_id="ms17")
            self.assertEqual(s1, s2)

            # Frontier level filter, Credits layer filter, Patches framework filter
            fr_v1 = page(snap_id, "frontier", {"level": "V1"}, store)
            self.assertEqual(len(fr_v1.items), 2)
            fr_v2 = page(snap_id, "frontier", {"level": "V2"}, store)
            self.assertEqual(len(fr_v2.items), 0)

            cr_comm = page(snap_id, "credits", {"layer": "comm"}, store)
            self.assertEqual(len(cr_comm.items), 1)
            self.assertEqual(cr_comm.items[0].layer, "comm")

            pa_ms = page(snap_id, "patches", {"framework": "mindspeed"}, store)
            self.assertEqual(len(pa_ms.items), 1)
            self.assertEqual(pa_ms.items[0].framework, "mindspeed")

            # Rejected trial with trace_id=None returns valid empty timeline page
            empty_tl = page(snap_id, "timeline", {"trial_id": "t_reject"}, store)
            self.assertEqual(empty_tl.items, ())
            self.assertIsNone(empty_tl.next_cursor)

            # Invalid enum values raise InvalidRequestError (400)
            for res_name, bad_params in (
                ("frontier", {"level": "V0"}),
                ("credits", {"layer": "unknown_layer"}),
                ("patches", {"framework": "pytorch_raw"}),
                ("timeline", {"kind": "unknown_kind"}),
            ):
                with self.assertRaises(InvalidRequestError):
                    page(snap_id, res_name, bad_params, store)

            # Non-manifest object key passed as snapshot_id raises InvalidRequestError (400)
            non_manifest_key = manifest.topology_id
            st, _, body = dispatch(
                "GET", "/api/autotango/v4/training/timeline", {"snapshot_id": non_manifest_key}, store
            )
            self.assertEqual(st, 400)
            self.assertEqual(decode(Error, loads(body)).code, "BAD_REQUEST")

            # Broken tuner_id reference on disk invalidates patch read -> 503
            patch_obj = store.get(manifest.patches["t1"][0], Patch)
            assert patch_obj.tuner_id is not None
            store.path("objects", patch_obj.tuner_id[:2], patch_obj.tuner_id + ".json.gz").unlink()
            st_broken, _, _ = dispatch(
                "GET", f"/api/autotango/v4/training/patches/{patch_obj.patch_id}", {"snapshot_id": snap_id}, store
            )
            self.assertEqual(st_broken, 503)


if __name__ == "__main__":
    unittest.main()
