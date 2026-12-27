"""AutoTango v3.0 Studio Telemetry Aggregator & Standalone/Bridged Cockpit Server.

Provides:
  1. `build_unified_v3_snapshot()`: zero-secret JSON snapshot uniting Layer-1 Core (Tango-KIR
     L0-L4 maturity histogram, LL-XXX lessons ledger, LTM & episodic counts) + Layer-2 Swarm
     (SOP lanes, Code-as-Harness friction counts, 3+1 heterogeneous topology).
  2. `launch_studio_server(host, port)`: bridges cleanly to the rich TriBody-Ascend visual
     console when present in the workspace, or starts a lightweight built-in stdlib HTTP
     cockpit exposing `/api/autotango/v3` and `/` in standalone open-source clones.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, __version__
from autotango.kb.governance import MATURITY_LEVELS, LessonsLedger, evaluate_atom_maturity
from autotango.kb.kir import KIRKnowledgeBase
from autotango.memory.auto_memory import LongTermMemory
from autotango.memory.episodic import EpisodicLedger
from autotango.studio.telemetry import build_studio_dashboard_payload
from autotango.swarm.harness import SOP_LANES, FrictionLedger

STUDIO_WEB_DIR: Path = Path(__file__).resolve().parent / "web"


def build_unified_v3_snapshot(
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = ASSETS_DIR,
    allowed_root: Path = AUTOTANGO_ROOT,
) -> Dict[str, Any]:
    """Assemble a strictly zero-secret unified telemetry snapshot across all 3 AutoTango v3.0 layers."""
    kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=assets_dir)
    lessons = LessonsLedger(ledger_path=assets_dir / "lessons_learned.json", allowed_root=allowed_root)
    frictions = FrictionLedger(ledger_path=assets_dir / "friction_ledger.json", allowed_root=allowed_root)
    ltm = LongTermMemory(ltm_path=assets_dir / "long_term_memory.json", allowed_root=allowed_root)
    episodes = EpisodicLedger(ledger_path=assets_dir / "episodic_ledger.jsonl", allowed_root=allowed_root).load_all()

    maturity_hist: Dict[str, int] = {lvl: 0 for lvl in MATURITY_LEVELS}
    for atom in kir_kb.all_atoms():
        lvl = evaluate_atom_maturity(
            trials=atom.posterior.trials,
            wins=atom.posterior.wins,
            distinct_ops=max(1, len(atom.posterior.evidence_ops)),
            verified_npu=True,
            source_family=str(atom.provenance.get("source_family", "")),
        )
        maturity_hist[lvl] = maturity_hist.get(lvl, 0) + 1

    return {
        "platform": "AutoTango v3.0 Unified Platform",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "layers": {
            "core": {
                "kir_total_atoms": len(kir_kb),
                "kir_provenance": kir_kb.counts_by_provenance(),
                "kir_maturity_histogram": maturity_hist,
                "lessons_total": len(lessons.lessons),
                "lessons_validated": sum(1 for l in lessons.lessons if l.status == "validated"),
                "episodes_total": len(episodes),
                "ltm_trajectories": len(ltm.trajectories),
                "ltm_antipatterns": len(ltm.antipatterns),
            },
            "swarm": {
                "topology": "3x_fast+1x_specialist",
                "sop_lanes": list(SOP_LANES.keys()),
                "friction_counts": frictions.summary_counts(),
                "pending_harness_promotions": [r.friction_key for r in frictions.pending_promotions()],
            },
            "studio": {
                "endpoint": "/api/autotango/v3",
                "tribody_bridge_available": (repo_root / "tribody_ascend").is_dir(),
            },
        },
    }


def _render_standalone_html(snapshot: Dict[str, Any]) -> str:
    core = snapshot["layers"]["core"]
    swarm = snapshot["layers"]["swarm"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AutoTango v{snapshot['version']} Unified Studio</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0b1020; color: #e2e8f0; margin: 2rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }}
    .card {{ background: #131c31; border: 1px solid #243352; border-radius: 12px; padding: 1.2rem; }}
    h1 {{ color: #60a5fa; margin-bottom: 0.3rem; }}
    h2 {{ color: #93c5fd; font-size: 1rem; margin-top: 0; }}
    code {{ color: #34d399; }}
    pre {{ background: #090e1a; padding: 0.8rem; border-radius: 8px; overflow-x: auto; font-size: 0.82rem; }}
  </style>
</head>
<body>
  <h1>AutoTango v{snapshot['version']} Unified Cockpit</h1>
  <p>3-Layer Ascend NPU Operator RSI &amp; Multi-Agent Swarm Platform (<code>/api/autotango/v3</code>)</p>
  <div class="grid">
    <div class="card">
      <h2>Layer 1 · Core RSI Harness</h2>
      <p>Tango-KIR Atoms: <strong>{core['kir_total_atoms']}</strong></p>
      <p>LL-XXX Lessons: <strong>{core['lessons_validated']}/{core['lessons_total']}</strong></p>
      <p>LTM: <strong>{core['ltm_trajectories']}</strong> traj / <strong>{core['ltm_antipatterns']}</strong> anti</p>
      <p>Episodes: <strong>{core['episodes_total']}</strong></p>
    </div>
    <div class="card">
      <h2>Layer 2 · Heterogeneous Swarm</h2>
      <p>Topology: <strong>{swarm['topology']}</strong></p>
      <p>SOP Lanes: <code>{', '.join(swarm['sop_lanes'])}</code></p>
      <p>Frictions: <code>{json.dumps(swarm['friction_counts'])}</code></p>
    </div>
  </div>
  <h2>Live JSON Telemetry</h2>
  <pre>{json.dumps(snapshot, indent=2, ensure_ascii=False)}</pre>
</body>
</html>
"""


def launch_studio_server(host: str = "127.0.0.1", port: int = 8765) -> int:
    """Launch unified Studio cockpit (prefers local TriBody-Ascend dashboard if present)."""
    try:
        from tribody_ascend.server import run_server as _run_tribody_server

        print(f"[AutoTango v{__version__} Studio] Bridging unified 3D Cockpit + /v3 + /api/autotango/v3 on http://{host}:{port}", flush=True)
        _run_tribody_server(host=host, port=port)
        return 0
    except ImportError:
        pass

    from .training_router import serve_training

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if not serve_training(self):
                self.send_error(501)

        do_DELETE = do_PUT = do_PATCH = do_HEAD = do_OPTIONS = do_POST

        def do_GET(self) -> None:  # noqa: N802
            if serve_training(self):
                return
            if self.path.startswith("/api/autotango/studio"):
                payload = build_studio_dashboard_payload()
                body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/autotango/v3"):
                snap = build_unified_v3_snapshot()
                body = json.dumps(snap, indent=2, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                index_file = STUDIO_WEB_DIR / "index.html"
                if index_file.is_file():
                    body = index_file.read_bytes()
                else:
                    body = _render_standalone_html(build_unified_v3_snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"[AutoTango v{__version__} Studio] Listening on http://{host}:{port} (API: /api/autotango/v3)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
