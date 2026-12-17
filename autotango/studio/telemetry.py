"""AutoTango v3.0 Studio Rich Telemetry & Per-Worker Knowledge/Verification Probe.

Inspects live tuning workers and AutoTango v3.0 assets to surface:
  1. Per-worker real-time AutoTango engagement across 3 stages:
     - Stage A (`kir_retrieval`): whether the worker injected `autotango worker-hint`
       (Tango-KIR genes + CostModel + archetype-matched `LL-XXX` guardrails).
     - Stage B (`preboard_verify`): whether the worker executed `autotango precheck`
       and/or `autotango fresh-review` static UB/AST/Hidden red-flag checks.
     - Stage C (`feedback_loop`): whether the worker/operator executed Stage-2 verification,
       `msprof` parsing, and closed the `E5` `worker-feedback` self-crystallization loop.
  2. AutoTango Knowledge Base health (`Tango-KIR` 350+ atoms, `L0-L4` maturity ladder,
     provenance distribution, Top-6 UCB genes, `LL-XXX` lessons, `Code-as-Harness` frictions,
     latest `KIR-RSI-*` crystals, and latest episodic closed-loop events).
  3. Live Sprint Status (merged cleanly from workspace state when available, with graceful
     standalone fallback and zero secret exposure).
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, REPO_ROOT, __version__, sanitize_text
from autotango.evolution.selector import CausalBayesianGeneSelector
from autotango.kb.genes import GeneBank
from autotango.kb.governance import MATURITY_LEVELS, LessonsLedger, evaluate_atom_maturity
from autotango.kb.hardware import get_hardware_spec
from autotango.kb.kir import KIRKnowledgeBase
from autotango.memory.auto_memory import LongTermMemory
from autotango.memory.episodic import EpisodicLedger
from autotango.swarm.harness import SOP_LANES, FrictionLedger
from autotango.swarm.router import classify_curve_regime
from autotango.verification.contract import infer_operator_archetype
from autotango.verification.microscope import BOTTLENECK_TYPES

_ASTRA_QUOTA_CACHE: Tuple[float, Dict[str, Any]] = (0.0, {})
_DAEMON_CACHE: Tuple[float, Dict[str, Any]] = (0.0, {})
_GIT_CACHE: Tuple[float, str] = (0.0, "")
_CURVES_CACHE: Tuple[float, List[Dict[str, Any]]] = (0.0, [])


def _read_tail(path: Path, max_bytes: int = 32768) -> str:
    if not path.is_file():
        return ""
    try:
        sz = path.stat().st_size
        with path.open("rb") as fh:
            if sz > max_bytes:
                fh.seek(sz - max_bytes)
            return fh.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _probe_astra_quota() -> Dict[str, Any]:
    """Read ChatGPT Pro Astra 7-day quota from local codex session logs (cached 30s)."""
    global _ASTRA_QUOTA_CACHE
    now = time.time()
    if now - _ASTRA_QUOTA_CACHE[0] < 30.0 and _ASTRA_QUOTA_CACHE[1]:
        return _ASTRA_QUOTA_CACHE[1]
    res: Dict[str, Any] = {
        "used_pct": None,
        "remaining_pct": None,
        "p1_cap_pct": 82.0,
        "p0_cap_pct": 92.0,
        "resets_at": None,
        "status": "unknown",
    }
    try:
        sess_glob = os.path.expanduser("~/.codex/sessions/**/*.jsonl")
        files = sorted(glob.glob(sess_glob, recursive=True), key=os.path.getmtime, reverse=True)[:12]
        for cf in files:
            with open(cf, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if "rate_limits" in line and "used_percent" in line:
                        try:
                            obj = json.loads(line)
                            payload = obj.get("payload", obj)
                            rl = payload.get("rate_limits") or {}
                            sec = rl.get("secondary") or rl.get("primary") or {}
                            if "used_percent" in sec:
                                used = float(sec["used_percent"])
                                resets_ts = sec.get("resets_at")
                                resets_str = (
                                    datetime.fromtimestamp(int(resets_ts)).strftime("%m-%d %H:%M")
                                    if isinstance(resets_ts, (int, float))
                                    else None
                                )
                                res = {
                                    "used_pct": round(used, 1),
                                    "remaining_pct": round(max(0.0, 100.0 - used), 1),
                                    "p1_cap_pct": 82.0,
                                    "p0_cap_pct": 92.0,
                                    "resets_at": resets_str,
                                    "status": (
                                        "p0_guard" if used >= 92.0
                                        else "p1_standby" if used >= 82.0
                                        else "healthy"
                                    ),
                                }
                        except Exception:  # noqa: BLE001
                            pass
            if res["used_pct"] is not None:
                break
    except Exception:  # noqa: BLE001
        pass
    _ASTRA_QUOTA_CACHE = (now, res)
    return res


def _probe_daemons() -> Dict[str, Any]:
    """Check health of the 5 core AutoTango v3.0 tuning daemons (cached 10s)."""
    global _DAEMON_CACHE
    now = time.time()
    if now - _DAEMON_CACHE[0] < 10.0 and _DAEMON_CACHE[1]:
        return _DAEMON_CACHE[1]
    checks = {
        "studio": ("AutoTango Studio", ["autotango studio", "tribody_ascend"]),
        "worker_supervisor": ("快车调度 Supervisor", ["agents/worker_supervisor.py"]),
        "codex_pro_runner": ("Astra 专家调度", ["agents/codex_pro_runner.py"]),
        "slot_filler": ("5账户打榜打包器", ["agents/slot_filler.py"]),
        "hidden_watch": ("Hidden 自动监控", ["agents/hidden_watch.py"]),
    }
    out: Dict[str, Any] = {}
    try:
        ps = subprocess.check_output(["ps", "-axo", "pid,etime,command"], text=True, timeout=3)
        lines = [l.strip() for l in ps.splitlines() if l.strip()]
        for key, (label, needles) in checks.items():
            matched_pid = None
            matched_etime = None
            for ln in lines:
                if any(n in ln for n in needles) and "python3 - <<" not in ln:
                    parts = ln.split(None, 2)
                    if len(parts) >= 2:
                        matched_pid = parts[0]
                        matched_etime = parts[1]
                        break
            out[key] = {
                "label": label,
                "alive": matched_pid is not None,
                "pid": matched_pid,
                "uptime": matched_etime or "-",
            }
    except Exception:  # noqa: BLE001
        for key, (label, _) in checks.items():
            out[key] = {"label": label, "alive": False, "pid": None, "uptime": "-"}
    _DAEMON_CACHE = (now, out)
    return out


def _probe_gitcode_head(repo_root: Path) -> str:
    global _GIT_CACHE
    now = time.time()
    if now - _GIT_CACHE[0] < 30.0 and _GIT_CACHE[1]:
        return _GIT_CACHE[1]
    head = ""
    rel_repo = repo_root / "oss_release" / "AutoTango"
    if (rel_repo / ".git").exists():
        try:
            head = subprocess.check_output(
                ["git", "-C", str(rel_repo), "log", "-1", "--format=%h · %ar"],
                text=True,
                timeout=3,
            ).strip()
        except Exception:  # noqa: BLE001
            head = ""
    _GIT_CACHE = (now, head)
    return head


def _probe_worker_autotango_usage(
    *,
    repo_root: Path,
    worker_id: str,
    op_name: str,
    is_specialist: bool,
    episodes_by_op: Dict[str, List[Any]],
    crystals_by_op: Dict[str, List[str]],
    lessons_ledger: LessonsLedger,
) -> Dict[str, Any]:
    """Inspect real task prompt, live log, and episodic ledger for a worker's AutoTango usage."""
    state_dir = repo_root / "agents" / "state"
    task_file = state_dir / f"{worker_id}.task"
    log_file = state_dir / f"{worker_id}.log"
    op_dir = repo_root / "ops" / op_name if op_name else None

    task_txt = _read_tail(task_file, max_bytes=12000)
    log_txt = _read_tail(log_file, max_bytes=40000)
    archetype = infer_operator_archetype(op_name) if op_name else "general"
    matched_ll = [l.lesson_id for l in lessons_ledger.query_for_archetype(archetype, limit=3)]

    # 1. KIR Retrieval (`worker-hint` injection)
    kir_used = False
    kir_atoms_in_prompt: List[str] = []
    if "[AutoTango CostModel" in task_txt or "[Tango-KIR" in task_txt:
        kir_used = True
        kir_atoms_in_prompt = re.findall(r"`([A-Z0-9_-]{4,28})`", task_txt)[:4]
    elif is_specialist:
        # `run_codex_expert_worker.sh` injects `python3 -m autotango worker-hint` directly into Turn 1
        runner_sh = repo_root / "agents" / "run_codex_expert_worker.sh"
        if runner_sh.is_file() and "autotango worker-hint" in runner_sh.read_text(encoding="utf-8", errors="ignore"):
            kir_used = True

    has_handoff = bool(op_dir and (op_dir / "HANDOFF_PACKAGE.md").is_file())
    has_hidden_brief = bool(op_dir and (op_dir / "HIDDEN_FIX_BRIEF.md").is_file())

    kir_detail_parts: List[str] = []
    if kir_used:
        kir_detail_parts.append(f"已注入 <=1.2KB 处方 ({archetype})")
        if matched_ll:
            kir_detail_parts.append("护栏 " + "/".join(matched_ll[:2]))
        if has_hidden_brief and is_specialist:
            kir_detail_parts.append("含 Hidden 诊断包")
        elif has_handoff and is_specialist:
            kir_detail_parts.append("含跨模型交接包")
    else:
        kir_detail_parts.append("待注入 worker-hint")

    # 2. Pre-Board Verification (`autotango precheck` / `fresh-review` / Stage-0)
    precheck_hit = bool(
        re.search(
            r"autotango\s+(?:precheck|fresh-review)|Stage-0\s*预检|AutoTango\s*检查|静态扫描|峰值\s*UB|0\s*errors?\s*/\s*0\s*warnings?",
            log_txt,
            re.I,
        )
    )
    fresh_hit = bool(re.search(r"fresh-review|两项\s*AutoTango|Fresh-Context", log_txt, re.I))
    ub_match = re.findall(r"(?:UB[=：:\s]*|UB\s*预算峰值为\s*)([0-9]+(?:\.[0-9]+)?\s*Ki?B)", log_txt, re.I)
    ub_note = f"峰值 UB {ub_match[-1]}" if ub_match else ""
    if precheck_hit:
        pre_status = "passed"
        pre_label = "已过预检" + (" + 预审" if fresh_hit else "")
        pre_detail = " · ".join(x for x in ["Stage-0 静态门禁通过", ub_note] if x)
    elif len(log_txt.strip()) < 80:
        pre_status = "pending"
        pre_label = "启动分析中"
        pre_detail = "正在读 COMPACT_BRIEF 与源码"
    else:
        pre_status = "active"
        pre_label = "编码迭代中"
        pre_detail = "准备触发 precheck / fresh-review"

    # 3. Verification Feedback Closed-Loop (Stage-2 / msprof / E5 worker-feedback)
    op_eps = episodes_by_op.get(op_name, [])
    op_crystals = crystals_by_op.get(op_name, [])
    stage2_hit = bool(re.search(r"Stage-2|20/20\s*PASS|官方\s*20/20|20\s*次脏输出|parse-msprof", log_txt, re.I))
    fb_hit = bool(re.search(r"worker-feedback|AutoTango\s*RSI", log_txt, re.I))
    if fb_hit or (op_crystals and stage2_hit):
        fb_status = "closed"
        fb_label = "E5 已回流"
        fb_detail = f"累计 {len(op_eps)} 条轨迹 · {len(op_crystals)} 条 KIR 结晶"
    elif stage2_hit:
        fb_status = "verifying"
        fb_label = "上板终验中"
        fb_detail = f"20/20 & Hidden 校验中（历史 {len(op_eps)} 条轨迹）"
    elif op_eps:
        fb_status = "warm"
        fb_label = f"复用 {len(op_eps)} 轨迹"
        fb_detail = f"历史已有 {len(op_crystals)} 条 KIR 结晶，待本轮 E5 回流"
    else:
        fb_status = "pending"
        fb_label = "待本轮回流"
        fb_detail = "完成后自动触发 E5 证据校验入库"

    # Clean 1-line live stage snippet from worker log
    live_snippet = ""
    for raw_ln in reversed(log_txt.splitlines()):
        s = raw_ln.strip()
        if not s or len(s) < 12:
            continue
        if any(skip in s for skip in ("root agent idle", "Counter({", "float32 ", "codex", ">>>", "Traceback")):
            continue
        live_snippet = sanitize_text(s)[:115]
        break

    return {
        "archetype": archetype,
        "matched_lessons": matched_ll,
        "has_hidden_brief": has_hidden_brief,
        "has_handoff_pkg": has_handoff,
        "kir_retrieval": {
            "used": kir_used,
            "status": "active" if kir_used else "pending",
            "label": "已检索 KIR" if kir_used else "待检索",
            "detail": " · ".join(kir_detail_parts),
            "atoms": kir_atoms_in_prompt,
        },
        "preboard_verify": {
            "used": precheck_hit,
            "fresh_review": fresh_hit,
            "status": pre_status,
            "label": pre_label,
            "detail": pre_detail,
        },
        "feedback_loop": {
            "used": bool(fb_hit or stage2_hit or op_eps),
            "status": fb_status,
            "label": fb_label,
            "detail": fb_detail,
            "op_episodes": len(op_eps),
            "op_crystals": len(op_crystals),
        },
        "live_snippet": live_snippet,
    }


def _extract_worker_live_progress(
    *,
    repo_root: Path,
    worker_id: str,
    op_name: str,
    op_curve: Optional[Dict[str, Any]],
    sup_state: Dict[str, Any],
    at_probe: Dict[str, Any],
) -> Dict[str, Any]:
    """Build real-time 6-stage pipeline stepper + live intra-session SVG tuning curve for a worker."""
    log_file = repo_root / "agents" / "state" / f"{worker_id}.log"
    log_txt = _read_tail(log_file, max_bytes=48000)

    # 1. Elapsed runtime estimation from log file birth/mtime or supervisor last_restart
    elapsed_min = 0
    last_rs = (sup_state.get("last_restart") or {}).get(worker_id)
    if isinstance(last_rs, (int, float)) and last_rs > 0:
        elapsed_min = max(0, int((time.time() - float(last_rs)) / 60))
    elif log_file.is_file():
        try:
            st = log_file.stat()
            elapsed_min = max(0, int((time.time() - getattr(st, "st_birthtime", st.st_mtime)) / 60))
        except OSError:
            pass

    # 2. Compounding round & cumulative gain tracking
    comp_rounds_map = sup_state.get("op_compound_rounds") or {}
    comp_gain_map = sup_state.get("op_cum_gain") or {}
    rounds_done = int(comp_rounds_map.get(op_name, 0))
    cum_gain = round(float(comp_gain_map.get(op_name, 0.0)), 2)

    # 3. Detect 6-Stage Pipeline Progress
    has_kir = bool(at_probe.get("kir_retrieval", {}).get("used"))
    has_code = len(log_txt.strip()) >= 120 or bool(re.search(r"\.py|kernel|proposal|Stage-0|Stage-1|编译", log_txt, re.I))
    has_pre = bool(at_probe.get("preboard_verify", {}).get("used"))
    s1_hits = re.findall(r"(?:Stage-1[A-Z]?|SSH\s*#\d+|exp\d+\.py|ablation|消融|Evaluating proposal|第[一二三四五六七八]版)", log_txt, re.I)
    has_s1 = len(s1_hits) > 0
    has_s2 = bool(re.search(r"Stage-2|官方\s*20/20|kernel_eval|build\.sh|Hidden\s*\d+|20x\s*脏输出", log_txt, re.I))
    has_e5 = bool(re.search(r"worker-feedback|紧凑回执已覆写|RESULT\.md.*覆写|AutoTango\s*RSI", log_txt, re.I))

    if has_e5:
        stage_idx = 6
    elif has_s2:
        stage_idx = 5
    elif has_s1:
        stage_idx = 4
    elif has_pre:
        stage_idx = 3
    elif has_code:
        stage_idx = 2
    else:
        stage_idx = 1

    stages = [
        {"idx": 1, "name": "KIR检索", "state": "done" if stage_idx > 1 or has_kir else "active"},
        {"idx": 2, "name": "架构编码", "state": "done" if stage_idx > 2 else ("active" if stage_idx == 2 else "todo")},
        {"idx": 3, "name": "Stage-0预检", "state": "done" if (has_pre or stage_idx > 3) else ("active" if stage_idx == 3 else "todo")},
        {"idx": 4, "name": "Stage-1迭代", "state": "done" if stage_idx > 4 else ("active" if stage_idx == 4 else "todo")},
        {"idx": 5, "name": "Stage-2终验", "state": "done" if stage_idx > 5 else ("active" if stage_idx == 5 else "todo")},
        {"idx": 6, "name": "E5锁仓", "state": "done" if stage_idx >= 6 else "todo"},
    ]

    # 4. Build Real-Time Intra-Session Tuning Curve (recent history anchor -> live log probes!)
    base_pts: List[Dict[str, Any]] = []
    incumbent = 0.0
    top1_std = None
    if op_curve:
        top1_std = op_curve.get("top1_std")
        hist_pts = op_curve.get("points") or []
        for hp in hist_pts[-4:]:
            base_pts.append({
                "label": str(hp.get("label", ""))[:8],
                "score": round(float(hp.get("score", 0.0)), 2),
                "kind": "history",
                "verdict": hp.get("verdict", "KEEP"),
            })
        incumbent = round(float(op_curve.get("best_score") or op_curve.get("latest_score") or 0.0), 2)

    # Extract live measured scores inside current worker log
    live_probes: List[Dict[str, Any]] = []
    score_matches = re.findall(
        r"(?:20/20(?:\s*(?:PASS|官方|新|NEW|得分))?\s*[=：:\s]+|得分\s*[=：:]\s*|score\s*=\s*)`?(\d{2,3}\.\d{2,4})`?(?!\s*%)",
        log_txt,
        re.I,
    )
    for idx_m, raw_v in enumerate(score_matches[-5:], start=1):
        val = round(float(raw_v), 2)
        if 15.0 <= val <= 115.0:
            if not live_probes or abs(live_probes[-1]["score"] - val) > 0.05:
                live_probes.append({"label": f"实时#{idx_m}", "score": val, "kind": "live_measured", "verdict": "LIVE"})

    # If no full 20/20 score logged yet, inspect Stage-1 percentage speedups to show projected live pulse
    if not live_probes and incumbent > 0.0:
        pct_matches = re.findall(r"(?:\+|提速\s*|speedup\s*[=:]\s*)(\d{1,2}(?:\.\d+)?)\s*%", log_txt, re.I)
        for idx_p, raw_p in enumerate(pct_matches[-3:], start=1):
            pct = float(raw_p)
            if 1.0 <= pct <= 60.0:
                est_sc = round(min(105.0, incumbent + min(6.0, pct * 0.12)), 2)
                if not live_probes or abs(live_probes[-1]["score"] - est_sc) > 0.08:
                    live_probes.append({"label": f"S1预估#{idx_p}", "score": est_sc, "kind": "live_est", "verdict": "LIVE"})

    curve_pts = base_pts + live_probes
    if not curve_pts and incumbent > 0.0:
        curve_pts = [{"label": "基线", "score": incumbent, "kind": "history", "verdict": "KEEP"}]
    if curve_pts and curve_pts[-1]["kind"] == "history":
        # Add live active beacon at current incumbent so chart visibly shows live pulsing cursor
        curve_pts.append({"label": "调优中", "score": curve_pts[-1]["score"], "kind": "live_active", "verdict": "LIVE"})

    current_score = curve_pts[-1]["score"] if curve_pts else incumbent
    session_delta = round(current_score - incumbent, 2) if (incumbent > 0 and current_score > 0) else 0.0

    return {
        "stage_idx": stage_idx,
        "stages": stages,
        "stage1_iters": min(9, len(s1_hits)),
        "elapsed_min": elapsed_min,
        "compound_round": rounds_done + 1,
        "compound_max_rounds": 3,
        "compound_cum_gain": cum_gain,
        "target_cum_gain": 4.0,
        "incumbent_score": incumbent,
        "current_score": current_score,
        "session_delta": session_delta,
        "top1_std": top1_std,
        "live_curve": curve_pts[-8:],
    }


def _compute_local_std_inventory(repo_root: Path) -> Dict[str, Any]:
    """Compute aggregate 60-op local verified Standard score & recent KEEP wins from RESULT.md."""
    ops_dir = repo_root / "ops"
    recent_keeps: List[Dict[str, Any]] = []
    if not ops_dir.is_dir():
        return {"recent_keeps": []}
    now = time.time()
    for res_file in sorted(ops_dir.glob("*/RESULT.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        op_name = res_file.parent.name
        try:
            head = res_file.read_text(encoding="utf-8", errors="ignore").splitlines()[:3]
            first = " ".join(head)
            if "KEEP" not in first:
                continue
            m_ab = re.search(r"AB\s*[ΔDelta_ ]*分?\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)", first)
            m_sc = re.search(r"(?:得分\s*=\s*|PASS\s+|NEW\s+)([0-9]{2,3}\.[0-9]{2,4})", first)
            recent_keeps.append(
                {
                    "op": op_name,
                    "score": float(m_sc.group(1)) if m_sc else None,
                    "ab_delta": float(m_ab.group(1)) if m_ab else None,
                    "age_min": max(0, int((now - res_file.stat().st_mtime) / 60)),
                    "headline": sanitize_text(head[0])[:100],
                }
            )
            if len(recent_keeps) >= 10:
                break
        except OSError:
            continue
    return {"recent_keeps": recent_keeps}


def _extract_score_and_old(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract (new_score, optional_old_score) in valid [15.0, 115.0] CANNBench range."""
    new_sc: Optional[float] = None
    old_sc: Optional[float] = None
    head = text[:900]
    new_pats = (
        r"20/20(?:\s*(?:PASS|官方|新|NEW|得分|B\s*=))?\s*[=：:\s]+`?(\d{2,3}\.\d{2,4})`?(?!\s*%)",
        r"(?:得分|综合分|score|NEW)\s*[=:：]?\s*`?(\d{2,3}\.\d{2,4})`?(?!\s*%)",
        r"B\s*=\s*`?(\d{2,3}\.\d{2,4})`?(?!\s*%)",
    )
    for pat in new_pats:
        m = re.search(pat, head, re.I)
        if m:
            val = float(m.group(1))
            if 15.0 <= val <= 115.0:
                new_sc = round(val, 2)
                break
    old_pats = (
        r"(?:旧(?:\s*20/20)?|原包\s*20/20|OLD|基线|vs|A\s*=)\s*[=:：\s]*`?(\d{2,3}\.\d{2,4})`?(?!\s*%)",
    )
    for pat in old_pats:
        m = re.search(pat, head, re.I)
        if m:
            val = float(m.group(1))
            if 15.0 <= val <= 115.0 and (new_sc is None or abs(val - new_sc) > 0.01):
                old_sc = round(val, 2)
                break
    return new_sc, old_sc


def build_operator_curves(
    *,
    repo_root: Path,
    assets_dir: Path,
    episodes_by_op: Dict[str, List[Any]],
    crystals_by_op: Dict[str, List[str]],
    live_ops_map: Dict[str, Dict[str, Any]],
    active_op_names: set,
) -> List[Dict[str, Any]]:
    """Build real chronological tuning score curves for all 60 operators (cached 20s)."""
    global _CURVES_CACHE
    now = time.time()
    if now - _CURVES_CACHE[0] < 20.0 and _CURVES_CACHE[1]:
        # Refresh live active flag quickly without re-scanning disk
        cached = _CURVES_CACHE[1]
        for item in cached:
            item["is_active"] = item["op_name"] in active_op_names
        return cached

    assets_ops: Dict[str, Any] = {}
    assets_file = assets_dir / "rsi_60ops_assets.json"
    if assets_file.is_file():
        try:
            assets_ops = json.loads(assets_file.read_text(encoding="utf-8")).get("operators", {})
        except Exception:  # noqa: BLE001
            pass

    all_op_names = sorted(set(assets_ops.keys()) | set(live_ops_map.keys()) | set(episodes_by_op.keys()))
    curves: List[Dict[str, Any]] = []

    for op_name in all_op_names:
        a_info = assets_ops.get(op_name, {})
        l_info = live_ops_map.get(op_name, {})
        op_dir = repo_root / "ops" / op_name
        raw_pts: List[Dict[str, Any]] = []

        # 1. Historical round-numbered RESULT.r*.md files
        if op_dir.is_dir():
            rfiles = []
            for rf in op_dir.glob("RESULT.r*.md"):
                m = re.search(r"r(\d+)", rf.name)
                if m:
                    rfiles.append((int(m.group(1)), rf))
            for rnum, rf in sorted(rfiles)[-10:]:
                txt = rf.read_text(encoding="utf-8", errors="ignore")[:900]
                sc, _ = _extract_score_and_old(txt)
                if sc is not None:
                    v = "DROP" if re.search(r"\bDROP\b", txt[:180]) else "KEEP"
                    raw_pts.append({"label": f"r{rnum}", "score": sc, "verdict": v, "source": "archive", "note": sanitize_text(txt.splitlines()[0])[:70]})

            # 2. STATE.md dated/round historical milestones (reverse to chronological)
            stf = op_dir / "STATE.md"
            if stf.is_file():
                st_txt = stf.read_text(encoding="utf-8", errors="ignore")
                blocks = re.split(r"(?m)^(?:## |> 第 \d+ 轮)", st_txt)
                st_pts: List[Dict[str, Any]] = []
                for blk in blocks[:18]:
                    m_d = re.search(r"(2026-\d{2}-\d{2})|r(\d{2,3})", blk[:180])
                    sc, _ = _extract_score_and_old(blk[:900])
                    if sc is not None and m_d:
                        lbl = m_d.group(1)[5:] if m_d.group(1) else f"r{m_d.group(2)}"
                        v = "DROP" if re.search(r"\bDROP\b", blk[:350]) else "KEEP"
                        st_pts.append({"label": lbl, "score": sc, "verdict": v, "source": "state", "note": sanitize_text(blk.splitlines()[0])[:70]})
                st_pts.reverse()
                raw_pts.extend(st_pts[-6:])

        # 3. AutoTango baseline snapshot (12-13 mined asset)
        mined_std = a_info.get("current_std_score")
        if mined_std and 15.0 <= float(mined_std) <= 115.0:
            raw_pts.append({"label": "12-13基线", "score": round(float(mined_std), 2), "verdict": "KEEP", "source": "asset", "note": "AutoTango 12-13 60算子基线快照"})

        # 4. AutoTango Episodic Ledger records (chronological)
        op_eps = episodes_by_op.get(op_name, [])
        for ep in op_eps:
            if ep.std_score is not None and 15.0 <= float(ep.std_score) <= 115.0:
                ts_lbl = str(ep.timestamp or "")[5:16].replace("T", " ") or "RSI"
                raw_pts.append({
                    "label": ts_lbl,
                    "score": round(float(ep.std_score), 2),
                    "verdict": ep.verdict,
                    "source": "episodic",
                    "note": sanitize_text(ep.note)[:75],
                })

        # 5. Official leaderboard live std anchor
        off_std = l_info.get("ours_std")
        off_hid = l_info.get("ours_hidden")
        if off_std and 15.0 <= float(off_std) <= 115.0:
            raw_pts.append({"label": "官方已出分", "score": round(float(off_std), 2), "verdict": "KEEP", "source": "official", "note": f"CANNBench 官方 Std={float(off_std):.2f} / Hid={float(off_hid or 0):.2f}"})

        # 6. Latest local ops/<Op>/RESULT.md (both old baseline if present + latest score + AB delta)
        resf = op_dir / "RESULT.md"
        last_verdict = "KEEP"
        last_ab_delta = 0.0
        if resf.is_file():
            rtxt = resf.read_text(encoding="utf-8", errors="ignore")[:900]
            sc_new, sc_old = _extract_score_and_old(rtxt)
            v_lat = "DROP" if re.search(r"\bDROP\b", rtxt[:120]) else "KEEP"
            last_verdict = v_lat
            m_ab = re.search(r"AB\s*[ΔDelta_ ]*分?\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)", rtxt[:400])
            if m_ab:
                last_ab_delta = float(m_ab.group(1))
            first_ln = sanitize_text(rtxt.splitlines()[0])[:75] if rtxt.strip() else op_name
            if sc_old is not None and (not raw_pts or abs(raw_pts[-1]["score"] - sc_old) > 0.15):
                raw_pts.append({"label": "旧包对照", "score": sc_old, "verdict": "KEEP", "source": "result_old", "note": "同窗 A/B 旧基线对照分"})
            if sc_new is not None:
                raw_pts.append({"label": "最新实测", "score": sc_new, "verdict": v_lat, "source": "result", "note": first_ln})

        # Clean consecutive duplicates (same score within 0.05 & same verdict) and cap to 18 points
        cleaned: List[Dict[str, Any]] = []
        for pt in raw_pts:
            if cleaned and abs(cleaned[-1]["score"] - pt["score"]) <= 0.05 and cleaned[-1]["verdict"] == pt["verdict"]:
                cleaned[-1] = pt  # keep fresher label/note
            else:
                cleaned.append(pt)
        if len(cleaned) > 18:
            cleaned = [cleaned[0]] + cleaned[-17:]

        # Keep scores for stats (prefer KEEP points for best_score)
        keep_scores = [p["score"] for p in cleaned if p["verdict"] == "KEEP"]
        all_scores = [p["score"] for p in cleaned]
        start_score = all_scores[0] if all_scores else round(float(off_std or mined_std or 0.0), 2)
        best_score = max(keep_scores) if keep_scores else (max(all_scores) if all_scores else start_score)
        latest_score = all_scores[-1] if all_scores else best_score
        top1_std = round(float(l_info.get("top1_std") or a_info.get("top1_std_score") or 0.0), 2)
        top1_hid = round(float(l_info.get("top1_hidden") or a_info.get("top1_hid_score") or 0.0), 2)
        net_gain = round(best_score - start_score, 2) if all_scores else 0.0
        std_gap = round(top1_std - best_score, 2) if top1_std > 0 else None
        hid_gap = round(top1_hid - float(off_hid), 2) if (top1_hid > 0 and off_hid) else None
        beats1 = bool(top1_std > 0 and best_score >= top1_std)
        recent_drops = sum(1 for e in op_eps[-4:] if e.verdict != "KEEP")
        triage = classify_curve_regime(
            std_gap_to_top1=std_gap,
            hid_gap_to_top1=hid_gap,
            beats_top1=beats1,
            last_verdict=last_verdict,
            last_ab_delta=last_ab_delta,
            net_gain=net_gain,
            recent_drops=recent_drops,
        )

        curves.append({
            "op_name": op_name,
            "archetype": str(a_info.get("archetype") or infer_operator_archetype(op_name)),
            "is_active": op_name in active_op_names,
            "start_score": round(start_score, 2),
            "best_score": round(best_score, 2),
            "latest_score": round(latest_score, 2),
            "net_gain": net_gain,
            "last_ab_delta": round(last_ab_delta, 2),
            "official_std": round(float(off_std), 2) if off_std else None,
            "official_hidden": round(float(off_hid), 2) if off_hid else None,
            "top1_std": top1_std if top1_std > 0 else None,
            "top1_hidden": top1_hid if top1_hid > 0 else None,
            "std_gap_to_top1": std_gap,
            "hid_gap_to_top1": hid_gap,
            "beats_top1": beats1,
            "regime": triage["regime"],
            "regime_label": triage["label"],
            "regime_action": triage["action"],
            "episode_count": len(op_eps),
            "crystal_count": len(crystals_by_op.get(op_name, [])),
            "keep_count": sum(1 for p in cleaned if p["verdict"] == "KEEP"),
            "drop_count": sum(1 for p in cleaned if p["verdict"] != "KEEP"),
            "points": cleaned,
        })

    # Sort default order: active ops first, then highest net_gain, then alphabetical
    curves.sort(key=lambda x: (0 if x["is_active"] else 1, -x["net_gain"], -len(x["points"]), x["op_name"]))
    _CURVES_CACHE = (now, curves)
    return curves


def build_studio_dashboard_payload(
    *,
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = ASSETS_DIR,
    allowed_root: Path = AUTOTANGO_ROOT,
    live_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the complete AutoTango v3.0 Studio payload (tuning state + KB + per-worker telemetry)."""
    kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=assets_dir)
    lessons = LessonsLedger(ledger_path=assets_dir / "lessons_learned.json", allowed_root=allowed_root)
    frictions = FrictionLedger(ledger_path=assets_dir / "friction_ledger.json", allowed_root=allowed_root)
    ltm = LongTermMemory(ltm_path=assets_dir / "long_term_memory.json", allowed_root=allowed_root)
    episodes = EpisodicLedger(ledger_path=assets_dir / "episodic_ledger.jsonl", allowed_root=allowed_root).load_all()
    bank = GeneBank.load_or_seed(assets_dir / "gene_bank.json")
    hw = get_hardware_spec("950DT")

    # Index episodes & crystallized atoms by operator
    episodes_by_op: Dict[str, List[Any]] = {}
    for ep in episodes:
        episodes_by_op.setdefault(ep.op_name, []).append(ep)

    crystals_by_op: Dict[str, List[str]] = {}
    maturity_hist: Dict[str, int] = {lvl: 0 for lvl in MATURITY_LEVELS}
    rsi_crystals: List[Dict[str, Any]] = []
    for atom in kir_kb.all_atoms():
        src_fam = str(atom.provenance.get("source_family", ""))
        lvl = evaluate_atom_maturity(
            trials=atom.posterior.trials,
            wins=atom.posterior.wins,
            distinct_ops=max(1, len(atom.posterior.evidence_ops)),
            verified_npu=True,
            source_family=src_fam,
        )
        maturity_hist[lvl] = maturity_hist.get(lvl, 0) + 1
        if atom.atom_id.startswith("KIR-RSI-"):
            for target_op in atom.provenance.get("target_ops", []):
                crystals_by_op.setdefault(str(target_op), []).append(atom.atom_id)
            rsi_crystals.append(
                {
                    "atom_id": atom.atom_id,
                    "title": sanitize_text(atom.title)[:78],
                    "ops": list(atom.provenance.get("target_ops", []))[:2],
                    "transforms": list(atom.canonical_transforms)[:3],
                    "win_rate": round(atom.posterior.win_rate * 100.0, 1),
                    "trials": atom.posterior.trials,
                    "maturity": lvl,
                }
            )

    # Top-6 Bayesian UCB Genes
    selector = CausalBayesianGeneSelector(bank)
    ranked_genes = selector.rank_genes(
        hw=hw,
        active_bottlenecks=list(BOTTLENECK_TYPES),
        archetype="any",
        mode="ucb",
    )
    top_genes = [
        {
            "gene_id": g.gene_id,
            "ucb": round(ucb, 3),
            "win_rate_pct": round(g.posterior_win_rate * 100.0, 1),
            "wins": g.wins,
            "trials": g.trials,
            "mean_gain_pct": round(g.mean_gain_pct, 1),
            "ops_hit": len(g.mined_op_hits),
        }
        for ucb, g in ranked_genes[:6]
    ]

    # Recent episodic closed-loop events (newest first)
    recent_episodes = [
        {
            "episode_id": ep.episode_id,
            "op_name": ep.op_name,
            "backend": ep.backend,
            "verdict": ep.verdict,
            "delta_pct": round(float(ep.delta_pct), 1),
            "std_score": ep.std_score,
            "timestamp": ep.timestamp,
            "note": sanitize_text(ep.note)[:95],
        }
        for ep in reversed(episodes[-14:])
    ]

    # Live workers + per-worker AutoTango telemetry
    asc = (live_state or {}).get("ascend") or {}
    raw_workers = asc.get("workers") or []
    active_workers: List[Dict[str, Any]] = []
    for w in raw_workers:
        if not w.get("is_active") and w.get("state") not in ("ACTIVE", "WORKING_NO_ZIP_YET", "DRAINING_FINAL"):
            continue
        wid = str(w.get("worker_id", ""))
        op_name = str(w.get("operator", "") or "")
        is_spec = wid.startswith("codex-pro") or "GPT" in str(w.get("tl_mode", ""))
        at_probe = _probe_worker_autotango_usage(
            repo_root=repo_root,
            worker_id=wid,
            op_name=op_name,
            is_specialist=is_spec,
            episodes_by_op=episodes_by_op,
            crystals_by_op=crystals_by_op,
            lessons_ledger=lessons,
        )
        active_workers.append(
            {
                "worker_id": wid,
                "role": "specialist" if is_spec else "fast_fleet",
                "model_label": "GPT-6.3 Astra 专家" if is_spec else "Gemini 4 Neon 快车",
                "state": str(w.get("state", "ACTIVE")),
                "host_card": sanitize_text(str(w.get("host_card", w.get("card", "-")))),
                "card_short": str(w.get("card", "-")),
                "operator": op_name,
                "act_age_sec": w.get("act_age_sec"),
                "lane": (
                    "P0 Hidden 修复" if (is_spec and at_probe["has_hidden_brief"])
                    else "P0 专家攻坚" if is_spec
                    else "Standard RSI"
                ),
                "autotango": at_probe,
            }
        )

    # Sort specialist first, then worker-01, worker-03, worker-14
    active_workers.sort(key=lambda x: (0 if x["role"] == "specialist" else 1, x["worker_id"]))

    # Aggregate AutoTango engagement KPI across live workers
    total_w = len(active_workers)
    kir_active_cnt = sum(1 for w in active_workers if w["autotango"]["kir_retrieval"]["used"])
    pre_active_cnt = sum(1 for w in active_workers if w["autotango"]["preboard_verify"]["used"])
    fb_active_cnt = sum(1 for w in active_workers if w["autotango"]["feedback_loop"]["used"])

    # Astra P0 escalation queue
    p0_queue: List[Dict[str, Any]] = []
    esc_file = repo_root / "agents" / "state" / "astra_escalations.json"
    if esc_file.is_file():
        try:
            for item in json.loads(esc_file.read_text(encoding="utf-8")):
                if item.get("status") in ("pending", "running"):
                    p0_queue.append(
                        {
                            "op": str(item.get("op", "")),
                            "status": str(item.get("status", "pending")),
                            "priority": str(item.get("priority", "P0")),
                            "reason": sanitize_text(str(item.get("reason", "")))[:90],
                        }
                    )
        except Exception:  # noqa: BLE001
            pass

    # Accounts summary (5 accounts)
    accounts = [
        {
            "account": a.get("account"),
            "active_count": a.get("active_count", 0),
            "slot_cap": a.get("slot_cap", 5),
            "jobs": [
                {
                    "job_id": j.get("job_id"),
                    "status": j.get("status"),
                    "type": j.get("type", "standard"),
                    "tag": sanitize_text(str(j.get("tag", "")))[:40],
                }
                for j in (a.get("active_jobs") or [])[:5]
            ],
        }
        for a in (asc.get("accounts") or [])
    ]

    # Quotas (Ultra Neon + Astra Specialist)
    raw_q = (live_state or {}).get("quotas") or {}
    hub_q = raw_q.get("hub") or {}
    astra_q = _probe_astra_quota()

    prov_counts = kir_kb.counts_by_provenance()
    prov_sorted = [
        {"family": k, "count": v}
        for k, v in sorted(prov_counts.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Build 60-op curves first so every active worker card gets live curve & incumbent anchor!
    inv = _compute_local_std_inventory(repo_root)
    live_ops_map = {
        str(o.get("operator", "")): o
        for o in (asc.get("operators") or [])
        if isinstance(o, dict) and o.get("operator")
    }
    sup_state: Dict[str, Any] = {}
    sup_file = repo_root / "agents" / "state" / "worker_supervision.json"
    if sup_file.is_file():
        try:
            sup_state = json.loads(sup_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass

    active_op_names = {w["operator"] for w in active_workers if w.get("operator")}
    operator_curves = build_operator_curves(
        repo_root=repo_root,
        assets_dir=assets_dir,
        episodes_by_op=episodes_by_op,
        crystals_by_op=crystals_by_op,
        live_ops_map=live_ops_map,
        active_op_names=active_op_names,
    )
    curves_by_op = {c["op_name"]: c for c in operator_curves}
    for w in active_workers:
        w["live_progress"] = _extract_worker_live_progress(
            repo_root=repo_root,
            worker_id=w["worker_id"],
            op_name=w["operator"],
            op_curve=curves_by_op.get(w["operator"]),
            sup_state=sup_state,
            at_probe=w["autotango"],
        )

    return {
        "brand": "AutoTango v3.0 Studio",
        "version": __version__,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gitcode_head": _probe_gitcode_head(repo_root),
        "leaderboard": asc.get("leaderboard") or {
            "team": "AutoTriton",
            "rank": "-",
            "score": 0.0,
            "standard_score": 0.0,
            "hidden_score": 0.0,
            "target_score": 7000.0,
            "top1_score": 0.0,
            "gap_to_target": 0.0,
            "progress_pct": 0.0,
        },
        "quotas": {
            "ultra_neon": {
                "five_hour_remaining_pct": hub_q.get("remaining_pct"),
                "weekly_remaining_pct": hub_q.get("weekly_remaining_pct"),
                "label": "Ultra Gemini 4 Neon (3× 快车)",
            },
            "astra_specialist": astra_q,
        },
        "daemons": _probe_daemons(),
        "swarm": {
            "topology": "3× Ultra Neon + 1× Astra Specialist",
            "sop_lanes": list(SOP_LANES.keys()),
            "active_workers": active_workers,
            "engagement": {
                "active_total": total_w,
                "kir_injected": kir_active_cnt,
                "precheck_verified": pre_active_cnt,
                "feedback_connected": fb_active_cnt,
            },
            "p0_queue": p0_queue[:8],
            "accounts": accounts,
            "total_queued_jobs": asc.get("total_queued_jobs", sum(a["active_count"] for a in accounts)),
        },
        "autotango_kb": {
            "kir_total": len(kir_kb),
            "kir_rsi_crystals": len(rsi_crystals),
            "provenance_breakdown": prov_sorted,
            "maturity_histogram": maturity_hist,
            "top_ucb_genes": top_genes,
            "lessons_total": len(lessons.lessons),
            "lessons": [
                {
                    "id": l.lesson_id,
                    "title": l.title,
                    "status": l.status,
                    "archetypes": l.archetypes,
                    "guard": l.executable_guard,
                    "pitfall": l.pitfall,
                }
                for l in lessons.lessons
            ],
            "friction_counts": frictions.summary_counts(),
            "frictions": [r.to_dict() for r in frictions.records.values()],
            "memory": {
                "episodes_total": len(episodes),
                "ltm_trajectories": len(ltm.trajectories),
                "ltm_antipatterns": len(ltm.antipatterns),
            },
            "latest_crystals": list(reversed(rsi_crystals[-10:])),
            "recent_episodes": recent_episodes,
        },
        "recent_keeps": inv["recent_keeps"],
        "operator_curves": operator_curves,
    }
