"""AscendInfraBench 24-task offline shadow suite and V1/V2 evidence-isolated runner.

Strictly separates:
  - V1 Virtual Shadow Track: local FSIR + GPU/Ascend HGR + EvoTrain + structural patch
    predictions. Never promoted to V2 or reported as official hardware leaderboard scores.
  - V2 Hardware Verified Track: populated exclusively from independent paired NPU receipts
    verified through TrainingSession.import_receipt and content-addressed hardware ledgers.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from autotango import ASSETS_DIR, sanitize_text
from .benchmark import Score, source_audit
from .contracts import (
    Episode,
    FSIR,
    Patch,
    Query,
    Receipt,
    Retrieval,
    canonical,
    digest,
    encode,
    identifier,
    loads,
)
from .evidence import registered
from .exports import export
from .ports import Budget
from .session import TrainingSession, _fastest, _retriever, adapter
from .shadow_workloads import CASES, TrainingCase
from .storage import TrainingStore, safe_payload

BENCHMARK_SCHEMA = "autotango.ascendinfrabench.v1"
REPORT_SCHEMA = "autotango.ascendinfrabench.report.v1"
STATE_SCHEMA = "autotango.ascendinfrabench.state.v1"

SEED_PATH: Path = ASSETS_DIR / "training" / "seeds" / "ascendinfrabench_24.json"
STAGES: Tuple[str, ...] = ("training", "rl", "serving")
SCOPES: Tuple[str, ...] = ("Fixed", "Joint", "Adapt", "OpenBuild")
TRAINING_TASKS: Tuple[str, ...] = ("T01", "T02", "T03", "T04", "T05", "T06")
RL_TASKS: Tuple[str, ...] = ("R01", "R02", "R03", "R04", "R05")
SERVING_TASKS: Tuple[str, ...] = tuple(f"S{idx:02d}" for idx in range(1, 14))
ALL_TASKS: Tuple[str, ...] = TRAINING_TASKS + RL_TASKS + SERVING_TASKS



def _valid_positive_ratio(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("speedup ratio must be a finite positive number")
    ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("speedup ratio must be finite and > 0")
    return ratio


def conditional_geomean(ratios: Sequence[float]) -> Optional[float]:
    """Compute official conditional geometric mean over admitted task ratios."""
    if not ratios:
        return None
    checked = [_valid_positive_ratio(r) for r in ratios]
    return math.exp(sum(math.log(r) for r in checked) / len(checked))


def load_bench_seed(seed_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the sanitized offline 24-task AscendInfraBench specification."""
    path = Path(seed_path) if seed_path is not None else SEED_PATH
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"AscendInfraBench seed not found: {path.name}")
    text = path.read_text(encoding="utf-8")
    if sanitize_text(text) != text:
        raise ValueError("unsanitized AscendInfraBench seed content")
    raw = loads(text)
    safe_payload(raw)
    if not isinstance(raw, dict) or raw.get("schema") != BENCHMARK_SCHEMA:
        raise ValueError("invalid AscendInfraBench seed schema")
    catalog = raw.get("task_catalog")
    configs = raw.get("configurations")
    if not isinstance(catalog, list) or len(catalog) != 24:
        raise ValueError("AscendInfraBench seed must contain 24 tasks")
    codes = [item.get("code") for item in catalog if isinstance(item, dict)]
    if set(codes) != set(ALL_TASKS) or len(codes) != 24:
        raise ValueError("AscendInfraBench task codes must cover T01..T06, R01..R05, S01..S13")
    if not isinstance(configs, list) or len(configs) != 9:
        raise ValueError("AscendInfraBench seed must contain 9 official baseline configurations")
    for row in configs:
        if set(row.get("task_results", {})) != set(ALL_TASKS):
            raise ValueError("incomplete official baseline")
        metrics = score_official_leaderboard(row["task_results"], catalog)
        for key in ("valid", "coverage_1.1", "coverage_2", "conditional_geomean", "stage_gm", "scope_gm"):
            actual, expected = metrics[key], row[key]
            if actual != expected and (actual is None or expected is None
                                       or not math.isclose(actual, expected, rel_tol=1e-14)):
                raise ValueError("inconsistent official baseline")
    return raw


def score_official_leaderboard(
    task_results: Mapping[str, Mapping[str, Any]],
    task_catalog: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Reproduce official AscendInfraBench leaderboard metrics across all 24 tasks."""
    if not isinstance(task_results, Mapping):
        raise ValueError("task_results must be a mapping")
    catalog = list(task_catalog) if task_catalog is not None else load_bench_seed()["task_catalog"]
    by_code: Dict[str, Mapping[str, Any]] = {}
    ordered_codes: List[str] = []
    for item in catalog:
        code = str(item["code"])
        by_code[code] = item
        ordered_codes.append(code)

    unknown = set(task_results.keys()) - set(by_code.keys())
    if unknown:
        raise ValueError(f"unknown AscendInfraBench task codes: {sorted(unknown)}")

    admitted: Dict[str, float] = {}
    for code in ordered_codes:
        entry = task_results.get(code)
        if entry is None:
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"invalid task result entry for {code}")
        status = entry.get("status")
        ratio = entry.get("ratio")
        if status == "admitted":
            if ratio is None:
                raise ValueError(f"admitted task {code} missing ratio")
            admitted[code] = _valid_positive_ratio(ratio)
        elif ratio is not None:
            _valid_positive_ratio(ratio)

    stages_out: Dict[str, Dict[str, Any]] = {}
    stage_gms: List[Optional[float]] = []
    for stage in STAGES:
        st_codes = [c for c in ordered_codes if (by_code[c].get("stage") or by_code[c].get("domain")) == stage]
        st_vals = [admitted[c] for c in st_codes if c in admitted]
        sgm = conditional_geomean(st_vals)
        stages_out[stage] = {
            "valid": len(st_vals),
            "total": len(st_codes),
            "conditional_geomean": sgm,
        }
        stage_gms.append(sgm)
    stage_gm = (
        conditional_geomean([g for g in stage_gms if g is not None])
        if all(g is not None for g in stage_gms)
        else None
    )

    scopes_out: Dict[str, Dict[str, Any]] = {}
    scope_gms: List[Optional[float]] = []
    for scope in SCOPES:
        sc_codes = [c for c in ordered_codes if by_code[c].get("scope") == scope]
        sc_vals = [admitted[c] for c in sc_codes if c in admitted]
        scgm = conditional_geomean(sc_vals)
        scopes_out[scope] = {
            "valid": len(sc_vals),
            "total": len(sc_codes),
            "conditional_geomean": scgm,
        }
        scope_gms.append(scgm)
    scope_gm = (
        conditional_geomean([g for g in scope_gms if g is not None])
        if all(g is not None for g in scope_gms)
        else None
    )

    admitted_vals = list(admitted.values())
    return {
        "valid": len(admitted_vals),
        "total": len(ordered_codes),
        "unchanged_baselines": sum(1 for r in admitted_vals if r == 1.0),
        "coverage_1.1": sum(1 for r in admitted_vals if r >= 1.1),
        "coverage_2": sum(1 for r in admitted_vals if r >= 2.0),
        "adaptation_delivery": sum(1 for c in admitted if by_code[c].get("scope") == "Adapt"),
        "open_build_delivery": sum(1 for c in admitted if by_code[c].get("scope") == "OpenBuild"),
        "conditional_geomean": conditional_geomean(admitted_vals),
        "infrastructure_stage": stages_out,
        "stage_gm": stage_gm,
        "stage_overall": stage_gm,
        "engineering_scope": scopes_out,
        "scope_gm": scope_gm,
        "scope_overall": scope_gm,
    }


def _is_gpu_hit(hit: Any) -> bool:
    return hit.atom_id.startswith("ATOM-GPU2ASCEND-")


def _cases_by_task() -> Dict[str, Tuple[TrainingCase, ...]]:
    grouped: Dict[str, List[TrainingCase]] = {code: [] for code in TRAINING_TASKS}
    for case in CASES:
        if case.code in grouped:
            grouped[case.code].append(case)
    return {code: tuple(items) for code, items in grouped.items()}


class AscendInfraBenchRunner:
    """Official-aligned 24-task AscendInfraBench runner with strict V1/V2 track isolation."""

    def __init__(
        self,
        store: TrainingStore,
        *,
        seed_path: Optional[Path] = None,
        budget: Optional[Budget] = None,
        enable_v15: bool = False,
    ) -> None:
        if not isinstance(store, TrainingStore):
            raise TypeError("store must be a TrainingStore instance")
        self.store = store
        self.enable_v15 = enable_v15
        self._seed_data = load_bench_seed(seed_path)
        self._catalog: List[Dict[str, Any]] = list(self._seed_data["task_catalog"])
        self._catalog_by_code: Dict[str, Dict[str, Any]] = {
            str(item["code"]): item for item in self._catalog
        }
        self._baselines: List[Dict[str, Any]] = list(self._seed_data["configurations"])
        self._top1: Dict[str, Any] = dict(self._seed_data["official_top1"])
        self.budget = budget or Budget(2, 4, 3)

    def _execute_case(self, case: TrainingCase, seed: int, sl_mod: Any) -> Dict[str, Any]:
        candidate, ctx = case.prepare(seed)
        session = TrainingSession(self.store, enable_v15=self.enable_v15)
        # A re-export must never use posterior knowledge learned from the very
        # experiment it describes. Keep the task query on the input index.
        session.services.hgr = _retriever(self.store, ctx.context_id, include_history=False)
        baseline_trial_id = f"{ctx.run_id}-t00001"
        task_query = Query(
            framework=candidate.fsir.framework,
            profile=ctx.profile.id,
            layer=None,
            terms=(case.code, candidate.fsir.workload.model),
            signals=("ascend_infra_bench", case.name),
            dead_ends=(),
            top_k=8,
        )
        task_retrieval = session.services.retrieve(task_query, replace(ctx, trial_id=baseline_trial_id))

        manifest = session.run(candidate, ctx, self.budget)
        self.store.verify(manifest)

        episodes = [self.store.get(key, Episode) for key in manifest.episodes.values()]
        control = next(
            (
                ep
                for ep in episodes
                if ep.baseline_id is None
                and ep.result.level == "V1"
                and ep.result.verdict == "pass"
                and ep.result.metrics is not None
            ),
            None,
        )
        if control is None or control.result.fsir_id != candidate.genome.fsir_id:
            raise ValueError(f"missing or mismatched V1 baseline episode for {case.code}.{case.name}")

        best = (self.store.get(manifest.episodes[manifest.selected_trial], Episode)
                if self.enable_v15 else _fastest(episodes))
        if (
            best.trial_id != manifest.selected_trial
            or best.result.level != "V1"
            or best.result.verdict != "pass"
            or best.result.metrics is None
            or best.result.receipt_id is not None
        ):
            raise ValueError(f"inconsistent fastest V1 candidate for {case.code}.{case.name}")

        f0 = self.store.get(control.result.fsir_id, FSIR)
        f_best = self.store.get(best.result.fsir_id, FSIR)
        best_ctx = replace(ctx, trial_id=best.trial_id)
        patches = [self.store.get(k, Patch) for k in manifest.patches.get(best.trial_id, ())]
        p_best = next(
            (p for p in patches if p.framework == f_best.framework and p.status == "ready"),
            None,
        )
        if p_best is None or not source_audit(
            f0, f_best, p_best, adapter(f_best.framework).readback(p_best, best_ctx)
        ):
            raise ValueError(f"source_audit failed for {case.code}.{case.name}")

        bundle = export(self.store, manifest, f_best.framework)
        baseline_bundle = export(self.store, manifest, f_best.framework, arm="baseline")

        struct_digest = bundle["files"]["structural_patch.json"]

        trial_retrieval = self.store.get(manifest.retrievals[best.trial_id], Retrieval)
        merged_hits: List[Any] = []
        seen_atoms = set()
        for hit in (*task_retrieval.hits, *trial_retrieval.hits):
            if hit.atom_id not in seen_atoms:
                seen_atoms.add(hit.atom_id)
                merged_hits.append(hit)

        atom_ids = [h.atom_id for h in merged_hits]
        gpu_atom_ids = [h.atom_id for h in merged_hits if _is_gpu_hit(h)]
        source_repos = sorted({src.repo for h in merged_hits for src in h.sources})
        lesson_ids = list(
            dict.fromkeys([*best.lesson_ids, *(lid for h in merged_hits for lid in h.lesson_ids)])
        )
        transforms = list(sl_mod.active_transforms(f_best))
        outputs = f"exports/{ctx.run_id}/{f_best.framework}"

        row = {
            "task_id": case.code,
            "case": case.name,
            "run_id": ctx.run_id,
            "context_id": manifest.context_id,
            "snapshot_id": digest(manifest),
            "level": "V1",
            "track": "virtual_shadow",
            "verified_npu": False,
            "official_leaderboard_eligible": False,
            "source_audit": True,
            "framework": f_best.framework,
            "arch": ctx.profile.arch,
            "npus": case.npus,
            "model": f_best.workload.model,
            "seq": case.seq,
            "gbs": case.gbs,
            "segments": case.segments,
            "updates": case.updates,
            "tp": f_best.parallel.tp,
            "pp": f_best.parallel.pp,
            "dp": f_best.parallel.dp_replicate * f_best.parallel.dp_shard,
            "baseline": encode(control.result.metrics),
            "best": encode(best.result.metrics),
            "baseline_trial": control.trial_id,
            "selected_trial": best.trial_id,
            "baseline_fsir_id": control.result.fsir_id,
            "fsir_id": bundle["fsir_id"],
            "patch_id": bundle["patch_id"],
            "baseline_patch_id": baseline_bundle["patch_id"],
            "speedup": control.result.metrics.step_ns / best.result.metrics.step_ns,
            "transforms": transforms,
            "atoms": atom_ids,
            "gpu_atoms": gpu_atom_ids,
            "source_repos": source_repos,
            "lessons": lesson_ids,
            "trials": len(episodes),
            "rejects": sum(1 for ep in episodes if ep.result.verdict != "pass"),
            "export": outputs,
            "baseline_export": outputs + "/baseline",
            "patch": outputs + "/structural_patch.json",
            "recipe_patch": outputs + "/patch.json",
            "structural_patch_digest": struct_digest,
        }
        if self.enable_v15:
            from .virtual_runtime.integration import read_profile
            row["v15_virtual_runtime"] = read_profile(self.store, digest(manifest), best.trial_id, best.result.fsir_id)
            if not row["v15_virtual_runtime"] or not row["v15_virtual_runtime"]["tiny_passed"]:
                raise ValueError("missing verified V1.5 observation")
        safe_payload(row)
        return row

    def run(self, stage: str = "training", seed: int = 42) -> Dict[str, Any]:
        """Execute end-to-end V1 FSIR + HGR + EvoTrain + structural patch export for T01..T06."""
        if stage != "training":
            raise ValueError(f"unsupported Phase 1 execution stage: {stage}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.store.stale:
            raise ValueError("recover damaged generation before running benchmark")

        from . import structural_lowering as sl_mod
        case_rows = [self._execute_case(case, seed, sl_mod) for case in CASES]
        state = {
            "schema": STATE_SCHEMA,
            "stage": stage,
            "seed": seed,
            "cases": case_rows,
        }
        state_key = self.store.put(state)
        self.store.write(("virtual", "ascend_infra_bench", f"seed-{seed}.json"), canonical(state_key))
        self.store.write(("virtual", "ascend_infra_bench", "latest.json"), canonical(state_key))
        return self.summary()

    def import_real_bench_receipt(self, receipt: Union[Receipt, str]) -> Dict[str, Any]:
        """Import a paired NPU hardware receipt into V2 Hardware Verified Track and compare vs #1.

        Bare numbers, raw score dictionaries, V1 results or unpaired receipts are strictly rejected.
        """
        if isinstance(receipt, (bool, int, float, dict, list, tuple)) or receipt is None:
            raise ValueError("bare scores and raw payloads are forbidden; pass a registered Receipt or receipt_id")

        if isinstance(receipt, str):
            rec_id = identifier(receipt)
            actual, evidence = registered(self.store, rec_id)
        elif isinstance(receipt, Receipt):
            rec_id = identifier(receipt.receipt_id)
            actual, evidence = registered(self.store, rec_id)
            if actual != receipt:
                raise ValueError("receipt does not match read-only registry record")
        else:
            raise ValueError("expected Receipt instance or registered receipt_id string")

        if (
            actual.level != "V2"
            or not actual.baseline_id
            or not actual.independent
            or evidence.get("task_id") not in TRAINING_TASKS
        ):
            raise ValueError("AscendInfraBench V2 track requires an independent paired V2 training receipt")

        state = self._load_latest_v1_state()
        if not state or not any(
            (c["task_id"], c["case"], c["run_id"], c["selected_trial"], c["context_id"],
             c["fsir_id"], c["patch_id"], c["structural_patch_digest"]) ==
            (evidence["task_id"], evidence.get("case"), evidence.get("run_id"), evidence.get("trial_id"),
             actual.context_id, actual.fsir_id, actual.effective_patch_id, evidence.get("structural_patch_digest"))
            for c in state["cases"]
        ):
            raise ValueError("receipt does not match active shadow run and exported patch")
        result = TrainingSession(self.store).import_receipt(actual)
        report = self.summary()
        hw_track = report["hardware_verified_track"]
        outcome = {
            "receipt_id": actual.receipt_id,
            "baseline_id": actual.baseline_id,
            "task_id": str(evidence["task_id"]),
            "case": str(evidence["case"]),
            "run_id": str(evidence["run_id"]),
            "context_id": actual.context_id,
            "level": result.level,
            "backend": result.backend,
            "verdict": result.verdict,
            "verified_npu": result.verdict == "pass" and result.backend == "npu",
            "hardware_verified_track": hw_track,
            "comparison_vs_official_top1": hw_track["comparison_vs_official_top1"],
        }
        return safe_payload(outcome)  # type: ignore[return-value]

    def _load_latest_v1_state(self) -> Optional[Dict[str, Any]]:
        ptr = self.store.path("virtual", "ascend_infra_bench", "latest.json")
        if not ptr.exists():
            return None
        key = loads(ptr.read_bytes())
        if not isinstance(key, str):
            raise ValueError("corrupt shadow benchmark pointer")
        raw = self.store.get(key, dict)
        if raw.get("schema") != STATE_SCHEMA:
            raise ValueError("invalid shadow benchmark state schema")
        return raw

    def _collect_v2_ledger_cases(self, candidate_contexts: Sequence[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Read and cryptographically verify paired V2 hardware ledger records from TrainingStore."""
        valid_buckets = {f"{c.code}.{c.name}": (c.code, c.name) for c in CASES}
        context_ids: List[str] = list(dict.fromkeys(candidate_contexts))
        # Never mix prior seeds, unrelated V3 runs or other workloads.
        verified_cases: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for ctx_id in context_ids:
            ledger_path = self.store.path("hardware", identifier(ctx_id), "ledger")
            if not ledger_path.exists():
                continue
            entries = loads(ledger_path.read_bytes())
            if not isinstance(entries, list):
                raise ValueError("corrupt hardware ledger")
            for item in entries:
                if not isinstance(item, dict):
                    raise ValueError("invalid hardware ledger entry")
                rec_keys = item.get("receipts")
                ep_keys = item.get("episodes")
                score_key = item.get("score")
                if (
                    not isinstance(rec_keys, list)
                    or len(rec_keys) != 2
                    or not isinstance(ep_keys, list)
                    or len(ep_keys) != 2
                    or not isinstance(score_key, str)
                ):
                    raise ValueError("incomplete paired ledger record")
                base_rec = self.store.get(rec_keys[0], Receipt)
                cand_rec = self.store.get(rec_keys[1], Receipt)
                ep_base = self.store.get(ep_keys[0], Episode)
                ep_cand = self.store.get(ep_keys[1], Episode)
                score = self.store.get(score_key, Score)

                if (
                    base_rec.baseline_id is not None
                    or cand_rec.baseline_id != base_rec.receipt_id
                    or base_rec.receipt_id == cand_rec.receipt_id
                    or not base_rec.independent
                    or not cand_rec.independent
                    or cand_rec.level != "V2"
                    or base_rec.level != "V2"
                    or base_rec.context_id != ctx_id
                    or cand_rec.context_id != ctx_id
                    or ep_base.result.receipt_id != base_rec.receipt_id
                    or ep_cand.result.receipt_id != cand_rec.receipt_id
                    or ep_cand.result.backend != "npu"
                    or ep_cand.result.level != "V2"
                    or score.track != "npu"
                ):
                    raise ValueError("untrusted or mismatched hardware ledger evidence")

                if score.task_id not in valid_buckets:
                    continue
                code, case_name = valid_buckets[score.task_id]
                passed = (
                    score.verdict == "pass"
                    and ep_cand.result.verdict == "pass"
                    and cand_rec.numeric_ok
                    and all(v is True for v in score.gates.values())
                    and score.speedup is not None
                )
                ratio = _valid_positive_ratio(score.speedup) if passed else None
                row = {
                    "task_id": code,
                    "case": case_name,
                    "context_id": ctx_id,
                    "level": "V2",
                    "track": "hardware_verified",
                    "backend": "npu",
                    "verdict": "pass" if passed else "reject",
                    "verified_npu": passed,
                    "baseline_receipt_id": base_rec.receipt_id,
                    "receipt_id": cand_rec.receipt_id,
                    "fsir_id": cand_rec.fsir_id,
                    "patch_id": cand_rec.effective_patch_id,
                    "gates": {k: score.gates[k] for k in sorted(score.gates)},
                    "speedup": ratio,
                }
                prev = verified_cases.get((code, case_name))
                # Passing paired observation supersedes an earlier rejected attempt; never vice versa.
                if prev is None or passed or not prev["verified_npu"]:
                    verified_cases[(code, case_name)] = row
        return verified_cases

    def _build_v1_track(self, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        task_results: Dict[str, Dict[str, Any]] = {
            code: {"status": "not_run", "ratio": None} for code in ALL_TASKS
        }
        cases: List[Dict[str, Any]] = list(state["cases"]) if state is not None else []
        by_case = {(str(c["task_id"]), str(c["case"])): c for c in cases}
        grouped_defs = _cases_by_task()
        training_tasks: Dict[str, Dict[str, Any]] = {}

        for code in TRAINING_TASKS:
            req_cases = grouped_defs[code]
            found = [by_case[(c.code, c.name)] for c in req_cases if (c.code, c.name) in by_case]
            spec = self._catalog_by_code[code]
            if len(found) == len(req_cases) and found:
                ratio = conditional_geomean([float(item["speedup"]) for item in found])
                task_results[code] = {"status": "admitted", "ratio": ratio}
                training_tasks[code] = {
                    "task_id": code,
                    "title": spec["title"],
                    "scope": spec["scope"],
                    "framework": spec["framework"],
                    "model": spec["model"],
                    "npus": spec["npus"],
                    "level": "V1",
                    "verified_npu": False,
                    "official_leaderboard_eligible": False,
                    "status": "admitted",
                    "virtual_speedup": ratio,
                    "official_top1_ratio": self._baselines[0]["task_results"][code]["ratio"],
                    "cases": [item["case"] for item in found],
                    "transforms": sorted({t for item in found for t in item["transforms"]}),
                    "atoms": list(dict.fromkeys(a for item in found for a in item["atoms"])),
                    "gpu_atoms": list(dict.fromkeys(a for item in found for a in item["gpu_atoms"])),
                    "exports": [item["export"] for item in found],
                    "patches": [item["patch"] for item in found],
                }
            else:
                training_tasks[code] = {
                    "task_id": code,
                    "title": spec["title"],
                    "scope": spec["scope"],
                    "framework": spec["framework"],
                    "model": spec["model"],
                    "npus": spec["npus"],
                    "level": "V1",
                    "verified_npu": False,
                    "official_leaderboard_eligible": False,
                    "status": "not_run",
                    "virtual_speedup": None,
                    "cases": [],
                    "transforms": [],
                    "atoms": [],
                    "gpu_atoms": [],
                    "exports": [],
                    "patches": [],
                }

        scores = score_official_leaderboard(task_results, self._catalog)
        return {
            "track": "virtual_shadow",
            "metric": "simulated_step_time_ratio",
            "baseline": "eager BF16, materialized attention, proxy workloads",
            "limitations": ["no startup or E2E measurement", "no checkpoint or numeric verification",
                            "T05 hybrid layer proxy", "T06 MindSpeed proxy for OpenBuild"],
            "level": "V1",
            "verified_npu": False,
            "official_leaderboard_eligible": False,
            "scores": scores,
            "training_geomean": scores["infrastructure_stage"]["training"]["conditional_geomean"],
            "task_results": task_results,
            "tasks": training_tasks,
            "cases": cases,
        }

    def _build_v2_track(self, v1_cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        contexts = [str(c["context_id"]) for c in v1_cases if "context_id" in c]
        ledger_cases = self._collect_v2_ledger_cases(contexts)
        grouped_defs = _cases_by_task()

        task_results: Dict[str, Dict[str, Any]] = {
            code: {"status": "not_run", "ratio": None} for code in ALL_TASKS
        }
        for code in TRAINING_TASKS:
            req_cases = grouped_defs[code]
            entries = [ledger_cases.get((c.code, c.name)) for c in req_cases]
            present = [e for e in entries if e is not None]
            if not present:
                continue
            if len(present) == len(req_cases) and all(e["verified_npu"] for e in present):
                ratio = conditional_geomean([float(e["speedup"]) for e in present])
                task_results[code] = {"status": "admitted", "ratio": ratio}
            elif any(not e["verified_npu"] for e in present):
                task_results[code] = {"status": "correctness_or_gate_failure", "ratio": None}
            else:
                task_results[code] = {"status": "incomplete_subcases", "ratio": None}

        scores = score_official_leaderboard(task_results, self._catalog)
        top1_overall = float(self._top1["conditional_geomean"])
        top1_training = float(self._top1["training_geomean"])
        top1_tasks = self._baselines[0]["task_results"]

        v2_overall = scores["conditional_geomean"] if scores["valid"] == len(ALL_TASKS) else None
        v2_train = scores["infrastructure_stage"]["training"]["conditional_geomean"]
        v2_train_valid = scores["infrastructure_stage"]["training"]["valid"]

        per_task_vs_top1: Dict[str, Dict[str, Any]] = {}
        for code in TRAINING_TASKS:
            v2_res = task_results[code]
            top1_ratio = float(top1_tasks[code]["ratio"])
            if v2_res["status"] == "admitted" and v2_res["ratio"] is not None:
                r = float(v2_res["ratio"])
                per_task_vs_top1[code] = {
                    "v2_ratio": r,
                    "official_top1_ratio": top1_ratio,
                    "delta": r - top1_ratio,
                    "relative_to_top1": r / top1_ratio,
                    "beats_official_top1": r > top1_ratio,
                }

        comparison = {
            "official_top1_agent_id": self._top1["agent_id"],
            "official_top1_configuration": self._top1["configuration"],
            "official_top1_overall_geomean": top1_overall,
            "official_top1_training_geomean": top1_training,
            "v2_valid_tasks": scores["valid"],
            "v2_training_valid_tasks": v2_train_valid,
            "v2_overall_geomean": v2_overall,
            "v2_training_geomean": v2_train,
            "training_delta_vs_top1": (v2_train - top1_training) if v2_train_valid == len(TRAINING_TASKS) else None,
            "training_ratio_vs_top1": (v2_train / top1_training) if v2_train_valid == len(TRAINING_TASKS) else None,
            "beats_official_top1_training": bool(
                v2_train_valid == len(TRAINING_TASKS) and v2_train is not None and v2_train > top1_training
            ),
            "overall_delta_vs_top1": (v2_overall - top1_overall) if v2_overall is not None else None,
            "overall_ratio_vs_top1": (v2_overall / top1_overall) if v2_overall is not None else None,
            "beats_official_top1_overall": bool(
                scores["valid"] == len(ALL_TASKS) and v2_overall is not None and v2_overall > top1_overall
            ),
            "per_task_vs_top1": per_task_vs_top1,
        }

        ordered_cases = [
            ledger_cases[(c.code, c.name)]
            for c in CASES
            if (c.code, c.name) in ledger_cases
        ]
        return {
            "track": "hardware_verified",
            "level": "V2",
            "verified_npu": scores["valid"] > 0,
            "official_leaderboard_eligible": False,
            "scores": scores,
            "training_geomean": v2_train,
            "task_results": task_results,
            "cases": ordered_cases,
            "comparison_vs_official_top1": comparison,
        }

    def summary(self) -> Dict[str, Any]:
        """Return JSON-compatible dual-track AscendInfraBench report without running search."""
        state = self._load_latest_v1_state()
        v1_track = self._build_v1_track(state)
        v2_track = self._build_v2_track(v1_track["cases"])

        baselines_overview = [
            {
                "rank": cfg["rank"],
                "agent_id": cfg["agent_id"],
                "configuration": cfg["configuration"],
                "harness": cfg["harness"],
                "valid": cfg["valid"],
                "coverage_1.1": cfg.get("reported_coverage_1.1", cfg["coverage_1.1"]),
                "recomputed_coverage_1.1": cfg["coverage_1.1"],
                "coverage_2": cfg["coverage_2"],
                "conditional_geomean": cfg["conditional_geomean"],
                "training_geomean": cfg["infrastructure_stage"]["training"]["conditional_geomean"],
                "rl_geomean": cfg["infrastructure_stage"]["rl"]["conditional_geomean"],
                "serving_geomean": cfg["infrastructure_stage"]["serving"]["conditional_geomean"],
                "stage_gm": cfg["stage_gm"],
                "scope_gm": cfg["scope_gm"],
            }
            for cfg in self._baselines
        ]

        report = {
            "schema": REPORT_SCHEMA,
            "benchmark": "AscendInfraBench",
            "stage": state["stage"] if state is not None else "training",
            "seed": state["seed"] if state is not None else None,
            "tasks_total": len(ALL_TASKS),
            "official_top1": dict(self._top1),
            "official_baselines": baselines_overview,
            "highest_training_geomean": max(b["training_geomean"] for b in baselines_overview),
            "task_catalog": list(self._catalog),
            "virtual_shadow_track": v1_track,
            "hardware_verified_track": v2_track,
            "isolation": {
                "tracks_strictly_separated": True,
                "v1_promoted_to_v2": False,
                "v1_claimed_as_official": False,
                "v2_requires_paired_receipt_and_ledger": True,
            },
        }
        return safe_payload(report)  # type: ignore[return-value]
