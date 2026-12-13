"""Autonomous Short-Term -> Long-Term Memory -> Tango-KIR Knowledge Consolidation Loop.

Implements `AutoTangoRSISession`, closing the full Recursive Self-Improvement cycle:
  1. `ShortTermMemory` + `SessionTabooSet`: tracks intra-session candidate genomes,
     pre-board compile/accuracy/CostModel verdicts, on-board `msprof` feedback, and
     emits `<= 4096B` live working prompts while tabooing failed mutations immediately.
  2. `LongTermMemory`: automatically generalizes `KEEP` schedule deltas and `FAIL`
     anti-patterns into `long_term_memory.json` (indexed by archetype for cross-op reuse),
     appends `episodic_ledger.jsonl`, and updates `MetaEvolutionAOS` operator credits.
  3. `KnowledgeConsolidator`: Bayesian-updates existing `Tango-KIR` atoms (including
     ingested CANNbot atoms) and autonomously crystallizes high-gain (`>=5%`) or
     cross-op verified schedule deltas into new `KIR-RSI-*` `KnowledgeAtomIR` entries
     persisted directly into `kir_knowledge_base.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    ensure_safe_write_path,
    sanitize_text,
)
from autotango.evolution.coevolution import PassChromosome
from autotango.evolution.egir import (
    BackendPassNode,
    MetaEvolutionAOS,
    MutationEdge,
    PipelineSyncNode,
    RegimeBranchGenome,
    RouterNode,
    RSIGenome,
    TilingMemoryNode,
    TopologyTransformNode,
    kir_guided_mutate,
    occam_prune_mutate,
    regime_split_mutate,
    regime_subtree_crossover,
)
from autotango.evolution.ir import REGIME_LARGE, REGIME_MID, REGIME_TINY
from autotango.kb.adapters import get_backend_adapter
from autotango.kb.adapters.base import ProjectedArtifact
from autotango.kb.genes import BackendProjection
from autotango.kb.hardware import HardwareSpec, get_hardware_spec
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
    kir_atom_to_gene,
)
from autotango.kb.seed_genes import build_seed_gene_bank
from autotango.memory.episodic import EpisodicLedger
from autotango.memory.working import MAX_BRIEF_BYTES
from autotango.verification.contract import infer_operator_archetype
from autotango.verification.cost_model import AscendAnalyticalCostModel
from autotango.verification.msprof_parser import MsprofDiagnosisReport, MsprofReportParser
from autotango.verification.preboard import (
    PreBoardAccuracyVerifier,
    PreBoardCompileVerifier,
)


@dataclass
class TrialTrace:
    """Single evolutionary trial trace inside `ShortTermMemory`."""

    round_idx: int
    candidate_genome_id: str
    mutation_edge: MutationEdge
    compile_passed: bool
    accuracy_passed: bool
    predicted_geomean_us: float
    measured_msprof_us: Optional[float]
    speedup_vs_incumbent_pct: float
    speedup_vs_baseline_pct: float
    verdict: str  # "KEEP" | "DROP" | "COMPILE_FAIL" | "HIDDEN_FAIL"
    dominant_pipe: str
    diagnostic_note: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["mutation_edge"] = self.mutation_edge.to_dict()
        return d


class SessionTabooSet:
    """Intra-session taboo filter preventing repeated compile, accuracy, or negative-gain dead ends."""

    def __init__(self) -> None:
        self.taboo_genome_ids: Set[str] = set()
        self.taboo_atom_ids: Set[str] = set()
        self.taboo_reasons: Dict[str, str] = {}

    def add_taboo(
        self,
        genome_id: str,
        reason: str,
        atom_id: Optional[str] = None,
        severe_atom_failure: bool = False,
    ) -> None:
        self.taboo_genome_ids.add(genome_id)
        self.taboo_reasons[genome_id] = sanitize_text(reason)[:140]
        if atom_id and severe_atom_failure:
            self.taboo_atom_ids.add(atom_id)

    def is_genome_taboo(self, genome_id: str) -> bool:
        return genome_id in self.taboo_genome_ids

    def is_atom_taboo(self, atom_id: str) -> bool:
        return atom_id in self.taboo_atom_ids

    def summary_lines(self, limit: int = 4) -> List[str]:
        items = list(self.taboo_reasons.items())[-limit:]
        return [f"`{gid}`: {rsn}" for gid, rsn in items]


class ShortTermMemory:
    """Active working & rolling trial memory for a live operator RSI session."""

    def __init__(
        self,
        session_id: str,
        op_name: str,
        archetype: str,
        backend: str,
        arch_id: str,
        baseline_genome: RSIGenome,
        baseline_us: float,
        window_size: int = 6,
    ) -> None:
        self.session_id = session_id
        self.op_name = op_name
        self.archetype = archetype
        self.backend = backend
        self.arch_id = arch_id
        self.baseline_genome = baseline_genome
        self.baseline_us = baseline_us
        self.elite_genome = baseline_genome
        self.elite_us = baseline_us
        self.runner_up_genome: Optional[RSIGenome] = None
        self.elite_artifact: Optional[ProjectedArtifact] = None
        self.window_size = window_size
        self.traces: List[TrialTrace] = []
        self.taboo = SessionTabooSet()
        self.latest_msprof_report: Optional[MsprofDiagnosisReport] = None
        self.active_bottleneck_tag: str = "HBM_BW_OR_TAIL_SPLIT"

    @property
    def cumulative_speedup_pct(self) -> float:
        if self.elite_us <= 0:
            return 0.0
        return round(((self.baseline_us / self.elite_us) - 1.0) * 100.0, 2)

    def record_trial(
        self,
        trace: TrialTrace,
        candidate_genome: RSIGenome,
        artifact: ProjectedArtifact,
    ) -> None:
        self.traces.append(trace)
        if trace.verdict == "KEEP":
            self.runner_up_genome = self.elite_genome
            self.elite_genome = candidate_genome
            self.elite_us = (
                trace.measured_msprof_us
                if trace.measured_msprof_us is not None and trace.measured_msprof_us > 0
                else trace.predicted_geomean_us
            )
            self.elite_artifact = artifact
        else:
            severe = trace.verdict in ("COMPILE_FAIL", "HIDDEN_FAIL")
            self.taboo.add_taboo(
                genome_id=trace.candidate_genome_id,
                reason=f"[{trace.verdict}] {trace.diagnostic_note}",
                atom_id=trace.mutation_edge.applied_kir_atom_id,
                severe_atom_failure=severe,
            )

    def recent_window(self) -> List[TrialTrace]:
        return self.traces[-self.window_size :]

    def build_working_prompt(
        self,
        candidate_atoms: Sequence[KnowledgeAtomIR],
        max_bytes: int = MAX_BRIEF_BYTES,
    ) -> str:
        """Emit deterministic `<= 4096B` Working Memory prompt for the next RSI iteration."""
        lines: List[str] = [
            f"# AutoTango v2.0 Live RSI Working Memory · `{self.op_name}` (`{self.backend}` | `{self.arch_id}`)",
            f"- **Session**: `{self.session_id}` | **Archetype**: `{self.archetype}` | "
            f"**Active Bottleneck**: `{self.active_bottleneck_tag}`",
            f"- **Baseline -> Elite Geomean**: `{self.baseline_us:.2f}us` -> **`{self.elite_us:.2f}us`** "
            f"(cumulative gain **`+{self.cumulative_speedup_pct:.2f}%`**, elite=`{self.elite_genome.genome_id}`)",
            f"- **Elite Transforms**: `{', '.join(self.elite_genome.all_transforms()[:6]) or 'baseline'}`",
        ]

        if self.latest_msprof_report is not None:
            mp = self.latest_msprof_report
            lines.append("\n## 1. Latest On-Board `msprof` Telemetry")
            lines.append(
                f"- Dominant: `{mp.dominant_bottleneck}` | Duration: `{mp.task_duration_us:.2f}us` | "
                f"BlockDim: `{mp.block_dim}` | Overlap: `{mp.double_buffer_overlap_est:.0%}`"
            )
            for anom in mp.anomalies[:2]:
                lines.append(f"- Anomaly: {anom}")

        lines.append("\n## 2. Recent Evolutionary Trajectory")
        for tr in self.recent_window():
            atom_tag = tr.mutation_edge.applied_kir_atom_id or tr.mutation_edge.operator_type
            lines.append(
                f"- R{tr.round_idx} [`{tr.verdict}`] `{atom_tag}` -> `{tr.predicted_geomean_us:.2f}us` "
                f"(`{tr.speedup_vs_incumbent_pct:+.1f}%`): {tr.mutation_edge.delta_summary[:85]}"
            )

        taboo_lines = self.taboo.summary_lines(limit=3)
        if taboo_lines:
            lines.append("\n## 3. Session Taboo Blacklist (DO NOT REPEAT)")
            for tl in taboo_lines:
                lines.append(f"- {tl}")

        lines.append(f"\n## 4. Next Candidate Tango-KIR Atoms (`{self.backend}`)")
        for atom in candidate_atoms[:3]:
            proj = atom.projections.get(self.backend)
            hint = proj.code_snippet[:100] if proj else ", ".join(atom.canonical_transforms[:2])
            lines.append(
                f"- **`{atom.atom_id}`** (win=`{atom.posterior.win_rate:.0%}`): {atom.title[:65]} -> `{hint}`"
            )

        raw = sanitize_text("\n".join(lines)).strip() + "\n"
        encoded = raw.encode("utf-8")
        if len(encoded) <= max_bytes:
            return raw
        return encoded[: max_bytes - 4].decode("utf-8", errors="ignore").rstrip() + "\n"


@dataclass
class ProvenTrajectory:
    """Generalized cross-operator optimization trajectory stored in `LongTermMemory`."""

    trajectory_id: str
    archetype: str
    source_op: str
    backend: str
    arch_id: str
    trigger_bottleneck: str
    schedule_transforms: List[str]
    applied_kir_atoms: List[str]
    speedup_pct: float
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProvenTrajectory":
        return cls(
            trajectory_id=str(data["trajectory_id"]),
            archetype=str(data["archetype"]),
            source_op=str(data["source_op"]),
            backend=str(data["backend"]),
            arch_id=str(data.get("arch_id", "950DT")),
            trigger_bottleneck=str(data.get("trigger_bottleneck", "HBM_BW_OR_TAIL_SPLIT")),
            schedule_transforms=list(data.get("schedule_transforms", [])),
            applied_kir_atoms=list(data.get("applied_kir_atoms", [])),
            speedup_pct=float(data.get("speedup_pct", 0.0)),
            timestamp=str(data.get("timestamp", "")),
        )


@dataclass
class LearnedAntiPattern:
    """Generalized failure anti-pattern captured automatically from pre-board / on-board drops."""

    antipattern_id: str
    archetype: str
    source_op: str
    backend: str
    failure_stage: str
    forbidden_signature: str
    diagnostic_reason: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearnedAntiPattern":
        return cls(
            antipattern_id=str(data["antipattern_id"]),
            archetype=str(data["archetype"]),
            source_op=str(data["source_op"]),
            backend=str(data["backend"]),
            failure_stage=str(data["failure_stage"]),
            forbidden_signature=str(data["forbidden_signature"]),
            diagnostic_reason=str(data["diagnostic_reason"]),
            timestamp=str(data.get("timestamp", "")),
        )


class LongTermMemory:
    """Persistent Cross-Operator Long-Term Memory (`autotango/assets/long_term_memory.json`)."""

    def __init__(
        self,
        ltm_path: Path = ASSETS_DIR / "long_term_memory.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.ltm_path = ltm_path
        self.allowed_root = allowed_root
        self.trajectories: List[ProvenTrajectory] = []
        self.antipatterns: List[LearnedAntiPattern] = []
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.ltm_path.is_file():
            return
        raw = json.loads(self.ltm_path.read_text(encoding="utf-8"))
        self.trajectories = [
            ProvenTrajectory.from_dict(x) for x in raw.get("proven_trajectories", [])
        ]
        self.antipatterns = [
            LearnedAntiPattern.from_dict(x) for x in raw.get("learned_antipatterns", [])
        ]

    def recall_trajectories(self, archetype: str, top_k: int = 4) -> List[ProvenTrajectory]:
        matched = [t for t in self.trajectories if t.archetype == archetype]
        matched.sort(key=lambda t: -t.speedup_pct)
        return matched[:top_k]

    def distinct_ops_for_transforms(self, archetype: str, transforms: Sequence[str]) -> Set[str]:
        sig = set(transforms)
        ops: Set[str] = set()
        for t in self.trajectories:
            if t.archetype == archetype and sig.issubset(set(t.schedule_transforms)):
                ops.add(t.source_op)
        return ops

    def consolidate_from_stm(
        self,
        stm: ShortTermMemory,
        ledger: EpisodicLedger,
        aos: MetaEvolutionAOS,
    ) -> Dict[str, int]:
        """Automatically consolidate ShortTermMemory traces into LongTermMemory, Ledger & AOS."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        added_traj = 0
        added_anti = 0

        existing_traj_ids = {t.trajectory_id for t in self.trajectories}
        existing_anti_ids = {a.antipattern_id for a in self.antipatterns}

        for tr in stm.traces:
            # 1. Second-order Meta-Evolution AOS credit assignment
            aos.record_credit(
                archetype=stm.archetype,
                operator_type=tr.mutation_edge.operator_type,
                verdict=tr.verdict,
                gain_pct=tr.speedup_vs_incumbent_pct,
            )

            # 2. Append to EpisodicLedger
            atoms_used = (
                [tr.mutation_edge.applied_kir_atom_id]
                if tr.mutation_edge.applied_kir_atom_id
                else [tr.mutation_edge.operator_type]
            )
            ledger.append_episode(
                op_name=stm.op_name,
                backend=stm.backend,
                genes=atoms_used,
                verdict=tr.verdict,
                delta_pct=tr.speedup_vs_incumbent_pct,
                arch_id=stm.arch_id,
                ir_hash=tr.candidate_genome_id,
                parent_hash=tr.mutation_edge.parent_genome_id,
                note=tr.mutation_edge.delta_summary,
            )

            # 3. Promote KEEP breakthroughs into LongTermMemory ProvenTrajectories
            if tr.verdict == "KEEP" and tr.speedup_vs_incumbent_pct > 0:
                transforms = stm.elite_genome.all_transforms()
                thash = hashlib.sha256(
                    f"{stm.archetype}:{stm.op_name}:{stm.backend}:{','.join(sorted(transforms))}".encode(
                        "utf-8"
                    )
                ).hexdigest()[:10]
                tid = f"traj_{thash}"
                if tid not in existing_traj_ids:
                    self.trajectories.append(
                        ProvenTrajectory(
                            trajectory_id=tid,
                            archetype=stm.archetype,
                            source_op=stm.op_name,
                            backend=stm.backend,
                            arch_id=stm.arch_id,
                            trigger_bottleneck=stm.active_bottleneck_tag,
                            schedule_transforms=transforms,
                            applied_kir_atoms=list(stm.elite_genome.applied_kir_atoms),
                            speedup_pct=max(tr.speedup_vs_incumbent_pct, stm.cumulative_speedup_pct),
                            timestamp=now_iso,
                        )
                    )
                    existing_traj_ids.add(tid)
                    added_traj += 1

            # 4. Capture COMPILE_FAIL / HIDDEN_FAIL traps into LearnedAntiPatterns
            elif tr.verdict in ("COMPILE_FAIL", "HIDDEN_FAIL"):
                f_sig = f"{tr.mutation_edge.operator_type}:{tr.mutation_edge.delta_summary[:60]}"
                ahash = hashlib.sha256(
                    f"{stm.archetype}:{stm.backend}:{tr.verdict}:{f_sig}".encode("utf-8")
                ).hexdigest()[:10]
                aid = f"anti_{ahash}"
                if aid not in existing_anti_ids:
                    self.antipatterns.append(
                        LearnedAntiPattern(
                            antipattern_id=aid,
                            archetype=stm.archetype,
                            source_op=stm.op_name,
                            backend=stm.backend,
                            failure_stage=tr.verdict,
                            forbidden_signature=sanitize_text(f_sig),
                            diagnostic_reason=sanitize_text(tr.diagnostic_note),
                            timestamp=now_iso,
                        )
                    )
                    existing_anti_ids.add(aid)
                    added_anti += 1

        self.save()
        return {"new_trajectories": added_traj, "new_antipatterns": added_anti}

    def save(self) -> Path:
        safe_path = ensure_safe_write_path(self.ltm_path, self.allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        archetype_index: Dict[str, int] = {}
        for t in self.trajectories:
            archetype_index[t.archetype] = archetype_index.get(t.archetype, 0) + 1

        payload = {
            "schema_version": "autotango.long_term_memory.v2",
            "total_proven_trajectories": len(self.trajectories),
            "total_learned_antipatterns": len(self.antipatterns),
            "archetype_trajectory_counts": archetype_index,
            "proven_trajectories": [t.to_dict() for t in self.trajectories],
            "learned_antipatterns": [a.to_dict() for a in self.antipatterns],
        }
        safe_path.write_text(
            sanitize_text(json.dumps(payload, indent=2, ensure_ascii=False)),
            encoding="utf-8",
        )
        return safe_path


class KnowledgeConsolidator:
    """Autonomous Crystallizer promoting Long-Term Memory discoveries into `Tango-KIR`."""

    MIN_CRYSTAL_SPEEDUP_PCT = 5.0

    def __init__(
        self,
        kir_kb_path: Path = ASSETS_DIR / "kir_knowledge_base.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.kir_kb_path = kir_kb_path
        self.allowed_root = allowed_root

    def consolidate(
        self,
        stm: ShortTermMemory,
        ltm: LongTermMemory,
        kir_kb: KIRKnowledgeBase,
    ) -> Dict[str, Any]:
        """Update posteriors of reused KIR atoms & crystallize qualifying breakthroughs into `KIR-RSI-*`."""
        updated_atoms: List[str] = []
        crystallized_atoms: List[str] = []

        # 1. Bayesian Beta(alpha, beta) update for all existing KIR atoms exercised in this session
        for tr in stm.traces:
            atom_id = tr.mutation_edge.applied_kir_atom_id
            if atom_id and atom_id in kir_kb:
                atom = kir_kb.get(atom_id)
                atom.posterior.update(
                    verdict=tr.verdict,
                    delta_pct=tr.speedup_vs_incumbent_pct,
                    op_name=stm.op_name,
                )
                if atom_id not in updated_atoms:
                    updated_atoms.append(atom_id)

        # 2. Autonomous New Knowledge Atom Crystallization (`KIR-RSI-*`)
        elite_transforms = stm.elite_genome.all_transforms()
        cross_ops = ltm.distinct_ops_for_transforms(stm.archetype, elite_transforms)
        qualifies_perf = (
            stm.cumulative_speedup_pct >= self.MIN_CRYSTAL_SPEEDUP_PCT
            or len(cross_ops) >= 2
        ) and len(elite_transforms) >= 1

        if qualifies_perf:
            sig_str = f"{stm.archetype}::{'+'.join(sorted(elite_transforms[:4]))}"
            c_hash = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:8].upper()
            crystal_id = f"KIR-RSI-{c_hash}"

            if crystal_id in kir_kb:
                existing = kir_kb.get(crystal_id)
                existing.posterior.update("KEEP", stm.cumulative_speedup_pct, op_name=stm.op_name)
                if crystal_id not in updated_atoms:
                    updated_atoms.append(crystal_id)
            else:
                mid_b = stm.elite_genome.get_branch(REGIME_MID)
                tiny_b = stm.elite_genome.get_branch(REGIME_TINY)
                gain = max(5.0, stm.cumulative_speedup_pct)
                ops_ev = sorted(set(list(cross_ops) + [stm.op_name]))

                projs = {
                    "tilelang": BackendProjection(
                        backend="tilelang",
                        primitives=elite_transforms[:3],
                        code_snippet=(
                            f"Tiny grid<={tiny_b.tiling_memory.grid_cap}; "
                            f"Mid engine={mid_b.tiling_memory.engine} tile={list(mid_b.tiling_memory.tile_shape)} "
                            f"T.Pipelined(num_stages={mid_b.pipeline_sync.stages})"
                        ),
                        compiler_flags=["TL-only", mid_b.backend_pass.tilelang_mode],
                    ),
                    "triton": BackendProjection(
                        backend="triton",
                        primitives=elite_transforms[:3],
                        code_snippet=(
                            f"Dynamic subwave grid<={tiny_b.tiling_memory.grid_cap}; "
                            f"BLOCK={list(mid_b.tiling_memory.tile_shape)} num_stages={mid_b.pipeline_sync.stages}"
                        ),
                        compiler_flags=[f"multibuffer={mid_b.backend_pass.triton_multibuffer}"],
                    ),
                    "ascend_npu_ir": BackendProjection(
                        backend="ascend_npu_ir",
                        primitives=elite_transforms[:3],
                        code_snippet=(
                            f"#hivm.module_core_type<{'MIX' if mid_b.tiling_memory.engine == 'MIX_CV' else 'AIV'}> "
                            f"hivm.loop_multi_buffer={mid_b.pipeline_sync.stages}"
                        ),
                        compiler_flags=[
                            f"--enable-auto-multi-buffer={'true' if mid_b.pipeline_sync.stages >= 2 else 'false'}",
                            "--enable-hivm-graph-sync-solver=true",
                        ],
                    ),
                }

                taboo_falsif = [
                    rsn for rsn in stm.taboo.taboo_reasons.values()
                ][:2] or [
                    "Falsified if peak live UB exceeds 88% physical UB or S2 ABBA score regresses."
                ]

                new_atom = KnowledgeAtomIR(
                    atom_id=crystal_id,
                    title=(
                        f"RSI Crystallized {stm.archetype.title()} Schedule: "
                        f"{' + '.join(elite_transforms[:3])}"
                    ),
                    kind="optimization",
                    provenance={
                        "source_family": "rsi_crystallized",
                        "category_path": f"autotango/rsi_crystals/{stm.archetype}/{crystal_id}",
                        "origin_session": stm.session_id,
                        "parent_atoms": list(stm.elite_genome.applied_kir_atoms[:4]),
                    },
                    semantic_signature=SemanticSignature(
                        compute_archetypes=[stm.archetype],
                        shape_predicates=[
                            f"tiny_ws_bytes<={stm.elite_genome.router.ws_bytes_tiny_threshold}",
                            f"large_ws_bytes>={stm.elite_genome.router.ws_bytes_large_threshold}",
                        ],
                        platforms=["a2", "a3", "950"],
                    ),
                    bottleneck_trigger=BottleneckTrigger(
                        cost_model_predicates=[f"dominant_bottleneck == {stm.active_bottleneck_tag}"],
                        microscope_bottlenecks=[stm.active_bottleneck_tag],
                    ),
                    canonical_transforms=list(elite_transforms[:5]),
                    falsification_boundary=taboo_falsif,
                    principle_summary=(
                        f"Autonomously crystallized from {stm.op_name} ({stm.backend}, +{gain:.1f}% speedup): "
                        f"combines {', '.join(elite_transforms[:4])} with multi-regime routing."
                    ),
                    projections=projs,
                    posterior=AtomPosterior(
                        alpha=4.0,
                        beta=1.0,
                        wins=len(ops_ev),
                        trials=len(ops_ev),
                        expected_gain_range_pct=(round(gain * 0.7, 2), round(gain * 1.25, 2)),
                        evidence_ops=ops_ev,
                    ),
                )
                kir_kb.register(new_atom)
                crystallized_atoms.append(crystal_id)

        # 3. Crystallize newly discovered Guard Atom if session caught a severe compile/accuracy trap
        for tr in stm.traces:
            if tr.verdict in ("COMPILE_FAIL", "HIDDEN_FAIL"):
                g_hash = hashlib.sha256(
                    f"guard:{stm.archetype}:{tr.verdict}:{tr.diagnostic_note[:50]}".encode("utf-8")
                ).hexdigest()[:8].upper()
                guard_id = f"KIR-RSI-GUARD-{g_hash}"
                if guard_id not in kir_kb:
                    guard_atom = KnowledgeAtomIR(
                        atom_id=guard_id,
                        title=f"RSI Crystallized Guard ({stm.archetype}): {tr.verdict}",
                        kind="guard",
                        provenance={
                            "source_family": "rsi_crystallized",
                            "category_path": f"autotango/rsi_crystals/guards/{guard_id}",
                            "origin_session": stm.session_id,
                        },
                        semantic_signature=SemanticSignature(
                            compute_archetypes=[stm.archetype, "any"],
                            platforms=["a2", "a3", "950"],
                        ),
                        bottleneck_trigger=BottleneckTrigger(
                            cost_model_predicates=[tr.verdict],
                            microscope_bottlenecks=[stm.active_bottleneck_tag],
                        ),
                        canonical_transforms=["EnforcePreBoardCapacityAndAccuracyGate"],
                        falsification_boundary=[sanitize_text(tr.diagnostic_note)[:150]],
                        principle_summary=sanitize_text(
                            f"Guard crystallized after intercepting {tr.verdict} on {stm.op_name}: "
                            f"{tr.diagnostic_note[:130]}"
                        ),
                        posterior=AtomPosterior(
                            alpha=3.0,
                            beta=1.0,
                            wins=1,
                            trials=1,
                            expected_gain_range_pct=(0.0, 0.0),
                            evidence_ops=[stm.op_name],
                        ),
                    )
                    kir_kb.register(guard_atom)
                    crystallized_atoms.append(guard_id)

        kir_kb.save(self.kir_kb_path, allowed_root=self.allowed_root)
        return {
            "updated_kir_atoms": updated_atoms,
            "crystallized_kir_atoms": crystallized_atoms,
            "total_kir_atoms": len(kir_kb),
        }


def build_naive_baseline_genome(op_name: str, archetype: str, hw: HardwareSpec) -> RSIGenome:
    """Construct a naive unoptimized baseline RSIGenome (stages=1, full-grid, un-fused) to evolve from."""
    router = RouterNode(
        ws_bytes_tiny_threshold=65536,
        ws_bytes_large_threshold=48 * 1024 * 1024,
        unaligned_tail_split=False,
    )
    naive_pc = PassChromosome(
        enable_auto_multi_buffer=False,
        enable_tla_mode=hw.supports_tla_regbase,
        enable_tla_cv_pipelining=False,
        enable_hivm_unit_flag_sync=False,
        hfusion_max_horizontal_fusion_size=2,
    )
    branches = [
        RegimeBranchGenome(
            regime_name=REGIME_TINY,
            byte_bounds=(0, 65536),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(
                engine="AIV",
                grid_cap=hw.aiv_cores,  # naive full-grid suffers 6.5us launch tax!
                tile_shape=(512,),
                ub_buffer_factor=0.30,
                l2_policy="L2_RESIDENT",
            ),
            pipeline_sync=PipelineSyncNode(
                stages=1,
                pingpong=False,
                cv_overlap=False,
                barrier_mode="pipe_all",
                kernel_launches_nk=2 if archetype in ("sort_select", "norm_quant", "attention") else 1,
            ),
            backend_pass=BackendPassNode(
                tilelang_mode="pure_simd_vf",
                triton_multibuffer=False,
                bisheng_chromosome=copy.deepcopy(naive_pc),
            ),
        ),
        RegimeBranchGenome(
            regime_name=REGIME_MID,
            byte_bounds=(65537, 48 * 1024 * 1024),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(
                engine="AIV",  # naive AIV even for matmul/attention before Cube offload mutation!
                grid_cap=hw.aiv_cores // 2,
                tile_shape=(1024,),
                ub_buffer_factor=0.40,
                l2_policy="STREAMING_NO_ALLOC",  # naive suboptimal L2 policy
            ),
            pipeline_sync=PipelineSyncNode(
                stages=1,
                pingpong=False,
                cv_overlap=False,
                barrier_mode="pipe_all",
                kernel_launches_nk=2,
            ),
            backend_pass=BackendPassNode(
                tilelang_mode="pure_simd_vf",
                triton_multibuffer=False,
                bisheng_chromosome=copy.deepcopy(naive_pc),
            ),
        ),
        RegimeBranchGenome(
            regime_name=REGIME_LARGE,
            byte_bounds=(48 * 1024 * 1024 + 1, (1 << 40)),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(
                engine="AIV",
                grid_cap=hw.aiv_cores,
                tile_shape=(2048,),
                ub_buffer_factor=0.50,
                l2_policy="L2_RESIDENT",  # naive L2 thrashing on >200MB!
            ),
            pipeline_sync=PipelineSyncNode(
                stages=1,
                pingpong=False,
                cv_overlap=False,
                barrier_mode="pipe_all",
                kernel_launches_nk=2,
            ),
            backend_pass=BackendPassNode(
                tilelang_mode="pure_simd_vf",
                triton_multibuffer=False,
                bisheng_chromosome=copy.deepcopy(naive_pc),
            ),
        ),
    ]
    return RSIGenome(
        op_name=op_name,
        archetype=archetype,
        arch_id=hw.arch_id,
        router=router,
        branches=branches,
        applied_kir_atoms=[],
        parent_ids=[],
        generation=0,
    )


class AutoTangoRSISession:
    """Turnkey Self-Evolving Operator Generation & Memory-Consolidating RSI Session."""

    def __init__(
        self,
        op_name: str,
        backend: str = "tilelang",
        arch: str = "950DT",
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
        seed: int = 42,
    ) -> None:
        self.op_name = op_name
        self.adapter = get_backend_adapter(backend)
        self.backend = self.adapter.backend_name
        self.hw: HardwareSpec = get_hardware_spec(arch)
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root
        self._rng = random.Random(seed)

        self.archetype = infer_operator_archetype(op_name)
        self.kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=assets_dir)
        self.aos = MetaEvolutionAOS.load_or_default(path=assets_dir / "meta_evolution_policy.json")
        self.ltm = LongTermMemory(
            ltm_path=assets_dir / "long_term_memory.json",
            allowed_root=allowed_root,
        )
        self.ledger = EpisodicLedger(
            ledger_path=assets_dir / "episodic_ledger.jsonl",
            allowed_root=allowed_root,
        )
        self.consolidator = KnowledgeConsolidator(
            kir_kb_path=assets_dir / "kir_knowledge_base.json",
            allowed_root=allowed_root,
        )

        self.compile_verifier = PreBoardCompileVerifier()
        self.accuracy_verifier = PreBoardAccuracyVerifier()
        self.cost_model = AscendAnalyticalCostModel(arch=self.hw.arch_id)
        self.msprof_parser = MsprofReportParser(kir_kb=self.kir_kb)

        base_genome = build_naive_baseline_genome(op_name, self.archetype, self.hw)
        base_eval = self.cost_model.evaluate_genome(base_genome)
        sid = hashlib.sha256(f"{op_name}:{self.backend}:{self.hw.arch_id}:{seed}".encode("utf-8")).hexdigest()[:8]
        self.stm = ShortTermMemory(
            session_id=f"rsi_{sid}",
            op_name=op_name,
            archetype=self.archetype,
            backend=self.backend,
            arch_id=self.hw.arch_id,
            baseline_genome=base_genome,
            baseline_us=base_eval.geomean_predicted_us,
        )
        self.stm.active_bottleneck_tag = self._infer_initial_bottleneck(base_eval.dominant_pipe)
        self._seed_guards = build_seed_gene_bank().guard_genes(hw=self.hw)
        self._finalized = False

    def _infer_initial_bottleneck(self, dom_pipe: str) -> str:
        if self.archetype in ("matmul_conv", "attention"):
            return "CUBE_OFFLOAD_CANDIDATE"
        if dom_pipe == "launch_overhead_ratio":
            return "LAUNCH_TAX_BOUND"
        return "MULTI_KERNEL_CHAIN"

    def _project_genome(self, genome: RSIGenome) -> ProjectedArtifact:
        ir = genome.to_canonical_schedule_ir()
        genes = []
        for aid in genome.applied_kir_atoms[:3]:
            if aid in self.kir_kb:
                genes.append(kir_atom_to_gene(self.kir_kb.get(aid)))
        if not genes:
            top_q = self.kir_kb.query(
                archetype=self.archetype,
                bottlenecks=[self.stm.active_bottleneck_tag],
                arch_id=self.hw.arch_id,
                top_k=2,
            )
            genes = [kir_atom_to_gene(a) for _, a in top_q]
        mid_pc = genome.get_branch(REGIME_MID).backend_pass.bisheng_chromosome
        return self.adapter.project(
            ir=ir,
            hw=self.hw,
            genes=genes,
            guards=self._seed_guards[:4],
            pass_chromosome=mid_pc,
        )

    def ingest_msprof_feedback(
        self,
        msprof_source: Union[str, Path, Dict[str, Any]],
    ) -> MsprofDiagnosisReport:
        """Outer-loop hook: parse real on-board `msprof` CSV/dir/dict & calibrate CostModel."""
        report = self.msprof_parser.parse(msprof_source, op_name=self.op_name)
        self.stm.latest_msprof_report = report
        self.stm.active_bottleneck_tag = report.microscope_bottleneck_tag
        if report.task_duration_us > 0:
            self.cost_model.calibrate_from_msprof(
                measured_us=report.task_duration_us,
                predicted_us=self.stm.elite_us,
            )
        return report

    def step_round(
        self,
        round_idx: int,
        forced_operator: Optional[str] = None,
        forced_atom_id: Optional[str] = None,
        candidate_override: Optional[Tuple[RSIGenome, MutationEdge]] = None,
    ) -> TrialTrace:
        """Execute one complete inner-loop RSI generation -> pre-board verification -> STM step."""
        msprof_tags = (
            self.stm.latest_msprof_report.anomalies if self.stm.latest_msprof_report else []
        )
        ranked_atoms = [
            a
            for _, a in self.kir_kb.query(
                archetype=self.archetype,
                bottlenecks=[self.stm.active_bottleneck_tag, "HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
                msprof_tags=msprof_tags,
                arch_id=self.hw.arch_id,
                kind="optimization",
                top_k=12,
            )
            if not self.stm.taboo.is_atom_taboo(a.atom_id)
        ]

        # Prioritize atoms not yet applied on current elite genome
        unapplied = [a for a in ranked_atoms if a.atom_id not in self.stm.elite_genome.applied_kir_atoms]
        atom_pool = unapplied or ranked_atoms

        if candidate_override is not None:
            cand_genome, edge = candidate_override
        else:
            allow_xo = self.stm.runner_up_genome is not None
            op_choice = forced_operator or self.aos.select_operator(
                self.archetype, allow_crossover=allow_xo, rng=self._rng
            )
            # Ensure early rounds apply rich domain knowledge from Tango-KIR
            if round_idx == 1 and forced_operator is None:
                op_choice = "kir_guided_mutate"

            if op_choice == "kir_guided_mutate" and atom_pool:
                chosen_atom = (
                    self.kir_kb.get(forced_atom_id)
                    if (forced_atom_id and forced_atom_id in self.kir_kb)
                    else atom_pool[0]
                )
                cand_genome, edge = kir_guided_mutate(self.stm.elite_genome, chosen_atom, self.hw)
            elif op_choice == "regime_subtree_crossover" and self.stm.runner_up_genome is not None:
                cand_genome, edge = regime_subtree_crossover(
                    self.stm.runner_up_genome, self.stm.elite_genome
                )
            elif op_choice == "regime_split_mutate":
                cand_genome, edge = regime_split_mutate(self.stm.elite_genome, self.hw)
            else:
                cand_genome, edge = occam_prune_mutate(self.stm.elite_genome, self.hw)

            # Avoid taboo genome hash collision by falling back to next unapplied KIR atom
            if self.stm.taboo.is_genome_taboo(cand_genome.genome_id) or (
                cand_genome.genome_id == self.stm.elite_genome.genome_id and len(atom_pool) > 1
            ):
                for alt_atom in atom_pool:
                    alt_g, alt_e = kir_guided_mutate(self.stm.elite_genome, alt_atom, self.hw)
                    if (
                        alt_g.genome_id != self.stm.elite_genome.genome_id
                        and not self.stm.taboo.is_genome_taboo(alt_g.genome_id)
                    ):
                        cand_genome, edge = alt_g, alt_e
                        break

        artifact = self._project_genome(cand_genome)

        # Inner-Loop Gate 1: Pre-Board Static Compile & Capacity Verification
        comp_rep = self.compile_verifier.verify(cand_genome, artifact, self.hw)
        if not comp_rep.passed:
            trace = TrialTrace(
                round_idx=round_idx,
                candidate_genome_id=cand_genome.genome_id,
                mutation_edge=edge,
                compile_passed=False,
                accuracy_passed=False,
                predicted_geomean_us=self.stm.elite_us * 1.5,
                measured_msprof_us=None,
                speedup_vs_incumbent_pct=-50.0,
                speedup_vs_baseline_pct=-50.0,
                verdict="COMPILE_FAIL",
                dominant_pipe="COMPILE_GATE",
                diagnostic_note="; ".join(comp_rep.errors[:2]),
            )
            self.stm.record_trial(trace, cand_genome, artifact)
            return trace

        # Inner-Loop Gate 2: Pre-Board Functional Accuracy & 20x Dirty-Buffer S3 Simulation
        acc_rep = self.accuracy_verifier.verify(cand_genome)
        if not acc_rep.passed:
            trace = TrialTrace(
                round_idx=round_idx,
                candidate_genome_id=cand_genome.genome_id,
                mutation_edge=edge,
                compile_passed=True,
                accuracy_passed=False,
                predicted_geomean_us=self.stm.elite_us,
                measured_msprof_us=None,
                speedup_vs_incumbent_pct=-100.0,
                speedup_vs_baseline_pct=-100.0,
                verdict="HIDDEN_FAIL",
                dominant_pipe="ACCURACY_S3_GATE",
                diagnostic_note="; ".join(acc_rep.failures[:2]),
            )
            self.stm.record_trial(trace, cand_genome, artifact)
            return trace

        # Inner-Loop Gate 3: Analytical Physics CostModel Evaluation
        cm_eval = self.cost_model.evaluate_genome(
            cand_genome, baseline_genome=self.stm.baseline_genome
        )
        pred_us = cm_eval.geomean_predicted_us
        inc_speedup_pct = round(((self.stm.elite_us / max(0.05, pred_us)) - 1.0) * 100.0, 2)
        base_speedup_pct = round(((self.stm.baseline_us / max(0.05, pred_us)) - 1.0) * 100.0, 2)

        verdict = "KEEP" if pred_us < self.stm.elite_us - 1e-3 else "DROP"
        note = (
            f"PreBoard PASS (UB={comp_rep.peak_ub_bytes // 1024}KB, MARE={acc_rep.simulated_lowp_mare:.2e}) "
            f"| {self.stm.elite_us:.2f}us -> {pred_us:.2f}us ({inc_speedup_pct:+.1f}%)"
        )

        trace = TrialTrace(
            round_idx=round_idx,
            candidate_genome_id=cand_genome.genome_id,
            mutation_edge=edge,
            compile_passed=True,
            accuracy_passed=True,
            predicted_geomean_us=pred_us,
            measured_msprof_us=None,
            speedup_vs_incumbent_pct=inc_speedup_pct,
            speedup_vs_baseline_pct=base_speedup_pct,
            verdict=verdict,
            dominant_pipe=cm_eval.dominant_pipe,
            diagnostic_note=note,
        )
        self.stm.record_trial(trace, cand_genome, artifact)

        # Pivot bottleneck focus dynamically as earlier bottlenecks get resolved
        if verdict == "KEEP":
            if cm_eval.dominant_pipe in ("mte2_ratio", "mte3_ratio"):
                self.stm.active_bottleneck_tag = "HBM_BW_OR_TAIL_SPLIT"
            elif cm_eval.dominant_pipe == "launch_overhead_ratio":
                self.stm.active_bottleneck_tag = "LAUNCH_TAX_BOUND"

        return trace

    def finalize(self) -> Dict[str, Any]:
        """Automatically consolidate ShortTermMemory -> LongTermMemory -> Tango-KIR KnowledgeBase."""
        if self.stm.elite_artifact is None:
            self.stm.elite_artifact = self._project_genome(self.stm.elite_genome)

        ltm_stats = self.ltm.consolidate_from_stm(
            stm=self.stm,
            ledger=self.ledger,
            aos=self.aos,
        )
        self.aos.save(
            path=self.assets_dir / "meta_evolution_policy.json",
            allowed_root=self.allowed_root,
        )
        kir_stats = self.consolidator.consolidate(
            stm=self.stm,
            ltm=self.ltm,
            kir_kb=self.kir_kb,
        )
        self._finalized = True

        next_atoms = [
            a
            for _, a in self.kir_kb.query(
                archetype=self.archetype,
                bottlenecks=[self.stm.active_bottleneck_tag],
                arch_id=self.hw.arch_id,
                top_k=3,
            )
        ]
        working_prompt = self.stm.build_working_prompt(next_atoms)

        return {
            "session_id": self.stm.session_id,
            "op_name": self.op_name,
            "archetype": self.archetype,
            "backend": self.backend,
            "arch_id": self.hw.arch_id,
            "rounds_executed": len(self.stm.traces),
            "baseline_geomean_us": self.stm.baseline_us,
            "elite_geomean_us": self.stm.elite_us,
            "cumulative_speedup_pct": self.stm.cumulative_speedup_pct,
            "elite_genome_id": self.stm.elite_genome.genome_id,
            "elite_transforms": self.stm.elite_genome.all_transforms(),
            "working_prompt_bytes": len(working_prompt.encode("utf-8")),
            "working_prompt": working_prompt,
            "long_term_memory_update": ltm_stats,
            "kir_consolidation": kir_stats,
            "aos_operator_weights": self.aos.operator_weights(self.archetype),
            "traces": [t.to_dict() for t in self.stm.traces],
            "elite_code_skeleton": self.stm.elite_artifact.code_skeleton,
        }

    def run(
        self,
        rounds: int = 3,
        msprof_input: Optional[Union[str, Path, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run multi-round inner+outer loop RSI evolution and auto-consolidate into Tango-KIR."""
        if msprof_input is not None:
            self.ingest_msprof_feedback(msprof_input)

        for r in range(1, max(1, rounds) + 1):
            self.step_round(round_idx=r)
            # After round 1, if no external msprof provided, synthesize closed-loop pipe feedback
            # from CostModel telemetry so outer-loop prescription guides round 2..R!
            if r == 1 and msprof_input is None:
                cm_mid = self.cost_model.evaluate_genome(self.stm.elite_genome).cases[1]
                synthetic_telemetry = {
                    "kernel_name": f"{self.op_name}_r1_kernel",
                    "op_type": self.stm.elite_genome.get_branch(REGIME_MID).tiling_memory.engine,
                    "task_duration_us": cm_mid.predicted_us,
                    "block_dim": self.stm.elite_genome.get_branch(REGIME_MID).tiling_memory.grid_cap,
                    **cm_mid.predicted_pipe_ratios,
                }
                self.ingest_msprof_feedback(synthetic_telemetry)

        return self.finalize()
