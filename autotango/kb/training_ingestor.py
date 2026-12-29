"""Full-stack training knowledge ingestor (offline seeds + AST/anchor source verification)."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT
from autotango.training.contracts import (
    Atom,
    FSIR,
    Lesson,
    Profile,
    SourceRef,
    decode,
    loads,
)
from autotango.training.fsir import effective_ep_etp
from autotango.training.storage import safe_payload

SEEDS_DIR: Path = ASSETS_DIR / "training" / "seeds"
PROFILES_SEED_PATH: Path = SEEDS_DIR / "profiles.json"
LESSONS_SEED_PATH: Path = SEEDS_DIR / "lessons.json"
ATOMS_SEED_PATH: Path = SEEDS_DIR / "atoms.json"

LESSON_ID_RE = re.compile(r"^LL-TRAIN-[0-9]{3,}$")

EXPECTED_REVISIONS: Dict[str, str] = {
    "mindspeed": "b2d2e775865c",
    "torchtitan_npu": "c8990d9ad56f",
    "hccl": "3d8f1e57094f",
    "autotango": "3950ad82580d",
}


# Executable training guard registry referenced by Lesson.guard and Atom.guards
def _guard_ep_mesh_coverage(fsir: FSIR) -> bool:
    p = fsir.parallel
    d = p.dp_shard * p.dp_replicate
    eff_ep, eff_etp = effective_ep_etp(fsir)
    if d * p.tp * p.pp * p.cp != p.world_size:
        return False
    if fsir.workload.experts > 0:
        if fsir.workload.experts % eff_ep != 0:
            return False
        if p.world_size % (p.pp * eff_ep * eff_etp) != 0:
            return False
    return True


def _guard_ep_dual_chunk_pass_order(fsir: FSIR) -> bool:
    g = fsir.graph
    if fsir.framework != "torchtitan_npu" or g.ep_overlap == "off":
        return True
    if g.mode != "graph_trainer" or fsir.options.precompiled or not fsir.options.enable_passes:
        return False
    if fsir.parallel.pp != 1:
        return False
    local_tok = fsir.sched.micro_tokens // max(1, fsir.parallel.tp * fsir.parallel.cp)
    if local_tok % 2 != 0:
        return False
    sched_pass = "npu_moe_auto_overlap_pass" if g.ep_overlap == "auto" else "ep_schedule_pass"
    if g.passes.count("moe_metadata_pass") != 1 or g.passes.count(sched_pass) != 1:
        return False
    return g.passes.index("moe_metadata_pass") < g.passes.index(sched_pass)


def _guard_vm_checker_vs_self_check(fsir: FSIR) -> bool:
    for op in fsir.comm.ops:
        if op.engine in ("CCU_SCHED", "CCU_MS") and op.kind in ("allgather", "reduce_scatter"):
            if 0 not in op.netlayers:
                return False
    return True


def _guard_virtual_evidence_isolation(_fsir: FSIR) -> bool:
    return True


def _guard_ms_mc2_exclusivity(fsir: FSIR) -> bool:
    o = fsir.options
    if o.moe_mc2 and (o.moe_overlap or o.tp_mc2 or o.tp_extend_ep):
        return False
    if o.tp_mc2 and (fsir.parallel.tp <= 1 or not o.sequence_parallel):
        return False
    return True


def _guard_ms_dualpipev_bounds(fsir: FSIR) -> bool:
    if fsir.sched.schedule != "dualpipev":
        return True
    p = fsir.parallel
    return (
        p.pp > 1
        and fsir.workload.layers >= 2 * p.pp
        and fsir.sched.accum >= 2 * p.pp - 1
        and p.cp == 1
        and not fsir.options.chunks
        and p.fsdp != "custom"
    )


def _guard_tt_hmc_megakernel_ownership(fsir: FSIR) -> bool:
    if fsir.comm.dispatcher == "hmc":
        p = fsir.parallel
        if (p.tp, p.cp, p.pp) != (1, 1, 1) or p.ep <= 1 or fsir.graph.ep_overlap != "off":
            return False
    for op in fsir.comm.ops:
        holders = sum(1 for n in fsir.graph.nodes if n.ref == op.id) + sum(
            1 for k in fsir.kir if op.id in k.internal_comm
        )
        if holders != 1:
            return False
    return True


def _guard_hccl_tuner_first_match(fsir: FSIR) -> bool:
    return len(fsir.comm.ops) <= 2000


TRAINING_GUARD_REGISTRY: Dict[str, Callable[[FSIR], bool]] = {
    "guard_ep_mesh_coverage": _guard_ep_mesh_coverage,
    "guard_ep_dual_chunk_pass_order": _guard_ep_dual_chunk_pass_order,
    "guard_vm_checker_vs_self_check": _guard_vm_checker_vs_self_check,
    "guard_virtual_evidence_isolation": _guard_virtual_evidence_isolation,
    "guard_ms_mc2_exclusivity": _guard_ms_mc2_exclusivity,
    "guard_ms_dualpipev_bounds": _guard_ms_dualpipev_bounds,
    "guard_tt_hmc_megakernel_ownership": _guard_tt_hmc_megakernel_ownership,
    "guard_hccl_tuner_first_match": _guard_hccl_tuner_first_match,
}


def _gpu_kb():
    from .gpu_ecosystem_ingestor import GPUEcosystemIngestor, GPU_GUARDS
    TRAINING_GUARD_REGISTRY.update(GPU_GUARDS)
    return GPUEcosystemIngestor()


def _ascend_infra_top_kb():
    from .ascend_infra_top_ingestor import ASCEND_INFRA_GUARDS, AscendInfraTopIngestor
    TRAINING_GUARD_REGISTRY.update(ASCEND_INFRA_GUARDS)
    return AscendInfraTopIngestor()


def _serving_kb():
    from .serving_ecosystem_ingestor import SERVING_ECOSYSTEM_GUARDS, ServingEcosystemIngestor
    TRAINING_GUARD_REGISTRY.update(SERVING_ECOSYSTEM_GUARDS)
    return ServingEcosystemIngestor()


def _rl_kb():
    from .rl_ecosystem_ingestor import RL_ECOSYSTEM_GUARDS, RLEcosystemIngestor
    TRAINING_GUARD_REGISTRY.update(RL_ECOSYSTEM_GUARDS)
    return RLEcosystemIngestor()


def load_profile(name: str, seed_path: Optional[Path] = None) -> Profile:
    """Load and validate an immutable training Profile by ID from sanitized seeds."""
    path = Path(seed_path) if seed_path is not None else PROFILES_SEED_PATH
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"profiles seed not found: {path.name}")
    raw = loads(path.read_text("utf-8"))
    entries = raw.get("profiles", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("invalid profiles seed structure")
    for item in entries:
        prof = decode(Profile, item)
        safe_payload(prof)
        if len(prof.shapes) == 0:
            raise ValueError(f"profile {prof.id} missing layer shapes")
        if prof.id == name:
            return prof
    raise KeyError(f"unknown training profile: {name}")


def load_lessons(seed_path: Optional[Path] = None) -> List[Lesson]:
    """Load and validate the parallel LL-TRAIN-[0-9]{3,} training lessons ledger."""
    path = Path(seed_path) if seed_path is not None else LESSONS_SEED_PATH
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"lessons seed not found: {path.name}")
    raw = loads(path.read_text("utf-8"))
    entries = raw.get("lessons", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("invalid lessons seed structure")

    lessons: List[Lesson] = []
    seen_ids: Set[str] = set()
    for item in entries:
        lesson = decode(Lesson, item)
        safe_payload(lesson)
        if not LESSON_ID_RE.fullmatch(lesson.lesson_id):
            raise ValueError(f"invalid training lesson_id: {lesson.lesson_id}")
        if lesson.lesson_id in seen_ids:
            raise ValueError(f"duplicate lesson_id: {lesson.lesson_id}")
        seen_ids.add(lesson.lesson_id)
        for slot in ("pitfall", "root_cause", "trigger_condition", "fix"):
            if len(getattr(lesson, slot).strip()) < 8:
                raise ValueError(f"lesson {lesson.lesson_id} slot {slot} too short")
        if lesson.guard not in TRAINING_GUARD_REGISTRY:
            raise ValueError(f"unregistered lesson guard: {lesson.guard}")
        if lesson.status == "validated" and not lesson.evidence_ids:
            raise ValueError(f"validated lesson {lesson.lesson_id} requires regression evidence_ids")
        lessons.append(lesson)
    if seed_path is None:
        idx_by_id: Dict[str, int] = {les.lesson_id: i for i, les in enumerate(lessons)}
        for extra_lesson in (
            *_gpu_kb().lessons(),
            *_ascend_infra_top_kb().lessons(),
            *_serving_kb().lessons(),
            *_rl_kb().lessons(),
        ):
            if extra_lesson.lesson_id in idx_by_id:
                lessons[idx_by_id[extra_lesson.lesson_id]] = extra_lesson
            else:
                idx_by_id[extra_lesson.lesson_id] = len(lessons)
                lessons.append(extra_lesson)
    return lessons


def _read_repo_revision(repo_dir: Path) -> Optional[str]:
    git_dir = repo_dir / ".git"
    if not git_dir.is_dir():
        return None
    try:
        head = (git_dir / "HEAD").read_text("utf-8").strip()
        if head.startswith("ref: "):
            ref_file = git_dir / head[5:].strip()
            if ref_file.is_file():
                return ref_file.read_text("utf-8").strip()[:12]
        elif len(head) >= 12:
            return head[:12]
    except OSError:
        return None
    return None


def _resolve_source_file(refs_root: Path, src: SourceRef) -> Path:
    """Resolve a SourceRef relative path under refs_root according to §4 root conventions."""
    if src.repo == "mindspeed":
        repo_dir = refs_root / "MindSpeed"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"MindSpeed revision mismatch: expected {src.revision}, found {rev}")
        base = repo_dir / "mindspeed"
        return base / src.path
    if src.repo == "torchtitan_npu":
        repo_dir = refs_root / "torchtitan-npu"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"torchtitan-npu revision mismatch: expected {src.revision}, found {rev}")
        if src.path.startswith("docs/") or src.path.startswith("torchtitan_npu_recipes/"):
            return repo_dir / src.path
        return repo_dir / "torchtitan_npu" / src.path
    if src.repo == "hccl":
        repo_dir = refs_root / "hccl"
        rev = _read_repo_revision(repo_dir)
        if rev is not None and rev != src.revision:
            raise ValueError(f"hccl revision mismatch: expected {src.revision}, found {rev}")
        return repo_dir / src.path
    if src.repo == "autotango":
        return AUTOTANGO_ROOT / src.path
    raise ValueError(f"unknown SourceRef repo: {src.repo}")


def _verify_source_anchor(file_path: Path, src: SourceRef) -> None:
    """Verify file existence, line bounds, and AST/text symbol anchor without executing code."""
    if file_path.is_symlink() or not file_path.is_file():
        raise FileNotFoundError(f"missing source anchor file for {src.repo}:{src.path}")
    text = file_path.read_text("utf-8", errors="replace")
    lines = text.splitlines()
    if src.line < 1 or src.line > max(1, len(lines)):
        raise ValueError(f"source line {src.line} out of bounds in {src.repo}:{src.path}")

    if file_path.suffix == ".py":
        tree = ast.parse(text)
        symbols: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        symbols.add(tgt.id)
        if src.symbol not in symbols:
            raise ValueError(f"symbol {src.symbol} not found in AST of {src.repo}:{src.path}")
    elif file_path.suffix in (".cpp", ".cc", ".h", ".hpp"):
        if src.symbol not in text:
            raise ValueError(f"symbol {src.symbol} not found in {src.repo}:{src.path}")


class TrainingIngestor:
    """Idempotent full-stack training knowledge ingestor supporting offline seeds and live refs_v4 AST verification."""

    def __init__(self, seed_path: Optional[Path] = None) -> None:
        self.include_gpu = seed_path is None
        self.include_infra_top = seed_path is None
        self.include_serving = seed_path is None
        self.include_rl = seed_path is None
        self.seed_path = Path(seed_path) if seed_path is not None else ATOMS_SEED_PATH

    def _validate_atom(self, atom: Atom) -> None:
        safe_payload(atom)
        if not atom.sources:
            raise ValueError(f"atom {atom.atom_id} missing SourceRef provenance")
        for src in atom.sources:
            exp_rev = EXPECTED_REVISIONS.get(src.repo)
            if exp_rev is not None and src.revision != exp_rev:
                raise ValueError(f"atom {atom.atom_id} revision {src.revision} != expected {exp_rev}")
        for g in atom.guards:
            if g not in TRAINING_GUARD_REGISTRY:
                raise ValueError(f"atom {atom.atom_id} references unregistered guard {g}")

    def ingest(self, refs: Optional[Path] = None) -> List[Atom]:
        if not self.seed_path.is_file() or self.seed_path.is_symlink():
            raise FileNotFoundError(f"atoms seed not found: {self.seed_path.name}")
        raw = loads(self.seed_path.read_text("utf-8"))
        entries = raw.get("atoms", []) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError("invalid atoms seed structure")

        by_id: Dict[str, Atom] = {}
        by_sig: Dict[Tuple[str, Tuple[Tuple[str, str, str], ...], Tuple[Tuple[str, str], ...]], str] = {}

        for item in entries:
            atom = decode(Atom, item)
            self._validate_atom(atom)
            src_sig = tuple(sorted((s.repo, s.path, s.symbol) for s in atom.sources))
            edit_sig = tuple((e.field, repr(e.after)) for e in atom.edits)
            sem_key = (atom.layer, src_sig, edit_sig)
            if atom.atom_id in by_id or sem_key in by_sig:
                # Idempotent deduplication by ID and source+rule semantics
                continue
            by_id[atom.atom_id] = atom
            by_sig[sem_key] = atom.atom_id

        atoms = list(by_id.values())

        if refs is not None:
            refs_root = Path(refs)
            if refs_root.is_symlink() or not refs_root.is_dir():
                raise FileNotFoundError(f"refs directory not found: {refs_root.name}")
            for req_sub in ("MindSpeed", "torchtitan-npu", "hccl"):
                if not (refs_root / req_sub).is_dir():
                    raise FileNotFoundError(f"missing required reference repository: {req_sub}")
            for atom in atoms:
                for src in atom.sources:
                    resolved = _resolve_source_file(refs_root, src)
                    _verify_source_anchor(resolved, src)

            from .training_sources import extract
            for fact in extract(refs_root):
                if fact.atom_id not in by_id:
                    self._validate_atom(fact)
                    atoms.append(fact)
                    by_id[fact.atom_id] = fact

        if self.include_gpu:
            # Old mirrors may contain only the three v4.0 repositories.
            gpu_refs = refs if refs and (Path(refs) / "ascendinfrabench").is_dir() else None
            for atom in _gpu_kb().ingest(gpu_refs):
                self._validate_atom(atom)
                if atom.atom_id in by_id:
                    raise ValueError("duplicate GPU seed")
                atoms.append(atom)
                by_id[atom.atom_id] = atom

        if self.include_infra_top:
            infra_refs = refs if refs and (Path(refs) / "ascendinfrabench").is_dir() else None
            for atom in _ascend_infra_top_kb().ingest(infra_refs):
                self._validate_atom(atom)
                if atom.atom_id in by_id:
                    raise ValueError("duplicate AscendInfraTop seed")
                atoms.append(atom)
                by_id[atom.atom_id] = atom

        if self.include_serving:
            serving_refs = (
                refs
                if refs
                and (Path(refs) / "vllm-ascend").is_dir()
                and (Path(refs) / "sglang").is_dir()
                and (Path(refs) / "ascendinfrabench").is_dir()
                else None
            )
            for atom in _serving_kb().ingest(serving_refs):
                self._validate_atom(atom)
                if atom.atom_id in by_id:
                    raise ValueError("duplicate Serving ecosystem seed")
                atoms.append(atom)
                by_id[atom.atom_id] = atom

        if self.include_rl:
            rl_refs = (
                refs
                if refs
                and (Path(refs) / "verl").is_dir()
                and (Path(refs) / "MindSpeed-RL").is_dir()
                and (Path(refs) / "ascendinfrabench").is_dir()
                else None
            )
            for atom in _rl_kb().ingest(rl_refs):
                self._validate_atom(atom)
                if atom.atom_id in by_id:
                    raise ValueError("duplicate RL ecosystem seed")
                atoms.append(atom)
                by_id[atom.atom_id] = atom

        return atoms
