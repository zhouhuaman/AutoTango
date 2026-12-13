"""Episodic Memory: Append-Only JSONL Lineage Ledger, GenealogyDAG & Dead-End Hash Interceptor."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, ensure_safe_write_path, sanitize_text

VALID_VERDICTS = ("KEEP", "DROP", "HIDDEN_FAIL", "COMPILE_FAIL")


def compute_combo_hash(op_name: str, backend: str, genes: Sequence[str]) -> str:
    """Compute canonical 12-hex hash for an (operator, backend, gene_combo) tuple."""
    payload = f"{op_name.strip()}::{backend.strip().lower()}::{','.join(sorted(genes))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass
class EpisodeRecord:
    """Single evolutionary trial recorded in `episodic_ledger.jsonl`."""

    episode_id: str
    timestamp: str
    op_name: str
    backend: str
    arch_id: str
    ir_hash: str
    parent_hash: Optional[str]
    genes: List[str]
    verdict: str
    delta_pct: float
    std_score: Optional[float] = None
    hid_score: Optional[float] = None
    failure_fingerprint: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        v = self.verdict.strip().upper()
        if v not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict '{self.verdict}'. Expected one of {VALID_VERDICTS}")
        self.verdict = v
        self.note = sanitize_text(self.note)
        self.failure_fingerprint = sanitize_text(self.failure_fingerprint)

    @property
    def combo_hash(self) -> str:
        return compute_combo_hash(self.op_name, self.backend, self.genes)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["combo_hash"] = self.combo_hash
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodeRecord":
        return cls(
            episode_id=str(data["episode_id"]),
            timestamp=str(data["timestamp"]),
            op_name=str(data["op_name"]),
            backend=str(data["backend"]),
            arch_id=str(data.get("arch_id", "950DT")),
            ir_hash=str(data["ir_hash"]),
            parent_hash=data.get("parent_hash"),
            genes=list(data.get("genes", [])),
            verdict=str(data["verdict"]),
            delta_pct=float(data.get("delta_pct", 0.0)),
            std_score=float(data["std_score"]) if data.get("std_score") is not None else None,
            hid_score=float(data["hid_score"]) if data.get("hid_score") is not None else None,
            failure_fingerprint=str(data.get("failure_fingerprint", "")),
            note=str(data.get("note", "")),
        )


class GenealogyDAG:
    """Directed Acyclic Lineage Graph over evolutionary schedule IR hashes."""

    def __init__(self, records: Sequence[EpisodeRecord] = ()) -> None:
        self._nodes: Dict[str, EpisodeRecord] = {}
        self._children: Dict[str, List[str]] = {}
        self._dead_ir_hashes: Set[str] = set()
        self._dead_combo_hashes: Set[str] = set()
        for rec in records:
            self.add_record(rec)

    def add_record(self, rec: EpisodeRecord) -> None:
        self._nodes[rec.ir_hash] = rec
        if rec.parent_hash:
            self._children.setdefault(rec.parent_hash, []).append(rec.ir_hash)
        if rec.verdict in ("DROP", "HIDDEN_FAIL", "COMPILE_FAIL"):
            self._dead_ir_hashes.add(rec.ir_hash)
            self._dead_combo_hashes.add(rec.combo_hash)
        elif rec.verdict == "KEEP":
            # A later KEEP with better schedule overrides combo dead-end status
            self._dead_combo_hashes.discard(rec.combo_hash)

    def is_dead_end_ir(self, ir_hash: str) -> bool:
        return ir_hash in self._dead_ir_hashes

    def is_dead_end_combo(self, op_name: str, backend: str, genes: Sequence[str]) -> bool:
        return compute_combo_hash(op_name, backend, genes) in self._dead_combo_hashes

    def lineage_chain(self, ir_hash: str) -> List[EpisodeRecord]:
        """Trace ancestor lineage from root incumbent down to `ir_hash`."""
        chain: List[EpisodeRecord] = []
        visited: Set[str] = set()
        cur: Optional[str] = ir_hash
        while cur and cur in self._nodes and cur not in visited:
            visited.add(cur)
            rec = self._nodes[cur]
            chain.append(rec)
            cur = rec.parent_hash
        chain.reverse()
        return chain

    def best_keep_for_op(self, op_name: str, backend: Optional[str] = None) -> Optional[EpisodeRecord]:
        keeps = [
            r
            for r in self._nodes.values()
            if r.op_name == op_name
            and r.verdict == "KEEP"
            and (backend is None or r.backend == backend)
        ]
        if not keeps:
            return None
        return max(keeps, key=lambda r: (r.std_score or -1e9, r.delta_pct))


class EpisodicLedger:
    """Persistent append-only JSONL episodic ledger with GenealogyDAG reconstruction."""

    def __init__(
        self,
        ledger_path: Path = ASSETS_DIR / "episodic_ledger.jsonl",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.ledger_path = ledger_path
        self.allowed_root = allowed_root

    def load_all(self) -> List[EpisodeRecord]:
        if not self.ledger_path.is_file():
            return []
        records: List[EpisodeRecord] = []
        for raw_line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            records.append(EpisodeRecord.from_dict(json.loads(line)))
        return records

    def build_dag(self, op_name: Optional[str] = None) -> GenealogyDAG:
        records = self.load_all()
        if op_name is not None:
            records = [r for r in records if r.op_name == op_name]
        return GenealogyDAG(records)

    def append_episode(
        self,
        op_name: str,
        backend: str,
        genes: Sequence[str],
        verdict: str,
        delta_pct: float,
        arch_id: str = "950DT",
        ir_hash: Optional[str] = None,
        parent_hash: Optional[str] = None,
        std_score: Optional[float] = None,
        hid_score: Optional[float] = None,
        note: str = "",
    ) -> EpisodeRecord:
        safe_path = ensure_safe_write_path(self.ledger_path, self.allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)

        existing = self.load_all()
        if parent_hash is None:
            dag = GenealogyDAG([r for r in existing if r.op_name == op_name])
            best_parent = dag.best_keep_for_op(op_name, backend=backend)
            if best_parent is not None:
                parent_hash = best_parent.ir_hash

        clean_genes = [g.strip() for g in genes if g.strip()]
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        computed_ir_hash = ir_hash or hashlib.sha256(
            f"{op_name}:{backend}:{arch_id}:{','.join(sorted(clean_genes))}:{len(existing)}".encode("utf-8")
        ).hexdigest()[:16]

        fail_fp = ""
        v_up = verdict.strip().upper()
        if v_up in ("DROP", "HIDDEN_FAIL", "COMPILE_FAIL"):
            fail_fp = f"{v_up}:{compute_combo_hash(op_name, backend, clean_genes)}"

        record = EpisodeRecord(
            episode_id=f"ep_{len(existing) + 1:04d}_{computed_ir_hash[:8]}",
            timestamp=now_iso,
            op_name=op_name,
            backend=backend.strip().lower(),
            arch_id=arch_id,
            ir_hash=computed_ir_hash,
            parent_hash=parent_hash,
            genes=clean_genes,
            verdict=v_up,
            delta_pct=round(float(delta_pct), 4),
            std_score=std_score,
            hid_score=hid_score,
            failure_fingerprint=fail_fp,
            note=sanitize_text(note),
        )

        with safe_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def falsified_notes_for_op(self, op_name: str, limit: int = 4) -> List[str]:
        out: List[str] = []
        for rec in reversed(self.load_all()):
            if rec.op_name == op_name and rec.verdict in ("DROP", "HIDDEN_FAIL", "COMPILE_FAIL"):
                msg = f"[{rec.verdict} {rec.backend}] genes={','.join(rec.genes)} ({rec.delta_pct:+.1f}%)"
                if rec.note:
                    msg += f" - {rec.note[:90]}"
                out.append(sanitize_text(msg))
                if len(out) >= limit:
                    break
        return out
