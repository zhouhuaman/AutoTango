"""Working Memory: Deterministic `<= 4096 bytes` High-Signal COMPACT_BRIEF Generator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from autotango import ASSETS_DIR, REPO_ROOT, sanitize_text
from autotango.evolution.selector import CausalBayesianGeneSelector
from autotango.kb.genes import ExperienceGene, GeneBank, GuardGene
from autotango.kb.hardware import HardwareSpec, get_hardware_spec
from autotango.memory.episodic import EpisodicLedger
from autotango.verification.contract import build_verification_suite, parse_operator_contract
from autotango.verification.microscope import MicroscopeDiagnosis, MsprofCausalMicroscope

MAX_BRIEF_BYTES = 4096


class WorkingMemoryBriefBuilder:
    """Synthesizes a deterministic `<= 4096 bytes` token-saving COMPACT_BRIEF for any backend."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.microscope = MsprofCausalMicroscope(repo_root=repo_root)

    def _load_mined_dead_ends(self, op_name: str) -> List[str]:
        assets_file = self.assets_dir / "rsi_60ops_assets.json"
        if not assets_file.is_file():
            return []
        try:
            data = json.loads(assets_file.read_text(encoding="utf-8"))
            op_entry = data.get("operators", {}).get(op_name, {})
            return [sanitize_text(str(x)) for x in op_entry.get("falsified_dead_ends", [])]
        except Exception:  # noqa: BLE001
            return []

    def build_brief(
        self,
        op_name: str,
        backend: str = "tilelang",
        arch: str = "950DT",
        gene_bank: Optional[GeneBank] = None,
        diagnosis: Optional[MicroscopeDiagnosis] = None,
    ) -> str:
        """Assemble and strictly byte-budget (`<= 4096B`) an actionable operator COMPACT_BRIEF."""
        backend_key = backend.strip().lower()
        if backend_key == "tl":
            backend_key = "tilelang"
        elif backend_key == "bishengir":
            backend_key = "ascend_npu_ir"

        hw: HardwareSpec = get_hardware_spec(arch)
        bank = gene_bank or GeneBank.load_or_seed(self.assets_dir / "gene_bank.json")
        diag = diagnosis or self.microscope.diagnose(op_name, arch=hw.arch_id)
        contract = parse_operator_contract(op_name, repo_root=self.repo_root)
        suite = build_verification_suite(contract)

        ledger = EpisodicLedger(ledger_path=self.assets_dir / "episodic_ledger.jsonl")
        dag = ledger.build_dag(op_name=op_name)

        selector = CausalBayesianGeneSelector(bank)
        active_b = diag.f3_hardware_bottleneck.get("active_bottlenecks", [diag.dominant_bottleneck])
        top_genes, guards = selector.select_top_genes(
            hw=hw,
            active_bottlenecks=active_b,
            archetype=contract.archetype,
            top_k=3,
            mode="ucb",
            dead_end_checker=lambda combo: dag.is_dead_end_combo(op_name, backend_key, combo),
        )

        # Combine ledger DROP fingerprints + mined historical dead-ends
        dead_ends = ledger.falsified_notes_for_op(op_name, limit=3)
        for item in self._load_mined_dead_ends(op_name):
            if item not in dead_ends and len(dead_ends) < 4:
                dead_ends.append(item)
        if not dead_ends:
            dead_ends = [
                "Forbid full 64-core launch on <=64KB Tiny shapes (~6.5us launch tax).",
                "Forbid `val * mask` tail masking (IEEE Inf*0=NaN) and un-zeroed dirty output buffers.",
            ]

        return self._render_within_budget(
            op_name=op_name,
            backend=backend_key,
            hw=hw,
            diag=diag,
            contract=contract,
            top_genes=top_genes,
            guards=guards,
            dead_ends=dead_ends,
            probes=suite.adversarial_probes,
        )

    def _render_within_budget(
        self,
        op_name: str,
        backend: str,
        hw: HardwareSpec,
        diag: MicroscopeDiagnosis,
        contract: Any,
        top_genes: Sequence[Tuple[float, ExperienceGene]],
        guards: Sequence[GuardGene],
        dead_ends: Sequence[str],
        probes: Sequence[Any],
    ) -> str:
        """Render sections and deterministically tighten snippet lengths until UTF-8 size <= 4096B."""
        for snippet_cap, max_cases, max_dead in (
            (180, 6, 4),
            (120, 6, 3),
            (80, 6, 2),
            (48, 5, 2),
            (0, 4, 1),
        ):
            lines: List[str] = []
            lines.append(
                f"# {op_name} · AutoTango COMPACT_BRIEF (`{backend}` | `{hw.arch_id}`)"
            )
            lines.append(
                f"- **Score vs #1**: Std `{diag.current_std_score:.2f}/{diag.top1_std_score:.2f}` "
                f"(gap `+{diag.std_gap_to_top1:.2f}`) | Hid `{diag.current_hid_score:.2f}/{diag.top1_hid_score:.2f}` "
                f"(gap `+{diag.hid_gap_to_top1:.2f}`) | Recoverable Std: **`+{diag.estimated_recoverable_std_pts:.2f}`**"
            )
            lines.append(
                f"- **Archetype**: `{contract.archetype}` | **Dominant Bottleneck**: `{diag.dominant_bottleneck}` "
                f"| **HW**: {hw.aic_cores} AIC/{hw.aiv_cores} AIV, {hw.ub_size_kb}KB UB, {hw.l2_size_mb}MB L2"
            )

            # Section 1: Contract & Mandatory Guardrails
            dtypes_str = ",".join(contract.dtypes[:4])
            lines.append("\n## 1. Contract & Anti-Zero Guardrails")
            lines.append(
                f"- **Dtypes**: `{dtypes_str}` | **In-Place Legal**: `{contract.allow_inplace}` "
                f"| **Stack/UB Cap**: `<{hw.simdvf_thread_stack_cap_kb}KB` stack, `<={int(hw.ub_size_kb*0.88)}KB` UB"
            )
            for g in guards[:4]:
                proj = g.get_projection(backend)
                prim = ", ".join(proj.primitives[:2])
                lines.append(f"- `{g.gene_id}`: {prim}")

            # Section 2: Top-6 Loss Cases from MsprofCausalMicroscope
            lines.append(f"\n## 2. Top-{min(max_cases, len(diag.top_loss_cases))} Point-Loss Cases")
            for c in diag.top_loss_cases[:max_cases]:
                lines.append(
                    f"- `{c.case_id}` [{c.regime}]: lost **`-{c.lost_points:.2f}`** (`ps={c.ps:.3f}`) "
                    f"| `{c.us:.2f}us` vs `thw={c.thw:.2f}us` (`{c.slowdown_vs_thw:.1f}x`, `nk={c.nk}`) -> `{c.bottleneck}`"
                )

            # Section 3: Top-3 Projected RSI Optimization Genes
            lines.append(f"\n## 3. Top-{len(top_genes)} RSI Genes Projected to `{backend}`")
            for rank, (ucb, gene) in enumerate(top_genes, start=1):
                proj = gene.get_projection(backend)
                lines.append(
                    f"{rank}. **`{gene.gene_id}`** (UCB=`{ucb:.3f}`, win=`{gene.posterior_win_rate:.0%}`, "
                    f"mean=`+{gene.mean_gain_pct:.1f}%`): {gene.name}"
                )
                lines.append(f"   - Primitives: `{', '.join(proj.primitives)}`")
                if proj.compiler_flags:
                    lines.append(f"   - Flags: `{' '.join(proj.compiler_flags[:3])}`")
                if snippet_cap > 0 and proj.code_snippet:
                    one_line = " | ".join(
                        s.strip() for s in proj.code_snippet.splitlines() if s.strip()
                    )[:snippet_cap]
                    lines.append(f"   - Pattern: `{one_line}`")

            # Section 4: Falsified Dead-Ends & Blacklist
            lines.append("\n## 4. Falsified Dead-Ends & Blacklist (DO NOT RETRY)")
            for de in dead_ends[:max_dead]:
                lines.append(f"- {de[:115]}")

            # Section 5: S0->S3 Progressive Verification Gates
            probe_ids = ", ".join(f"`{p.probe_id}`" for p in probes[:5])
            lines.append("\n## 5. S0->S3 Verification Gates")
            lines.append(
                "- `S0` (1 canonical shape + purity) -> `S1` (Tiny/Mid/Large trio) "
                "-> `S2` (20/20 same-window ABBA) -> `S3` (80+ hidden stress)"
            )
            lines.append(f"- **Mandatory S3 Probes**: {probe_ids}")

            text = sanitize_text("\n".join(lines), repo_root=self.repo_root).strip() + "\n"
            if len(text.encode("utf-8")) <= MAX_BRIEF_BYTES:
                return text

        # Ultimate deterministic hard UTF-8 byte truncation safeguard (never splits multi-byte codepoints)
        encoded = text.encode("utf-8")[: MAX_BRIEF_BYTES - 4]
        return encoded.decode("utf-8", errors="ignore").rstrip() + "\n"
