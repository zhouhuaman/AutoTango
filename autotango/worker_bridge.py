"""Live Worker Supervisor Closed-Loop Bridge (`worker-hint` <=1200B & `worker-feedback`).

Designed for zero-friction, ultra-low-token integration with `agents/worker_supervisor.py`:
  1. `worker-hint`: emits a deterministic `<= 1200 Bytes` (~250-300 tokens) 4-line Markdown
     injection block combining Analytical CostModel + Microscope bottlenecks, Top-3 Tango-KIR
     genes, matched Ascend Open-Source Ecosystem references (`DeepInfer`, `TileKernels`,
     `tilelang 950`, `950DT HW`, `CANN stories/ops-*`, `CANNBot-DSL`), and S0->S3 anti-zero
     guardrails + falsified dead-ends.
  2. `worker-feedback`: parses a worker's read-only `RESULT.md`, scrubs all PII/secrets via
     `sanitize_text()`, records Episodic/Long-Term Memory, updates `MetaEvolutionAOS`,
     Bayesian-updates `Tango-KIR` posteriors, and autonomously crystallizes high-gain `KEEP`
     discoveries into `KIR-RSI-*` atoms inside `autotango/assets/kir_knowledge_base.json`.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from autotango import (
    ASSETS_DIR,
    AUTOTANGO_ROOT,
    REPO_ROOT,
    sanitize_text,
)
from autotango.evolution.egir import MetaEvolutionAOS
from autotango.kb.genes import BackendProjection, GeneBank
from autotango.kb.governance import (
    EvalGovernanceGate,
    LessonsLedger,
    MATURITY_WEIGHTS,
    evaluate_atom_maturity,
)
from autotango.kb.hardware import get_hardware_spec
from autotango.kb.kir import (
    AtomPosterior,
    BottleneckTrigger,
    KIRKnowledgeBase,
    KnowledgeAtomIR,
    SemanticSignature,
)
from autotango.kb.retriever import RetrievalQuery, TangoHGRRetriever
from autotango.memory.auto_memory import LearnedAntiPattern, LongTermMemory, ProvenTrajectory
from autotango.memory.episodic import EpisodicLedger
from autotango.verification.contract import infer_operator_archetype
from autotango.verification.cost_model import AscendAnalyticalCostModel
from autotango.verification.microscope import MsprofCausalMicroscope

MAX_WORKER_HINT_BYTES = 1200

ECOSYSTEM_PROVENANCES = (
    "deepinfer_tilelang",
    "deepseek_tilekernels",
    "tilelang_950_native",
    "deepgemm_flashmla_deepep",
    "cann_samples_950_stories",
    "cann_ops_transformer_nn_math_cv",
    "cannbot_dsl",
    "pypto_catlass",
    "triton_flaggems_vllm_mindspeed_atb",
    "ascend_history_fa",
    "ascend_950dt_field_kb",
)

# Technical cues in `ops/<Op>/RESULT.md` -> canonical transforms & KIR atom search cues
_RESULT_TECHNIQUE_PATTERNS: List[Tuple[str, str, str]] = [
    (r"NORMAL_FV|NOTALLOC_CLEAN|128MB\s*L2|l2_cache_ctrl", "OutputL2NormalFVPairing", "KIR-ECO-TL950-03-OUT_L2_NORMAL_FV_PAIRING"),
    (r"ftz_true|asc_div|vdiv", "FastHardwareReciprocalDivFTZ", "KIR-ECO-TL950-02-VDIV_FTZ_TRUE_FAST_DIV"),
    (r"PK4_B32|ROUND_Z", "SIMDInt32ToInt8PK4Store", "KIR-ECO-TL950-04-INT8_PK4_B32_PACK_STORE"),
    (r"grid\s*<=|grid\s*=\s*min|动态缩核|sub[-_ ]?wave|1-Shot", "SubWaveDynamicGrid(1..8)", "KIR-GENE-G01_SUBWAVE_DYNAMIC_LOW_GRID"),
    (r"1-Launch|1-kernel|sync_grid|cross_core_set_flag|零\s*`?K2`?", "SingleLaunchDAGFusion", "KIR-GENE-G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION"),
    (r"Pipelined|双缓冲|乒乓|ping[-_ ]?pong", "PipeDoubleBuffer(MTE2,VEC,MTE3)", "KIR-GENE-G04_EXACT_TAIL_SPLIT_L2_MULTIBUFFER"),
    (r"Persistent|annotate_buffer_versions|BV\s*=\s*[34]", "PipeMultiVersionPersistent(4)", "KIR-ECO-DI-01-FUSED_TRANSFORM"),
    (r"寄存器驻留|alloc_var|常驻\s*UB|RWBI|原地\s*UB", "UBResidentChain", "KIR-GENE-G05_UB_MULTI_ITER_REGISTER_PERSISTENCE"),
    (r"MixedKernel|gemm_v0|MIX_CV|1C2V|dual_copy", "EngineOffload(AIV->AIC_CUBE)", "KIR-GENE-G06_AIV_TO_32AIC_CUBE_OFFLOAD_CV_PIPE"),
    (r"奇\s*H|质数|%\s*32\s*!=\s*0|no_dblread", "UnalignedRowChunkStream", "KIR-GENE-G13_ODD_PRIME_STRIDE_NO_DOUBLE_READ"),
    (r"dst_order|目标序|transpose|伪共享", "TargetOrderSingleMTE3", "KIR-GENE-G09_COALESCED_2D_TILE_TRANSPOSE_UB"),
    (r"dhistv2|radix|bitonic|直方图", "UBHistogramRadixBucket(256)", "KIR-GENE-G08_UB_HISTOGRAM_RADIX_SELECT"),
    (r"chunk|WY|TTT|delta", "ChunkedRecurrenceToCubeGEMM", "KIR-ECO-TL950-01-KDA_MAMBA_CHUNK_SCAN_GEMM"),
    (r"相消|Cauchy-Schwarz|TwoSum|FP32", "FP32AccumWelford", "KIR-GENE-AP02_BF16_FP16_CANCELLATION_FP32_ACCUM"),
]


class WorkerSupervisorBridge:
    """Ultra-compact (`<=1200B`) worker hint generator & automatic `RESULT.md` RSI feedback bridge."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        assets_dir: Path = ASSETS_DIR,
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.assets_dir = assets_dir
        self.allowed_root = allowed_root

    def _collect_dead_ends(self, op_name: str, archetype: str, ltm: LongTermMemory) -> List[str]:
        notes: List[str] = []
        # 1. Operator-specific learned anti-patterns from LongTermMemory
        for ap in reversed(ltm.antipatterns):
            if ap.source_op == op_name or ap.archetype == archetype:
                notes.append(ap.diagnostic_reason[:70])
                if len(notes) >= 2:
                    break
        # 2. Mined dead-ends from `rsi_60ops_assets.json`
        assets_file = self.assets_dir / "rsi_60ops_assets.json"
        if len(notes) < 2 and assets_file.is_file():
            try:
                raw = json.loads(assets_file.read_text(encoding="utf-8"))
                for de in raw.get("operators", {}).get(op_name, {}).get("falsified_dead_ends", []):
                    clean_de = sanitize_text(str(de)).strip()
                    if clean_de and len(clean_de) >= 8:
                        notes.append(clean_de[:65])
                    if len(notes) >= 2:
                        break
            except Exception:  # noqa: BLE001
                pass
        return notes

    def build_worker_hint(
        self,
        op_name: str,
        backend: str = "tilelang",
        arch: str = "950DT",
        max_bytes: int = MAX_WORKER_HINT_BYTES,
    ) -> str:
        """Build a 4-line high-density Markdown hint strictly `<= 1200 Bytes` (~250-300 tokens)."""
        backend_key = "tilelang" if backend.lower() == "tl" else backend.lower()
        hw = get_hardware_spec(arch)
        archetype = infer_operator_archetype(op_name)
        diag = MsprofCausalMicroscope(repo_root=self.repo_root).diagnose(op_name, arch=hw.arch_id)
        kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=self.assets_dir)
        ltm = LongTermMemory(ltm_path=self.assets_dir / "long_term_memory.json", allowed_root=self.allowed_root)
        lessons_ledger = LessonsLedger(
            ledger_path=self.assets_dir / "lessons_learned.json",
            allowed_root=self.allowed_root,
        )
        _ = AscendAnalyticalCostModel(arch=hw.arch_id)

        active_b = diag.f3_hardware_bottleneck.get("active_bottlenecks", [diag.dominant_bottleneck])

        # 1. Regime bottleneck summary
        reg_parts = [
            f"{r.regime.split('_')[0]}:{r.dominant_bottleneck}(-{r.lost_points:.1f}分)"
            for r in diag.regime_summaries
        ]
        reg_str = " / ".join(reg_parts) if reg_parts else diag.dominant_bottleneck

        # 2. Tango-HGR Multi-Channel Hybrid Graph-Bandit Retrieval (BM25F + HW-Cosine + UCB + RRF + MMR + 1-Hop LL)
        dead_ends = self._collect_dead_ends(op_name, archetype, ltm)
        retriever = TangoHGRRetriever(kir_kb=kir_kb, lessons_ledger=lessons_ledger)

        core_provs = ("autotriton_v6_kkb", "cannbot_knowledge", "cannbot_skill", "rsi_crystallized")
        core_bundle = retriever.retrieve(
            RetrievalQuery(
                op_name=op_name,
                archetype=archetype,
                bottlenecks=active_b,
                arch_id=hw.arch_id,
                kind="optimization",
                provenance_filter=core_provs,
                dead_ends=dead_ends,
            ),
            top_k=3,
            lesson_limit=2,
        )
        top_kir = [(r.final_score, r.atom) for r in core_bundle.results]

        # 3. Top-2 Orthogonal Open-Source Ecosystem & Historical FA References via Tango-HGR
        eco_bundle = retriever.retrieve(
            RetrievalQuery(
                op_name=op_name,
                archetype=archetype,
                bottlenecks=active_b,
                arch_id=hw.arch_id,
                kind="optimization",
                provenance_filter=ECOSYSTEM_PROVENANCES,
                dead_ends=dead_ends,
            ),
            top_k=2,
            lesson_limit=2,
        )
        top_eco = [(r.final_score, r.atom) for r in eco_bundle.results]

        # 4. 1-Hop Graph-Bound LL-XXX failure lessons (fusing core + eco graph hits)
        merged_ll: List[str] = []
        for card in list(eco_bundle.bound_lessons) + list(core_bundle.bound_lessons):
            if card.lesson_id not in merged_ll:
                merged_ll.append(card.lesson_id)
            if len(merged_ll) >= 2:
                break
        ll_tag = "/".join(merged_ll)

        # Progressive width budgets to guarantee UTF-8 length <= max_bytes (1200B)
        for snip_w, eco_w, dead_w in ((54, 72, 58), (38, 52, 42), (24, 36, 26), (0, 22, 0)):
            line1 = (
                f"- **[AutoTango CostModel & 显微镜处方]** `{op_name}`(`{archetype}`): {reg_str} | "
                f"阈值: `<=64KB`缩核`grid=1..8`(破`{hw.single_wave_launch_floor_us}us`地板), "
                f"`<256MB`输出显式`NORMAL_FV`落128MB L2; 可挖`+{diag.std_gap_to_top1:.1f}`Std/`+{diag.hid_gap_to_top1:.1f}`Hid分"
            )

            kir_items: List[str] = []
            for _, atom in top_kir[:3]:
                proj = atom.projections.get(backend_key)
                if proj and snip_w > 0:
                    flat_snip = "; ".join(s.strip() for s in proj.code_snippet.splitlines() if s.strip())
                    prim = flat_snip[:snip_w]
                else:
                    prim = atom.canonical_transforms[0]
                short_id = atom.atom_id.replace("KIR-GENE-", "").replace("KIR-CB-", "CB-")[:24]
                kir_items.append(f"`{short_id}`({prim})")
            line2 = f"- **[Tango-KIR 匹配调优基因]** {' ; '.join(kir_items)}"

            eco_items: List[str] = []
            for _, e_atom in top_eco[:2]:
                fam = str(e_atom.provenance.get("source_family", "eco")).split("_")[0]
                e_proj = e_atom.projections.get(backend_key)
                if e_proj and eco_w > 0:
                    flat_eco = "; ".join(s.strip() for s in e_proj.code_snippet.splitlines() if s.strip())
                    e_hint = flat_eco[:eco_w]
                else:
                    e_hint = e_atom.canonical_transforms[0][:eco_w]
                eco_items.append(f"[{fam}] `{e_atom.canonical_transforms[0]}`: {e_hint}")
            line3 = f"- **[昇腾生态算子库对标借鉴]** {' | '.join(eco_items)}"

            ll_prefix = f"[{ll_tag}] " if ll_tag else ""
            guard_core = (
                f"{ll_prefix}必守20x脏输出清零(`AP01`)、FP32累加防相消(`AP02`)、"
                "先夹紧下标禁`val*mask`(`AP03`)、`SimdVF<6KB`且`UB<=236KB`(`AP04`)、禁混用910`T.alloc_ub`"
            )
            if dead_w > 0 and dead_ends:
                taboo_tail = " | 禁忌: " + "; ".join(d[:dead_w] for d in dead_ends[:2])
            else:
                taboo_tail = ""
            line4 = f"- **[S0->S3 防零分护栏 & 已知禁忌]** {guard_core}{taboo_tail}"

            block = sanitize_text("\n".join([line1, line2, line3, line4]), repo_root=self.repo_root).strip() + "\n"
            if len(block.encode("utf-8")) <= max_bytes:
                return block

        # Hard deterministic UTF-8 byte cap fallback
        encoded = block.encode("utf-8")[: max_bytes - 4]
        return encoded.decode("utf-8", errors="ignore").rstrip() + "\n"

    def parse_result_markdown(self, op_name: str, raw_text: str) -> Dict[str, Any]:
        """Parse verdict, AB score/speedup gain, matched KIR atoms, and ablated dead-ends from `RESULT.md`."""
        clean_txt = sanitize_text(raw_text, repo_root=self.repo_root)
        head = "\n".join(clean_txt.splitlines()[:25])

        # 1. Verdict extraction
        verdict = "KEEP"
        if re.search(r"\bVERDICT:\s*DROP\b|\|\s*DROP\s*\||^DROP\s*\||SATURATED\s*\(DROP", head, re.MULTILINE):
            verdict = "DROP"
        elif re.search(r"COMPILE_FAIL|编译失败", head):
            verdict = "COMPILE_FAIL"
        elif re.search(r"HIDDEN_FAIL", head):
            verdict = "HIDDEN_FAIL"
        elif re.search(r"\bKEEP\b", head):
            verdict = "KEEP"

        # 2. Score & AB delta extraction
        ab_delta_pts = 0.0
        m_ab = re.search(r"AB\s*[ΔDelta_ ]*分?\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)", clean_txt)
        if m_ab:
            ab_delta_pts = float(m_ab.group(1))

        std_score: Optional[float] = None
        for pat in (
            r"得分\s*=\s*([0-9]+\.[0-9]+)",
            r"综合分\s*\*\*`?([0-9]+\.[0-9]+)`?\*\*",
            r"score\s*=\s*`?([0-9]+\.[0-9]+)`?",
        ):
            ms = re.search(pat, clean_txt)
            if ms:
                # Take the latest/highest candidate score mentioned if KEEP
                vals = [float(x) for x in re.findall(pat, clean_txt)]
                std_score = vals[-1] if vals else float(ms.group(1))
                break

        # Percentage gain estimation
        delta_pct = 0.0
        m_spd = re.search(r"avg_speedup\s*=\s*([0-9]+\.[0-9]+)x?", clean_txt)
        pct_gains = [
            float(m.group(1))
            for m in re.finditer(r"\(\+([0-9]+(?:\.[0-9]+)?)%\)", clean_txt)
            if 0.5 <= float(m.group(1)) <= 300.0
        ]
        if ab_delta_pts != 0.0:
            # 1 leaderboard point out of ~35 perf points corresponds to ~3-5% real latency improvement
            est_from_pts = ab_delta_pts * 4.0
            mean_case_pct = (sum(pct_gains) / len(pct_gains)) if pct_gains else est_from_pts
            delta_pct = round(max(est_from_pts, mean_case_pct) if ab_delta_pts > 0 else est_from_pts, 2)
        elif pct_gains and verdict == "KEEP":
            delta_pct = round(sum(pct_gains) / len(pct_gains), 2)
        elif m_spd and verdict == "KEEP":
            spd = float(m_spd.group(1))
            if spd > 1.0:
                delta_pct = round((spd - 1.0) * 100.0, 2)
        elif verdict != "KEEP":
            delta_pct = -2.0

        # 3. Match KIR atoms & canonical transforms
        matched_transforms: List[str] = []
        matched_atoms: List[str] = []
        for pat, trans, aid in _RESULT_TECHNIQUE_PATTERNS:
            if re.search(pat, clean_txt, flags=re.IGNORECASE):
                if trans not in matched_transforms:
                    matched_transforms.append(trans)
                if aid not in matched_atoms:
                    matched_atoms.append(aid)

        # 4. Extract ablated / falsified lines (`消融否证`, `止损结论`)
        ablated_notes: List[str] = []
        for ln in clean_txt.splitlines():
            s = ln.strip()
            if any(k in s for k in ("消融否证", "止损判定", "证伪", "反害")):
                clean_s = re.sub(r"^[-*0-9.]+\s*", "", s)
                ablated_notes.append(clean_s[:150])

        first_summary = clean_txt.splitlines()[0].strip()[:140] if clean_txt.strip() else op_name
        return {
            "op_name": op_name,
            "verdict": verdict,
            "ab_delta_pts": round(ab_delta_pts, 4),
            "delta_pct": delta_pct,
            "std_score": std_score,
            "matched_transforms": matched_transforms or ["TiledVectorPipelineOpt"],
            "matched_kir_atoms": matched_atoms,
            "ablated_antipatterns": ablated_notes[:2],
            "headline": first_summary,
        }

    def process_worker_feedback(
        self,
        op_name: str,
        result_file: Path,
        backend: str = "tilelang",
        arch: str = "950DT",
    ) -> Dict[str, Any]:
        """Read `RESULT.md` (read-only!) and consolidate into Ledger, GeneBank, AOS, LTM & Tango-KIR."""
        raw_md = result_file.read_text(encoding="utf-8", errors="replace")
        parsed = self.parse_result_markdown(op_name, raw_md)
        backend_key = "tilelang" if backend.lower() == "tl" else backend.lower()
        archetype = infer_operator_archetype(op_name, raw_md[:2000])
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        kir_kb = KIRKnowledgeBase.load_or_default(assets_dir=self.assets_dir)
        ltm = LongTermMemory(
            ltm_path=self.assets_dir / "long_term_memory.json",
            allowed_root=self.allowed_root,
        )
        aos = MetaEvolutionAOS.load_or_default(path=self.assets_dir / "meta_evolution_policy.json")
        ledger = EpisodicLedger(
            ledger_path=self.assets_dir / "episodic_ledger.jsonl",
            allowed_root=self.allowed_root,
        )
        gbank = GeneBank.load_or_seed(self.assets_dir / "gene_bank.json")

        verdict = parsed["verdict"]
        delta_pct = float(parsed["delta_pct"])
        matched_atoms = [a for a in parsed["matched_kir_atoms"] if a in kir_kb]
        transforms = list(parsed["matched_transforms"])
        e5_ok, e5_reason = EvalGovernanceGate.verify_feedback_evidence(verdict, raw_md)

        # 1. Record EpisodicLedger (always recorded for full auditability)
        ep = ledger.append_episode(
            op_name=op_name,
            backend=backend_key,
            genes=matched_atoms or transforms[:2],
            verdict=verdict,
            delta_pct=delta_pct,
            arch_id=arch,
            std_score=parsed["std_score"],
            note=parsed["headline"],
        )

        # 2. Update GeneBank posteriors for any bridged `KIR-GENE-*` (E5-gated on KEEP)
        if e5_ok:
            for aid in matched_atoms:
                if aid.startswith("KIR-GENE-"):
                    gid = aid.replace("KIR-GENE-", "", 1)
                    if gid in gbank:
                        gbank.get(gid).update_posterior(verdict, delta_pct, op_name=op_name)
            gbank.save(self.assets_dir / "gene_bank.json", allowed_root=self.allowed_root)

            # 3. Update MetaEvolutionAOS credit weights
            aos.record_credit(archetype, "kir_guided_mutate", verdict, delta_pct)
            aos.save(path=self.assets_dir / "meta_evolution_policy.json", allowed_root=self.allowed_root)

        # 4. Update LongTermMemory (E5-gated ProvenTrajectory on KEEP + LearnedAntiPatterns on DROP / ablation)
        added_traj = 0
        added_anti = 0
        if e5_ok and verdict == "KEEP" and (delta_pct > 0 or parsed["ab_delta_pts"] > 0):
            thash = hashlib.sha256(
                f"worker:{archetype}:{op_name}:{','.join(sorted(transforms))}".encode("utf-8")
            ).hexdigest()[:10]
            tid = f"traj_wkr_{thash}"
            if all(t.trajectory_id != tid for t in ltm.trajectories):
                ltm.trajectories.append(
                    ProvenTrajectory(
                        trajectory_id=tid,
                        archetype=archetype,
                        source_op=op_name,
                        backend=backend_key,
                        arch_id=arch,
                        trigger_bottleneck="HBM_BW_OR_TAIL_SPLIT",
                        schedule_transforms=transforms,
                        applied_kir_atoms=matched_atoms,
                        speedup_pct=max(1.0, delta_pct),
                        timestamp=now_iso,
                    )
                )
                added_traj += 1

        anti_notes = list(parsed["ablated_antipatterns"])
        if verdict != "KEEP" and not anti_notes:
            anti_notes.append(parsed["headline"])
        for an in anti_notes:
            ahash = hashlib.sha256(f"wkr_anti:{op_name}:{an[:50]}".encode("utf-8")).hexdigest()[:10]
            aid_anti = f"anti_wkr_{ahash}"
            if all(a.antipattern_id != aid_anti for a in ltm.antipatterns):
                ltm.antipatterns.append(
                    LearnedAntiPattern(
                        antipattern_id=aid_anti,
                        archetype=archetype,
                        source_op=op_name,
                        backend=backend_key,
                        failure_stage="ABLATION_OR_DROP",
                        forbidden_signature=f"{op_name}:ablated_route",
                        diagnostic_reason=sanitize_text(an),
                        timestamp=now_iso,
                    )
                )
                added_anti += 1
        ltm.save()

        # 5. Update Tango-KIR Bayesian posteriors & crystallize E5-verified KEEP into `KIR-RSI-WKR-*`
        crystallized_id: Optional[str] = None
        maturity_level = "L0_EPISODE"
        if e5_ok:
            for aid in matched_atoms:
                kir_kb.get(aid).posterior.update(verdict=verdict, delta_pct=delta_pct, op_name=op_name)

            if verdict == "KEEP" and (delta_pct >= 5.0 or parsed["ab_delta_pts"] >= 0.4):
                chash = hashlib.sha256(
                    f"wkr_crystal:{op_name}:{','.join(sorted(transforms[:4]))}".encode("utf-8")
                ).hexdigest()[:8].upper()
                cid = f"KIR-RSI-WKR-{chash}"
                crystallized_id = cid
                if cid in kir_kb:
                    atom_obj = kir_kb.get(cid)
                    atom_obj.posterior.update("KEEP", delta_pct, op_name=op_name)
                else:
                    gain = max(5.0, delta_pct)
                    projs = {
                        b_name: BackendProjection(
                            backend=b_name,
                            primitives=transforms[:3],
                            code_snippet=f"Battle-proven on {op_name}: {' + '.join(transforms[:3])}",
                            compiler_flags=["TL-only"] if b_name == "tilelang" else [],
                        )
                        for b_name in ("tilelang", "triton", "ascend_npu_ir")
                    }
                    atom_obj = KnowledgeAtomIR(
                        atom_id=cid,
                        title=f"Worker Battle-Proven `{op_name}` Pattern: {' + '.join(transforms[:3])}",
                        kind="optimization",
                        provenance={
                            "source_family": "rsi_crystallized",
                            "category_path": f"autotango/worker_crystals/{op_name}/{cid}",
                            "target_ops": [op_name],
                        },
                        semantic_signature=SemanticSignature(
                            compute_archetypes=[archetype],
                            shape_predicates=["verified_20_20_abba"],
                            platforms=["950", "a3", "a2"],
                        ),
                        bottleneck_trigger=BottleneckTrigger(
                            cost_model_predicates=["measured_abba_delta_pts > 0"],
                            microscope_bottlenecks=["HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"],
                        ),
                        canonical_transforms=transforms[:5],
                        falsification_boundary=anti_notes
                        or ["Verify 20/20 interleaved ABBA delta > 0 and 29+ hidden boundary probes."],
                        principle_summary=sanitize_text(
                            f"Distilled from {op_name} worker KEEP (AB delta={parsed['ab_delta_pts']:+.2f} pts, "
                            f"gain=+{gain:.1f}%): {', '.join(transforms[:4])}."
                        ),
                        projections=projs,
                        posterior=AtomPosterior(
                            alpha=4.5,
                            beta=1.0,
                            wins=2,
                            trials=2,
                            expected_gain_range_pct=(round(gain * 0.7, 2), round(gain * 1.25, 2)),
                            evidence_ops=[op_name],
                        ),
                    )
                    kir_kb.register(atom_obj)
                maturity_level = evaluate_atom_maturity(
                    trials=atom_obj.posterior.trials,
                    wins=atom_obj.posterior.wins,
                    distinct_ops=max(1, len(atom_obj.posterior.evidence_ops)),
                    verified_npu=True,
                    source_family="rsi_crystallized",
                )
            kir_kb.save(self.assets_dir / "kir_knowledge_base.json", allowed_root=self.allowed_root)

        return {
            "status": "ok",
            "op_name": op_name,
            "archetype": archetype,
            "backend": backend_key,
            "verdict": verdict,
            "ab_delta_pts": parsed["ab_delta_pts"],
            "delta_pct": delta_pct,
            "std_score": parsed["std_score"],
            "episode_id": ep.episode_id,
            "e5_evidence_verified": e5_ok,
            "e5_reason": e5_reason,
            "maturity_level": maturity_level,
            "updated_kir_atoms": matched_atoms if e5_ok else [],
            "crystallized_kir_atom": crystallized_id,
            "ltm_added_trajectories": added_traj,
            "ltm_added_antipatterns": added_anti,
            "total_kir_atoms": len(kir_kb),
        }
