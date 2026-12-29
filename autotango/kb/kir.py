"""Tango-KIR: Formal Language-Agnostic Operator Optimization Knowledge Intermediate Representation.

Unifies battle-tested RSI genes, CANNbot / CANNbot-knowledge runbooks & optimization guides,
Claude Ascend tuning skills, and newly crystallized RSI discoveries under a formal 5-tuple IR:
    1. Identity & Sanitized Provenance (`atom_id`, `provenance`)
    2. Semantic Signature (`compute_archetypes`, `shape_predicates`, `platforms`)
    3. Bottleneck Trigger (`cost_model_predicates`, `microscope_bottlenecks`)
    4. Canonical Algebra Transforms (`canonical_transforms`)
    5. Falsification Boundary (`falsification_boundary`)
    + Multi-Backend Projections (`tilelang`, `triton`, `ascend_npu_ir`) & Bayesian Posterior (`Beta(alpha, beta)`).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from autotango import ASSETS_DIR, AUTOTANGO_ROOT, ensure_safe_write_path, sanitize_text
from autotango.kb.genes import BackendProjection, BaseGene, ExperienceGene, GuardGene
from autotango.kb.seed_genes import build_seed_gene_bank

VALID_PROVENANCE_FAMILIES = (
    "cannbot_knowledge",
    "cannbot_skill",
    "autotriton_v6_kkb",
    "rsi_crystallized",
    "deepinfer_tilelang",
    "deepseek_tilekernels",
    "tilelang_950_native",
    "deepgemm_flashmla_deepep",
    "cann_ops_transformer_nn_math_cv",
    "cann_samples_950_stories",
    "cannbot_dsl",
    "pypto_catlass",
    "triton_flaggems_vllm_mindspeed_atb",
    "ascend_history_fa",
    "ascend_950dt_field_kb",
    "ascend_infra_top",
    "openpangu_op",
)

# Mapping from v1.0 schedule primitives to formal Tango-KIR algebraic transforms
_PRIMITIVE_TO_ALGEBRA: Dict[str, str] = {
    "DYNAMIC_SUBWAVE_GRID": "SubWaveDynamicGrid(1..8)",
    "ZERO_LOOP_SINGLE_TILE": "ZeroLoopSingleTile",
    "FUSE_KERNEL_DAG": "SingleLaunchDAGFusion",
    "CROSS_CORE_FLAG_SYNC": "CrossCoreFlagSync(AIC<->AIV)",
    "ELIDE_WORKSPACE_GM": "ElideIntermediateGM",
    "INPLACE_ALIAS_ELIDE": "InPlaceAliasElision",
    "SPARSE_SLICE_WRITE_ONLY": "SparseSliceWriteOnly",
    "SPLIT_EXACT_MAIN_TAIL": "ExactMainTailSplit",
    "UB_PING_PONG_PIPE_2": "PipeDoubleBuffer(MTE2,VEC,MTE3)",
    "L2_RESIDENT_HINT": "L2ResidencyControl",
    "UB_STATE_PERSIST": "UBResidentChain",
    "FUSE_TEMPORAL_ITERATIONS": "TemporalLoopStatePersist",
    "REMAP_VECTOR_TO_AIC_GEMM": "EngineOffload(AIV->AIC_CUBE)",
    "CV_ASYNC_RING_PIPE": "AsyncCVRingPipeline(1:2)",
    "L1_FRACTAL_PRELOAD": "L1IBSharePreload",
    "HALO_OVERLAP_LOAD": "HaloRedundantOverlapLoad",
    "ELIMINATE_CROSS_CORE_BARRIER": "ZeroBarrierDecouple",
    "DECOUPLED_FLAT_SIMD": "FlatSIMDStageSplit",
    "UB_256BIN_HISTOGRAM": "UBHistogramRadixBucket(256)",
    "RADIX_CONTIGUOUS_BUCKET_EMIT": "ContiguousBucketMTE3",
    "COALESCED_2D_MTE2": "Coalesced2DTileLoad(32B)",
    "UB_INPLACE_TRANSPOSE": "UBInPlaceTranspose",
    "TARGET_ORDER_SINGLE_MTE3": "TargetOrderSingleMTE3",
    "ONLINE_RUNNING_MAX_SUM_RESCALE": "OnlineRescaleFusion",
    "SINGLE_PASS_REDUCTION": "SinglePassStreamReduce",
    "CSR_TARGET_OWNED_REDUCE": "CSRTargetOwnedGatherReduce",
    "UB_PRIVATIZED_PARTIAL_ACCUM": "UBPrivatizedAccum",
    "BRANCHLESS_BITWISE_SIMD": "AlgebraicStrengthReductionSIMD",
    "LOG2_PARALLEL_PREFIX_SCAN": "Log2ParallelPrefixScan",
    "RECIPROCAL_MUL_SHIFT": "ReciprocalMulShift",
    "DETECT_UNALIGNED_ROW_BYTES": "UnalignedRowChunkStream",
    "DISABLE_MISALIGNED_PREFETCH": "DisableMisalignedPrefetch",
    "SIZE_AWARE_L2_CACHE_POLICY": "SizeAwareL2PolicySwitch(48MB/64MB)",
    "EXPLICIT_DEVICE_OUTPUT_ZERO_INIT": "InKernelBufferZeroInit",
    "UPCAST_FP32_BEFORE_ARITH": "FP32UpcastBeforeArith",
    "FP32_ACCUMULATOR": "FP32AccumWelford",
    "CAUCHY_SCHWARZ_NORM_CLAMP": "CauchySchwarzNormGuard",
    "CLAMP_INDEX_BEFORE_LOAD": "IndexClampBeforeLoad",
    "WHERE_SELECT_NEUTRAL_PAD": "PredicatedWhereSelect",
    "CAP_THREAD_STACK_6KB": "SimdVFStackCap(6KB)",
    "CAP_TOTAL_UB_220KB": "UBFootprintCap(88%)",
    "FALLBACK_DTILED_KERNEL": "DTiledOverflowFallback",
    "UNCONDITIONAL_SYNC_PHASES": "UnconditionalThreadSyncPhase",
    "BRANCHLESS_MIN_MAX_SWAP": "BranchlessMinMaxSwap",
    "HOST_ZERO_EXTENT_EARLY_EXIT": "ZeroExtentHostEarlyExit",
    "FUSE_CLIP_ADAMW_BF16_SINGLE_AIV_PASS": "SinglePassClipAdamWBF16Writeback",
    "CACHE_ROPE_COS_SIN_ELIDE_FULL_CAT": "VersionedRoPECacheZeroCopyBypass",
    "UNSHARDED_FP32_ONLINE_VOCAB_CE": "OnlineFP32VocabLogSumExpNLL",
}


@dataclass
class SemanticSignature:
    """Formal applicability domain of a Tango-KIR knowledge atom."""

    compute_archetypes: List[str] = field(default_factory=lambda: ["any"])
    shape_predicates: List[str] = field(default_factory=list)
    platforms: List[str] = field(default_factory=lambda: ["a2", "a3", "950"])

    def matches_platform(self, arch_id: str) -> bool:
        a = arch_id.upper()
        if "950" in a:
            return "950" in self.platforms or "a5" in self.platforms or not self.platforms
        if "910" in a:
            return "a2" in self.platforms or "a3" in self.platforms or not self.platforms
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticSignature":
        return cls(
            compute_archetypes=list(data.get("compute_archetypes", ["any"])),
            shape_predicates=list(data.get("shape_predicates", [])),
            platforms=list(data.get("platforms", ["a2", "a3", "950"])),
        )


@dataclass
class BottleneckTrigger:
    """Precondition predicates over Analytical CostModel or real `msprof` telemetry."""

    cost_model_predicates: List[str] = field(default_factory=list)
    microscope_bottlenecks: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BottleneckTrigger":
        return cls(
            cost_model_predicates=list(data.get("cost_model_predicates", [])),
            microscope_bottlenecks=list(data.get("microscope_bottlenecks", [])),
        )


@dataclass
class AtomPosterior:
    """Bayesian Beta(alpha, beta) reliability & expected speedup range of a KIR atom."""

    alpha: float = 3.0
    beta: float = 1.0
    wins: int = 2
    trials: int = 2
    expected_gain_range_pct: Tuple[float, float] = (5.0, 25.0)
    evidence_ops: List[str] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.alpha / max(1e-6, self.alpha + self.beta)

    @property
    def mean_expected_gain_pct(self) -> float:
        lo, hi = self.expected_gain_range_pct
        return 0.5 * (lo + hi)

    def update(self, verdict: str, delta_pct: float, op_name: str = "") -> None:
        v = verdict.strip().upper()
        self.trials += 1
        if v == "KEEP":
            self.wins += 1
            self.alpha = round(self.alpha + (1.3 if delta_pct >= 8.0 else 1.0), 4)
            if delta_pct > 0:
                lo, hi = self.expected_gain_range_pct
                new_lo = round(min(lo, max(0.5, delta_pct * 0.7)), 2)
                new_hi = round(max(hi * 0.9, delta_pct), 2)
                self.expected_gain_range_pct = (new_lo, max(new_lo + 1.0, new_hi))
            if op_name and op_name not in self.evidence_ops:
                self.evidence_ops.append(op_name)
        elif v == "DROP":
            self.beta = round(self.beta + 1.0, 4)
        else:
            # COMPILE_FAIL or HIDDEN_FAIL / ACCURACY_FAIL
            self.beta = round(self.beta + 1.5, 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": round(self.alpha, 4),
            "beta": round(self.beta, 4),
            "wins": self.wins,
            "trials": self.trials,
            "win_rate": round(self.win_rate, 4),
            "expected_gain_range_pct": [
                round(self.expected_gain_range_pct[0], 2),
                round(self.expected_gain_range_pct[1], 2),
            ],
            "evidence_ops": list(self.evidence_ops),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AtomPosterior":
        rng = data.get("expected_gain_range_pct", [5.0, 20.0])
        return cls(
            alpha=float(data.get("alpha", 3.0)),
            beta=float(data.get("beta", 1.0)),
            wins=int(data.get("wins", 2)),
            trials=int(data.get("trials", 2)),
            expected_gain_range_pct=(float(rng[0]), float(rng[1])),
            evidence_ops=list(data.get("evidence_ops", [])),
        )


@dataclass
class KnowledgeAtomIR:
    """Formal 5-Tuple Tango-KIR Atom representing transferable operator optimization knowledge."""

    atom_id: str
    title: str
    kind: str  # "optimization" | "guard" | "diagnostic"
    provenance: Dict[str, Any]
    semantic_signature: SemanticSignature
    bottleneck_trigger: BottleneckTrigger
    canonical_transforms: List[str]
    falsification_boundary: List[str]
    principle_summary: str
    projections: Dict[str, BackendProjection] = field(default_factory=dict)
    posterior: AtomPosterior = field(default_factory=AtomPosterior)

    def __post_init__(self) -> None:
        self.title = sanitize_text(self.title)
        self.principle_summary = sanitize_text(self.principle_summary)
        self.falsification_boundary = [sanitize_text(x) for x in self.falsification_boundary]
        if "category_path" in self.provenance:
            self.provenance["category_path"] = sanitize_text(str(self.provenance["category_path"]))

    def ucb_utility(
        self,
        archetype: str,
        active_bottlenecks: Sequence[str],
        msprof_tags: Sequence[str] = (),
        total_trials: int = 100,
        op_name: str = "",
    ) -> float:
        """Compute causal UCB ranking utility for querying KIR atoms during RSI planning."""
        arch_list = self.semantic_signature.compute_archetypes
        arch_match = ("any" in arch_list) or (archetype in arch_list)
        b_hits = len(set(active_bottlenecks).intersection(self.bottleneck_trigger.microscope_bottlenecks))
        m_hits = 0
        if msprof_tags:
            pred_blob = " ".join(self.bottleneck_trigger.cost_model_predicates).lower()
            m_hits = sum(1 for t in msprof_tags if t.lower() in pred_blob)

        affinity = 0.25 if arch_match else 0.08
        if archetype in arch_list and archetype != "any":
            affinity += 0.25
        if b_hits > 0:
            affinity += min(0.55, 0.35 + 0.12 * b_hits)
        if m_hits > 0:
            affinity += min(0.45, 0.25 + 0.10 * m_hits)

        if op_name:
            target_ops = [str(x).lower() for x in self.provenance.get("target_ops", [])]
            op_low = op_name.lower()
            if any(t in op_low or op_low in t for t in target_ops if len(t) >= 3):
                affinity += 0.35

        norm_gain = min(1.0, max(0.05, self.posterior.mean_expected_gain_pct / 45.0))
        base_val = 0.55 * self.posterior.win_rate + 0.45 * norm_gain
        n_eff = max(1.0, self.posterior.alpha + self.posterior.beta - 2.0)
        explore = 0.28 * math.sqrt(math.log(max(2.0, float(total_trials))) / n_eff)
        return round(affinity * (base_val + explore), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "atom_id": self.atom_id,
            "title": self.title,
            "kind": self.kind,
            "provenance": dict(self.provenance),
            "semantic_signature": self.semantic_signature.to_dict(),
            "bottleneck_trigger": self.bottleneck_trigger.to_dict(),
            "canonical_transforms": list(self.canonical_transforms),
            "falsification_boundary": list(self.falsification_boundary),
            "principle_summary": self.principle_summary,
            "projections": {k: v.to_dict() for k, v in self.projections.items()},
            "posterior": self.posterior.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeAtomIR":
        projs = {
            k: BackendProjection.from_dict(v)
            for k, v in data.get("projections", {}).items()
        }
        return cls(
            atom_id=str(data["atom_id"]),
            title=str(data["title"]),
            kind=str(data.get("kind", "optimization")),
            provenance=dict(data.get("provenance", {})),
            semantic_signature=SemanticSignature.from_dict(data.get("semantic_signature", {})),
            bottleneck_trigger=BottleneckTrigger.from_dict(data.get("bottleneck_trigger", {})),
            canonical_transforms=list(data.get("canonical_transforms", [])),
            falsification_boundary=list(data.get("falsification_boundary", [])),
            principle_summary=str(data.get("principle_summary", "")),
            projections=projs,
            posterior=AtomPosterior.from_dict(data.get("posterior", {})),
        )


def gene_to_kir_atom(gene: BaseGene) -> KnowledgeAtomIR:
    """Losslessly bridge a v1.0 ExperienceGene or GuardGene into a Tango-KIR KnowledgeAtomIR."""
    transforms = [
        _PRIMITIVE_TO_ALGEBRA.get(p, p) for p in gene.schedule_primitives
    ]
    shape_preds: List[str] = []
    for hk, hv in gene.hw_preconditions.items():
        shape_preds.append(f"{hk}={hv}")

    cm_preds: List[str] = []
    for bt in gene.bottleneck_triggers:
        if bt == "LAUNCH_TAX_BOUND":
            cm_preds.append("task_duration_us <= 10.0 && ws_bytes <= 65536")
        elif bt == "MULTI_KERNEL_CHAIN":
            cm_preds.append("nk > 1")
        elif bt == "HBM_BW_OR_TAIL_SPLIT":
            cm_preds.append("mte2_ratio > 0.50 || mte3_ratio > 0.45")
        elif bt == "CUBE_OFFLOAD_CANDIDATE":
            cm_preds.append("aic_mac_ratio < 0.15 && compute_intensity > 16")
        elif bt == "UB_SPILL_OR_SYNC_STALL":
            cm_preds.append("aiv_vec_total_cflt_ratio > 0.05 || wait_ratio > 0.25")

    g_lo = max(0.0, round(gene.mean_gain_pct * 0.65, 2))
    g_hi = max(g_lo + 1.0, round(gene.mean_gain_pct * 1.35, 2))
    if gene.kind == "guard":
        g_lo, g_hi = (0.0, 0.0)

    return KnowledgeAtomIR(
        atom_id=f"KIR-GENE-{gene.gene_id}",
        title=gene.name,
        kind=gene.kind,
        provenance={
            "source_family": "autotriton_v6_kkb",
            "category_path": f"autotango/kb/seed_genes/{gene.gene_id}",
            "bridged_gene_id": gene.gene_id,
            "family": gene.family,
        },
        semantic_signature=SemanticSignature(
            compute_archetypes=list(gene.archetypes),
            shape_predicates=shape_preds,
            platforms=["a2", "a3", "950"],
        ),
        bottleneck_trigger=BottleneckTrigger(
            cost_model_predicates=cm_preds,
            microscope_bottlenecks=list(gene.bottleneck_triggers),
        ),
        canonical_transforms=transforms,
        falsification_boundary=[gene.falsification_rule] if gene.falsification_rule else [],
        principle_summary=gene.abstract_principle,
        projections=dict(gene.projections),
        posterior=AtomPosterior(
            alpha=gene.alpha,
            beta=gene.beta,
            wins=gene.wins,
            trials=gene.trials,
            expected_gain_range_pct=(g_lo, g_hi),
            evidence_ops=list(gene.mined_op_hits),
        ),
    )


def kir_atom_to_gene(atom: KnowledgeAtomIR) -> BaseGene:
    """Bridge any Tango-KIR KnowledgeAtomIR back into a v1.0-compatible BaseGene."""
    bridged_id = atom.provenance.get("bridged_gene_id") or atom.atom_id
    family = str(atom.provenance.get("family", "kir_transform"))
    falsif = "; ".join(atom.falsification_boundary) if atom.falsification_boundary else "Verify via S2 ABBA gate."
    common = dict(
        gene_id=str(bridged_id),
        name=atom.title,
        family=family,
        archetypes=list(atom.semantic_signature.compute_archetypes),
        bottleneck_triggers=list(atom.bottleneck_trigger.microscope_bottlenecks or ["HBM_BW_OR_TAIL_SPLIT"]),
        hw_preconditions={},
        abstract_principle=atom.principle_summary,
        schedule_primitives=list(atom.canonical_transforms),
        falsification_rule=falsif,
        wins=atom.posterior.wins,
        trials=atom.posterior.trials,
        mean_gain_pct=round(atom.posterior.mean_expected_gain_pct, 2),
        alpha=atom.posterior.alpha,
        beta=atom.posterior.beta,
        mined_op_hits=list(atom.posterior.evidence_ops),
        projections=dict(atom.projections),
    )
    if atom.kind == "guard":
        return GuardGene(**common)
    return ExperienceGene(**common)


class KIRKnowledgeBase:
    """Unified Tango-KIR Repository merging bridged RSI genes, CANNbot corpus & RSI crystals."""

    def __init__(self, atoms: Optional[Iterable[KnowledgeAtomIR]] = None) -> None:
        self._atoms: Dict[str, KnowledgeAtomIR] = {}
        if atoms is not None:
            for a in atoms:
                self.register(a)

    def register(self, atom: KnowledgeAtomIR) -> None:
        self._atoms[atom.atom_id] = atom

    def get(self, atom_id: str) -> KnowledgeAtomIR:
        if atom_id not in self._atoms:
            raise KeyError(f"Unknown Tango-KIR atom_id: '{atom_id}'")
        return self._atoms[atom_id]

    def __contains__(self, atom_id: str) -> bool:
        return atom_id in self._atoms

    def __len__(self) -> int:
        return len(self._atoms)

    def all_atoms(self) -> List[KnowledgeAtomIR]:
        return list(self._atoms.values())

    def counts_by_provenance(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for a in self._atoms.values():
            fam = str(a.provenance.get("source_family", "unknown"))
            counts[fam] = counts.get(fam, 0) + 1
        return counts

    def query(
        self,
        archetype: str = "any",
        bottlenecks: Sequence[str] = (),
        msprof_tags: Sequence[str] = (),
        arch_id: str = "950DT",
        kind: Optional[str] = "optimization",
        top_k: int = 8,
        op_name: str = "",
        provenance_filter: Optional[Sequence[str]] = None,
    ) -> List[Tuple[float, KnowledgeAtomIR]]:
        """Retrieve top-K highest-utility KIR atoms matching hardware, archetype & bottlenecks."""
        prov_set = set(provenance_filter) if provenance_filter else None
        pool = [
            a
            for a in self._atoms.values()
            if a.semantic_signature.matches_platform(arch_id)
            and (kind is None or a.kind == kind)
            and (prov_set is None or a.provenance.get("source_family") in prov_set)
        ]
        total_t = sum(max(1, a.posterior.trials) for a in pool)
        scored = [
            (
                a.ucb_utility(
                    archetype=archetype,
                    active_bottlenecks=bottlenecks,
                    msprof_tags=msprof_tags,
                    total_trials=total_t,
                    op_name=op_name,
                ),
                a,
            )
            for a in pool
        ]
        scored.sort(key=lambda x: (-x[0], x[1].atom_id))
        return scored[:top_k]

    def save(
        self,
        path: Path = ASSETS_DIR / "kir_knowledge_base.json",
        allowed_root: Path = AUTOTANGO_ROOT,
    ) -> Path:
        safe_path = ensure_safe_write_path(path, allowed_root)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "autotango.tango_kir.v2",
            "total_atoms": len(self._atoms),
            "provenance_breakdown": self.counts_by_provenance(),
            "atoms": [a.to_dict() for a in self._atoms.values()],
        }
        txt = sanitize_text(json.dumps(payload, indent=2, ensure_ascii=False))
        safe_path.write_text(txt, encoding="utf-8")
        return safe_path

    @classmethod
    def load(cls, path: Path) -> "KIRKnowledgeBase":
        raw = json.loads(path.read_text(encoding="utf-8"))
        atoms = [KnowledgeAtomIR.from_dict(item) for item in raw.get("atoms", [])]
        return cls(atoms)

    @classmethod
    def load_or_default(cls, assets_dir: Path = ASSETS_DIR) -> "KIRKnowledgeBase":
        """Load unified KIR database, falling back gracefully to corpus + bridged seed genes."""
        kb_path = assets_dir / "kir_knowledge_base.json"
        if kb_path.is_file():
            kb = cls.load(kb_path)
            if assets_dir == ASSETS_DIR:
                from autotango.kb.ascend_infra_top_ingestor import build_ascend_infra_kir_atoms
                from autotango.kb.openpangu_infra_ingestor import build_openpangu_kir_atoms

                for atom in (*build_ascend_infra_kir_atoms(), *build_openpangu_kir_atoms()):
                    if atom.atom_id not in kb._atoms:
                        kb.register(atom)
            return kb

        kb = cls()
        gene_bank_path = assets_dir / "gene_bank.json"
        from autotango.kb.genes import GeneBank

        gbank = GeneBank.load(gene_bank_path) if gene_bank_path.is_file() else build_seed_gene_bank()
        for g in gbank.all_genes():
            kb.register(gene_to_kir_atom(g))

        for cname in (
            "kir_cannbot_corpus.json",
            "kir_ecosystem_corpus.json",
            "kir_history_corpus.json",
            "kir_field_kb_corpus.json",
        ):
            corpus_path = assets_dir / cname
            if corpus_path.is_file():
                raw_c = json.loads(corpus_path.read_text(encoding="utf-8"))
                for item in raw_c.get("atoms", []):
                    kb.register(KnowledgeAtomIR.from_dict(item))
        if assets_dir == ASSETS_DIR:
            from autotango.kb.ascend_infra_top_ingestor import build_ascend_infra_kir_atoms
            from autotango.kb.openpangu_infra_ingestor import build_openpangu_kir_atoms

            for atom in (*build_ascend_infra_kir_atoms(), *build_openpangu_kir_atoms()):
                if atom.atom_id not in kb._atoms:
                    kb.register(atom)
        return kb
