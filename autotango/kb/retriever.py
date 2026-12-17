"""Tango-HGR: Hardware-Causal Hybrid Graph-Bandit Retriever for AutoTango v3.0.

Pure Python 3.9+ stdlib implementation (zero external dependencies, <15ms/query)
combining open-source retrieval SOTA with Ascend NPU RSI domain innovations:
  1. Channel 1 — Field-Weighted BM25F Sparse Index over `target_ops`, `history_group`,
     `category_path`, `title`, `canonical_transforms`, `principle_summary` & snippets.
  2. Channel 2 — 12-Dim Hardware-Causal Dense Feature Vector Cosine Similarity for
     cross-operator physical transfer across Ascend 950DT regimes.
  3. Channel 3 — Causal Beta-UCB x L0-L4 Knowledge Maturity Utility preserving
     evolutionary RSI win-rate momentum and exploration.
  4. Dimensionless Reciprocal Rank Fusion (RRF, k=30) uniting all 3 channels.
  5. Innovation A — Falsification Counter-Penalty: demotes atoms whose core transform
     collides with an operator's already-falsified LTM dead-ends, while boosting atoms
     matching active runtime error signals (e.g. EE1017, MARE, NaN, FFTS hang).
  6. Innovation B — Token-Budget-Aware Orthogonal MMR Reranking: maximizes transform
     set diversity (Jaccard distance) so `<=1200B` hints carry non-redundant prescriptions.
  7. Innovation C — 1-Hop Heterogeneous Knowledge Graph Diffusion (`KIR <-> LL-XXX`):
     automatically binds each selected KIR bundle to its exact dedicated `LL-XXX` guards.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from autotango.kb.governance import (
    LessonCard,
    LessonsLedger,
    MATURITY_WEIGHTS,
    evaluate_atom_maturity,
)
from autotango.kb.kir import KIRKnowledgeBase, KnowledgeAtomIR

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Ascend NPU operator ontology expansion (bridging operator names <-> kernel concepts)
_DOMAIN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "grad": ("bwd", "backward", "dq", "dk", "dv", "ds"),
    "backprop": ("bwd", "backward", "grad", "cube", "gemm"),
    "attention": ("fa", "flash", "softmax", "kv", "qk", "pv", "v2c"),
    "gqa": ("attention", "fa", "decode", "group", "kv", "softmax", "short", "long"),
    "mla": ("attention", "fa", "decode", "latent", "kv", "tsa", "v2c"),
    "sparse": ("tsa", "block", "mask", "index", "attention"),
    "flash": ("fa", "attention", "softmax", "online", "v2c", "sync"),
    "sinkhorn": ("mhc", "channel", "major", "norm", "decode", "ub", "resident"),
    "mhc": ("sinkhorn", "post", "grad", "norm", "ub"),
    "moe": ("routing", "gating", "topk", "grouped", "gemm", "permute", "fused"),
    "rerouting": ("moe", "routing", "histogram", "prefix", "scatter"),
    "gating": ("moe", "topk", "softmax", "routing"),
    "topk": ("histogram", "radix", "sort", "select", "moe"),
    "matmul": ("gemm", "cube", "aic", "l0c", "l1", "fixpipe", "mmad"),
    "conv": ("im2col", "cube", "gemm", "halo", "l1", "aic"),
    "conv2d": ("conv", "im2col", "cube", "gemm", "l1"),
    "conv3d": ("conv", "cube", "gemm", "backprop"),
    "depthwise": ("conv", "halo", "simd", "ub"),
    "rmsnorm": ("norm", "welford", "l2", "normal_fv", "vdiv", "fp32"),
    "swiglu": ("elementwise", "quant", "ub", "l2", "normal_fv", "silu"),
    "quant": ("fp8", "int8", "scale", "pk4", "mx", "dequant", "cast"),
    "softmax": ("exp", "rowsum", "fp32", "logsumexp", "online", "m8"),
    "crossentropy": ("softmax", "logsumexp", "loss", "online", "chunk"),
    "scatter": ("atomic", "lock", "target", "block", "segment", "gather"),
    "gather": ("index", "oob", "clamp", "gather2", "l2"),
    "transpose": ("dst_order", "ub", "coalesced", "tile", "stride"),
    "cummin": ("scan", "prefix", "reduction", "hillis", "row"),
    "unique": ("sort", "radix", "bitonic", "prefix", "compact"),
    "delta": ("chunk", "recurrence", "kkt", "wy", "cube", "state"),
    "lact": ("ttt", "chunk", "recurrence", "cube", "gemm", "kkt"),
    "lstm": ("recurrence", "chunk", "cube", "state", "gemm"),
    "roialign": ("bilinear", "gather", "simd", "stencil", "interp"),
    "gridsampler": ("bilinear", "trilinear", "gather", "simd", "stencil"),
    "ee1017": ("ub", "overflow", "248", "clamp", "tile", "stages"),
    "nondet": ("atomic", "dirty", "zero", "sync", "ffts", "barrier"),
    "mare": ("fp32", "accum", "cancellation", "rowsum", "exp", "precision"),
    "nan": ("mask", "inf", "clamp", "finite", "oob"),
}

# 12-dimensional Ascend 950DT hardware-causal feature axes
_HW_FEATURE_KEYWORDS: Tuple[Tuple[str, ...], ...] = (
    ("launch", "subwave", "low_grid", "grid=1", "tiny", "single_launch", "1-launch", "short"),
    ("multi_kernel", "fuse", "fusion", "single_launch", "dag", "chain", "1-launch"),
    ("hbm", "bw", "bandwidth", "l2", "normal_fv", "tail", "unaligned", "double_buffer", "pipelined"),
    ("cube", "aic", "gemm", "mmad", "l0c", "l1", "v2c", "fixpipe", "im2col", "1c2v"),
    ("ub", "sync", "ffts", "flag", "stall", "simdvf", "alloc_var", "bank", "register", "resident"),
    ("bwd", "backward", "grad", "backprop", "dq", "dk", "dv", "ds"),
    ("decode", "short", "small_batch", "latency", "single_token"),
    ("long", "split_k", "split_kv", "chunk", "sequence", "ring", "online"),
    ("fp8", "int8", "quant", "dequant", "mx", "scale", "pk4", "cast"),
    ("moe", "routing", "gating", "topk", "grouped", "scatter", "histogram", "radix", "segment"),
    ("fp32", "rowsum", "cancellation", "precision", "exp", "mask", "inf", "nan", "mare"),
    ("atomic", "dirty", "zero", "cross_core", "barrier", "deterministic", "flag_id"),
)


def tokenize_ascend(text: str, expand_synonyms: bool = False) -> List[str]:
    """CamelCase + snake_case aware technical tokenizer with optional Ascend ontology expansion."""
    if not text:
        return []
    split_camel = _CAMEL_RE.sub(" ", text)
    base = [tok for tok in _TOKEN_RE.findall(split_camel.lower()) if len(tok) >= 2]
    if not expand_synonyms:
        return base
    expanded = list(base)
    seen = set(base)
    for tok in base:
        for syn in _DOMAIN_SYNONYMS.get(tok, ()):
            if syn not in seen:
                expanded.append(syn)
                seen.add(syn)
        # Also catch compound names like `flashattentionscoregradenhance`
        for key, syns in _DOMAIN_SYNONYMS.items():
            if len(key) >= 4 and key in tok and key != tok:
                if key not in seen:
                    expanded.append(key)
                    seen.add(key)
                for syn in syns[:4]:
                    if syn not in seen:
                        expanded.append(syn)
                        seen.add(syn)
    return expanded


def _hw_feature_vector(tokens: Sequence[str]) -> Tuple[float, ...]:
    """Project token stream into a unit-normalized 12-dim Ascend hardware-causal vector."""
    joined = " " + " ".join(tokens) + " "
    raw = []
    for axis_kws in _HW_FEATURE_KEYWORDS:
        hits = sum(1.0 for kw in axis_kws if kw in joined)
        raw.append(math.log1p(hits))
    norm = math.sqrt(sum(v * v for v in raw))
    if norm <= 1e-9:
        return tuple(0.0 for _ in raw)
    return tuple(v / norm for v in raw)


def _cosine(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _transform_jaccard(a: KnowledgeAtomIR, b: KnowledgeAtomIR) -> float:
    sa = set(tokenize_ascend(" ".join(a.canonical_transforms)))
    sb = set(tokenize_ascend(" ".join(b.canonical_transforms)))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


@dataclass
class RetrievalQuery:
    """Contextual structured query for Tango-HGR retrieval."""

    op_name: str
    archetype: str = "any"
    bottlenecks: Sequence[str] = ()
    msprof_tags: Sequence[str] = ()
    arch_id: str = "950DT"
    kind: Optional[str] = "optimization"
    provenance_filter: Optional[Sequence[str]] = None
    error_signals: Sequence[str] = ()
    dead_ends: Sequence[str] = ()
    context_text: str = ""


@dataclass
class RetrievedAtom:
    """Ranked Tango-KIR result with full multi-channel attribution."""

    atom: KnowledgeAtomIR
    final_score: float
    rrf_score: float
    bm25f_score: float
    hw_cosine: float
    ucb_maturity: float
    maturity_level: str
    falsification_factor: float = 1.0
    matched_terms: List[str] = field(default_factory=list)


@dataclass
class RetrievalBundle:
    """Complete Tango-HGR output: orthogonal KIR atoms + 1-hop graph-bound LL-XXX guards."""

    results: List[RetrievedAtom]
    bound_lessons: List[LessonCard]
    latency_ms: float
    transform_diversity: float


class TangoHGRRetriever:
    """Hardware-Causal Hybrid Graph-Bandit Retriever (BM25F + HW-Cosine + UCB + RRF + MMR + 1-Hop Graph)."""

    # BM25F parameters & per-field weights
    K1 = 1.4
    B = 0.65
    RRF_K = 30.0
    FIELD_WEIGHTS: Dict[str, float] = {
        "meta": 4.2,        # target_ops, history_group, category_path
        "title": 3.0,       # atom title
        "transforms": 2.4,  # canonical_transforms
        "body": 1.2,        # principle_summary + backend code snippets
    }

    def __init__(
        self,
        kir_kb: KIRKnowledgeBase,
        lessons_ledger: Optional[LessonsLedger] = None,
    ) -> None:
        self.kir_kb = kir_kb
        self.lessons_ledger = lessons_ledger
        self._doc_fields: Dict[str, Dict[str, Counter]] = {}
        self._doc_len: Dict[str, float] = {}
        self._doc_hw_vec: Dict[str, Tuple[float, ...]] = {}
        self._doc_falsif_tokens: Dict[str, Set[str]] = {}
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0
        self._kir_to_lessons: Dict[str, List[LessonCard]] = {}
        self._build_index()

    def _build_index(self) -> None:
        atoms = self.kir_kb.all_atoms()
        if not atoms:
            return
        total_dl = 0.0
        for atom in atoms:
            aid = atom.atom_id
            prov = atom.provenance or {}
            meta_txt = " ".join(
                [
                    " ".join(str(x) for x in prov.get("target_ops", [])),
                    str(prov.get("history_group", "")),
                    str(prov.get("category_path", "")),
                    " ".join(atom.semantic_signature.compute_archetypes),
                ]
            )
            trans_txt = " ".join(atom.canonical_transforms)
            proj_snippets = " ".join(p.code_snippet for p in atom.projections.values())
            body_txt = " ".join(
                [
                    atom.principle_summary,
                    " ".join(atom.bottleneck_trigger.microscope_bottlenecks),
                    " ".join(atom.bottleneck_trigger.cost_model_predicates),
                    proj_snippets[:320],
                ]
            )

            f_meta = Counter(tokenize_ascend(meta_txt, expand_synonyms=False))
            f_title = Counter(tokenize_ascend(atom.title, expand_synonyms=False))
            f_trans = Counter(tokenize_ascend(trans_txt, expand_synonyms=False))
            f_body = Counter(tokenize_ascend(body_txt, expand_synonyms=False))

            self._doc_fields[aid] = {
                "meta": f_meta,
                "title": f_title,
                "transforms": f_trans,
                "body": f_body,
            }
            weighted_len = (
                sum(f_meta.values()) * self.FIELD_WEIGHTS["meta"]
                + sum(f_title.values()) * self.FIELD_WEIGHTS["title"]
                + sum(f_trans.values()) * self.FIELD_WEIGHTS["transforms"]
                + sum(f_body.values()) * self.FIELD_WEIGHTS["body"]
            )
            self._doc_len[aid] = max(1.0, weighted_len)
            total_dl += self._doc_len[aid]

            doc_vocab = set(f_meta) | set(f_title) | set(f_trans) | set(f_body)
            for term in doc_vocab:
                self._df[term] += 1

            all_toks = list(doc_vocab) + tokenize_ascend(
                " ".join(atom.bottleneck_trigger.microscope_bottlenecks)
            )
            self._doc_hw_vec[aid] = _hw_feature_vector(all_toks)
            self._doc_falsif_tokens[aid] = set(
                tokenize_ascend(" ".join(atom.falsification_boundary), expand_synonyms=False)
            )

        self._avg_dl = max(1.0, total_dl / len(atoms))

        # Build 1-Hop Heterogeneous Knowledge Graph: KIR Atom <-> LessonCard
        if self.lessons_ledger is not None:
            for card in self.lessons_ledger.lessons:
                if card.status != "validated":
                    continue
                for kid in card.related_kir_ids:
                    self._kir_to_lessons.setdefault(kid, []).append(card)

    def _bm25f_score(self, atom_id: str, query_terms: List[str], n_docs: int) -> Tuple[float, List[str]]:
        fields = self._doc_fields.get(atom_id)
        if not fields or not query_terms:
            return 0.0, []
        dl = self._doc_len[atom_id]
        denom_norm = 1.0 - self.B + self.B * (dl / self._avg_dl)
        score = 0.0
        matched: List[str] = []
        for term in query_terms:
            tf_w = (
                fields["meta"].get(term, 0) * self.FIELD_WEIGHTS["meta"]
                + fields["title"].get(term, 0) * self.FIELD_WEIGHTS["title"]
                + fields["transforms"].get(term, 0) * self.FIELD_WEIGHTS["transforms"]
                + fields["body"].get(term, 0) * self.FIELD_WEIGHTS["body"]
            )
            if tf_w <= 0.0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            score += idf * ((tf_w * (self.K1 + 1.0)) / (tf_w + self.K1 * denom_norm))
            if term not in matched:
                matched.append(term)
        return score, matched

    def _falsification_factor(
        self,
        atom: KnowledgeAtomIR,
        dead_end_tokens: Set[str],
        error_tokens: Set[str],
    ) -> float:
        factor = 1.0
        if dead_end_tokens:
            trans_toks = set(tokenize_ascend(" ".join(atom.canonical_transforms), expand_synonyms=False))
            falsif_toks = self._doc_falsif_tokens.get(atom.atom_id, set())
            # Penalize if the atom's primary transform collides strongly with known falsified dead-ends
            overlap_trans = len(trans_toks & dead_end_tokens)
            overlap_falsif = len(falsif_toks & dead_end_tokens)
            if overlap_trans >= 3 or (overlap_trans >= 2 and overlap_falsif >= 2):
                factor *= 0.35
        if error_tokens:
            remedy_toks = set(
                tokenize_ascend(atom.title + " " + atom.principle_summary, expand_synonyms=False)
            )
            if len(remedy_toks & error_tokens) >= 2:
                factor *= 1.35
        return factor

    def _diffuse_lessons_1hop(
        self,
        selected: List[RetrievedAtom],
        query: RetrievalQuery,
        query_terms: List[str],
        limit: int = 3,
    ) -> List[LessonCard]:
        """1-Hop Graph Diffusion: bind dedicated LL-XXX lessons to the selected KIR atoms."""
        if self.lessons_ledger is None:
            return []
        scores: Dict[str, Tuple[float, LessonCard]] = {}
        err_toks = set(tokenize_ascend(" ".join(query.error_signals), expand_synonyms=True))
        q_set = set(query_terms)

        # 1. Direct 1-hop graph edges from selected KIR atoms -> related LL-XXX
        for rank_idx, item in enumerate(selected):
            edge_w = 3.0 / (1.0 + 0.4 * rank_idx)
            for card in self._kir_to_lessons.get(item.atom.atom_id, []):
                prev = scores.get(card.lesson_id, (0.0, card))[0]
                scores[card.lesson_id] = (prev + edge_w, card)

        # 2. Secondary graph/lexical affinity over all validated LL-XXX (for error signals & archetype)
        for card in self.lessons_ledger.lessons:
            if card.status != "validated":
                continue
            c_toks = set(
                tokenize_ascend(
                    f"{card.title} {card.trigger_condition} {card.pitfall} {card.fix}",
                    expand_synonyms=False,
                )
            )
            base = scores.get(card.lesson_id, (0.0, card))[0]
            if query.archetype in card.archetypes:
                base += 1.0
            elif "all" in card.archetypes:
                base += 0.25
            base += 0.35 * min(4, len(c_toks & q_set))
            if err_toks:
                base += 1.8 * min(3, len(c_toks & err_toks))
            if base > 0.0:
                scores[card.lesson_id] = (base, card)

        ranked = sorted(scores.values(), key=lambda x: (-x[0], x[1].lesson_id))
        return [card for _, card in ranked[:limit]]

    def retrieve(
        self,
        query: RetrievalQuery,
        *,
        top_k: int = 5,
        mmr_lambda: float = 0.72,
        lesson_limit: int = 3,
    ) -> RetrievalBundle:
        """Execute 4-channel Tango-HGR retrieval + Falsification Penalty + MMR + 1-Hop LL-XXX."""
        t0 = time.perf_counter()
        prov_set = set(query.provenance_filter) if query.provenance_filter else None
        pool = [
            a
            for a in self.kir_kb.all_atoms()
            if a.semantic_signature.matches_platform(query.arch_id)
            and (query.kind is None or a.kind == query.kind)
            and (prov_set is None or a.provenance.get("source_family") in prov_set)
        ]
        if not pool:
            return RetrievalBundle(results=[], bound_lessons=[], latency_ms=0.0, transform_diversity=0.0)

        # Build expanded contextual query tokens
        raw_q = " ".join(
            [
                query.op_name,
                query.archetype if query.archetype != "any" else "",
                " ".join(query.bottlenecks),
                " ".join(query.msprof_tags),
                " ".join(query.error_signals),
                query.context_text,
            ]
        )
        query_terms = tokenize_ascend(raw_q, expand_synonyms=True)
        q_hw_vec = _hw_feature_vector(query_terms)
        dead_end_tokens = set(tokenize_ascend(" ".join(query.dead_ends), expand_synonyms=False))
        error_tokens = set(tokenize_ascend(" ".join(query.error_signals), expand_synonyms=True))

        n_docs = max(1, len(self._doc_fields))
        total_t = sum(max(1, a.posterior.trials) for a in pool)

        # Score all 3 orthogonal channels
        bm25_scores: Dict[str, float] = {}
        bm25_terms: Dict[str, List[str]] = {}
        hw_scores: Dict[str, float] = {}
        ucb_scores: Dict[str, float] = {}
        mat_levels: Dict[str, str] = {}

        for atom in pool:
            aid = atom.atom_id
            b_sc, b_hits = self._bm25f_score(aid, query_terms, n_docs)
            bm25_scores[aid] = b_sc
            bm25_terms[aid] = b_hits[:5]
            hw_scores[aid] = _cosine(q_hw_vec, self._doc_hw_vec.get(aid, ()))
            mat = evaluate_atom_maturity(
                trials=atom.posterior.trials,
                wins=atom.posterior.wins,
                distinct_ops=max(1, len(atom.posterior.evidence_ops)),
                verified_npu=True,
                source_family=str(atom.provenance.get("source_family", "")),
            )
            mat_levels[aid] = mat
            ucb_raw = atom.ucb_utility(
                archetype=query.archetype,
                active_bottlenecks=query.bottlenecks,
                msprof_tags=query.msprof_tags,
                total_trials=total_t,
                op_name=query.op_name,
            )
            ucb_scores[aid] = ucb_raw * MATURITY_WEIGHTS.get(mat, 1.0)

        # Compute dimensionless RRF ranks for each channel
        def _rank_map(score_dict: Dict[str, float]) -> Dict[str, int]:
            ordered = sorted(score_dict.items(), key=lambda kv: (-kv[1], kv[0]))
            return {aid: idx + 1 for idx, (aid, _) in enumerate(ordered)}

        r_bm25 = _rank_map(bm25_scores)
        r_hw = _rank_map(hw_scores)
        r_ucb = _rank_map(ucb_scores)

        # Fuse with RRF + direct lexical anchor bonus + Falsification Counter-Penalty
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
        candidates: List[RetrievedAtom] = []
        for atom in pool:
            aid = atom.atom_id
            # Weight BM25F higher when lexical signal is genuinely strong
            bm25_norm = (bm25_scores[aid] / max_bm25) if max_bm25 > 0 else 0.0
            rrf = (
                0.48 / (self.RRF_K + r_bm25[aid])
                + 0.22 / (self.RRF_K + r_hw[aid])
                + 0.30 / (self.RRF_K + r_ucb[aid])
            ) * (self.RRF_K + 1.0)
            # Blend normalized BM25F magnitude so exact domain hits cleanly separate from zero-hit tail
            fused = rrf * (0.72 + 0.28 * bm25_norm)
            f_factor = self._falsification_factor(atom, dead_end_tokens, error_tokens)
            final_sc = round(fused * f_factor, 4)
            candidates.append(
                RetrievedAtom(
                    atom=atom,
                    final_score=final_sc,
                    rrf_score=round(rrf, 4),
                    bm25f_score=round(bm25_scores[aid], 3),
                    hw_cosine=round(hw_scores[aid], 3),
                    ucb_maturity=round(ucb_scores[aid], 3),
                    maturity_level=mat_levels[aid],
                    falsification_factor=round(f_factor, 2),
                    matched_terms=bm25_terms[aid],
                )
            )

        candidates.sort(key=lambda x: (-x.final_score, x.atom.atom_id))

        # Token-Budget-Aware Orthogonal MMR Reranking over top candidate shortlist
        shortlist = candidates[: max(top_k * 5, 24)]
        selected: List[RetrievedAtom] = []
        remaining = list(shortlist)
        while remaining and len(selected) < top_k:
            if not selected:
                selected.append(remaining.pop(0))
                continue
            best_idx = 0
            best_mmr = -1e9
            for idx, cand in enumerate(remaining):
                max_sim = max(_transform_jaccard(cand.atom, s.atom) for s in selected)
                mmr_val = mmr_lambda * cand.final_score - (1.0 - mmr_lambda) * max_sim
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx
            selected.append(remaining.pop(best_idx))

        # Compute mean pairwise orthogonal diversity (1 - Jaccard) across selected atoms
        if len(selected) >= 2:
            pairs = [
                1.0 - _transform_jaccard(selected[i].atom, selected[j].atom)
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
            ]
            diversity = round(sum(pairs) / len(pairs), 4)
        else:
            diversity = 1.0

        bound_lessons = self._diffuse_lessons_1hop(
            selected=selected,
            query=query,
            query_terms=query_terms,
            limit=lesson_limit,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalBundle(
            results=selected,
            bound_lessons=bound_lessons,
            latency_ms=latency_ms,
            transform_diversity=diversity,
        )


def benchmark_hgr_vs_legacy_ucb(
    kir_kb: KIRKnowledgeBase,
    lessons_ledger: LessonsLedger,
) -> Dict[str, Any]:
    """Run deterministic A/B retrieval evaluation comparing Tango-HGR vs legacy UCB across 10 Ascend ops."""
    cases: List[Tuple[str, str, Tuple[str, ...], Tuple[str, ...]]] = [
        ("FlashAttentionScoreGradEnhance", "attention", ("MULTI_KERNEL_CHAIN",), ("bwd", "backward", "ds", "dq", "dk", "dv", "grad")),
        ("GQA", "attention", ("CUBE_OFFLOAD_CANDIDATE", "LAUNCH_TAX_BOUND"), ("decode", "fa", "softmax", "gqa", "v2c", "sync", "short")),
        ("SparseFlashAttention", "attention", ("MULTI_KERNEL_CHAIN", "HBM_BW_OR_TAIL_SPLIT"), ("tsa", "sparse", "mask", "v2c", "sync", "fa")),
        ("MLA", "attention", ("CUBE_OFFLOAD_CANDIDATE", "LAUNCH_TAX_BOUND"), ("mla", "decode", "fa", "v2c", "tsa", "softmax")),
        ("MhcSinkhorn", "norm_quant", ("UB_SPILL_OR_SYNC_STALL", "LAUNCH_TAX_BOUND"), ("sinkhorn", "mhc", "channel", "ub")),
        ("MoeGatingTopKSoftmax", "routing_scatter", ("LAUNCH_TAX_BOUND", "MULTI_KERNEL_CHAIN"), ("moe", "gating", "topk", "routing", "softmax")),
        ("GroupedMatmulSwigluQuant", "matmul_conv", ("CUBE_OFFLOAD_CANDIDATE", "HBM_BW_OR_TAIL_SPLIT"), ("grouped", "matmul", "swiglu", "quant", "moe", "cube")),
        ("KimiDeltaAttention", "attention", ("CUBE_OFFLOAD_CANDIDATE",), ("chunk", "kkt", "delta", "recurrence", "cube")),
        ("Conv2D", "matmul_conv", ("CUBE_OFFLOAD_CANDIDATE",), ("conv", "im2col", "cube", "gemm", "l1")),
        ("SwiGlu", "elementwise", ("HBM_BW_OR_TAIL_SPLIT", "LAUNCH_TAX_BOUND"), ("swiglu", "normal_fv", "l2", "subwave", "ub")),
    ]

    retriever = TangoHGRRetriever(kir_kb=kir_kb, lessons_ledger=lessons_ledger)

    def _hit(atom: KnowledgeAtomIR, expected_kws: Tuple[str, ...]) -> bool:
        blob = " ".join(
            [
                atom.atom_id,
                atom.title,
                str(atom.provenance.get("history_group", "")),
                str(atom.provenance.get("category_path", "")),
                " ".join(str(x) for x in atom.provenance.get("target_ops", [])),
                " ".join(atom.canonical_transforms),
                atom.principle_summary,
            ]
        ).lower()
        return any(kw in blob for kw in expected_kws)

    def _div(atoms: List[KnowledgeAtomIR]) -> float:
        if len(atoms) < 2:
            return 1.0
        ps = [1.0 - _transform_jaccard(atoms[i], atoms[j]) for i in range(len(atoms)) for j in range(i + 1, len(atoms))]
        return sum(ps) / len(ps)

    hgr_hits = 0
    ucb_hits = 0
    hgr_divs: List[float] = []
    ucb_divs: List[float] = []
    hgr_lat: List[float] = []
    ucb_lat: List[float] = []
    hgr_ll_unique: Set[str] = set()
    ucb_ll_unique: Set[str] = set()
    details: List[Dict[str, Any]] = []

    for op, arch_type, bns, exp_kws in cases:
        # Legacy UCB
        t0 = time.perf_counter()
        ucb_res = kir_kb.query(archetype=arch_type, bottlenecks=bns, arch_id="950DT", top_k=3, op_name=op)
        ucb_lat.append((time.perf_counter() - t0) * 1000.0)
        ucb_atoms = [a for _, a in ucb_res]
        u_h = sum(1 for a in ucb_atoms if _hit(a, exp_kws))
        ucb_hits += u_h
        ucb_divs.append(_div(ucb_atoms))
        for l in lessons_ledger.query_for_archetype(arch_type, limit=2):
            ucb_ll_unique.add(l.lesson_id)

        # Tango-HGR
        bundle = retriever.retrieve(
            RetrievalQuery(op_name=op, archetype=arch_type, bottlenecks=bns, arch_id="950DT"),
            top_k=3,
            lesson_limit=2,
        )
        hgr_lat.append(bundle.latency_ms)
        hgr_atoms = [r.atom for r in bundle.results]
        h_h = sum(1 for a in hgr_atoms if _hit(a, exp_kws))
        hgr_hits += h_h
        hgr_divs.append(bundle.transform_diversity)
        for l in bundle.bound_lessons:
            hgr_ll_unique.add(l.lesson_id)

        details.append({
            "op": op,
            "ucb_p3": round(u_h / 3.0, 2),
            "hgr_p3": round(h_h / 3.0, 2),
            "hgr_top3": [a.atom_id for a in hgr_atoms],
            "hgr_lessons": [l.lesson_id for l in bundle.bound_lessons],
            "latency_ms": bundle.latency_ms,
        })

    total_slots = len(cases) * 3
    return {
        "total_cases": len(cases),
        "kir_pool_size": len(kir_kb),
        "legacy_ucb": {
            "precision_at_3": round(ucb_hits / total_slots, 4),
            "mean_diversity": round(sum(ucb_divs) / len(ucb_divs), 4),
            "distinct_lessons_bound": len(ucb_ll_unique),
            "mean_latency_ms": round(sum(ucb_lat) / len(ucb_lat), 2),
        },
        "tango_hgr": {
            "precision_at_3": round(hgr_hits / total_slots, 4),
            "mean_diversity": round(sum(hgr_divs) / len(hgr_divs), 4),
            "distinct_lessons_bound": len(hgr_ll_unique),
            "mean_latency_ms": round(sum(hgr_lat) / len(hgr_lat), 2),
        },
        "cases": details,
    }
