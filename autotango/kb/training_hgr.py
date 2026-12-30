"""Training-level 4-Channel Tango-HGR (BM25F + 950DT HW Cosine + Bucket UCB + Cross-Layer Coupling + MMR + Mandatory LL-TRAIN Guards)."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

from autotango.kb.governance import MATURITY_WEIGHTS
from autotango.kb.kir import KIRKnowledgeBase
from autotango.kb.retriever import (
    RetrievalQuery,
    TangoHGRRetriever,
    _cosine,
    _hw_feature_vector,
    tokenize_ascend,
)
from autotango.training.contracts import (
    Atom,
    Hit,
    Lesson,
    Posterior,
    Query,
    Retrieval,
)
from autotango.training.ports import RunContext

_SERVING_FRAMEWORKS: Set[str] = {"vllm_ascend", "sglang", "serving", "openpangu_infer", "openpangu_serving"}
_RL_FRAMEWORKS: Set[str] = {"verl", "mindspeed_rl", "rl", "openpangu_rl"}
_TRAIN_FRAMEWORKS: Set[str] = {"mindspeed", "torchtitan_npu", "hccl", "openpangu_train"}
_STRICT_STACK_REV_REPOS: Set[str] = {"mindspeed", "torchtitan_npu", "hccl"}

_TRAIN_PROFILES: Set[str] = {"ms_v3_moe", "ms_v3_moe_survey36", "tt_v4_graph", "openpangu_950_supernode"}
_SERVING_PROFILES: Set[str] = {"vllm_ascend_910b2", "sglang_910b2"}
_RL_PROFILES: Set[str] = {"verl_910b2_rl", "mindspeed_rl_910b2", "verl_910b_rl", "msrl_950dt_rl"}

_TRAINING_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "incast": ("skew", "alltoall", "alltoallv", "ep", "hccl", "buffer", "adaptive", "hd", "deepep"),
    "skew": ("incast", "alltoallv", "deepep", "routing", "ep", "async", "permute"),
    "oom": ("hbm", "pressure", "recompute", "selective", "fsdp2", "virtual", "optimizer", "swap"),
    "hbm": ("memory", "recompute", "fsdp2", "optimizer", "activation", "replication"),
    "bubble": ("pp", "pipeline", "dualpipev", "1f1b", "dw", "detach"),
    "overlap": ("comm", "exposed", "moe", "auto", "fixed", "inductor", "aiv", "ccu"),
    "contention": ("aiv", "ccu", "sched", "offload", "vector", "stall"),
    "megakernel": ("hmc", "mega", "moe", "fuse", "launch"),
    "rope": ("rotary", "cos", "sin", "cache", "zero", "copy", "pass"),
    "foreach": ("grad", "clip", "scale", "inplace", "mul"),
    "vocab": ("cross", "entropy", "npu", "loss", "log", "softmax"),
    "gc": ("collect", "manual", "cyclic", "jitter", "straggler"),
    "zstd": ("checkpoint", "codec", "byte", "shuffle", "open", "build"),
    # Serving terms
    "radix": ("prefix", "cache", "tree", "lpm", "page", "bypass"),
    "aclgraph": ("npugraph", "piecewise", "capture", "bucketing", "static"),
    "offload": ("cpu", "pinned", "swap", "async", "numa", "hicache", "kv"),
    "hicache": ("offload", "kv", "host", "tier", "prefetch", "radix", "lmcache"),
    "lmcache": ("hicache", "kv", "offload", "connector", "prefix", "transfer"),
    "hisparse": ("sparse", "kv", "attention", "index", "topk", "page"),
    "kvpp": ("kv", "pipeline", "chunked", "prefill", "handoff"),
    "quant": ("w8a8", "w4a8", "w8a16", "mxfp8", "int8", "fp8", "dequant"),
    "w8a8": ("quant", "int8", "dynamic", "grouped", "gemm", "smoothquant"),
    "w4a8": ("quant", "int4", "int8", "group", "moe", "gemm"),
    "w8a16": ("quant", "int8", "weight", "decode", "dequant", "gemm"),
    "pd": ("disaggregation", "prefill", "decode", "kv", "transfer", "mooncake"),
    "mooncake": ("pd", "kv", "transfer", "rdma", "roce", "hccs", "urma"),
    "epd": ("encoder", "prefill", "decode", "disaggregation", "multimodal"),
    "speculative": ("mtp", "eagle", "ngram", "draft", "verify", "rollback"),
    "npugraph": ("aclgraph", "torchair", "piecewise", "capture", "bucketing", "static"),
    "lora": ("adapter", "punica", "sgmv", "bgmv", "multi", "rank"),
    "invariant": ("batch", "deterministic", "reproducible", "audit", "continuity"),
    "pcp": ("prefill", "context", "parallel", "ulysses", "ring", "kv"),
    "dcp": ("decode", "context", "parallel", "kv", "allgather", "paged"),
    # RL terms
    "dapo": ("grpo", "clip", "dynamic", "sampling", "token", "overlong"),
    "grpo": ("rlvr", "group", "advantage", "kl", "logprob", "rmpad", "rollout"),
    "ppo": ("actor", "critic", "gae", "ref", "reward", "clip", "rollout"),
    "rloo": ("leave", "one", "out", "baseline", "advantage", "rl"),
    "refit": ("reshard", "weight", "sync", "transfer", "hccl", "ipc", "hybrid"),
    "resident": ("worker", "ray", "objstore", "bypass", "persistent", "zero", "pickle"),
    "zero2": ("shard", "bucket", "optimizer", "reduce", "scatter", "allgather", "adamw"),
    "six_bucket": ("bucket", "weight", "transfer", "hccl", "ipc", "policy"),
    "rollout": ("vllm", "sglang", "decode", "trajectory", "lpt", "generation"),
    "eplb": ("expert", "load", "balance", "domain", "shift", "hot", "replica"),
    "sandbox": ("verifier", "reward", "tool", "execution", "async", "env"),
    "multi_turn": ("turn", "trajectory", "conversation", "prefix", "mask", "tool"),
    "sleep": ("wake", "level1", "allocator", "release", "kv", "colocated"),
    "wake": ("sleep", "flush", "prefix", "rebind", "weight", "sync"),
    "swap": ("offload", "pinned", "cpu", "optimizer", "activation", "hbm"),
    "deterministic": ("seed", "reproducible", "rne", "fp32", "invariant", "msprobe"),
    "msprobe": ("deterministic", "dump", "precision", "overflow", "audit", "numeric"),
    # Pre-training terms
    "muon": ("newton", "schulz", "orthogonal", "optimizer", "momentum"),
    "ulysses": ("context", "parallel", "alltoall", "sequence", "sp", "cp"),
    "kvallgather": ("cp", "context", "allgather", "kv", "ring", "attention"),
    "vpp": ("interleaved", "virtual", "pipeline", "chunks", "pp", "schedule"),
    "anticipatory": ("routing", "prefetch", "moe", "lookahead", "rollback"),
    "aiqos": ("qos", "bandwidth", "traffic", "priority", "hccs", "roce"),
    "gloo": ("cpu", "control", "group", "barrier", "bootstrap", "host"),
    "torchft": ("fault", "tolerance", "replica", "recover", "quorum", "step"),
    "sdc": ("silent", "data", "corruption", "checksum", "nan", "msprobe"),
    "affinity": ("numa", "cpu", "bind", "kunpeng", "core", "pcie"),
    "yarn": ("rope", "rotary", "context", "scaling", "extrapolation", "mscale"),
    # openPangu full-stack terms (Training / Serving / GenRec / RL / Sandbox / Op)
    "lego": ("schedulebridge", "hetero", "bridge", "encoder", "lcm", "swap", "omni"),
    "lego_hetero_parallel": ("lego", "schedulebridge", "hetero", "bridge", "lcm"),
    "schedulebridge": ("lego", "hetero", "forward", "backward", "bridge", "lcm"),
    "hyper_fsdp": ("hyperparallel", "hsdp", "fsdp2", "raggedshard", "prefetch", "shard"),
    "hyperparallel": ("hyper", "fsdp", "hsdp", "raggedshard", "dcp", "prefetch"),
    "fusionpool": ("fusioncomm", "mooncake", "storeledger", "allgatherv", "ddr", "pool", "kv"),
    "fusionpool_kv": ("fusionpool", "fusioncomm", "mooncake", "storeledger", "allgatherv"),
    "omni_proxy": ("proxy", "apc", "work", "aware", "credit", "prefix", "bpe"),
    "flexmoe": ("tbo", "felixcp", "alltoall", "quantized", "gather1", "gather2", "part1", "part2", "16384", "800us", "hixl"),
    "flexmoe_two_wave": ("flexmoe", "tbo", "felixcp", "alltoall", "quantized", "gather1", "gather2", "part1", "part2", "16384", "hixl"),
    "w4a8c8": ("mixed", "precision", "int8", "dsa", "w4a8", "optiquant", "swa"),
    "genrec": ("sid", "beam", "search", "liteattention", "litescheduler", "litecache", "litetransfer", "jagged"),
    "genrec_beam_search": ("genrec", "sid", "beam", "liteattention"),
    "bulk_tail": ("heterogeneous", "pd", "bulk", "tail", "fast", "lane", "route", "lpt"),
    "bulk_tail_pool": ("bulk", "tail", "heterogeneous", "pd", "pools", "fast", "lane"),
    "asyncflow": ("staleness", "tq", "flexfetch", "placement", "version", "async"),
    "flexfetch": ("multiversion", "checkpoint", "asyncflow", "refit", "hccl", "version"),
    "oversubscription": ("sandbox", "shared", "binding", "codeagent", "npu", "card", "trusted"),
    "npu_sandbox_oversubscription": ("oversubscription", "sandbox", "shared", "binding", "codeagent"),
    "grouped_sfa": ("pangu", "sparse", "flash", "attention", "pioneer", "dedup", "nz", "gather", "shared", "topk"),
    "indexer": ("lightning", "pangu", "cube", "offload", "l0c2l1", "pruning", "topk", "dsa"),
    "pangu_indexer": ("lightning", "indexer", "cube", "offload", "l0c2l1", "pruning", "topk"),
    "mhc": ("mega", "3bf16", "cascade", "sinkhorn", "manifold", "hyper", "connection", "dsv4"),
    "pangu_mhc": ("mhc", "mega", "3bf16", "cascade", "sinkhorn", "dsv4"),
    "megamoe": ("hmc", "fused", "routed", "megakernel", "moe", "mxfp8"),
    "engram": ("pypto", "d1shard", "gated", "memory", "proj", "gate", "owner"),
    "pangu": ("openpangu", "a3", "superpod", "ascend950", "dsa", "mhc", "mome"),
    "urma": ("moonep", "poison", "dcci", "one", "sided", "prefetch", "reduce"),
    "mxfp4": ("qat", "e2m1", "block32", "routed", "expert", "ste", "mxfp8"),
    "ccu_ms": ("ccu", "ccu_sched", "aicpu_ts", "hccl_op_expansion_mode", "ep", "tp"),
    "aicpu_ts": ("ccu", "ccu_sched", "ccu_ms", "hccl_op_expansion_mode", "ai_cpu"),
    "kv_cp": ("kvallgather", "use_balance_kv", "head_tail", "512k", "context", "parallel"),
    "l0c_ub": ("l0c", "ub", "q_l0a", "k_double_buffer", "compare_select", "indexer", "dsa", "mhc"),
    "compare_select": ("dynamic_threshold", "pruning", "topk2048", "l0c_ub", "indexer", "dsa"),
    "mindio": ("ttp", "step_recovery", "hbm_uce", "elastic_training", "arf", "tftbackup", "ha"),
    "uce": ("mindio", "hbm_uce", "step_recovery", "ttp", "in_process_retry", "arf"),
    "step_recovery": ("mindio", "ttp", "hbm_uce", "elastic_training", "tftbackup"),
}

_TRAIN_HW_AXES: Tuple[Tuple[str, ...], ...] = (
    ("clos", "cross", "plane", "hierarchical", "netlayer", "fullmesh", "ring", "hd"),
    ("aiv", "ccu", "sched", "contention", "vector", "stall", "offload", "foreach", "rope", "gc"),
    ("hbm", "oom", "recompute", "fsdp", "fsdp2", "swap", "virtual", "replication", "inplace", "zstd"),
    ("ep", "alltoall", "alltoallv", "incast", "skew", "deepep", "moonep", "routing", "buffer", "urma"),
    ("mc2", "hmc", "megakernel", "mega", "fuse", "grouped", "gemm", "launch", "ascendc", "tilelang", "vocab", "megamoe"),
    ("pp", "bubble", "dualpipev", "pipeline", "detach", "accum", "micro", "bucketing", "lego", "schedulebridge"),
    (
        "aclgraph", "piecewise", "npugraph", "radix", "hicache", "lmcache", "hisparse",
        "kvpp", "w8a8", "w4a8", "w8a16", "w4a8c8", "mooncake", "epd", "speculative", "lora", "pcp", "dcp",
        "fusionpool", "omni_proxy", "flexmoe", "genrec",
    ),
    (
        "verl", "mindspeed_rl", "grpo", "ppo", "dapo", "rloo", "refit", "resident",
        "zero2", "rollout", "sleep", "wake", "sandbox", "eplb", "multi_turn", "is_corr",
        "bulk_tail", "asyncflow", "flexfetch", "oversubscription",
    ),
    (
        "torchft", "sdc", "deterministic", "aiqos", "gloo", "ulysses", "kvallgather",
        "muon", "anticipatory", "affinity", "msprobe", "hyper_fsdp", "grouped_sfa",
        "indexer", "mhc", "engram", "pangu", "mxfp4", "kv_cp", "ccu_ms", "l0c_ub", "mindio", "uce",
    ),
)


def _expand_training_tokens(texts: Sequence[str]) -> List[str]:
    joined = " ".join(t for t in texts if t)
    base = tokenize_ascend(joined, expand_synonyms=True)
    raw_snake = [tok for tok in re.findall(r"[a-z0-9_]+", joined.lower()) if "_" in tok]
    out = list(base)
    seen = set(base)
    for tok in [*base, *raw_snake]:
        for syn in _TRAINING_SYNONYMS.get(tok, ()):
            if syn not in seen:
                out.append(syn)
                seen.add(syn)
    return out


def _train_hw_vec(tokens: Sequence[str]) -> Tuple[float, ...]:
    op_vec = _hw_feature_vector(tokens)
    joined = " " + " ".join(tokens) + " "
    tr_raw: List[float] = []
    for kws in _TRAIN_HW_AXES:
        hits = sum(
            1.0
            for kw in kws
            if (f" {kw} " in joined or kw in joined or f" {kw.replace('_', ' ')} " in joined)
        )
        tr_raw.append(math.log1p(hits))
    combined = list(op_vec) + tr_raw
    norm = math.sqrt(sum(v * v for v in combined))
    if norm <= 1e-9:
        return tuple(0.0 for _ in combined)
    return tuple(v / norm for v in combined)


def _edit_jaccard(a: Atom, b: Atom) -> float:
    sa = {(e.field, repr(e.after)) for e in a.edits} | {e.field for e in a.edits}
    sb = {(e.field, repr(e.after)) for e in b.edits} | {e.field for e in b.edits}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _clamp_posterior_maturity(post: Posterior) -> str:
    """Enforce LL-TRAIN-004: V0/V1 virtual observations never exceed L1_PATTERN."""
    mat = post.maturity
    if post.level in ("V0", "V1") or not post.receipt_ids:
        if mat in ("L2_DRAFT", "L3_VALIDATED", "L4_STANDARD"):
            return "L1_PATTERN" if post.trials >= 2 else "L0_EPISODE"
    if mat not in MATURITY_WEIGHTS:
        if post.level in ("V2", "V3") and post.receipt_ids:
            win_rate = post.wins / max(1, post.trials)
            if post.trials >= 12 and win_rate >= 0.90:
                return "L4_STANDARD"
            if post.trials >= 6 and win_rate >= 0.80:
                return "L3_VALIDATED"
            if post.trials >= 3 and win_rate >= 0.60:
                return "L2_DRAFT"
        return "L1_PATTERN" if post.trials >= 2 else "L0_EPISODE"
    return mat


class TrainingHGR:
    """4-Channel Training Hybrid Graph-Bandit Retriever with KIR leaf delegation and mandatory LL-TRAIN guards."""

    K1 = 1.4
    B = 0.65
    FIELD_WEIGHTS: Dict[str, float] = {
        "triggers": 3.8,
        "edits": 2.8,
        "meta": 1.6,
    }

    def __init__(
        self,
        atoms: Optional[Sequence[Atom]] = None,
        lessons: Optional[Sequence[Lesson]] = None,
        kir: Optional[KIRKnowledgeBase] = None,
    ) -> None:
        if atoms is None:
            from autotango.kb.training_ingestor import TrainingIngestor

            atoms = TrainingIngestor().ingest(None)
        if lessons is None:
            from autotango.kb.training_ingestor import load_lessons

            lessons = load_lessons()

        self._atoms: Dict[str, Atom] = {}
        self._atom_order: List[str] = []
        for a in atoms:
            if a.atom_id not in self._atoms:
                self._atoms[a.atom_id] = a
                self._atom_order.append(a.atom_id)

        self._lessons: List[Lesson] = list(lessons)
        if kir is not None:
            self._kir = kir
        else:
            self._kir = KIRKnowledgeBase()
            if any(
                kid.startswith("KIR-ASCEND-INFRA-")
                for a in self._atoms.values()
                for kid in a.kir_ids
            ):
                from autotango.kb.ascend_infra_top_ingestor import build_ascend_infra_kir_atoms

                for k_atom in build_ascend_infra_kir_atoms():
                    self._kir.register(k_atom)
            if any(
                kid.startswith("KIR-PANGU-OP-")
                for a in self._atoms.values()
                for kid in a.kir_ids
            ):
                from autotango.kb.openpangu_infra_ingestor import build_openpangu_kir_atoms

                for k_atom in build_openpangu_kir_atoms():
                    self._kir.register(k_atom)
        self._kir_retriever = TangoHGRRetriever(self._kir)
        # Keyed by (atom_id, scope_id, level) to keep virtual V1 and NPU V2/V3 strictly isolated
        self._posteriors: Dict[Tuple[str, str, str], Posterior] = {}

        self._doc_fields: Dict[str, Dict[str, Counter]] = {}
        self._doc_len: Dict[str, float] = {}
        self._doc_hw_vec: Dict[str, Tuple[float, ...]] = {}
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0
        self._adj: Dict[str, Set[str]] = {}
        self._excludes: Dict[str, Set[str]] = {}
        self._atom_to_lessons: Dict[str, List[Lesson]] = {}
        self._rebuild_index()

    def refresh(self, atoms: Sequence[Atom], stats: Sequence[Posterior]) -> None:
        """Idempotently merge atoms and update posterior statistics without wiping existing stats."""
        changed_atoms = False
        for a in atoms:
            prev = self._atoms.get(a.atom_id)
            if prev is None:
                self._atoms[a.atom_id] = a
                self._atom_order.append(a.atom_id)
                changed_atoms = True
            elif prev != a:
                self._atoms[a.atom_id] = a
                changed_atoms = True

        for st in stats:
            key = (st.atom_id, st.scope_id, st.level)
            self._posteriors[key] = st

        if changed_atoms:
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._doc_fields.clear()
        self._doc_len.clear()
        self._doc_hw_vec.clear()
        self._df.clear()
        self._adj = {aid: set() for aid in self._atom_order}
        self._excludes = {aid: set() for aid in self._atom_order}
        self._atom_to_lessons = {aid: [] for aid in self._atom_order}

        total_dl = 0.0
        for aid in self._atom_order:
            atom = self._atoms[aid]
            f_trig = Counter(
                tokenize_ascend(
                    " ".join([atom.atom_id, atom.layer, *atom.applies, *atom.triggers]),
                    expand_synonyms=False,
                )
            )
            f_edit = Counter(
                tokenize_ascend(
                    " ".join(f"{e.field} {e.after}" for e in atom.edits),
                    expand_synonyms=False,
                )
            )
            f_meta = Counter(
                tokenize_ascend(
                    " ".join(
                        [
                            *atom.guards,
                            *atom.kir_ids,
                            *(f"{s.repo} {s.path} {s.symbol}" for s in atom.sources),
                        ]
                    ),
                    expand_synonyms=False,
                )
            )
            self._doc_fields[aid] = {
                "triggers": f_trig,
                "edits": f_edit,
                "meta": f_meta,
            }
            w_len = (
                sum(f_trig.values()) * self.FIELD_WEIGHTS["triggers"]
                + sum(f_edit.values()) * self.FIELD_WEIGHTS["edits"]
                + sum(f_meta.values()) * self.FIELD_WEIGHTS["meta"]
            )
            self._doc_len[aid] = max(1.0, w_len)
            total_dl += self._doc_len[aid]

            vocab = set(f_trig) | set(f_edit) | set(f_meta)
            for term in vocab:
                self._df[term] += 1
            self._doc_hw_vec[aid] = _train_hw_vec(list(vocab))

        if self._atom_order:
            self._avg_dl = max(1.0, total_dl / len(self._atom_order))

        # Cross-layer link graph (undirected coupling over non-excludes edges; excludes tracked separately)
        for aid in self._atom_order:
            atom = self._atoms[aid]
            for link in atom.links:
                u, v = link.src, link.dst
                if u in self._atoms and v in self._atoms and u != v:
                    if link.kind == "excludes":
                        self._excludes[u].add(v)
                        self._excludes[v].add(u)
                    else:
                        self._adj[u].add(v)
                        self._adj[v].add(u)

        # Bind validated LL-TRAIN / LL-GPU2ASCEND / LL-RL / LL-SERVING / LL-ASCEND-INFRA lessons to atoms
        for lesson in self._lessons:
            if lesson.status != "validated":
                continue
            for aid in self._atom_order:
                atom = self._atoms[aid]
                if aid in lesson.atom_ids or (
                    lesson.guard in atom.guards
                    and lesson.lesson_id.startswith("LL-TRAIN-")
                    and not aid.startswith(
                        ("ATOM-GPU2ASCEND-", "ATOM-ASCEND-INFRA-", "ATOM-SERVING-", "ATOM-RL-", "ATOM-PANGU-")
                    )
                ):
                    if lesson not in self._atom_to_lessons[aid]:
                        self._atom_to_lessons[aid].append(lesson)

    def _bm25f(self, aid: str, q_terms: Sequence[str], n_docs: int) -> float:
        flds = self._doc_fields.get(aid)
        if not flds or not q_terms:
            return 0.0
        dl = self._doc_len[aid]
        denom_norm = 1.0 - self.B + self.B * (dl / self._avg_dl)
        score = 0.0
        for term in q_terms:
            tf_w = (
                flds["triggers"].get(term, 0) * self.FIELD_WEIGHTS["triggers"]
                + flds["edits"].get(term, 0) * self.FIELD_WEIGHTS["edits"]
                + flds["meta"].get(term, 0) * self.FIELD_WEIGHTS["meta"]
            )
            if tf_w <= 0.0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            score += idf * ((tf_w * (self.K1 + 1.0)) / (tf_w + self.K1 * denom_norm))
        return score

    @staticmethod
    def _bare_catalogue_codes(query: Query) -> Set[str]:
        if query.signals or query.layer is not None or not query.terms:
            return set()
        codes = {t.upper() for t in query.terms if re.fullmatch(r"[TRStrs][0-9]{2}", t)}
        if not codes:
            return set()
        explicit = set(tokenize_ascend(" ".join(query.terms), expand_synonyms=False))
        if explicit == {c.lower() for c in codes}:
            return codes
        return set()

    def _is_compatible(self, atom: Atom, query: Query, ctx: RunContext, dead_set: Set[str]) -> bool:
        # Hard taboo / dead-end check
        if ("revoked_numeric_failure" in atom.negatives
                or (ctx.backend == "npu" and "partition.virtual" in atom.applies)):
            return False
        if atom.atom_id in dead_set:
            return False
        if any(f"hard:{neg}" in dead_set for neg in atom.negatives):
            return False

        applies = set(atom.applies)
        caps_set = set(ctx.profile.capabilities)
        bare_codes = self._bare_catalogue_codes(query)
        train_task_codes = {
            t.upper() for t in query.terms if re.fullmatch(r"[Tt]0[1-6]", t)
        }
        is_catalogue_lookup = (
            (bool(bare_codes) and query.framework == "mindspeed" and bool(bare_codes & applies))
            or (query.framework in _TRAIN_FRAMEWORKS and bool(train_task_codes & applies))
        ) and atom.atom_id.startswith("ATOM-GPU2ASCEND-")
        is_direct_id_lookup = (
            len(query.terms) == 1
            and query.terms[0] == atom.atom_id
            and atom.atom_id.startswith("ATOM-GPU2ASCEND-")
        )

        # Strict phase isolation across Pre-Training, Serving, and RL
        if not (is_catalogue_lookup or is_direct_id_lookup):
            if query.framework in _TRAIN_FRAMEWORKS:
                if atom.atom_id.startswith((
                    "ATOM-SERVING-",
                    "ATOM-RL-",
                    "ATOM-GPU2ASCEND-SERVE-",
                    "ATOM-GPU2ASCEND-RL-",
                    "ATOM-PANGU-SERVE-",
                    "ATOM-PANGU-RL-",
                )):
                    return False
            elif query.framework in _SERVING_FRAMEWORKS:
                if atom.atom_id.startswith((
                    "ATOM-RL-",
                    "ATOM-GPU2ASCEND-RL-",
                    "ATOM-TRAIN-",
                    "ATOM-MS-",
                    "ATOM-TT-",
                    "ATOM-COMM-",
                    "ATOM-SCHED-",
                    "ATOM-KIR-",
                    "ATOM-ASCEND-INFRA-",
                    "ATOM-GPU2ASCEND-MCORE-",
                    "ATOM-GPU2ASCEND-TITAN-",
                    "ATOM-GPU2ASCEND-ZEROPP-",
                    "FSIR-SRC-",
                    "FSIR-RSI-",
                    "ATOM-PANGU-TRAIN-",
                    "ATOM-PANGU-RL-",
                )):
                    return False
            elif query.framework in _RL_FRAMEWORKS:
                if atom.atom_id.startswith((
                    "ATOM-SERVING-",
                    "ATOM-GPU2ASCEND-SERVE-",
                    "ATOM-TRAIN-",
                    "ATOM-MS-",
                    "ATOM-TT-",
                    "ATOM-COMM-",
                    "ATOM-SCHED-",
                    "ATOM-KIR-",
                    "ATOM-ASCEND-INFRA-",
                    "ATOM-GPU2ASCEND-MCORE-",
                    "ATOM-GPU2ASCEND-ZEROPP-",
                    "FSIR-SRC-",
                    "FSIR-RSI-",
                    "ATOM-PANGU-TRAIN-",
                    "ATOM-PANGU-SERVE-",
                )):
                    return False

        # Framework & profile applicability: only fall back to ctx.profile.id when
        # query.framework is unset or matches ctx.profile's declared framework capability,
        # preventing training-only atoms from polluting explicit Serving/RL framework queries.
        profile_fws = {c.split(".", 1)[1] for c in caps_set if c.startswith("framework.")}
        ctx_profile_match = (
            (not query.framework or f"framework.{query.framework}" in caps_set)
            and ctx.profile.id in applies
        )
        fw_aliases: Set[str] = {query.framework} if query.framework else set(profile_fws)
        if query.framework == "serving":
            fw_aliases |= {"vllm_ascend", "sglang", "openpangu_infer", "openpangu_serving"}
        elif query.framework in ("openpangu_infer", "openpangu_serving"):
            fw_aliases |= {"openpangu_infer", "openpangu_serving"}
        elif query.framework == "rl":
            fw_aliases |= {"verl", "mindspeed_rl", "openpangu_rl"}

        foreign_profiles: Set[str] = set()
        if query.framework in _SERVING_FRAMEWORKS:
            foreign_profiles = _TRAIN_PROFILES | _RL_PROFILES
        elif query.framework in _RL_FRAMEWORKS:
            foreign_profiles = _TRAIN_PROFILES | _SERVING_PROFILES
        elif query.framework in _TRAIN_FRAMEWORKS:
            foreign_profiles = _SERVING_PROFILES | _RL_PROFILES

        query_profile_match = (
            bool(query.profile)
            and query.profile not in foreign_profiles
            and query.profile in applies
        )

        if applies and not (
            is_catalogue_lookup
            or is_direct_id_lookup
            or "all" in applies
            or bool(fw_aliases & applies)
            or query_profile_match
            or ctx_profile_match
        ):
            return False

        # Source revision check: only enforce when ctx.profile owns the active framework
        # and src.repo is a strict pinned pre-training/comm stack.
        if (
            query.framework
            and f"framework.{query.framework}" in caps_set
            and ctx.profile.stack_rev
        ):
            for src in atom.sources:
                if (
                    src.repo == query.framework
                    and src.repo in _STRICT_STACK_REV_REPOS
                    and src.revision != ctx.profile.stack_rev
                ):
                    return False

        # Profile capability check (enforced when ctx.profile owns query.framework)
        owns_framework = (
            not query.framework
            or not profile_fws
            or f"framework.{query.framework}" in caps_set
        )
        if caps_set and owns_framework and not atom.atom_id.startswith("ATOM-PANGU-OP-"):
            for ed in atom.edits:
                if ed.field.startswith("options.") and ed.after is True:
                    opt_name = ed.field.split(".", 1)[1]
                    if f"opt.{opt_name}" not in caps_set:
                        return False
                elif ed.field == "comm.dispatcher" and isinstance(ed.after, str):
                    if f"comm.{ed.after}" not in caps_set:
                        return False
                elif ed.field == "sched.schedule" and isinstance(ed.after, str):
                    if f"sched.{ed.after}" not in caps_set:
                        return False
                elif ed.field == "graph.mode" and isinstance(ed.after, str):
                    if f"graph.{ed.after}" not in caps_set:
                        return False
                elif ed.field == "parallel.fsdp" and isinstance(ed.after, str):
                    if f"fsdp.{ed.after}" not in caps_set:
                        return False
        return True

    def _resolve_posterior(self, atom: Atom, query: Query, ctx: RunContext) -> Tuple[int, int, str]:
        """Select posterior in matching evidence bucket; NPU V2/V3 isolated from virtual V1."""
        target_levels = ("V3", "V2") if ctx.backend == "npu" else ("V3", "V2", "V1")
        scopes = (ctx.context_id, query.framework + "." + query.profile, ctx.profile.id, query.profile, query.framework, "global")
        for lvl in target_levels:
            for sc in scopes:
                post = self._posteriors.get((atom.atom_id, sc, lvl))
                if post is not None:
                    mat = _clamp_posterior_maturity(post)
                    return max(1, post.trials), post.wins, mat
        # Curated source-verified seed prior (L2_DRAFT per §7.2 table)
        if atom.atom_id.startswith(("FSIR-RSI-", "FSIR-SRC-")):
            return 1, 0, "L0_EPISODE"
        default_mat = "L2_DRAFT" if atom.sources else "L0_EPISODE"
        return 2, 1, default_mat

    def retrieve(self, query: Query, ctx: RunContext) -> Retrieval:
        t0 = time.perf_counter_ns()
        dead_set = set(query.dead_ends)
        signal_set = set(query.signals)
        dead_tokens = set(tokenize_ascend(" ".join(query.dead_ends), expand_synonyms=False))

        # All framework-compatible atoms (across all layers, used for cross-layer coupling anchors)
        all_compat: List[Atom] = [
            self._atoms[aid]
            for aid in self._atom_order
            if self._is_compatible(self._atoms[aid], query, ctx, dead_set)
        ]

        # Scope dense pretraining explicitly. Keep guards from the unfiltered
        # pool and never infer dense semantics from hardware alone.
        dense = (ctx.profile.arch.lower() in ("ascend910b2", "910b2") and
                 bool((signal_set | set(query.terms)) & {"T01", "T02", "T03", "T04", "T06", "dense_pretrain"}))

        # Layer-filtered candidate pool
        pool: List[Atom] = [
            a for a in all_compat if (query.layer is None or a.layer == query.layer)
        ]

        q_terms = _expand_training_tokens([query.layer or "", *query.terms, *query.signals])
        if "hbm_oom_projected" in signal_set:
            q_terms.extend(("recompute", "selective", "chunk_loss", "hbm", "oom"))
        q_term_set = set(q_terms)
        q_hw = _train_hw_vec(q_terms)

        # Collect phase-scoped mandatory guards independently of top_k truncation!
        bare_codes = self._bare_catalogue_codes(query)
        is_special_catalogue = (
            query.framework == "mindspeed"
            and (
                bool(bare_codes & {*(f"R{i:02d}" for i in range(1, 6)), *(f"S{i:02d}" for i in range(1, 14)), "T05"})
                or (
                    len(query.terms) == 1
                    and query.terms[0].startswith(("ATOM-GPU2ASCEND-RL-", "ATOM-GPU2ASCEND-SERVE-"))
                )
            )
        )
        pool_ids = {a.atom_id for a in pool}

        def _guard_allowed(guard_id: str, from_pool_atom: bool = False) -> bool:
            if query.framework in _TRAIN_FRAMEWORKS and not is_special_catalogue:
                return not guard_id.startswith((
                    "guard_serving_",
                    "guard_rl_",
                    "guard_pangu_serve_",
                    "guard_pangu_rl_",
                ))
            if query.framework in _SERVING_FRAMEWORKS:
                if guard_id.startswith((
                    "guard_ms_",
                    "guard_tt_",
                    "guard_infra_",
                    "guard_pangu_train_",
                    "guard_pangu_rl_",
                )):
                    return False
                if guard_id.startswith(("guard_rl_", "guard_pangu_op_")) and not from_pool_atom:
                    return False
                return True
            if query.framework in _RL_FRAMEWORKS:
                return not guard_id.startswith((
                    "guard_serving_",
                    "guard_ms_",
                    "guard_tt_",
                    "guard_infra_",
                    "guard_pangu_train_",
                    "guard_pangu_serve_",
                    "guard_pangu_op_",
                ))
            return True

        mandatory_guards: Set[str] = set()
        for a in pool:
            for g in a.guards:
                if _guard_allowed(g, from_pool_atom=True):
                    mandatory_guards.add(g)
            for bound_lesson in self._atom_to_lessons.get(a.atom_id, []):
                if _guard_allowed(bound_lesson.guard, from_pool_atom=True):
                    mandatory_guards.add(bound_lesson.guard)

        for lesson in self._lessons:
            if lesson.status != "validated":
                continue
            intersects_pool = any(aid in pool_ids for aid in lesson.atom_ids)
            if not _guard_allowed(lesson.guard, from_pool_atom=intersects_pool):
                continue
            l_toks = set(
                tokenize_ascend(
                    f"{lesson.pitfall} {lesson.trigger_condition} {lesson.guard} {lesson.source.repo}",
                    expand_synonyms=False,
                )
            )
            term_overlap = not q_term_set or bool(l_toks & q_term_set)
            if query.framework in _TRAIN_FRAMEWORKS and not is_special_catalogue:
                if lesson.lesson_id.startswith((
                    "LL-TRAIN-",
                    "LL-GPU2ASCEND-",
                    "LL-ASCEND-INFRA-",
                    "LL-PANGU-TRAIN-",
                    "LL-PANGU-OP-",
                )) and (
                    intersects_pool
                    or (
                        lesson.source.repo in (
                            query.framework,
                            "hccl",
                            "autotango",
                            "ascendinfrabench",
                            "openpangu_training",
                            "openpangu_op",
                        )
                        and term_overlap
                    )
                ):
                    mandatory_guards.add(lesson.guard)
            elif query.framework in _SERVING_FRAMEWORKS:
                if intersects_pool or (
                    lesson.lesson_id.startswith(("LL-SERVING-", "LL-PANGU-SERVE-")) and term_overlap
                ):
                    mandatory_guards.add(lesson.guard)
            elif query.framework in _RL_FRAMEWORKS:
                if intersects_pool or (
                    lesson.lesson_id.startswith(("LL-RL-", "LL-PANGU-RL-")) and term_overlap
                ):
                    mandatory_guards.add(lesson.guard)
            else:
                if intersects_pool or (lesson.source.repo == query.framework and term_overlap):
                    mandatory_guards.add(lesson.guard)

        if dense:
            pool = [a for a in pool if not re.search(r"(?:^|[-_])(GRPO|MTP)(?:[-_]|$)", a.atom_id, re.I)]
        if not pool:
            elapsed = max(1, time.perf_counter_ns() - t0)
            return Retrieval(
                query=query,
                hits=(),
                guard_ids=tuple(sorted(mandatory_guards)),
                latency_ns=elapsed,
                diversity=0.0,
            )

        # Delegate KIR leaf scoring to v3 TangoHGRRetriever when KIR KB is populated
        kir_leaf_scores: Dict[str, Tuple[float, float]] = {}
        if len(self._kir) > 0 and any(a.kir_ids for a in pool):
            bundle = self._kir_retriever.retrieve(
                RetrievalQuery(
                    op_name=" ".join(query.terms) or query.profile,
                    archetype="any",
                    bottlenecks=tuple(query.signals),
                    arch_id=ctx.profile.arch,
                    kind=None,
                    error_signals=tuple(query.signals),
                    dead_ends=tuple(query.dead_ends),
                    context_text=" ".join(q_terms[:16]),
                ),
                top_k=min(16, len(self._kir)),
            )
            for item in bundle.results:
                kir_leaf_scores[item.atom.atom_id] = (item.bm25f_score, item.hw_cosine)

        n_docs = max(1, len(self._doc_fields))
        compat_ids = {a.atom_id for a in all_compat}
        anchor_ids: Set[str] = set()
        for a in all_compat:
            if not q_term_set or (
                set(tokenize_ascend(" ".join([a.atom_id, *a.triggers]), expand_synonyms=False)) & q_term_set
            ):
                anchor_ids.add(a.atom_id)
        if not anchor_ids:
            anchor_ids = set(compat_ids)

        # Score 4 channels: BM25F, HW Cosine, Same-Bucket UCB, Cross-Layer Coupling
        bm25_map: Dict[str, float] = {}
        hw_map: Dict[str, float] = {}
        ucb_map: Dict[str, float] = {}
        coup_map: Dict[str, float] = {}
        mat_map: Dict[str, str] = {}
        pen_map: Dict[str, float] = {}

        resolved_stats = {a.atom_id: self._resolve_posterior(a, query, ctx) for a in pool}
        total_trials = sum(tr for tr, _, _ in resolved_stats.values())

        for a in pool:
            aid = a.atom_id
            b_sc = self._bm25f(aid, q_terms, n_docs)
            h_sc = _cosine(q_hw, self._doc_hw_vec.get(aid, ()))
            if a.kir_ids and kir_leaf_scores:
                leaf_b = max((kir_leaf_scores.get(kid, (0.0, 0.0))[0] for kid in a.kir_ids), default=0.0)
                leaf_h = max((kir_leaf_scores.get(kid, (0.0, 0.0))[1] for kid in a.kir_ids), default=0.0)
                b_sc += 0.35 * leaf_b
                h_sc = max(h_sc, 0.5 * (h_sc + leaf_h))
            bm25_map[aid] = round(b_sc, 6)
            hw_map[aid] = round(max(0.0, min(1.0, h_sc)), 6)

            trials, wins, mat = resolved_stats[aid]
            mat_map[aid] = mat
            mean = wins / float(max(1, trials))
            explore = 0.5 * math.sqrt(math.log(1.0 + total_trials) / float(max(1, trials)))
            ucb_map[aid] = round((mean + explore) * MATURITY_WEIGHTS.get(mat, 0.90), 6)

            # Coupling: 1-hop hits + 0.5 * 2-hop hits (deduplicated, excluding excludes links)
            excl = self._excludes.get(aid, set())
            hop1 = {nb for nb in self._adj.get(aid, set()) if nb in compat_ids and nb not in excl}
            hop1_hits = hop1 & anchor_ids
            hop2: Set[str] = set()
            for nb in hop1:
                for nb2 in self._adj.get(nb, set()):
                    if (
                        nb2 != aid
                        and nb2 in compat_ids
                        and nb2 not in hop1
                        and nb2 not in excl
                        and nb2 not in self._excludes.get(nb, set())
                    ):
                        hop2.add(nb2)
            hop2_hits = hop2 & anchor_ids
            coup_map[aid] = round(len(hop1_hits) + 0.5 * len(hop2_hits), 6)

            # Soft falsification penalty = 0.5 if soft negative matches signals/dead_ends
            neg_set = set(a.negatives)
            edit_toks = set(tokenize_ascend(" ".join(e.field for e in a.edits), expand_synonyms=False))
            soft_hit = bool(neg_set & (dead_set | signal_set)) or (len(edit_toks & dead_tokens) >= 2)
            pen_map[aid] = 0.5 if soft_hit else 1.0

        # Missing-channel weight renormalization (§7.1 item 2: 0.36 / 0.18 / 0.26 / 0.20)
        raw_weights = {
            "bm25": 0.36 if any(v > 0.0 for v in bm25_map.values()) else 0.0,
            "hw": 0.18 if any(v > 0.0 for v in hw_map.values()) else 0.0,
            "ucb": 0.26 if any(v > 0.0 for v in ucb_map.values()) else 0.0,
            "coup": 0.20 if any(v > 0.0 for v in coup_map.values()) else 0.0,
        }
        w_sum = sum(raw_weights.values())
        if w_sum <= 0.0:
            weights = {"bm25": 0.0, "hw": 0.0, "ucb": 1.0, "coup": 0.0}
        else:
            weights = {k: v / w_sum for k, v in raw_weights.items()}

        def rank_channel(sc_map: Dict[str, float]) -> Dict[str, int]:
            ordered = sorted(sc_map.items(), key=lambda kv: (-kv[1], kv[0]))
            # Ties (especially the cold-start prior) carry no lexical preference.
            ranks = {}
            for index, (aid, value) in enumerate(ordered):
                if not index or value != ordered[index-1][1]:
                    rank = index + 1
                ranks[aid] = rank
            return ranks

        r_bm25 = rank_channel(bm25_map)
        r_hw = rank_channel(hw_map)
        r_ucb = rank_channel(ucb_map)
        r_coup = rank_channel(coup_map)

        # score = penalty * sum(w_i * 61 / (60 + rank_i))
        score_map: Dict[str, float] = {}
        for a in pool:
            aid = a.atom_id
            rrf = (
                weights["bm25"] * (61.0 / (60.0 + r_bm25[aid]))
                + weights["hw"] * (61.0 / (60.0 + r_hw[aid]))
                + weights["ucb"] * (61.0 / (60.0 + r_ucb[aid]))
                + weights["coup"] * (61.0 / (60.0 + r_coup[aid]))
            )
            score_map[aid] = round(pen_map[aid] * rrf, 6)

        # MMR Reranking: 0.72 * score - 0.28 * max_jaccard(edits), tie-break strictly by atom_id
        # An explicit catalogue code selects its compatible task before MMR
        # fills the rest of the window with transferable techniques.
        codes = {t.lower() for t in (*query.terms, *query.signals)
                 if re.fullmatch(r"[TRStrs][0-9]{2}", t)}
        explicit = set(tokenize_ascend(" ".join(query.terms), expand_synonyms=False))
        bare_catalogue_code = (
            bool(codes)
            and explicit == codes
            and not query.signals
            and query.layer is None
        )

        def sort_key(atom):
            aid = atom.atom_id
            exact = bool(codes.intersection(self._doc_fields[aid]["triggers"]))
            catalogue_anchor = bare_catalogue_code and exact and aid.startswith("ATOM-GPU2ASCEND-")
            # Retain a directly named intervention (including its warnings)
            # even when its score is discounted by a soft negative.
            named = explicit and explicit.issubset(self._doc_fields[aid]["triggers"])
            native_named = bool(
                named
                and query.framework
                and any(s.repo == query.framework for s in atom.sources)
            )
            title = explicit and explicit.issubset(tokenize_ascend(aid, expand_synonyms=False))
            return (
                not exact,
                not catalogue_anchor,
                not title,
                not native_named,
                not named,
                -score_map[aid],
                aid,
            )
        remaining = sorted(pool, key=sort_key)
        selected: List[Atom] = []
        while remaining and len(selected) < query.top_k:
            if not selected:
                selected.append(remaining.pop(0))
                continue
            best_idx = 0
            best_mmr = -1e18
            for idx, cand in enumerate(remaining):
                max_jac = max(_edit_jaccard(cand, prev) for prev in selected)
                exact_code = bool(codes.intersection(self._doc_fields[cand.atom_id]["triggers"]))
                exact_match = bool(
                    explicit
                    and not bare_catalogue_code
                    and (
                        explicit.issubset(self._doc_fields[cand.atom_id]["triggers"])
                        or explicit.issubset(tokenize_ascend(cand.atom_id, expand_synonyms=False))
                    )
                )
                strong_lexical = bool(
                    not bare_catalogue_code
                    and bm25_map.get(cand.atom_id, 0.0) > 0.0
                    and r_bm25.get(cand.atom_id, 999) <= 2
                )
                div_weight = 0.08 if (exact_match or strong_lexical) else 0.28
                mmr = round(
                    0.72 * score_map[cand.atom_id]
                    - div_weight * max_jac
                    + (0.25 if exact_code else 0.0),
                    9,
                )
                if mmr > best_mmr or (mmr == best_mmr and cand.atom_id < remaining[best_idx].atom_id):
                    best_mmr = mmr
                    best_idx = idx
            selected.append(remaining.pop(best_idx))

        hits: List[Hit] = []
        for a in selected:
            aid = a.atom_id
            bound_ll = tuple(sorted({l.lesson_id for l in self._atom_to_lessons.get(aid, [])}))
            for g in a.guards:
                if _guard_allowed(g, from_pool_atom=True):
                    mandatory_guards.add(g)
            for l in self._atom_to_lessons.get(aid, []):
                if _guard_allowed(l.guard, from_pool_atom=True):
                    mandatory_guards.add(l.guard)
            hits.append(
                Hit(
                    atom_id=aid,
                    layer=a.layer,
                    score=round(score_map[aid], 6),
                    bm25f=round(bm25_map[aid], 6),
                    hw_cosine=round(hw_map[aid], 6),
                    ucb=round(ucb_map[aid], 6),
                    coupling=round(coup_map[aid], 6),
                    penalty=pen_map[aid],
                    maturity=mat_map[aid],
                    lesson_ids=bound_ll,
                    sources=a.sources,
                )
            )

        if len(selected) >= 2:
            pair_divs = [
                1.0 - _edit_jaccard(selected[i], selected[j])
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
            ]
            diversity = round(max(0.0, min(1.0, sum(pair_divs) / len(pair_divs))), 6)
        else:
            diversity = 1.0

        elapsed_ns = max(1, time.perf_counter_ns() - t0)
        return Retrieval(
            query=query,
            hits=tuple(hits),
            guard_ids=tuple(sorted(mandatory_guards)),
            latency_ns=elapsed_ns,
            diversity=diversity,
        )
