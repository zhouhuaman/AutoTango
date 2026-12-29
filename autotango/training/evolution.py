"""EvoTrain five-layer evolutionary search, 5-NN surrogate pre-screening, and closure loop."""
from __future__ import annotations

import math
import random
import re
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from autotango.evolution.egir import (
    BackendPassNode,
    PipelineSyncNode,
    RegimeBranchGenome,
    RouterNode,
    RSIGenome,
    TilingMemoryNode,
    kir_guided_mutate as egir_kir_guided_mutate,
    regime_subtree_crossover as egir_regime_subtree_crossover,
)
from autotango.evolution.ir import REGIME_LARGE, REGIME_MID, REGIME_TINY
from autotango.kb.hardware import get_hardware_spec
from autotango.kb.kir import AtomPosterior, BottleneckTrigger, KnowledgeAtomIR, SemanticSignature

from .archive import ParetoMapElites, behavior_cell, dominates
from .contracts import (
    LAYERS,
    Atom,
    Chunk,
    CommIR,
    Edit,
    Episode,
    FSIR,
    GraphIR,
    Group,
    Issue,
    KIR,
    Layer,
    Metrics,
    Op,
    ParallelIR,
    Profile,
    Query,
    Result,
    SchedIR,
    TrainingGenome,
    digest,
    fsir_id,
)
from .credit import LayerMetaAOS
from .memory import TrainingKnowledgeConsolidator, TrainingLTM, TrainingSTM
from .ports import Archive, Budget, Candidate, Change, RunContext, Services
from .storage import TrainingStore
from .structural_lowering import STRUCTURAL_OPERATORS, apply_structural, active_transforms

_ID_SAFE = re.compile(r"[^a-zA-Z0-9_.-]+")

SYSTEM_OPERATORS: Tuple[str, ...] = (
    "sched_recompute",
    "sched_microbatch",
    "parallel_ep_scale",
    "parallel_mesh_factor",
    "graph_ep_overlap",
    "comm_engine_algo",
    "comm_chunks_plane",
    "joint_ep_comm_overlap",
    "hgr_atom_mutate",
    "boundary_constraint_probe",
)

KIR_OPERATORS: Tuple[str, ...] = (
    "kir_guided_mutate",
    "rsi_feedback_mutate",
)

ALL_OPERATORS: Tuple[str, ...] = SYSTEM_OPERATORS + KIR_OPERATORS


@lru_cache(maxsize=1)
def _seed_training_atoms() -> Dict[str, Atom]:
    from autotango.kb.training_ingestor import TrainingIngestor
    return {a.atom_id: a for a in TrainingIngestor().ingest(None)}


def _training_guards():
    from autotango.kb.training_ingestor import TRAINING_GUARD_REGISTRY
    return TRAINING_GUARD_REGISTRY


def _clean_id(value: str, fallback: str = "id") -> str:
    cleaned = _ID_SAFE.sub("_", str(value).strip()).strip(".")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:128]


def make_genome(
    fsir: FSIR,
    parent_ids: Sequence[str],
    operator: str,
    touched: Sequence[Layer],
    seed: int,
    generation: int,
) -> TrainingGenome:
    """Compute canonical TrainingGenome with genome_id = H(record without genome_id)."""
    fid = fsir_id(fsir)
    p_tuple = tuple(parent_ids)
    dedup_touched: List[Layer] = []
    for layer in touched:
        if layer in LAYERS and layer not in dedup_touched:
            dedup_touched.append(layer)
    t_tuple = tuple(dedup_touched)
    op_id = _clean_id(operator, "mutate")
    payload = {
        "fsir_id": fid,
        "parent_ids": list(p_tuple),
        "operator": op_id,
        "touched": list(t_tuple),
        "seed": max(0, int(seed)),
        "generation": max(0, int(generation)),
    }
    return TrainingGenome(
        genome_id=digest(payload),
        fsir_id=fid,
        parent_ids=p_tuple,
        operator=op_id,
        touched=t_tuple,
        seed=max(0, int(seed)),
        generation=max(0, int(generation)),
    )


def _divisors(n: int) -> List[int]:
    if n <= 0:
        return [1]
    small: List[int] = []
    large: List[int] = []
    limit = int(math.isqrt(n))
    for d in range(1, limit + 1):
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
    return small + list(reversed(large))


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _build_basic_groups(parallel: ParallelIR) -> Tuple[Group, ...]:
    """Construct deterministic contiguous communication groups when parallel factors change."""
    w = parallel.world_size
    ranks = list(parallel.rank_order) if len(parallel.rank_order) == w else list(range(w))
    dp_total = parallel.dp_shard * parallel.dp_replicate
    groups: List[Group] = []

    if dp_total >= 1:
        stride = max(1, w // dp_total)
        for offset in range(stride):
            grp_ranks = tuple(ranks[offset + i * stride] for i in range(dp_total) if offset + i * stride < w)
            if len(grp_ranks) == dp_total:
                groups.append(Group(id=f"dp{offset}", axis="dp", ranks=grp_ranks))

    if parallel.dp_shard > 1:
        group_span = parallel.dp_shard
        for idx, start in enumerate(range(0, w, group_span)):
            seg = tuple(ranks[start : start + group_span])
            if len(seg) == group_span:
                groups.append(Group(id=f"dps{idx}", axis="dp_shard", ranks=seg))

    if parallel.dp_replicate > 1 and parallel.dp_shard > 1:
        rep = parallel.dp_replicate
        stride = max(1, w // rep)
        for offset in range(stride):
            seg = tuple(ranks[offset + i * stride] for i in range(rep) if offset + i * stride < w)
            if len(seg) == rep:
                groups.append(Group(id=f"dpr{offset}", axis="dp_replicate", ranks=seg))

    if parallel.tp > 1:
        for idx, start in enumerate(range(0, w, parallel.tp)):
            seg = tuple(ranks[start : start + parallel.tp])
            if len(seg) == parallel.tp:
                groups.append(Group(id=f"tp{idx}", axis="tp", ranks=seg))

    if parallel.cp > 1:
        step = parallel.tp
        span = parallel.tp * parallel.cp
        g_idx = 0
        for block_start in range(0, w, span):
            for t_off in range(step):
                seg = tuple(
                    ranks[block_start + t_off + c_i * step]
                    for c_i in range(parallel.cp)
                    if block_start + t_off + c_i * step < w
                )
                if len(seg) == parallel.cp:
                    groups.append(Group(id=f"cp{g_idx}", axis="cp", ranks=seg))
                    g_idx += 1

    if parallel.pp > 1:
        stage_size = max(1, w // parallel.pp)
        for off in range(stage_size):
            seg = tuple(ranks[off + s * stage_size] for s in range(parallel.pp) if off + s * stage_size < w)
            if len(seg) == parallel.pp:
                groups.append(Group(id=f"pp{off}", axis="pp", ranks=seg))

    if parallel.ep > 1:
        for idx, start in enumerate(range(0, w, parallel.ep)):
            seg = tuple(ranks[start : start + parallel.ep])
            if len(seg) == parallel.ep:
                groups.append(Group(id=f"ep{idx}", axis="ep", ranks=seg))

    if not groups:
        groups.append(Group(id="dp0", axis="dp", ranks=tuple(ranks)))
    return tuple(groups)


def _even_pipeline_stages(total_layers: int, pp: int) -> Tuple[Tuple[int, ...], ...]:
    base = total_layers // pp
    rem = total_layers % pp
    stages: List[Tuple[int, ...]] = []
    cursor = 0
    for s in range(pp):
        cnt = base + (1 if s < rem else 0)
        stages.append(tuple(range(cursor, cursor + cnt)))
        cursor += cnt
    return tuple(stages)


def _egir_seed_for_kir(kir_leaf: KIR, arch: str) -> RSIGenome:
    op_low = kir_leaf.op.lower()
    if any(k in op_low for k in ("matmul", "gemm", "linear", "mlp", "moe", "proj")):
        archetype = "matmul_conv"
        engine = "AIC"
        tile = (128, 128, 64)
    elif any(k in op_low for k in ("attn", "attention", "fa", "mla")):
        archetype = "attention"
        engine = "MIX_CV"
        tile = (128, 128, 64)
    elif any(k in op_low for k in ("norm", "rms", "layernorm", "quant")):
        archetype = "norm_quant"
        engine = "AIV"
        tile = (2048,)
    else:
        archetype = "elementwise"
        engine = "AIV"
        tile = (4096,)

    branches = [
        RegimeBranchGenome(
            regime_name=REGIME_TINY,
            byte_bounds=(0, 65536),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(engine="AIV", grid_cap=16, tile_shape=(1024,)),
            pipeline_sync=PipelineSyncNode(stages=1, pingpong=False),
            backend_pass=BackendPassNode(),
        ),
        RegimeBranchGenome(
            regime_name=REGIME_MID,
            byte_bounds=(65537, 48 * 1024 * 1024),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(engine=engine, grid_cap=32, tile_shape=tile),
            pipeline_sync=PipelineSyncNode(stages=2, pingpong=True),
            backend_pass=BackendPassNode(),
        ),
        RegimeBranchGenome(
            regime_name=REGIME_LARGE,
            byte_bounds=(48 * 1024 * 1024 + 1, 10**12),
            topology_nodes=[],
            tiling_memory=TilingMemoryNode(engine=engine, grid_cap=64, tile_shape=tile),
            pipeline_sync=PipelineSyncNode(stages=2, pingpong=True),
            backend_pass=BackendPassNode(),
        ),
    ]
    return RSIGenome(
        op_name=kir_leaf.op,
        archetype=archetype,
        arch_id=arch,
        router=RouterNode(),
        branches=branches,
        applied_kir_atoms=list(kir_leaf.atoms),
    )


def _leaf_library():
    from autotango.kb.kir import KIRKnowledgeBase
    return KIRKnowledgeBase.load_or_default()


@dataclass(frozen=True)
class _SurrogateSample:
    fsir_id: str
    log_features: Tuple[float, float, float, float, float]
    cat_features: Tuple[str, ...]
    metrics: Metrics


def _extract_surrogate_features(fsir: FSIR) -> Tuple[Tuple[float, float, float, float, float], Tuple[str, ...]]:
    recomp_mult = 1.35 if fsir.sched.recompute == "full" else (1.15 if fsir.sched.recompute == "selective" else 1.0)
    total_flops = sum(k.flops for k in fsir.kir) * max(1, fsir.sched.accum) * recomp_mult
    total_comm_bytes = sum(op.bytes for op in fsir.comm.ops)
    msg_count = sum(max(1, op.chunks) for op in fsir.comm.ops) * max(1, fsir.sched.accum)
    stage_factor = fsir.parallel.pp * max(1, len(fsir.options.chunks) or fsir.parallel.pp)

    stage_sizes = [len(s) for s in fsir.sched.pipeline_stages] or [1]
    mean_stage = sum(stage_sizes) / float(len(stage_sizes))
    stage_skew = (max(stage_sizes) - min(stage_sizes)) / max(1.0, mean_stage)
    matrix_skew = 0.0
    for op in fsir.comm.ops:
        if op.matrix:
            flat = [val for row in op.matrix for val in row if val > 0]
            if flat:
                avg = sum(flat) / float(len(flat))
                matrix_skew = max(matrix_skew, (max(flat) - avg) / max(1.0, avg))

    log_feats = (
        math.log1p(max(0.0, float(total_flops))),
        math.log1p(max(0.0, float(total_comm_bytes))),
        math.log1p(max(0.0, float(msg_count))),
        math.log1p(max(0.0, float(stage_factor))),
        math.log1p(max(0.0, stage_skew + matrix_skew)),
    )
    dominant_engine = fsir.comm.ops[0].engine if fsir.comm.ops else "none"
    dominant_algo = fsir.comm.ops[0].algorithm if fsir.comm.ops else "none"
    cat_feats = (
        fsir.sched.schedule,
        fsir.sched.recompute,
        fsir.graph.mode,
        fsir.graph.ep_overlap,
        fsir.comm.dispatcher,
        fsir.parallel.fsdp,
        dominant_engine,
        dominant_algo,
        "moe_ov1" if fsir.options.moe_overlap else "moe_ov0",
    )
    return log_feats, cat_feats


def _cold_start_lower_bound(fsir: FSIR) -> Tuple[Metrics, float]:
    """Analytical compute/link lower bound used when <12 same-domain samples exist."""
    w = max(1, fsir.parallel.world_size)
    recomp_mult = 1.32 if fsir.sched.recompute == "full" else (1.14 if fsir.sched.recompute == "selective" else 1.0)
    kir_flops = max(1.0, float(sum(k.flops for k in fsir.kir)) * recomp_mult)
    kir_hbm = float(sum(k.hbm_bytes for k in fsir.kir)) * recomp_mult

    # Effective compute + memory roof proxy
    compute_ns = max(kir_flops / 100.0, kir_hbm / 10.0)

    overlap_active = (
        fsir.graph.ep_overlap != "off"
        or fsir.options.moe_overlap
        or fsir.graph.cp_overlap
        or any(n.stream != "compute" for n in fsir.graph.nodes)
    )
    comm_ns = 0.0
    for op in fsir.comm.ops:
        eng_factor = {
            "CCU_MS": 0.72,
            "CCU_SCHED": 0.76,
            "AIV": 0.88,
            "AI_CPU": 1.12,
        }.get(op.engine, 1.0)
        algo_factor = {
            "hd": 0.78,
            "hierarchical": 0.76,
            "mesh": 0.82,
            "direct": 0.85,
            "ring": 1.0,
        }.get(op.algorithm, 1.0)
        chunk_factor = 1.0 / (1.0 + 0.12 * min(3, max(1, op.chunks).bit_length() - 1))
        comm_ns += (5.0 + float(op.bytes) / 10.0) * eng_factor * algo_factor * chunk_factor

    exposed_comm_ns = comm_ns * (0.45 if overlap_active else 0.95)
    pp = max(1, fsir.parallel.pp)
    accum = max(1, fsir.sched.accum)
    if pp > 1:
        eff_chunks = accum * (2 if fsir.sched.schedule in ("dualpipev", "interleaved") else 1)
        bubble_ratio = min(0.95, float(pp - 1) / float(pp - 1 + eff_chunks))
    else:
        bubble_ratio = 0.0

    total_ns = max(1, int(round((compute_ns + exposed_comm_ns) / (1.0 - 0.5 * bubble_ratio))))
    comm_ratio = min(1.0, max(0.0, exposed_comm_ns / float(total_ns)))
    mfu = min(1.0, max(0.0, float(fsir.workload.useful_flops) / max(1.0, float(w * 100 * total_ns))))

    act_factor = 0.42 if fsir.sched.recompute == "full" else (0.68 if fsir.sched.recompute == "selective" else 1.0)
    shard_div = max(1, fsir.parallel.tp * fsir.parallel.pp * fsir.parallel.dp_shard)
    est_hbm = int(
        sum(k.hbm_bytes for k in fsir.kir) / shard_div
        + (sum(k.hbm_bytes for k in fsir.kir) * act_factor) / accum
        + sum(k.workspace_bytes for k in fsir.kir)
    )
    return (
        Metrics(
            mfu=mfu,
            step_ns=total_ns,
            peak_hbm_bytes=max(0, est_hbm),
            bubble_ratio=bubble_ratio,
            comm_exposed_ratio=comm_ratio,
        ),
        0.0,
    )


class Surrogate:
    """Analytical cold-start (<12) + 5-NN median/MAD surrogate with 20% novel-cell exploration."""

    def __init__(
        self,
        cold_start_threshold: int = 12,
        neighbors: int = 5,
        exploration_ratio: float = 0.20,
    ) -> None:
        self.cold_start_threshold = max(1, int(cold_start_threshold))
        self.neighbors = max(1, int(neighbors))
        self.exploration_ratio = min(1.0, max(0.0, float(exploration_ratio)))
        self._samples: Dict[str, _SurrogateSample] = {}
        self._known_cells: Set[Tuple[str, ...]] = set()

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def known_cells(self) -> Set[Tuple[str, ...]]:
        return set(self._known_cells)

    def mark_cell(self, cell: Tuple[str, ...]) -> None:
        self._known_cells.add(tuple(cell))

    def observe(self, fsir: FSIR, metrics: Metrics) -> None:
        fid = fsir_id(fsir)
        log_f, cat_f = _extract_surrogate_features(fsir)
        self._samples[fid] = _SurrogateSample(
            fsir_id=fid,
            log_features=log_f,
            cat_features=cat_f,
            metrics=metrics,
        )
        self._known_cells.add(behavior_cell(fsir))

    def _predict_batch(
        self,
        candidates: Sequence[Candidate],
    ) -> Dict[str, Tuple[Metrics, float]]:
        if len(self._samples) < self.cold_start_threshold:
            return {fsir_id(c.fsir): _cold_start_lower_bound(c.fsir) for c in candidates}

        obs_list = sorted(self._samples.values(), key=lambda s: s.fsir_id)
        cand_feats = {fsir_id(c.fsir): _extract_surrogate_features(c.fsir) for c in candidates}

        all_logs = [s.log_features for s in obs_list] + [lf for lf, _ in cand_feats.values()]
        mins = [min(vec[d] for vec in all_logs) for d in range(5)]
        spans = [max(vec[d] for vec in all_logs) - mins[d] for d in range(5)]

        def norm_log(vec: Tuple[float, float, float, float, float]) -> Tuple[float, ...]:
            return tuple(
                ((vec[d] - mins[d]) / spans[d]) if spans[d] > 1e-12 else 0.0
                for d in range(5)
            )

        norm_obs = [(s, norm_log(s.log_features)) for s in obs_list]
        predictions: Dict[str, Tuple[Metrics, float]] = {}
        k_nn = min(self.neighbors, len(norm_obs))

        for cand in candidates:
            fid = fsir_id(cand.fsir)
            c_log_raw, c_cat = cand_feats[fid]
            c_log = norm_log(c_log_raw)

            dists: List[Tuple[float, str, _SurrogateSample]] = []
            for sample, s_log in norm_obs:
                sq_sum = sum((c_log[d] - s_log[d]) ** 2 for d in range(5))
                cat_diff = sum(1 for a, b in zip(c_cat, sample.cat_features) if a != b) / float(len(c_cat))
                dist = math.sqrt(sq_sum) + cat_diff
                dists.append((dist, sample.fsir_id, sample))

            dists.sort(key=lambda item: (item[0], item[1]))
            nearest = [item[2].metrics for item in dists[:k_nn]]

            def med_and_mad(values: Sequence[float]) -> Tuple[float, float]:
                med = float(statistics.median(values))
                mad = float(statistics.median([abs(v - med) for v in values]))
                return med, mad

            mfu_m, mfu_mad = med_and_mad([m.mfu for m in nearest])
            step_m, step_mad = med_and_mad([float(m.step_ns) for m in nearest])
            hbm_m, hbm_mad = med_and_mad([float(m.peak_hbm_bytes) for m in nearest])
            bub_m, bub_mad = med_and_mad([m.bubble_ratio for m in nearest])
            com_m, com_mad = med_and_mad([m.comm_exposed_ratio for m in nearest])

            pred = Metrics(
                mfu=min(1.0, max(0.0, mfu_m)),
                step_ns=max(1, int(round(step_m))),
                peak_hbm_bytes=max(0, int(round(hbm_m))),
                bubble_ratio=min(1.0, max(0.0, bub_m)),
                comm_exposed_ratio=min(1.0, max(0.0, com_m)),
            )
            rel_uncertainty = (
                mfu_mad
                + (step_mad / max(1.0, step_m))
                + (hbm_mad / max(1.0, hbm_m if hbm_m > 0 else 1.0))
                + bub_mad
                + com_mad
            )
            predictions[fid] = (pred, rel_uncertainty)
        return predictions

    @staticmethod
    def _nondominated_ranks_and_spread(
        candidates: Sequence[Candidate],
        preds: Mapping[str, Tuple[Metrics, float]],
    ) -> Dict[str, Tuple[int, float]]:
        remaining = {fsir_id(c.fsir): c for c in candidates}
        front_idx = 0
        ranking: Dict[str, Tuple[int, float]] = {}

        while remaining:
            fids = list(remaining.keys())
            current_front: List[str] = []
            for fid in fids:
                m_i = preds[fid][0]
                if any(
                    dominates(preds[other_id][0], m_i)
                    for other_id in fids
                    if other_id != fid
                ):
                    continue
                current_front.append(fid)

            # Compute normalized L1 spread + MAD uncertainty within this front
            if len(current_front) <= 2:
                for fid in current_front:
                    ranking[fid] = (front_idx, math.inf)
            else:
                coords = {
                    fid: (
                        -preds[fid][0].mfu,
                        float(preds[fid][0].step_ns),
                        float(preds[fid][0].peak_hbm_bytes),
                        preds[fid][0].bubble_ratio,
                        preds[fid][0].comm_exposed_ratio,
                    )
                    for fid in current_front
                }
                spread = {fid: preds[fid][1] for fid in current_front}
                for dim in range(5):
                    ordered = sorted(current_front, key=lambda f: (coords[f][dim], f))
                    span = coords[ordered[-1]][dim] - coords[ordered[0]][dim]
                    if span <= 0.0:
                        continue
                    spread[ordered[0]] = math.inf
                    spread[ordered[-1]] = math.inf
                    for idx in range(1, len(ordered) - 1):
                        f_mid = ordered[idx]
                        if not math.isinf(spread[f_mid]):
                            spread[f_mid] += (coords[ordered[idx + 1]][dim] - coords[ordered[idx - 1]][dim]) / span
                for fid in current_front:
                    ranking[fid] = (front_idx, spread[fid])

            for fid in current_front:
                remaining.pop(fid, None)
            front_idx += 1
        return ranking

    def select(self, pool: Sequence[Candidate], k: int, rng: random.Random) -> List[Candidate]:
        """Select up to `k` candidates preserving >=1 novel cell / random exploration (default 20%)."""
        if k <= 0 or not pool:
            return []

        deduped: List[Candidate] = []
        seen_fids: Set[str] = set()
        for cand in pool:
            fid = fsir_id(cand.fsir)
            if fid not in seen_fids:
                seen_fids.add(fid)
                deduped.append(cand)

        if len(deduped) <= k:
            return deduped

        explore_quota = min(k, max(1, int(round(self.exploration_ratio * k))))
        selected_ids: Set[str] = set()
        selected: List[Candidate] = []

        # Partition unknown-cell candidates by cell so distinct unseen cells get priority
        novel_by_cell: Dict[Tuple[str, ...], List[Candidate]] = {}
        for cand in deduped:
            cell = behavior_cell(cand.fsir)
            if cell not in self._known_cells:
                novel_by_cell.setdefault(cell, []).append(cand)

        if novel_by_cell:
            novel_cells = sorted(novel_by_cell.keys())
            rng.shuffle(novel_cells)
            for cell in novel_cells:
                if len(selected) >= explore_quota:
                    break
                bucket = list(novel_by_cell[cell])
                pick = bucket[rng.randrange(len(bucket))]
                fid = fsir_id(pick.fsir)
                if fid not in selected_ids:
                    selected_ids.add(fid)
                    selected.append(pick)

        # Fill any remaining exploration slots uniformly at random from unselected pool
        if len(selected) < explore_quota:
            unselected = [c for c in deduped if fsir_id(c.fsir) not in selected_ids]
            while unselected and len(selected) < explore_quota:
                idx = rng.randrange(len(unselected))
                pick = unselected.pop(idx)
                selected_ids.add(fsir_id(pick.fsir))
                selected.append(pick)

        # Fill remaining exploitation slots by predicted non-dominated front, spread/MAD, fsir_id
        remaining_needed = k - len(selected)
        if remaining_needed > 0:
            rest = [c for c in deduped if fsir_id(c.fsir) not in selected_ids]
            preds = self._predict_batch(rest)
            ranks = self._nondominated_ranks_and_spread(rest, preds)
            rest.sort(
                key=lambda c: (
                    ranks[fsir_id(c.fsir)][0],
                    -1e18 if math.isinf(ranks[fsir_id(c.fsir)][1]) else -ranks[fsir_id(c.fsir)][1],
                    fsir_id(c.fsir),
                )
            )
            selected.extend(rest[:remaining_needed])

        return selected


class EvoTrain:
    """Five-layer transactional FSIR evolutionary optimizer over injected Services."""

    def __init__(
        self,
        services: Services,
        budget: Budget,
        seed: int,
        store: Optional[TrainingStore] = None,
        *, enable_v15: bool = False, v15_top_k: int = 2,
    ) -> None:
        self.enable_v15 = enable_v15
        self.v15_top_k = v15_top_k
        self.v15_gate = None
        self.services = services
        self.budget = budget
        self.seed = int(seed)
        self.store = store
        self.archive = ParetoMapElites(seed=self.seed)
        self.aos = LayerMetaAOS(exploration_c=0.5)
        self.surrogate = Surrogate()
        self.stm = TrainingSTM(capacity=64, store=store)
        self.ltm = TrainingLTM(store=store)
        self.consolidator = TrainingKnowledgeConsolidator(store=store)
        self._active_ctx: Optional[RunContext] = None
        self._active_hits: Tuple[str, ...] = ()
        self._feedback_atoms: List[Atom] = []
        self._last_applied_atoms: Tuple[str, ...] = ()

    def _resolve_atom(self, atom_id: str) -> Optional[Atom]:
        hgr = getattr(self.services, "hgr", None)
        if hgr is not None:
            atoms_map = getattr(hgr, "_atoms", None)
            if isinstance(atoms_map, Mapping) and atom_id in atoms_map:
                return atoms_map[atom_id]
        for fb in self._feedback_atoms:
            if fb.atom_id == atom_id:
                return fb
        return _seed_training_atoms().get(atom_id)

    @staticmethod
    def _apply_atom_edits(fsir: FSIR, edits: Sequence[Edit]) -> Tuple[FSIR, Tuple[Layer, ...]]:
        cur = fsir
        touched: List[Layer] = []

        def mark(lyr: Layer) -> None:
            if lyr not in touched:
                touched.append(lyr)

        def bind_kir_atom(target_pred, kir_aid: str) -> bool:
            nonlocal cur
            if not cur.kir:
                return False
            k_list: List[KIR] = []
            hit = False
            for k in cur.kir:
                if target_pred(k):
                    merged_atoms = tuple(dict.fromkeys((*k.atoms, kir_aid)))
                    if merged_atoms != k.atoms:
                        k_list.append(replace(k, atoms=merged_atoms))
                        hit = True
                    else:
                        k_list.append(k)
                else:
                    k_list.append(k)
            if not hit and cur.kir:
                k0 = cur.kir[0]
                merged0 = tuple(dict.fromkeys((*k0.atoms, kir_aid)))
                if merged0 != k0.atoms:
                    k_list[0] = replace(k0, atoms=merged0)
                    hit = True
            if hit:
                cur = replace(cur, kir=tuple(k_list))
            return hit

        def rebalance_parallel_factor(attr: str, val: int) -> None:
            nonlocal cur
            new_par = replace(cur.parallel, **{attr: val})
            denom = new_par.tp * new_par.pp * new_par.cp
            if denom > 0 and new_par.world_size % denom == 0:
                d_needed = new_par.world_size // denom
                if new_par.dp_shard * new_par.dp_replicate != d_needed:
                    if new_par.fsdp == "none":
                        new_par = replace(new_par, dp_shard=1, dp_replicate=d_needed)
                    else:
                        ds_choices = [
                            d for d in _divisors(d_needed)
                            if d <= 32 and (new_par.ep <= 1 or d % new_par.ep == 0)
                        ] or [d for d in _divisors(d_needed) if d <= 32] or [1]
                        ds = ds_choices[-1]
                        new_par = replace(new_par, dp_shard=ds, dp_replicate=d_needed // ds)
                new_par = replace(new_par, groups=_build_basic_groups(new_par))
                if d_needed > 0 and cur.sched.micro_tokens * d_needed * cur.sched.accum != cur.workload.step_tokens:
                    if cur.workload.step_tokens % (d_needed * cur.sched.micro_tokens) == 0:
                        cur = replace(
                            cur,
                            sched=replace(cur.sched, accum=cur.workload.step_tokens // (d_needed * cur.sched.micro_tokens)),
                        )
                        mark("sched")
                    elif cur.workload.step_tokens % (d_needed * cur.sched.accum) == 0:
                        cur = replace(
                            cur,
                            sched=replace(cur.sched, micro_tokens=cur.workload.step_tokens // (d_needed * cur.sched.accum)),
                        )
                        mark("sched")
                    elif cur.workload.step_tokens % d_needed == 0:
                        cur = replace(
                            cur,
                            sched=replace(cur.sched, micro_tokens=cur.workload.step_tokens // d_needed, accum=1),
                        )
                        mark("sched")
            if attr == "pp" and val >= 1 and len(cur.sched.pipeline_stages) != val and cur.workload.layers >= val:
                new_stages = _even_pipeline_stages(cur.workload.layers, val)
                new_mode = (
                    "1f1b"
                    if (val > 1 and cur.sched.schedule == "serial")
                    else ("serial" if (val == 1 and cur.sched.schedule == "1f1b") else cur.sched.schedule)
                )
                cur = replace(cur, sched=replace(cur.sched, schedule=new_mode, pipeline_stages=new_stages))
                mark("sched")
            cur = replace(cur, parallel=new_par)
            mark("parallel")

        for edit in edits:
            parts = edit.field.split(".")
            val = edit.after
            if len(parts) == 2 and parts[0] == "workload" and hasattr(cur.workload, parts[1]):
                cur = replace(cur, workload=replace(cur.workload, **{parts[1]: val}))
                mark("kir")
            elif len(parts) == 2 and parts[0] == "sched" and hasattr(cur.sched, parts[1]):
                attr = parts[1]
                if attr == "micro_tokens" and isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    dp = cur.parallel.dp_shard * cur.parallel.dp_replicate
                    if cur.workload.step_tokens % (dp * val) == 0:
                        new_acc = cur.workload.step_tokens // (dp * val)
                        cur = replace(cur, sched=replace(cur.sched, micro_tokens=val, accum=new_acc))
                        mark("sched")
                elif attr == "accum" and isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    dp = cur.parallel.dp_shard * cur.parallel.dp_replicate
                    if cur.workload.step_tokens % (dp * val) == 0:
                        new_micro = cur.workload.step_tokens // (dp * val)
                        cur = replace(cur, sched=replace(cur.sched, micro_tokens=new_micro, accum=val))
                        mark("sched")
                elif attr != "pipeline_stages":
                    cur = replace(cur, sched=replace(cur.sched, **{attr: val}))
                    mark("sched")
            elif len(parts) == 2 and parts[0] == "parallel" and hasattr(cur.parallel, parts[1]):
                attr = parts[1]
                if attr == "ep" and isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                    new_par = replace(cur.parallel, ep=val)
                    new_par = replace(new_par, groups=_build_basic_groups(new_par))
                    new_disp = cur.comm.dispatcher
                    if val > 1 and new_disp == "none":
                        new_disp = "alltoall"
                        mark("comm")
                    elif val == 1 and new_disp != "none":
                        new_disp = "none"
                        mark("comm")
                    cur = replace(cur, parallel=new_par, comm=replace(cur.comm, dispatcher=new_disp))
                    mark("parallel")
                elif attr == "dp_shard" and isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                    dp = cur.parallel.dp_shard * cur.parallel.dp_replicate
                    if dp % val == 0:
                        new_par = replace(cur.parallel, dp_shard=val, dp_replicate=dp // val)
                        new_par = replace(new_par, groups=_build_basic_groups(new_par))
                        cur = replace(cur, parallel=new_par)
                        mark("parallel")
                elif attr in ("tp", "pp", "cp") and isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                    rebalance_parallel_factor(attr, val)
                elif attr == "etp" and isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                    cur = replace(cur, parallel=replace(cur.parallel, etp=val))
                    mark("parallel")
                elif attr in (
                    "fsdp",
                    "mesh",
                    "cp_algo",
                    "cp_window_size",
                    "automated_pipeline",
                    "dynamic_expert_placement",
                ):
                    cur = replace(cur, parallel=replace(cur.parallel, **{attr: val}))
                    mark("parallel")
            elif len(parts) == 2 and parts[0] == "graph" and hasattr(cur.graph, parts[1]):
                attr = parts[1]
                if attr == "passes":
                    p_val = tuple(str(x) for x in val) if isinstance(val, (list, tuple)) else ()
                    cur = replace(cur, graph=replace(cur.graph, passes=p_val))
                    mark("graph")
                elif attr in ("mode", "backend", "ep_overlap", "cp_overlap"):
                    cur = replace(cur, graph=replace(cur.graph, **{attr: val}))
                    mark("graph")
            elif len(parts) == 2 and parts[0] == "comm" and hasattr(cur.comm, parts[1]) and parts[1] != "ops":
                cur = replace(cur, comm=replace(cur.comm, **{parts[1]: val}))
                mark("comm")
            elif len(parts) == 2 and parts[0] == "options" and hasattr(cur.options, parts[1]):
                attr = parts[1]
                if attr == "chunks":
                    parsed_chunks: Tuple[Chunk, ...] = ()
                    if isinstance(val, (list, tuple)) and val:
                        if isinstance(val[0], Chunk):
                            parsed_chunks = tuple(val)  # type: ignore[arg-type]
                        elif isinstance(val[0], str):
                            tmp_chunks: List[Chunk] = []
                            for item in val:
                                if isinstance(item, str) and ":" in item:
                                    st_s, ly_s = item.split(":", 1)
                                    tmp_chunks.append(
                                        Chunk(int(st_s), tuple(int(x) for x in ly_s.split(",") if x != ""))
                                    )
                            parsed_chunks = tuple(tmp_chunks)
                        if cur.parallel.pp > 1 and parsed_chunks:
                            flat_ly = sorted(ly for ch in parsed_chunks for ly in ch.layers)
                            valid_st = all(0 <= ch.stage < cur.parallel.pp and ch.layers for ch in parsed_chunks)
                            if not valid_st or flat_ly != list(range(cur.workload.layers)):
                                auto_c: List[Chunk] = []
                                for st_i, st_ly in enumerate(cur.sched.pipeline_stages):
                                    mid = max(1, len(st_ly) // 2)
                                    if len(st_ly) >= 2:
                                        auto_c.append(Chunk(st_i, st_ly[:mid]))
                                for st_i, st_ly in enumerate(cur.sched.pipeline_stages):
                                    mid = max(1, len(st_ly) // 2)
                                    auto_c.append(Chunk(st_i, st_ly[mid:] if len(st_ly) >= 2 else st_ly))
                                parsed_chunks = tuple(auto_c)
                    cur = replace(cur, options=replace(cur.options, chunks=parsed_chunks))
                    mark("sched")
                else:
                    cur = replace(cur, options=replace(cur.options, **{attr: val}))
                    if attr in (
                        "moe_overlap",
                        "enable_passes",
                        "precompiled",
                        "alloc_on_compute",
                        "dw_detach",
                        "npu_deterministic",
                        "sdc_mode",
                    ):
                        mark("graph")
                    elif attr in (
                        "sequence_parallel",
                        "tp_extend_ep",
                        "ulysses",
                        "disable_expert_replication",
                        "expert_shard",
                        "expert_replicate",
                        "auto_parallel_search",
                    ):
                        mark("parallel")
                    elif attr in (
                        "virtual_optimizer",
                        "anticipatory",
                        "max_rollbacks",
                        "torchft_preemption",
                        "torchft_last_words",
                        "cpu_affinity",
                        "sync_gc_interval",
                    ):
                        mark("sched")
                    elif attr in ("quant_recipe", "grad_accum_fusion", "npu_vocab_ce"):
                        mark("kir")
                    else:
                        mark("comm")
            elif (
                len(parts) in (3, 4)
                and parts[0] == "comm"
                and parts[-1] in ("engine", "algorithm", "chunks", "netlayers", "dtype")
            ):
                attr = parts[-1]
                coerced_val = (
                    tuple(int(x) for x in val)
                    if (attr == "netlayers" and isinstance(val, (list, tuple)))
                    else val
                )
                grp_axis = {g.id: g.axis for g in cur.parallel.groups}
                has_exact_dp = any(g.axis == "dp" for g in cur.parallel.groups)
                new_ops: List[Op] = []
                changed_any = False
                for op in cur.comm.ops:
                    if len(parts) == 4 and parts[1] == "op":
                        matched = op.id == parts[2]
                    else:
                        axis = parts[1]
                        op_ax = grp_axis.get(op.group, "")
                        matched = (
                            op.kind == axis
                            or op.group == axis
                            or op_ax == axis
                            or (axis == "dp" and not has_exact_dp and op_ax in ("dp_shard", "dp_replicate"))
                        )
                    if matched and not (op.kind == "p2p" and attr == "algorithm" and coerced_val != "direct"):
                        new_op = replace(op, **{attr: coerced_val})
                        if new_op != op:
                            changed_any = True
                        new_ops.append(new_op)
                    else:
                        new_ops.append(op)
                if changed_any:
                    cur = replace(cur, comm=replace(cur.comm, ops=tuple(new_ops)))
                    mark("comm")
            elif len(parts) == 3 and parts[0] == "kir":
                target_op, k_attr = parts[1], parts[2]
                new_kirs: List[KIR] = []
                changed_kir = False
                for k in cur.kir:
                    if k.op == target_op or k.id == target_op:
                        if k_attr == "atoms":
                            incoming = (
                                tuple(str(x) for x in val)
                                if isinstance(val, (list, tuple))
                                else ((str(val),) if val else ())
                            )
                            merged_a = tuple(dict.fromkeys((*k.atoms, *incoming))) if incoming else ()
                            nk = replace(k, atoms=merged_a)
                        elif k_attr in ("asir", "hbm_bytes", "workspace_bytes", "flops") and hasattr(k, k_attr):
                            nk = replace(k, **{k_attr: val})
                        else:
                            nk = k
                        if nk != k:
                            changed_kir = True
                        new_kirs.append(nk)
                    else:
                        new_kirs.append(k)
                if changed_kir:
                    cur = replace(cur, kir=tuple(new_kirs))
                    mark("kir")
            else:
                # Legacy ATOM-ASCEND-INFRA-* / dist_opt.* / zerobubble.* / ddp.* / titan.* bridges
                fld = edit.field
                if fld == "dist_opt.overlap_grad_reduce":
                    cur = replace(cur, comm=replace(cur.comm, overlap_grad_reduce=bool(val)))
                    mark("comm")
                elif fld == "dist_opt.overlap_param_gather":
                    cur = replace(cur, comm=replace(cur.comm, overlap_param_gather=bool(val)))
                    mark("comm")
                elif fld == "dist_opt.bucket_pad_512b":
                    cur = replace(cur, comm=replace(cur.comm, eager_grad_bucket_alloc=bool(val)))
                    mark("comm")
                elif fld == "dist_opt.reuse_fp32_param" and val:
                    cur = replace(cur, comm=replace(cur.comm, overlap_param_gather=True))
                    mark("comm")
                elif fld == "ddp.pp_nonfirst_stage_bucketing":
                    cur = replace(
                        cur,
                        comm=replace(cur.comm, overlap_param_gather=True, eager_grad_bucket_alloc=True),
                    )
                    mark("comm")
                elif fld.startswith("zerobubble."):
                    sval = str(val).lower()
                    zb_mode = "zb_h2" if "h2" in sval else ("zb_h1" if "h1" in sval else "zb_v")
                    cur = replace(
                        cur,
                        sched=replace(cur.sched, zerobubble=zb_mode),  # type: ignore[arg-type]
                        options=replace(cur.options, dw_detach=True),
                    )
                    mark("sched")
                elif fld.startswith("loss.vocab_"):
                    cur = replace(cur, options=replace(cur.options, npu_vocab_ce=True))
                    mark("kir")
                elif fld.startswith("runtime.") and ("gc" in fld):
                    cur = replace(cur, options=replace(cur.options, sync_gc_interval=50))
                    mark("parallel")
                elif fld.startswith("rope."):
                    if bind_kir_atom(
                        lambda k: "attn" in k.op or "dense_fwd" in k.op or "fwd" in k.op,
                        "KIR-ASCEND-INFRA-ROPE-CONST-CACHE-ZEROCOPY",
                    ):
                        mark("kir")
                elif fld.startswith("grad_clip."):
                    cur = replace(cur, options=replace(cur.options, grad_accum_fusion=True))
                    mark("sched")
                elif fld.startswith("optim.adamw") or fld.startswith("optim.step_state"):
                    if bind_kir_atom(
                        lambda k: k.op in ("adamw", "adam", "adamw_step") or "opt" in k.id,
                        "KIR-GENE-G02_MULTI_KERNEL_SINGLE_LAUNCH_FUSION",
                    ):
                        mark("kir")
                elif fld.startswith("lifecycle."):
                    cur = replace(cur, comm=replace(cur.comm, async_log_allreduce=True))
                    mark("comm")
                elif fld.startswith("openbuild."):
                    cur = replace(
                        cur,
                        sched=replace(cur.sched, async_save_on_cpu=True),
                        options=replace(cur.options, grad_accum_fusion=True),
                    )
                    bind_kir_atom(
                        lambda k: k.op in ("adamw", "adam", "adamw_step") or "opt" in k.id,
                        "KIR-ASCEND-INFRA-FUSED-CLIP-ADAMW-BF16-WRITEBACK",
                    )
                    mark("sched")
                    mark("kir")
                elif fld == "attn.varlen_layout":
                    v_lay = "tnd" if "tnd" in str(val).lower() else "thd"
                    cur = replace(cur, workload=replace(cur.workload, varlen_layout=v_lay))  # type: ignore[arg-type]
                    mark("kir")
                elif fld in ("mcore.tp_overlap_mode", "mcore.coc_fused_kernel", "titan.async_tp_backend"):
                    if cur.parallel.tp > 1:
                        cur = replace(cur, options=replace(cur.options, tp_mc2=True, sequence_parallel=True))
                        mark("comm")
                elif fld == "titan.sac_policy":
                    cur = replace(cur, sched=replace(cur.sched, recompute="selective", recompute_policy="block"))
                    mark("sched")
                elif fld == "titan.offload_dma":
                    cur = replace(cur, options=replace(cur.options, virtual_optimizer=True, cpu_affinity=True))
                    mark("sched")
        touched.sort(key=lambda l: LAYERS.index(l))
        return cur, tuple(touched)

    def _mutate_sched_recompute(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        cur = fsir.sched.recompute
        if cur == "full":
            choices = ("none", "selective")
        elif cur == "selective":
            choices = ("none", "full")
        else:
            choices = ("selective", "full")
        target = choices[rng.randrange(len(choices))]
        return replace(fsir, sched=replace(fsir.sched, recompute=target)), ("sched",)

    def _mutate_sched_microbatch(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        # Respect TorchTitan GraphTrainer single-microbatch rule when EP overlap is active
        if (
            fsir.framework == "torchtitan_npu"
            and fsir.graph.mode == "graph_trainer"
            and fsir.graph.ep_overlap != "off"
            and not fsir.graph.cp_overlap
        ):
            return self._mutate_sched_recompute(fsir, rng)

        dp = max(1, fsir.parallel.dp_shard * fsir.parallel.dp_replicate)
        if fsir.workload.step_tokens % dp != 0:
            return self._mutate_sched_recompute(fsir, rng)
        per_dp = fsir.workload.step_tokens // dp
        min_unit = max(1, fsir.parallel.tp * fsir.parallel.cp)

        # Prefer multiples of seq_len when seq_len divides per_dp, else even token divisors
        candidates: List[int] = []
        if per_dp >= fsir.workload.seq_len and per_dp % fsir.workload.seq_len == 0:
            mults = _divisors(per_dp // fsir.workload.seq_len)
            candidates = [m * fsir.workload.seq_len for m in mults if m * fsir.workload.seq_len != fsir.sched.micro_tokens]
        if not candidates:
            candidates = [
                d
                for d in _divisors(per_dp)
                if d >= min_unit and d != fsir.sched.micro_tokens and (d % 2 == 0 or per_dp < 4)
            ]
        if not candidates:
            return self._mutate_sched_recompute(fsir, rng)

        new_micro = candidates[rng.randrange(len(candidates))]
        new_accum = per_dp // new_micro
        new_sched_mode = fsir.sched.schedule
        if (
            fsir.framework == "mindspeed"
            and fsir.parallel.pp > 1
            and fsir.workload.layers >= 2 * fsir.parallel.pp
            and new_accum >= 2 * fsir.parallel.pp - 1
            and fsir.parallel.cp == 1
            and fsir.parallel.fsdp == "none"
            and rng.random() < 0.35
        ):
            new_sched_mode = "dualpipev"
        elif fsir.parallel.pp > 1 and new_sched_mode == "serial":
            new_sched_mode = "1f1b"

        new_sched = replace(fsir.sched, schedule=new_sched_mode, micro_tokens=new_micro, accum=new_accum)
        return replace(fsir, sched=new_sched), ("sched",)

    def _mutate_parallel_ep(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        par = fsir.parallel
        dp = par.dp_shard * par.dp_replicate
        if fsir.workload.experts > 0:
            exp_divs = _divisors(fsir.workload.experts)
            if fsir.framework == "mindspeed":
                limit_pool = dp * par.cp
                valid_eps = [e for e in exp_divs if e >= 1 and limit_pool % e == 0 and e != par.ep]
            else:
                # TorchTitan template: dp_shard % ep == 0 for tp=1, cp=1
                effective_shard = dp if (par.fsdp != "none" and par.tp == 1 and par.cp == 1) else par.dp_shard
                valid_eps = [e for e in exp_divs if e >= 1 and effective_shard % e == 0 and e != par.ep]
            prefer_gt1 = [e for e in valid_eps if e > 1]
            pool = prefer_gt1 or valid_eps
            if pool:
                new_ep = pool[rng.randrange(len(pool))]
                new_dp_shard = par.dp_shard
                new_dp_rep = par.dp_replicate
                if fsir.framework == "torchtitan_npu" and new_dp_shard % new_ep != 0 and dp % new_ep == 0:
                    new_dp_shard = dp
                    new_dp_rep = 1
                new_par = replace(par, dp_shard=new_dp_shard, dp_replicate=new_dp_rep, ep=new_ep)
                new_par = replace(new_par, groups=_build_basic_groups(new_par))
                touched: List[Layer] = ["parallel"]
                new_comm = fsir.comm
                new_opts = fsir.options
                if new_opts.expert_shard is not None or new_opts.expert_replicate is not None:
                    eff_ep = (par.tp * new_ep) if (fsir.framework == "mindspeed" and new_opts.tp_extend_ep) else new_ep
                    eff_etp = 1 if (fsir.framework == "mindspeed" and new_opts.tp_extend_ep) else par.etp
                    denom = max(1, par.pp * eff_ep * eff_etp)
                    if par.world_size % denom == 0:
                        edp_pool = par.world_size // denom
                        if (new_opts.expert_shard or 1) > 1 or new_par.fsdp != "none":
                            e_shard = edp_pool
                            if new_opts.disable_expert_replication and fsir.workload.experts > 0:
                                while e_shard > 1 and e_shard * eff_ep > fsir.workload.experts:
                                    if edp_pool % (e_shard // 2) == 0:
                                        e_shard //= 2
                                    else:
                                        e_shard = 1
                            e_rep = max(1, edp_pool // e_shard)
                            e_shard = max(1, edp_pool // e_rep)
                        else:
                            e_rep = edp_pool
                            e_shard = 1
                        new_opts = replace(new_opts, expert_shard=e_shard, expert_replicate=e_rep)
                new_graph = fsir.graph
                if new_ep > 1 and new_comm.dispatcher == "none":
                    disp = "deepep" if (fsir.framework == "torchtitan_npu" and "deepep" in (self._active_ctx.profile.capabilities if self._active_ctx else ())) else "alltoall"
                    new_comm = replace(new_comm, dispatcher=disp)
                    touched.append("comm")
                elif new_ep == 1:
                    if new_comm.dispatcher != "none":
                        new_comm = replace(new_comm, dispatcher="none")
                        touched.append("comm")
                    if new_graph.ep_overlap != "off" or new_opts.moe_overlap:
                        new_graph = replace(new_graph, ep_overlap="off")
                        new_opts = replace(new_opts, moe_overlap=False)
                        if "graph" not in touched:
                            touched.append("graph")
                touched.sort(key=lambda l: LAYERS.index(l))
                return (
                    replace(fsir, parallel=new_par, comm=new_comm, graph=new_graph, options=new_opts),
                    tuple(touched),
                )

        # Dense fallback: redistribute dp_shard vs dp_replicate with FSDP2
        dp_divs = [d for d in _divisors(dp) if d != par.dp_shard]
        if dp_divs:
            new_shard = dp_divs[rng.randrange(len(dp_divs))]
            new_rep = dp // new_shard
            if new_shard > 1:
                new_fsdp = "fsdp2" if par.fsdp == "none" else par.fsdp
            else:
                new_fsdp = "none" if par.fsdp == "fsdp2" else par.fsdp
            new_par = replace(par, dp_shard=new_shard, dp_replicate=new_rep, fsdp=new_fsdp)
            new_par = replace(new_par, groups=_build_basic_groups(new_par))
            return replace(fsir, parallel=new_par), ("parallel",)

        return self._mutate_sched_recompute(fsir, rng)

    def _mutate_parallel_mesh_factor(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        # For MoE workloads, prefer EP / FSDP shard factor exploration to preserve adapter mesh templates
        if fsir.workload.experts > 0:
            par = fsir.parallel
            dp = par.dp_shard * par.dp_replicate
            shard_choices = [
                d
                for d in _divisors(dp)
                if d != par.dp_shard
                and (fsir.framework != "torchtitan_npu" or d % max(1, par.ep) == 0)
            ]
            if shard_choices:
                new_shard = shard_choices[rng.randrange(len(shard_choices))]
                new_rep = dp // new_shard
                new_fsdp = (
                    ("hsdp" if new_rep > 1 and "hsdp" in (self._active_ctx.profile.capabilities if self._active_ctx else ()) else "fsdp2")
                    if new_shard > 1
                    else ("none" if par.fsdp in ("fsdp2", "hsdp") else par.fsdp)
                )
                new_par = replace(par, dp_shard=new_shard, dp_replicate=new_rep, fsdp=new_fsdp)
                new_par = replace(new_par, groups=_build_basic_groups(new_par))
                return replace(fsir, parallel=new_par), ("parallel",)
            return self._mutate_parallel_ep(fsir, rng)

        # Dense workload: explore valid (dp, tp, pp) factorizations of world_size
        par = fsir.parallel
        w = par.world_size
        combos: List[Tuple[int, int, int]] = []
        for tp in _divisors(w):
            if fsir.workload.heads % tp != 0 or fsir.workload.hidden % tp != 0:
                continue
            rem_w = w // tp
            for pp in _divisors(rem_w):
                if pp > fsir.workload.layers or fsir.workload.layers % pp != 0:
                    continue
                dp = rem_w // pp
                if dp >= 1 and fsir.workload.step_tokens % dp == 0:
                    per_dp = fsir.workload.step_tokens // dp
                    if per_dp >= tp * par.cp and (tp, pp) != (par.tp, par.pp):
                        combos.append((dp, tp, pp))

        if not combos:
            return self._mutate_parallel_ep(fsir, rng)

        new_dp, new_tp, new_pp = combos[rng.randrange(len(combos))]
        per_dp = fsir.workload.step_tokens // new_dp
        new_micro = fsir.sched.micro_tokens if per_dp % fsir.sched.micro_tokens == 0 else per_dp
        new_accum = per_dp // new_micro
        new_stages = _even_pipeline_stages(fsir.workload.layers, new_pp)
        new_schedule = "1f1b" if (new_pp > 1 and fsir.sched.schedule == "serial") else ("serial" if new_pp == 1 else fsir.sched.schedule)
        if new_pp > 1 and new_accum == 1 and per_dp >= 2 and per_dp % 2 == 0:
            new_micro = per_dp // 2
            new_accum = 2

        new_par = replace(par, dp_shard=1, dp_replicate=new_dp, tp=new_tp, pp=new_pp, cp=1, fsdp="none")
        new_par = replace(new_par, groups=_build_basic_groups(new_par))
        new_sched = replace(fsir.sched, schedule=new_schedule, micro_tokens=new_micro, accum=new_accum, pipeline_stages=new_stages)
        new_opts = replace(fsir.options, sequence_parallel=(new_tp > 1) if fsir.framework == "mindspeed" else fsir.options.sequence_parallel)
        return replace(fsir, sched=new_sched, parallel=new_par, options=new_opts), ("sched", "parallel")

    def _mutate_graph_overlap(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        caps = set(self._active_ctx.profile.capabilities) if self._active_ctx is not None else set()
        if fsir.framework == "mindspeed":
            if fsir.parallel.ep > 1 and fsir.workload.experts > 0:
                if not fsir.options.moe_overlap or fsir.graph.ep_overlap == "off":
                    target_ov = "fixed" if rng.random() < 0.6 else "auto"
                elif fsir.graph.ep_overlap == "fixed":
                    target_ov = "auto"
                else:
                    target_ov = "fixed"
                new_opts = replace(
                    fsir.options,
                    moe_overlap=True,
                    grouped_gemm=True,
                    moe_mc2=False,
                    tp_extend_ep=False if fsir.comm.dispatcher == "alltoall" else fsir.options.tp_extend_ep,
                    async_permute=True if fsir.comm.dispatcher == "alltoall_seq" else fsir.options.async_permute,
                )
                new_graph = replace(fsir.graph, ep_overlap=target_ov)
                return replace(fsir, graph=new_graph, options=new_opts), ("graph",)

            # Dense MindSpeed graph stream/detach optimization
            new_dw = not fsir.options.dw_detach
            new_mode = "compile" if ("compile" in caps and fsir.graph.mode == "eager" and rng.random() < 0.5) else fsir.graph.mode
            new_backend = "torchair" if (new_mode == "compile" and fsir.graph.backend == "none") else fsir.graph.backend
            return (
                replace(
                    fsir,
                    graph=replace(fsir.graph, mode=new_mode, backend=new_backend),
                    options=replace(fsir.options, dw_detach=new_dw),
                ),
                ("graph",),
            )

        # TorchTitan-NPU graph_trainer overlap optimization
        new_mode = fsir.graph.mode
        new_backend = fsir.graph.backend
        if new_mode != "graph_trainer" and "graph_trainer" in caps:
            new_mode = "graph_trainer"
            if new_backend == "none":
                if "npugraph_ex" in caps:
                    new_backend = "npugraph_ex"
                elif "inductor" in caps:
                    new_backend = "inductor"

        if new_mode == "graph_trainer" and fsir.parallel.ep > 1 and fsir.comm.dispatcher != "hmc":
            if fsir.graph.ep_overlap == "off":
                next_ov = "fixed" if rng.random() < 0.5 else "auto"
            elif fsir.graph.ep_overlap == "fixed":
                next_ov = "auto"
            else:
                next_ov = "fixed"
        elif fsir.parallel.ep > 1 and fsir.comm.dispatcher != "hmc" and not caps:
            new_mode = "graph_trainer"
            if new_backend == "none":
                new_backend = "npugraph_ex"
            next_ov = "fixed" if fsir.graph.ep_overlap != "fixed" else "auto"
        else:
            next_ov = "off"

        new_opts = replace(
            fsir.options,
            enable_passes=True if new_mode == "graph_trainer" else fsir.options.enable_passes,
            precompiled=False,
            alloc_on_compute=True if not fsir.options.alloc_on_compute else fsir.options.alloc_on_compute,
        )
        new_cp_ov = True if (new_mode == "graph_trainer" and fsir.parallel.cp > 1 and not fsir.graph.cp_overlap) else fsir.graph.cp_overlap
        new_graph = replace(
            fsir.graph,
            mode=new_mode,
            backend=new_backend,
            ep_overlap=next_ov,
            cp_overlap=new_cp_ov,
        )
        # Ensure single microbatch if TorchTitan EP overlap enabled without CP overlap
        if next_ov != "off" and not new_cp_ov and fsir.sched.accum > 1:
            dp = max(1, fsir.parallel.dp_shard * fsir.parallel.dp_replicate)
            per_dp = fsir.workload.step_tokens // dp
            new_sched = replace(fsir.sched, micro_tokens=per_dp, accum=1)
            return replace(fsir, sched=new_sched, graph=new_graph, options=new_opts), ("sched", "graph")

        return replace(fsir, graph=new_graph, options=new_opts), ("graph",)

    def _group_sizes(self, fsir: FSIR) -> Dict[str, Tuple[int, Tuple[int, ...]]]:
        return {g.id: (len(g.ranks), g.ranks) for g in fsir.parallel.groups}

    def _mutate_comm_engine_algo(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        if not fsir.comm.ops:
            new_opts = replace(fsir.options, hccl_adaptive=not fsir.options.hccl_adaptive)
            return replace(fsir, options=new_opts), ("comm",)

        grp_info = self._group_sizes(fsir)
        planes = self._active_ctx.topology.planes if self._active_ctx is not None else ()
        plane0_span = planes[0].group_size if planes else fsir.parallel.world_size
        multi_plane = len(planes) > 1

        preferred_layer0 = ("CCU_SCHED", "CCU_MS", "AIV")
        new_ops: List[Op] = []
        for op in fsir.comm.ops:
            if op.kind == "p2p":
                new_ops.append(op)
                continue
            g_size, g_ranks = grp_info.get(op.group, (fsir.parallel.world_size, ()))
            only_layer0 = (op.netlayers == (0,)) and (not multi_plane or g_size <= plane0_span)
            if only_layer0:
                eng_candidates = [e for e in preferred_layer0 if e != op.engine] or ["AI_CPU"]
            else:
                eng_candidates = [e for e in ("AIV", "AI_CPU") if e != op.engine] or ["AIV"]
            target_engine = eng_candidates[rng.randrange(len(eng_candidates))]
            _ = g_ranks

            if op.kind in ("allreduce", "allgather", "reduce_scatter"):
                algos = ["ring"]
                if g_size >= 2 and _is_power_of_two(g_size):
                    algos.append("hd")
                if multi_plane and g_size > plane0_span:
                    algos.append("hierarchical")
                other_algos = [a for a in algos if a != op.algorithm]
                new_algo = other_algos[rng.randrange(len(other_algos))] if other_algos else op.algorithm
            elif op.kind == "alltoall":
                algos = ["direct", "mesh"]
                if multi_plane and g_size > plane0_span:
                    algos.append("hierarchical")
                other_algos = [a for a in algos if a != op.algorithm]
                new_algo = other_algos[rng.randrange(len(other_algos))] if other_algos else op.algorithm
            else:
                new_algo = "direct"

            new_ops.append(replace(op, engine=target_engine, algorithm=new_algo))

        new_opts = fsir.options
        if fsir.framework == "mindspeed" and not fsir.options.hccl_adaptive:
            new_opts = replace(new_opts, hccl_adaptive=True)
        return replace(fsir, comm=replace(fsir.comm, ops=tuple(new_ops)), options=new_opts), ("comm",)

    def _mutate_comm_chunks_plane(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        if not fsir.comm.ops:
            return self._mutate_comm_engine_algo(fsir, rng)

        grp_info = self._group_sizes(fsir)
        planes = self._active_ctx.topology.planes if self._active_ctx is not None else ()
        rank_pos = {r: idx for idx, r in enumerate(fsir.parallel.rank_order)}

        chunk_pool = (2, 4, 1)
        new_ops: List[Op] = []
        for op in fsir.comm.ops:
            if op.kind == "p2p":
                new_ops.append(op)
                continue
            next_chunks = next((c for c in chunk_pool if c != op.chunks), 2)
            if rng.random() < 0.4:
                alt = [c for c in (1, 2, 4, 8) if c != op.chunks]
                next_chunks = alt[rng.randrange(len(alt))]
            # TorchTitan EP dual-chunk prefers chunks=2
            if fsir.framework == "torchtitan_npu" and fsir.graph.ep_overlap != "off":
                next_chunks = 2 if op.chunks != 2 else 4

            target_layers = op.netlayers
            if planes:
                _, g_ranks = grp_info.get(op.group, (0, ()))
                positions = [rank_pos.get(r, r) for r in g_ranks] if g_ranks else [0]
                fitting_planes = [
                    p.netlayer
                    for p in planes
                    if (max(positions) // max(1, p.group_size)) == (min(positions) // max(1, p.group_size))
                ]
                if fitting_planes:
                    best_plane = min(
                        (p for p in planes if p.netlayer in fitting_planes),
                        key=lambda p: (p.alpha_ns, -p.bytes_s),
                    )
                    target_layers = (best_plane.netlayer,)
                else:
                    outer = [p.netlayer for p in planes if p.group_size >= fsir.parallel.world_size]
                    if outer:
                        target_layers = (outer[0],)

            new_ops.append(replace(op, chunks=next_chunks, netlayers=target_layers))

        return replace(fsir, comm=replace(fsir.comm, ops=tuple(new_ops))), ("comm",)

    def _mutate_kir_leaf(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        if not fsir.kir:
            return self._mutate_comm_engine_algo(fsir, rng)

        arch = self._active_ctx.profile.arch if self._active_ctx is not None else "950DT"
        try:
            hw = get_hardware_spec(arch)
        except Exception:
            hw = get_hardware_spec("950DT")

        # Rank hotspot KIR leaves by compute + memory cost
        indexed = sorted(
            enumerate(fsir.kir),
            key=lambda pair: (pair[1].flops + pair[1].hbm_bytes * 16, pair[1].id),
            reverse=True,
        )
        top_n = min(len(indexed), max(1, min(3, len(indexed))))
        target_idx, target_kir = indexed[rng.randrange(top_n)]

        egir_parent = _egir_seed_for_kir(target_kir, hw.arch_id)
        # Bind actual v3 atoms. Match retrieved training Atom.kir_ids (not raw ATOM-* IDs).
        if not hasattr(self, "_kir_library"):
            self._kir_library = _leaf_library()
        all_kir_atoms = list(self._kir_library.all_atoms())
        kir_to_train_atoms: Dict[str, List[str]] = {}
        for hit_id in self._active_hits:
            tr_atom = self._resolve_atom(hit_id)
            if tr_atom is not None:
                for kid in tr_atom.kir_ids:
                    kir_to_train_atoms.setdefault(kid, []).append(tr_atom.atom_id)
            elif hit_id in self._kir_library:
                kir_to_train_atoms.setdefault(hit_id, [])

        retrieved = [
            a
            for a in all_kir_atoms
            if a.atom_id not in target_kir.atoms and a.atom_id in kir_to_train_atoms
        ]
        candidates = [
            a
            for a in all_kir_atoms
            if a.atom_id not in target_kir.atoms
            and any(
                t in " ".join(a.canonical_transforms)
                for t in ("L2TileSwizzle", "PipeDoubleBuffer", "SingleLaunch", "EngineOffload")
            )
        ]
        pool = retrieved or candidates
        if not pool:
            return self._mutate_comm_engine_algo(fsir, rng)
        kir_atom = rng.choice(sorted(pool, key=lambda a: a.atom_id))
        if kir_atom.atom_id in kir_to_train_atoms and kir_to_train_atoms[kir_atom.atom_id]:
            self._last_applied_atoms = tuple(dict.fromkeys(kir_to_train_atoms[kir_atom.atom_id]))
        egir_child, _ = egir_kir_guided_mutate(egir_parent, kir_atom, hw)
        new_atoms = (*target_kir.atoms, kir_atom.atom_id)
        new_asir = _clean_id(f"asir.{egir_child.genome_id}")
        # Keep useful FLOPs invariant. L2 reordering can retain at most one resident tile.
        new_hbm = target_kir.hbm_bytes
        if "L2TileSwizzle" in " ".join(kir_atom.canonical_transforms):
            new_hbm -= min(new_hbm // 2, target_kir.workspace_bytes)
        new_ws = target_kir.workspace_bytes

        updated_kir = replace(
            target_kir,
            atoms=new_atoms,
            asir=new_asir,
            hbm_bytes=new_hbm,
            workspace_bytes=new_ws,
        )
        kir_list = list(fsir.kir)
        kir_list[target_idx] = updated_kir
        return replace(fsir, kir=tuple(kir_list)), ("kir",)

    def _mutate_hgr_atom(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        hit_ids = list(self._active_hits)
        if not hit_ids:
            ctx = self._active_ctx or getattr(self.services, "ctx", None)
            if ctx is not None:
                signals = ("moe",) if fsir.workload.experts > 0 else ()
                q = Query(
                    framework=fsir.framework,
                    profile=fsir.profile,
                    layer=None,
                    terms=(fsir.workload.model, fsir.comm.dispatcher, fsir.graph.mode),
                    signals=signals,
                    dead_ends=(),
                    top_k=6,
                )
                ret = self.services.retrieve(q, ctx)
                hit_ids = [h.atom_id for h in ret.hits]

        resolved: List[Atom] = []
        for aid in hit_ids:
            atom = self._resolve_atom(aid)
            if atom is not None and atom.edits and (
                not atom.applies
                or "all" in atom.applies
                or fsir.framework in atom.applies
                or fsir.profile in atom.applies
            ):
                resolved.append(atom)

        if resolved:
            guards_reg = _training_guards()
            base_fid = fsir_id(fsir)
            ordered = list(resolved)
            if len(ordered) > 1:
                head = ordered[0]
                tail = ordered[1:]
                rng.shuffle(tail)
                ordered = [head] + tail

            # Pass 1: invariant-safe & guard-verified retrieved KB atoms
            for atom in ordered:
                updated, touched = self._apply_atom_edits(fsir, atom.edits)
                if not touched:
                    continue
                updated_inv = replace(updated, workload=fsir.workload)
                if (
                    updated_inv.sched.optimizer != fsir.sched.optimizer
                    or updated_inv.sched.dtype != fsir.sched.dtype
                ):
                    continue
                if fsir_id(updated_inv) == base_fid:
                    continue
                if all(guards_reg.get(g, lambda _f: True)(updated_inv) for g in atom.guards):
                    self._last_applied_atoms = (atom.atom_id,)
                    return updated_inv, touched

            # Pass 2: direct atom edit application if all candidates altered optimizer/dtype or guards
            for atom in ordered:
                updated, touched = self._apply_atom_edits(fsir, atom.edits)
                updated_inv = replace(updated, workload=fsir.workload)
                if touched and fsir_id(updated_inv) != base_fid:
                    self._last_applied_atoms = (atom.atom_id,)
                    return updated_inv, touched

        return self._mutate_joint_overlap(fsir, rng)

    def _mutate_joint_overlap(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        cur, t1 = self._mutate_graph_overlap(fsir, rng)
        cur, t2 = self._mutate_comm_engine_algo(cur, rng)
        cur, t3 = self._mutate_comm_chunks_plane(cur, rng)
        merged = sorted(set(t1) | set(t2) | set(t3), key=lambda l: LAYERS.index(l))
        return cur, tuple(merged)

    def _mutate_rsi_feedback(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        applicable = [
            a
            for a in self._feedback_atoms
            if a.edits and (not a.applies or fsir.framework in a.applies)
        ]
        if applicable:
            chosen = applicable[rng.randrange(len(applicable))]
            updated, touched = self._apply_atom_edits(fsir, chosen.edits)
            if touched and fsir_id(updated) != fsir_id(fsir):
                self._last_applied_atoms = (chosen.atom_id,)
                return updated, touched
        # Fallback: combine KIR leaf tuning with proven comm engine optimization
        cur, t1 = self._mutate_kir_leaf(fsir, rng)
        if fsir_id(cur) != fsir_id(fsir):
            return cur, t1
        self._last_applied_atoms = ()
        return self._mutate_comm_engine_algo(fsir, rng)

    def _mutate_boundary_probe(self, fsir: FSIR, rng: random.Random) -> Tuple[FSIR, Tuple[Layer, ...]]:
        """Propose an unconstrained boundary combination to test V0 hard-gate constraints."""
        _ = rng
        bad_micro = fsir.workload.step_tokens + fsir.workload.seq_len
        bad_sched = replace(fsir.sched, micro_tokens=bad_micro, accum=fsir.sched.accum + 1)
        if fsir.framework == "mindspeed":
            bad_opts = replace(
                fsir.options,
                moe_mc2=True,
                moe_overlap=True,
                tp_mc2=True,
            )
            bad_par = (
                replace(fsir.parallel, ep=fsir.parallel.world_size + 1)
                if fsir.workload.experts == 0
                else fsir.parallel
            )
            return (
                replace(fsir, sched=bad_sched, parallel=bad_par, options=bad_opts),
                ("sched", "parallel", "comm"),
            )

        bad_opts = replace(
            fsir.options,
            dispatch_quant=True,
            precompiled=True,
        )
        bad_comm = replace(fsir.comm, dispatcher="moonep")
        bad_graph = replace(fsir.graph, ep_overlap="auto")
        return (
            replace(fsir, sched=bad_sched, graph=bad_graph, comm=bad_comm, options=bad_opts),
            ("sched", "graph", "comm"),
        )

    def mutate(self, parent: Candidate, operator: str, rng: random.Random) -> Change:
        """Apply a named structural mutation operator to a copy of parent.fsir."""
        self._last_applied_atoms = ()
        base = parent.fsir
        op = operator.strip()

        if op in STRUCTURAL_OPERATORS:
            ctx = self._active_ctx or getattr(self.services, "ctx", None)
            if ctx is None:
                raise ValueError("structural mutation needs a prepared context")
            change = apply_structural(base, op, ctx)
            return replace(change, parent_ids=(parent.genome.genome_id,), operator=op)

        dispatch = {
            "sched_recompute": self._mutate_sched_recompute,
            "sched_microbatch": self._mutate_sched_microbatch,
            "parallel_ep_scale": self._mutate_parallel_ep,
            "parallel_mesh_factor": self._mutate_parallel_mesh_factor,
            "graph_ep_overlap": self._mutate_graph_overlap,
            "comm_engine_algo": self._mutate_comm_engine_algo,
            "comm_chunks_plane": self._mutate_comm_chunks_plane,
            "kir_guided_mutate": self._mutate_kir_leaf,
            "joint_ep_comm_overlap": self._mutate_joint_overlap,
            "hgr_atom_mutate": self._mutate_hgr_atom,
            "rsi_feedback_mutate": self._mutate_rsi_feedback,
            "boundary_constraint_probe": self._mutate_boundary_probe,
        }
        handler = dispatch.get(op)
        if handler is None:
            # Support layer-prefixed custom operator names in unit tests
            if op.startswith("sched"):
                handler = self._mutate_sched_recompute
            elif op.startswith("parallel"):
                handler = self._mutate_parallel_ep
            elif op.startswith("graph"):
                handler = self._mutate_graph_overlap
            elif op.startswith("kir"):
                handler = self._mutate_kir_leaf
            elif op.startswith("hgr") or op.startswith("atom"):
                handler = self._mutate_hgr_atom
            else:
                handler = self._mutate_comm_engine_algo

        mutated_fsir, touched = handler(base, rng)
        # Preserve immutable experiment identity fields unconditionally
        mutated_fsir = replace(
            mutated_fsir,
            schema=base.schema,
            phase=base.phase,
            framework=base.framework,
            revision=base.revision,
            profile=base.profile,
            topology_id=base.topology_id,
            workload=base.workload,
        )
        return Change(
            fsir=mutated_fsir,
            parent_ids=(parent.genome.genome_id,),
            operator=_clean_id(op, "mutate"),
            touched=touched if touched else ("comm",),
        )

    def crossover(self, left: Candidate, right: Candidate, rng: random.Random) -> Change:
        """Splice compatible closed subgraphs / KIR regimes across two same-workload parents."""
        self._last_applied_atoms = ()
        lf = left.fsir
        rf = right.fsir
        p_ids = (left.genome.genome_id, right.genome.genome_id)
        if (
            lf.framework != rf.framework
            or lf.profile != rf.profile
            or lf.topology_id != rf.topology_id
            or lf.workload != rf.workload
            or lf.parallel.world_size != rf.parallel.world_size
            or lf.sched.dtype != rf.sched.dtype
        ):
            issue = Issue(
                code="GROUP_MISMATCH",
                layer="parallel",
                rule="crossover_interface",
                refs=p_ids,
                ranks=(),
                lesson_id=None,
            )
            return Change(fsir=lf, parent_ids=p_ids, operator="crossover", touched=("parallel",), issues=(issue,))

        merged = lf
        touched: List[Layer] = []

        # 1. Splice SchedIR if pipeline degree matches
        if lf.parallel.pp == rf.parallel.pp and lf.sched != rf.sched and rng.random() < 0.5:
            dp_l = lf.parallel.dp_shard * lf.parallel.dp_replicate
            if lf.workload.step_tokens == rf.sched.micro_tokens * dp_l * rf.sched.accum:
                merged = replace(merged, sched=rf.sched)
                touched.append("sched")

        # 2. Splice CommIR collective engine/algorithm/chunks where group IDs & kinds match
        r_ops = {(op.id, op.group, op.kind): op for op in rf.comm.ops}
        spliced_ops: List[Op] = []
        comm_changed = False
        for l_op in merged.comm.ops:
            r_op = r_ops.get((l_op.id, l_op.group, l_op.kind))
            if r_op is not None and (r_op.engine, r_op.algorithm, r_op.chunks) != (
                l_op.engine,
                l_op.algorithm,
                l_op.chunks,
            ):
                spliced_ops.append(
                    replace(
                        l_op,
                        engine=r_op.engine,
                        algorithm=r_op.algorithm,
                        chunks=r_op.chunks,
                        netlayers=r_op.netlayers,
                    )
                )
                comm_changed = True
            else:
                spliced_ops.append(l_op)
        if comm_changed:
            merged = replace(merged, comm=replace(merged.comm, ops=tuple(spliced_ops)))
            touched.append("comm")

        # 3. Splice KIR leaves via regime_subtree_crossover
        r_kir_map = {k.id: k for k in rf.kir}
        spliced_kir: List[KIR] = []
        kir_changed = False
        arch = self._active_ctx.profile.arch if self._active_ctx is not None else "950DT"
        for l_k in merged.kir:
            r_k = r_kir_map.get(l_k.id)
            if r_k is not None and l_k != r_k and l_k.op == r_k.op:
                g_a = _egir_seed_for_kir(l_k, arch)
                g_b = _egir_seed_for_kir(r_k, arch)
                g_child, _ = egir_regime_subtree_crossover(g_a, g_b)
                combined_atoms = tuple(dict.fromkeys((*l_k.atoms, *r_k.atoms)))
                spliced_kir.append(
                    replace(
                        l_k,
                        atoms=combined_atoms,
                        asir=_clean_id(f"asir.{g_child.genome_id}") if combined_atoms else l_k.asir,
                        hbm_bytes=min(l_k.hbm_bytes, r_k.hbm_bytes),
                        workspace_bytes=max(l_k.workspace_bytes, r_k.workspace_bytes),
                    )
                )
                kir_changed = True
            else:
                spliced_kir.append(l_k)
        if kir_changed:
            merged = replace(merged, kir=tuple(spliced_kir))
            touched.append("kir")

        if not touched and lf.graph.ep_overlap != rf.graph.ep_overlap:
            merged = replace(
                merged,
                graph=replace(merged.graph, ep_overlap=rf.graph.ep_overlap),
                options=replace(merged.options, moe_overlap=rf.options.moe_overlap),
            )
            touched.append("graph")

        if not touched:
            # Ensure crossover produces a distinct valid candidate if parents were identical
            merged, extra = self._mutate_kir_leaf(merged, rng)
            touched.extend(extra)

        touched_sorted = tuple(sorted(set(touched), key=lambda l: LAYERS.index(l)))
        return Change(
            fsir=merged,
            parent_ids=p_ids,
            operator="regime_subtree_crossover",
            touched=touched_sorted if touched_sorted else ("kir",),
        )

    def transfer(self, parent: Candidate, target: Profile) -> Change:
        """Delegate cross-framework intent transfer to Services.transfer while preserving lineage."""
        raw = self.services.transfer(parent.fsir, target)
        p_ids = raw.parent_ids if raw.parent_ids else (parent.genome.genome_id,)
        op_name = _clean_id(raw.operator, "transfer") if raw.operator else "transfer"
        touched = tuple(l for l in raw.touched if l in LAYERS) or ("parallel",)
        return replace(raw, parent_ids=p_ids, operator=op_name, touched=touched)

    @staticmethod
    def _diff_layers(a: FSIR, b: FSIR) -> Tuple[Layer, ...]:
        changed: List[Layer] = []
        if a.sched != b.sched:
            changed.append("sched")
        if a.parallel != b.parallel:
            changed.append("parallel")
        if a.graph != b.graph:
            changed.append("graph")
        if a.comm != b.comm or a.options != b.options:
            changed.append("comm")
        if a.kir != b.kir:
            changed.append("kir")
        return tuple(changed)

    def _rebuild_closure(
        self,
        change: Change,
        parent_fsir: FSIR,
        ctx: RunContext,
        limit: int = 8,
    ) -> Change:
        """Iteratively close cross-layer dependencies up to `limit` rounds; rollback on cycles."""
        if change.operator in STRUCTURAL_OPERATORS:
            # The lowering pass has already rebuilt the graph. A second generic
            # rebuild would discard the structural recipe and its cost features.
            return change
        if change.operator == "boundary_constraint_probe":
            # Pass raw boundary candidate to rebuild once; preserve constraint violation if unrepairable
            chg = self.services.rebuild(change.fsir, change.touched, ctx)
            target_fsir = chg.fsir if fsir_id(chg.fsir) != fsir_id(parent_fsir) else change.fsir
            target_fsir = replace(
                target_fsir,
                profile=parent_fsir.profile,
                topology_id=parent_fsir.topology_id,
                workload=parent_fsir.workload,
                framework=parent_fsir.framework,
                revision=parent_fsir.revision,
            )
            merged_t = tuple(
                sorted(set(change.touched) | {l for l in chg.touched if l in LAYERS}, key=lambda l: LAYERS.index(l))
            )
            return Change(
                fsir=target_fsir,
                parent_ids=change.parent_ids,
                operator=change.operator,
                touched=merged_t or change.touched,
                issues=chg.issues,
            )

        cur_fsir = change.fsir
        dirty: Tuple[Layer, ...] = tuple(sorted(set(change.touched), key=lambda l: LAYERS.index(l))) or ("comm",)
        acc_touched: Set[Layer] = set(dirty)
        seen_states: Set[str] = {fsir_id(cur_fsir)}
        converged = False
        last_issues: Tuple[Issue, ...] = change.issues

        for _ in range(limit):
            chg = self.services.rebuild(cur_fsir, dirty, ctx)
            rebuilt = replace(
                chg.fsir,
                schema=parent_fsir.schema,
                phase=parent_fsir.phase,
                framework=parent_fsir.framework,
                revision=parent_fsir.revision,
                profile=parent_fsir.profile,
                topology_id=parent_fsir.topology_id,
                workload=parent_fsir.workload,
            )
            acc_touched.update(l for l in chg.touched if l in LAYERS)
            last_issues = chg.issues
            if chg.issues:
                cur_fsir = rebuilt
                converged = True
                break
            next_id = fsir_id(rebuilt)
            if next_id == fsir_id(cur_fsir):
                cur_fsir = rebuilt
                converged = True
                break
            if next_id in seen_states:
                # Cycle detected: rollback to parent_fsir
                cur_fsir = parent_fsir
                converged = False
                break
            seen_states.add(next_id)
            newly_changed = self._diff_layers(cur_fsir, rebuilt)
            cur_fsir = rebuilt
            if not newly_changed:
                converged = True
                break
            dirty = newly_changed
            acc_touched.update(newly_changed)

        if not converged:
            cur_fsir = parent_fsir

        actual_diff = self._diff_layers(parent_fsir, cur_fsir)
        acc_touched.update(actual_diff)
        final_touched = tuple(sorted(acc_touched, key=lambda l: LAYERS.index(l))) or change.touched
        return Change(
            fsir=cur_fsir,
            parent_ids=change.parent_ids,
            operator=change.operator,
            touched=final_touched,
            issues=last_issues,
        )

    @staticmethod
    def _verify_result_identity(candidate: Candidate, ctx: RunContext, result: Result) -> None:
        expected_fid = fsir_id(candidate.fsir)
        if (
            candidate.genome.fsir_id != expected_fid
            or result.run_id != ctx.run_id
            or result.trial_id != ctx.trial_id
            or result.context_id != ctx.context_id
            or result.fsir_id != expected_fid
            or result.genome_id != candidate.genome.genome_id
        ):
            raise ValueError("result identity does not match candidate and trial context")

    def _undo_single_layer(self, child_fsir: FSIR, parent_fsir: FSIR, layer: Layer) -> FSIR:
        if layer == "sched":
            return replace(child_fsir, sched=parent_fsir.sched)
        if layer == "parallel":
            return replace(child_fsir, parallel=parent_fsir.parallel)
        if layer == "graph":
            return replace(
                child_fsir,
                graph=parent_fsir.graph,
                options=replace(
                    child_fsir.options,
                    moe_overlap=parent_fsir.options.moe_overlap,
                    enable_passes=parent_fsir.options.enable_passes,
                    precompiled=parent_fsir.options.precompiled,
                    alloc_on_compute=parent_fsir.options.alloc_on_compute,
                    dw_detach=parent_fsir.options.dw_detach,
                ),
            )
        if layer == "comm":
            return replace(
                child_fsir,
                comm=parent_fsir.comm,
                options=replace(
                    child_fsir.options,
                    moe_mc2=parent_fsir.options.moe_mc2,
                    tp_mc2=parent_fsir.options.tp_mc2,
                    hccl_adaptive=parent_fsir.options.hccl_adaptive,
                    dispatch_quant=parent_fsir.options.dispatch_quant,
                ),
            )
        return replace(child_fsir, kir=parent_fsir.kir)

    def _record_episode(self, episode: Episode, fsir: FSIR) -> None:
        self.consolidator.register_fsir(fsir)
        self.services.record(episode)
        self.stm.record(episode)
        self.ltm.record(episode, fsir=fsir)

    def run(self, initial: Candidate, ctx: RunContext) -> Archive:
        """Execute deterministic multi-generation EvoTrain RSI loop with Astra persistence."""
        init_fid = fsir_id(initial.fsir)
        if initial.genome.fsir_id != init_fid:
            raise ValueError("initial candidate genome.fsir_id mismatch")
        if (
            initial.fsir.profile != ctx.profile.id
            or initial.fsir.topology_id != ctx.topology.topology_id
        ):
            raise ValueError("initial candidate profile or topology_id mismatch with RunContext")

        self._active_ctx = ctx
        all_episodes: List[Episode] = []
        candidates_by_fsir: Dict[str, Candidate] = {init_fid: initial}
        applied_atoms_by_genome: Dict[str, Tuple[str, ...]] = {initial.genome.genome_id: ()}
        evaluated_v1_fsirs: Set[str] = set()

        # Slot 0: Baseline V0 gate -> V1 simulation
        base_ctx = self.services.new_trial(ctx, 0)
        next_slot = 1

        base_v0 = self.services.validate(initial, base_ctx)
        self._verify_result_identity(initial, base_ctx, base_v0)
        if base_v0.verdict != "pass":
            base_fail_ep = Episode(
                trial_id=base_ctx.trial_id,
                run_id=base_ctx.run_id,
                genome=initial.genome,
                result=base_v0,
                baseline_id=None,
                atom_ids=(),
                lesson_ids=tuple(dict.fromkeys(i.lesson_id for i in base_v0.issues if i.lesson_id)),
                reward=0.0,
            )
            self._record_episode(base_fail_ep, initial.fsir)
            raise ValueError("baseline failed V0 validation")

        base_sim = self.services.simulate(initial, base_ctx)
        base_res = base_sim.result
        self._verify_result_identity(initial, base_ctx, base_res)
        if base_res.verdict != "pass" or base_res.metrics is None:
            base_sim_fail = Episode(
                trial_id=base_ctx.trial_id,
                run_id=base_ctx.run_id,
                genome=initial.genome,
                result=base_res,
                baseline_id=None,
                atom_ids=(),
                lesson_ids=tuple(dict.fromkeys(i.lesson_id for i in base_res.issues if i.lesson_id)),
                reward=0.0,
            )
            self._record_episode(base_sim_fail, initial.fsir)
            if base_res.verdict in ("unsupported", "inconclusive"):
                raise LookupError("baseline evidence unavailable")
            raise ValueError("baseline failed V1 simulation")

        self.archive.set_baseline(
            base_res.metrics,
            level=base_res.level,
            context_id=base_res.context_id,
            calibration_id=base_res.calibration_id,
        )
        self.archive.insert(initial, base_res)
        self.surrogate.observe(initial.fsir, base_res.metrics)
        self.surrogate.mark_cell(behavior_cell(initial.fsir))
        evaluated_v1_fsirs.add(init_fid)

        base_ep = Episode(
            trial_id=base_ctx.trial_id,
            run_id=base_ctx.run_id,
            genome=initial.genome,
            result=base_res,
            baseline_id=None,
            atom_ids=(),
            lesson_ids=(),
            reward=0.0,
        )
        self._record_episode(base_ep, initial.fsir)
        all_episodes.append(base_ep)

        if self.enable_v15:
            from .virtual_runtime.integration import SearchGate
            self.v15_gate = SearchGate(self.store or getattr(self.services, "store", None), ctx, self.v15_top_k)
            if hasattr(self.services, "v15_gate"):
                self.services.v15_gate = self.v15_gate
            self.v15_gate.evaluate(all_episodes, lambda fid: candidates_by_fsir[fid].fsir, ctx)

        if self.budget.generations <= 0:
            snap0 = self.archive.snapshot(credits=self.aos.credits())
            self.services.freeze(0, snap0)
            return snap0

        scope_base = f"{initial.fsir.workload.model}:{initial.fsir.framework}"
        v0_scope = f"{scope_base}:V0"
        v1_scope = f"{scope_base}:{base_res.level}"
        stagnant_count = 0

        for generation in range(self.budget.generations):
            frozen_before = self.archive.snapshot(level=base_res.level, credits=self.aos.credits())
            prev_frontier_metrics = frozenset(p.metrics for p in frozen_before.frontier)
            # Identical metrics in another niche preserve diversity but do not reset patience.
            prev_cells_metrics = frozenset(
                p.metrics for pts in frozen_before.cells.values() for p in pts
            )

            # Build frozen parent lookup from prior generations
            frozen_elites: List[Candidate] = [
                candidates_by_fsir[pt.fsir_id]
                for pts in frozen_before.cells.values()
                for pt in pts
                if pt.fsir_id in candidates_by_fsir
            ] or [initial]
            frozen_cells: List[Tuple[Candidate, ...]] = [
                tuple(candidates_by_fsir[pt.fsir_id] for pt in pts if pt.fsir_id in candidates_by_fsir)
                for _, pts in sorted(frozen_before.cells.items())
            ]
            frozen_cells = [c for c in frozen_cells if c]

            # pool items: (proposal_slot, trial_ctx, child_cand, parent_cand, v0_gate, atom_ids, lesson_ids)
            validated_pool: List[
                Tuple[int, RunContext, Candidate, Candidate, Result, Tuple[str, ...], Tuple[str, ...]]
            ] = []
            pool_fsir_ids: Set[str] = set()
            pending_ops: Set[str] = set()
            tried_ops_prior: Set[str] = {c.operator for c in self.aos.credits()}

            # Reserve early slots for applicable structural plans. Revisit the
            # fastest validated parent to compose transforms across generations.
            fastest = min((ep for ep in all_episodes if ep.result.metrics and ep.result.verdict == "pass"
                           and ep.result.fsir_id in candidates_by_fsir),
                          key=lambda ep: ep.result.metrics.step_ns)
            if self.v15_gate:
                fastest = self.v15_gate.winner
                failed = {fid for fid, r in self.v15_gate.results.items() if not r.passed}
                frozen_cells = [tuple(c for c in cell if c.genome.fsir_id not in failed)
                                for cell in frozen_cells]
                frozen_cells = [cell for cell in frozen_cells if cell]
                frozen_elites = [c for c in frozen_elites if c.genome.fsir_id not in failed]
            leader = candidates_by_fsir[fastest.result.fsir_id]
            menu = []
            if getattr(self.services, "structural_search", False):
                f = leader.fsir
                menu = ["enable_fused_ascend_kernels"]
                if ctx.profile.data_bucket.startswith("T03.") or "varlen" in ctx.profile.rules:
                    menu.insert(0, "enable_varlen_thd_packing")
                if f.parallel.dp_shard * f.parallel.dp_replicate > 1:
                    menu.append("enable_dist_opt_overlap")
                if f.workload.experts and f.parallel.ep > 1:
                    menu.append("enable_graph_auto_ep_overlap")
                if f.sched.recompute == "full" or f.framework == "torchtitan_npu":
                    menu.append("enable_selective_recompute_and_vopt")
                if ctx.profile.data_bucket.startswith(("R02.", "R03.")):
                    menu.insert(0, "enable_rl_actor_rollout_disagg")
                menu = [op for op in menu if op not in active_transforms(f)]
                if self.v15_gate:
                    priorities = self.v15_gate.priorities
                    remat = "enable_selective_recompute_and_vopt"
                    if remat in priorities and remat not in active_transforms(f) and remat not in menu:
                        menu.append(remat)
                    menu.sort(key=lambda op: priorities.index(op) if op in priorities else len(priorities))
            for local_slot in range(max(0, self.budget.proposals)):
                sub_seed = int(digest([self.seed, generation, local_slot])[:16], 16)
                slot_rng = random.Random(sub_seed)

                # Sample occupied cell uniformly, then elite uniformly from frozen snapshot
                if frozen_cells:
                    cell_group = frozen_cells[slot_rng.randrange(len(frozen_cells))]
                    parent = cell_group[slot_rng.randrange(len(cell_group))]
                else:
                    parent = initial

                # Open KIR hotspot operators after system bottleneck pass (gen >= 1, or late gen 0 if 1-gen run)
                kir_unlocked = generation >= 1 or (self.budget.generations == 1 and local_slot >= 4)
                active_ops: Tuple[str, ...] = ALL_OPERATORS if kir_unlocked else SYSTEM_OPERATORS

                unpulled_ops = [
                    op for op in active_ops if op not in tried_ops_prior and op not in pending_ops
                ]
                if local_slot < len(menu):
                    parent, chosen_op = leader, menu[local_slot]
                elif unpulled_ops:
                    chosen_op = self.aos.choose(v1_scope, unpulled_ops, slot_rng)
                else:
                    # Exclude single-shot boundary probe once already tried so budget focuses on positive search
                    positive_ops = [op for op in active_ops if op != "boundary_constraint_probe"] or list(active_ops)
                    chosen_op = self.aos.choose(v1_scope, positive_ops, slot_rng)
                pending_ops.add(chosen_op)
                layer_hint: Optional[Layer] = None
                for lyr in LAYERS:
                    if chosen_op.startswith(lyr):
                        layer_hint = lyr
                        break

                global_slot = next_slot
                next_slot += 1
                trial_ctx = self.services.new_trial(ctx, global_slot)

                signals: List[str] = [parent.fsir.comm.dispatcher, parent.fsir.graph.mode]
                if parent.fsir.workload.experts > 0:
                    signals.append("moe")
                query = Query(
                    framework=parent.fsir.framework,
                    profile=parent.fsir.profile,
                    layer=layer_hint,
                    terms=(chosen_op, parent.fsir.workload.model, ctx.profile.data_bucket.split(".")[0]),
                    signals=tuple(dict.fromkeys(signals)),
                    dead_ends=self.stm.dead_ends(ctx.run_id)[:16],
                    top_k=5,
                )
                retrieval = self.services.retrieve(query, trial_ctx)
                self._active_hits = tuple(h.atom_id for h in retrieval.hits)
                hit_lessons = tuple(
                    dict.fromkeys(lid for h in retrieval.hits for lid in h.lesson_ids)
                )

                # Occasionally perform crossover when multiple distinct elites exist
                if (
                    len(frozen_elites) >= 2
                    and chosen_op not in STRUCTURAL_OPERATORS
                    and chosen_op not in ("boundary_constraint_probe", "kir_guided_mutate", "hgr_atom_mutate")
                    and local_slot == self.budget.proposals - 1
                    and generation >= 1
                ):
                    mates = [e for e in frozen_elites if fsir_id(e.fsir) != fsir_id(parent.fsir)]
                    if mates:
                        mate = mates[slot_rng.randrange(len(mates))]
                        raw_change = self.crossover(parent, mate, slot_rng)
                    else:
                        raw_change = self.mutate(parent, chosen_op, slot_rng)
                else:
                    raw_change = self.mutate(parent, chosen_op, slot_rng)
                cand_applied_atoms: Tuple[str, ...] = self._last_applied_atoms

                closed_change = self._rebuild_closure(raw_change, parent.fsir, trial_ctx, limit=8)
                if fsir_id(closed_change.fsir) == fsir_id(parent.fsir):
                    cand_applied_atoms = ()

                # Retry once with an alternate positive operator if mutation collapsed to an already-seen FSIR
                cand_fid = fsir_id(closed_change.fsir)
                if (
                    closed_change.operator != "boundary_constraint_probe"
                    and not closed_change.issues
                    and (
                        cand_fid in evaluated_v1_fsirs
                        or cand_fid in pool_fsir_ids
                        or self.stm.is_taboo(cand_fid, trial_ctx.context_id, "*")
                    )
                ):
                    fallback_ops = [
                        op
                        for op in active_ops
                        if op not in (chosen_op, "boundary_constraint_probe")
                    ]
                    slot_rng.shuffle(fallback_ops)
                    found_alt = False
                    for alt_op in fallback_ops:
                        alt_raw = self.mutate(parent, alt_op, slot_rng)
                        alt_atoms = self._last_applied_atoms
                        alt_closed = self._rebuild_closure(alt_raw, parent.fsir, trial_ctx, limit=8)
                        alt_fid = fsir_id(alt_closed.fsir)
                        if (
                            alt_fid not in evaluated_v1_fsirs
                            and alt_fid not in pool_fsir_ids
                            and not self.stm.is_taboo(alt_fid, trial_ctx.context_id, "*")
                        ):
                            closed_change = alt_closed
                            cand_fid = alt_fid
                            cand_applied_atoms = alt_atoms if alt_fid != fsir_id(parent.fsir) else ()
                            found_alt = True
                            break
                    if not found_alt and len(fallback_ops) >= 2:
                        step1 = self.mutate(parent, fallback_ops[0], slot_rng)
                        step1_atoms = self._last_applied_atoms
                        mid_cand = Candidate(fsir=step1.fsir, genome=parent.genome)
                        step2 = self.mutate(mid_cand, fallback_ops[1], slot_rng)
                        step2_atoms = self._last_applied_atoms
                        combo_raw = Change(
                            fsir=step2.fsir,
                            parent_ids=(parent.genome.genome_id,),
                            operator=step1.operator,
                            touched=tuple(sorted(set(step1.touched) | set(step2.touched), key=lambda l: LAYERS.index(l))),
                        )
                        combo_closed = self._rebuild_closure(combo_raw, parent.fsir, trial_ctx, limit=8)
                        combo_fid = fsir_id(combo_closed.fsir)
                        if (
                            combo_fid not in evaluated_v1_fsirs
                            and combo_fid not in pool_fsir_ids
                            and not self.stm.is_taboo(combo_fid, trial_ctx.context_id, "*")
                        ):
                            closed_change = combo_closed
                            cand_fid = combo_fid
                            cand_applied_atoms = (
                                tuple(dict.fromkeys((*step1_atoms, *step2_atoms)))
                                if combo_fid != fsir_id(parent.fsir)
                                else ()
                            )

                if (
                    not cand_applied_atoms
                    and closed_change.operator == "regime_subtree_crossover"
                    and cand_fid != fsir_id(parent.fsir)
                ):
                    inherited: List[str] = []
                    for pid in closed_change.parent_ids:
                        inherited.extend(applied_atoms_by_genome.get(pid, ()))
                    cand_applied_atoms = tuple(dict.fromkeys(inherited))

                if (
                    not cand_applied_atoms
                    and "ascend_infra_bench" in ctx.profile.rules
                    and cand_fid != fsir_id(parent.fsir)
                ):
                    if closed_change.operator in STRUCTURAL_OPERATORS:
                        cand_applied_atoms = tuple(
                            aid for aid in self._active_hits if aid.startswith("ATOM-GPU2ASCEND-")
                        )[:1]
                    elif active_transforms(closed_change.fsir):
                        cand_applied_atoms = applied_atoms_by_genome.get(parent.genome.genome_id, ())

                child_genome = make_genome(
                    fsir=closed_change.fsir,
                    parent_ids=closed_change.parent_ids,
                    operator=closed_change.operator,
                    touched=closed_change.touched,
                    seed=sub_seed,
                    generation=generation + 1,
                )
                child = Candidate(fsir=closed_change.fsir, genome=child_genome)

                gate = self.services.validate(child, trial_ctx)
                self._verify_result_identity(child, trial_ctx, gate)
                if closed_change.issues and closed_change.operator in STRUCTURAL_OPERATORS:
                    gate = replace(gate, verdict="reject", issues=gate.issues + closed_change.issues)
                if gate.verdict != "pass" and closed_change.operator not in ("hgr_atom_mutate", "rsi_feedback_mutate", "kir_guided_mutate"):
                    cand_applied_atoms = ()
                issue_lessons = tuple(
                    dict.fromkeys((*hit_lessons, *(i.lesson_id for i in gate.issues if i.lesson_id)))
                )
                applied_atoms = tuple(dict.fromkeys(cand_applied_atoms))
                applied_atoms_by_genome[child_genome.genome_id] = applied_atoms

                if gate.verdict != "pass":
                    # V0 reject: baseline_id MUST be None (no V0 baseline exists)
                    self.aos.record(child.genome, gate, 0.0, {}, scope=v0_scope)
                    rej_ep = Episode(
                        trial_id=trial_ctx.trial_id,
                        run_id=trial_ctx.run_id,
                        genome=child.genome,
                        result=gate,
                        baseline_id=None,
                        atom_ids=applied_atoms,
                        lesson_ids=issue_lessons,
                        reward=0.0,
                    )
                    self._record_episode(rej_ep, child.fsir)
                    all_episodes.append(rej_ep)
                    continue

                if cand_fid in evaluated_v1_fsirs or cand_fid in pool_fsir_ids:
                    # Record V0 validation episode so trial_ctx is never dangling in Manifest
                    dup_ep = Episode(
                        trial_id=trial_ctx.trial_id,
                        run_id=trial_ctx.run_id,
                        genome=child.genome,
                        result=gate,
                        baseline_id=None,
                        atom_ids=applied_atoms,
                        lesson_ids=issue_lessons,
                        reward=0.0,
                    )
                    self._record_episode(dup_ep, child.fsir)
                    all_episodes.append(dup_ep)
                    continue

                pool_fsir_ids.add(cand_fid)
                validated_pool.append(
                    (global_slot, trial_ctx, child, parent, gate, applied_atoms, issue_lessons)
                )

            # Surrogate pre-screening + exploration quota + guaranteed coverage of uncredited V1 layers
            gen_rng = random.Random(int(digest([self.seed, "surrogate", generation])[:16], 16))
            max_replays = max(0, int(self.budget.replays))
            pool_cands = [item[2] for item in validated_pool]
            credited_v1_layers = {c.layer for c in self.aos.credits(level=base_res.level)}
            missing_layers = [lyr for lyr in LAYERS if lyr not in credited_v1_layers]
            pinned_cands: List[Candidate] = []
            pinned_fids: Set[str] = set()
            for lyr in missing_layers:
                if len(pinned_cands) >= max_replays:
                    break
                for cand_item in pool_cands:
                    cfid = fsir_id(cand_item.fsir)
                    if lyr in cand_item.genome.touched and cfid not in pinned_fids:
                        pinned_cands.append(cand_item)
                        pinned_fids.add(cfid)
                        break
            rem_pool = [c for c in pool_cands if fsir_id(c.fsir) not in pinned_fids]
            surrogate_picks = self.surrogate.select(rem_pool, max_replays - len(pinned_cands), gen_rng)
            selected_cands = pinned_cands + surrogate_picks
            selected_fids = {fsir_id(c.fsir) for c in selected_cands}

            # Record unselected V0-validated trials cleanly (level="V0", baseline_id=None)
            selected_entries = []
            for entry in validated_pool:
                g_slot, t_ctx, child, parent, gate, app_atoms, iss_lessons = entry
                if fsir_id(child.fsir) not in selected_fids:
                    v0_ep = Episode(
                        trial_id=t_ctx.trial_id,
                        run_id=t_ctx.run_id,
                        genome=child.genome,
                        result=gate,
                        baseline_id=None,
                        atom_ids=app_atoms,
                        lesson_ids=iss_lessons,
                        reward=0.0,
                    )
                    self._record_episode(v0_ep, child.fsir)
                    all_episodes.append(v0_ep)
                else:
                    selected_entries.append(entry)

            # Commit simulated candidates deterministically in ascending slot order
            selected_entries.sort(key=lambda item: item[0])
            remaining_replays = max_replays

            for idx, entry in enumerate(selected_entries):
                g_slot, t_ctx, child, parent, gate, app_atoms, iss_lessons = entry
                if remaining_replays <= 0:
                    v0_ep = Episode(
                        trial_id=t_ctx.trial_id,
                        run_id=t_ctx.run_id,
                        genome=child.genome,
                        result=gate,
                        baseline_id=None,
                        atom_ids=app_atoms,
                        lesson_ids=iss_lessons,
                        reward=0.0,
                    )
                    self._record_episode(v0_ep, child.fsir)
                    all_episodes.append(v0_ep)
                    continue

                remaining_replays -= 1
                sim = self.services.simulate(child, t_ctx)
                res = sim.result
                self._verify_result_identity(child, t_ctx, res)
                cid = fsir_id(child.fsir)
                evaluated_v1_fsirs.add(cid)
                candidates_by_fsir[cid] = child

                if res.verdict == "pass" and res.metrics is not None:
                    gain = self.archive.insert(child, res)
                    self.surrogate.observe(child.fsir, res.metrics)
                    self.surrogate.mark_cell(behavior_cell(child.fsir))
                else:
                    gain = 0.0

                # Single-layer undo ablation if multi-layer win and replay budget allows after queued primaries
                ablations: Dict[str, float] = {}
                queued_primaries_left = len(selected_entries) - idx - 1
                spare_replays = remaining_replays - queued_primaries_left
                if (
                    gain > 0.0
                    and len(child.genome.touched) > 1
                    and spare_replays >= len(child.genome.touched)
                    and res.metrics is not None
                ):
                    joint_hv = self.archive.estimate_hypervolume([res.metrics], base_res.metrics)
                    ablation_ok = True
                    temp_marginals: Dict[str, float] = {}
                    for lyr in child.genome.touched:
                        undone_fsir = self._undo_single_layer(child.fsir, parent.fsir, lyr)
                        other_layers = tuple(l for l in child.genome.touched if l != lyr) or (lyr,)
                        undo_raw = Change(
                            fsir=undone_fsir,
                            parent_ids=(child.genome.genome_id,),
                            operator=f"ablate_{lyr}",
                            touched=other_layers,
                        )
                        undo_closed = self._rebuild_closure(undo_raw, parent.fsir, ctx, limit=4)
                        abl_slot = next_slot
                        next_slot += 1
                        abl_ctx = self.services.new_trial(ctx, abl_slot)
                        abl_genome = make_genome(
                            fsir=undo_closed.fsir,
                            parent_ids=(child.genome.genome_id,),
                            operator=f"ablate_{lyr}",
                            touched=undo_closed.touched,
                            seed=int(digest([self.seed, "ablate", abl_slot])[:16], 16),
                            generation=generation + 1,
                        )
                        abl_cand = Candidate(fsir=undo_closed.fsir, genome=abl_genome)
                        abl_gate = self.services.validate(abl_cand, abl_ctx)
                        self._verify_result_identity(abl_cand, abl_ctx, abl_gate)
                        if abl_gate.verdict != "pass":
                            abl_fail_ep = Episode(
                                trial_id=abl_ctx.trial_id,
                                run_id=abl_ctx.run_id,
                                genome=abl_cand.genome,
                                result=abl_gate,
                                baseline_id=None,
                                atom_ids=(),
                                lesson_ids=tuple(
                                    dict.fromkeys(i.lesson_id for i in abl_gate.issues if i.lesson_id)
                                ),
                                reward=0.0,
                            )
                            self._record_episode(abl_fail_ep, abl_cand.fsir)
                            all_episodes.append(abl_fail_ep)
                            ablation_ok = False
                            break

                        remaining_replays -= 1
                        abl_sim = self.services.simulate(abl_cand, abl_ctx)
                        abl_res = abl_sim.result
                        self._verify_result_identity(abl_cand, abl_ctx, abl_res)
                        abl_base_id = base_ctx.trial_id if abl_res.level == base_res.level else None
                        abl_ep = Episode(
                            trial_id=abl_ctx.trial_id,
                            run_id=abl_ctx.run_id,
                            genome=abl_cand.genome,
                            result=abl_res,
                            baseline_id=abl_base_id,
                            atom_ids=(),
                            lesson_ids=tuple(
                                dict.fromkeys(i.lesson_id for i in abl_res.issues if i.lesson_id)
                            ),
                            reward=0.0,
                        )
                        self._record_episode(abl_ep, abl_cand.fsir)
                        all_episodes.append(abl_ep)

                        if abl_res.verdict != "pass" or abl_res.metrics is None:
                            ablation_ok = False
                            break
                        without_hv = self.archive.estimate_hypervolume([abl_res.metrics], base_res.metrics)
                        temp_marginals[lyr] = max(0.0, joint_hv - without_hv)

                    if ablation_ok and sum(temp_marginals.values()) > 0.0:
                        ablations = temp_marginals

                self.aos.record(child.genome, res, gain, ablations, scope=v1_scope)
                all_lessons = tuple(
                    dict.fromkeys((*iss_lessons, *(i.lesson_id for i in res.issues if i.lesson_id)))
                )
                ep_base_id = base_ctx.trial_id if res.level == base_res.level else None
                ep = Episode(
                    trial_id=t_ctx.trial_id,
                    run_id=t_ctx.run_id,
                    genome=child.genome,
                    result=res,
                    baseline_id=ep_base_id,
                    atom_ids=app_atoms,
                    lesson_ids=all_lessons,
                    reward=gain,
                )
                self._record_episode(ep, child.fsir)
                all_episodes.append(ep)

            if self.v15_gate:
                self.v15_gate.evaluate(all_episodes, lambda fid: candidates_by_fsir[fid].fsir, ctx)

            # Consolidate virtual RSI patterns & failure lessons, feeding back into next generation
            c_atoms, _, _ = self.consolidator.consolidate(all_episodes, ())
            self._feedback_atoms = c_atoms

            # Freeze and commit generation snapshot via Services
            current_credits = tuple(self.aos.credits())
            self.archive.set_credits(current_credits)
            self.archive.record_generation(generation, level=base_res.level)
            gen_snapshot = self.archive.snapshot(credits=current_credits)
            self.services.freeze(generation, gen_snapshot)

            cur_level_snap = self.archive.snapshot(level=base_res.level, credits=current_credits)
            cur_frontier_metrics = frozenset(p.metrics for p in cur_level_snap.frontier)
            cur_cells_metrics = frozenset(
                p.metrics for pts in cur_level_snap.cells.values() for p in pts
            )
            if cur_frontier_metrics == prev_frontier_metrics and cur_cells_metrics == prev_cells_metrics:
                stagnant_count += 1
            else:
                stagnant_count = 0

            if self.budget.patience > 0 and stagnant_count >= self.budget.patience:
                break

        self._active_hits = ()
        return self.archive.snapshot(credits=self.aos.credits())
