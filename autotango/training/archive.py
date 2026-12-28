"""5D Pareto MAP-Elites archive with fixed-box hypervolume increments and level isolation."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import Credit, FSIR, Metrics, Point, Result, fsir_id
from .ports import Archive, Candidate

_LEVEL_ORDER: Dict[str, int] = {"V3": 0, "V2": 1, "V1": 2, "V0": 3}


def dominates(a: Metrics, b: Metrics) -> bool:
    """Exact 5D Pareto dominance: maximize mfu, minimize step_ns, peak_hbm_bytes, bubble, comm."""
    not_worse = (
        a.mfu >= b.mfu
        and a.step_ns <= b.step_ns
        and a.peak_hbm_bytes <= b.peak_hbm_bytes
        and a.bubble_ratio <= b.bubble_ratio
        and a.comm_exposed_ratio <= b.comm_exposed_ratio
    )
    if not not_worse:
        return False
    return (
        a.mfu > b.mfu
        or a.step_ns < b.step_ns
        or a.peak_hbm_bytes < b.peak_hbm_bytes
        or a.bubble_ratio < b.bubble_ratio
        or a.comm_exposed_ratio < b.comm_exposed_ratio
    )


def behavior_cell(fsir: FSIR) -> Tuple[str, ...]:
    """Keep the original prefix and isolate tensor, shard and rematerialization choices."""
    pp_bin = str(max(1, int(fsir.parallel.pp)).bit_length() - 1)
    ep_bin = str(max(1, int(fsir.parallel.ep)).bit_length() - 1)
    prefix = (pp_bin, ep_bin, fsir.graph.mode, fsir.comm.dispatcher)
    axes = (str(fsir.parallel.tp), str(fsir.parallel.dp_shard), fsir.sched.recompute)
    # The v4 wire key denotes the unsharded, non-recomputed default.
    return prefix if axes == ("1", "1", "none") else prefix + axes


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _minimization_coords(metrics: Metrics) -> Tuple[float, float, float, float, float]:
    return (
        -float(metrics.mfu),
        float(metrics.step_ns),
        float(metrics.peak_hbm_bytes),
        float(metrics.bubble_ratio),
        float(metrics.comm_exposed_ratio),
    )


def _normalized_box_coords(metrics: Metrics, baseline: Metrics) -> Tuple[float, float, float, float, float]:
    """Project Metrics into the fixed [0, 1]^5 minimization reference box relative to baseline."""
    base_step = max(1, int(baseline.step_ns))
    base_hbm = int(baseline.peak_hbm_bytes)
    if base_hbm > 0:
        hbm_norm = _clamp01(metrics.peak_hbm_bytes / (2.0 * base_hbm))
    else:
        hbm_norm = 0.0 if metrics.peak_hbm_bytes == 0 else 1.0
    return (
        _clamp01(1.0 - float(metrics.mfu)),
        _clamp01(metrics.step_ns / (2.0 * base_step)),
        hbm_norm,
        _clamp01(float(metrics.bubble_ratio)),
        _clamp01(float(metrics.comm_exposed_ratio)),
    )


def _point_sort_key(point: Point) -> Tuple[int, int, int, float, float, float, str]:
    m = point.metrics
    return (
        _LEVEL_ORDER.get(point.level, 99),
        int(m.step_ns),
        int(m.peak_hbm_bytes),
        -float(m.mfu),
        float(m.bubble_ratio),
        float(m.comm_exposed_ratio),
        point.fsir_id,
    )


def _pareto_filter(points: Sequence[Point]) -> List[Point]:
    """Order-invariant non-dominated filtering with equal-Metrics dedup by min fsir_id."""
    by_metrics: Dict[Metrics, Point] = {}
    for pt in points:
        existing = by_metrics.get(pt.metrics)
        if existing is None or pt.fsir_id < existing.fsir_id:
            by_metrics[pt.metrics] = pt
    unique_pts = list(by_metrics.values())
    frontier: List[Point] = []
    for candidate in unique_pts:
        if any(dominates(other.metrics, candidate.metrics) for other in unique_pts if other is not candidate):
            continue
        frontier.append(candidate)
    frontier.sort(key=_point_sort_key)
    return frontier


def _crowding_distances(points: Sequence[Point]) -> Dict[str, float]:
    """Normalized 5D crowding distance; boundary extremes get +inf."""
    n = len(points)
    if n == 0:
        return {}
    if n <= 2:
        return {p.fsir_id: math.inf for p in points}
    dist: Dict[str, float] = {p.fsir_id: 0.0 for p in points}
    coords = {p.fsir_id: _minimization_coords(p.metrics) for p in points}
    for dim in range(5):
        ordered = sorted(points, key=lambda p: (coords[p.fsir_id][dim], p.fsir_id))
        lo = coords[ordered[0].fsir_id][dim]
        hi = coords[ordered[-1].fsir_id][dim]
        span = hi - lo
        if span <= 0.0:
            continue
        dist[ordered[0].fsir_id] = math.inf
        dist[ordered[-1].fsir_id] = math.inf
        for idx in range(1, n - 1):
            fid = ordered[idx].fsir_id
            if math.isinf(dist[fid]):
                continue
            gap = coords[ordered[idx + 1].fsir_id][dim] - coords[ordered[idx - 1].fsir_id][dim]
            dist[fid] += gap / span
    return dist


def _prune_cell(points: Sequence[Point], limit: int = 8) -> Tuple[Point, ...]:
    """Order-invariant cell pruning to at most `limit` non-dominated points."""
    active = _pareto_filter(points)
    while len(active) > limit:
        distances = _crowding_distances(active)
        # Evict smallest crowding distance; on tie evict lexicographically largest fsir_id
        victim = min(
            active,
            key=lambda p: (
                1 if math.isinf(distances[p.fsir_id]) else 0,
                0.0 if math.isinf(distances[p.fsir_id]) else distances[p.fsir_id],
            )
            + (-1,),
        )
        # Explicit deterministic tie-breaker across all active points:
        best_victim = active[0]
        best_is_inf = math.isinf(distances[best_victim.fsir_id])
        best_dist = distances[best_victim.fsir_id]
        for pt in active[1:]:
            pt_is_inf = math.isinf(distances[pt.fsir_id])
            pt_dist = distances[pt.fsir_id]
            if (pt_is_inf, pt_dist) < (best_is_inf, best_dist):
                best_victim = pt
                best_is_inf = pt_is_inf
                best_dist = pt_dist
            elif (pt_is_inf, pt_dist) == (best_is_inf, best_dist) and pt.fsir_id > best_victim.fsir_id:
                best_victim = pt
        _ = victim
        active = [pt for pt in active if pt.fsir_id != best_victim.fsir_id]
    active.sort(key=_point_sort_key)
    return tuple(active)


@dataclass
class _EvidencePartition:
    level: str
    context_id: str
    calibration_id: Optional[str]
    baseline: Optional[Metrics] = None
    covered_mask: int = 0
    seen_trials: Dict[str, str] = field(default_factory=dict)
    points_by_fsir: Dict[str, Point] = field(default_factory=dict)
    cell_points: Dict[Tuple[str, ...], Dict[str, Point]] = field(default_factory=dict)


class ParetoMapElites:
    """Level- and context-isolated 5D Pareto MAP-Elites archive."""

    def __init__(
        self,
        seed: int = 17,
        max_per_cell: int = 8,
        sample_count: int = 4096,
        baseline: Optional[Metrics] = None,
    ) -> None:
        if max_per_cell <= 0 or sample_count <= 0:
            raise ValueError("max_per_cell and sample_count must be positive")
        self.seed = int(seed)
        self.max_per_cell = int(max_per_cell)
        self.sample_count = int(sample_count)
        self._default_baseline = baseline
        rng = random.Random(self.seed)
        self._samples: Tuple[Tuple[float, float, float, float, float], ...] = tuple(
            (rng.random(), rng.random(), rng.random(), rng.random(), rng.random())
            for _ in range(self.sample_count)
        )
        self._partitions: Dict[Tuple[str, str, Optional[str]], _EvidencePartition] = {}
        self._credits: Tuple[Credit, ...] = ()
        self.generation_history: Dict[int, Tuple[Point, ...]] = {}

    def set_baseline(
        self,
        metrics: Metrics,
        level: str = "V1",
        context_id: str = "",
        calibration_id: Optional[str] = None,
    ) -> None:
        self._default_baseline = metrics
        key = (level, context_id, calibration_id)
        part = self._partitions.get(key)
        if part is None:
            part = _EvidencePartition(level=level, context_id=context_id, calibration_id=calibration_id)
            self._partitions[key] = part
        if part.baseline is None:
            part.baseline = metrics

    def set_credits(self, credits: Sequence[Credit]) -> None:
        self._credits = tuple(credits)

    def invalidate_virtual(self, calibration_id: Optional[str] = None) -> None:
        """Invalidate virtual (V1) predictions when calibration changes; keep V2/V3 immutable."""
        to_remove = [
            key
            for key, part in self._partitions.items()
            if part.level in ("V0", "V1")
            and (calibration_id is None or part.calibration_id != calibration_id)
        ]
        for key in to_remove:
            del self._partitions[key]

    def _box_mask(self, coords: Tuple[float, float, float, float, float]) -> int:
        x0, x1, x2, x3, x4 = coords
        if x0 >= 1.0 or x1 >= 1.0 or x2 >= 1.0 or x3 >= 1.0 or x4 >= 1.0:
            return 0
        mask = 0
        for idx, (u0, u1, u2, u3, u4) in enumerate(self._samples):
            if x0 <= u0 and x1 <= u1 and x2 <= u2 and x3 <= u3 and x4 <= u4:
                mask |= 1 << idx
        return mask

    def estimate_hypervolume(
        self,
        points: Sequence[Metrics],
        baseline: Metrics,
    ) -> float:
        mask = 0
        for m in points:
            mask |= self._box_mask(_normalized_box_coords(m, baseline))
        return bin(mask).count("1") / float(self.sample_count)

    def insert(self, candidate: Candidate, result: Result) -> float:
        """Insert a validated/simulated candidate into its evidence bucket; return hypervolume gain."""
        actual_fid = fsir_id(candidate.fsir)
        if (
            candidate.genome.fsir_id != actual_fid
            or result.fsir_id != actual_fid
            or result.genome_id != candidate.genome.genome_id
        ):
            raise ValueError("candidate and result identity mismatch")
        if result.level == "V0" or result.verdict != "pass" or result.metrics is None:
            return 0.0
        m = result.metrics
        if (
            not (0.0 <= m.mfu <= 1.0)
            or m.step_ns <= 0
            or m.peak_hbm_bytes < 0
            or not (0.0 <= m.bubble_ratio <= 1.0)
            or not (0.0 <= m.comm_exposed_ratio <= 1.0)
        ):
            return 0.0
        if result.level in ("V2", "V3") and (result.backend != "npu" or not result.receipt_id):
            return 0.0

        part_key = (result.level, result.context_id, result.calibration_id)
        part = self._partitions.get(part_key)
        if part is None:
            part = _EvidencePartition(
                level=result.level,
                context_id=result.context_id,
                calibration_id=result.calibration_id,
                baseline=self._default_baseline,
            )
            self._partitions[part_key] = part

        if result.trial_id in part.seen_trials:
            if part.seen_trials[result.trial_id] != actual_fid:
                raise ValueError("conflicting fsir_id for existing trial_id")
            return 0.0
        part.seen_trials[result.trial_id] = actual_fid

        if part.baseline is None:
            part.baseline = m

        cell = behavior_cell(candidate.fsir)
        point = Point(
            trial_id=result.trial_id,
            fsir_id=actual_fid,
            level=result.level,
            generation=candidate.genome.generation,
            cell=cell,
            metrics=m,
        )

        # Duplicate fsir_id in this partition does not earn repeated reward
        if actual_fid in part.points_by_fsir:
            return 0.0

        # Check equal-Metrics or domination against existing points in this partition
        existing_points = list(part.points_by_fsir.values())
        is_dominated_or_equal = False
        equal_worse_id: Optional[str] = None
        for other in existing_points:
            if other.metrics == m:
                is_dominated_or_equal = True
                if actual_fid < other.fsir_id:
                    equal_worse_id = other.fsir_id
                break
            if dominates(other.metrics, m):
                is_dominated_or_equal = True
                break

        # Remove any existing points dominated by new point, or replaced by smaller fsir_id on equal Metrics
        to_delete = [
            fid
            for fid, other in part.points_by_fsir.items()
            if dominates(m, other.metrics) or fid == equal_worse_id
        ]
        for fid in to_delete:
            # Global dominance does not imply local dominance across behavior cells.
            part.points_by_fsir.pop(fid)

        # Update cell non-dominated map as well (a point dominated globally might still be non-dominated locally in its cell!)
        cell_map = part.cell_points.setdefault(cell, {})
        cell_equal_or_dom = False
        cell_replace_id: Optional[str] = None
        for fid, other in list(cell_map.items()):
            if other.metrics == m:
                cell_equal_or_dom = True
                if actual_fid < other.fsir_id:
                    cell_replace_id = fid
                break
            if dominates(other.metrics, m):
                cell_equal_or_dom = True
                break
        if not cell_equal_or_dom or cell_replace_id is not None:
            for fid, other in list(cell_map.items()):
                if dominates(m, other.metrics) or fid == cell_replace_id:
                    cell_map.pop(fid, None)
            cell_map[actual_fid] = point
            if len(cell_map) > self.max_per_cell:
                keep = _prune_cell(list(cell_map.values()), self.max_per_cell)
                part.cell_points[cell] = {p.fsir_id: p for p in keep}

        if is_dominated_or_equal and equal_worse_id is None:
            return 0.0

        part.points_by_fsir[actual_fid] = point
        if is_dominated_or_equal:
            # Equal metrics replacement by smaller fsir_id yields 0 hypervolume gain
            return 0.0

        pt_mask = self._box_mask(_normalized_box_coords(m, part.baseline))
        new_bits = pt_mask & ~part.covered_mask
        part.covered_mask |= pt_mask
        return bin(new_bits).count("1") / float(self.sample_count)

    def record_generation(self, generation: int, level: Optional[str] = None) -> Tuple[Point, ...]:
        snap = self.snapshot(level=level)
        self.generation_history[int(generation)] = snap.frontier
        return snap.frontier

    def known_cells(self, level: Optional[str] = None) -> Tuple[Tuple[str, ...], ...]:
        cells = set()
        for part in self._partitions.values():
            if level is not None and part.level != level:
                continue
            for cell, pts in part.cell_points.items():
                if pts:
                    cells.add(cell)
        return tuple(sorted(cells))

    def sample_parent_point(self, rng: random.Random, level: str = "V1") -> Optional[Point]:
        """Uniformly sample an occupied cell in `level`, then uniformly sample an elite in that cell."""
        occupied: List[Tuple[Tuple[str, ...], Tuple[Point, ...]]] = []
        for key in sorted(self._partitions, key=lambda k: (k[0], k[1], k[2] or "")):
            part = self._partitions[key]
            if part.level != level:
                continue
            for cell in sorted(part.cell_points.keys()):
                pts = _prune_cell(list(part.cell_points[cell].values()), self.max_per_cell)
                if pts:
                    occupied.append((cell, pts))
        if not occupied:
            return None
        _, chosen_cell_pts = occupied[rng.randrange(len(occupied))]
        return chosen_cell_pts[rng.randrange(len(chosen_cell_pts))]

    def snapshot(
        self,
        level: Optional[str] = None,
        credits: Optional[Sequence[Credit]] = None,
    ) -> Archive:
        """Build immutable Archive with level-isolated frontiers and <=8 points per cell."""
        frontier_list: List[Point] = []
        merged_cells: Dict[Tuple[str, ...], List[Point]] = {}

        for key in sorted(
            self._partitions.keys(),
            key=lambda k: (_LEVEL_ORDER.get(k[0], 99), k[1], k[2] or ""),
        ):
            part = self._partitions[key]
            if level is not None and part.level != level:
                continue
            part_frontier = _pareto_filter(list(part.points_by_fsir.values()))
            frontier_list.extend(part_frontier)
            for cell in sorted(part.cell_points.keys()):
                pruned = _prune_cell(list(part.cell_points[cell].values()), self.max_per_cell)
                if pruned:
                    merged_cells.setdefault(cell, []).extend(pruned)

        frontier_list.sort(key=_point_sort_key)
        cells_out: Dict[Tuple[str, ...], Tuple[Point, ...]] = {}
        for cell in sorted(merged_cells.keys()):
            pts = merged_cells[cell]
            # If single level, pts already has len <= max_per_cell; keep level isolation if multi-level
            levels_in_cell = {p.level for p in pts}
            if len(levels_in_cell) == 1:
                cells_out[cell] = _prune_cell(pts, self.max_per_cell)
            else:
                pts_sorted = sorted(pts, key=_point_sort_key)
                cells_out[cell] = tuple(pts_sorted)

        active_credits = tuple(credits) if credits is not None else self._credits
        return Archive(
            cells=cells_out,
            frontier=tuple(frontier_list),
            credits=active_credits,
        )
