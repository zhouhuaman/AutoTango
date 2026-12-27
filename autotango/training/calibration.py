"""Hardware-reference validation and Sim2Real calibration memory (Architecture §6.3)."""
from __future__ import annotations

import math
import statistics
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import Receipt, Result, digest
from .ports import Calibration

MIN_CALIBRATION_PAIRS = 5
MIN_HOLDOUT_PAIRS = 2
MAX_HOLDOUT_MAPE = 0.15
MAX_CONSECUTIVE_DRIFT_BATCHES = 2


def size_bucket(nbytes: int) -> str:
    """Bucket byte size logarithmically for calibration stratification."""
    if nbytes <= 0:
        return "0B"
    if nbytes <= 4096:
        return "le4KiB"
    if nbytes <= 65536:
        return "le64KiB"
    if nbytes <= 1048576:
        return "le1MiB"
    if nbytes <= 16777216:
        return "le16MiB"
    if nbytes <= 268435456:
        return "le256MiB"
    return "gt256MiB"


def skew_bucket(skew_ratio: float) -> str:
    """Bucket dynamic AllToAllV / routing load skew (max_load / mean_load)."""
    if not math.isfinite(skew_ratio) or skew_ratio < 1.0:
        raise ValueError("invalid skew ratio")
    if skew_ratio <= 1.05:
        return "uniform"
    if skew_ratio <= 1.50:
        return "mild"
    if skew_ratio <= 3.00:
        return "moderate"
    return "incast"


def make_calibration_bucket(
    *,
    arch: str,
    stack_rev: str,
    framework: str,
    topology_digest: str,
    netlayer: str = "step",
    kind: str = "e2e",
    engine: str = "mixed",
    algorithm: str = "mixed",
    dtype: str = "bf16",
    size_bin: str = "step",
    skew_bin: str = "uniform",
    concurrency: int = 1,
) -> str:
    """Build the 12-field canonical calibration bucket key required by Architecture §6.3."""
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    parts = (
        arch,
        stack_rev,
        framework,
        topology_digest,
        str(netlayer),
        kind,
        engine,
        algorithm,
        dtype,
        size_bin,
        skew_bin,
        str(concurrency),
    )
    if any(not p or "|" in p for p in parts):
        raise ValueError("invalid calibration bucket component")
    return "|".join(parts)


def default_pair_bucket(result: Result, receipt: Receipt) -> str:
    """Derive a strict configuration-scoped 12-field bucket when no component breakdown is registered."""
    return make_calibration_bucket(
        arch="950DT",
        stack_rev=receipt.stack_rev,
        framework="context_" + result.context_id[:12],
        topology_digest=receipt.topology_digest,
        netlayer="step",
        kind="step",
        engine=result.backend,
        algorithm="step",
        dtype="mixed",
        size_bin="step",
        skew_bin="uniform",
        concurrency=1,
    )


def _median_receipt_step_ns(receipt: Receipt) -> float:
    if not receipt.samples:
        raise ValueError("receipt contains no measured samples")
    steps = [s.step_ns for s in receipt.samples]
    if any(s <= 0 for s in steps):
        raise ValueError("receipt contains non-positive step_ns")
    return float(statistics.median(steps))


def _validate_pair(result: Result, receipt: Receipt) -> None:
    if result.level != "V1" or result.verdict != "pass" or result.metrics is None:
        raise ValueError("calibration requires a passing V1 prediction Result")
    if result.calibration_id not in (None, "raw"):
        raise ValueError("calibration requires uncalibrated raw predictions")
    if result.metrics.step_ns <= 0:
        raise ValueError("raw predicted step_ns must be positive")
    if receipt.level not in ("V2", "V3"):
        raise ValueError("calibration requires V2 or V3 hardware Receipt")
    if not receipt.independent:
        raise ValueError("non-independent receipt rejected for calibration")
    if not receipt.numeric_ok:
        raise ValueError("numerically failed receipt rejected for calibration")
    if receipt.fsir_id != result.fsir_id or receipt.context_id != result.context_id:
        raise ValueError("mismatched FSIR or context between Result and Receipt")
    _median_receipt_step_ns(receipt)


class Sim2RealCalibrationMemory:
    """Hardware-reference calibration fitter with family-isolated holdout and drift rollback."""

    def __init__(
        self,
        bucket_resolver: Optional[Callable[[Result, Receipt], str]] = None,
    ) -> None:
        self._resolver = bucket_resolver
        self._registered_buckets: Dict[Tuple[str, str], str] = {}
        raw = Calibration("raw", {}, None)
        self._history: Dict[str, Calibration] = {"raw": raw}
        self._lineage: List[str] = ["raw"]
        self._confidence: Dict[str, str] = {"raw": "uncalibrated"}
        self._consecutive_drift: int = 0
        self.frozen: bool = False

    def register_bucket(self, fsir_id: str, context_id: str, bucket: str) -> None:
        """Bind an exact 12-field calibration bucket to an (fsir_id, context_id) pair."""
        if bucket.count("|") != 11:
            raise ValueError("bucket must follow the 12-field '|' format")
        self._registered_buckets[(fsir_id, context_id)] = bucket

    def confidence_of(self, calibration_id: str) -> str:
        return self._confidence.get(calibration_id, "unknown")

    def _resolve_bucket(self, result: Result, receipt: Receipt) -> str:
        key = (result.fsir_id, result.context_id)
        if key in self._registered_buckets:
            return self._registered_buckets[key]
        if self._resolver is not None:
            bucket = self._resolver(result, receipt)
            if bucket.count("|") != 11:
                raise ValueError("resolved bucket must follow the 12-field '|' format")
            return bucket
        return default_pair_bucket(result, receipt)

    def _record_version(self, cal: Calibration, confidence: str) -> None:
        if cal.calibration_id not in self._history:
            self._history[cal.calibration_id] = cal
            self._lineage.append(cal.calibration_id)
        self._confidence[cal.calibration_id] = confidence

    def _prior_stable(self, current_id: str) -> Calibration:
        if current_id in self._lineage:
            idx = self._lineage.index(current_id)
            for pos in range(idx - 1, -1, -1):
                cid = self._lineage[pos]
                if self._confidence.get(cid) in ("validated", "uncalibrated"):
                    return self._history[cid]
        return self._history["raw"]

    def fit(
        self,
        pairs: Sequence[Tuple[Result, Receipt]],
        previous: Calibration,
    ) -> Calibration:
        """Fit median(measured/predicted) per bucket with family-isolated holdout validation."""
        self._record_version(
            previous,
            self._confidence.get(
                previous.calibration_id,
                "uncalibrated" if previous.calibration_id == "raw" else "validated",
            ),
        )
        if self.frozen:
            return self._history.get(previous.calibration_id, previous)

        seen_receipts = set()
        validated: List[Tuple[str, str, int, float]] = []
        for result, receipt in pairs:
            _validate_pair(result, receipt)
            if receipt.receipt_id in seen_receipts:
                raise ValueError(f"duplicate receipt_id in calibration batch: {receipt.receipt_id}")
            seen_receipts.add(receipt.receipt_id)
            bucket = self._resolve_bucket(result, receipt)
            raw_ns = result.metrics.step_ns  # type: ignore[union-attr]
            measured_ns = _median_receipt_step_ns(receipt)
            validated.append((bucket, receipt.family_id, raw_ns, measured_ns))

        if len(validated) < MIN_CALIBRATION_PAIRS:
            self._confidence[previous.calibration_id] = "degraded"
            return previous

        # Group by bucket, then isolate train vs holdout strictly by independent family_id.
        by_bucket: Dict[str, List[Tuple[str, int, float]]] = {}
        for bucket, family_id, raw_ns, measured_ns in validated:
            by_bucket.setdefault(bucket, []).append((family_id, raw_ns, measured_ns))

        new_buckets: Dict[str, Any] = dict(previous.buckets)
        all_holdout_apes: List[float] = []
        fitted_any = False

        for bucket in sorted(by_bucket.keys()):
            items = by_bucket[bucket]
            if len(items) < MIN_CALIBRATION_PAIRS:
                continue
            by_family: Dict[str, List[Tuple[int, float]]] = {}
            for fam, raw_ns, measured_ns in items:
                by_family.setdefault(fam, []).append((raw_ns, measured_ns))
            families = sorted(by_family.keys())
            if len(families) < 2:
                continue

            # Deterministically assign trailing families to holdout until >= MIN_HOLDOUT_PAIRS
            # while leaving >= 3 training pairs in distinct families.
            holdout_fams: List[str] = []
            holdout_count = 0
            total_count = len(items)
            for fam in reversed(families):
                fam_len = len(by_family[fam])
                if holdout_count < MIN_HOLDOUT_PAIRS and (total_count - (holdout_count + fam_len)) >= 3:
                    holdout_fams.append(fam)
                    holdout_count += fam_len
                if holdout_count >= MIN_HOLDOUT_PAIRS:
                    break
            if holdout_count < MIN_HOLDOUT_PAIRS:
                continue

            holdout_set = set(holdout_fams)
            train_samples = [
                pair_val
                for fam in families
                if fam not in holdout_set
                for pair_val in by_family[fam]
            ]
            holdout_samples = [
                pair_val
                for fam in families
                if fam in holdout_set
                for pair_val in by_family[fam]
            ]
            if len(train_samples) < 3 or len(holdout_samples) < MIN_HOLDOUT_PAIRS:
                continue

            ratios = [meas / float(pred) for pred, meas in train_samples if pred > 0]
            if not ratios:
                continue
            factor = float(statistics.median(ratios))
            mad = float(statistics.median([abs(r - factor) for r in ratios]))
            if not (math.isfinite(factor) and factor > 0.0 and math.isfinite(mad)):
                continue

            bucket_apes: List[float] = []
            for pred, meas in holdout_samples:
                cal_pred = max(1, int(round(pred * factor)))
                ape = abs(meas - float(cal_pred)) / meas
                bucket_apes.append(ape)
                all_holdout_apes.append(ape)

            new_buckets[bucket] = {
                "factor": round(factor, 6),
                "mad": round(mad, 6),
                "train_count": len(train_samples),
                "holdout_count": len(holdout_samples),
                "bucket_mape": round(float(statistics.mean(bucket_apes)), 6),
            }
            fitted_any = True

        if not fitted_any or len(all_holdout_apes) < MIN_HOLDOUT_PAIRS:
            self._confidence[previous.calibration_id] = "degraded"
            return previous

        holdout_mape = round(float(statistics.mean(all_holdout_apes)), 6)
        not_worse = previous.holdout_mape is None or holdout_mape <= previous.holdout_mape + 1e-9
        if holdout_mape <= MAX_HOLDOUT_MAPE and not_worse:
            self._consecutive_drift = 0
            cal_id = "cal_" + digest({"buckets": new_buckets, "holdout_mape": holdout_mape})[:16]
            promoted = Calibration(cal_id, new_buckets, holdout_mape)
            self._record_version(promoted, "validated")
            return promoted

        # Failed holdout accuracy or regressed vs previous calibration.
        self._consecutive_drift += 1
        if self._consecutive_drift >= MAX_CONSECUTIVE_DRIFT_BATCHES:
            self.frozen = True
            target = self._prior_stable(previous.calibration_id)
            self._confidence[previous.calibration_id] = "rolled_back"
            return target

        self._confidence[previous.calibration_id] = "degraded"
        return previous

    def predict(self, raw_ns: int, bucket: str, calibration: Calibration) -> int:
        """Apply exact-bucket calibration factor without borrowing cross-layer or cross-domain rates."""
        if isinstance(raw_ns, bool) or not isinstance(raw_ns, int) or raw_ns < 0:
            raise ValueError("raw_ns must be a non-negative integer")
        if raw_ns == 0:
            return 0
        if calibration.calibration_id == "raw" or not calibration.buckets:
            return raw_ns
        entry = calibration.buckets.get(bucket)
        if entry is None:
            return raw_ns
        if isinstance(entry, Mapping):
            factor = float(entry["factor"])
        else:
            factor = float(entry)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError("invalid calibration factor")
        return max(1, int(round(raw_ns * factor)))

    def rollback(self, calibration_id: str) -> Calibration:
        """Atomically restore a previously committed calibration snapshot (including 'raw')."""
        if calibration_id not in self._history:
            raise KeyError(f"unknown calibration_id: {calibration_id}")
        self.frozen = False
        self._consecutive_drift = 0
        restored = self._history[calibration_id]
        if calibration_id == "raw":
            self._confidence["raw"] = "uncalibrated"
        else:
            self._confidence[calibration_id] = "validated"
        return restored
