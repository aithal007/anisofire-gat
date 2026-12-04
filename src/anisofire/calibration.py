"""Validation-only threshold calibration.

PR-AUC is threshold-free and useful for ranking, but operational maps need a
decision threshold. Selecting the threshold that maximizes F1 without any
constraint tends to over-predict area on rare-event maps. We therefore choose
the highest-F1 threshold whose predicted/observed area ratio lies inside a
configurable interval (default 0.8-1.2), and fall back to the closest ratio if
no threshold is feasible. The test fold is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .metrics import binary_metrics


def default_threshold_grid() -> list[float]:
    return [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]


def threshold_sweep(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
    grid: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    grid = list(grid) if grid is not None else default_threshold_grid()
    return [
        binary_metrics(y_true, y_prob, threshold=float(t), mask=mask) for t in grid
    ]


def _distance_to_interval(value: float, lo: float, hi: float) -> float:
    if not np.isfinite(value):
        return float("inf")
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


def select_threshold(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
    grid: Sequence[float] | None = None,
    area_ratio_range: tuple[float, float] = (0.8, 1.2),
    objective: str = "f1",
) -> dict:
    """Select a validation threshold subject to an area-ratio band.

    Returns a dict with ``threshold``, ``metrics``, ``feasible``, and the full
    ``sweep`` for auditability. The objective is F1 by default; ``iou`` is also
    supported. If no threshold is feasible, the threshold with the smallest
    distance to the area-ratio interval is chosen (ties by objective).
    """
    lo, hi = float(area_ratio_range[0]), float(area_ratio_range[1])
    if lo > hi:
        raise ValueError("area_ratio_range must be ordered")
    rows = threshold_sweep(y_true, y_prob, mask=mask, grid=grid)
    if not rows:
        return {"threshold": 0.5, "metrics": {}, "feasible": False, "sweep": []}

    def score(row: dict[str, float]) -> float:
        value = row.get(objective, row.get("f1", float("nan")))
        return float(value) if np.isfinite(value) else -1.0

    feasible = [
        r
        for r in rows
        if np.isfinite(r.get("predicted_area_ratio", float("nan")))
        and lo <= r["predicted_area_ratio"] <= hi
    ]
    if feasible:
        # Highest objective, then ratio closest to 1, then higher recall.
        best = max(
            feasible,
            key=lambda r: (
                score(r),
                -abs(r["predicted_area_ratio"] - 1.0),
                r.get("recall", 0.0),
            ),
        )
        return {
            "threshold": float(best["threshold"]),
            "metrics": best,
            "feasible": True,
            "sweep": rows,
        }

    best = min(
        rows,
        key=lambda r: (
            _distance_to_interval(
                r.get("predicted_area_ratio", float("nan")), lo, hi
            ),
            -score(r),
        ),
    )
    return {
        "threshold": float(best["threshold"]),
        "metrics": best,
        "feasible": False,
        "sweep": rows,
    }


def select_threshold_area_target(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
    target: float = 1.0,
    grid: Sequence[float] | None = None,
) -> dict:
    """Pick the validation threshold whose predicted/observed area ratio is closest to ``target``.

    Used when the band rule lands near its lower edge (under-prediction of fast
    heads): aiming at ratio 1.0 trades some precision for recall. Ties go to
    the higher F1. The default grid is fine (0.005 steps) because the ratio
    changes quickly with the threshold on rare-event maps.
    """
    grid = list(grid) if grid is not None else [round(x, 3) for x in np.arange(0.005, 0.995, 0.005)]
    t = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    if mask is not None:
        keep = np.asarray(mask, dtype=bool).ravel()
        t, p = t[keep], p[keep]
    pos = t >= 0.5
    observed = float(pos.sum())
    rows = []
    for thr in grid:
        pred = p >= float(thr)
        tp = float(np.sum(pred & pos))
        fp = float(np.sum(pred & ~pos))
        fn = observed - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / observed if observed else 0.0
        rows.append({
            "threshold": float(thr), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "predicted_area_ratio": (tp + fp) / observed if observed else float("nan"),
        })
    finite = [r for r in rows if np.isfinite(r["predicted_area_ratio"])]
    if not finite:
        return {"threshold": 0.5, "metrics": {}, "sweep": rows}
    best = min(
        finite,
        key=lambda r: (abs(r["predicted_area_ratio"] - float(target)), -r["f1"]),
    )
    return {"threshold": float(best["threshold"]), "metrics": best, "sweep": rows}


@dataclass
class ThresholdCalibrator:
    """Small state object so a validation threshold can be saved with a model."""

    threshold: float = 0.5
    area_ratio_range: tuple[float, float] = (0.8, 1.2)
    grid: tuple[float, ...] = field(default_factory=lambda: tuple(default_threshold_grid()))
    metrics: dict[str, float] = field(default_factory=dict)
    feasible: bool = False

    def fit(
        self,
        y_true: Sequence[float] | np.ndarray,
        y_prob: Sequence[float] | np.ndarray,
        *,
        mask: Sequence[bool] | np.ndarray | None = None,
        objective: str = "f1",
    ) -> "ThresholdCalibrator":
        result = select_threshold(
            y_true,
            y_prob,
            mask=mask,
            grid=self.grid,
            area_ratio_range=self.area_ratio_range,
            objective=objective,
        )
        self.threshold = float(result["threshold"])
        self.metrics = dict(result["metrics"])
        self.feasible = bool(result["feasible"])
        return self

    def predict(self, y_prob: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.asarray(y_prob) >= self.threshold

    def to_dict(self) -> dict:
        return {
            "threshold": float(self.threshold),
            "area_ratio_range": list(self.area_ratio_range),
            "grid": list(self.grid),
            "feasible": bool(self.feasible),
            "validation_metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ThresholdCalibrator":
        return cls(
            threshold=float(data.get("threshold", 0.5)),
            area_ratio_range=tuple(data.get("area_ratio_range", (0.8, 1.2))),
            grid=tuple(data.get("grid", default_threshold_grid())),
            metrics=dict(data.get("validation_metrics", {})),
            feasible=bool(data.get("feasible", False)),
        )
