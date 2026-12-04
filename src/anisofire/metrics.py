"""Evaluation metrics for next-interval wildfire spread.

The headline metric is not accuracy. Because burned cells are rare, we report
average precision (PR-AUC), precision/recall/F1/IoU at a validation-selected
threshold, the predicted/observed area ratio, Brier score, calibration error,
and boundary distance. The threshold is never selected on the test fold.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import ndimage

try:  # sklearn is a core dependency, but keep imports defensive for docs builds.
    from sklearn.metrics import average_precision_score, roc_auc_score
except Exception:  # pragma: no cover
    average_precision_score = None
    roc_auc_score = None


def _flatten(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if t.shape != p.shape:
        raise ValueError(f"y_true and y_prob shapes differ: {t.shape} vs {p.shape}")
    keep = np.isfinite(t) & np.isfinite(p)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.shape != t.shape:
            raise ValueError(f"mask shape {m.shape} does not match {t.shape}")
        keep &= m
    return t[keep], p[keep]


def binary_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, float]:
    """Thresholded and threshold-free metrics on the candidate domain."""
    t, p = _flatten(y_true, y_prob, mask)
    n = int(t.size)
    if n == 0:
        return _empty_metrics()

    pred = (p >= float(threshold)).astype(np.float64)
    tp = float(np.sum((pred == 1) & (t >= 0.5)))
    fp = float(np.sum((pred == 1) & (t < 0.5)))
    fn = float(np.sum((pred == 0) & (t >= 0.5)))
    tn = float(np.sum((pred == 0) & (t < 0.5)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    observed = tp + fn
    predicted = tp + fp
    area_ratio = predicted / observed if observed > 0 else float("nan")

    out = {
        "n": float(n),
        "prevalence": float(np.mean(t >= 0.5)),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "accuracy": float((tp + tn) / n),
        "brier": float(np.mean((p - t) ** 2)),
        "predicted_cells": float(predicted),
        "observed_cells": float(observed),
        "predicted_area_ratio": float(area_ratio),
        "mean_probability": float(np.mean(p)),
        "mean_probability_positive": float(np.mean(p[t >= 0.5])) if observed else float("nan"),
        "mean_probability_negative": float(np.mean(p[t < 0.5])) if (n - observed) else float("nan"),
    }
    out["ap"] = _safe_ap(t, p)
    out["roc_auc"] = _safe_auc(t, p)
    return out


def _empty_metrics() -> dict[str, float]:
    return {
        "n": 0.0,
        "prevalence": float("nan"),
        "threshold": float("nan"),
        "tp": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "tn": 0.0,
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "iou": float("nan"),
        "accuracy": float("nan"),
        "brier": float("nan"),
        "predicted_cells": 0.0,
        "observed_cells": 0.0,
        "predicted_area_ratio": float("nan"),
        "mean_probability": float("nan"),
        "mean_probability_positive": float("nan"),
        "mean_probability_negative": float("nan"),
        "ap": float("nan"),
        "roc_auc": float("nan"),
    }


def _binary_labels(t: np.ndarray) -> np.ndarray:
    """Binarize soft/continuous targets at 0.5 for ranking metrics."""
    return (np.asarray(t, dtype=float) >= 0.5).astype(np.int8)


def _safe_ap(t: np.ndarray, p: np.ndarray) -> float:
    if average_precision_score is None or t.size == 0:
        return float("nan")
    y = _binary_labels(t)
    if np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def _safe_auc(t: np.ndarray, p: np.ndarray) -> float:
    if roc_auc_score is None or t.size == 0:
        return float("nan")
    y = _binary_labels(t)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def pr_curve(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    t, p = _flatten(y_true, y_prob, mask)
    y = _binary_labels(t)
    if y.size == 0 or np.unique(y).size < 2:
        return {"precision": np.array([]), "recall": np.array([]), "thresholds": np.array([])}
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y, p)
    return {"precision": precision, "recall": recall, "thresholds": thresholds}


def expected_calibration_error(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 15,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, float]:
    t, p = _flatten(y_true, y_prob, mask)
    if t.size == 0:
        return {"ece": float("nan"), "mce": float("nan"), "bins": 0.0}
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    ece = 0.0
    mce = 0.0
    used = 0
    for b in range(len(bins) - 1):
        sel = idx == b
        if not np.any(sel):
            continue
        used += 1
        conf = float(np.mean(p[sel]))
        acc = float(np.mean(t[sel]))
        gap = abs(conf - acc)
        ece += (np.sum(sel) / t.size) * gap
        mce = max(mce, gap)
    return {"ece": float(ece), "mce": float(mce), "bins": float(used)}


def reliability_curve(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 15,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    t, p = _flatten(y_true, y_prob, mask)
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    centers, frac_pos, counts = [], [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        if not np.any(sel):
            continue
        centers.append(float(np.mean(p[sel])))
        frac_pos.append(float(np.mean(t[sel])))
        counts.append(float(np.sum(sel)))
    return {
        "mean_predicted": np.asarray(centers),
        "fraction_positive": np.asarray(frac_pos),
        "count": np.asarray(counts),
    }


def boundary_metrics_2d(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    *,
    pixel_size_m: float = 90.0,
) -> dict[str, float]:
    """Hausdorff and symmetric Chamfer boundary distance in metres.

    Boundaries are one-pixel rims. Distances are computed with exact Euclidean
    distance transforms, so this is appropriate for the raster baselines and for
    H3 predictions rasterized to a common grid.
    """
    pred = np.asarray(pred_mask, dtype=bool)
    true = np.asarray(true_mask, dtype=bool)
    if pred.shape != true.shape:
        raise ValueError("pred_mask and true_mask must have the same shape")
    if not pred.any() or not true.any():
        return {"hausdorff_m": float("nan"), "chamfer_m": float("nan")}

    pred_boundary = pred ^ ndimage.binary_erosion(pred, structure=np.ones((3, 3)))
    true_boundary = true ^ ndimage.binary_erosion(true, structure=np.ones((3, 3)))
    if not pred_boundary.any() or not true_boundary.any():
        return {"hausdorff_m": float("nan"), "chamfer_m": float("nan")}

    dt_true = ndimage.distance_transform_edt(~true_boundary)
    dt_pred = ndimage.distance_transform_edt(~pred_boundary)
    d_pred_to_true = dt_true[pred_boundary]
    d_true_to_pred = dt_pred[true_boundary]
    hausdorff = max(float(d_pred_to_true.max()), float(d_true_to_pred.max()))
    chamfer = 0.5 * (float(d_pred_to_true.mean()) + float(d_true_to_pred.mean()))
    return {
        "hausdorff_m": hausdorff * float(pixel_size_m),
        "chamfer_m": chamfer * float(pixel_size_m),
        "n_pred_boundary_px": float(pred_boundary.sum()),
        "n_true_boundary_px": float(true_boundary.sum()),
    }


def boundary_metrics_from_cells(
    pred_cells: Iterable[str],
    true_cells: Iterable[str],
    *,
    n_boundary_samples: int = 128,
) -> dict[str, float]:
    """Boundary distance between two sets of H3 cells (EPSG:4326 polygons).

    The union boundary of the candidate domain is clipped by the active-domain
    buffer, so values near the domain edge should be interpreted as a lower
    bound on true boundary error. This is reported as a diagnostic, not as the
    primary metric.
    """
    from shapely.ops import unary_union

    from . import geo

    p = list(dict.fromkeys(pred_cells))
    t = list(dict.fromkeys(true_cells))
    if not p or not t:
        return {"hausdorff_m": float("nan"), "chamfer_m": float("nan")}
    pg = unary_union([geo.hexagon_polygon(c) for c in p])
    tg = unary_union([geo.hexagon_polygon(c) for c in t])
    if pg.is_empty or tg.is_empty:
        return {"hausdorff_m": float("nan"), "chamfer_m": float("nan")}
    # shapely's hausdorff_distance is in degrees; convert with a local scale.
    lat0 = float(tg.centroid.y)
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * max(0.01, np.cos(np.deg2rad(lat0)))
    # Project to a local metric frame for distance calculations.
    from pyproj import Transformer

    aeqd = (
        f"+proj=aeqd +lat_0={lat0:.8f} +lon_0={float(tg.centroid.x):.8f} "
        "+datum=WGS84 +units=m +no_defs"
    )
    tr = Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)
    from shapely.ops import transform as shp_transform

    pg_m = shp_transform(tr.transform, pg)
    tg_m = shp_transform(tr.transform, tg)
    hausdorff = float(pg_m.hausdorff_distance(tg_m))

    p_pts = geo.boundary_points(pg_m, n=n_boundary_samples)
    t_pts = geo.boundary_points(tg_m, n=n_boundary_samples)
    if len(p_pts) == 0 or len(t_pts) == 0:
        chamfer = float("nan")
    else:
        from scipy.spatial import cKDTree

        d1, _ = cKDTree(t_pts).query(p_pts, k=1)
        d2, _ = cKDTree(p_pts).query(t_pts, k=1)
        chamfer = 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))
    return {
        "hausdorff_m": hausdorff,
        "chamfer_m": chamfer,
        "n_pred_cells": float(len(p)),
        "n_true_cells": float(len(t)),
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    statistic: str = "mean",
) -> dict[str, float]:
    """Percentile bootstrap CI for a scalar or per-fire metric."""
    a = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan")}
    if a.size == 1:
        return {"point": float(a[0]), "lo": float(a[0]), "hi": float(a[0])}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(max(1, int(n_boot))):
        sample = rng.choice(a, size=a.size, replace=True)
        if statistic == "sum":
            stats.append(float(np.sum(sample)))
        elif statistic == "median":
            stats.append(float(np.median(sample)))
        else:
            stats.append(float(np.mean(sample)))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    point = float(np.mean(a) if statistic == "mean" else np.sum(a) if statistic == "sum" else np.median(a))
    return {"point": point, "lo": float(lo), "hi": float(hi)}


def cluster_bootstrap_ci(
    per_group: Sequence[dict[str, float]],
    key: str,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap a metric by resampling whole fires (clusters), not cells."""
    vals = [g[key] for g in per_group if key in g and np.isfinite(g[key])]
    return bootstrap_ci(vals, n_boot=n_boot, alpha=alpha, seed=seed)


def pooled_cluster_bootstrap(
    ys: Sequence[np.ndarray],
    ps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    groups: Sequence[str],
    threshold: float,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    max_boot: int = 300,
) -> dict[str, dict[str, float]]:
    """Fire-clustered bootstrap of the *pooled* metrics.

    ``ys/ps/masks`` hold one array per sample (growth pair); ``groups`` holds
    the incident of each sample. Whole incidents are resampled with
    replacement and AP/F1/IoU/area ratio are recomputed on the pooled
    candidate cells, so the interval describes the same statistic as the
    reported point estimate (unlike averaging per-snapshot scores).
    """
    from sklearn.metrics import average_precision_score

    keys = ("ap", "f1", "iou", "predicted_area_ratio")
    by_group: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for y, p, m, g in zip(ys, ps, masks, groups):
        m = np.asarray(m, dtype=bool).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)[m]
        p = np.asarray(p, dtype=float).reshape(-1)[m]
        ok = np.isfinite(y) & np.isfinite(p)
        if ok.any():
            by_group.setdefault(str(g), []).append((y[ok] >= 0.5, p[ok]))
    names = sorted(by_group)
    nan = {k: {"point": float("nan"), "lo": float("nan"), "hi": float("nan")} for k in keys}
    if not names:
        return nan
    gy = [np.concatenate([a for a, _ in by_group[n]]) for n in names]
    gp = [np.concatenate([b for _, b in by_group[n]]) for n in names]

    def stats(idx) -> dict[str, float]:
        y = np.concatenate([gy[i] for i in idx])
        p = np.concatenate([gp[i] for i in idx])
        pred = p >= float(threshold)
        tp = float(np.sum(pred & y))
        fp = float(np.sum(pred & ~y))
        fn = float(np.sum(~pred & y))
        obs = tp + fn
        out = {
            "ap": float(average_precision_score(y, p)) if 0 < obs < y.size else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan"),
            "iou": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan"),
            "predicted_area_ratio": (tp + fp) / obs if obs > 0 else float("nan"),
        }
        return out

    point = stats(range(len(names)))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in keys}
    for _ in range(max(1, min(int(n_boot), int(max_boot)))):
        s = stats(rng.integers(0, len(names), size=len(names)))
        for k in keys:
            if np.isfinite(s[k]):
                draws[k].append(s[k])
    out = {}
    for k in keys:
        if len(draws[k]) >= 2:
            lo, hi = np.percentile(draws[k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        else:
            lo = hi = point[k]
        out[k] = {"point": float(point[k]), "lo": float(lo), "hi": float(hi),
                  "n_clusters": len(names), "n_boot": len(draws[k]), "method": "pooled_cluster"}
    return out


def mean_metrics(rows: Sequence[dict[str, float]], keys: Sequence[str] | None = None) -> dict[str, float]:
    """Aggregate a list of metric dicts by finite mean."""
    if not rows:
        return {}
    if keys is None:
        keys = sorted({k for row in rows for k in row})
    out = {}
    for key in keys:
        vals = [
            float(row[key])
            for row in rows
            if key in row
            and isinstance(row[key], (int, float, np.integer, np.floating))
            and not isinstance(row[key], bool)
            and np.isfinite(row[key])
        ]
        if vals:
            out[key] = float(np.mean(vals))
    return out
