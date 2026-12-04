"""Diagnostics: spatial autocorrelation of residuals, calibration, and error slices.

A good PR-AUC can hide spatially clustered errors. We therefore report Moran's I
of the residual ``y - p`` on the candidate H3 graph, calibration error, and
per-fire/per-lead-time slices. These are diagnostics, not model-selection
metrics, and must not be used to tune the test fold.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import norm

from .metrics import binary_metrics, expected_calibration_error, reliability_curve


def _spatial_weights(coords: np.ndarray, k: int = 6) -> sparse.csr_matrix:
    n = coords.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 points for spatial weights")
    kk = min(max(1, int(k)), n - 1)
    tree = cKDTree(coords)
    _, idx = tree.query(coords, k=kk + 1)
    rows = np.repeat(np.arange(n), kk)
    cols = idx[:, 1:].reshape(-1)
    data = np.ones(rows.size, dtype=float)
    w = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    w.setdiag(0.0)
    w.eliminate_zeros()
    row_sum = np.asarray(w.sum(axis=1)).reshape(-1)
    inv = np.divide(1.0, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
    return sparse.diags(inv) @ w


def morans_i(
    values: Sequence[float] | np.ndarray,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    k: int = 6,
) -> dict[str, float]:
    """Global Moran's I with row-standardized k-nearest-neighbour weights.

    Returns ``I``, ``expected``, ``z``, ``p`` (two-sided normal approximation),
    and ``n``. A positive I means nearby residuals are more similar than chance.
    """
    v = np.asarray(values, dtype=float).reshape(-1)
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[0] != v.size:
        raise ValueError("coords must be [N,2] and match values")
    keep = np.isfinite(v) & np.all(np.isfinite(xy), axis=1)
    v = v[keep]
    xy = xy[keep]
    n = int(v.size)
    if n < 4:
        return {"I": float("nan"), "expected": float("nan"), "z": float("nan"), "p": float("nan"), "n": float(n)}

    w = _spatial_weights(xy, k=k)
    z = v - float(np.mean(v))
    denom = float(np.sum(z * z))
    if denom <= 1e-15:
        return {"I": float("nan"), "expected": float("nan"), "z": float("nan"), "p": float("nan"), "n": float(n)}

    s0 = float(w.sum())
    wz = w @ z
    i_value = (n / s0) * float(z @ wz) / denom
    expected = -1.0 / (n - 1)

    # Normality approximation (Cliff & Ord), with row-standardized weights.
    w_dense = w.toarray()
    s1 = 0.5 * float(np.sum((w_dense + w_dense.T) ** 2))
    row_sum = np.asarray(w.sum(axis=1)).reshape(-1)
    col_sum = np.asarray(w.sum(axis=0)).reshape(-1)
    s2 = float(np.sum((row_sum + col_sum) ** 2))
    b2 = n * float(np.sum(z**4)) / (denom**2)
    var = (
        n * ((n**2 - 3 * n + 3) * s1 - n * s2 + 3 * s0**2)
        - b2 * ((n**2 - n) * s1 - 2 * n * s2 + 6 * s0**2)
    ) / ((n - 1) * (n - 2) * (n - 3) * s0**2) - expected**2
    if var > 1e-15:
        z_score = (i_value - expected) / np.sqrt(var)
        p_value = float(2 * norm.sf(abs(z_score)))
    else:
        z_score = float("nan")
        p_value = float("nan")
    return {
        "I": float(i_value),
        "expected": float(expected),
        "z": float(z_score),
        "p": float(p_value),
        "n": float(n),
    }


def residual_diagnostics(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
    k: int = 6,
) -> dict[str, float]:
    """Residual mean, calibration error, and residual Moran's I on candidates."""
    t = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    xy = np.asarray(coords, dtype=float)
    keep = np.isfinite(t) & np.isfinite(p)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool).reshape(-1)
    t = t[keep]
    p = p[keep]
    xy = xy[keep]
    if t.size == 0:
        return {
            "residual_mean": float("nan"),
            "residual_abs_mean": float("nan"),
            "residual_moran_i": float("nan"),
            "residual_moran_p": float("nan"),
            "ece": float("nan"),
            "n": 0.0,
        }
    residual = t - p
    moran = morans_i(residual, xy, k=k)
    ece = expected_calibration_error(t, p)
    return {
        "residual_mean": float(np.mean(residual)),
        "residual_abs_mean": float(np.mean(np.abs(residual))),
        "residual_moran_i": float(moran["I"]),
        "residual_moran_p": float(moran["p"]),
        "ece": float(ece["ece"]),
        "n": float(t.size),
    }


def per_group_metrics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    groups: Sequence,
    *,
    mask: Sequence[bool] | np.ndarray | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute binary metrics separately for each group (fire, lead bin, region)."""
    t = np.asarray(y_true).reshape(-1)
    p = np.asarray(y_prob).reshape(-1)
    g = np.asarray(groups).reshape(-1)
    m = np.ones(t.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
    rows = []
    for group in pd.unique(g[m]):
        sel = m & (g == group)
        row = binary_metrics(t[sel], p[sel], threshold=threshold)
        row["group"] = group
        rows.append(row)
    return pd.DataFrame(rows)


def lead_time_bin(
    dt_hours: float | np.ndarray,
    bins: Sequence[Sequence[float]] | None = None,
) -> str | np.ndarray:
    """Label a forecasting interval by lead-time bin."""
    if bins is None:
        bins = ((0, 6), (6, 12), (12, 24), (24, 72), (72, 100000))
    edges = [(float(a), float(b)) for a, b in bins]

    def label(x: float) -> str:
        for a, b in edges:
            if a <= x < b:
                return f"{a:g}-{b:g}h"
        return "out-of-range"

    arr = np.asarray(dt_hours, dtype=float)
    if arr.ndim == 0:
        return label(float(arr))
    return np.asarray([label(float(x)) for x in arr.reshape(-1)])


def area_ratio_diagnostics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    *,
    threshold: float,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, float]:
    m = binary_metrics(y_true, y_prob, threshold=threshold, mask=mask)
    return {
        "predicted_area_ratio": m["predicted_area_ratio"],
        "predicted_cells": m["predicted_cells"],
        "observed_cells": m["observed_cells"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "iou": m["iou"],
    }


def calibration_diagnostics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    *,
    n_bins: int = 15,
    mask: Sequence[bool] | np.ndarray | None = None,
) -> dict:
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins, mask=mask)
    curve = reliability_curve(y_true, y_prob, n_bins=n_bins, mask=mask)
    return {
        "ece": ece["ece"],
        "mce": ece["mce"],
        "n_bins_used": ece["bins"],
        "curve": curve,
    }


def summarize_residual_morans(per_fire: Iterable[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-fire Moran's I values (mean, median, fraction significant)."""
    vals = [r["residual_moran_i"] for r in per_fire if np.isfinite(r.get("residual_moran_i", np.nan))]
    ps = [r["residual_moran_p"] for r in per_fire if np.isfinite(r.get("residual_moran_p", np.nan))]
    if not vals:
        return {"mean_i": float("nan"), "median_i": float("nan"), "frac_p_lt_0.05": float("nan"), "n": 0.0}
    p_arr = np.asarray(ps) if ps else np.array([np.nan])
    return {
        "mean_i": float(np.mean(vals)),
        "median_i": float(np.median(vals)),
        "frac_p_lt_0.05": float(np.mean(p_arr < 0.05)) if np.isfinite(p_arr).any() else float("nan"),
        "n": float(len(vals)),
    }
