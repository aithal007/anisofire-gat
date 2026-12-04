"""Local spatial statistics: LISA (local Moran's I) and Getis-Ord Gi* hot spots.

DAS 703, Lecture 1 ("Spatial patterns and spatial data mining"): a hot spot asks
"is a phenomenon spatially clustered, and which spatial entities are unusual?".
Global Moran's I (``diagnostics.morans_i``) answers *whether* residuals cluster;
these local statistics answer *where*.

Both statistics use k-nearest-neighbour weights on cell centroids. On an H3
grid, the 6 nearest centroids of a cell are exactly its ring-1 neighbours, so
``k=6`` reproduces the hexagon adjacency used by the graph model.

Pure numpy/scipy: no PySAL dependency, so it runs wherever the rest of the
pipeline runs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import norm


def knn_neighbors(coords: np.ndarray, k: int = 6) -> np.ndarray:
    """Return an ``[n, k]`` index array of each point's k nearest other points."""
    xy = np.asarray(coords, dtype=float)
    n = xy.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 points")
    kk = min(max(1, int(k)), n - 1)
    _, idx = cKDTree(xy).query(xy, k=kk + 1)
    return idx[:, 1:]


def _binary_weights(nbrs: np.ndarray, n: int, *, include_self: bool) -> sparse.csr_matrix:
    k = nbrs.shape[1]
    rows = np.repeat(np.arange(n), k)
    cols = nbrs.reshape(-1)
    if include_self:
        rows = np.concatenate([rows, np.arange(n)])
        cols = np.concatenate([cols, np.arange(n)])
    data = np.ones(rows.size, dtype=float)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def benjamini_hochberg(p: Sequence[float] | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of discoveries under the Benjamini-Hochberg FDR procedure.

    Many local tests are run at once (one per cell), so a plain p < 0.05 would
    flag about 5% of cells by chance alone. BH controls the false discovery rate.
    """
    p = np.asarray(p, dtype=float)
    out = np.zeros(p.shape, dtype=bool)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = pv[order] <= thresh
    if passed.any():
        cutoff = pv[order][np.max(np.nonzero(passed)[0])]
        out[np.nonzero(ok)[0]] = pv <= cutoff
    return out


def local_morans_i(
    values: Sequence[float] | np.ndarray,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    k: int = 6,
    permutations: int = 499,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Local Moran's I (Anselin 1995) with conditional-permutation p-values.

    Returns per-cell arrays: ``I`` (local statistic), ``p`` (pseudo p-value,
    two-sided folded), ``quadrant`` (1=HH, 2=LH, 3=LL, 4=HL, 0=not significant
    after FDR), and ``significant``.

    HH = a high value surrounded by high values (a hot spot of, e.g., under-
    prediction when the value is the residual ``y - p``); LL = cold spot;
    HL / LH = spatial outliers.
    """
    v = np.asarray(values, dtype=float).reshape(-1)
    xy = np.asarray(coords, dtype=float)
    n = v.size
    if xy.shape[0] != n:
        raise ValueError("coords must match values")
    nbrs = knn_neighbors(xy, k=k)
    kk = nbrs.shape[1]
    z = v - v.mean()
    m2 = float(np.mean(z * z))
    if m2 <= 1e-15:
        zeros = np.zeros(n)
        return {"I": zeros, "p": np.ones(n), "quadrant": np.zeros(n, int), "significant": np.zeros(n, bool)}
    lag = z[nbrs].mean(axis=1)  # row-standardized spatial lag
    local_i = z * lag / m2

    # Conditional permutation: keep z_i fixed, draw k random *other* values.
    rng = np.random.default_rng(seed)
    p_perm = int(permutations)
    draws = rng.integers(0, n - 1, size=(n, p_perm, kk))
    draws = draws + (draws >= np.arange(n)[:, None, None])  # skip self
    lag_perm = z[draws].mean(axis=2)
    i_perm = (z[:, None] * lag_perm) / m2
    # z-score against the permutation distribution (PySAL's ``p_z_sim``).
    # A rank-based pseudo p cannot go below 1/(P+1), which is too coarse for an
    # FDR correction over thousands of cells.
    sd = i_perm.std(axis=1)
    z_sim = np.divide(local_i - i_perm.mean(axis=1), sd, out=np.zeros(n), where=sd > 0)
    p = 2.0 * norm.sf(np.abs(z_sim))

    sig = benjamini_hochberg(p, alpha=alpha)
    quad = np.where(z > 0, np.where(lag > 0, 1, 4), np.where(lag > 0, 2, 3))
    quad = np.where(sig, quad, 0)
    return {"I": local_i, "p": p, "quadrant": quad.astype(int), "significant": sig}


def getis_ord_gi_star(
    values: Sequence[float] | np.ndarray,
    coords: Sequence[Sequence[float]] | np.ndarray,
    *,
    k: int = 6,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Getis-Ord Gi* hot-spot statistic (binary weights, self included).

    Returns per-cell ``z`` (the Gi* z-score), two-sided ``p``, and ``hotspot``
    (+1 hot, -1 cold, 0 not significant after FDR).
    """
    x = np.asarray(values, dtype=float).reshape(-1)
    xy = np.asarray(coords, dtype=float)
    n = x.size
    nbrs = knn_neighbors(xy, k=k)
    w = _binary_weights(nbrs, n, include_self=True)
    xbar = float(x.mean())
    s = float(np.sqrt(np.mean(x * x) - xbar * xbar))
    if s <= 1e-15:
        zeros = np.zeros(n)
        return {"z": zeros, "p": np.ones(n), "hotspot": np.zeros(n, int)}
    wi = np.asarray(w.sum(axis=1)).reshape(-1)
    s1 = np.asarray(w.multiply(w).sum(axis=1)).reshape(-1)
    num = (w @ x) - xbar * wi
    den = s * np.sqrt((n * s1 - wi * wi) / (n - 1))
    gz = np.divide(num, den, out=np.zeros(n), where=den > 0)
    p = 2.0 * norm.sf(np.abs(gz))
    sig = benjamini_hochberg(p, alpha=alpha)
    hot = np.where(sig, np.sign(gz), 0).astype(int)
    return {"z": gz, "p": p, "hotspot": hot}
