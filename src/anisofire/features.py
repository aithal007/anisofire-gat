"""Feature engineering: raster sampling, fuel/terrain features, weather, ROS projections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

from . import fuels, geo
from .feature_layout import FEATURE_DYNAMIC, FEATURE_EDGE, FEATURE_STATIC

WGS84 = "EPSG:4326"


@dataclass
class NodeStatic:
    """Static node features sampled at H3 cell centers."""

    cells: list[str]
    matrix: np.ndarray  # [N, len(FEATURE_STATIC)]
    fuel_ids: np.ndarray  # [N] int64 embedding ids
    fbfm13: np.ndarray  # [N] int
    burnable: np.ndarray  # [N] bool
    water: np.ndarray  # [N] bool
    upslope_deg: np.ndarray  # [N] compass azimuth
    slope_deg: np.ndarray  # [N]
    elev_m: np.ndarray  # [N]
    canopy_cover_pct: np.ndarray  # [N]
    canopy_height_m: np.ndarray  # [N]
    fuel_depth_m: np.ndarray  # [N]
    feature_names: list[str] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.feature_names is None:
            self.feature_names = list(FEATURE_STATIC)
        if self.matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Static matrix has {self.matrix.shape[1]} columns but "
                f"{len(self.feature_names)} names"
            )


class RasterStack:
    """A small in-memory raster stack with bilinear/nearest point sampling."""

    def __init__(
        self,
        data: np.ndarray,
        transform,
        crs,
        band_names: Sequence[str],
        nodata: float | None = None,
    ):
        if data.ndim == 2:
            data = data[None, ...]
        if data.shape[0] != len(band_names):
            raise ValueError("data bands and band_names length mismatch")
        self.data = np.asarray(data, dtype=float)
        self.transform = transform
        self.crs = crs
        self.band_names = list(band_names)
        self.nodata = nodata
        self._transformers: dict[str, Transformer] = {}

    @classmethod
    def from_file(cls, path: str | Path, band_names: Sequence[str] | None = None):
        import rasterio

        with rasterio.open(path) as src:
            data = src.read().astype(float)
            if band_names is not None:
                names = list(band_names)
            else:
                descriptions = list(src.descriptions or [])
                names = [
                    descriptions[i] if i < len(descriptions) and descriptions[i] else f"band{i + 1}"
                    for i in range(src.count)
                ]
            nodata = src.nodata
            return cls(data, src.transform, src.crs, names, nodata)

    @classmethod
    def from_arrays(
        cls,
        data: np.ndarray,
        transform,
        crs: str,
        band_names: Sequence[str],
    ):
        return cls(data, transform, crs, band_names)

    def band(self, name: str) -> np.ndarray:
        try:
            return self.data[self.band_names.index(name)]
        except ValueError as exc:
            raise KeyError(f"Band {name!r} not in {self.band_names}") from exc

    def _to_crs(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if str(self.crs).upper() in (WGS84, "EPSG:4326"):
            return lon, lat
        key = str(self.crs)
        tr = self._transformers.get(key)
        if tr is None:
            tr = Transformer.from_crs(WGS84, self.crs, always_xy=True)
            self._transformers[key] = tr
        x, y = tr.transform(lon, lat)
        return np.asarray(x), np.asarray(y)

    def _rowcol(self, x: np.ndarray, y: np.ndarray):
        inv = ~self.transform
        cols, rows = inv * (x, y)
        return np.asarray(cols, dtype=float), np.asarray(rows, dtype=float)

    def sample(
        self,
        lon: Sequence[float],
        lat: Sequence[float],
        *,
        method: str = "bilinear",
    ) -> np.ndarray:
        """Sample all bands at lon/lat points. Returns [N, B] with NaN outside."""
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        x, y = self._to_crs(lon, lat)
        return self._sample_xy(x, y, method=method)

    def _sample_xy(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        method: str = "bilinear",
    ) -> np.ndarray:
        """Sample at coordinates already in the raster CRS."""
        cols, rows = self._rowcol(x, y)
        n_bands, height, width = self.data.shape
        out = np.full((len(x), n_bands), np.nan, dtype=float)

        if method == "nearest":
            c = np.rint(cols).astype(int)
            r = np.rint(rows).astype(int)
            valid = (c >= 0) & (c < width) & (r >= 0) & (r < height)
            for b in range(n_bands):
                vals = self.data[b, r[valid], c[valid]]
                out[valid, b] = vals
            return self._apply_nodata(out)

        c0 = np.floor(cols).astype(int)
        r0 = np.floor(rows).astype(int)
        c1 = c0 + 1
        r1 = r0 + 1
        valid = (c0 >= 0) & (c1 < width) & (r0 >= 0) & (r1 < height)
        fx = cols - c0
        fy = rows - r0

        for b in range(n_bands):
            v00 = self.data[b, np.clip(r0, 0, height - 1), np.clip(c0, 0, width - 1)]
            v01 = self.data[b, np.clip(r0, 0, height - 1), np.clip(c1, 0, width - 1)]
            v10 = self.data[b, np.clip(r1, 0, height - 1), np.clip(c0, 0, width - 1)]
            v11 = self.data[b, np.clip(r1, 0, height - 1), np.clip(c1, 0, width - 1)]
            w00 = (1 - fx) * (1 - fy)
            w01 = fx * (1 - fy)
            w10 = (1 - fx) * fy
            w11 = fx * fy
            vals = v00 * w00 + v01 * w01 + v10 * w10 + v11 * w11
            vals = np.where(valid, vals, np.nan)
            out[:, b] = vals
        return self._apply_nodata(out)

    def sample_majority(
        self,
        lon: Sequence[float],
        lat: Sequence[float],
        *,
        offsets: int = 5,
        threshold: float = 0.5,
        pixel_fraction: float = 0.28,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a binary band with a small sub-cell pattern.

        Returns ``(fraction, majority)``. The default 5-point pattern is the
        center plus four diagonal offsets at ``pixel_fraction`` of a pixel.
        """
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        x, y = self._to_crs(lon, lat)
        res_x = abs(self.transform.a)
        res_y = abs(self.transform.e)
        dx = res_x * pixel_fraction
        dy = res_y * pixel_fraction
        patterns = [(0.0, 0.0)]
        if offsets >= 5:
            patterns += [(-dx, -dy), (dx, -dy), (-dx, dy), (dx, dy)]
        elif offsets >= 3:
            patterns += [(-dx, 0.0), (dx, 0.0)]

        samples = [
            self._sample_xy(x + ox, y + oy, method="nearest")[:, 0]
            for ox, oy in patterns
        ]
        arr = np.vstack(samples)
        valid = np.isfinite(arr)
        filled = np.where(valid, arr, 0.0)
        frac = np.divide(
            filled.sum(axis=0),
            valid.sum(axis=0),
            out=np.zeros(arr.shape[1]),
            where=valid.sum(axis=0) > 0,
        )
        return frac, frac >= threshold

    def _apply_nodata(self, out: np.ndarray) -> np.ndarray:
        if self.nodata is not None:
            out = np.where(out == self.nodata, np.nan, out)
        return out


def _band_or_default(stack: RasterStack, name: str, default: float, n: int) -> np.ndarray:
    if name in stack.band_names:
        return stack.band(name)
    return np.full(n, default, dtype=float)


def _zonal_points(cells: Sequence[str], child_res: int | None):
    """Child-centroid sample points for zonal statistics.

    Returns ``(lon, lat, parent_index)``. With ``child_res`` two levels finer
    than the cell (Res-11 for Res-9) each hexagon gets 49 points (~28 m apart),
    which covers every 30-90 m pixel inside the hexagon.
    """
    import h3

    lon_c, lat_c = geo.cell_centers(cells)
    if not child_res:
        return np.asarray(lon_c), np.asarray(lat_c), np.arange(len(cells))
    pts, parent = [], []
    for i, c in enumerate(cells):
        res = h3.get_resolution(c)
        kids = h3.cell_to_children(c, int(child_res)) if int(child_res) > res else [c]
        pts.extend(kids)
        parent.extend([i] * len(kids))
    lon, lat = geo.cell_centers(pts)
    return np.asarray(lon), np.asarray(lat), np.asarray(parent, dtype=int)


def _group_mean(values: np.ndarray, parent: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(values)
    s = np.bincount(parent[ok], weights=values[ok], minlength=n)
    c = np.bincount(parent[ok], minlength=n)
    return np.divide(s, c, out=np.full(n, np.nan), where=c > 0)


def _group_std(values: np.ndarray, parent: np.ndarray, n: int) -> np.ndarray:
    m = _group_mean(values, parent, n)
    dev = (values - m[parent]) ** 2
    v = _group_mean(dev, parent, n)
    return np.sqrt(np.where(np.isfinite(v), v, 0.0))


def _group_mode(codes: np.ndarray, parent: np.ndarray, n: int, *, max_code: int = 256) -> np.ndarray:
    """Majority class per parent (nominal scale: never averaged)."""
    ok = np.isfinite(codes)
    c = np.clip(np.rint(codes[ok]).astype(int), 0, max_code - 1)
    counts = np.zeros((n, max_code), dtype=np.int32)
    np.add.at(counts, (parent[ok], c), 1)
    mode = counts.argmax(axis=1).astype(float)
    mode[counts.sum(axis=1) == 0] = np.nan
    return mode


def build_node_static(
    stack: RasterStack,
    cells: Sequence[str],
    *,
    cell_area_ha: float | None = None,
    child_res: int | None = 11,
) -> NodeStatic:
    """Zonal static features per H3 cell, respecting measurement scales.

    * Nominal (FBFM13 fuel model, land-cover class): **mode** of child samples.
    * Ratio (elevation, slope, canopy, NDVI/NBR): **mean**; elevation also
      gets the within-cell **std** (terrain roughness).
    * Circular (aspect): slope-weighted **vector mean** of the upslope
      azimuth, so 359 and 1 degrees average to 0, not 180.
    """
    cells = list(cells)
    n = len(cells)
    lon, lat, parent = _zonal_points(cells, child_res)
    sampled = stack.sample(lon, lat, method="nearest")

    def raw(name: str):
        if name not in stack.band_names:
            return None
        return sampled[:, stack.band_names.index(name)].astype(float)

    def col(name: str, default: float = 0.0) -> np.ndarray:
        v = raw(name)
        if v is None:
            return np.full(n, default, dtype=float)
        m = _group_mean(v, parent, n)
        return np.where(np.isfinite(m), m, default)

    def mode(name: str, default: float = 0.0) -> np.ndarray:
        v = raw(name)
        if v is None:
            return np.full(n, default, dtype=float)
        m = _group_mode(v, parent, n)
        return np.where(np.isfinite(m), m, default)

    elev = col("elev_m")
    ev = raw("elev_m")
    elev_std = _group_std(ev, parent, n) if ev is not None else np.zeros(n)
    slope_pts = raw("slope_deg")
    aspect_pts = raw("aspect_deg")
    slope = np.clip(col("slope_deg"), 0.0, 89.0)
    if slope_pts is not None and aspect_pts is not None:
        # GRASS aspect is CCW from east and downslope. Use upslope compass azimuth.
        up_pts = geo.upslope_azimuth_from_grass_aspect(np.nan_to_num(aspect_pts, nan=0.0))
        w = np.where(np.isfinite(slope_pts), np.clip(slope_pts, 0, 89), 0.0)
        sx = _group_mean(w * np.sin(np.deg2rad(up_pts)), parent, n)
        cx = _group_mean(w * np.cos(np.deg2rad(up_pts)), parent, n)
        upslope = (np.rad2deg(np.arctan2(np.nan_to_num(sx), np.nan_to_num(cx))) + 360.0) % 360.0
    else:
        upslope = np.zeros(n)
    upslope = np.where(slope < 0.5, 0.0, upslope)

    fbfm = np.rint(mode("fbfm13", 0.0)).astype(int)
    cc = col("canopy_cover_pct", 0.0)
    if np.nanmax(cc) <= 1.5 and np.nanmax(cc) > 0:
        cc = cc * 100.0
    cc = np.clip(cc, 0.0, 100.0)
    ch = np.clip(col("canopy_height_m", 0.0), 0.0, 80.0)
    cbh = np.clip(col("canopy_base_height_m", 0.0), 0.0, 50.0)
    cbd = np.clip(col("canopy_bulk_density", 0.0), 0.0, 2.0)
    nlcd = np.rint(mode("nlcd_class", 0.0)).astype(int)
    water = (nlcd == 11) | (fbfm == 98)
    ndvi_raw = raw("ndvi")
    nbr_raw = raw("nbr")
    ndvi_m = _group_mean(ndvi_raw, parent, n) if ndvi_raw is not None else np.full(n, np.nan)
    nbr_m = _group_mean(nbr_raw, parent, n) if nbr_raw is not None else np.full(n, np.nan)
    s2_valid = np.isfinite(ndvi_m) & np.isfinite(nbr_m)
    ndvi = np.where(s2_valid, np.clip(ndvi_m, -1, 1), 0.0)
    nbr = np.where(s2_valid, np.clip(nbr_m, -1, 1), 0.0)

    fuel_rows = [fuels.fuel_feature_vector(int(code)) for code in fbfm]
    load = np.asarray([r["fuel_load_t_ac"] for r in fuel_rows], dtype=float)
    depth = np.asarray([r["fuel_depth_m"] for r in fuel_rows], dtype=float)
    sav = np.asarray([r["sav_ft_inv"] for r in fuel_rows], dtype=float)
    mx = np.asarray([r["mx_frac"] for r in fuel_rows], dtype=float)
    burnable = np.asarray([fuels.is_burnable(int(code)) for code in fbfm]) & ~water
    nonburnable = ~burnable

    area_ha = (
        geo.h3_res_metrics(9)["area_ha"] if cell_area_ha is None else float(cell_area_ha)
    )

    matrix = np.column_stack(
        [
            elev,
            slope,
            np.sin(np.deg2rad(upslope)),
            np.cos(np.deg2rad(upslope)),
            cc / 100.0,
            ch,
            cbh,
            cbd,
            load,
            depth,
            sav,
            mx,
            nonburnable.astype(float),
            water.astype(float),
            np.full(n, area_ha, dtype=float),
            elev_std,
            ndvi,
            nbr,
            s2_valid.astype(float),
        ]
    ).astype(np.float32)

    fuel_ids = np.asarray(
        [fuels.fuel_embedding_id(int(code)) for code in fbfm], dtype=np.int64
    )

    return NodeStatic(
        cells=list(cells),
        matrix=matrix,
        fuel_ids=fuel_ids,
        fbfm13=fbfm,
        burnable=burnable,
        water=water,
        upslope_deg=upslope,
        slope_deg=slope,
        elev_m=elev,
        canopy_cover_pct=cc,
        canopy_height_m=ch,
        fuel_depth_m=depth,
    )


def nearest_front_bearing(
    cell_lon: np.ndarray,
    cell_lat: np.ndarray,
    front_lon: np.ndarray,
    front_lat: np.ndarray,
) -> np.ndarray:
    """Compass bearing from each cell to its nearest front cell center."""
    if len(front_lon) == 0:
        return np.zeros(len(cell_lon), dtype=float)
    x, y = geo.project_lonlat(cell_lon, cell_lat)
    fx, fy = geo.project_lonlat(front_lon, front_lat)
    tree = cKDTree(np.column_stack([fx, fy]))
    _, idx = tree.query(np.column_stack([x, y]), k=1)
    return np.asarray(
        [
            geo.initial_bearing_deg(lat, lon, front_lat[j], front_lon[j])
            for lon, lat, j in zip(cell_lon, cell_lat, idx)
        ],
        dtype=float,
    )


def wind_adjustment_per_cell(static: NodeStatic) -> np.ndarray:
    """WAF per cell from fuel depth and canopy structure."""
    return np.asarray(
        [
            fuels.wind_adjustment_factor(d, cc, ch)
            for d, cc, ch in zip(
                static.fuel_depth_m,
                static.canopy_cover_pct,
                static.canopy_height_m,
            )
        ],
        dtype=float,
    )


def _seq_at(seq, t: int, n: int, default: float = 0.0) -> np.ndarray:
    """Return a scalar/array at history index t, broadcast to n nodes."""
    if seq is None:
        return np.full(n, default, dtype=float)
    arr = np.asarray(seq, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=float)
    if arr.ndim == 1:
        if len(arr) == n:
            return arr.astype(float)
        return np.full(n, float(arr[t]), dtype=float)
    # [T, N]
    return arr[t].astype(float)


def build_dynamic_sequence(
    static: NodeStatic,
    *,
    burned_hist: np.ndarray,
    dist_front_hist: np.ndarray,
    wind_speed_hist: Sequence[float],
    wind_from_hist: Sequence[float],
    front_bearing_hist: np.ndarray | None = None,
    erc_hist: Sequence[float] | None = None,
    bi_hist: Sequence[float] | None = None,
    fm1_hist: Sequence[float] | None = None,
    fm10_hist: Sequence[float] | None = None,
    fm100_hist: Sequence[float] | None = None,
    fm_live_hist: Sequence[float] | None = None,
    ros_base_hist: np.ndarray | None = None,
    ros_max_hist: np.ndarray | None = None,
    ros_dir_hist: np.ndarray | None = None,
    vpd_hist: Sequence[float] | None = None,
    fm1000_hist: Sequence[float] | None = None,
    steadiness_hist: Sequence[float] | None = None,
    wind_max_hist: Sequence[float] | None = None,
    max_dist_m: float = 3000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [N, T, F_dynamic] plus a per-step validity mask [N, T].

    All history arrays are ordered oldest -> current. Missing history is encoded
    with ``history_valid = 0``; it is not imputed with fake burn states.
    """
    n = len(static.cells)
    burned_hist = np.asarray(burned_hist, dtype=float)
    if burned_hist.ndim == 1:
        burned_hist = burned_hist[None, :]
    dist_front_hist = np.asarray(dist_front_hist, dtype=float)
    if dist_front_hist.ndim == 1:
        dist_front_hist = dist_front_hist[None, :]
    T = burned_hist.shape[0]
    if dist_front_hist.shape[0] != T:
        raise ValueError("burned_hist and dist_front_hist must have the same T")

    def hist_1d(seq, default: float = 0.0) -> np.ndarray:
        if seq is None:
            return np.full(T, default, dtype=float)
        arr = np.asarray(seq, dtype=float)
        if arr.ndim == 0:
            return np.full(T, float(arr), dtype=float)
        arr = arr.reshape(-1)
        if len(arr) == 1:
            return np.full(T, float(arr[0]), dtype=float)
        if len(arr) != T:
            raise ValueError(f"Expected a length-{T} history, got {len(arr)}")
        return arr

    wind_speed_h = hist_1d(wind_speed_hist)
    wind_from_h = hist_1d(wind_from_hist)
    erc_h = hist_1d(erc_hist)
    bi_h = hist_1d(bi_hist)
    fm1_h = hist_1d(fm1_hist)
    fm10_h = hist_1d(fm10_hist)
    fm100_h = hist_1d(fm100_hist)
    fm_live_h = hist_1d(fm_live_hist)
    vpd_h = hist_1d(vpd_hist)
    fm1000_h = hist_1d(fm1000_hist)
    steady_h = hist_1d(steadiness_hist, 1.0)
    wind_max_h = hist_1d(wind_max_hist) if wind_max_hist is not None else wind_speed_h.copy()

    if front_bearing_hist is None:
        front_bearing_hist = np.zeros((T, n), dtype=float)
    front_bearing_hist = np.asarray(front_bearing_hist, dtype=float)
    if front_bearing_hist.ndim == 0:
        front_bearing_hist = np.full((T, n), float(front_bearing_hist), dtype=float)
    elif front_bearing_hist.ndim == 1:
        if len(front_bearing_hist) == n:
            front_bearing_hist = np.tile(front_bearing_hist, (T, 1))
        elif len(front_bearing_hist) == T:
            front_bearing_hist = np.repeat(front_bearing_hist[:, None], n, axis=1)
        else:
            raise ValueError("front_bearing_hist must be length N or T")
    if front_bearing_hist.shape != (T, n):
        raise ValueError(f"front_bearing_hist must be {(T, n)}, got {front_bearing_hist.shape}")

    wind_to = geo.wind_toward_from_from(wind_from_h)

    out = np.zeros((n, T, len(FEATURE_DYNAMIC)), dtype=np.float32)
    valid = np.ones((n, T), dtype=bool)

    for t in range(T):
        burned = burned_hist[t]
        dist = dist_front_hist[t]
        dist = np.where(np.isfinite(dist), dist, max_dist_m)
        fb = front_bearing_hist[t]
        wind_to_t = float(wind_to[t])
        speed_t = float(wind_speed_h[t])

        wind_align = np.cos(np.deg2rad(fb - wind_to_t))
        up_align = np.cos(np.deg2rad(fb - static.upslope_deg))

        if ros_base_hist is not None and ros_max_hist is not None and ros_dir_hist is not None:
            rb = _seq_at(ros_base_hist, t, n, 0.0)
            rm = _seq_at(ros_max_hist, t, n, 0.0)
            rd = _seq_at(ros_dir_hist, t, n, 0.0)
            ros_proj = geo.ellipse_ros(rb, rm, rd, fb)
        else:
            rb = np.zeros(n)
            rm = np.zeros(n)
            ros_proj = np.zeros(n)

        values = {
            "burned_t": burned,
            "dist_to_front_m": dist,
            "dist_norm": np.clip(dist / max(max_dist_m, 1e-6), 0.0, 2.0),
            "wind_speed_ms": speed_t,
            "wind_from_sin": np.sin(np.deg2rad(float(wind_from_h[t]))),
            "wind_from_cos": np.cos(np.deg2rad(float(wind_from_h[t]))),
            "wind_align": wind_align,
            "upslope_align": up_align,
            "erc": erc_h[t],
            "bi": bi_h[t],
            "fm1_pct": fm1_h[t],
            "fm10_pct": fm10_h[t],
            "fm100_pct": fm100_h[t],
            "fm_live_pct": fm_live_h[t],
            "ros_base_m_min": rb,
            "ros_max_m_min": rm,
            "ros_proj_m_min": ros_proj,
            "vpd_kpa": vpd_h[t],
            "fm1000_pct": fm1000_h[t],
            "wind_steadiness": steady_h[t],
            "wind_max_ms": wind_max_h[t],
            "history_valid": 1.0,
        }
        for k, name in enumerate(FEATURE_DYNAMIC):
            out[:, t, k] = values[name]

    # Mark all-zero padded steps invalid. Callers may also pass an explicit mask.
    return out, valid


def persistence_score(dist_front_m: np.ndarray, scale_m: float = 500.0) -> np.ndarray:
    """Distance-decay hazard baseline: exp(-distance / scale)."""
    d = np.asarray(dist_front_m, dtype=float)
    d = np.where(np.isfinite(d), d, np.inf)
    return np.exp(-np.clip(d, 0.0, None) / max(scale_m, 1e-6))


def ros_score(
    ros_proj_m_min: np.ndarray,
    *,
    scale: float | None = None,
) -> np.ndarray:
    """Normalize projected ROS to [0, 1] for a physics baseline score."""
    r = np.asarray(ros_proj_m_min, dtype=float)
    r = np.where(np.isfinite(r), r, 0.0)
    s = float(np.nanpercentile(r, 99)) if np.any(r > 0) else 1.0
    s = s if scale is None else scale
    return np.clip(r / max(s, 1e-6), 0.0, 1.0)


def normalize_features(
    array: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """z-score with safe std; NaNs become 0 after centering."""
    a = np.asarray(array, dtype=np.float32)
    s = np.where(np.asarray(std) > 1e-8, np.asarray(std), 1.0).astype(np.float32)
    out = (a - np.asarray(mean, dtype=np.float32)) / s
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
