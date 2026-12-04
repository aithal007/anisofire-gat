"""Per-fire dataset builders for graph and raster baselines.

Per-fire layout (produced by scripts/05_build_cases.py):

    <fire_dir>/
      meta.json
      static.tif                 # 9 bands, 90 m, EPSG:5070
      snapshots.csv              # utc, acres, weather, moisture, ERC/BI
      burn/<UTC>.tif             # uint8 0/1
      ros/<UTC>.tif              # optional base_m_min, max_m_min, dir_deg

Graph samples are saved as PyTorch Geometric ``Data`` objects; raster samples
as compressed ``.npz`` windows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import features, fuels, geo, h3_graph
from .config import Config

STATIC_BAND_NAMES = [
    "elev_m",
    "slope_deg",
    "aspect_deg",
    "fbfm13",
    "canopy_cover_pct",
    "canopy_height_m",
    "canopy_base_height_m",
    "canopy_bulk_density",
    "nlcd_class",
    "ndvi",
    "nbr",
]

SNAPSHOT_COLUMNS = [
    "utc",
    "acres",
    "wind_speed_ms",
    "wind_from_deg",
    "temp_c",
    "rh_pct",
    "erc",
    "bi",
    "fm1_pct",
    "fm10_pct",
    "fm100_pct",
    "fm_live_pct",
]


def _require_rasterio():
    try:
        import rasterio  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "rasterio is required for dataset building; install with "
            "`pip install rasterio` or `pip install -e .[geo]`"
        ) from exc


def load_meta(fire_dir: str | Path) -> dict:
    path = Path(fire_dir) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_snapshots(fire_dir: str | Path) -> pd.DataFrame:
    path = Path(fire_dir) / "snapshots.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    if "utc" not in df.columns:
        raise ValueError(f"{path} must have a 'utc' column")
    df["utc"] = pd.to_datetime(df["utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["utc"]).sort_values("utc").reset_index(drop=True)
    for col in SNAPSHOT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def _burn_path(fire_dir: Path, utc: pd.Timestamp) -> Path:
    stamp = utc.strftime("%Y%m%dT%H%M")
    return fire_dir / "burn" / f"{stamp}.tif"


def _ros_path(fire_dir: Path, utc: pd.Timestamp) -> Path:
    stamp = utc.strftime("%Y%m%dT%H%M")
    return fire_dir / "ros" / f"{stamp}.tif"


def _static_stack(fire_dir: Path) -> features.RasterStack:
    _require_rasterio()
    path = fire_dir / "static.tif"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    import rasterio

    with rasterio.open(path) as src:
        count = src.count
    # Older 9-band stacks (no Sentinel-2) remain readable; S2 features are then
    # flagged invalid via s2_valid = 0.
    return features.RasterStack.from_file(path, STATIC_BAND_NAMES[:count])


def _mask_stack(path: Path) -> features.RasterStack:
    _require_rasterio()
    return features.RasterStack.from_file(path, ["burned"])


def _bbox_cells(stack: features.RasterStack, resolution: int, buffer_deg: float = 0.02):
    from shapely.geometry import box

    tr = stack.transform
    h, w = stack.data.shape[1], stack.data.shape[2]
    # Corners in raster CRS, then to WGS84 via the stack's transform.
    xs = [tr.c, tr.c + tr.a * w]
    ys = [tr.f, tr.f + tr.e * h]
    from pyproj import Transformer

    to_wgs = Transformer.from_crs(stack.crs, "EPSG:4326", always_xy=True)
    lons, lats = to_wgs.transform(
        [min(xs), max(xs), min(xs), max(xs)],
        [min(ys), min(ys), max(ys), max(ys)],
    )
    geom = box(min(lons), min(lats), max(lons), max(lats)).buffer(buffer_deg)
    return geo.cells_for_geometry(geom, resolution)


def _sample_burn(stack: features.RasterStack, cells: Sequence[str], threshold: float):
    lon, lat = geo.cell_centers(cells)
    frac, majority = stack.sample_majority(lon, lat, threshold=threshold)
    return frac, majority


def _ros_values(
    fire_dir: Path,
    utc: pd.Timestamp,
    cells: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
    path = _ros_path(fire_dir, utc)
    if not path.exists():
        return None, None, None
    _require_rasterio()
    stack = features.RasterStack.from_file(path)
    names = stack.band_names
    lon, lat = geo.cell_centers(cells)
    vals = stack.sample(lon, lat, method="bilinear")
    if all(n in names for n in ("base_m_min", "max_m_min", "dir_deg")):
        base = vals[:, names.index("base_m_min")]
        mx = vals[:, names.index("max_m_min")]
        direction = vals[:, names.index("dir_deg")]
    elif vals.shape[1] >= 3:
        base, mx, direction = vals[:, 0], vals[:, 1], vals[:, 2]
    else:
        return None, None, None
    return (
        np.nan_to_num(base, nan=0.0),
        np.nan_to_num(mx, nan=0.0),
        np.nan_to_num(direction, nan=0.0),
    )


def wind_strength(speed_ms: float, steadiness: float = 1.0, scale_ms: float = 5.0) -> float:
    """Gate in [0, 1]: (1 − exp(−U/U0)) · steadiness, U0 = 5 m/s."""
    u = max(0.0, float(speed_ms)) if np.isfinite(speed_ms) else 0.0
    s = float(np.clip(steadiness, 0.0, 1.0)) if np.isfinite(steadiness) else 1.0
    return float((1.0 - np.exp(-u / scale_ms)) * s)


def _spread_path(fire_dir: Path, utc: pd.Timestamp) -> Path:
    return fire_dir / "grass" / f"spread_{utc.strftime('%Y%m%dT%H%M')}.tif"


def _spread_score(
    fire_dir: Path,
    utc: pd.Timestamp,
    cells: Sequence[str],
    dt_hours: float,
    burned_t: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Score cells by GRASS ``r.spread`` arrival time within the interval.

    ``r.spread`` writes cumulative arrival minutes from the perimeter at t;
    cells not reached within ``lag`` are null. Score = 1 − arrival/Δt for
    reached cells (1 at the front, 0 at the horizon), 0 otherwise; the
    Δt-thresholded score > 0 is the classical physical prediction.
    """
    path = _spread_path(fire_dir, utc)
    n = len(cells)
    if not path.exists():
        return np.zeros(n, dtype=float), False
    stack = features.RasterStack.from_file(path, ["arrival_min"])
    lon, lat = geo.cell_centers(cells)
    # Earliest arrival over the cell's children (a cell burns when any part burns).
    clon, clat, parent = features._zonal_points(list(cells), 10)
    arr = stack.sample(clon, clat, method="nearest")[:, 0]
    arr = np.where(np.isfinite(arr) & (arr >= 0), arr, np.inf)
    first = np.full(n, np.inf)
    np.minimum.at(first, parent, arr)
    horizon = max(float(dt_hours) * 60.0, 1.0)
    score = np.where(np.isfinite(first), np.clip(1.0 - first / horizon, 0.0, 1.0), 0.0)
    score = np.where(first <= horizon, np.maximum(score, 1e-3), 0.0)
    score[np.asarray(burned_t, dtype=bool)] = 1.0
    return score, True


def _history_window(i: int, history: int) -> list[int]:
    start = max(0, i - history + 1)
    return list(range(start, i + 1))


def _pad_history(arrays: list[np.ndarray], history: int, fill: float = 0.0) -> np.ndarray:
    """Left-pad a list of [N] or [N,F] arrays to length ``history``."""
    if not arrays:
        raise ValueError("empty history")
    pad = history - len(arrays)
    out = []
    for _ in range(max(0, pad)):
        out.append(np.full_like(arrays[0], fill))
    out.extend(arrays)
    return np.stack(out, axis=0)


def build_fire_graphs(
    fire_dir: str | Path,
    cfg: Config,
    *,
    save: bool = True,
    out_dir: str | Path | None = None,
    history: int | None = None,
) -> list:
    """Build all growth-pair graph samples for one fire directory.

    Returns a list of ``torch_geometric.data.Data`` objects. Requires the
    per-fire files described in the module docstring.
    """
    import torch
    from torch_geometric.data import Data

    fire_dir = Path(fire_dir)
    meta = load_meta(fire_dir)
    incident = str(meta.get("incident_c") or fire_dir.name)
    snaps = load_snapshots(fire_dir)
    if len(snaps) < 2:
        return []

    res = int(cfg.h3.resolution)
    buffer_rings = int(cfg.h3.buffer_rings)
    two_ring = bool(cfg.h3.two_ring)
    max_nodes = int(cfg.h3.max_nodes)
    burn_thr = float(cfg.h3.burn_fraction_threshold)
    h = int(history if history is not None else cfg.h3.history_steps)
    max_dist = float(cfg.h3.max_radius_m)
    spec = h3_graph.GraphSpec(
        resolution=res,
        buffer_rings=buffer_rings,
        two_ring=two_ring,
        max_nodes=max_nodes,
    )

    static_stack = _static_stack(fire_dir)
    all_cells = _bbox_cells(static_stack, res)
    if not all_cells:
        return []

    # Burn state at every snapshot for the bbox cells.
    burn_frac: dict[int, np.ndarray] = {}
    burn_bool: dict[int, np.ndarray] = {}
    for i, row in snaps.iterrows():
        path = _burn_path(fire_dir, row["utc"])
        if not path.exists():
            raise FileNotFoundError(f"Missing burn mask {path}")
        stack = _mask_stack(path)
        frac, majority = _sample_burn(stack, all_cells, burn_thr)
        burn_frac[i] = frac
        burn_bool[i] = majority

    out: list = []
    save_dir = Path(out_dir) if out_dir else Path(cfg.path_for("processed")) / "graphs" / incident
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(snaps) - 1):
        cur = snaps.iloc[i]
        nxt = snaps.iloc[i + 1]
        dt_hours = (nxt["utc"] - cur["utc"]).total_seconds() / 3600.0
        if dt_hours <= 0:
            continue

        burned_all = burn_bool[i]
        burn_cells = [c for c, b in zip(all_cells, burned_all) if b]
        if not burn_cells:
            continue

        # Active domain without the early cap; truncate after distance is known.
        active = h3_graph.active_domain(
            burn_cells, spec, max_nodes=10**9
        )
        if len(active) > max_nodes:
            lon0, lat0 = geo.cell_centers(active)
            burn_set = set(burn_cells)
            burned_active = np.asarray(
                [c in burn_set for c in active], dtype=bool
            )
            d0 = geo.distance_to_front_m(
                lon0, lat0, *geo.cell_centers(burn_cells), crs="EPSG:5070"
            )
            active = h3_graph.truncate_by_distance(active, burned_active, d0, max_nodes)
        if len(active) < 10:
            continue

        lon, lat = geo.cell_centers(active)
        child_res = getattr(cfg.h3, "zonal_child_res", 11) if hasattr(cfg, "h3") else 11
        static = features.build_node_static(static_stack, active, child_res=child_res)

        # All burn states sampled at the active cells (for history and target).
        def burn_state(idx: int) -> np.ndarray:
            stack = _mask_stack(_burn_path(fire_dir, snaps.iloc[idx]["utc"]))
            _, majority = _sample_burn(stack, active, burn_thr)
            return majority

        states = [burn_state(j) for j in range(len(snaps))]
        burned_t = states[i]
        burned_t1 = states[i + 1]

        hist_idx = _history_window(i, h)
        pad = h - len(hist_idx)
        burned_hist = _pad_history([states[j].astype(float) for j in hist_idx], h)
        dist_hist: list[np.ndarray] = []
        bearing_hist: list[np.ndarray] = []
        for j in hist_idx:
            front_cells = [c for c, b in zip(active, states[j]) if b]
            if front_cells:
                flon, flat = geo.cell_centers(front_cells)
                d = geo.distance_to_front_m(lon, lat, flon, flat, crs="EPSG:5070")
                # Spread direction = bearing FROM the nearest front cell TO this
                # cell (fire travels front -> cell). nearest_front_bearing returns
                # cell -> front, so rotate by 180 deg. With this convention a
                # downwind cell has wind_align = +1 and receives the head-fire
                # (max) Rothermel ROS in ros_proj, not the backing ROS.
                b = (features.nearest_front_bearing(lon, lat, flon, flat) + 180.0) % 360.0
            else:
                d = np.full(len(active), max_dist, dtype=float)
                b = np.zeros(len(active), dtype=float)
            dist_hist.append(np.nan_to_num(d, nan=max_dist))
            bearing_hist.append(b)
        dist_hist = _pad_history(dist_hist, h, fill=max_dist)
        bearing_hist = _pad_history(bearing_hist, h, fill=0.0)

        # Weather/moisture history from snapshots.csv, left-padded.
        def series(col: str, default: float = 0.0) -> np.ndarray:
            vals = [
                float(snaps.iloc[j][col])
                if pd.notna(snaps.iloc[j].get(col))
                else default
                for j in hist_idx
            ]
            # Left-pad to the history length with the oldest real value; the
            # padded steps are flagged history_valid = 0 below.
            if len(vals) < h:
                vals = [vals[0]] * (h - len(vals)) + vals
            return np.asarray(vals, dtype=float)

        # Directional wind: HRRR forecast initialized at t averaged over
        # (t, t+dt] by default (known at decision time), else analysis at t.
        wind_source = str(getattr(cfg.features, "wind_source", "forecast_interval"))
        if wind_source == "forecast_interval" and "fc_wind_speed_ms" in snaps.columns:
            wind_speed = series("fc_wind_speed_ms")
            wind_from = series("fc_wind_from_deg")
            wind_max = series("fc_wind_max_ms")
            steadiness = series("fc_wind_steadiness", 1.0)
        else:
            wind_speed = series("wind_speed_ms")
            wind_from = series("wind_from_deg")
            wind_max = series("gust_ms") if "gust_ms" in snaps.columns else wind_speed
            steadiness = np.ones_like(wind_speed)
        vpd = series("vpd_kpa")
        fm1000 = series("fm1000_pct")
        erc = series("erc")
        bi = series("bi")
        fm1 = series("fm1_pct")
        fm10 = series("fm10_pct")
        fm100 = series("fm100_pct")
        fm_live = series("fm_live_pct")

        # Optional ROS maps for each history step.
        ros_hist = [_ros_values(fire_dir, snaps.iloc[j]["utc"], active) for j in hist_idx]
        if all(r[0] is not None for r in ros_hist):
            ros_base = _pad_history([r[0] for r in ros_hist], h)
            ros_max = _pad_history([r[1] for r in ros_hist], h)
            ros_dir = _pad_history([r[2] for r in ros_hist], h)
        else:
            ros_base = ros_max = ros_dir = None

        x_dyn, _ = features.build_dynamic_sequence(
            static,
            burned_hist=burned_hist,
            dist_front_hist=dist_hist,
            wind_speed_hist=wind_speed,
            wind_from_hist=wind_from,
            front_bearing_hist=bearing_hist,
            erc_hist=erc,
            bi_hist=bi,
            fm1_hist=fm1,
            fm10_hist=fm10,
            fm100_hist=fm100,
            fm_live_hist=fm_live,
            ros_base_hist=ros_base,
            ros_max_hist=ros_max,
            ros_dir_hist=ros_dir,
            vpd_hist=vpd,
            fm1000_hist=fm1000,
            steadiness_hist=steadiness,
            wind_max_hist=wind_max,
            max_dist_m=max_dist,
        )
        if pad:
            # Left-padded steps are not real history.
            x_dyn[:, :pad, features.FEATURE_DYNAMIC.index("history_valid")] = 0.0

        # Current ROS projected along the direction to the front.
        cur_ros = ros_hist[-1] if ros_hist else (None, None, None)
        if cur_ros[0] is not None:
            ros_proj = geo.ellipse_ros(cur_ros[0], cur_ros[1], cur_ros[2], bearing_hist[-1])
        else:
            ros_proj = np.zeros(len(active), dtype=float)

        topo = h3_graph.topology(active, two_ring=two_ring, resolution=res)
        if topo["edge_index"].shape[1] == 0:
            continue

        edge_attr, edge_phys = h3_graph.edge_features(
            topo,
            wind_speed_ms=float(wind_speed[-1]),
            wind_from_deg=float(wind_from[-1]),
            upslope_deg=static.upslope_deg,
            rel_elev_m=static.elev_m,
            slope_deg=static.slope_deg,
            barrier=~static.burnable,
            ros_base_m_min=cur_ros[0],
            ros_max_m_min=cur_ros[1],
            ros_dir_deg=cur_ros[2],
        )
        # Wind strength gate for the fixed physics bias: a calm or shifting
        # wind should not steer attention as hard as a steady gale.
        strength = wind_strength(float(wind_speed[-1]), float(steadiness[-1]))
        edge_phys[:, 0:2] *= strength

        target_mask = (~burned_t) & static.burnable
        y = burned_t1.astype(np.float32)
        if not np.any(target_mask):
            continue

        dist_cur = dist_hist[-1]
        persist = features.persistence_score(dist_cur, scale_m=500.0)
        ros_baseline = features.ros_score(ros_proj)
        # GRASS r.spread arrival-time baseline (classical elliptical spread).
        spread_score, spread_valid = _spread_score(fire_dir, cur["utc"], active, dt_hours, burned_t)

        data = Data(
            num_nodes=len(active),
            x_static=torch.from_numpy(static.matrix.astype(np.float32)),
            fuel_id=torch.from_numpy(static.fuel_ids.astype(np.int64)),
            x_dyn=torch.from_numpy(x_dyn.astype(np.float32)),
            dt_hours=torch.full((len(active),), float(dt_hours), dtype=torch.float32),
            edge_index=torch.from_numpy(topo["edge_index"].astype(np.int64)),
            edge_attr=torch.from_numpy(edge_attr.astype(np.float32)),
            edge_phys=torch.from_numpy(edge_phys.astype(np.float32)),
            y=torch.from_numpy(y.astype(np.float32)),
            target_mask=torch.from_numpy(target_mask.astype(bool)),
            burnable=torch.from_numpy(static.burnable.astype(bool)),
            persist_score=torch.from_numpy(persist.astype(np.float32)),
            ros_score=torch.from_numpy(ros_baseline.astype(np.float32)),
            ros_target=torch.from_numpy(np.asarray(ros_proj, dtype=np.float32)),
            spread_score=torch.from_numpy(spread_score.astype(np.float32)),
            spread_valid=torch.full((len(active),), bool(spread_valid), dtype=torch.bool),
            ros_valid=torch.full(
                (len(active),), bool(cur_ros[0] is not None), dtype=torch.bool
            ),
        )
        data.cell_ids = list(active)
        data.incident_c = incident
        data.t0 = cur["utc"].isoformat()
        data.t1 = nxt["utc"].isoformat()
        data.dt_hours_value = float(dt_hours)
        # Raw (unnormalized) inputs for the wind-rotation counterfactual.
        data.spread_bearing = torch.from_numpy(np.asarray(bearing_hist[-1], dtype=np.float32))
        data.upslope_deg = torch.from_numpy(np.asarray(static.upslope_deg, dtype=np.float32))
        data.wind_from_deg_value = float(wind_from[-1])
        data.wind_speed_value = float(wind_speed[-1])
        data.bbox = [float(v) for v in (lon.min(), lat.min(), lon.max(), lat.max())]

        if save:
            stamp = cur["utc"].strftime("%Y%m%dT%H%M")
            torch.save(data, save_dir / f"{stamp}.pt")
        out.append(data)

    return out


def compute_norm_stats(
    paths: Iterable[str | Path],
    *,
    max_files: int | None = None,
) -> dict[str, list[float]]:
    """Compute z-score statistics over raw graph samples (training fold only)."""
    import torch

    paths = list(paths)
    if max_files:
        paths = paths[:max_files]
    if not paths:
        raise ValueError("No graph files for normalization statistics")

    def acc(name: str, dim: int):
        total = None
        total_sq = None
        count = 0
        for p in paths:
            d = load_graph(p)
            a = getattr(d, name).detach().cpu().double().numpy()
            if a.size == 0:
                continue
            if total is None:
                total = np.zeros(a.shape[-1], dtype=np.float64)
                total_sq = np.zeros(a.shape[-1], dtype=np.float64)
            flat = a.reshape(-1, a.shape[-1])
            finite = np.isfinite(flat)
            flat = np.where(finite, flat, 0.0)
            total += flat.sum(axis=0)
            total_sq += (flat**2).sum(axis=0)
            count += flat.shape[0]
        mean = total / max(count, 1)
        var = np.maximum(total_sq / max(count, 1) - mean**2, 1e-12)
        return mean.tolist(), np.sqrt(var).tolist()

    static_mean, static_std = acc("x_static", 1)
    dyn_mean, dyn_std = acc("x_dyn", 2)
    edge_mean, edge_std = acc("edge_attr", 1)

    # Preserve binary / bounded channels exactly; z-scoring them would destroy
    # their semantics (e.g. history_valid must stay 0/1 for the GRU mask).
    for name in features.FEATURE_STATIC:
        if name in ("is_nonburnable", "is_water"):
            j = features.FEATURE_STATIC.index(name)
            static_mean[j], static_std[j] = 0.0, 1.0
    for name in ("burned_t", "history_valid"):
        j = features.FEATURE_DYNAMIC.index(name)
        dyn_mean[j], dyn_std[j] = 0.0, 1.0
    for name in ("barrier", "ring2"):
        j = features.FEATURE_EDGE.index(name)
        edge_mean[j], edge_std[j] = 0.0, 1.0

    return {
        "static_mean": static_mean,
        "static_std": static_std,
        "dynamic_mean": dyn_mean,
        "dynamic_std": dyn_std,
        "edge_mean": edge_mean,
        "edge_std": edge_std,
        "n_files": len(paths),
    }


def save_norm_stats(stats: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)


def load_norm_stats(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def apply_norm(data, stats: dict):
    """Apply training-fold z-score statistics to a PyG Data object in place."""
    import torch

    def norm(t, mean, std):
        m = torch.tensor(mean, dtype=t.dtype)
        s = torch.tensor(std, dtype=t.dtype)
        s = torch.where(s > 1e-8, s, torch.ones_like(s))
        out = (t - m) / s
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    if stats:
        data.x_static = norm(data.x_static, stats["static_mean"], stats["static_std"])
        data.x_dyn = norm(data.x_dyn, stats["dynamic_mean"], stats["dynamic_std"])
        data.edge_attr = norm(data.edge_attr, stats["edge_mean"], stats["edge_std"])
    return data


def load_graph(path: str | Path):
    """Load one graph file.

    ``"base.pt::extra.pt"`` loads ``base.pt`` and appends the edges stored in
    ``extra.pt`` (``edge_index``/``edge_attr``/``edge_phys``), e.g. the long
    downwind edges written by scripts/14_downwind_edges.py. Storing only the
    extra edges keeps the augmented set ~10x smaller than full copies.
    """
    import torch

    base, _, extra = str(path).partition("::")
    data = torch.load(base, weights_only=False)
    if extra:
        e = torch.load(extra, weights_only=False)
        if int(e["edge_index"].shape[1]) > 0:
            data.edge_index = torch.cat([data.edge_index, e["edge_index"].long()], dim=1)
            data.edge_attr = torch.cat([data.edge_attr, e["edge_attr"].to(data.edge_attr.dtype)], dim=0)
            data.edge_phys = torch.cat([data.edge_phys, e["edge_phys"].to(data.edge_phys.dtype)], dim=0)
    return data


class GraphDataset:
    """Lazy-loading dataset of PyG graph files with optional normalization."""

    def __init__(self, paths: Sequence[str | Path], stats: dict | None = None):
        self.paths = [str(p) for p in paths]
        self.stats = stats

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        import torch

        data = load_graph(self.paths[idx])
        if self.stats:
            apply_norm(data, self.stats)
        return data

    @staticmethod
    def from_manifest(manifest_csv: str | Path, split: str, stats: dict | None = None):
        df = pd.read_csv(manifest_csv)
        if "split" not in df.columns or "path" not in df.columns:
            raise ValueError("manifest must have 'split' and 'path' columns")
        paths = df.loc[df["split"] == split, "path"].tolist()
        return GraphDataset(paths, stats=stats)


# ---------------------------------------------------------------------------
# Raster windows for U-Net / ConvLSTM baselines
# ---------------------------------------------------------------------------
def _center_window(shape: tuple[int, int], size: int) -> tuple[slice, slice]:
    h, w = shape
    r0 = max(0, h // 2 - size // 2)
    c0 = max(0, w // 2 - size // 2)
    return slice(r0, r0 + size), slice(c0, c0 + size)


def _pad_to(arr: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    h, w = arr.shape[-2:]
    ph = max(0, size - h)
    pw = max(0, size - w)
    if ph == 0 and pw == 0:
        return arr
    pad = [(0, 0)] * (arr.ndim - 2) + [(0, ph), (0, pw)]
    return np.pad(arr, pad, mode="constant", constant_values=fill)


def build_raster_samples(
    fire_dir: str | Path,
    cfg: Config,
    *,
    size: int = 128,
    save: bool = True,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Build fixed-size raster windows for U-Net/ConvLSTM baselines.

    Channels: 9 static + T burn history + 5 weather scalars + 3 ROS maps.
    Missing ROS maps are zero-filled. The window is centered on the raster.
    """
    _require_rasterio()
    import rasterio

    fire_dir = Path(fire_dir)
    meta = load_meta(fire_dir)
    incident = str(meta.get("incident_c") or fire_dir.name)
    snaps = load_snapshots(fire_dir)
    if len(snaps) < 2:
        return []
    h = int(cfg.h3.history_steps)
    out_paths: list[Path] = []
    save_dir = Path(out_dir) if out_dir else Path(cfg.path_for("processed")) / "raster" / incident
    if save:
        save_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(fire_dir / "static.tif") as src:
        static = src.read().astype(np.float32)
        shape = static.shape[1:]
    # Fixed channel layout: pad missing trailing bands (e.g. Sentinel-2) with 0
    # and replace nodata/NaN so every raster sample has the same channels.
    if static.shape[0] < len(STATIC_BAND_NAMES):
        pad = np.zeros((len(STATIC_BAND_NAMES) - static.shape[0], *shape), dtype=np.float32)
        static = np.concatenate([static, pad], axis=0)
    static = np.where(np.isfinite(static) & (static > -9000), static, 0.0).astype(np.float32)

    masks: dict[int, np.ndarray] = {}
    for i, row in snaps.iterrows():
        with rasterio.open(_burn_path(fire_dir, row["utc"])) as src:
            masks[i] = (src.read(1) > 0).astype(np.float32)

    rs, cs = _center_window(shape, size)
    static_win = _pad_to(static[:, rs, cs], size)

    for i in range(len(snaps) - 1):
        cur = snaps.iloc[i]
        nxt = snaps.iloc[i + 1]
        dt_hours = (nxt["utc"] - cur["utc"]).total_seconds() / 3600.0
        if dt_hours <= 0:
            continue
        hist_idx = _history_window(i, h)
        burn_steps = [_pad_to(masks[j][rs, cs], size) for j in hist_idx]
        pad = h - len(burn_steps)
        if pad > 0:
            # Fixed channel count across samples: left-pad missing history with zeros.
            burn_steps = [np.zeros_like(burn_steps[0]) for _ in range(pad)] + burn_steps
        burn_hist = np.stack(burn_steps, axis=0)
        burned_t = _pad_to(masks[i][rs, cs], size) > 0.5
        burned_t1 = _pad_to(masks[i + 1][rs, cs], size) > 0.5
        target = (~burned_t) & burned_t1

        # Weather scalars per history step, broadcast to channels.
        weather = []
        for col, default in [
            ("wind_speed_ms", 0.0),
            ("wind_from_deg", 0.0),
            ("fm1_pct", 0.0),
            ("fm_live_pct", 0.0),
            ("erc", 0.0),
        ]:
            vals = [
                float(snaps.iloc[j][col]) if pd.notna(snaps.iloc[j].get(col)) else default
                for j in hist_idx
            ]
            weather.append(np.full((size, size), vals[-1], dtype=np.float32))
        weather = np.stack(weather, axis=0)

        ros = np.zeros((3, size, size), dtype=np.float32)
        rp = _ros_path(fire_dir, cur["utc"])
        if rp.exists():
            with rasterio.open(rp) as src:
                arr = src.read().astype(np.float32)
            if arr.shape[0] >= 3:
                ros = _pad_to(arr[:3, rs, cs], size)

        x = np.concatenate([static_win, burn_hist, weather, ros], axis=0)
        # Candidate mask: unburned at t and not water (band 9 = nlcd; 11 = water).
        nlcd = static_win[8]
        mask = (~burned_t) & (nlcd != 11)
        y = burned_t1.astype(np.float32)

        if save:
            stamp = cur["utc"].strftime("%Y%m%dT%H%M")
            path = save_dir / f"{stamp}.npz"
            np.savez_compressed(
                path,
                x=x.astype(np.float32),
                y=y,
                mask=mask,
                target=target,
                dt_hours=np.float32(dt_hours),
                utc=str(cur["utc"]),
            )
            out_paths.append(path)
    return out_paths


class RasterDataset:
    """Lazy .npz raster-window dataset."""

    def __init__(self, paths: Sequence[str | Path]):
        self.paths = [str(p) for p in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        import torch

        with np.load(self.paths[idx]) as z:
            return {
                "x": torch.from_numpy(z["x"]),
                "y": torch.from_numpy(z["y"]),
                "mask": torch.from_numpy(z["mask"]),
                "dt_hours": torch.tensor(float(z["dt_hours"])),
            }
