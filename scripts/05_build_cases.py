"""Assemble per-fire case directories on a common 90 m EPSG:5070 grid.

Expected inputs
---------------
* ``--perimeters``: GeoPackage/GeoJSON/CSV with ``incident_c``, ``utc`` and
  polygon geometry; ``01_ingest_nirops.py`` writes
  ``outputs/manifests/perimeters.gpkg``.
* ``--static-dir``: either the per-fire multi-band stack exported by
  ``02_export_gee.py`` (``anisofire_static_<Incident>.tif``), or individual
  GeoTIFFs named ``elev.tif``, ``fbfm13.tif``, ``canopy_cover.tif``,
  ``canopy_height.tif``, ``canopy_base_height.tif``,
  ``canopy_bulk_density.tif``, ``nlcd.tif``.
* ``--weather-dir``: optional HRRR CSVs from ``03_fetch_hrrr.py``.

A fire directory contains ``meta.json``, ``static.tif`` (9 bands),
``snapshots.csv``, and ``burn/<UTC>.tif``. The GEE stack supplies 7 bands
(DEM, FBFM13, four canopy layers, NLCD); slope and aspect are derived locally.
Missing optional layers are filled with documented defaults and flagged in
``meta.json``; they are never silently treated as observations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import fuel_moisture, geo, opendata  # noqa: E402
from anisofire.config import load_config  # noqa: E402
from anisofire.dataset import STATIC_BAND_NAMES  # noqa: E402

DEFAULTS = {
    "elev.tif": 0.0,
    "fbfm13.tif": 1.0,
    "canopy_cover.tif": 0.0,
    "canopy_height.tif": 0.0,
    "canopy_base_height.tif": 0.0,
    "canopy_bulk_density.tif": 0.0,
    "nlcd.tif": 41.0,
}
CONTINUOUS = {"elev.tif", "canopy_cover.tif", "canopy_height.tif", "canopy_base_height.tif", "canopy_bulk_density.tif"}

# GEE band names from 02_export_gee.py. Keys are the canonical names used by
# STATIC_BAND_NAMES; aliases cover common LANDFIRE/3DEP band labels.
GEE_STATIC_ALIASES: dict[str, tuple[str, ...]] = {
    "elev_m": ("elev_m", "elevation", "dem"),
    "fbfm13": ("fbfm13", "fbfm", "fuel"),
    "canopy_cover_pct": ("canopy_cover_pct", "canopy_cover", "cc"),
    "canopy_height_m": ("canopy_height_m", "canopy_height", "ch"),
    "canopy_base_height_m": ("canopy_base_height_m", "canopy_base_height", "cbh"),
    "canopy_bulk_density": ("canopy_bulk_density", "cbd"),
    "nlcd_class": ("nlcd_class", "nlcd"),
}
# Documented band order of the 7-band stack built by 02_export_gee._static_stack.
GEE_STATIC_ORDER = [
    "elev_m",
    "fbfm13",
    "canopy_cover_pct",
    "canopy_height_m",
    "canopy_bulk_density",
    "canopy_base_height_m",
    "nlcd_class",
]


def _stack_band_indices(descriptions: list[str | None]) -> dict[str, int]:
    """Map canonical static-band names to 1-based band indices.

    Prefer band descriptions because GEE preserves the ``rename()`` labels.
    Fall back to the documented export order only when the stack has exactly
    seven bands; otherwise fail loudly rather than silently mis-assigning a
    fuel layer to an elevation band.
    """
    names = [str(d or "").strip().lower() for d in descriptions]
    mapping: dict[str, int] = {}
    for target, aliases in GEE_STATIC_ALIASES.items():
        for alias in aliases:
            if alias in names:
                mapping[target] = names.index(alias) + 1
                break
    if len(mapping) != len(GEE_STATIC_ALIASES):
        if len(names) == len(GEE_STATIC_ORDER):
            mapping = {name: i + 1 for i, name in enumerate(GEE_STATIC_ORDER)}
        else:
            missing = sorted(set(GEE_STATIC_ALIASES) - set(mapping))
            raise ValueError(
                "Cannot identify static bands "
                f"{missing} in {descriptions!r}; expected descriptions or a "
                f"7-band stack in the order {GEE_STATIC_ORDER}"
            )
    return mapping


def _find_gee_stack(static_dir: Path | None, incident: str) -> Path | None:
    if static_dir is None:
        return None
    candidates = [
        static_dir / f"anisofire_static_{incident}.tif",
        static_dir / f"{incident}_static.tif",
        static_dir / incident / f"anisofire_static_{incident}.tif",
        static_dir / incident / f"{incident}_static.tif",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


S2_BANDS = ["ndvi", "nbr"]


def _find_s2(static_dir: Path | None, incident: str) -> Path | None:
    if static_dir is None:
        return None
    for path in (static_dir / f"anisofire_s2_{incident}.tif", static_dir / incident / f"anisofire_s2_{incident}.tif"):
        if path.exists():
            return path
    return None


def _read_perimeters(path: Path, cfg) -> "object":
    import geopandas as gpd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
        if "geometry" not in df.columns and "wkt" not in df.columns:
            raise ValueError("CSV perimeters need a geometry/wkt column")
        geom_col = "geometry" if "geometry" in df.columns else "wkt"
        gdf = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkt(df[geom_col]), crs="EPSG:4326")
    else:
        gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs).upper() not in ("EPSG:4326", "WGS 84"):
        gdf = gdf.to_crs("EPSG:4326")
    if "incident_c" not in gdf.columns:
        raise ValueError("Perimeters need an incident_c column")
    utc_col = "utc" if "utc" in gdf.columns else "valid_time" if "valid_time" in gdf.columns else None
    if utc_col is None:
        raise ValueError("Perimeters need a utc (or valid_time) column")
    gdf["utc"] = pd.to_datetime(gdf[utc_col], utc=True, errors="coerce")
    gdf = gdf.dropna(subset=["utc", "geometry"])
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    years = gdf["utc"].dt.year
    gdf = gdf[(years >= int(cfg.nirops.year_min)) & (years <= int(cfg.nirops.year_max))]
    return gdf.sort_values(["incident_c", "utc"]).reset_index(drop=True)


def _target_grid(gdf, cfg, resolution_m: float):
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.ops import transform as shp_transform

    tr = Transformer.from_crs("EPSG:4326", str(cfg.project.crs_working), always_xy=True)
    geoms = [shp_transform(tr.transform, g) for g in gdf.geometry]
    minx = min(g.bounds[0] for g in geoms)
    miny = min(g.bounds[1] for g in geoms)
    maxx = max(g.bounds[2] for g in geoms)
    maxy = max(g.bounds[3] for g in geoms)
    buffer = float(cfg.gee.buffer_m)
    minx -= buffer
    miny -= buffer
    maxx += buffer
    maxy += buffer
    width = int(np.ceil((maxx - minx) / resolution_m))
    height = int(np.ceil((maxy - miny) / resolution_m))
    if width * height > int(cfg.grass.max_cells):
        raise ValueError(f"Grid {width}x{height} exceeds grass.max_cells={cfg.grass.max_cells}")
    transform = from_origin(minx, maxy, resolution_m, resolution_m)
    return transform, width, height, geoms


def _reproject(
    src_path: Path,
    transform,
    crs,
    shape,
    fill: float,
    categorical: bool,
    *,
    band: int = 1,
):
    import rasterio
    from rasterio.warp import Resampling, reproject

    dst = np.full(shape, fill, dtype=np.float32)
    if not src_path.exists():
        return dst
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, int(band)),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=fill,
            resampling=Resampling.nearest if categorical else Resampling.bilinear,
        )
    return dst


def _write_static(
    fire_dir: Path,
    transform,
    crs,
    shape,
    static_dir: Path | None,
    resolution_m: float,
    *,
    incident: str,
) -> dict:
    import rasterio

    stack_path = _find_gee_stack(static_dir, incident)
    stack_bands: dict[str, int] = {}
    if stack_path is not None:
        with rasterio.open(stack_path) as src:
            stack_bands = _stack_band_indices(list(src.descriptions))

    bands = []
    used = {}
    s2_path = _find_s2(static_dir, incident)
    for name in STATIC_BAND_NAMES:
        if name in ("slope_deg", "aspect_deg"):
            bands.append(None)
            continue
        if name in S2_BANDS:
            # Missing S2 stays NaN (written as nodata) and is flagged by s2_valid
            # downstream; it is never replaced by an invented observation.
            if s2_path is not None:
                arr = _reproject(s2_path, transform, crs, shape, np.nan, categorical=False,
                                 band=S2_BANDS.index(name) + 1)
                used[name] = {"source": f"{s2_path}:band{S2_BANDS.index(name) + 1}",
                              "valid_fraction": float(np.isfinite(arr).mean())}
            else:
                arr = np.full(shape, np.nan, dtype=np.float32)
                used[name] = {"source": "missing"}
            bands.append(arr)
            continue
        if stack_path is not None:
            band = stack_bands[name]
            source_name = {
                "elev_m": "elev.tif",
                "fbfm13": "fbfm13.tif",
                "canopy_cover_pct": "canopy_cover.tif",
                "canopy_height_m": "canopy_height.tif",
                "canopy_base_height_m": "canopy_base_height.tif",
                "canopy_bulk_density": "canopy_bulk_density.tif",
                "nlcd_class": "nlcd.tif",
            }[name]
            arr = _reproject(
                stack_path,
                transform,
                crs,
                shape,
                DEFAULTS[source_name],
                categorical=source_name not in CONTINUOUS,
                band=band,
            )
            used[name] = {"source": f"{stack_path}:band{band}"}
            bands.append(arr)
            continue
        src_name = {
            "elev_m": "elev.tif",
            "fbfm13": "fbfm13.tif",
            "canopy_cover_pct": "canopy_cover.tif",
            "canopy_height_m": "canopy_height.tif",
            "canopy_base_height_m": "canopy_base_height.tif",
            "canopy_bulk_density": "canopy_bulk_density.tif",
            "nlcd_class": "nlcd.tif",
        }[name]
        path = static_dir / src_name if static_dir else Path("__missing__")
        arr = _reproject(path, transform, crs, shape, DEFAULTS[src_name], categorical=src_name not in CONTINUOUS)
        used[name] = {"source": str(path) if path.exists() else "default", "default": DEFAULTS[src_name]}
        bands.append(arr)
    dem_idx = STATIC_BAND_NAMES.index("elev_m")
    slope, aspect = geo.slope_aspect_from_dem(bands[dem_idx], resolution_m)
    bands[STATIC_BAND_NAMES.index("slope_deg")] = slope
    bands[STATIC_BAND_NAMES.index("aspect_deg")] = aspect
    used["slope_deg"] = {"source": "derived_from_dem"}
    used["aspect_deg"] = {"source": "derived_from_dem_grass_convention"}

    out = fire_dir / "static.tif"
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        width=shape[1],
        height=shape[0],
        count=len(STATIC_BAND_NAMES),
        dtype="float32",
        crs=crs,
        transform=transform,
        compress="deflate",
        nodata=-9999.0,
    ) as dst:
        for i, arr in enumerate(bands, start=1):
            dst.write(np.where(np.isfinite(arr), arr, -9999.0).astype(np.float32), i)
            dst.set_band_description(i, STATIC_BAND_NAMES[i - 1])
    return used


def _write_burn(fire_dir: Path, gdf, geoms, transform, shape, crs: str) -> list[dict]:
    import rasterio
    from rasterio.features import rasterize
    from shapely.geometry import mapping

    used = []
    burn_dir = fire_dir / "burn"
    burn_dir.mkdir(parents=True, exist_ok=True)
    for row, geom in zip(gdf.itertuples(), geoms):
        stamp = row.utc.strftime("%Y%m%dT%H%M")
        arr = rasterize(
            [(mapping(geom), 1)],
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
        path = burn_dir / f"{stamp}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=shape[1], height=shape[0],
            count=1, dtype="uint8", crs=crs, transform=transform,
            compress="deflate", nodata=0,
        ) as dst:
            dst.write(arr, 1)
        used.append({"utc": row.utc.isoformat(), "path": str(path), "acres": getattr(row, "acres", None)})
    return used


def _weather_for(incident: str, weather_dir: Path | None) -> pd.DataFrame:
    if weather_dir is None:
        return pd.DataFrame()
    path = weather_dir / f"hrrr_{incident}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "utc" in df.columns:
        df["utc"] = pd.to_datetime(df["utc"], utc=True, errors="coerce")
        df = df.dropna(subset=["utc"]).sort_values("utc")
    return df


def _snapshots(perims: pd.DataFrame, incident: str, weather_dir: Path | None) -> pd.DataFrame:
    rows = []
    for row in perims.itertuples():
        rows.append(
            {
                "utc": row.utc,
                "acres": getattr(row, "acres", np.nan),
            }
        )
    df = pd.DataFrame(rows).sort_values("utc").reset_index(drop=True)
    weather = _weather_for(incident, weather_dir)
    if not weather.empty:
        cols = [c for c in ("wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct", "gust_ms", "prate_mm_h", "hpbl_m", "dswrf_wm2",
                            "fc_wind_speed_ms", "fc_wind_from_deg", "fc_wind_max_ms", "fc_wind_steadiness") if c in weather.columns]
        df = pd.merge_asof(df.sort_values("utc"), weather[["utc", *cols]].sort_values("utc"), on="utc", direction="nearest", tolerance=pd.Timedelta("90min"))
    gm_path = weather_dir / f"gridmet_{incident}.csv" if weather_dir else None
    if gm_path is not None and gm_path.exists():
        gm = pd.read_csv(gm_path)
        gm["date"] = pd.to_datetime(gm["date"], utc=True, errors="coerce").dt.normalize()
        df = opendata.merge_gridmet(df, gm.dropna(subset=["date"]))
    for col in ("wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct", "erc", "bi", "fm100_gm_pct", "fm1000_pct", "vpd_kpa",
                "fc_wind_speed_ms", "fc_wind_from_deg", "fc_wind_max_ms", "fc_wind_steadiness"):
        if col not in df.columns:
            df[col] = np.nan
    df["temp_c"] = df["temp_c"].fillna(25.0)
    df["rh_pct"] = df["rh_pct"].fillna(30.0).clip(1, 100)
    df["wind_speed_ms"] = df["wind_speed_ms"].fillna(4.0).clip(lower=0)
    df["wind_from_deg"] = df["wind_from_deg"].fillna(270.0) % 360
    moist = fuel_moisture.dead_fuel_moistures(df, time_col="utc", rh_col="rh_pct", temp_col="temp_c")
    df["fm1_pct"] = moist["fm1_pct"]
    df["fm10_pct"] = moist["fm10_pct"]
    # Prefer the NFDRS-standard GridMET 100-h moisture when available; the
    # Simard/exponential-lag estimate from HRRR RH/T is the fallback.
    df["fm100_simard_pct"] = moist["fm100_pct"]
    df["fm100_pct"] = df["fm100_gm_pct"].where(df["fm100_gm_pct"].notna(), moist["fm100_pct"])
    # Interval wind: HRRR forecast from the run initialized at t; fall back to analysis at t.
    df["fc_wind_speed_ms"] = df["fc_wind_speed_ms"].fillna(df["wind_speed_ms"])
    df["fc_wind_from_deg"] = df["fc_wind_from_deg"].fillna(df["wind_from_deg"])
    df["fc_wind_max_ms"] = df["fc_wind_max_ms"].fillna(df["fc_wind_speed_ms"])
    df["fc_wind_steadiness"] = df["fc_wind_steadiness"].fillna(1.0).clip(0, 1)
    doy = df["utc"].dt.dayofyear.to_numpy()
    df["fm_live_pct"] = fuel_moisture.live_moisture_pct(day_of_year=doy, herbaceous=True)
    return df


def build_case(gdf, incident: str, cfg, out_root: Path, static_dir: Path | None, weather_dir: Path | None, resolution_m: float) -> dict:
    sub = gdf[gdf["incident_c"].astype(str) == str(incident)].reset_index(drop=True)
    if len(sub) < 2:
        raise ValueError(f"{incident}: need at least 2 perimeters")
    transform, width, height, geoms = _target_grid(sub, cfg, resolution_m)
    fire_dir = out_root / str(incident)
    fire_dir.mkdir(parents=True, exist_ok=True)
    shape = (height, width)
    bands = _write_static(
        fire_dir,
        transform,
        str(cfg.project.crs_working),
        shape,
        static_dir,
        resolution_m,
        incident=str(incident),
    )
    burn = _write_burn(fire_dir, sub, geoms, transform, shape, str(cfg.project.crs_working))
    snaps = _snapshots(sub, str(incident), weather_dir)
    snaps.to_csv(fire_dir / "snapshots.csv", index=False)
    from shapely.ops import unary_union

    centroid = unary_union(sub.geometry.tolist()).centroid
    meta = {
        "incident_c": str(incident),
        "lon": float(centroid.x),
        "lat": float(centroid.y),
        "region": int(sub["region"].iloc[0]) if "region" in sub.columns and pd.notna(sub["region"].iloc[0]) else None,
        "year_first": int(snaps["utc"].min().year),
        "year_last": int(snaps["utc"].max().year),
        "crs": str(cfg.project.crs_working),
        "resolution_m": float(resolution_m),
        "width": int(width),
        "height": int(height),
        "transform": list(transform)[:6],
        "static_sources": bands,
        "burn_masks": burn,
        "weather_source": "hrrr" if weather_dir and (weather_dir / f"hrrr_{incident}.csv").exists() else "defaults",
        "gridmet_source": "gridmet" if weather_dir and (weather_dir / f"gridmet_{incident}.csv").exists() else "missing",
        "snapshot_count": int(len(snaps)),
        "weather_default_rows": int(snaps["wind_speed_ms"].isna().sum()) if "wind_speed_ms" in snaps else None,
        "caveats": [
            "First/last perimeter are not ignition/final fire size.",
            "Static layers may be reference-year LANDFIRE and are not fire-year observations.",
            "Weather defaults are used where HRRR is missing and are flagged here.",
        ],
    }
    (fire_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"incident_c": str(incident), "fire_dir": str(fire_dir), "snapshots": len(snaps), "grid": [width, height]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--perimeters", required=True)
    parser.add_argument("--static-dir", default=None)
    parser.add_argument("--weather-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resolution", type=float, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--min-snapshots", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    perim_path = Path(args.perimeters)
    if not perim_path.exists():
        print(f"Missing {perim_path}")
        return 1
    gdf = _read_perimeters(perim_path, cfg)
    incidents = sorted(gdf["incident_c"].astype(str).unique())
    # Same deterministic sharding as 02b_fetch_open_data.py.
    incidents = [inc for k, inc in enumerate(incidents) if k % args.num_shards == args.shard]
    counts = gdf.groupby(gdf["incident_c"].astype(str)).size()
    incidents = [inc for inc in incidents if int(counts.get(inc, 0)) >= int(args.min_snapshots)]
    if args.limit:
        incidents = incidents[: int(args.limit)]
    resolution = float(args.resolution or cfg.grass.resolution_m)
    out_root = Path(args.out) if args.out else cfg.path_for("processed") / "fires"
    static_dir = Path(args.static_dir) if args.static_dir else None
    weather_dir = Path(args.weather_dir) if args.weather_dir else None
    print(f"Building {len(incidents)} fire case(s) at {resolution:g} m in {out_root}")
    results = []
    for incident in incidents:
        try:
            result = build_case(gdf, incident, cfg, out_root, static_dir, weather_dir, resolution)
            results.append(result)
            print(f"  {incident}: {result['snapshots']} snapshots, grid {result['grid']}")
        except Exception as exc:
            print(f"  {incident}: FAILED — {exc.__class__.__name__}: {exc}")
    manifest_path = cfg.path_for("outputs") / "manifests" / "fires.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(manifest_path, index=False)
    print(f"Wrote {manifest_path}")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
