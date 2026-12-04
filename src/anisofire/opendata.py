"""Credential-free open-data acquisition (FOSS alternative to Earth Engine).

Every source here is anonymous HTTP(S); no account, key, or OAuth flow:

* **LANDFIRE** fuels/canopy/topography — USGS LANDFIRE ArcGIS ImageServer
  ``exportImage`` (``lfps.usgs.gov``), already in EPSG:5070 at 30 m.
* **Sentinel-2 L2A** — Element 84 Earth Search STAC + public COGs on AWS.
* **GridMET** daily fire-danger — University of Idaho THREDDS NCSS point CSV.
* **NOAA HRRR** hourly analysis + 18/48 h forecasts — ``hrrrzarr`` on AWS,
  read chunk-by-chunk over HTTPS (one 150×150 chunk per variable).

Fuel vintage is chosen **strictly before** the fire year, so the fuel map can
never contain the burn scar of the fire being predicted (temporal leakage):

=========  ==================
Fire year  LANDFIRE vintage
=========  ==================
2020–2022  LF2016 (LF 2.0.0)
2023       LF2022 (LF 2.3.0)
2024       LF2023 (LF 2.4.0)
=========  ==================

LF2020 is not published on the ImageServer, so 2021–2022 fires fall back to
LF2016; this is recorded in each fire's ``meta.json``.
"""

from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

LANDFIRE_BASE = "https://lfps.usgs.gov/arcgis/rest/services"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
GRIDMET_NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/MET"
HRRR_HTTP = "https://hrrrzarr.s3.amazonaws.com"

# LANDFIRE layers: (canonical band, service suffix, categorical, scale to physical units)
# LANDFIRE stores CH and CBH as metres x 10, CBD as kg m-3 x 100, CC as percent.
LANDFIRE_LAYERS = [
    ("fbfm13", "FBFM13", True, 1.0),
    ("canopy_cover_pct", "CC", False, 1.0),
    ("canopy_height_m", "CH", False, 0.1),
    ("canopy_bulk_density", "CBD", False, 0.01),
    ("canopy_base_height_m", "CBH", False, 0.1),
]
LANDFIRE_ELEV_SERVICE = "Landfire_Topo/LF2020_Elev_CONUS"

# Same order as 05_build_cases.GEE_STATIC_ORDER so the case builder can read it.
STATIC_STACK_ORDER = [
    "elev_m",
    "fbfm13",
    "canopy_cover_pct",
    "canopy_height_m",
    "canopy_bulk_density",
    "canopy_base_height_m",
    "nlcd_class",
]

# FBFM13 non-burnable codes -> NLCD-like proxy classes. NLCD itself is not
# fetched: LANDFIRE already encodes the non-burnable land covers we need.
FBFM_TO_NLCD_PROXY = {91: 21, 92: 12, 93: 82, 98: 11, 99: 31}

# Sentinel-2 SCL classes treated as invalid (no data, saturated, shadow, cloud, cirrus, snow).
SCL_INVALID = (0, 1, 3, 8, 9, 10, 11)

GRIDMET_VARS = {
    "erc": ("erc", "energy_release_component-g"),
    "bi": ("bi", "burning_index_g"),
    "fm100_gm_pct": ("fm100", "dead_fuel_moisture_100hr"),
    "fm1000_pct": ("fm1000", "dead_fuel_moisture_1000hr"),
    "vpd_kpa": ("vpd", "mean_vapor_pressure_deficit"),
}


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FireGrid:
    """A north-up EPSG:5070 grid shared by every layer of one fire."""

    minx: float
    maxy: float
    width: int
    height: int
    resolution_m: float

    @property
    def maxx(self) -> float:
        return self.minx + self.width * self.resolution_m

    @property
    def miny(self) -> float:
        return self.maxy - self.height * self.resolution_m

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.minx, self.maxy, self.resolution_m, self.resolution_m)

    def bbox_wgs84(self) -> tuple[float, float, float, float]:
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
        xs = [self.minx, self.maxx, self.minx, self.maxx]
        ys = [self.miny, self.miny, self.maxy, self.maxy]
        lon, lat = tr.transform(xs, ys)
        return float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat))


def fire_grid(geoms_5070: Iterable, buffer_m: float, resolution_m: float) -> FireGrid:
    """Grid identical to ``05_build_cases._target_grid`` (bbox + buffer, origin top-left)."""
    geoms = list(geoms_5070)
    minx = min(g.bounds[0] for g in geoms) - buffer_m
    miny = min(g.bounds[1] for g in geoms) - buffer_m
    maxx = max(g.bounds[2] for g in geoms) + buffer_m
    maxy = max(g.bounds[3] for g in geoms) + buffer_m
    width = int(np.ceil((maxx - minx) / resolution_m))
    height = int(np.ceil((maxy - miny) / resolution_m))
    return FireGrid(float(minx), float(maxy), width, height, float(resolution_m))


def landfire_vintage(fire_year: int) -> str:
    """Most recent LANDFIRE vintage strictly before ``fire_year``."""
    y = int(fire_year)
    if y >= 2024:
        return "LF2023"
    if y == 2023:
        return "LF2022"
    return "LF2016"


def fbfm_to_nlcd_proxy(fbfm: np.ndarray) -> np.ndarray:
    out = np.zeros(fbfm.shape, dtype=np.float32)
    code = np.rint(fbfm).astype(int)
    for k, v in FBFM_TO_NLCD_PROXY.items():
        out[code == k] = v
    # Burnable fuel models get a generic vegetated class (not water/developed).
    out[(code >= 1) & (code <= 13)] = 41
    return out


def _session():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "anisofire-gat/0.2 (open-data research pipeline)"
    return s


def _get(url: str, *, params=None, timeout: float = 120.0, retries: int = 4, stream=False):
    import requests

    last = None
    for attempt in range(retries):
        try:
            r = _session().get(url, params=params, timeout=timeout, stream=stream)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:200]}")
            if r.status_code in (400, 403, 404):
                break
        except requests.RequestException as exc:  # pragma: no cover - network
            last = exc
        time.sleep(1.5 * (attempt + 1))
    raise last  # type: ignore[misc]


# ---------------------------------------------------------------------------
# LANDFIRE
# ---------------------------------------------------------------------------


def landfire_export(
    service: str,
    grid: FireGrid,
    *,
    categorical: bool,
    max_tile: int = 3000,
) -> np.ndarray:
    """Export one LANDFIRE ImageServer layer onto ``grid`` (float32, NaN nodata).

    Large grids are requested in tiles so each request stays small and fast.
    """
    import rasterio

    out = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    interp = "RSP_NearestNeighbor" if categorical else "RSP_BilinearInterpolation"
    url = f"{LANDFIRE_BASE}/{service}/ImageServer/exportImage"
    res = grid.resolution_m
    for r0 in range(0, grid.height, max_tile):
        for c0 in range(0, grid.width, max_tile):
            h = min(max_tile, grid.height - r0)
            w = min(max_tile, grid.width - c0)
            xmin = grid.minx + c0 * res
            ymax = grid.maxy - r0 * res
            bbox = f"{xmin},{ymax - h * res},{xmin + w * res},{ymax}"
            params = {
                "bbox": bbox,
                "bboxSR": 5070,
                "imageSR": 5070,
                "size": f"{w},{h}",
                "format": "tiff",
                "pixelType": "F32",
                "noData": -9999,
                "interpolation": interp,
                "f": "image",
            }
            r = _get(url, params=params, timeout=300)
            with rasterio.MemoryFile(r.content) as mem, mem.open() as src:
                arr = src.read(1, out_shape=(h, w)).astype(np.float32)
                nod = src.nodata
            if nod is not None:
                arr[arr == nod] = np.nan
            arr[arr <= -9000] = np.nan
            out[r0 : r0 + h, c0 : c0 + w] = arr
    return out


def fetch_landfire_stack(grid: FireGrid, fire_year: int) -> tuple[np.ndarray, dict]:
    """Return a [7, H, W] stack in ``STATIC_STACK_ORDER`` plus provenance."""
    vintage = landfire_vintage(fire_year)
    layers: dict[str, np.ndarray] = {}
    prov: dict[str, dict] = {}
    elev = landfire_export(LANDFIRE_ELEV_SERVICE, grid, categorical=False)
    layers["elev_m"] = elev
    prov["elev_m"] = {"source": f"LANDFIRE {LANDFIRE_ELEV_SERVICE}", "units": "m"}
    for name, suffix, categorical, scale in LANDFIRE_LAYERS:
        service = f"Landfire_{vintage}/{vintage}_{suffix}_CONUS"
        arr = landfire_export(service, grid, categorical=categorical)
        if not categorical:
            arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0) * scale, np.nan)
        layers[name] = arr.astype(np.float32)
        prov[name] = {"source": f"LANDFIRE {service}", "scale": scale, "vintage": vintage}
    layers["nlcd_class"] = fbfm_to_nlcd_proxy(np.nan_to_num(layers["fbfm13"], nan=0.0))
    prov["nlcd_class"] = {"source": "proxy from LANDFIRE FBFM13 non-burnable codes"}
    stack = np.stack([layers[n] for n in STATIC_STACK_ORDER]).astype(np.float32)
    return stack, {"vintage": vintage, "layers": prov}


def write_stack(path: Path, stack: np.ndarray, grid: FireGrid, names: Sequence[str]) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=stack.shape[0],
        dtype="float32",
        crs="EPSG:5070",
        transform=grid.transform,
        compress="deflate",
        predictor=3,
        tiled=True,
        nodata=np.nan,
    ) as dst:
        for i in range(stack.shape[0]):
            dst.write(stack[i].astype(np.float32), i + 1)
            dst.set_band_description(i + 1, names[i])


# ---------------------------------------------------------------------------
# Sentinel-2 pre-fire NDVI / NBR (Lecture 2: optical remote sensing indices)
# ---------------------------------------------------------------------------


def s2_search(bbox_wgs84, start: datetime, end: datetime, *, max_cloud: float = 30.0, limit: int = 50) -> list[dict]:
    import requests

    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox_wgs84),
        "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
        "limit": int(limit),
        "query": {"eo:cloud_cover": {"lt": float(max_cloud)}},
    }
    for attempt in range(4):
        try:
            r = requests.post(EARTH_SEARCH, json=body, timeout=90)
            if r.ok:
                return list(r.json().get("features", []))
        except requests.RequestException:  # pragma: no cover - network
            pass
        time.sleep(2 * (attempt + 1))
    return []


def _warp_asset(href: str, grid: FireGrid, *, categorical: bool) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    dst = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        AWS_NO_SIGN_REQUEST="YES",
        GDAL_HTTP_MAX_RETRY="4",
        GDAL_HTTP_RETRY_DELAY="2",
        VSI_CACHE="TRUE",
    ):
        with rasterio.open(href) as src:
            from rasterio.warp import transform_bounds
            from rasterio.windows import from_bounds

            # Read only the window covering the grid, decimated to ~half the
            # target resolution so GDAL serves it from COG overviews instead
            # of pulling full 10 m tiles over HTTP.
            left, bottom, right, top = transform_bounds(
                "EPSG:5070", src.crs, grid.minx, grid.miny, grid.maxx, grid.maxy, densify_pts=21
            )
            win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            if win.width < 1 or win.height < 1:
                return dst
            factor = max(1, int(grid.resolution_m / 2 // abs(src.transform.a)))
            out_h = max(1, int(win.height // factor))
            out_w = max(1, int(win.width // factor))
            data = src.read(
                1,
                window=win,
                out_shape=(out_h, out_w),
                resampling=Resampling.nearest if categorical else Resampling.average,
            ).astype(np.float32)
            wt = src.window_transform(win) * rasterio.Affine.scale(win.width / out_w, win.height / out_h)
            reproject(
                source=data,
                destination=dst,
                src_transform=wt,
                src_crs=src.crs,
                src_nodata=0,
                dst_transform=grid.transform,
                dst_crs="EPSG:5070",
                dst_nodata=np.nan,
                resampling=Resampling.nearest if categorical else Resampling.average,
            )
    return dst


def s2_prefire_indices(
    grid: FireGrid,
    first_utc: datetime,
    *,
    days: int = 60,
    max_items: int = 6,
) -> tuple[np.ndarray, dict]:
    """Median pre-fire NDVI and NBR on ``grid``: returns ([2, H, W], provenance).

    NDVI = (NIR − Red)/(NIR + Red) (B08, B04); NBR = (NIR − SWIR2)/(NIR + SWIR2)
    (B08, B12). Pixels flagged by the L2A scene classification (cloud, shadow,
    cirrus, snow, saturated) are masked before the per-pixel median.
    """
    end = first_utc - timedelta(days=1)
    start = end - timedelta(days=int(days))
    items = s2_search(grid.bbox_wgs84(), start, end)
    items = sorted(items, key=lambda f: f["properties"].get("eo:cloud_cover", 100.0))[: int(max_items)]
    ndvi_stack, nbr_stack, used = [], [], []
    for item in items:
        a = item["assets"]
        try:
            red = _warp_asset(a["red"]["href"], grid, categorical=False)
            nir = _warp_asset(a["nir"]["href"], grid, categorical=False)
            sw2 = _warp_asset(a["swir22"]["href"], grid, categorical=False)
            scl = _warp_asset(a["scl"]["href"], grid, categorical=True)
        except Exception:  # pragma: no cover - network
            continue
        bad = ~np.isfinite(scl) | np.isin(np.nan_to_num(scl, nan=0).astype(int), SCL_INVALID)
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (nir - red) / (nir + red)
            nbr = (nir - sw2) / (nir + sw2)
        ndvi[bad | ~np.isfinite(ndvi)] = np.nan
        nbr[bad | ~np.isfinite(nbr)] = np.nan
        if np.isfinite(ndvi).mean() < 0.01:
            continue
        ndvi_stack.append(np.clip(ndvi, -1, 1))
        nbr_stack.append(np.clip(nbr, -1, 1))
        used.append(item["id"])
    if not used:
        nan = np.full((2, grid.height, grid.width), np.nan, dtype=np.float32)
        return nan, {"items": [], "window": [start.isoformat(), end.isoformat()]}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ndvi_med = np.nanmedian(np.stack(ndvi_stack), axis=0)
        nbr_med = np.nanmedian(np.stack(nbr_stack), axis=0)
    out = np.stack([ndvi_med, nbr_med]).astype(np.float32)
    return out, {
        "items": used,
        "window": [start.isoformat(), end.isoformat()],
        "valid_fraction": float(np.isfinite(ndvi_med).mean()),
    }


# ---------------------------------------------------------------------------
# GridMET daily fire danger (point series at the incident centroid)
# ---------------------------------------------------------------------------


# THREDDS NCSS returns GridMET's packed integers without applying scale_factor
# (e.g. FM100 111 -> 11.1 %, VPD 114 -> 1.14 kPa). Values were checked against
# the variables' NetCDF scale_factor attributes.
GRIDMET_SCALE = {"erc": 1.0, "bi": 1.0, "fm100_gm_pct": 0.1, "fm1000_pct": 0.1, "vpd_kpa": 0.01}


def gridmet_point_series(lon: float, lat: float, start: datetime, end: datetime) -> pd.DataFrame:
    """Daily ERC, BI, 100-h/1000-h dead fuel moisture, and VPD at a point."""
    frames = []
    for col, (short, var) in GRIDMET_VARS.items():
        parts = []
        for year in range(start.year, end.year + 1):
            t0 = max(start, datetime(year, 1, 1, tzinfo=timezone.utc))
            t1 = min(end, datetime(year, 12, 31, tzinfo=timezone.utc))
            url = f"{GRIDMET_NCSS}/{short}/{short}_{year}.nc"
            params = {
                "var": var,
                "latitude": f"{lat:.5f}",
                "longitude": f"{lon:.5f}",
                "time_start": f"{t0:%Y-%m-%dT00:00:00Z}",
                "time_end": f"{t1:%Y-%m-%dT00:00:00Z}",
                "accept": "csv",
            }
            try:
                r = _get(url, params=params, timeout=120)
            except Exception:  # pragma: no cover - network
                continue
            df = pd.read_csv(io.StringIO(r.text))
            if df.empty:
                continue
            df = df.rename(columns={df.columns[0]: "date", df.columns[-1]: col})
            parts.append(df[["date", col]])
        if parts:
            frames.append(pd.concat(parts, ignore_index=True))
    if not frames:
        return pd.DataFrame(columns=["date", *GRIDMET_VARS])
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="date", how="outer")
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.normalize()
    for col in GRIDMET_VARS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < -1e3, col] = np.nan
        out[col] = out[col] * GRIDMET_SCALE[col]
    return out.sort_values("date").reset_index(drop=True)


def merge_gridmet(snaps: pd.DataFrame, gm: pd.DataFrame) -> pd.DataFrame:
    """Attach GridMET values from the **previous** UTC day (leakage-safe).

    GridMET days are local-day aggregates; using day-1 guarantees the value
    was complete before the snapshot valid time.
    """
    out = snaps.copy()
    if gm is None or gm.empty:
        for col in GRIDMET_VARS:
            out[col] = np.nan
        return out
    key = pd.to_datetime(out["utc"], utc=True).dt.normalize() - pd.Timedelta(days=1)
    gm = gm.drop_duplicates(subset=["date"]).set_index("date")
    for col in GRIDMET_VARS:
        out[col] = key.map(gm[col]).to_numpy() if col in gm.columns else np.nan
    return out


# ---------------------------------------------------------------------------
# NOAA HRRR (hrrrzarr) — direct chunk reader
# ---------------------------------------------------------------------------

HRRR_PROJ = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+x_0=0 +y_0=0 +a=6371229 +b=6371229 +units=m +no_defs"
)
HRRR_SHAPE = (1059, 1799)
HRRR_CHUNK = 150
HRRR_VARS = {
    "u10": "10m_above_ground/UGRD",
    "v10": "10m_above_ground/VGRD",
    "gust": "surface/GUST",
    "tmp2m": "2m_above_ground/TMP",
    "rh2m": "2m_above_ground/RH",
    "prate": "surface/PRATE",
}


def rotate_grid_wind(u: np.ndarray | float, v: np.ndarray | float, lon: float):
    """Rotate HRRR grid-relative (u, v) to earth-relative.

    HRRR GRIB2 winds are relative to the Lambert conformal grid. With cone
    factor n = sin(38.5°) and central meridian −97.5°, the local rotation is
    α = n·(λ − λ0); u_e = cos α·u + sin α·v, v_e = −sin α·u + cos α·v
    (the NCEP/wgrib2 convention). In the western US |α| ≈ 10–17°.
    """
    alpha = math.sin(math.radians(38.5)) * math.radians(float(lon) + 97.5)
    ca, sa = math.cos(alpha), math.sin(alpha)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return ca * u + sa * v, -sa * u + ca * v


def hrrr_store(init: datetime, kind: str) -> str:
    return f"sfc/{init:%Y%m%d}/{init:%Y%m%d}_{init:%H}z_{kind}.zarr"


def _decode(raw: bytes, shape, dtype="<f2") -> np.ndarray:
    import numcodecs

    buf = numcodecs.Blosc().decode(raw)
    arr = np.frombuffer(buf, dtype=dtype).reshape(shape).astype(np.float32)
    arr[arr <= -9999] = np.nan
    return arr


@lru_cache(maxsize=4)
def hrrr_coords() -> tuple[np.ndarray, np.ndarray]:
    """HRRR projection x/y coordinates (read once from a reference store)."""
    base = f"{HRRR_HTTP}/sfc/20220801/20220801_00z_anl.zarr/10m_above_ground/UGRD"
    out = []
    for name in ("projection_x_coordinate", "projection_y_coordinate"):
        for prefix in (f"{base}/{name}", f"{base}/10m_above_ground/{name}"):
            try:
                meta = json.loads(_get(prefix + "/.zarray", retries=2).text)
                raw = _get(prefix + "/0", retries=2).content
                import numcodecs

                comp = meta.get("compressor")
                buf = numcodecs.get_codec(comp).decode(raw) if comp else raw
                arr = np.frombuffer(buf, dtype=meta["dtype"])[: meta["shape"][0]].astype(float)
                out.append(arr)
                break
            except Exception:
                continue
    if len(out) != 2:
        raise RuntimeError("Could not read HRRR projection coordinates")
    return out[0], out[1]


def hrrr_index(lon: float, lat: float) -> tuple[float, float]:
    """Fractional (row, col) of a lon/lat point in the HRRR array."""
    from pyproj import Transformer

    x, y = Transformer.from_crs("EPSG:4326", HRRR_PROJ, always_xy=True).transform(lon, lat)
    xs, ys = hrrr_coords()
    col = float(np.interp(x, xs, np.arange(xs.size)))
    if ys[0] <= ys[-1]:
        row = float(np.interp(y, ys, np.arange(ys.size)))
    else:
        row = float(np.interp(-y, -ys, np.arange(ys.size)))
    return row, col


class HRRRReader:
    """Thread-safe-enough chunk cache for point sampling of hrrrzarr."""

    def __init__(self, max_chunks: int = 4096):
        from collections import OrderedDict
        import threading

        self._cache: "OrderedDict[str, np.ndarray | None]" = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_chunks
        self._meta: dict[str, dict | None] = {}
        self.errors: dict[str, int] = {}
        self.first_error: str | None = None

    def _array_meta(self, array_url: str) -> dict | None:
        """Zarr v2 ``.zarray`` (dtype and chunk shape differ between stores:
        e.g. 2022 analysis chunks are float16, 2024 are float32; forecasts are
        chunked [18|48, 150, 150])."""
        with self._lock:
            if array_url in self._meta:
                return self._meta[array_url]
        try:
            meta = json.loads(_get(array_url + "/.zarray", retries=3, timeout=60).text)
        except Exception as exc:
            self._note(exc)
            meta = None
        with self._lock:
            self._meta[array_url] = meta
        return meta

    def _note(self, exc: Exception) -> None:
        key = exc.__class__.__name__
        with self._lock:
            self.errors[key] = self.errors.get(key, 0) + 1
            if self.first_error is None:
                self.first_error = f"{key}: {exc}"[:300]

    def _chunk(self, url: str, shape=None) -> np.ndarray | None:
        with self._lock:
            if url in self._cache:
                self._cache.move_to_end(url)
                return self._cache[url]
        array_url = url.rsplit("/", 1)[0]
        meta = self._array_meta(array_url)
        try:
            if meta is None:
                raise RuntimeError(f"no .zarray for {array_url}")
            arr = _decode(_get(url, retries=3, timeout=60).content, tuple(meta["chunks"]), meta["dtype"])
            fill = meta.get("fill_value")
            if fill is not None:
                arr[arr == float(fill)] = np.nan
        except Exception as exc:
            self._note(exc)
            arr = None
        with self._lock:
            self._cache[url] = arr
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return arr

    def _bilinear(self, store: str, var: str, row: float, col: float, *, lead: int | None) -> np.ndarray | float:
        """Bilinear sample; for forecasts returns all leads in the chunk."""
        r0, c0 = int(math.floor(row)), int(math.floor(col))
        fr, fc = row - r0, col - c0
        vals = {}
        for dr in (0, 1):
            for dc in (0, 1):
                r = min(max(r0 + dr, 0), HRRR_SHAPE[0] - 1)
                c = min(max(c0 + dc, 0), HRRR_SHAPE[1] - 1)
                cr, cc = r // HRRR_CHUNK, c // HRRR_CHUNK
                if lead is None:
                    url = f"{HRRR_HTTP}/{store}/{var}/{var}/{cr}.{cc}"
                    # Edge chunks are still stored full-size in Zarr v2.
                    arr = self._chunk(url)
                    v = np.nan if arr is None else arr[r - cr * HRRR_CHUNK, c - cc * HRRR_CHUNK]
                else:
                    url = f"{HRRR_HTTP}/{store}/{var}/{var}/0.{cr}.{cc}"
                    arr = self._chunk(url)
                    v = (
                        np.full(lead, np.nan, dtype=np.float32)
                        if arr is None
                        else arr[:lead, r - cr * HRRR_CHUNK, c - cc * HRRR_CHUNK]
                    )
                    if len(v) < lead:
                        v = np.concatenate([v, np.full(lead - len(v), np.nan, dtype=np.float32)])
                vals[(dr, dc)] = v
        return (
            vals[(0, 0)] * (1 - fr) * (1 - fc)
            + vals[(0, 1)] * (1 - fr) * fc
            + vals[(1, 0)] * fr * (1 - fc)
            + vals[(1, 1)] * fr * fc
        )

    def analysis(self, t: datetime, lon: float, lat: float) -> dict:
        """Analysis at floor-hour(t): never after the snapshot valid time."""
        init = t.replace(minute=0, second=0, microsecond=0)
        store = hrrr_store(init, "anl")
        row, col = hrrr_index(lon, lat)
        s = {k: float(self._bilinear(store, v, row, col, lead=None)) for k, v in HRRR_VARS.items()}
        ue, ve = rotate_grid_wind(s["u10"], s["v10"], lon)
        s["u10"], s["v10"] = float(ue), float(ve)
        speed = math.hypot(s["u10"], s["v10"])
        wfrom = (math.degrees(math.atan2(-s["u10"], -s["v10"])) + 360.0) % 360.0
        return {
            "wind_speed_ms": speed,
            "wind_from_deg": wfrom,
            "gust_ms": s["gust"],
            "temp_c": s["tmp2m"] - 273.15,
            "rh_pct": s["rh2m"],
            "prate_mm_h": s["prate"] * 3600.0,
        }

    def forecast_interval(self, t: datetime, dt_hours: float, lon: float, lat: float) -> dict:
        """Wind over (t, t+Δt] from the HRRR forecast **initialized at floor(t)**.

        Uses only information available at decision time ``t``. Returns the
        mean vector wind, mean/max speed, and the directional steadiness
        ``|mean vector| / mean speed`` (1 = steady, 0 = shifting/opposed).
        """
        init = t.replace(minute=0, second=0, microsecond=0)
        n_leads = 48 if init.hour % 6 == 0 else 18
        store = hrrr_store(init, "fcst")
        row, col = hrrr_index(lon, lat)
        u = np.asarray(self._bilinear(store, HRRR_VARS["u10"], row, col, lead=n_leads))
        v = np.asarray(self._bilinear(store, HRRR_VARS["v10"], row, col, lead=n_leads))
        u, v = rotate_grid_wind(u, v, lon)
        k = int(np.clip(math.ceil(max(dt_hours, 1.0)), 1, n_leads))
        u, v = u[:k], v[:k]
        ok = np.isfinite(u) & np.isfinite(v)
        if not ok.any():
            return {
                "fc_wind_speed_ms": np.nan,
                "fc_wind_from_deg": np.nan,
                "fc_wind_max_ms": np.nan,
                "fc_wind_steadiness": np.nan,
                "fc_leads_used": 0,
            }
        u, v = u[ok], v[ok]
        spd = np.hypot(u, v)
        mu, mv = float(u.mean()), float(v.mean())
        mean_vec = math.hypot(mu, mv)
        mean_spd = float(spd.mean())
        return {
            "fc_wind_speed_ms": mean_vec,
            "fc_wind_from_deg": (math.degrees(math.atan2(-mu, -mv)) + 360.0) % 360.0,
            "fc_wind_max_ms": float(spd.max()),
            "fc_wind_steadiness": float(mean_vec / mean_spd) if mean_spd > 1e-6 else 1.0,
            "fc_leads_used": int(ok.sum()),
        }
