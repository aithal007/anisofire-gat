"""Geometry, H3, bearing, wind, and aspect helpers.

All angles are degrees unless stated otherwise. Compass azimuths are clockwise
from north. GRASS aspect is counter-clockwise from east (downslope).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import h3
import numpy as np
from pyproj import Geod, Transformer
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

EARTH_RADIUS_M = 6_371_008.8
WGS84 = "EPSG:4326"

# H3 res-9 values from the official resolution table:
# https://h3geo.org/docs/core-library/restable/
# NOTE: h3-py's average_hexagon_edge_length() returns the apothem (~174.376 m),
# not the boundary side length (~200.786 m). We use the table value and derive
# center-to-center spacing as sqrt(3) * side.
H3_RES9_EDGE_M = 200.786
H3_RES9_AREA_M2 = 105_332.5
H3_RES9_CENTER_SPACING_M = H3_RES9_EDGE_M * math.sqrt(3.0)  # 347.77 m

_GEOD = Geod(ellps="WGS84")


def wrap_360(angle: float | np.ndarray) -> float | np.ndarray:
    return np.mod(angle, 360.0)


def wrap_180(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap to [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def angular_diff_deg(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    """Signed shortest difference ``a - b`` in degrees, in [-180, 180)."""
    return wrap_180(np.asarray(a) - np.asarray(b))


def circular_mean_deg(
    angles: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Weighted circular mean of angles in degrees. Returns NaN for empty input."""
    a = np.asarray(angles, dtype=float)
    if a.size == 0:
        return float("nan")
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != a.shape:
        raise ValueError("weights must have the same shape as angles")
    s = np.sum(w * np.sin(np.deg2rad(a)))
    c = np.sum(w * np.cos(np.deg2rad(a)))
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return float("nan")
    return float(np.rad2deg(np.arctan2(s, c)) % 360.0)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def haversine_m_vec(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized haversine distance in metres."""
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, clockwise from north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return float(math.degrees(math.atan2(y, x)) % 360.0)


def destination_point(
    lat: float, lon: float, bearing_deg: float, distance_m: float
) -> tuple[float, float]:
    """Point at ``distance_m`` along ``bearing_deg`` from ``(lat, lon)``."""
    lon2, lat2, _ = _GEOD.fwd(lon, lat, bearing_deg, distance_m)
    return float(lat2), float(lon2)


def uv_from_speed_dir(speed: float | np.ndarray, direction_from_deg: float | np.ndarray):
    """Meteorological wind (from-direction) to eastward/northward components.

    Returns ``(u, v)`` where u is eastward and v is northward.
    """
    r = np.deg2rad(direction_from_deg)
    return -np.asarray(speed) * np.sin(r), -np.asarray(speed) * np.cos(r)


def speed_dir_from_uv(u: float | np.ndarray, v: float | np.ndarray):
    """Wind components to speed, from-direction, and toward-direction (degrees)."""
    speed = np.hypot(u, v)
    direction_from = np.rad2deg(np.arctan2(-np.asarray(u), -np.asarray(v))) % 360.0
    direction_to = np.rad2deg(np.arctan2(np.asarray(u), np.asarray(v))) % 360.0
    return speed, direction_from, direction_to


def wind_toward_from_from(direction_from_deg: float | np.ndarray):
    """Convert meteorological from-direction to the toward vector used by r.ros."""
    return (np.asarray(direction_from_deg) + 180.0) % 360.0


def compass_from_grass_aspect(aspect_ccw_from_east: float | np.ndarray):
    """Convert GRASS downslope aspect (CCW from east) to compass azimuth (CW from N)."""
    return (90.0 - np.asarray(aspect_ccw_from_east)) % 360.0


def upslope_azimuth_from_grass_aspect(aspect_ccw_from_east: float | np.ndarray):
    """Upslope azimuth (CW from north) from GRASS downslope aspect (CCW from east).

    Derivation: upslope_ccw = aspect + 180; compass = (90 - upslope_ccw) mod 360
    = (270 - aspect) mod 360. This matches r.ros's (630 - aspect) % 360.
    """
    return (270.0 - np.asarray(aspect_ccw_from_east)) % 360.0


def h3_res_metrics(resolution: int = 9) -> dict[str, float]:
    """Return average H3 cell geometry.

    ``edge_length_m`` is the boundary side length from the official table.
    ``center_spacing_m`` is sqrt(3) * side (center-to-center distance).
    ``apothem_m`` is what h3-py currently returns from
    ``average_hexagon_edge_length``; included to avoid silent confusion.
    """
    area = float(h3.average_hexagon_area(resolution, unit="m^2"))
    if resolution == 9:
        edge = H3_RES9_EDGE_M
        spacing = H3_RES9_CENTER_SPACING_M
    else:
        # Regular-hexagon side from area: A = (3*sqrt(3)/2) * s^2
        edge = math.sqrt(2.0 * area / (3.0 * math.sqrt(3.0)))
        spacing = edge * math.sqrt(3.0)
    apothem = float(h3.average_hexagon_edge_length(resolution, unit="m"))
    return {
        "resolution": float(resolution),
        "area_m2": area,
        "area_ha": area / 10_000.0,
        "edge_length_m": edge,
        "center_spacing_m": spacing,
        "apothem_m": apothem,
    }


def cell_center(cell: str) -> tuple[float, float]:
    """Return ``(lat, lon)`` of an H3 cell center."""
    lat, lon = h3.cell_to_latlng(cell)
    return float(lat), float(lon)


def cell_centers(cells: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lon, lat)`` arrays for H3 cell centers."""
    if not cells:
        return np.array([], dtype=float), np.array([], dtype=float)
    latlon = np.asarray([h3.cell_to_latlng(c) for c in cells], dtype=float)
    return latlon[:, 1], latlon[:, 0]


def hexagon_polygon(cell: str) -> Polygon:
    """Return the H3 cell boundary as a shapely Polygon in EPSG:4326."""
    boundary = h3.cell_to_boundary(cell)
    # h3 returns (lat, lon) pairs; shapely wants (x, y) = (lon, lat).
    coords = [(float(lon), float(lat)) for lat, lon in boundary]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    poly = Polygon(coords)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def cells_to_multipolygon(cells: Iterable[str]) -> MultiPolygon:
    """Union H3 cells into a MultiPolygon in EPSG:4326."""
    polys = [hexagon_polygon(c) for c in cells]
    if not polys:
        return MultiPolygon()
    geom = unary_union(polys)
    if geom.geom_type == "Polygon":
        return MultiPolygon([geom])
    return geom


def cells_for_geometry(
    geom,
    resolution: int = 9,
    *,
    buffer_deg: float = 0.0,
    latlng: bool = False,
) -> list[str]:
    """Cells covering a shapely geometry (EPSG:4326).

    H3's polyfill can fail on invalid or continental geometries; we repair and
    fall back to a small buffer.
    """
    if buffer_deg:
        geom = geom.buffer(buffer_deg)
    if not geom.is_valid:
        geom = geom.buffer(0)
    try:
        return list(h3.geo_to_cells(geom, resolution))
    except Exception:
        # Last-resort: buffer by ~1 m and retry; if it still fails, raise with context.
        try:
            return list(h3.geo_to_cells(geom.buffer(0.00001), resolution))
        except Exception as exc:  # pragma: no cover - depends on h3 internals
            raise ValueError(f"Could not polyfill geometry of type {geom.geom_type}") from exc


def local_aeqd(lon: float, lat: float) -> Transformer:
    """Local azimuthal equidistant projection centred on ``(lon, lat)``."""
    proj = (
        f"+proj=aeqd +lat_0={lat:.8f} +lon_0={lon:.8f} "
        "+datum=WGS84 +units=m +no_defs"
    )
    return Transformer.from_crs(WGS84, proj, always_xy=True)


def project_lonlat(
    lon: np.ndarray,
    lat: np.ndarray,
    crs: str = "EPSG:5070",
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 lon/lat arrays to a metric CRS."""
    tr = Transformer.from_crs(WGS84, crs, always_xy=True)
    x, y = tr.transform(lon, lat)
    return np.asarray(x), np.asarray(y)


def distance_to_front_m(
    cell_lon: np.ndarray,
    cell_lat: np.ndarray,
    front_lon: np.ndarray,
    front_lat: np.ndarray,
    *,
    crs: str = "EPSG:5070",
) -> np.ndarray:
    """Distance from each cell center to the nearest front cell center, in metres."""
    if len(front_lon) == 0:
        return np.full(len(cell_lon), np.nan, dtype=float)
    x, y = project_lonlat(cell_lon, cell_lat, crs=crs)
    fx, fy = project_lonlat(front_lon, front_lat, crs=crs)
    tree = cKDTree(np.column_stack([fx, fy]))
    dist, _ = tree.query(np.column_stack([x, y]), k=1)
    return np.asarray(dist, dtype=float)


def ellipse_ros(
    base_ros: float | np.ndarray,
    max_ros: float | np.ndarray,
    heading_deg: float | np.ndarray,
    bearing_deg: float | np.ndarray,
) -> np.ndarray:
    """Directional ROS from an ellipse with the given forward/base rates.

    ``R(Δθ) = a (1 - e²) / (1 - e cos Δθ)``
    with ``a = (max + base)/2``, ``e = (max - base)/(max + base)``.
    At Δθ=0 this returns ``max_ros``; at Δθ=180 it returns ``base_ros``.
    """
    base = np.asarray(base_ros, dtype=float)
    mx = np.asarray(max_ros, dtype=float)
    a = 0.5 * (mx + base)
    e = np.divide(mx - base, mx + base, out=np.zeros_like(a), where=(mx + base) > 0)
    delta = np.deg2rad(np.asarray(bearing_deg) - np.asarray(heading_deg))
    return a * (1.0 - e**2) / (1.0 - e * np.cos(delta))


def slope_aspect_from_dem(
    dem: np.ndarray,
    resolution_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slope (degrees) and GRASS aspect (CCW from east, downslope) from a DEM.

    The DEM is assumed to be north-up in a metric CRS. Row 0 is north, so the
    northward gradient is the negative row gradient. Aspect follows the GRASS
    convention used by ``r.slope.aspect`` and ``r.ros``.
    """
    arr = np.asarray(dem, dtype=np.float64)
    dz_dy = -np.gradient(arr, axis=0) / float(resolution_m)
    dz_dx = np.gradient(arr, axis=1) / float(resolution_m)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    compass = np.degrees(np.arctan2(-dz_dx, -dz_dy)) % 360.0
    aspect = (90.0 - compass) % 360.0
    aspect = np.where(slope < 0.5, 0.0, aspect)
    return slope.astype(np.float32), aspect.astype(np.float32)


def boundary_points(geom, n: int = 64) -> np.ndarray:
    """Sample boundary points from a shapely polygon/multipolygon as (lon, lat)."""
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    pts: list[tuple[float, float]] = []
    for part in parts:
        if part.is_empty:
            continue
        boundary = part.boundary
        if boundary.geom_type == "LineString":
            length = boundary.length
            if length == 0:
                continue
            for i in range(n):
                p = boundary.interpolate(i / max(1, n - 1), normalized=True)
                pts.append((p.x, p.y))
        elif boundary.geom_type == "MultiLineString":
            lines = list(boundary.geoms)
            per = max(1, n // max(1, len(lines)))
            for line in lines:
                for i in range(per):
                    p = line.interpolate(i / max(1, per - 1), normalized=True)
                    pts.append((p.x, p.y))
    return np.asarray(pts, dtype=float)
