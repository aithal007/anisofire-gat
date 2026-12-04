"""H3 active-domain construction and directed graph topology.

This module is deliberately torch-free. It returns numpy arrays and cell lists;
``dataset.py`` turns them into PyTorch Geometric ``Data`` objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import h3
import numpy as np

from . import geo


@dataclass(frozen=True)
class GraphSpec:
    resolution: int = 9
    buffer_rings: int = 9
    two_ring: bool = True
    max_nodes: int = 3000

    @property
    def center_spacing_m(self) -> float:
        return geo.h3_res_metrics(self.resolution)["center_spacing_m"]

    def rings_for_radius(self, radius_m: float) -> int:
        return max(1, int(math.ceil(radius_m / self.center_spacing_m)))


def cells_for_points(
    lons: Sequence[float],
    lats: Sequence[float],
    resolution: int = 9,
) -> list[str]:
    """Unique H3 cells containing the given points."""
    cells = {
        h3.latlng_to_cell(float(lat), float(lon), resolution)
        for lon, lat in zip(lons, lats)
    }
    return sorted(cells)


def active_domain(
    burn_cells: Iterable[str],
    spec: GraphSpec,
    *,
    max_nodes: int | None = None,
) -> list[str]:
    """Cells within ``buffer_rings`` of any burned cell, including burned cells.

    ``max_nodes`` deterministically truncates by H3 string after retaining all
    burned cells. For pathological fires, callers should pass a smaller buffer
    rather than relying on truncation.
    """
    burn = set(burn_cells)
    if not burn:
        return []
    ring = max(0, int(spec.buffer_rings))
    domain: set[str] = set(burn)
    for cell in burn:
        domain.update(h3.grid_disk(cell, ring))

    cells = sorted(domain)
    limit = spec.max_nodes if max_nodes is None else max_nodes
    if limit and len(cells) > limit:
        # Keep all burned cells (context) and fill the rest deterministically.
        burned_sorted = sorted(burn)
        remaining = [c for c in cells if c not in burn]
        keep = max(0, limit - len(burned_sorted))
        cells = sorted(burned_sorted + remaining[:keep])
    return cells


def cells_for_perimeter(
    geom,
    spec: GraphSpec,
    *,
    resolution: int | None = None,
) -> list[str]:
    """Cells covering a perimeter, then buffered active domain."""
    res = resolution if resolution is not None else spec.resolution
    burn = geo.cells_for_geometry(geom, res)
    return active_domain(burn, spec)


def cell_centers(cells: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return lon/lat arrays for cell centers."""
    latlon = np.asarray([h3.cell_to_latlng(c) for c in cells], dtype=float)
    return latlon[:, 1], latlon[:, 0]


def topology(
    cells: Sequence[str],
    *,
    two_ring: bool = True,
    resolution: int | None = None,
) -> dict[str, np.ndarray]:
    """Build directed ring-1 (and optional ring-2) edges.

    Returns a dict with ``edge_index`` (2, E), ``distance_m``, ``bearing_deg``,
    ``ring`` (1 or 2), and ``src``/``dst`` index arrays.
    """
    cells = list(cells)
    index = {c: i for i, c in enumerate(cells)}
    res = resolution
    srcs: list[int] = []
    dsts: list[int] = []
    rings: list[int] = []
    seen: set[tuple[int, int]] = set()

    for i, cell in enumerate(cells):
        if res is None:
            res = h3.get_resolution(cell)
        disks = [(1, h3.grid_disk(cell, 1))]
        if two_ring:
            disks.append((2, h3.grid_disk(cell, 2)))
        ring1 = set(disks[0][1])
        for ring, neighbors in disks:
            for nb in neighbors:
                if nb == cell or nb not in index:
                    continue
                if ring == 2 and nb in ring1:
                    continue
                j = index[nb]
                key = (i, j)
                if key in seen:
                    continue
                seen.add(key)
                srcs.append(i)
                dsts.append(j)
                rings.append(ring)

    src = np.asarray(srcs, dtype=np.int64)
    dst = np.asarray(dsts, dtype=np.int64)
    if len(src) == 0:
        return {
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "distance_m": np.zeros(0, dtype=float),
            "bearing_deg": np.zeros(0, dtype=float),
            "ring": np.zeros(0, dtype=np.int16),
            "src": src,
            "dst": dst,
        }

    lon, lat = cell_centers(cells)
    dist = geo.haversine_m_vec(lat[src], lon[src], lat[dst], lon[dst])
    bearing = np.asarray(
        [
            geo.initial_bearing_deg(lat[a], lon[a], lat[b], lon[b])
            for a, b in zip(src, dst)
        ],
        dtype=float,
    )
    order = np.lexsort((dst, src))
    return {
        "edge_index": np.vstack([src[order], dst[order]]).astype(np.int64),
        "distance_m": dist[order].astype(float),
        "bearing_deg": bearing[order].astype(float),
        "ring": np.asarray(rings, dtype=np.int16)[order],
        "src": src[order],
        "dst": dst[order],
    }


def edge_features(
    topo: dict[str, np.ndarray],
    *,
    wind_speed_ms: float | np.ndarray,
    wind_from_deg: float | np.ndarray,
    upslope_deg: np.ndarray,
    rel_elev_m: np.ndarray,
    slope_deg: np.ndarray,
    barrier: np.ndarray,
    ros_base_m_min: np.ndarray | None = None,
    ros_max_m_min: np.ndarray | None = None,
    ros_dir_deg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build edge feature matrix and raw physics features.

    Feature order follows ``configs/default.yaml`` -> ``features.edge``:
      0 dist_km, 1 bearing_sin, 2 bearing_cos, 3 wind_align, 4 crosswind,
      5 upslope_align, 6 rel_elev_m, 7 slope_diff_deg, 8 barrier, 9 ring2,
      10 ros_ratio.

    Returns ``(edge_attr, edge_phys)`` where ``edge_phys`` has the five raw
    directional terms used by the fixed attention bias:
      [wind_align, crosswind, upslope_align, barrier, ring2].
    """
    src = topo["src"]
    dst = topo["dst"]
    dist = topo["distance_m"]
    bearing = topo["bearing_deg"]
    ring = topo["ring"]

    wind_to = np.asarray(geo.wind_toward_from_from(wind_from_deg))
    wind_to_edges = float(wind_to) if wind_to.ndim == 0 else wind_to[src]
    align = np.cos(np.deg2rad(bearing - wind_to_edges))
    cross = np.abs(np.sin(np.deg2rad(bearing - wind_to_edges)))

    up = upslope_deg[src]
    up_align = np.cos(np.deg2rad(bearing - up))

    barrier_edge = np.maximum(barrier[src].astype(float), barrier[dst].astype(float))
    ring2 = (ring == 2).astype(float)

    if ros_base_m_min is not None and ros_max_m_min is not None and ros_dir_deg is not None:
        ros_src = geo.ellipse_ros(
            ros_base_m_min[src], ros_max_m_min[src], ros_dir_deg[src], bearing
        )
        ros_dst = geo.ellipse_ros(
            ros_base_m_min[dst], ros_max_m_min[dst], ros_dir_deg[dst], bearing
        )
        base_ref = np.maximum(np.mean(ros_base_m_min), 1e-6)
        ros_ratio = np.clip(0.5 * (ros_src + ros_dst) / base_ref, 0.0, 10.0)
    else:
        ros_ratio = np.zeros(len(dist), dtype=float)

    edge_attr = np.column_stack(
        [
            dist / 1000.0,
            np.sin(np.deg2rad(bearing)),
            np.cos(np.deg2rad(bearing)),
            align,
            cross,
            up_align,
            rel_elev_m[dst] - rel_elev_m[src],
            slope_deg[dst] - slope_deg[src],
            barrier_edge,
            ring2,
            ros_ratio,
        ]
    ).astype(np.float32)

    edge_phys = np.column_stack([align, cross, up_align, barrier_edge, ring2]).astype(
        np.float32
    )
    return edge_attr, edge_phys


def graph_positions(cells: Sequence[str]) -> np.ndarray:
    """Cell centers in a local metric projection, for plotting/spatial joins."""
    lon, lat = cell_centers(cells)
    x, y = geo.project_lonlat(lon, lat, crs="EPSG:5070")
    return np.column_stack([x, y])


def truncate_by_distance(
    cells: Sequence[str],
    burned: Sequence[bool],
    distance_m: np.ndarray,
    max_nodes: int,
) -> list[str]:
    """Keep all burned cells and the nearest unburned cells up to ``max_nodes``."""
    if len(cells) <= max_nodes:
        return list(cells)
    burned_idx = [i for i, b in enumerate(burned) if b]
    other_idx = [i for i, b in enumerate(burned) if not b]
    other_idx.sort(key=lambda i: (float(distance_m[i]), cells[i]))
    keep = burned_idx + other_idx[: max(0, max_nodes - len(burned_idx))]
    keep_set = set(keep)
    # Preserve original deterministic order.
    return [c for i, c in enumerate(cells) if i in keep_set]
