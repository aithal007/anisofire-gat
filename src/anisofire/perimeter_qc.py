"""Perimeter geometry checks tied to DAS 703 lectures 3, 6, 7 and 8.

* Lecture 3 (topology): classify each consecutive perimeter pair (P_t, P_t+1)
  into one of the eight named spatial relationships derived from the
  intersections of boundaries and interiors (disjoint, meets, equals, inside,
  covered by, contains, covers, overlaps). A growing fire should give
  ``inside`` or ``covered by``; anything else is a data-quality signal.
* Lecture 6 (coordinate thinning): Douglas-Peucker simplification at several
  tolerances, reporting vertex reduction, area change and Hausdorff distance.
* Lecture 7 (map projections): area and perimeter of the same polygon in
  geodesic (ellipsoidal, the reference), Web Mercator, Albers Equal Area, UTM
  and raw degrees, to show why the pipeline works in EPSG:5070.
* Lecture 8 (GPS accuracy): how much of the growth ring lies within a given
  positional error of either perimeter, i.e. how many labels are ambiguous
  under GPS (15 m), WAAS (3 m) or DGPS (0.1 m) level errors.

Shapely / pyproj only; no H3, so these run on any machine.
"""

from __future__ import annotations

import math

import numpy as np
from pyproj import CRS, Geod, Transformer
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

GEOD = Geod(ellps="WGS84")

# The eight relationships on the lecture slide, from region A to region B.
RELATIONS = ("disjoint", "meets", "equals", "inside", "covered by", "contains", "covers", "overlaps")


def relation(a: BaseGeometry, b: BaseGeometry) -> str:
    """Name the topological relationship of region ``a`` to region ``b``.

    Uses the boundary/interior intersection logic behind the DE-9IM matrix.
    ``inside`` means a lies in b's interior without touching b's boundary;
    ``covered by`` means a is in b but touches b's boundary.
    """
    if a.is_empty or b.is_empty:
        return "disjoint"
    if a.disjoint(b):
        return "disjoint"
    if a.equals(b):
        return "equals"
    if a.touches(b):
        return "meets"
    if a.within(b):
        return "inside" if not a.boundary.intersects(b.boundary) else "covered by"
    if b.within(a):
        return "contains" if not b.boundary.intersects(a.boundary) else "covers"
    if a.covered_by(b):
        return "covered by"
    if a.covers(b):
        return "covers"
    return "overlaps"


def de9im(a: BaseGeometry, b: BaseGeometry) -> str:
    """The raw 9-character DE-9IM intersection matrix (PostGIS ST_Relate)."""
    return a.relate(b)


def shrink_fraction(p0: BaseGeometry, p1: BaseGeometry) -> float:
    """Share of the earlier perimeter's area that is *outside* the later one.

    A physically growing fire gives 0. Non-zero values come from mapping error,
    sensor footprint differences or genuine suppression/containment edits.
    """
    if p0.is_empty or p0.area <= 0:
        return float("nan")
    return float(p0.difference(p1).area / p0.area)


def thinning_curve(geom_m: BaseGeometry, tolerances_m) -> list[dict]:
    """Douglas-Peucker coordinate thinning at each tolerance (metres, projected CRS)."""
    def n_vertices(g: BaseGeometry) -> int:
        polys = getattr(g, "geoms", [g])
        return int(sum(len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors) for p in polys))

    base_v = n_vertices(geom_m)
    base_a = geom_m.area
    rows = []
    for tol in tolerances_m:
        s = geom_m.simplify(float(tol), preserve_topology=True)
        rows.append({
            "tolerance_m": float(tol),
            "vertices": n_vertices(s),
            "vertex_reduction_pct": 100.0 * (1.0 - n_vertices(s) / max(base_v, 1)),
            "area_change_pct": 100.0 * (s.area - base_a) / base_a if base_a else float("nan"),
            "hausdorff_m": float(geom_m.hausdorff_distance(s)),
            "valid": bool(s.is_valid),
        })
    return rows


def utm_crs(lon: float, lat: float) -> CRS:
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def _project(geom_ll: BaseGeometry, crs) -> BaseGeometry:
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return transform(t.transform, geom_ll)


def projection_distortion(geom_ll: BaseGeometry) -> list[dict]:
    """Area and perimeter of one lon/lat polygon under several projections.

    The geodesic values on the WGS84 ellipsoid are the reference ("truth").
    Errors are reported relative to it in percent.
    """
    area_g, perim_g = GEOD.geometry_area_perimeter(geom_ll)
    area_g = abs(area_g)
    c = geom_ll.centroid
    rows = [{"crs": "Geodesic (WGS84 ellipsoid)", "epsg": "-", "property": "reference",
             "area_km2": area_g / 1e6, "perimeter_km": perim_g / 1e3,
             "area_error_pct": 0.0, "perimeter_error_pct": 0.0}]
    for label, crs, prop in (
        ("Web Mercator (Google Maps)", "EPSG:3857", "conformal"),
        ("CONUS Albers Equal Area (pipeline)", "EPSG:5070", "equal-area"),
        ("UTM zone (local)", utm_crs(c.x, c.y), "conformal"),
    ):
        g = _project(geom_ll, crs)
        epsg = crs if isinstance(crs, str) else f"EPSG:{crs.to_epsg()}"
        rows.append({"crs": label, "epsg": epsg, "property": prop,
                     "area_km2": g.area / 1e6, "perimeter_km": g.length / 1e3,
                     "area_error_pct": 100.0 * (g.area - area_g) / area_g,
                     "perimeter_error_pct": 100.0 * (g.length - perim_g) / perim_g})
    rows.append({"crs": "Unprojected lon/lat (degrees as if metres)", "epsg": "EPSG:4326", "property": "none",
                 "area_km2": float("nan"), "perimeter_km": float("nan"),
                 "area_error_pct": float("nan"), "perimeter_error_pct": float("nan"),
                 "area_deg2": geom_ll.area})
    rows.append({"crs": "Mercator theory: area scale 1/cos^2(lat)", "epsg": "-", "property": "theory",
                 "area_km2": float("nan"), "perimeter_km": float("nan"),
                 "area_error_pct": 100.0 * (1.0 / math.cos(math.radians(c.y)) ** 2 - 1.0),
                 "perimeter_error_pct": 100.0 * (1.0 / math.cos(math.radians(c.y)) - 1.0)})
    return rows


def positional_ambiguity(p0_m: BaseGeometry, p1_m: BaseGeometry, sigma_m: float) -> dict:
    """Fraction of the growth ring P1 - P0 within ``sigma_m`` of either boundary.

    Those parts could flip between "burned" and "not burned" if either perimeter
    were displaced by a positional error of ``sigma_m`` (Lecture 8: GPS error
    budget). Inputs must be in a metric CRS.
    """
    ring = p1_m.difference(p0_m)
    if ring.is_empty or ring.area <= 0:
        return {"sigma_m": float(sigma_m), "ring_area_km2": 0.0, "ambiguous_pct": float("nan")}
    band = p0_m.boundary.buffer(sigma_m).union(p1_m.boundary.buffer(sigma_m))
    amb = ring.intersection(band).area
    return {"sigma_m": float(sigma_m), "ring_area_km2": ring.area / 1e6,
            "ambiguous_pct": 100.0 * amb / ring.area}


def summarize(values) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
