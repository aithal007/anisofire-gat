"""Export predictions for QGIS and reporting.

GeoPackage is the primary vector hand-off because it preserves CRS, field types,
and works in QGIS/PostGIS. CSV includes WKT so it is useful without GDAL.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import geo


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def predictions_frame(
    data,
    prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    incident_c: str | None = None,
    t0: str | None = None,
    t1: str | None = None,
) -> "object":
    """Build a GeoDataFrame of H3 cells with probabilities and residuals."""
    import geopandas as gpd

    cells = _as_list(getattr(data, "cell_ids", None))
    p = np.asarray(prob, dtype=float).reshape(-1)
    if len(cells) != p.size:
        raise ValueError(f"cell_ids ({len(cells)}) and prob ({p.size}) length mismatch")
    y = np.asarray(data.y.detach().cpu()).reshape(-1) if hasattr(data, "y") else np.zeros(p.size)
    mask = (
        np.asarray(data.target_mask.detach().cpu(), dtype=bool).reshape(-1)
        if hasattr(data, "target_mask")
        else np.ones(p.size, dtype=bool)
    )
    burnable = (
        np.asarray(data.burnable.detach().cpu(), dtype=bool).reshape(-1)
        if hasattr(data, "burnable")
        else np.ones(p.size, dtype=bool)
    )
    inc = incident_c or getattr(data, "incident_c", "")
    start = t0 or getattr(data, "t0", "")
    end = t1 or getattr(data, "t1", "")

    rows = []
    geoms = []
    for i, cell in enumerate(cells):
        lat, lon = geo.cell_center(cell)
        rows.append(
            {
                "incident_c": inc,
                "cell_id": cell,
                "t0": start,
                "t1": end,
                "lat": lat,
                "lon": lon,
                "prob": float(p[i]),
                "predicted": bool(p[i] >= float(threshold)),
                "observed": bool(y[i] >= 0.5) if i < y.size else False,
                "candidate": bool(mask[i]) if i < mask.size else True,
                "burnable": bool(burnable[i]) if i < burnable.size else True,
                "residual": float(y[i] - p[i]) if i < y.size else float("nan"),
            }
        )
        geoms.append(geo.hexagon_polygon(cell))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def write_predictions(gdf, path: str | Path) -> Path:
    """Write a prediction frame to GeoPackage, GeoJSON, Shapefile, or CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".gpkg", ".geojson", ".json", ".shp"):
        gdf.to_file(path)
    elif suffix == ".csv":
        out = pd.DataFrame(gdf.drop(columns="geometry"))
        out["geometry_wkt"] = gdf.geometry.to_wkt().values
        out.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported prediction output: {path.suffix}")
    return path


def write_fire_geopackage(
    data,
    prob: Sequence[float] | np.ndarray,
    out_dir: str | Path,
    *,
    threshold: float = 0.5,
    incident_c: str | None = None,
    t0: str | None = None,
) -> Path:
    tag = incident_c or getattr(data, "incident_c", "fire")
    stamp = getattr(data, "t0", "prediction")
    safe = str(tag).replace("/", "_").replace("\\", "_")
    safe_stamp = str(stamp).replace(":", "").replace("-", "").replace("+", "")
    path = Path(out_dir) / f"{safe}_{safe_stamp}.gpkg"
    gdf = predictions_frame(data, prob, threshold=threshold, incident_c=tag, t0=t0)
    return write_predictions(gdf, path)


def rasterize_predictions(
    cells: Sequence[str],
    prob: Sequence[float],
    *,
    resolution_m: float = 90.0,
    crs: str = "EPSG:5070",
):
    """Rasterize H3 probabilities onto a metric grid for boundary metrics/plots.

    Returns ``(array, transform, crs)``. Cells outside the union are NaN.
    """
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform, unary_union

    p = np.asarray(prob, dtype=float).reshape(-1)
    if len(cells) != p.size:
        raise ValueError("cells and prob length mismatch")
    polys = [geo.hexagon_polygon(c) for c in cells]
    union = unary_union(polys)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    union_m = shp_transform(tr.transform, union)
    polys_m = [shp_transform(tr.transform, g) for g in polys]
    minx, miny, maxx, maxy = union_m.bounds
    width = max(1, int(np.ceil((maxx - minx) / resolution_m)))
    height = max(1, int(np.ceil((maxy - miny) / resolution_m)))
    transform = from_origin(minx, maxy, resolution_m, resolution_m)
    shapes = [(g, float(v)) for g, v in zip(polys_m, p)]
    arr = rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=np.nan,
        dtype="float32",
    )
    return arr, transform, crs


def write_metrics_json(metrics: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_jsonable(metrics), fh, indent=2)
    return path


def write_table_csv(rows: Iterable[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, index=False)
    return path


def benchmark_markdown(rows: Sequence[dict]) -> str:
    """Render a dependency-free Markdown table (no ``tabulate`` required)."""
    if not rows:
        return "No benchmark rows.\n"
    df = pd.DataFrame(rows)
    preferred = [
        "model",
        "ap",
        "f1",
        "iou",
        "precision",
        "recall",
        "brier",
        "predicted_area_ratio",
        "hausdorff_m",
        "chamfer_m",
        "residual_moran_i",
    ]
    cols = [c for c in preferred if c in df.columns]
    if not cols:
        return "No benchmark columns.\n"
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df[cols].iterrows():
        values = []
        for col in cols:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.3f}" if np.isfinite(value) else "nan")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
