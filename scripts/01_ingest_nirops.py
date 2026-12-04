"""Discover, normalize, and optionally load NIROPS perimeters into PostGIS.

Default mode is a dry run that inventories files, maps columns, and writes an
incident manifest. Add ``--execute`` and a DSN to load the schema and rows.

The loader preserves the two clocks:
  * ``valid_time`` from NIROPS UTC (observation time)
  * ``transaction_time`` set by the database at insert time
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire.config import load_config  # noqa: E402
from anisofire.regions import usfs_region  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

VECTOR_SUFFIXES = {".shp", ".gpkg", ".geojson", ".json", ".parquet", ".csv", ".fgb"}
COL_CANDIDATES = {
    "incident_c": ["incident_c", "incidentc", "incident", "incident_id", "incid"],
    "utc": ["utc", "valid_time", "validtime", "timestamp", "datetime", "time"],
    "date": ["dateutc", "date_utc", "date", "acq_date"],
    "acres": ["acres", "acreage", "gis_acres", "size_acres"],
    "irwin_id": ["irwinid", "irwin_id", "irwin"],
    "inc_name": ["inc_name", "incident_name", "name", "fire_name"],
    "inc_number": ["inc_number", "incident_number", "number"],
    "region": ["region", "gee_region", "rmrs_region"],
    "lon": ["lon", "longitude", "x", "centroid_lon"],
    "lat": ["lat", "latitude", "y", "centroid_lat"],
    "wkt": ["wkt", "geometry_wkt", "geom_wkt"],
}


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _find_col(df: pd.DataFrame, key: str) -> str | None:
    lookup = {_norm(c): c for c in df.columns}
    for candidate in COL_CANDIDATES[key]:
        if _norm(candidate) in lookup:
            return lookup[_norm(candidate)]
    return None


def _find_file_cols(columns) -> dict:
    return {key: _find_col(pd.DataFrame(columns=columns), key) for key in COL_CANDIDATES}


def _read_table(path: Path):
    import geopandas as gpd

    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        df = pd.read_csv(path, low_memory=False)
        return df, None
    if suffix == ".parquet":
        try:
            return gpd.read_parquet(path), "geometry"
        except Exception:
            return pd.read_parquet(path), None
    return gpd.read_file(path), "geometry"


def _geometry_from_table(df: pd.DataFrame, mapping: dict):
    import geopandas as gpd
    from shapely import wkt
    from shapely.geometry import Point

    if mapping.get("wkt") and mapping["wkt"] in df.columns:
        geom = gpd.GeoSeries.from_wkt(df[mapping["wkt"]].astype(str), crs="EPSG:4326")
        return gpd.GeoDataFrame(df.drop(columns=[mapping["wkt"]]), geometry=geom, crs="EPSG:4326")
    if mapping.get("lon") and mapping.get("lat"):
        lon = pd.to_numeric(df[mapping["lon"]], errors="coerce")
        lat = pd.to_numeric(df[mapping["lat"]], errors="coerce")
        geom = [Point(x, y) if np.isfinite(x) and np.isfinite(y) else None for x, y in zip(lon, lat)]
        return gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")
    return None


def _valid_times(df: pd.DataFrame, mapping: dict, assume_utc: bool) -> pd.Series:
    utc_col, date_col = mapping.get("utc"), mapping.get("date")
    if utc_col is None and date_col is None:
        raise ValueError("No UTC or DateUTC column found")
    if utc_col is not None:
        raw = df[utc_col].astype(str).str.strip()
        looks_time_only = raw.str.match(r"^\d{1,2}:\d{2}(:\d{2})?$").fillna(False).mean() > 0.5
        if looks_time_only:
            if date_col is None:
                raise ValueError(
                    "UTC column contains time-only values but no DateUTC/date column was found"
                )
            raw = df[date_col].astype(str).str.strip() + " " + raw
        parsed = pd.to_datetime(raw, utc=assume_utc, errors="coerce")
    else:
        parsed = pd.to_datetime(df[date_col], utc=assume_utc, errors="coerce")
    if getattr(parsed.dt, "tz", None) is None:
        parsed = parsed.dt.tz_localize("UTC")
    else:
        parsed = parsed.dt.tz_convert("UTC")
    return parsed


def simplify_geometries(geoms, tolerance_m: float):
    """Topology-preserving simplification in EPSG:5070 (metres), back to EPSG:4326.

    The NIROPS shapefile is ~2 GB because IR interpreters digitize at
    sub-metre vertex spacing. The working grid is 90 m and H3 Res-9 cells are
    ~10.5 ha, so a 15 m tolerance removes >90% of vertices with no effect on
    rasterized burn masks.
    """
    import geopandas as gpd

    if tolerance_m <= 0:
        return geoms
    gs = gpd.GeoSeries(list(geoms), crs="EPSG:4326").to_crs("EPSG:5070")
    gs = gs.simplify(float(tolerance_m), preserve_topology=True).buffer(0)
    return gs.to_crs("EPSG:4326").values


def normalize_frames(
    paths: list[Path], assume_utc: bool = True, simplify_m: float = 0.0
) -> tuple[pd.DataFrame, list[dict]]:
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Polygon

    frames = []
    inventory = []
    for path in paths:
        try:
            raw, geom_hint = _read_table(path)
        except Exception as exc:
            inventory.append({"path": str(path), "status": "error", "error": str(exc)})
            continue
        mapping = _find_file_cols(raw.columns)
        info = {
            "path": str(path),
            "rows": int(len(raw)),
            "columns": list(map(str, raw.columns))[:40],
            "mapping": {k: v for k, v in mapping.items() if v},
            "status": "ok",
        }
        if mapping.get("incident_c") is None:
            info["status"] = "skipped: no Incident_C column"
            inventory.append(info)
            continue

        if isinstance(raw, gpd.GeoDataFrame) and raw.geometry is not None and raw.geometry.notna().any():
            gdf = raw.copy()
            if gdf.crs is None:
                gdf = gdf.set_crs("EPSG:4326")
            elif str(gdf.crs).upper() not in ("EPSG:4326", "WGS 84"):
                gdf = gdf.to_crs("EPSG:4326")
        else:
            gdf = _geometry_from_table(raw, mapping)
            if gdf is None:
                info["status"] = "skipped: no geometry, WKT, or lon/lat columns"
                inventory.append(info)
                continue

        try:
            valid = _valid_times(gdf, mapping, assume_utc)
        except Exception as exc:
            info["status"] = f"skipped: {exc}"
            inventory.append(info)
            continue

        out = pd.DataFrame(
            {
                "incident_c": gdf[mapping["incident_c"]].astype(str),
                "valid_time": valid,
                "acres": pd.to_numeric(gdf[mapping["acres"]], errors="coerce") if mapping.get("acres") else np.nan,
                "irwin_id": gdf[mapping["irwin_id"]].astype(str) if mapping.get("irwin_id") else None,
                "inc_name": gdf[mapping["inc_name"]].astype(str) if mapping.get("inc_name") else None,
                "inc_number": gdf[mapping["inc_number"]].astype(str) if mapping.get("inc_number") else None,
                "region": pd.to_numeric(gdf[mapping["region"]], errors="coerce") if mapping.get("region") else np.nan,
                "geometry": gdf.geometry.values,
                "source_file": str(path),
            }
        )
        out = out.dropna(subset=["incident_c", "valid_time"])
        out = out[out["incident_c"].str.strip().ne("") & out["incident_c"].str.lower().ne("nan")]
        if out.empty:
            info["status"] = "skipped: no valid incident/time rows"
            inventory.append(info)
            continue

        def _fix(g):
            if g is None or g.is_empty:
                return None
            if not g.is_valid:
                g = g.buffer(0)
            if isinstance(g, Polygon):
                return MultiPolygon([g])
            return g

        if simplify_m > 0:
            out["geometry"] = simplify_geometries(out["geometry"].values, simplify_m)
            info["simplify_m"] = float(simplify_m)
        out["geometry"] = out["geometry"].apply(_fix)
        out = out.dropna(subset=["geometry"])
        out["source_hash"] = [
            hashlib.sha1(
                f"{row.incident_c}|{row.valid_time.isoformat()}|{row.geometry.wkb_hex}".encode("utf-8")
            ).hexdigest()
            for row in out.itertuples()
        ]
        out = out.drop_duplicates(subset=["incident_c", "valid_time", "source_hash"]).reset_index(drop=True)
        info["normalized_rows"] = int(len(out))
        info["incidents"] = int(out["incident_c"].nunique())
        inventory.append(info)
        frames.append(out)

    if not frames:
        return pd.DataFrame(), inventory
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows.sort_values(["incident_c", "valid_time"]).reset_index(drop=True)
    return all_rows, inventory


def build_incident_table(rows: pd.DataFrame) -> pd.DataFrame:
    from shapely.ops import unary_union

    records = []
    for incident, g in rows.groupby("incident_c", sort=True):
        geom = unary_union(g.geometry.tolist())
        if geom.is_empty:
            continue
        if geom.geom_type == "Polygon":
            from shapely.geometry import MultiPolygon

            geom = MultiPolygon([geom])
        centroid = geom.centroid
        region = int(g["region"].dropna().iloc[0]) if g["region"].notna().any() else None
        region_source = "nirops" if region is not None else "usfs_state_prefix"
        if region is None:
            region = usfs_region(str(incident), float(centroid.x), float(centroid.y))
        records.append(
            {
                "incident_c": str(incident),
                "incident_name": _first_nonnull(g["inc_name"]),
                "inc_number": _first_nonnull(g["inc_number"]),
                "irwin_id": _first_nonnull(g["irwin_id"]),
                "region": region,
                "region_source": region_source,
                "year_first": int(g["valid_time"].min().year),
                "year_last": int(g["valid_time"].max().year),
                "first_utc": g["valid_time"].min().isoformat(),
                "last_utc": g["valid_time"].max().isoformat(),
                "snapshot_count": int(len(g)),
                "max_acres": float(g["acres"].max()) if g["acres"].notna().any() else None,
                "lon": float(centroid.x),
                "lat": float(centroid.y),
                "geom_union_wkt": geom.wkt,
                "centroid_wkt": centroid.wkt,
            }
        )
    return pd.DataFrame(records)


def _first_nonnull(s: pd.Series):
    s = s.dropna().astype(str)
    s = s[s.str.lower() != "nan"]
    return s.iloc[0] if len(s) else None


def execute_load(rows: pd.DataFrame, incidents: pd.DataFrame, dsn: str) -> None:
    import psycopg

    schema_sql = (ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
            for row in incidents.itertuples():
                cur.execute(
                    """
                    INSERT INTO nirops.incidents
                      (incident_c, incident_name, inc_number, irwin_id, region,
                       year_first, year_last, snapshot_count, max_acres,
                       centroid, geom_union, source)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,
                            ST_SetSRID(ST_GeomFromText(%s),4326),
                            ST_Multi(ST_SetSRID(ST_GeomFromText(%s),4326)),
                            %s)
                    ON CONFLICT (incident_c) DO UPDATE SET
                      incident_name=EXCLUDED.incident_name,
                      inc_number=EXCLUDED.inc_number,
                      irwin_id=EXCLUDED.irwin_id,
                      region=EXCLUDED.region,
                      year_first=EXCLUDED.year_first,
                      year_last=EXCLUDED.year_last,
                      snapshot_count=EXCLUDED.snapshot_count,
                      max_acres=EXCLUDED.max_acres,
                      centroid=EXCLUDED.centroid,
                      geom_union=EXCLUDED.geom_union,
                      source=EXCLUDED.source
                    """,
                    (
                        row.incident_c,
                        row.incident_name,
                        row.inc_number,
                        row.irwin_id,
                        row.region,
                        row.year_first,
                        row.year_last,
                        row.snapshot_count,
                        row.max_acres,
                        row.centroid_wkt,
                        row.geom_union_wkt,
                        "NIROPS",
                    ),
                )
            for row in rows.itertuples():
                cur.execute(
                    """
                    INSERT INTO nirops.perimeters
                      (incident_c, valid_time, acres, geom, source_file, source_hash)
                    VALUES (%s,%s,%s,
                            ST_Multi(ST_MakeValid(ST_SetSRID(ST_GeomFromText(%s),4326))),
                            %s,%s)
                    ON CONFLICT (incident_c, valid_time, source_hash) DO NOTHING
                    """,
                    (row.incident_c, row.valid_time.to_pydatetime(), row.acres, row.geometry.wkt, row.source_file, row.source_hash),
                )
            cur.execute(
                """
                INSERT INTO audit.ingest_log (stage, finished_at, rows_in, rows_out, status, detail)
                VALUES ('01_ingest_nirops', now(), %s, %s, 'ok', %s)
                """,
                (len(rows), len(rows), json.dumps({"incidents": len(incidents)})),
            )
        conn.commit()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default=None, help="File or directory; defaults to config nirops.input_glob")
    parser.add_argument("--dsn", default=os.environ.get("ANISOFIRE_DSN", ""))
    parser.add_argument("--execute", action="store_true", help="Write to PostGIS; requires --dsn")
    parser.add_argument("--limit", type=int, default=None, help="Limit discovered files")
    parser.add_argument("--write-manifest", action="store_true", default=True)
    parser.add_argument(
        "--simplify-m",
        type=float,
        default=0.0,
        help="Topology-preserving simplification tolerance in metres (EPSG:5070); 15 is safe for a 90 m grid",
    )
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    if args.input:
        candidate = Path(args.input)
        paths = [candidate] if candidate.is_file() else sorted(candidate.rglob("*"))
    else:
        pattern = str(ROOT / str(cfg.nirops.input_glob))
        paths = [Path(p) for p in sorted(glob(pattern, recursive=True))]
    paths = [p for p in paths if p.is_file() and p.suffix.lower() in VECTOR_SUFFIXES]
    if args.limit:
        paths = paths[: int(args.limit)]
    if not paths:
        print(f"No NIROPS vector files found. Put data under {ROOT / cfg.paths.raw}/nirops or pass --input.")
        return 1

    print(f"Discovered {len(paths)} candidate file(s)")
    rows, inventory = normalize_frames(
        paths, assume_utc=bool(cfg.nirops.assume_utc), simplify_m=float(args.simplify_m)
    )
    for item in inventory:
        print(f"  {item['path']}: {item.get('status')} rows={item.get('rows')}")
        if item.get("mapping"):
            print(f"    mapped: {item['mapping']}")
    if rows.empty:
        print("No usable perimeter rows. Check the column mapping output above.")
        return 1

    rows = rows[rows["valid_time"].dt.year.between(int(cfg.nirops.year_min), int(cfg.nirops.year_max))]
    if getattr(cfg.nirops, "dedupe", True):
        rows = rows.drop_duplicates(subset=["incident_c", "valid_time"]).reset_index(drop=True)
    incidents = build_incident_table(rows)
    # Propagate the incident-level region to every perimeter row.
    region_map = dict(zip(incidents["incident_c"].astype(str), incidents["region"]))
    rows["region"] = rows["incident_c"].astype(str).map(region_map)
    print(
        f"Normalized {len(rows)} perimeter rows, {len(incidents)} incidents, "
        f"{rows['valid_time'].min()} .. {rows['valid_time'].max()}"
    )

    out_dir = cfg.path_for("outputs") / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    incidents_path = out_dir / "incidents.csv"
    incidents.to_csv(incidents_path, index=False)
    (out_dir / "nirops_inventory.json").write_text(json.dumps(inventory, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {incidents_path}")

    # 05_build_cases.py consumes the normalized perimeters, not the incident
    # summary. Persist them here so the pipeline is reproducible without PostGIS.
    import geopandas as gpd

    perimeters = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    if "utc" not in perimeters.columns and "valid_time" in perimeters.columns:
        perimeters["utc"] = pd.to_datetime(perimeters["valid_time"], utc=True)
    perimeters_path = out_dir / "perimeters.gpkg"
    perimeters.to_file(perimeters_path, layer="perimeters", driver="GPKG")
    print(f"Wrote {perimeters_path} ({len(perimeters)} rows)")

    if args.execute:
        if not args.dsn:
            print("--execute requires --dsn or ANISOFIRE_DSN")
            return 2
        execute_load(rows, incidents, args.dsn)
        print("Loaded perimeters and incidents into PostGIS.")
    else:
        print("Dry run only. Re-run with --execute --dsn <postgresql://...> to load PostGIS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
