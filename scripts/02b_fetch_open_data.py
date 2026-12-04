"""Fetch all per-fire inputs from credential-free open data (no Earth Engine).

For every incident in ``perimeters.gpkg`` this writes, on the exact working
grid that ``05_build_cases.py`` will use:

* ``<static-out>/anisofire_static_<Incident>.tif`` — 7 bands (DEM, FBFM13,
  CC, CH, CBD, CBH, NLCD-proxy) from the LANDFIRE ImageServer, using the most
  recent LANDFIRE vintage **before** the fire year.
* ``<static-out>/anisofire_s2_<Incident>.tif`` — pre-fire (60-day) median
  Sentinel-2 NDVI and NBR with SCL cloud/shadow masking.
* ``<weather-out>/gridmet_<Incident>.csv`` — daily ERC, BI, FM100, FM1000, VPD.
* ``<weather-out>/hrrr_<Incident>.csv`` — HRRR analysis at each snapshot plus
  forecast-interval wind (mean vector, max, steadiness) over (t, t+Δt]
  from the run initialized at t.

Stages are resumable (existing outputs are skipped) and shardable
(``--shard i --num-shards n``) so several Kaggle kernels can run in parallel.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import opendata  # noqa: E402
from anisofire.config import load_config  # noqa: E402

STAGES = ("static", "s2", "gridmet", "hrrr")


def _load(perimeters: Path):
    import geopandas as gpd

    gdf = gpd.read_file(perimeters)
    utc_col = "utc" if "utc" in gdf.columns else "valid_time"
    gdf["utc"] = pd.to_datetime(gdf[utc_col], utc=True, errors="coerce")
    gdf = gdf.dropna(subset=["utc", "geometry"])
    gdf["incident_c"] = gdf["incident_c"].astype(str)
    return gdf.sort_values(["incident_c", "utc"]).reset_index(drop=True)


def process_incident(incident: str, sub, cfg, args, reader) -> dict:
    out = {"incident_c": incident}
    static_dir = Path(args.static_out)
    weather_dir = Path(args.weather_out)
    sub5070 = sub.to_crs("EPSG:5070")
    res = float(args.resolution or cfg.grass.resolution_m)
    grid = opendata.fire_grid(sub5070.geometry, float(cfg.gee.buffer_m), res)
    out["grid"] = [grid.width, grid.height]
    if grid.width * grid.height > int(cfg.grass.max_cells):
        out["status"] = "skipped: grid too large"
        return out
    first = sub["utc"].min().to_pydatetime()
    last = sub["utc"].max().to_pydatetime()
    stages = set(args.stages)

    if "static" in stages:
        path = static_dir / f"anisofire_static_{incident}.tif"
        if not path.exists() or args.overwrite:
            stack, prov = opendata.fetch_landfire_stack(grid, first.year)
            opendata.write_stack(path, stack, grid, opendata.STATIC_STACK_ORDER)
            (static_dir / f"anisofire_static_{incident}.json").write_text(json.dumps(prov, indent=2))
            out["fbfm_valid"] = float(np.isfinite(stack[1]).mean())
        out["static"] = str(path)

    if "s2" in stages:
        path = static_dir / f"anisofire_s2_{incident}.tif"
        if not path.exists() or args.overwrite:
            arr, prov = opendata.s2_prefire_indices(grid, first, days=int(cfg.gee.prefire_days))
            opendata.write_stack(path, arr, grid, ["ndvi", "nbr"])
            (static_dir / f"anisofire_s2_{incident}.json").write_text(json.dumps(prov, indent=2))
            out["s2_items"] = len(prov.get("items", []))
        out["s2"] = str(path)

    lon, lat = float(sub.geometry.union_all().centroid.x), float(sub.geometry.union_all().centroid.y)
    if "gridmet" in stages:
        path = weather_dir / f"gridmet_{incident}.csv"
        if not path.exists() or args.overwrite:
            from datetime import timedelta

            gm = opendata.gridmet_point_series(lon, lat, first - timedelta(days=3), last)
            gm.to_csv(path, index=False)
            out["gridmet_rows"] = int(len(gm))
        out["gridmet"] = str(path)

    if "hrrr" in stages:
        path = weather_dir / f"hrrr_{incident}.csv"
        if not path.exists() or args.overwrite:
            times = sorted(sub["utc"].drop_duplicates())
            rows = []
            for i, t in enumerate(times):
                t_py = t.to_pydatetime()
                rec = {"utc": t.isoformat()}
                try:
                    rec.update(reader.analysis(t_py, lon, lat))
                except Exception as exc:  # missing hours exist in hrrrzarr
                    rec["hrrr_error"] = f"anl: {exc.__class__.__name__}"
                if i + 1 < len(times):
                    dt_h = (times[i + 1] - t).total_seconds() / 3600.0
                    try:
                        rec.update(reader.forecast_interval(t_py, dt_h, lon, lat))
                    except Exception as exc:
                        rec["hrrr_error"] = f"fcst: {exc.__class__.__name__}"
                rows.append(rec)
            pd.DataFrame(rows).to_csv(path, index=False)
            out["hrrr_rows"] = len(rows)
        out["hrrr"] = str(path)
    out["status"] = "ok"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--perimeters", default="outputs/manifests/perimeters.gpkg")
    parser.add_argument("--static-out", default="data/raw/open")
    parser.add_argument("--weather-out", default="outputs/weather")
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    parser.add_argument("--resolution", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--incidents", nargs="*", default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    Path(args.static_out).mkdir(parents=True, exist_ok=True)
    Path(args.weather_out).mkdir(parents=True, exist_ok=True)
    gdf = _load(Path(args.perimeters))
    incidents = sorted(gdf["incident_c"].unique())
    if args.incidents:
        incidents = [i for i in incidents if i in set(args.incidents)]
    incidents = [inc for k, inc in enumerate(incidents) if k % args.num_shards == args.shard]
    if args.limit:
        incidents = incidents[: args.limit]
    print(f"Open-data fetch: {len(incidents)} incident(s), stages={args.stages}, workers={args.workers}", flush=True)
    reader = opendata.HRRRReader() if "hrrr" in args.stages else None

    results = []
    groups = {k: g for k, g in gdf.groupby("incident_c")}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_incident, inc, groups[inc], cfg, args, reader): inc for inc in incidents}
        for n, fut in enumerate(as_completed(futs), start=1):
            inc = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"incident_c": inc, "status": f"FAILED {exc.__class__.__name__}: {exc}"}
                traceback.print_exc()
            results.append(res)
            print(f"[{n}/{len(incidents)}] {inc}: {res.get('status')} {res.get('grid', '')}", flush=True)
    manifest = Path(args.weather_out).parent / "manifests" / f"open_data_shard{args.shard}.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(manifest, index=False)
    if reader is not None:
        print(f"HRRR reader errors: {reader.errors} first={reader.first_error}", flush=True)
    ok = sum(1 for r in results if r.get("status") == "ok")
    print(f"Done: {ok}/{len(results)} ok -> {manifest}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
