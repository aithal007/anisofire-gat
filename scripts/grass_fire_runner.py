"""Run inside a GRASS session: all r.ros / r.spread steps for one fire.

Usage (headless, no GUI, temporary EPSG:5070 location):

    grass --tmp-location EPSG:5070 --exec python scripts/grass_fire_runner.py <fire_dir> [--max-lag-min 4320]

Per fire this imports the static stack once, derives terrain with
``r.slope.aspect``, and builds two physically-based rasters with
``r.mapcalc``:

* ``fuel``  – FBFM13 restricted to Anderson models 1–13 (LANDFIRE 91–99
  urban/snow/agriculture/water/barren → NULL, i.e. non-burnable). Passing the
  raw codes to ``r.ros`` would index past its 13-model table.
* ``waf``   – per-cell wind adjustment factor (Albini & Baughman 1979):
  sheltered under canopy (CC ≥ 20 %, CH ≥ 2 m)
  ``0.555 / (sqrt(f·Hc) · ln((20 + 0.36 Hc) / (0.13 Hc)))``, f = CC·π/12,
  otherwise unsheltered ``1.83 / ln((20 + 0.36 H)/(0.13 H))`` with H the
  fuel-bed depth of the fuel model (ft).

Then, for every snapshot k: ``r.ros`` with that snapshot's interval wind and
dead/live moisture → ``ros/<stamp>.tif`` (base, max m/min; direction °),
and for every growth pair (k, k+1): ``r.spread`` from the perimeter at t_k
with ``lag`` = Δt minutes → ``grass/spread_<stamp>.tif`` (arrival minutes).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import grass.script as gs
import numpy as np
import pandas as pd
import rasterio

# Fuel-bed depth (ft) of Anderson 13 models (Anderson 1982, Table 1).
FUEL_DEPTH_FT = {1: 1.0, 2: 1.0, 3: 2.5, 4: 6.0, 5: 2.0, 6: 2.5, 7: 2.5, 8: 0.2, 9: 0.2, 10: 1.0, 11: 1.0, 12: 2.3, 13: 3.0}
MS_TO_FTMIN = 196.850394


def _num(row, name, default):
    v = row.get(name, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float(default)
    return v if math.isfinite(v) else float(default)


def _export(name: str, path: Path, scale: float = 1.0) -> np.ndarray:
    tmp = path.with_suffix(".raw.tif")
    gs.run_command("r.out.gdal", input=name, output=str(tmp), format="GTiff", type="Float32",
                   flags="c", overwrite=True, quiet=True)
    with rasterio.open(tmp) as src:
        arr = src.read(1).astype("float32")
        nod = src.nodata
        profile = src.profile.copy()
    if nod is not None:
        arr[arr == nod] = np.nan
    tmp.unlink(missing_ok=True)
    return arr * scale, profile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fire_dir")
    ap.add_argument("--max-lag-min", type=float, default=4320.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    fire = Path(args.fire_dir)
    snaps = pd.read_csv(fire / "snapshots.csv")
    snaps["utc"] = pd.to_datetime(snaps["utc"], utc=True)
    snaps = snaps.sort_values("utc").reset_index(drop=True)
    (fire / "ros").mkdir(exist_ok=True)
    (fire / "grass").mkdir(exist_ok=True)
    t0 = time.time()

    gs.run_command("r.in.gdal", input=str(fire / "static.tif"), output="static", overwrite=True, quiet=True)
    gs.run_command("g.region", raster="static.1")
    gs.run_command("r.slope.aspect", elevation="static.1", slope="slope", aspect="aspect",
                   format="degrees", precision="FCELL", overwrite=True, quiet=True)
    gs.mapcalc("fuel = if(round(static.4) >= 1 && round(static.4) <= 13, int(round(static.4)), null())", overwrite=True)
    depth_expr = "0.1"
    for k, d in FUEL_DEPTH_FT.items():
        depth_expr = f"if(fuel == {k}, {d}, {depth_expr})"
    gs.mapcalc(f"depth_ft = {depth_expr}", overwrite=True)
    gs.mapcalc(
        "waf = if(static.5 >= 20 && static.6 >= 2, "
        "0.555 / (sqrt(min(1.0, static.5 / 100.0 * 3.14159265 / 12.0) * static.6 * 3.2808) * "
        "log((20 + 0.36 * static.6 * 3.2808) / (0.13 * static.6 * 3.2808))), "
        "min(1.0, 1.83 / log((20 + 0.36 * depth_ft) / (0.13 * depth_ft))))",
        overwrite=True,
    )

    done = {"ros": 0, "spread": 0, "errors": []}
    for k, row in snaps.iterrows():
        stamp = row["utc"].strftime("%Y%m%dT%H%M")
        ros_path = fire / "ros" / f"{stamp}.tif"
        has_next = k + 1 < len(snaps)
        spread_path = fire / "grass" / f"spread_{stamp}.tif"
        if ros_path.exists() and (not has_next or spread_path.exists()) and not args.overwrite:
            continue
        # Interval wind (HRRR forecast initialised at t), falling back to analysis.
        w10 = _num(row, "fc_wind_speed_ms", _num(row, "wind_speed_ms", 4.0))
        wfrom = _num(row, "fc_wind_from_deg", _num(row, "wind_from_deg", 270.0))
        wtoward = (wfrom + 180.0) % 360.0
        u20_ftmin = w10 / 1.15 * MS_TO_FTMIN  # 10 m -> 20 ft (6.1 m) open wind
        try:
            gs.mapcalc(f"wind_ftmin = waf * {u20_ftmin:.4f}", overwrite=True)
            gs.mapcalc(f"wind_toward = {wtoward:.3f}", overwrite=True)
            for name, col, default in (("m1", "fm1_pct", 6), ("m10", "fm10_pct", 8),
                                       ("m100", "fm100_pct", 10), ("mlive", "fm_live_pct", 90)):
                val = max(1.0, _num(row, col, default))
                gs.mapcalc(f"{name} = {val:.3f}", overwrite=True)
            gs.run_command("r.ros", model="fuel", moisture_1h="m1", moisture_10h="m10",
                           moisture_100h="m100", moisture_live="mlive", velocity="wind_ftmin",
                           direction="wind_toward", slope="slope", aspect="aspect",
                           elevation="static.1", base_ros="base_ros", max_ros="max_ros",
                           direction_ros="dir_ros", overwrite=True, quiet=True)
            base, profile = _export("base_ros", ros_path, 0.01)  # cm/min -> m/min
            mx, _ = _export("max_ros", ros_path, 0.01)
            dr, _ = _export("dir_ros", ros_path, 1.0)
            profile.update(count=3, dtype="float32", nodata=np.nan, compress="deflate")
            with rasterio.open(ros_path, "w", **profile) as dst:
                for i, (arr, desc) in enumerate(((base, "base_m_min"), (mx, "max_m_min"), (dr, "dir_deg")), 1):
                    dst.write(arr.astype("float32"), i)
                    dst.set_band_description(i, desc)
            done["ros"] += 1
        except Exception as exc:  # keep going for the other snapshots
            done["errors"].append(f"ros {stamp}: {exc}")
            continue
        if not has_next:
            continue
        nxt = snaps.iloc[k + 1]
        lag = (nxt["utc"] - row["utc"]).total_seconds() / 60.0
        lag = int(max(1, min(lag, args.max_lag_min)))
        burn = fire / "burn" / f"{stamp}.tif"
        try:
            gs.run_command("r.in.gdal", input=str(burn), output="burn_t", overwrite=True, quiet=True)
            gs.mapcalc("start = if(burn_t > 0, 1, null())", overwrite=True)
            gs.run_command("r.spread", base_ros="base_ros", max_ros="max_ros", direction_ros="dir_ros",
                           start="start", output="spread", lag=lag, overwrite=True, quiet=True)
            arr, profile = _export("spread", spread_path, 1.0)
            profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
            with rasterio.open(spread_path, "w", **profile) as dst:
                dst.write(arr.astype("float32"), 1)
                dst.set_band_description(1, "arrival_min")
            done["spread"] += 1
        except Exception as exc:
            done["errors"].append(f"spread {stamp}: {exc}")
    done["seconds"] = round(time.time() - t0, 1)
    (fire / "grass" / "grass_log.json").write_text(json.dumps(done, indent=2))
    print(json.dumps({"fire": fire.name, **{k: v for k, v in done.items() if k != "errors"},
                      "n_errors": len(done["errors"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
