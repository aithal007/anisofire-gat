"""Headless GRASS GIS ROS/spread baseline.

Generates a portable GRASS Python runner for one fire step. The runner imports
the per-fire static stack and burn mask, computes slope/aspect, runs ``r.ros``
and (optionally) ``r.spread``, and writes GeoTIFFs. ``r.ros`` outputs are integer
CELL values in cm/min; downstream code converts to m/min.

This script is intentionally explicit about units and flags:
  * ``direction`` is wind **toward**, clockwise from north
  * ``aspect`` is GRASS downslope, counter-clockwise from east
  * ``velocity`` and ``wind_speed`` are ft/min
  * ``r.spread`` uses ``lag`` (minutes), not ``step_time``
  * moisture/wind/spotting inputs are raster maps; the runner materializes
    per-snapshot constants with ``r.mapcalc``
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import fuels  # noqa: E402
from anisofire.config import load_config  # noqa: E402


def _row_at(snaps: pd.DataFrame, step: int) -> pd.Series:
    if snaps.empty:
        raise ValueError("snapshots.csv is empty")
    i = max(0, min(int(step), len(snaps) - 1))
    return snaps.iloc[i]


def _lag_minutes(fire_dir: Path, step: int) -> float:
    """Actual interval between the current and next snapshot, in minutes."""
    snaps = pd.read_csv(fire_dir / "snapshots.csv")
    if len(snaps) < 2 or "utc" not in snaps.columns:
        return 60.0
    snaps["utc"] = pd.to_datetime(snaps["utc"], utc=True, errors="coerce")
    snaps = snaps.dropna(subset=["utc"]).sort_values("utc").reset_index(drop=True)
    if len(snaps) < 2:
        return 60.0
    i = max(0, min(int(step), len(snaps) - 2))
    delta = (snaps.iloc[i + 1]["utc"] - snaps.iloc[i]["utc"]).total_seconds() / 60.0
    return max(1.0, float(delta))


def build_runner(
    fire_dir: Path,
    cfg,
    step: int,
    *,
    waf: float,
    spotting: bool,
    lag_minutes: float = 60.0,
) -> tuple[str, dict]:
    snaps = pd.read_csv(fire_dir / "snapshots.csv")
    row = _row_at(snaps, step)
    stamp = pd.to_datetime(row["utc"], utc=True).strftime("%Y%m%dT%H%M")
    burn = fire_dir / "burn" / f"{stamp}.tif"
    if not burn.exists():
        raise FileNotFoundError(burn)
    out_dir = fire_dir / "grass"
    out_dir.mkdir(parents=True, exist_ok=True)
    ros_dir = fire_dir / "ros"
    ros_dir.mkdir(parents=True, exist_ok=True)
    ros_path = ros_dir / f"{stamp}.tif"

    def num(name: str, default: float) -> float:
        value = row.get(name, default)
        return float(value) if pd.notna(value) else float(default)

    wind_ms = num("wind_speed_ms", 0.0)
    wind_from = num("wind_from_deg", 0.0)
    wind_toward = (wind_from + 180.0) % 360.0
    velocity_ft_min = fuels.midflame_wind_ft_min(wind_ms, waf)
    fm1 = num("fm1_pct", 8.0)
    fm10 = num("fm10_pct", 9.0)
    fm100 = num("fm100_pct", 12.0)
    fm_live = num("fm_live_pct", 80.0)

    params = {
        "step": int(step),
        "stamp": stamp,
        "wind_speed_ms": wind_ms,
        "wind_from_deg": wind_from,
        "wind_toward_deg": wind_toward,
        "waf": float(waf),
        "velocity_ft_min": float(velocity_ft_min),
        "moisture_1h": fm1,
        "moisture_10h": fm10,
        "moisture_100h": fm100,
        "moisture_live": fm_live,
        "lag_minutes": float(lag_minutes),
        "spotting": bool(spotting),
        "burn": str(burn),
        "out_dir": str(out_dir),
        "ros": str(ros_path),
    }

    # r.ros takes separate output maps. Its spotting_distance output is the
    # raster that r.spread -s later consumes as input.
    spot_ros = "spotting_distance='spotdist', " if spotting else ""
    lag_min = max(1, int(round(float(lag_minutes))))

    lines = [
        "import grass.script as gs",
        "",
        f"static = r'{fire_dir / 'static.tif'}'",
        f"burn = r'{burn}'",
        f"out = r'{out_dir}'",
        "gs.run_command('r.in.gdal', input=static, output='static', overwrite=True)",
        "gs.run_command('g.region', raster='static.1')",
        "gs.run_command('r.slope.aspect', elevation='static.1', slope='slope', aspect='aspect', overwrite=True)",
        f"gs.run_command('r.in.gdal', input=burn, output='start', overwrite=True)",
        "",
        "",
        "# All r.ros moisture/wind inputs are raster maps, not scalars.",
        "# Materialize the per-snapshot values as constant rasters.",
        f"for name, value in (('moist_1h', {fm1:.6g}), ('moist_10h', {fm10:.6g}),",
        f"                    ('moist_100h', {fm100:.6g}), ('moist_live', {fm_live:.6g}),",
        f"                    ('wind_ftmin', {velocity_ft_min:.6g}), ('wind_toward', {wind_toward:.6g})):",
        "    gs.run_command('r.mapcalc', expression=f'{name} = {value}', overwrite=True)",
        "",
        "# FBFM13 is band 4 in the 9-band static stack.",
        "gs.run_command('r.ros',",
        "  model='static.4',",
        "  moisture_1h='moist_1h', moisture_10h='moist_10h', moisture_100h='moist_100h',",
        "  moisture_live='moist_live',",
        "  velocity='wind_ftmin', direction='wind_toward',",
        "  slope='slope', aspect='aspect', elevation='static.1',",
        f"  {spot_ros}base_ros='base_ros', max_ros='max_ros', direction_ros='direction_ros',",
        "  overwrite=True)",
        "for name in ('base_ros', 'max_ros', 'direction_ros'):",
        "    gs.run_command('r.out.gdal', input=name, output=f'{out}/{name}_raw.tif',",
        "                   format='GTiff', type='Float32', overwrite=True)",
        "",
        "import numpy as np",
        "import rasterio",
        "with rasterio.open(f'{out}/base_ros_raw.tif') as src:",
        "    profile = src.profile.copy()",
        "    base = src.read(1).astype('float32') / 100.0",
        "with rasterio.open(f'{out}/max_ros_raw.tif') as src:",
        "    mx = src.read(1).astype('float32') / 100.0",
        "with rasterio.open(f'{out}/direction_ros_raw.tif') as src:",
        "    direction = src.read(1).astype('float32')",
        "profile.update(count=3, dtype='float32', nodata=np.nan, compress='deflate')",
        f"ros_path = r'{ros_path}'",
        "with rasterio.open(ros_path, 'w', **profile) as dst:",
        "    dst.write(base, 1)",
        "    dst.write(mx, 2)",
        "    dst.write(direction, 3)",
        "    dst.set_band_description(1, 'base_m_min')",
        "    dst.set_band_description(2, 'max_m_min')",
        "    dst.set_band_description(3, 'dir_deg')",
        "print(f'Wrote {ros_path}')",
    ]
    if spotting:
        # r.spread -s needs raster maps for wind speed, fuel moisture, and
        # spotting distance; scalar values are not accepted. Reuse the constant
        # rasters already created for r.ros.
        lines += [
            "gs.run_command('r.spread', flags='s',",
            "  base_ros='base_ros', max_ros='max_ros', direction_ros='direction_ros',",
            f"  start='start', output='spread', lag={lag_min},",
            "  wind_speed='wind_ftmin', fuel_moisture='moist_1h',",
            "  spotting_distance='spotdist', overwrite=True)",
        ]
    else:
        lines += [
            "gs.run_command('r.spread',",
            "  base_ros='base_ros', max_ros='max_ros', direction_ros='direction_ros',",
            f"  start='start', output='spread', lag={lag_min}, overwrite=True)",
        ]
    lines += [
        "gs.run_command('r.out.gdal', input='spread', output=f'{out}/spread.tif',",
        "               format='GTiff', type='Float32', overwrite=True)",
        "print('GRASS ROS/spread complete')",
        "",
    ]
    return "\n".join(lines), params


def _run_one(grass: str, fire_dir: Path, max_lag_min: float) -> dict:
    runner = ROOT / "scripts" / "grass_fire_runner.py"
    cmd = [grass, "--tmp-location", "EPSG:5070", "--exec", sys.executable, str(runner),
           str(fire_dir), "--max-lag-min", str(max_lag_min)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
    return {"incident_c": fire_dir.name, "returncode": proc.returncode, "summary": tail[0],
            "stderr": (proc.stderr or "")[-500:] if proc.returncode else ""}


def run_per_fire(grass: str, fire_dirs: list[Path], *, workers: int, max_lag_min: float, execute: bool, cfg) -> int:
    """Run the per-fire GRASS engine for many fires in parallel processes."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not execute:
        for fd in fire_dirs:
            print(f"[dry-run] {grass} --tmp-location EPSG:5070 --exec python scripts/grass_fire_runner.py {fd}")
        return 0
    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_one, grass, fd, max_lag_min) for fd in fire_dirs]
        for n, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(f"[{n}/{len(fire_dirs)}] {r['incident_c']} rc={r['returncode']} {r['summary']} {r['stderr'][-200:]}", flush=True)
    out = cfg.path_for("outputs") / "grass" / "per_fire_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out, index=False)
    ok = sum(r["returncode"] == 0 for r in results)
    print(f"GRASS per-fire: {ok}/{len(results)} succeeded -> {out}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--fire-dir", default=None)
    parser.add_argument("--all", action="store_true", help="Process all fires under paths.processed/fires")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--waf", type=float, default=0.4, help="Scalar wind adjustment factor")
    parser.add_argument("--spotting", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--per-fire",
        action="store_true",
        help="Run scripts/grass_fire_runner.py once per fire: every r.ros snapshot and r.spread pair in one GRASS session",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-lag-min", type=float, default=4320.0)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    grass = str(cfg.grass.executable)
    if not shutil.which(grass):
        print(f"GRASS executable {grass!r} not found on PATH. Set ANISOFIRE_GRASS or grass.executable.")
        print("The generated runner is still useful on a machine with GRASS installed.")

    fire_dirs = []
    if args.all:
        base = cfg.path_for("processed") / "fires"
        fire_dirs = sorted([p for p in base.iterdir() if (p / "meta.json").exists()]) if base.exists() else []
    elif args.fire_dir:
        fire_dirs = [Path(args.fire_dir)]
    else:
        print("Pass --fire-dir or --all")
        return 2
    if not fire_dirs:
        print("No fire directories found")
        return 1

    if args.per_fire:
        return run_per_fire(grass, fire_dirs, workers=args.workers, max_lag_min=args.max_lag_min,
                            execute=args.execute, cfg=cfg)

    manifest = []
    for fire_dir in fire_dirs:
        lag = _lag_minutes(fire_dir, args.step)
        runner, params = build_runner(
            fire_dir,
            cfg,
            args.step,
            waf=args.waf,
            spotting=args.spotting,
            lag_minutes=lag,
        )
        runner_path = fire_dir / "grass" / "run_ros.py"
        runner_path.write_text(runner, encoding="utf-8")
        params["runner"] = str(runner_path)
        params["incident_c"] = fire_dir.name
        manifest.append(params)
        print(f"Wrote {runner_path}")

        if args.execute:
            command = [grass, "--tmp-location", "EPSG:5070", "--exec", sys.executable, str(runner_path)]
            print("Running:", " ".join(command))
            subprocess.run(command, check=True)
    (cfg.path_for("outputs") / "grass" / "ros_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (cfg.path_for("outputs") / "grass" / "ros_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
