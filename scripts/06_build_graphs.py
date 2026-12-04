"""Build H3 growth-pair graphs and leakage-free split manifests.

Outputs:
  * ``data/processed/graphs/<incident>/*.pt`` PyG Data objects
  * ``outputs/manifests/graph_manifest.csv`` paths + split labels
  * ``data/processed/graphs/norm_stats.json`` training-fold only statistics
  * ``outputs/manifests/split_report.json`` audit trail
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import dataset, split  # noqa: E402
from anisofire.config import load_config  # noqa: E402


def discover_fires(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return sorted(
        p
        for p in base.iterdir()
        if p.is_dir() and (p / "meta.json").exists() and (p / "snapshots.csv").exists()
    )


def fire_meta(fire_dir: Path) -> dict:
    meta = dataset.load_meta(fire_dir)
    incident = str(meta.get("incident_c") or fire_dir.name)
    lon = meta.get("lon")
    lat = meta.get("lat")
    if lon is None or lat is None:
        # Fall back to a coarse bbox center from the static raster.
        import rasterio
        from pyproj import Transformer

        with rasterio.open(fire_dir / "static.tif") as src:
            tr = src.transform
            cx = tr.c + tr.a * src.width / 2
            cy = tr.f + tr.e * src.height / 2
            to_wgs = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            lon, lat = to_wgs.transform(cx, cy)
    return {
        "incident_c": incident,
        "region": meta.get("region"),
        "year_first": meta.get("year_first"),
        "year_last": meta.get("year_last"),
        "lon": float(lon),
        "lat": float(lat),
        "snapshot_count": int(meta.get("snapshot_count") or 0),
    }


def _build_one(args_tuple):
    """Worker: build all graphs for one fire; returns (rows, meta, error)."""
    fire, config_path, out_dir, history = args_tuple
    cfg = load_config(config_path)
    meta = fire_meta(Path(fire))
    try:
        data_list = dataset.build_fire_graphs(
            Path(fire), cfg, save=True, out_dir=Path(out_dir) / meta["incident_c"], history=history
        )
    except Exception as exc:
        return [], meta, f"{exc.__class__.__name__}: {exc}"
    rows = []
    for data in data_list:
        stamp = pd.Timestamp(data.t0).strftime("%Y%m%dT%H%M")
        rows.append(
            {
                "incident_c": meta["incident_c"],
                "relpath": f"{meta['incident_c']}/{stamp}.pt",
                "t0": data.t0,
                "t1": data.t1,
                "dt_hours": float(data.dt_hours_value),
                "n_nodes": int(data.num_nodes),
                "n_candidates": int(data.target_mask.sum()),
                "n_new_burn": int((data.y * data.target_mask.float()).sum()),
                "spread_valid": bool(data.spread_valid[:1].any()) if hasattr(data, "spread_valid") else False,
                "year": int(pd.Timestamp(data.t0).year),
                "region": meta["region"],
                "lon": meta["lon"],
                "lat": meta["lat"],
            }
        )
    return rows, meta, None


def finalize(graph_df: pd.DataFrame, inc_df: pd.DataFrame, cfg, norm_out: Path, failed=None) -> int:
    """Leakage-free split by whole incident + training-fold norm stats."""
    split_df = split.assign_splits(inc_df, cfg)
    manifest = graph_df.drop(columns=["region"]).merge(
        split_df[["incident_c", "split", "protocol", "fold_year", "region"]],
        on="incident_c",
        how="left",
    )
    manifest = manifest.dropna(subset=["split"]).reset_index(drop=True)
    split.verify_manifest(manifest)
    manifest_path = cfg.path_for("outputs") / "manifests" / "graph_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    report = split.leakage_report(manifest)
    report["graph_samples"] = int(len(manifest))
    report["fires_built"] = int(manifest["incident_c"].nunique())
    report["fires_failed"] = failed or []
    report_path = cfg.path_for("outputs") / "manifests" / "split_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    train_paths = manifest.loc[manifest["split"] == "train", "path"].tolist()
    stats = dataset.compute_norm_stats(train_paths)
    norm_out.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_norm_stats(stats, norm_out)
    print(f"Wrote {manifest_path} ({len(manifest)} samples, {manifest['incident_c'].nunique()} fires)")
    print(f"Wrote {norm_out}")
    print(json.dumps({k: v for k, v in report.items() if k != "fires_failed"}, indent=2, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--fires-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--graphs-only", action="store_true",
                        help="Build graphs and write graph_rows.csv/incident_rows.csv; skip split (for shards)")
    parser.add_argument("--merge", nargs="+", default=None,
                        help="Graph root directories (each with graph_rows.csv) to merge into one manifest")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    out_dir = Path(args.out) if args.out else cfg.path_for("processed") / "graphs"

    if args.merge:
        g_parts, i_parts = [], []
        for root in args.merge:
            root = Path(root)
            g = pd.read_csv(root / "graph_rows.csv")
            g["path"] = [str(root / r) for r in g["relpath"]]
            g_parts.append(g)
            i_parts.append(pd.read_csv(root / "incident_rows.csv"))
        graph_df = pd.concat(g_parts, ignore_index=True)
        inc_df = pd.concat(i_parts, ignore_index=True).drop_duplicates(subset=["incident_c"]).reset_index(drop=True)
        print(f"Merged {len(graph_df)} samples / {len(inc_df)} incidents from {len(args.merge)} shard(s)")
        return finalize(graph_df, inc_df, cfg, out_dir / "norm_stats.json")

    fires_dir = Path(args.fires_dir) if args.fires_dir else cfg.path_for("processed") / "fires"
    fires = discover_fires(fires_dir)
    if args.limit:
        fires = fires[: int(args.limit)]
    if not fires:
        print(f"No fire directories under {fires_dir}. Run 05_build_cases.py first.")
        return 1
    print(f"Building graphs for {len(fires)} fire(s) with H3 res-{cfg.h3.resolution}, workers={args.workers}", flush=True)
    if args.dry_run:
        for fire in fires:
            print(f"  {fire.name}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    rows, incident_rows, failed = [], [], []
    jobs = [(str(f), str(ROOT / args.config), str(out_dir), args.history) for f in fires]
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_build_one, j) for j in jobs]
            results = []
            for n, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                print(f"  [{n}/{len(jobs)}] {r[1]['incident_c']}: {len(r[0])} sample(s) {r[2] or ''}", flush=True)
    else:
        results = []
        for j in jobs:
            r = _build_one(j)
            results.append(r)
            print(f"  {r[1]['incident_c']}: {len(r[0])} sample(s) {r[2] or ''}", flush=True)
    for r_rows, meta, err in results:
        incident_rows.append(meta)
        if err:
            failed.append({"incident_c": meta["incident_c"], "error": err})
        rows.extend(r_rows)

    if not rows:
        print("No graph samples built.")
        return 1
    graph_df = pd.DataFrame(rows)
    inc_df = pd.DataFrame(incident_rows).drop_duplicates(subset=["incident_c"]).reset_index(drop=True)
    graph_df.to_csv(out_dir / "graph_rows.csv", index=False)
    inc_df.to_csv(out_dir / "incident_rows.csv", index=False)
    (out_dir / "graph_failures.json").write_text(json.dumps(failed, indent=2))
    if args.graphs_only:
        print(f"Wrote {out_dir / 'graph_rows.csv'} ({len(graph_df)} samples); split deferred to --merge")
        return 0
    graph_df["path"] = [str(out_dir / r) for r in graph_df["relpath"]]
    return finalize(graph_df, inc_df, cfg, out_dir / "norm_stats.json", failed)


if __name__ == "__main__":
    raise SystemExit(main())
