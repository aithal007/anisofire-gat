"""Build fixed-size raster windows for the U-Net / ConvLSTM baselines.

The raster baselines see the same growth pairs as the graph models, but on the
90 m square grid (Lec. 3: regular square tessellation) instead of H3 hexagons.
Each window is ``--size`` × ``--size`` cells centred on the fire raster.

Modes mirror ``06_build_graphs.py``:

* default: build samples under ``--out`` and write ``raster_rows.csv`` (relative paths).
* ``--merge ROOT [ROOT ...] --graph-manifest M``: merge shard rows and attach each
  incident's split from the graph manifest (the split is decided once, by incident).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import dataset  # noqa: E402
from anisofire.config import load_config  # noqa: E402


def _one(job):
    fire_dir, config_path, out_dir, size = job
    cfg = load_config(config_path)
    fire_dir = Path(fire_dir)
    incident = str(dataset.load_meta(fire_dir).get("incident_c") or fire_dir.name)
    try:
        paths = dataset.build_raster_samples(fire_dir, cfg, size=size, save=True, out_dir=Path(out_dir) / incident)
    except Exception as exc:
        return incident, [], f"{exc.__class__.__name__}: {exc}"
    return incident, [f"{incident}/{Path(p).name}" for p in paths], None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fires-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--merge", nargs="+", default=None)
    ap.add_argument("--graph-manifest", default=None)
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)

    if args.merge:
        parts = []
        for root in args.merge:
            root = Path(root)
            if not (root / "raster_rows.csv").exists():
                continue
            df = pd.read_csv(root / "raster_rows.csv")
            df["path"] = [str(root / r) for r in df["relpath"]]
            parts.append(df)
        rows = pd.concat(parts, ignore_index=True)
        gm = pd.read_csv(args.graph_manifest or cfg.path_for("outputs") / "manifests" / "graph_manifest.csv")
        splits = gm.drop_duplicates("incident_c").set_index("incident_c")["split"]
        rows["split"] = rows["incident_c"].map(splits)
        rows = rows.dropna(subset=["split"]).reset_index(drop=True)
        out = cfg.path_for("outputs") / "manifests" / "raster_manifest.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out, index=False)
        print(f"Wrote {out} ({len(rows)} windows; {rows['split'].value_counts().to_dict()})")
        return 0

    fires_dir = Path(args.fires_dir) if args.fires_dir else cfg.path_for("processed") / "fires"
    out_dir = Path(args.out) if args.out else cfg.path_for("processed") / "raster"
    out_dir.mkdir(parents=True, exist_ok=True)
    fires = sorted(p for p in fires_dir.iterdir() if (p / "meta.json").exists())
    jobs = [(str(f), str(ROOT / args.config), str(out_dir), args.size) for f in fires]
    rows, failed = [], []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for n, fut in enumerate(as_completed([pool.submit(_one, j) for j in jobs]), 1):
            inc, rel, err = fut.result()
            rows.extend({"incident_c": inc, "relpath": r} for r in rel)
            if err:
                failed.append({"incident_c": inc, "error": err})
            print(f"  [{n}/{len(jobs)}] {inc}: {len(rel)} window(s) {err or ''}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "raster_rows.csv", index=False)
    print(f"Wrote {out_dir / 'raster_rows.csv'} ({len(rows)} windows, {len(failed)} failed)")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
