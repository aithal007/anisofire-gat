"""Export test predictions as a QGIS-ready GeoPackage plus style files."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import dataset, export  # noqa: E402
from anisofire.config import load_config  # noqa: E402
from anisofire.train import load_graph_checkpoint, load_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-fires", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.path_for("outputs") / "manifests" / "graph_manifest.csv"
    checkpoint = Path(args.checkpoint) if args.checkpoint else cfg.path_for("outputs") / "models" / "anisofire_gat.pt"
    if not manifest_path.exists():
        print(f"Missing {manifest_path}")
        return 1
    if not checkpoint.exists():
        print(f"Missing {checkpoint}; run 07_train.py first.")
        return 1
    out_dir = Path(args.out) if args.out else cfg.path_for("qgis")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path)
    df = manifest[manifest["split"] == args.split].reset_index(drop=True)
    if args.max_fires:
        df = df.iloc[: int(args.max_fires)].reset_index(drop=True)
    if df.empty:
        print(f"No rows for split {args.split}")
        return 1
    model, ckpt = load_graph_checkpoint(checkpoint, device="cpu")
    threshold = float(ckpt["threshold"]["threshold"] if isinstance(ckpt["threshold"], dict) else ckpt["threshold"])
    ds = dataset.GraphDataset(df["path"].tolist(), stats=ckpt["norm_stats"])

    frames = []
    for i in range(len(ds)):
        data = ds[i]
        with torch.no_grad():
            p = torch.sigmoid(model(data)).cpu().numpy()
        frames.append(export.predictions_frame(data, p, threshold=threshold))
        print(f"  {getattr(data, 'incident_c', i)} {getattr(data, 't0', '')}: {len(p)} cells")
    gdf = pd.concat(frames, ignore_index=True)
    gpkg = out_dir / f"predictions_{ckpt.get('tag', 'model')}_{args.split}.gpkg"
    csv = out_dir / f"predictions_{ckpt.get('tag', 'model')}_{args.split}.csv"
    export.write_predictions(gdf, gpkg)
    export.write_predictions(gdf, csv)
    print(f"Wrote {gpkg} ({len(gdf)} rows)")

    qml_dir = ROOT / "qgis"
    copied = []
    for name in ("anisofire_cells.qml", "anisofire_residual.qml"):
        src = qml_dir / name
        if src.exists():
            dst = out_dir / name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    manifest_out = {
        "geopackage": str(gpkg),
        "csv": str(csv),
        "rows": int(len(gdf)),
        "threshold": threshold,
        "split": args.split,
        "style_files": copied,
        "fields": list(gdf.columns),
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'export_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
