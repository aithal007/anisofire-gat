"""Train graph models and optional raster baselines.

Examples
--------
    python scripts/07_train.py --model anisofire_gat
    python scripts/07_train.py --all
    python scripts/07_train.py --model unet --raster-manifest outputs/manifests/raster_manifest.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire.config import load_config  # noqa: E402
from anisofire.train import load_manifest, train_graph_model, train_raster_model  # noqa: E402

GRAPH_MODELS = [
    "anisofire_gat",
    "isotropic_gat",
    "no_physics",
    "no_wind",
    "no_slope",
    "no_ros",
    "no_history",
    "no_two_ring",
]
RASTER_MODELS = ["unet", "convlstm"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--raster-manifest", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--model", default="anisofire_gat")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--tag", default=None, help="checkpoint name (default: model name)")
    parser.add_argument("--train-frac", type=float, default=None, help="fraction of training fires (few-shot)")
    parser.add_argument("--init-from", default=None, help="warm-start checkpoint (e.g. SSL encoder)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.path_for("outputs") / "manifests" / "graph_manifest.csv"
    if not manifest_path.exists():
        print(f"Missing {manifest_path}; run 06_build_graphs.py first.")
        return 1
    manifest = load_manifest(manifest_path)
    counts = manifest.groupby("split").size().to_dict()
    print(f"Manifest: {manifest_path} ({len(manifest)} samples, {manifest['incident_c'].nunique()} fires)")
    print(f"Split counts: {counts}")
    if args.dry_run:
        return 0
    if "train" not in counts or "val" not in counts:
        print("Need train and val samples.")
        return 1

    out_dir = Path(args.out) if args.out else cfg.path_for("outputs") / "models"
    summaries = []
    models = GRAPH_MODELS if args.all else [args.model]
    for model in models:
        if model in RASTER_MODELS:
            continue
        print(f"\n=== Training {model} ===")
        summary = train_graph_model(
            cfg,
            manifest_path,
            out_dir,
            kind=model,
            tag=args.tag or model,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            max_train=args.max_train,
            max_val=args.max_val,
            train_frac=args.train_frac,
            init_from=args.init_from,
        )
        summaries.append(summary)

    if args.model in RASTER_MODELS or args.raster_manifest:
        raster_manifest = Path(args.raster_manifest) if args.raster_manifest else cfg.path_for("outputs") / "manifests" / "raster_manifest.csv"
        if not raster_manifest.exists():
            print(f"Skipping raster baseline: missing {raster_manifest}")
        else:
            raster_models = RASTER_MODELS if args.all or args.model == "all" else [args.model]
            for model in raster_models:
                if model not in RASTER_MODELS:
                    continue
                print(f"\n=== Training {model} ===")
                summaries.append(
                    train_raster_model(
                        cfg,
                        raster_manifest,
                        out_dir,
                        kind=model,
                        tag=model,
                        epochs=args.epochs,
                        lr=args.lr,
                        batch_size=args.batch_size,
                        seed=args.seed,
                        device=args.device,
                        max_train=args.max_train,
                        max_val=args.max_val,
                    )
                )

    summary_path = out_dir / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    for s in summaries:
        print(f"  {s['tag']}: best_epoch={s['best_epoch']} AP={s['val_metrics'].get('ap'):.4f} F1={s['val_metrics'].get('f1'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
