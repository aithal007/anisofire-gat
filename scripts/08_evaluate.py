"""Evaluate trained models on the held-out split and build the benchmark table.

The test split is evaluated once with the validation threshold stored in each
checkpoint. Baselines (persistence and GRASS-ROS scores) are calibrated on val
with the same rule.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire.config import load_config  # noqa: E402
from anisofire.evaluate import (  # noqa: E402
    collect_benchmark,
    evaluate_graph_model,
    evaluate_raster_model,
    evaluate_score_baselines,
)


def _inspect_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "path": str(path),
        "tag": ckpt.get("tag", path.stem),
        "model_kind": ckpt.get("model_kind", ""),
        "best_epoch": ckpt.get("best_epoch"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--raster-manifest", default=None)
    parser.add_argument("--checkpoints", default=None)
    parser.add_argument("--checkpoint", action="append", default=None, help="Explicit checkpoint path; repeatable")
    parser.add_argument("--models", default=None, help="Comma-separated tags to evaluate")
    parser.add_argument("--out", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-fires", type=int, default=None)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--no-predictions", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fusion", default=None, help="Tag of the graph checkpoint to fuse with GRASS r.spread (decision level)")
    parser.add_argument("--counterfactual", default=None, help="Comma-separated graph tags for the wind-rotation counterfactual")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.path_for("outputs") / "manifests" / "graph_manifest.csv"
    if not manifest_path.exists():
        print(f"Missing {manifest_path}; run 06_build_graphs.py first.")
        return 1
    out_dir = Path(args.out) if args.out else cfg.path_for("outputs") / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = Path(args.checkpoints) if args.checkpoints else cfg.path_for("outputs") / "models"

    paths = [Path(p) for p in (args.checkpoint or [])]
    if not paths:
        paths = sorted(checkpoints_dir.glob("*.pt"))
    if not paths:
        print(f"No checkpoints under {checkpoints_dir}; run 07_train.py first.")
        return 1
    wanted = {s.strip() for s in args.models.split(",")} if args.models else None
    items = []
    for path in paths:
        try:
            info = _inspect_checkpoint(path)
        except Exception as exc:
            print(f"  skip {path.name}: {exc}")
            continue
        if wanted and info["tag"] not in wanted and path.stem not in wanted:
            continue
        items.append(info)
    print(f"Evaluating {len(items)} checkpoint(s) on split={args.split}")
    if args.dry_run:
        for item in items:
            print(f"  {item['tag']} ({item['model_kind']}) {item['path']}")
        return 0

    results = []
    for item in items:
        print(f"\n=== {item['tag']} ===")
        try:
            if item["model_kind"] in ("unet", "convlstm", "raster"):
                raster_manifest = Path(args.raster_manifest) if args.raster_manifest else cfg.path_for("outputs") / "manifests" / "raster_manifest.csv"
                if not raster_manifest.exists():
                    print(f"  skip: missing {raster_manifest}")
                    continue
                res = evaluate_raster_model(
                    cfg, raster_manifest, item["path"], out_dir,
                    split=args.split, max_windows=args.max_fires,
                )
            else:
                res = evaluate_graph_model(
                    cfg, manifest_path, item["path"], out_dir,
                    split=args.split, max_fires=args.max_fires,
                    export_predictions=not args.no_predictions,
                )
            results.append(res)
        except Exception as exc:
            print(f"  FAILED: {exc.__class__.__name__}: {exc}")

    if not args.no_baselines:
        print("\n=== Baselines ===")
        baselines = evaluate_score_baselines(cfg, manifest_path, out_dir, split=args.split, max_fires=args.max_fires)
        results.extend(baselines)

    ckpt_by_tag = {item["tag"]: item["path"] for item in items}
    if args.fusion:
        from anisofire.analysis import decision_fusion

        path = ckpt_by_tag.get(args.fusion) or str(checkpoints_dir / f"{args.fusion}.pt")
        print(f"\n=== Decision-level fusion: {args.fusion} + GRASS r.spread ===")
        try:
            res = decision_fusion(cfg, manifest_path, path, out_dir, split=args.split)
            print(f"  AP={res['metrics']['ap']:.4f} F1={res['metrics']['f1']:.4f} coef={res['stacker']['coef']}")
        except Exception as exc:
            print(f"  fusion FAILED: {exc.__class__.__name__}: {exc}")
    if args.counterfactual:
        from anisofire.analysis import wind_counterfactual

        for tag in [t.strip() for t in args.counterfactual.split(",") if t.strip()]:
            path = ckpt_by_tag.get(tag) or str(checkpoints_dir / f"{tag}.pt")
            print(f"\n=== Wind-rotation counterfactual: {tag} ===")
            try:
                summ = wind_counterfactual(cfg, manifest_path, path, out_dir, split=args.split)
                print(json.dumps(summ, indent=2))
            except Exception as exc:
                print(f"  counterfactual FAILED: {exc.__class__.__name__}: {exc}")

    benchmark = collect_benchmark(out_dir)
    if not benchmark.empty:
        print("\nBenchmark")
        print(benchmark.to_string(index=False))
    (out_dir / "evaluation_summary.json").write_text(
        json.dumps({"split": args.split, "n_results": len(results)}, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {out_dir / 'benchmark.csv'} and benchmark.md")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
