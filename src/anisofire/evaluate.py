"""Evaluation, baseline comparison, bootstrap intervals, and QGIS exports.

All thresholds come from the validation fold stored in the checkpoint. The test
fold is evaluated once and never used to choose a threshold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from . import calibration, dataset, diagnostics, export, geo, metrics
from .config import Config
from .train import (
    NormalizedRasterDataset,
    load_graph_checkpoint,
    load_manifest,
    load_raster_checkpoint,
)

GRAPH_TAGS = [
    "anisofire_gat",
    "isotropic_gat",
    "no_physics",
    "no_wind",
    "no_slope",
    "no_ros",
    "no_history",
    "no_two_ring",
]

DISPLAY_NAMES = {
    "anisofire_gat": "AnisoFire-GAT",
    "isotropic_gat": "Isotropic GATv2",
    "no_physics": "AnisoFire-GAT (no physics bias)",
    "no_wind": "AnisoFire-GAT (no wind)",
    "no_slope": "AnisoFire-GAT (no slope)",
    "no_ros": "AnisoFire-GAT (no GRASS ROS)",
    "no_history": "AnisoFire-GAT (no history)",
    "no_two_ring": "AnisoFire-GAT (ring-1 only)",
    "unet": "2D U-Net",
    "convlstm": "ConvLSTM",
    "persistence": "Persistence (distance decay)",
    "grass_ros": "GRASS r.ros projected-ROS score",
    "grass_rspread": "GRASS r.ros + r.spread (Rothermel elliptical)",
}


def _tensor_np(x) -> np.ndarray:
    if x is None:
        return np.array([])
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _threshold_from_ckpt(ckpt: dict) -> float:
    t = ckpt.get("threshold", 0.5)
    if isinstance(t, dict):
        return float(t.get("threshold", 0.5))
    return float(t)


def _selected_metric_keys() -> list[str]:
    return [
        "n",
        "prevalence",
        "ap",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "iou",
        "brier",
        "predicted_cells",
        "observed_cells",
        "predicted_area_ratio",
        "ece" if False else "accuracy",
    ]


def evaluate_graph_model(
    cfg: Config,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    split: str = "test",
    max_fires: int | None = None,
    export_predictions: bool = True,
    boundary_max_fires: int = 40,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    df = manifest[manifest["split"] == split].reset_index(drop=True)
    if max_fires:
        df = df.iloc[: int(max_fires)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows for split {split!r}")

    model, ckpt = load_graph_checkpoint(checkpoint_path, device="cpu")
    threshold = _threshold_from_ckpt(ckpt)
    stats = ckpt["norm_stats"]
    ds = dataset.GraphDataset(df["path"].tolist(), stats=stats)

    per_fire: list[dict] = []
    pooled_y, pooled_p, pooled_mask = [], [], []
    output_frames = []
    for idx in range(len(ds)):
        data = ds[idx]
        with torch.no_grad():
            logits = model(data)
            p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        y = _tensor_np(data.y).reshape(-1)
        mask = _tensor_np(data.target_mask).reshape(-1).astype(bool)
        pooled_y.append(y)
        pooled_p.append(p)
        pooled_mask.append(mask)
        row = _per_fire_graph_row(data, p, y, mask, threshold)
        per_fire.append(row)

        if export_predictions and idx < boundary_max_fires:
            gdf = export.predictions_frame(data, p, threshold=threshold)
            output_frames.append(gdf)

    all_y = np.concatenate(pooled_y) if pooled_y else np.array([])
    all_p = np.concatenate(pooled_p) if pooled_p else np.array([])
    all_mask = np.concatenate(pooled_mask) if pooled_mask else np.array([], dtype=bool)
    pooled = metrics.binary_metrics(all_y, all_p, threshold=threshold, mask=all_mask)
    pooled.update(metrics.expected_calibration_error(all_y, all_p, mask=all_mask))
    pooled["residual_moran_i"] = _mean_valid([r["residual_moran_i"] for r in per_fire])
    pooled["residual_moran_p"] = _mean_valid([r["residual_moran_p"] for r in per_fire])
    pooled["hausdorff_m"] = _mean_valid([r["hausdorff_m"] for r in per_fire])
    pooled["chamfer_m"] = _mean_valid([r["chamfer_m"] for r in per_fire])

    fire_mean = metrics.mean_metrics(per_fire)
    ci = metrics.pooled_cluster_bootstrap(
        pooled_y, pooled_p, pooled_mask, [r["incident_c"] for r in per_fire], threshold,
        n_boot=int(cfg.eval.bootstrap_n), seed=int(cfg.project.seed),
    )

    result = {
        "model": ckpt.get("tag", "anisofire_gat"),
        "display_name": DISPLAY_NAMES.get(ckpt.get("tag", ""), ckpt.get("tag", "")),
        "model_kind": ckpt.get("model_kind", "anisofire_gat"),
        "split": split,
        "threshold": threshold,
        "threshold_source": "validation",
        "n_fires": len(per_fire),
        "metrics": pooled,
        "fire_mean": fire_mean,
        "bootstrap_ci": ci,
        "per_fire": per_fire,
        "checkpoint": str(checkpoint_path),
        "manifest": str(manifest_path),
    }
    _write_result(out_dir, ckpt.get("tag", "anisofire_gat"), result)
    pd.DataFrame(per_fire).to_csv(out_dir / f"per_fire_{ckpt.get('tag', 'model')}.csv", index=False)

    if output_frames:
        try:
            combined = pd.concat(output_frames, ignore_index=True)
            export.write_predictions(combined, out_dir / f"predictions_{ckpt.get('tag', 'model')}.gpkg")
        except Exception as exc:  # pragma: no cover - depends on GDAL
            print(f"Warning: could not write combined GeoPackage: {exc}")

    _plot_graph_diagnostics(out_dir, all_y, all_p, all_mask, per_fire, ckpt.get("tag", "model"))
    return result


def _per_fire_graph_row(data, p: np.ndarray, y: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    row = {
        "incident_c": getattr(data, "incident_c", ""),
        "t0": getattr(data, "t0", ""),
        "t1": getattr(data, "t1", ""),
        "dt_hours": float(getattr(data, "dt_hours_value", 0.0)),
    }
    m = metrics.binary_metrics(y, p, threshold=threshold, mask=mask)
    row.update(
        {
            k: m[k]
            for k in (
                "n",
                "prevalence",
                "ap",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "iou",
                "brier",
                "predicted_cells",
                "observed_cells",
                "predicted_area_ratio",
            )
        }
    )
    ece = metrics.expected_calibration_error(y, p, mask=mask)
    row["ece"] = ece["ece"]

    cells = list(getattr(data, "cell_ids", []))
    if cells:
        lon, lat = geo.cell_centers(cells)
        xy = np.column_stack(geo.project_lonlat(lon, lat))
        diag = diagnostics.residual_diagnostics(y, p, xy, mask=mask)
        row.update({k: diag[k] for k in ("residual_mean", "residual_abs_mean", "residual_moran_i", "residual_moran_p")})
        pred_cells = [c for c, pp, mm in zip(cells, p, mask) if mm and pp >= threshold]
        obs_cells = [c for c, yy, mm in zip(cells, y, mask) if mm and yy >= 0.5]
        b = metrics.boundary_metrics_from_cells(pred_cells, obs_cells)
        row.update({"hausdorff_m": b["hausdorff_m"], "chamfer_m": b["chamfer_m"]})
    return row


def _mean_valid(values: Iterable[float]) -> float:
    a = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.mean(a)) if a.size else float("nan")


def evaluate_raster_model(
    cfg: Config,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    split: str = "test",
    max_windows: int | None = None,
    pixel_size_m: float = 90.0,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    df = manifest[manifest["split"] == split].reset_index(drop=True)
    if max_windows:
        df = df.iloc[: int(max_windows)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows for split {split!r}")
    model, ckpt = load_raster_checkpoint(checkpoint_path, device="cpu")
    threshold = _threshold_from_ckpt(ckpt)
    stats = ckpt["channel_stats"]
    ds = NormalizedRasterDataset(df["path"].tolist(), stats["mean"], stats["std"])

    rows = []
    y_all, p_all, m_all = [], [], []
    with torch.no_grad():
        for idx in range(len(ds)):
            item = ds[idx]
            x = item["x"].unsqueeze(0)
            logits = model(x).squeeze(1)
            p = torch.sigmoid(logits).numpy().reshape(-1)
            y = item["y"].numpy().reshape(-1)
            mask = item["mask"].numpy().reshape(-1).astype(bool)
            y_all.append(y)
            p_all.append(p)
            m_all.append(mask)
            b = metrics.boundary_metrics_2d(
                (p.reshape(item["y"].shape) >= threshold) & item["mask"].numpy(),
                (item["y"].numpy() >= 0.5) & item["mask"].numpy(),
                pixel_size_m=pixel_size_m,
            )
            m = metrics.binary_metrics(y, p, threshold=threshold, mask=mask)
            row = {
                "incident_c": Path(df.iloc[idx]["path"]).parent.name,
                "path": df.iloc[idx]["path"],
                "dt_hours": float(item["dt_hours"]),
            }
            row.update({k: m[k] for k in ("n", "ap", "precision", "recall", "f1", "iou", "brier", "predicted_area_ratio")})
            row.update(b)
            rows.append(row)
    y = np.concatenate(y_all)
    p = np.concatenate(p_all)
    mask = np.concatenate(m_all)
    pooled = metrics.binary_metrics(y, p, threshold=threshold, mask=mask)
    pooled.update(metrics.expected_calibration_error(y, p, mask=mask))
    pooled["hausdorff_m"] = _mean_valid([r["hausdorff_m"] for r in rows])
    pooled["chamfer_m"] = _mean_valid([r["chamfer_m"] for r in rows])
    result = {
        "model": ckpt.get("tag", "raster"),
        "display_name": DISPLAY_NAMES.get(ckpt.get("tag", ""), ckpt.get("tag", "")),
        "model_kind": ckpt.get("model_kind", "raster"),
        "split": split,
        "threshold": threshold,
        "threshold_source": "validation",
        "n_fires": len(rows),
        "metrics": pooled,
        "fire_mean": metrics.mean_metrics(rows),
        "bootstrap_ci": metrics.pooled_cluster_bootstrap(
            y_all, p_all, m_all, [r["incident_c"] for r in rows], threshold,
            n_boot=int(cfg.eval.bootstrap_n), seed=int(cfg.project.seed),
        ),
        "per_fire": rows,
    }
    _write_result(out_dir, ckpt.get("tag", "raster"), result)
    pd.DataFrame(rows).to_csv(out_dir / f"per_fire_{ckpt.get('tag', 'raster')}.csv", index=False)
    return result


def evaluate_score_baselines(
    cfg: Config,
    manifest_path: str | Path,
    out_dir: str | Path,
    *,
    split: str = "test",
    max_fires: int | None = None,
) -> list[dict]:
    """Calibrate persistence and GRASS-ROS scores on val, then evaluate test."""
    manifest = load_manifest(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for key, tag in (
        ("persist_score", "persistence"),
        ("ros_score", "grass_ros"),
        ("spread_score", "grass_rspread"),
    ):
        val = manifest[manifest["split"] == "val"].reset_index(drop=True)
        test = manifest[manifest["split"] == split].reset_index(drop=True)
        if max_fires:
            val = val.iloc[: int(max_fires)].reset_index(drop=True)
            test = test.iloc[: int(max_fires)].reset_index(drop=True)
        if val.empty or test.empty:
            continue
        yv, pv, mv = _collect_score(val["path"].tolist(), key)
        calib = calibration.select_threshold(
            yv, pv, mask=mv, grid=cfg.eval.threshold_grid,
            area_ratio_range=tuple(cfg.eval.area_ratio_range),
        )
        ys_t, ps_t, ms_t, gs_t = _collect_score(test["path"].tolist(), key, per_sample=True)
        if not ys_t:
            continue
        yt, pt, mt = np.concatenate(ys_t), np.concatenate(ps_t), np.concatenate(ms_t)
        pooled = metrics.binary_metrics(yt, pt, threshold=calib["threshold"], mask=mt)
        pooled.update(metrics.expected_calibration_error(yt, pt, mask=mt))
        per_fire = _score_per_fire(test["path"].tolist(), key, calib["threshold"])
        pooled["residual_moran_i"] = _mean_valid([r["residual_moran_i"] for r in per_fire])
        pooled["hausdorff_m"] = _mean_valid([r["hausdorff_m"] for r in per_fire])
        pooled["chamfer_m"] = _mean_valid([r["chamfer_m"] for r in per_fire])
        result = {
            "model": tag,
            "display_name": DISPLAY_NAMES.get(tag, tag),
            "model_kind": "baseline",
            "split": split,
            "threshold": calib["threshold"],
            "threshold_source": "validation",
            "n_fires": len(per_fire),
            "metrics": pooled,
            "fire_mean": metrics.mean_metrics(per_fire),
            "bootstrap_ci": metrics.pooled_cluster_bootstrap(
                ys_t, ps_t, ms_t, gs_t, calib["threshold"],
                n_boot=int(cfg.eval.bootstrap_n), seed=int(cfg.project.seed),
            ),
            "per_fire": per_fire,
        }
        _write_result(out_dir, tag, result)
        results.append(result)
    return results


def _collect_score(paths: Sequence[str], key: str, per_sample: bool = False):
    ds = dataset.GraphDataset(paths, stats=None)
    ys, ps, ms, gs = [], [], [], []
    for i in range(len(ds)):
        data = ds[i]
        score = getattr(data, key, None)
        if score is None:
            continue
        ys.append(_tensor_np(data.y).reshape(-1))
        ps.append(_tensor_np(score).reshape(-1))
        ms.append(_tensor_np(data.target_mask).reshape(-1).astype(bool))
        gs.append(str(getattr(data, "incident_c", i)))
    if per_sample:
        return ys, ps, ms, gs
    if not ys:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ms)


def _score_per_fire(paths: Sequence[str], key: str, threshold: float) -> list[dict]:
    ds = dataset.GraphDataset(paths, stats=None)
    rows = []
    for i in range(len(ds)):
        data = ds[i]
        score = getattr(data, key, None)
        if score is None:
            continue
        p = _tensor_np(score).reshape(-1)
        y = _tensor_np(data.y).reshape(-1)
        mask = _tensor_np(data.target_mask).reshape(-1).astype(bool)
        row = {
            "incident_c": getattr(data, "incident_c", ""),
            "t0": getattr(data, "t0", ""),
            "t1": getattr(data, "t1", ""),
            "dt_hours": float(getattr(data, "dt_hours_value", 0.0)),
        }
        m = metrics.binary_metrics(y, p, threshold=threshold, mask=mask)
        row.update({k: m[k] for k in ("n", "ap", "precision", "recall", "f1", "iou", "brier", "predicted_area_ratio")})
        cells = list(getattr(data, "cell_ids", []))
        if cells:
            lon, lat = geo.cell_centers(cells)
            xy = np.column_stack(geo.project_lonlat(lon, lat))
            diag = diagnostics.residual_diagnostics(y, p, xy, mask=mask)
            row.update({k: diag[k] for k in ("residual_moran_i", "residual_moran_p")})
            pred_cells = [c for c, pp, mm in zip(cells, p, mask) if mm and pp >= threshold]
            obs_cells = [c for c, yy, mm in zip(cells, y, mask) if mm and yy >= 0.5]
            b = metrics.boundary_metrics_from_cells(pred_cells, obs_cells)
            row.update({"hausdorff_m": b["hausdorff_m"], "chamfer_m": b["chamfer_m"]})
        rows.append(row)
    return rows


def _write_result(out_dir: Path, tag: str, result: dict) -> None:
    export.write_metrics_json(result, out_dir / f"metrics_{tag}.json")


def collect_benchmark(out_dir: str | Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    rows = []
    for path in sorted(out_dir.glob("metrics_*.json")):
        with path.open("r", encoding="utf-8") as fh:
            res = json.load(fh)
        m = dict(res.get("metrics", {}))
        row = {
            "model": res.get("display_name") or DISPLAY_NAMES.get(res.get("model", ""), res.get("model", "")),
            "tag": res.get("model", path.stem.replace("metrics_", "")),
            "split": res.get("split", ""),
            "threshold": res.get("threshold", np.nan),
            "n_fires": res.get("n_fires", np.nan),
        }
        row.update(m)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        order = {v: i for i, v in enumerate(DISPLAY_NAMES.values())}
        df["_order"] = df["model"].map(lambda x: order.get(x, 999))
        df = df.sort_values(["_order", "model"]).drop(columns="_order")
        df.to_csv(out_dir / "benchmark.csv", index=False)
        (out_dir / "benchmark.md").write_text(_markdown_table(df), encoding="utf-8")
    return df


def _markdown_table(df: pd.DataFrame) -> str:
    cols = [
        c
        for c in (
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
        )
        if c in df.columns
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append(f"{v:.3f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _plot_graph_diagnostics(out_dir: Path, y, p, mask, per_fire, tag: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = out_dir.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    curve = metrics.pr_curve(y, p, mask=mask)
    if curve["recall"].size:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot(curve["recall"], curve["precision"], lw=1.6)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"PR curve: {DISPLAY_NAMES.get(tag, tag)}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(fig_dir / f"pr_{tag}.png", dpi=160)
        plt.close(fig)

    rel = diagnostics.calibration_diagnostics(y, p, mask=mask)
    c = rel["curve"]
    if len(c["mean_predicted"]):
        fig, ax = plt.subplots(figsize=(3.8, 3.6))
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.plot(c["mean_predicted"], c["fraction_positive"], marker="o", lw=1.4)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title(f"Reliability (ECE={rel['ece']:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(fig_dir / f"reliability_{tag}.png", dpi=160)
        plt.close(fig)

    vals = [r["residual_moran_i"] for r in per_fire if np.isfinite(r.get("residual_moran_i", np.nan))]
    if vals:
        fig, ax = plt.subplots(figsize=(4.0, 3.2))
        ax.hist(vals, bins=min(20, max(5, len(vals) // 2)))
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_xlabel("Residual Moran's I per fire")
        ax.set_ylabel("Fires")
        ax.set_title("Spatial autocorrelation of residuals")
        fig.tight_layout()
        fig.savefig(fig_dir / f"moran_{tag}.png", dpi=160)
        plt.close(fig)
