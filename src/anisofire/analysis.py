"""Post-hoc spatial-decision analyses (DAS 703 Lec. 1 Q5 "What if?", Lec. 2 fusion).

1. **Decision-level fusion** (Lecture 2 distinguishes pixel-, feature- and
   decision-level fusion). AnisoFire-GAT already performs *feature-level*
   fusion of optical, terrain, fuel, weather, and Rothermel layers. Here we add
   *decision-level* fusion: a two-input logistic stacker combining the GNN's
   logit with the classical GRASS ``r.spread`` arrival score, fitted on the
   validation fold only and evaluated once on test.

2. **Wind-rotation counterfactual** ("What if the forecast wind had come from
   another direction?"). For each test snapshot we rotate the interval wind by
   θ and recompute only the wind-dependent channels (node wind direction and
   alignment; edge wind alignment/crosswind and the physics bias). A model that
   has learned physically meaningful anisotropy should *rotate its predicted
   spread with the wind*; an isotropic model cannot.

   Downwind preference of a probability field p is
   ``D(p, w) = Σ p_i cos(β_i − w) / Σ p_i`` over candidate cells, where β_i
   is the front→cell spread bearing. The **rotation-following index**
   ``RFI = D(p_θ, w+θ) / D(p_0, w)`` is ≈1 when the forecast follows the
   wind and ≈0 when it ignores it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from . import calibration, dataset, metrics
from .config import Config
from .feature_layout import DYNAMIC_INDEX, EDGE_INDEX
from .train import load_graph_checkpoint, load_manifest


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _predict(model, data) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(data)).cpu().numpy().reshape(-1)


def _load_raw(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Decision-level fusion
# ---------------------------------------------------------------------------


def _collect_for_fusion(model, paths: Sequence[str], stats: dict):
    rows = []
    for path in paths:
        raw = _load_raw(path)
        spread = _np(getattr(raw, "spread_score", torch.zeros(raw.num_nodes))).reshape(-1)
        valid = bool(_np(getattr(raw, "spread_valid", torch.zeros(1, dtype=torch.bool))).reshape(-1)[:1].any())
        data = dataset.apply_norm(raw, stats)
        p = _predict(model, data)
        rows.append(
            {
                "y": _np(data.y).reshape(-1),
                "mask": _np(data.target_mask).reshape(-1).astype(bool),
                "p": p,
                "spread": spread,
                "valid": np.full(p.shape, float(valid)),
                "incident_c": getattr(raw, "incident_c", ""),
                "t0": getattr(raw, "t0", ""),
            }
        )
    return rows


def _design(r: dict) -> np.ndarray:
    return np.column_stack([_logit(r["p"]), r["spread"] * r["valid"], r["valid"]])


def decision_fusion(
    cfg: Config,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    split: str = "test",
    max_rows: int = 400_000,
) -> dict:
    from sklearn.linear_model import LogisticRegression

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man = load_manifest(manifest_path)
    model, ckpt = load_graph_checkpoint(checkpoint_path, device="cpu")
    model.eval()
    stats = ckpt["norm_stats"]
    tag = str(ckpt.get("tag", "anisofire_gat"))
    val = _collect_for_fusion(model, man[man["split"] == "val"]["path"].tolist(), stats)
    test = _collect_for_fusion(model, man[man["split"] == split]["path"].tolist(), stats)
    if not val or not test:
        raise ValueError("fusion needs non-empty val and test splits")

    Xv = np.concatenate([_design(r)[r["mask"]] for r in val])
    yv = np.concatenate([r["y"][r["mask"]] for r in val])
    rng = np.random.default_rng(int(cfg.project.seed))
    if len(yv) > max_rows:
        keep = rng.choice(len(yv), max_rows, replace=False)
        Xv, yv = Xv[keep], yv[keep]
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(Xv, (yv >= 0.5).astype(int))

    def fused(rs):
        return [clf.predict_proba(_design(r))[:, 1] for r in rs]

    pv = fused(val)
    calib = calibration.select_threshold(
        np.concatenate([r["y"] for r in val]),
        np.concatenate(pv),
        mask=np.concatenate([r["mask"] for r in val]),
        grid=cfg.eval.threshold_grid,
        area_ratio_range=tuple(cfg.eval.area_ratio_range),
    )
    thr = float(calib["threshold"])
    pt = fused(test)
    yt = np.concatenate([r["y"] for r in test])
    mt = np.concatenate([r["mask"] for r in test])
    pooled = metrics.binary_metrics(yt, np.concatenate(pt), threshold=thr, mask=mt)
    pooled.update(metrics.expected_calibration_error(yt, np.concatenate(pt), mask=mt))
    per_fire = []
    for r, p in zip(test, pt):
        m = metrics.binary_metrics(r["y"], p, threshold=thr, mask=r["mask"])
        per_fire.append({"incident_c": r["incident_c"], "t0": r["t0"], **{k: m[k] for k in ("n", "ap", "f1", "iou", "predicted_area_ratio")}})
    result = {
        "model": f"fusion_{tag}_rspread",
        "display_name": f"Decision fusion: {tag} + GRASS r.spread",
        "model_kind": "fusion",
        "split": split,
        "threshold": thr,
        "threshold_source": "validation",
        "n_fires": len(per_fire),
        "metrics": pooled,
        "fire_mean": metrics.mean_metrics(per_fire),
        "bootstrap_ci": metrics.pooled_cluster_bootstrap(
            [r["y"] for r in test], pt, [r["mask"] for r in test], [r["incident_c"] for r in test], thr,
            n_boot=int(cfg.eval.bootstrap_n), seed=int(cfg.project.seed),
        ),
        "stacker": {
            "features": ["logit_p_gnn", "spread_score", "spread_valid"],
            "coef": clf.coef_.reshape(-1).tolist(),
            "intercept": float(clf.intercept_[0]),
        },
        "per_fire": per_fire,
    }
    (out_dir / f"metrics_fusion_{tag}_rspread.json").write_text(json.dumps(result, indent=2, default=float))
    return result


# ---------------------------------------------------------------------------
# Wind-rotation counterfactual
# ---------------------------------------------------------------------------


def rotate_wind(raw, theta_deg: float):
    """Return a copy of a raw (unnormalized) graph with wind rotated by θ."""
    data = raw.clone()
    wf = float(getattr(raw, "wind_from_deg_value", 0.0)) + float(theta_deg)
    wt = (wf + 180.0) % 360.0
    sb = _np(raw.spread_bearing).astype(np.float64)
    x = data.x_dyn.clone()
    t = x.shape[1] - 1
    x[:, t, DYNAMIC_INDEX["wind_from_sin"]] = float(np.sin(np.deg2rad(wf)))
    x[:, t, DYNAMIC_INDEX["wind_from_cos"]] = float(np.cos(np.deg2rad(wf)))
    x[:, t, DYNAMIC_INDEX["wind_align"]] = torch.from_numpy(np.cos(np.deg2rad(sb - wt)).astype(np.float32))
    data.x_dyn = x

    ea = data.edge_attr.clone()
    b = np.rad2deg(np.arctan2(_np(ea[:, EDGE_INDEX["bearing_sin"]]), _np(ea[:, EDGE_INDEX["bearing_cos"]])))
    align = np.cos(np.deg2rad(b - wt)).astype(np.float32)
    cross = np.abs(np.sin(np.deg2rad(b - wt))).astype(np.float32)
    ea[:, EDGE_INDEX["wind_align"]] = torch.from_numpy(align)
    ea[:, EDGE_INDEX["crosswind"]] = torch.from_numpy(cross)
    data.edge_attr = ea
    steady = float(_np(raw.x_dyn[0, t, DYNAMIC_INDEX["wind_steadiness"]]))
    strength = dataset.wind_strength(float(getattr(raw, "wind_speed_value", 0.0)), steady)
    ep = data.edge_phys.clone()
    ep[:, 0] = torch.from_numpy(align * strength)
    ep[:, 1] = torch.from_numpy(cross * strength)
    data.edge_phys = ep
    data.wind_from_deg_value = wf
    return data


def downwind_preference(p: np.ndarray, spread_bearing: np.ndarray, wind_to: float, mask: np.ndarray) -> float:
    w = np.clip(p[mask], 0, None)
    if w.sum() <= 1e-9:
        return float("nan")
    return float(np.sum(w * np.cos(np.deg2rad(spread_bearing[mask] - wind_to))) / w.sum())


def wind_counterfactual(
    cfg: Config,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    split: str = "test",
    thetas: Sequence[float] = (90.0, 180.0, 270.0),
    min_wind_ms: float = 3.0,
) -> dict:
    """Rotate the interval wind and measure whether predictions rotate with it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man = load_manifest(manifest_path)
    model, ckpt = load_graph_checkpoint(checkpoint_path, device="cpu")
    model.eval()
    stats = ckpt["norm_stats"]
    tag = str(ckpt.get("tag", "model"))
    rows = []
    for path in man[man["split"] == split]["path"].tolist():
        raw = _load_raw(path)
        if not hasattr(raw, "spread_bearing"):
            continue
        speed = float(getattr(raw, "wind_speed_value", 0.0))
        if speed < min_wind_ms:
            continue  # direction is ill-defined in near-calm conditions
        mask = _np(raw.target_mask).astype(bool)
        y = _np(raw.y)
        sb = _np(raw.spread_bearing).astype(float)
        wt0 = (float(raw.wind_from_deg_value) + 180.0) % 360.0
        p0 = _predict(model, dataset.apply_norm(raw.clone(), stats))
        d0 = downwind_preference(p0, sb, wt0, mask)
        ap0 = metrics.binary_metrics(y, p0, mask=mask)["ap"]
        for th in thetas:
            pr = _predict(model, dataset.apply_norm(rotate_wind(raw, th), stats))
            wt = (wt0 + th) % 360.0
            rows.append(
                {
                    "incident_c": getattr(raw, "incident_c", ""),
                    "t0": getattr(raw, "t0", ""),
                    "theta": th,
                    "wind_speed_ms": speed,
                    "D_orig": d0,
                    "D_rot_vs_rotated_wind": downwind_preference(pr, sb, wt, mask),
                    "D_rot_vs_actual_wind": downwind_preference(pr, sb, wt0, mask),
                    "ap_orig": ap0,
                    "ap_rot": metrics.binary_metrics(y, pr, mask=mask)["ap"],
                    "mean_abs_dp": float(np.mean(np.abs(pr[mask] - p0[mask]))) if mask.any() else float("nan"),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"counterfactual_wind_{tag}.csv", index=False)
    summary: dict = {"model": tag, "n_snapshots": int(df[["incident_c", "t0"]].drop_duplicates().shape[0]) if len(df) else 0}
    if len(df):
        for th, g in df.groupby("theta"):
            d0 = g["D_orig"].mean()
            summary[f"theta_{int(th)}"] = {
                "D_orig": float(d0),
                "D_rot_vs_rotated_wind": float(g["D_rot_vs_rotated_wind"].mean()),
                "D_rot_vs_actual_wind": float(g["D_rot_vs_actual_wind"].mean()),
                "rotation_following_index": float(g["D_rot_vs_rotated_wind"].mean() / d0) if abs(d0) > 1e-6 else float("nan"),
                "ap_orig": float(g["ap_orig"].mean()),
                "ap_rot": float(g["ap_rot"].mean()),
                "mean_abs_dp": float(g["mean_abs_dp"].mean()),
            }
    (out_dir / f"counterfactual_wind_{tag}.json").write_text(json.dumps(summary, indent=2))
    return summary
