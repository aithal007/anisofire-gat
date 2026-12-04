"""Training loops for graph models and raster baselines.

The graph path is the primary model. Raster training is provided so that the
U-Net and ConvLSTM baselines are trained and calibrated with the same split
manifest, loss family, and threshold rule as the graph models.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from . import calibration, dataset, losses, metrics
from .config import Config
from .models.anisofire_gat import AnisoFireGAT
from .models.convlstm import ConvLSTMSegmenter
from .models.unet import UNet

GRAPH_EXCLUDE_KEYS = ["cell_ids", "incident_c", "t0", "t1", "bbox", "dt_hours_value"]


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(name: str | None = "auto") -> torch.device:
    if name is None or str(name).lower() in ("auto", ""):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(name))


def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    for col in ("incident_c", "split", "path"):
        if col not in df.columns:
            raise ValueError(f"Manifest {path} missing column {col!r}")
    base = path.parent
    resolved = []
    for value in df["path"]:
        p = Path(str(value))
        if p.is_absolute():
            resolved.append(p)
        else:
            candidates = [base / p, Path.cwd() / p]
            if base.parent != base:
                candidates.append(base.parent / p)
            found = next((c for c in candidates if c.exists()), candidates[0])
            resolved.append(found)
    df["path"] = [str(p) for p in resolved]
    return df


def _graph_model_kwargs(
    cfg: Config,
    kind: str,
    dims: dict[str, int],
    *,
    overrides: dict | None = None,
) -> dict:
    m = cfg.model
    bias = m.get("physics_bias", {})
    if hasattr(bias, "as_dict"):
        bias = bias.as_dict()
    kwargs = dict(
        static_dim=int(dims["static_dim"]),
        dynamic_dim=int(dims["dynamic_dim"]),
        edge_dim=int(dims["edge_dim"]),
        phys_dim=int(dims.get("phys_dim", 5)),
        hidden_dim=int(m.hidden_dim),
        heads=int(m.heads),
        layers=int(m.layers),
        dropout=float(m.dropout),
        fuel_embedding_dim=int(m.fuel_embedding_dim),
        gru_layers=int(m.gru_layers),
        physics_bias=bias,
        use_physics=bool(m.get("use_physics", True)),
        use_wind_features=bool(m.get("use_wind_features", True)),
        use_slope_features=True,
        use_ros_features=True,
        use_history=True,
        use_two_ring=True,
    )
    kind = str(kind).lower()
    flags = {
        "no_physics": {"use_physics": False},
        "no_wind": {"use_wind_features": False},
        "no_slope": {"use_slope_features": False},
        "no_ros": {"use_ros_features": False},
        "no_history": {"use_history": False},
        "no_two_ring": {"use_two_ring": False},
        "isotropic_gat": {"use_physics": False, "use_two_ring": False},
    }
    if kind in flags:
        kwargs.update(flags[kind])
    elif kind != "anisofire_gat":
        raise ValueError(f"Unknown graph model kind: {kind}")
    if bool(m.get("learnable_bias", False)):
        kwargs["learnable_bias"] = True
    if overrides:
        kwargs.update(overrides)
    return kwargs


def _graph_dims(paths: Sequence[str | Path]) -> dict[str, int]:
    if not paths:
        raise ValueError("No graph files")
    data = dataset.load_graph(paths[0])
    edge_dim = int(data.edge_attr.size(-1))
    phys_dim = int(data.edge_phys.size(-1)) if hasattr(data, "edge_phys") else 5
    return {
        "static_dim": int(data.x_static.size(-1)),
        "dynamic_dim": int(data.x_dyn.size(-1)),
        "edge_dim": edge_dim,
        "phys_dim": phys_dim,
    }


def _graph_loader(
    ds,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
):
    return DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        exclude_keys=GRAPH_EXCLUDE_KEYS,
    )


def _collect_graph_predictions(model, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, ys, masks = [], [], []
    with torch.no_grad():
        for batch in loader:
            device = next(model.parameters()).device
            batch = batch.to(device)
            logits = model(batch)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            ys.append(batch.y.detach().cpu().numpy())
            masks.append(batch.target_mask.detach().cpu().numpy().astype(bool))
    if not probs:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    # Order is (y_true, y_prob, mask) to match every caller and metrics.binary_metrics.
    return (
        np.concatenate(ys).reshape(-1),
        np.concatenate(probs).reshape(-1),
        np.concatenate(masks).reshape(-1),
    )


def _train_one_epoch_graph(model, loader, optimizer, loss_fn, device, grad_clip: float) -> float:
    model.train()
    total = 0.0
    n_batches = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch, return_aux=True)
        loss = loss_fn(
            out["logits"],
            batch.y,
            mask=batch.target_mask,
            aux_ros=out.get("aux_ros"),
            ros_target=getattr(batch, "ros_target", None),
            ros_valid=getattr(batch, "ros_valid", None),
        )
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        total += float(loss.detach().cpu())
        n_batches += 1
    return total / max(n_batches, 1)


def train_graph_model(
    cfg: Config,
    manifest_path: str | Path,
    out_dir: str | Path,
    *,
    kind: str = "anisofire_gat",
    tag: str | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    max_train: int | None = None,
    max_val: int | None = None,
    overrides: dict | None = None,
    train_frac: float | None = None,
    init_from: str | Path | None = None,
) -> dict:
    """Train and validate one graph model, returning a checkpoint summary.

    ``train_frac`` keeps that fraction of training *incidents* (whole fires, so
    the few-shot subsets never split a fire). ``init_from`` warm-starts every
    matching weight from a checkpoint, e.g. a self-supervised encoder from
    ``ssl.pretrain_graph_encoder``; its normalization statistics are reused.
    """
    manifest = load_manifest(manifest_path)
    full_train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    train_df = full_train_df
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    if max_train:
        train_df = train_df.iloc[: int(max_train)].reset_index(drop=True)
    if max_val:
        val_df = val_df.iloc[: int(max_val)].reset_index(drop=True)
    run_seed = int(seed if seed is not None else cfg.project.seed)
    if train_frac is not None and 0 < float(train_frac) < 1:
        fires = np.sort(train_df["incident_c"].unique())
        rng = np.random.default_rng(run_seed)
        keep = set(rng.choice(fires, size=max(1, int(round(len(fires) * float(train_frac)))), replace=False))
        train_df = train_df[train_df["incident_c"].isin(keep)].reset_index(drop=True)
        print(f"[{tag or kind}] few-shot: {len(keep)}/{len(fires)} training fires, {len(train_df)} snapshots")
    if train_df.empty or val_df.empty:
        raise ValueError("Need non-empty train and val splits")

    set_seed(run_seed)
    dev = resolve_device(device or cfg.train.get("device", "auto"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or kind

    init_ckpt = torch.load(init_from, map_location="cpu", weights_only=False) if init_from else None
    if init_ckpt is not None and init_ckpt.get("norm_stats") is not None:
        stats = init_ckpt["norm_stats"]
    else:
        # Input statistics need no labels, so the full training split is used
        # even for few-shot runs; only the labelled fires are subsampled.
        stats = dataset.compute_norm_stats(full_train_df["path"].tolist())
    dataset.save_norm_stats(stats, out_dir / f"norm_stats_{tag}.json" if train_frac or init_from else out_dir / "norm_stats.json")

    train_ds = dataset.GraphDataset(train_df["path"].tolist(), stats=stats)
    val_ds = dataset.GraphDataset(val_df["path"].tolist(), stats=stats)
    bs = int(batch_size if batch_size is not None else cfg.train.batch_size)
    train_loader = _graph_loader(train_ds, batch_size=bs, shuffle=True, num_workers=int(cfg.train.num_workers))
    val_loader = _graph_loader(val_ds, batch_size=bs, shuffle=False, num_workers=int(cfg.train.num_workers))

    dims = _graph_dims(train_df["path"].tolist())
    model_kwargs = _graph_model_kwargs(cfg, kind, dims, overrides=overrides)
    model = AnisoFireGAT(**model_kwargs).to(dev)
    if init_ckpt is not None:
        own = model.state_dict()
        src = {k: v for k, v in init_ckpt["model_state"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(src, strict=False)
        print(f"[{tag}] warm start: {len(src)}/{len(own)} tensors from {init_from}")
    loss_fn = losses.loss_from_config(
        cfg,
        aux_ros_weight=0.0 if not model_kwargs.get("use_ros_features", True) else float(cfg.model.get("aux_ros_weight", 0.1)),
    )

    opt = AdamW(model.parameters(), lr=float(lr if lr is not None else cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    scheduler = ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=max(2, int(cfg.train.patience) // 3),
    )

    n_epochs = int(epochs if epochs is not None else cfg.train.epochs)
    patience = int(cfg.train.patience)
    best_score = -float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    history: list[dict] = []

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch_graph(
            model, train_loader, opt, loss_fn, dev, float(cfg.train.grad_clip)
        )
        y_val, p_val, m_val = _collect_graph_predictions(model, val_loader)
        base = metrics.binary_metrics(y_val, p_val, threshold=0.5, mask=m_val)
        calib = calibration.select_threshold(
            y_val,
            p_val,
            mask=m_val,
            grid=cfg.eval.threshold_grid,
            area_ratio_range=tuple(cfg.eval.area_ratio_range),
        )
        val_metrics = metrics.binary_metrics(
            y_val, p_val, threshold=calib["threshold"], mask=m_val
        )
        score = float(val_metrics["ap"]) if np.isfinite(val_metrics["ap"]) else float(val_metrics["f1"])
        scheduler.step(score)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_ap": val_metrics["ap"],
            "val_f1": val_metrics["f1"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_area_ratio": val_metrics["predicted_area_ratio"],
            "threshold": calib["threshold"],
            "threshold_feasible": calib["feasible"],
            "lr": float(opt.param_groups[0]["lr"]),
            "seconds": time.time() - t0,
        }
        history.append(row)
        print(
            f"[{tag}] epoch {epoch:03d} loss={train_loss:.4f} "
            f"val_AP={row['val_ap']:.4f} F1={row['val_f1']:.4f} "
            f"IoU={row['val_iou']:.4f} ratio={row['val_area_ratio']:.2f} "
            f"thr={row['threshold']:.2f}"
        )

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{tag}] early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, p_val, m_val = _collect_graph_predictions(model, val_loader)
    best_calib = calibration.select_threshold(
        y_val,
        p_val,
        mask=m_val,
        grid=cfg.eval.threshold_grid,
        area_ratio_range=tuple(cfg.eval.area_ratio_range),
    )
    val_metrics = metrics.binary_metrics(
        y_val, p_val, threshold=best_calib["threshold"], mask=m_val
    )

    learned_bias = None
    if model_kwargs.get("learnable_bias"):
        names = ("wind_align", "crosswind", "upslope_align", "barrier", "ring2")
        learned_bias = [
            {"layer": i, "scale": float(layer.physics_scale.detach().cpu()),
             **{n: float(v) for n, v in zip(names, layer.physics_bias.detach().cpu().tolist())}}
            for i, layer in enumerate(model.layers)
        ]
        for row in learned_bias:
            print(f"[{tag}] learned bias {row}")

    checkpoint = {
        "model_kind": kind,
        "model_kwargs": model_kwargs,
        "model_state": model.state_dict(),
        "norm_stats": stats,
        "learned_bias": learned_bias,
        "threshold": {
            "threshold": best_calib["threshold"],
            "feasible": best_calib["feasible"],
            "area_ratio_range": list(cfg.eval.area_ratio_range),
            "grid": list(cfg.eval.threshold_grid),
            "validation_metrics": val_metrics,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "seed": run_seed,
        "manifest": str(manifest_path),
        "feature_dims": dims,
        "model_config": cfg.model.as_dict(),
        "train_config": cfg.train.as_dict(),
        "eval_config": cfg.eval.as_dict(),
        "tag": tag,
        "git_commit": "not-a-git-repo",
        "train_frac": float(train_frac) if train_frac else 1.0,
        "train_fires": int(train_df["incident_c"].nunique()),
        "init_from": str(init_from) if init_from else None,
    }
    ckpt_path = out_dir / f"{tag}.pt"
    torch.save(checkpoint, ckpt_path)
    pd.DataFrame(history).to_csv(out_dir / f"{tag}_history.csv", index=False)
    with (out_dir / f"{tag}_val_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(val_metrics, fh, indent=2)

    return {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "threshold": best_calib["threshold"],
        "val_metrics": val_metrics,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Raster baselines
# ---------------------------------------------------------------------------
class NormalizedRasterDataset(torch.utils.data.Dataset):
    def __init__(self, paths: Sequence[str | Path], mean: np.ndarray, std: np.ndarray):
        self.paths = [str(p) for p in paths]
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with np.load(self.paths[idx]) as z:
            x = (z["x"].astype(np.float32) - self.mean) / np.maximum(self.std, 1e-6)
            return {
                "x": torch.from_numpy(x),
                "y": torch.from_numpy(z["y"].astype(np.float32)),
                "mask": torch.from_numpy(z["mask"].astype(bool)),
                "dt_hours": torch.tensor(float(z["dt_hours"])),
            }


def raster_channel_stats(paths: Sequence[str | Path], max_files: int | None = None) -> dict:
    paths = list(paths)
    if max_files:
        paths = paths[: int(max_files)]
    if not paths:
        raise ValueError("No raster samples")
    total = total_sq = None
    count = 0
    for path in paths:
        with np.load(path) as z:
            x = z["x"].astype(np.float64)
        if total is None:
            total = np.zeros(x.shape[0], dtype=np.float64)
            total_sq = np.zeros(x.shape[0], dtype=np.float64)
        total += x.reshape(x.shape[0], -1).sum(axis=1)
        total_sq += (x.reshape(x.shape[0], -1) ** 2).sum(axis=1)
        count += x.shape[1] * x.shape[2]
    mean = total / max(count, 1)
    var = np.maximum(total_sq / max(count, 1) - mean**2, 1e-12)
    return {"mean": mean.tolist(), "std": np.sqrt(var).tolist(), "n_files": len(paths)}


def _train_one_epoch_raster(model, loader, optimizer, loss_fn, device, grad_clip: float) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).squeeze(1)
        loss = loss_fn(logits, y, mask=mask)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        total += float(loss.detach().cpu())
        n += 1
    return total / max(n, 1)


def _collect_raster_predictions(model, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, ys, masks = [], [], []
    with torch.no_grad():
        for batch in loader:
            device = next(model.parameters()).device
            logits = model(batch["x"].to(device)).squeeze(1)
            probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
            ys.append(batch["y"].numpy().reshape(-1))
            masks.append(batch["mask"].numpy().reshape(-1).astype(bool))
    if not probs:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    # Order is (y_true, y_prob, mask) to match every caller and metrics.binary_metrics.
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(masks)


def train_raster_model(
    cfg: Config,
    manifest_path: str | Path,
    out_dir: str | Path,
    *,
    kind: str = "unet",
    tag: str | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    device: str | None = None,
    max_train: int | None = None,
    max_val: int | None = None,
) -> dict:
    manifest = load_manifest(manifest_path)
    train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    if max_train:
        train_df = train_df.iloc[: int(max_train)].reset_index(drop=True)
    if max_val:
        val_df = val_df.iloc[: int(max_val)].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("Need non-empty train and val splits")

    run_seed = int(seed if seed is not None else cfg.project.seed)
    set_seed(run_seed)
    dev = resolve_device(device or cfg.train.get("device", "auto"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or kind

    stats = raster_channel_stats(train_df["path"].tolist(), max_files=min(len(train_df), 40))
    with (out_dir / f"{tag}_channel_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    train_ds = NormalizedRasterDataset(train_df["path"].tolist(), stats["mean"], stats["std"])
    val_ds = NormalizedRasterDataset(val_df["path"].tolist(), stats["mean"], stats["std"])
    bs = int(batch_size if batch_size is not None else cfg.train.batch_size)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    first = train_ds[0]["x"]
    in_channels = int(first.shape[0])

    if kind == "unet":
        model = UNet(in_channels, base_channels=32, depth=4)
        model_kwargs = {"in_channels": in_channels, "base_channels": 32, "depth": 4}
    elif kind == "convlstm":
        model = ConvLSTMSegmenter(
            in_channels,
            static_channels=9,
            weather_channels=5,
            ros_channels=3,
            hidden_channels=32,
            num_layers=2,
        )
        model_kwargs = {
            "in_channels": in_channels,
            "static_channels": 9,
            "weather_channels": 5,
            "ros_channels": 3,
            "hidden_channels": 32,
            "num_layers": 2,
        }
    else:
        raise ValueError(f"Unknown raster model kind: {kind}")
    model = model.to(dev)
    loss_fn = losses.loss_from_config(cfg, aux_ros_weight=0.0)
    opt = AdamW(model.parameters(), lr=float(lr if lr is not None else cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    scheduler = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=max(2, int(cfg.train.patience) // 3))
    n_epochs = int(epochs if epochs is not None else cfg.train.epochs)
    patience = int(cfg.train.patience)
    best_score = -float("inf")
    best_state = None
    best_epoch = -1
    bad = 0
    history: list[dict] = []

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch_raster(model, train_loader, opt, loss_fn, dev, float(cfg.train.grad_clip))
        y_val, p_val, m_val = _collect_raster_predictions(model, val_loader)
        calib = calibration.select_threshold(
            y_val, p_val, mask=m_val, grid=cfg.eval.threshold_grid,
            area_ratio_range=tuple(cfg.eval.area_ratio_range),
        )
        val_metrics = metrics.binary_metrics(y_val, p_val, threshold=calib["threshold"], mask=m_val)
        score = float(val_metrics["ap"]) if np.isfinite(val_metrics["ap"]) else float(val_metrics["f1"])
        scheduler.step(score)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_ap": val_metrics["ap"],
            "val_f1": val_metrics["f1"],
            "val_iou": val_metrics["iou"],
            "val_area_ratio": val_metrics["predicted_area_ratio"],
            "threshold": calib["threshold"],
            "threshold_feasible": calib["feasible"],
            "lr": float(opt.param_groups[0]["lr"]),
            "seconds": time.time() - t0,
        }
        history.append(row)
        print(f"[{tag}] epoch {epoch:03d} loss={train_loss:.4f} val_AP={row['val_ap']:.4f} F1={row['val_f1']:.4f}")
        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, p_val, m_val = _collect_raster_predictions(model, val_loader)
    best_calib = calibration.select_threshold(
        y_val, p_val, mask=m_val, grid=cfg.eval.threshold_grid,
        area_ratio_range=tuple(cfg.eval.area_ratio_range),
    )
    val_metrics = metrics.binary_metrics(y_val, p_val, threshold=best_calib["threshold"], mask=m_val)
    checkpoint = {
        "model_kind": kind,
        "model_kwargs": model_kwargs,
        "model_state": model.state_dict(),
        "channel_stats": stats,
        "threshold": {
            "threshold": best_calib["threshold"],
            "feasible": best_calib["feasible"],
            "area_ratio_range": list(cfg.eval.area_ratio_range),
            "grid": list(cfg.eval.threshold_grid),
            "validation_metrics": val_metrics,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "seed": run_seed,
        "manifest": str(manifest_path),
        "tag": tag,
    }
    ckpt_path = out_dir / f"{tag}.pt"
    torch.save(checkpoint, ckpt_path)
    pd.DataFrame(history).to_csv(out_dir / f"{tag}_history.csv", index=False)
    with (out_dir / f"{tag}_val_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(val_metrics, fh, indent=2)
    return {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "threshold": best_calib["threshold"],
        "val_metrics": val_metrics,
        "history": history,
    }


def load_graph_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[AnisoFireGAT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AnisoFireGAT(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def load_raster_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    kind = ckpt["model_kind"]
    kwargs = ckpt["model_kwargs"]
    if kind == "unet":
        model = UNet(**kwargs)
    elif kind == "convlstm":
        model = ConvLSTMSegmenter(**kwargs)
    else:
        raise ValueError(f"Unknown raster checkpoint kind: {kind}")
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt
