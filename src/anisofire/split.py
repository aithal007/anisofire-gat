"""Leakage-free fire-level splits.

Rules:
  * The grouping key is always ``Incident_C`` (never a snapshot ID).
  * Temporal: whole fires assigned by first observed year.
  * Spatial: whole fires assigned by region (or deterministic KMeans regions).
  * A fire appears in exactly one split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .config import Config


def _first_year(row: pd.Series) -> int:
    for col in ("year_first", "first_year", "year"):
        if col in row and pd.notna(row[col]):
            return int(row[col])
    for col in ("first_utc", "utc", "valid_time"):
        if col in row and pd.notna(row[col]):
            return int(pd.to_datetime(row[col], utc=True).year)
    raise ValueError("Cannot determine fire year; provide year_first")


def _ensure_regions(df: pd.DataFrame, n_regions: int, seed: int) -> pd.DataFrame:
    out = df.copy()
    if "region" in out.columns and out["region"].notna().all():
        out["region"] = out["region"].astype(int)
        return out

    lon_col = next((c for c in ("lon", "centroid_lon", "longitude") if c in out), None)
    lat_col = next((c for c in ("lat", "centroid_lat", "latitude") if c in out), None)
    if lon_col is None or lat_col is None:
        raise ValueError(
            "No region column and no lon/lat columns; cannot assign spatial regions"
        )
    from sklearn.cluster import KMeans

    coords = out[[lon_col, lat_col]].to_numpy(dtype=float)
    k = min(n_regions, len(out))
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(coords)
    # Order clusters by mean longitude so "region 1" is the westernmost.
    order = (
        pd.DataFrame({"label": labels, "lon": coords[:, 0]})
        .groupby("label")["lon"]
        .mean()
        .sort_values()
        .index
        .tolist()
    )
    mapping = {label: i + 1 for i, label in enumerate(order)}
    out["region"] = [mapping[v] for v in labels]
    return out


def assign_splits(
    incidents: pd.DataFrame,
    cfg: Config,
    *,
    protocol: str | None = None,
) -> pd.DataFrame:
    """Assign one split per incident.

    ``incidents`` needs ``incident_c`` and either ``year_first`` or a date
    column, plus ``region`` or lon/lat columns for the spatial protocol.
    """
    if "incident_c" not in incidents.columns:
        raise ValueError("incidents must contain incident_c")
    df = incidents.copy()
    df["year_first"] = df.apply(_first_year, axis=1)
    df = _ensure_regions(df, int(cfg.project.n_regions), int(cfg.project.seed))
    protocol = protocol or str(cfg.split.protocol)

    if protocol == "temporal":
        t = cfg.split.temporal
        train = tuple(int(x) for x in t.train)
        val = tuple(int(x) for x in t.val)
        test = tuple(int(x) for x in t.test)
        if train[1] >= val[0] or val[1] >= test[0]:
            raise ValueError("Temporal ranges must be ordered and non-overlapping")

        def label(year: int) -> str:
            if train[0] <= year <= train[1]:
                return "train"
            if val[0] <= year <= val[1]:
                return "val"
            if test[0] <= year <= test[1]:
                return "test"
            return "excluded"

        df["split"] = df["year_first"].map(label)
    elif protocol == "spatial":
        s = cfg.split.spatial
        train_r = set(int(x) for x in s.train_regions)
        val_r = set(int(x) for x in s.val_regions)
        test_r = set(int(x) for x in s.test_regions)
        if train_r & val_r or train_r & test_r or val_r & test_r:
            raise ValueError("Spatial region sets must be disjoint")

        def label_region(region: int) -> str:
            if region in train_r:
                return "train"
            if region in val_r:
                return "val"
            if region in test_r:
                return "test"
            return "excluded"

        df["split"] = df["region"].map(label_region)
    else:
        raise ValueError(f"Unknown split protocol {protocol!r}")

    df["protocol"] = protocol
    df["fold_year"] = df["year_first"]
    out = df[
        ["incident_c", "split", "protocol", "fold_year", "region"]
    ].copy()
    out = out[out["split"] != "excluded"].reset_index(drop=True)

    if out.empty:
        raise ValueError("Split assignment produced no rows; check year/region config")
    assert_no_group_leakage(out)
    return out


def assert_no_group_leakage(manifest: pd.DataFrame) -> None:
    """Raise if any incident appears in more than one split."""
    if "incident_c" not in manifest.columns or "split" not in manifest.columns:
        raise ValueError("manifest must have incident_c and split")
    counts = manifest.groupby("incident_c")["split"].nunique()
    bad = counts[counts > 1]
    if len(bad) > 0:
        raise ValueError(f"Split leakage for incidents: {bad.index.tolist()[:20]}")


def leakage_report(manifest: pd.DataFrame) -> dict:
    """Summarize split sizes and check for overlap."""
    report = {
        "n_incidents": int(manifest["incident_c"].nunique()),
        "n_rows": int(len(manifest)),
        "splits": {},
        "leakage": [],
    }
    for split, g in manifest.groupby("split"):
        report["splits"][split] = {
            "incidents": int(g["incident_c"].nunique()),
            "year_min": int(g["fold_year"].min()),
            "year_max": int(g["fold_year"].max()),
            "regions": sorted(int(r) for r in g["region"].dropna().unique()),
        }
    counts = manifest.groupby("incident_c")["split"].nunique()
    report["leakage"] = counts[counts > 1].index.tolist()
    return report


def write_split_manifest(manifest: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    return path


def verify_manifest(manifest: pd.DataFrame) -> None:
    """Full validation used by scripts and tests."""
    required = {"incident_c", "split", "protocol", "fold_year", "region"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {sorted(missing)}")
    allowed = {"train", "val", "test"}
    bad = set(manifest["split"]) - allowed
    if bad:
        raise ValueError(f"invalid split labels: {sorted(bad)}")
    assert_no_group_leakage(manifest)
    # A fire must not be both train and test even if duplicated rows exist.
    for split in ("train", "val", "test"):
        if (manifest["split"] == split).sum() == 0:
            raise ValueError(f"split {split!r} is empty")
