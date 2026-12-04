"""DAS 703 course-concept analyses on the finished pipeline outputs.

Subcommands (all CPU, no GPU, no H3 import):

  hotspots    Lecture 1 spatial data mining: LISA (local Moran's I) clusters of
              the residual y - p and Getis-Ord Gi* hot spots of the predicted
              probability, for every 2024 test snapshot, for the anisotropic
              and the isotropic model.
  perimeters  Lectures 3, 6, 7, 8 on the raw NIROPS perimeters: topological
              relation of consecutive perimeters, coordinate thinning,
              projection distortion, positional-error ambiguity.

Outputs go to ``outputs/course/`` (CSV/JSON) and ``docs/figures/course_*.png``.

    python scripts/12_course_analyses.py hotspots
    python scripts/12_course_analyses.py perimeters --nirops data/raw/nirops
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anisofire import perimeter_qc, spatial_stats  # noqa: E402

OUT = ROOT / "outputs" / "course"
FIG = ROOT / "docs" / "figures"
PRED = ROOT / "kaggle" / "out_train" / "qgis" / "predictions_{model}_test.gpkg"
TO_5070 = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
QUAD = {0: "not significant", 1: "HH: under-predicted cluster", 2: "LH: outlier",
        3: "LL: over-predicted cluster", 4: "HL: outlier"}


# --------------------------------------------------------------------------- hotspots
def _snapshots(model: str):
    path = Path(str(PRED).format(model=model))
    con = sqlite3.connect(path)
    table = con.execute("select table_name from gpkg_contents").fetchone()[0]
    df = pd.read_sql(
        f'select incident_c, t0, lon, lat, prob, observed, residual from "{table}" where candidate = 1',
        con,
    )
    con.close()
    return df.groupby(["incident_c", "t0"], sort=True)


def cmd_hotspots(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        for (inc, t0), g in _snapshots(model):
            if len(g) < 30 or g["observed"].sum() == 0:
                continue
            x, y = TO_5070.transform(g["lon"].to_numpy(), g["lat"].to_numpy())
            xy = np.c_[x, y]
            lisa = spatial_stats.local_morans_i(g["residual"].to_numpy(), xy, k=6,
                                                permutations=args.permutations, seed=args.seed)
            gi = spatial_stats.getis_ord_gi_star(g["prob"].to_numpy(), xy, k=6)
            obs = g["observed"].to_numpy() == 1
            hot = gi["hotspot"] == 1
            q = lisa["quadrant"]
            rows.append({
                "model": model, "incident_c": inc, "t0": t0, "n_cells": len(g), "n_burned": int(obs.sum()),
                "pct_HH": 100.0 * np.mean(q == 1), "pct_LL": 100.0 * np.mean(q == 3),
                "pct_outlier": 100.0 * np.mean((q == 2) | (q == 4)),
                "missed_burn_in_HH_pct": 100.0 * np.mean(q[obs] == 1),
                "gi_hot_pct": 100.0 * np.mean(hot),
                "gi_hot_hit_rate": float(obs[hot].mean()) if hot.any() else float("nan"),
                "gi_hot_capture": float(hot[obs].mean()),
            })
        print(f"[hotspots] {model}: {sum(r['model'] == model for r in rows)} snapshots")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hotspots_per_snapshot.csv", index=False)
    summ = (df.groupby("model")
              .agg(snapshots=("t0", "size"),
                   pct_HH=("pct_HH", "mean"), pct_LL=("pct_LL", "mean"), pct_outlier=("pct_outlier", "mean"),
                   snapshots_with_HH=("pct_HH", lambda s: float(np.mean(s > 0))),
                   missed_burn_in_HH_pct=("missed_burn_in_HH_pct", "mean"),
                   gi_hot_pct=("gi_hot_pct", "mean"), gi_hot_hit_rate=("gi_hot_hit_rate", "mean"),
                   gi_hot_capture=("gi_hot_capture", "mean"))
              .reset_index())
    summ.to_csv(OUT / "hotspots_summary.csv", index=False)
    print(summ.to_string(index=False))
    if args.map_fire:
        _hotspot_map(args.map_fire, args.map_t0, args)
    return 0


def _hotspot_map(inc: str, t0: str, args) -> None:
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    path = Path(str(PRED).format(model="anisofire_gat"))
    g = gpd.read_file(path, where=f"incident_c='{inc}' AND t0='{t0}'").to_crs(5070)
    cand = g[g.candidate == 1].copy()
    xy = np.c_[cand.geometry.centroid.x, cand.geometry.centroid.y]
    lisa = spatial_stats.local_morans_i(cand["residual"].to_numpy(), xy, k=6,
                                        permutations=args.permutations, seed=args.seed)
    gi = spatial_stats.getis_ord_gi_star(cand["prob"].to_numpy(), xy, k=6)
    cand["quad"] = lisa["quadrant"]
    cand["hot"] = gi["hotspot"]
    other = g[g.candidate != 1]

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for a in ax:
        other.plot(ax=a, color="#bdbdbd", lw=0)
        a.set_axis_off()
    cand.plot(ax=ax[0], color="#f2f2f2", lw=0)
    cand[cand.observed == 1].plot(ax=ax[0], color="#c0392b", lw=0)
    ax[0].set_title("Observed next-step burn (NIROPS)")

    cand.plot(ax=ax[1], color="#f2f2f2", lw=0)
    hot_cols = {1: ("#d7301f", "hot spot (Gi* > 0)"), -1: ("#2b8cbe", "cold spot (Gi* < 0)")}
    for k, (c, _) in hot_cols.items():
        sub = cand[cand.hot == k]
        if len(sub):
            sub.plot(ax=ax[1], color=c, lw=0)
    ax[1].legend(handles=[Patch(color=c, label=f"{l} ({int((cand.hot == k).sum())})")
                          for k, (c, l) in hot_cols.items()], loc="lower left", fontsize=8)
    ax[1].set_title("Getis-Ord Gi* of predicted probability")

    quad_cols = {1: "#b2182b", 3: "#2166ac", 2: "#f4a582", 4: "#92c5de"}
    cand.plot(ax=ax[2], color="#f2f2f2", lw=0)
    for k, c in quad_cols.items():
        sub = cand[cand.quad == k]
        if len(sub):
            sub.plot(ax=ax[2], color=c, lw=0)
    ax[2].legend(handles=[Patch(color=c, label=f"{QUAD[k]} ({int((cand.quad == k).sum())})")
                          for k, c in quad_cols.items()], loc="lower left", fontsize=7)
    ax[2].set_title("LISA clusters of residual (observed - predicted)")
    fig.suptitle(f"{inc} — {t0[:16]} UTC | AnisoFire-GAT | k = 6 H3 neighbours, FDR 5%", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "course_hotspots_map.png"
    fig.savefig(out, dpi=140)
    print(f"[hotspots] wrote {out}")


# --------------------------------------------------------------------------- perimeters
def _load_nirops(root: Path):
    import geopandas as gpd

    shp = next(root.rglob("*.shp"))
    g = gpd.read_file(shp)
    cols = {c.lower(): c for c in g.columns}
    inc = cols.get("incident_c") or next(c for c in g.columns if c.lower().startswith("incident"))
    utc = cols.get("utc") or next(c for c in g.columns if "utc" in c.lower())
    g = g.rename(columns={inc: "incident_c", utc: "utc"})[["incident_c", "utc", "geometry"]]
    g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs(4326)
    g["utc"] = pd.to_datetime(g["utc"], utc=True, errors="coerce")
    g["geometry"] = g.geometry.make_valid()
    return g.dropna(subset=["utc"]).sort_values(["incident_c", "utc"])


def cmd_perimeters(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    g = _load_nirops(Path(args.nirops))
    graw = g.to_crs(5070)  # full resolution, for the thinning curve
    # Raw NIROPS polygons carry ~10^4 vertices; a 5 m Douglas-Peucker pass (far
    # below the 30 m raster and 200 m H3 edge) makes the pairwise tests tractable.
    gm = graw.copy()
    gm["geometry"] = gm.geometry.simplify(args.presimplify_m, preserve_topology=True).make_valid()
    print(f"[perimeters] {len(g)} perimeters, {g.incident_c.nunique()} incidents", flush=True)

    # Lecture 3: topological relation of consecutive perimeters (all pairs).
    rel_rows, pairs = [], []
    for inc, sub in gm.groupby("incident_c", sort=False):
        geoms, times = sub.geometry.to_list(), sub.utc.to_list()
        for a, b, ta, tb in zip(geoms[:-1], geoms[1:], times[:-1], times[1:]):
            rel_rows.append({"incident_c": inc, "t0": ta, "t1": tb,
                             "relation": perimeter_qc.relation(a, b), "de9im": perimeter_qc.de9im(a, b),
                             "shrink_pct": 100.0 * perimeter_qc.shrink_fraction(a, b),
                             "growth_km2": max(b.area - a.area, 0.0) / 1e6})
            pairs.append((inc, ta, a, b))
            if len(rel_rows) % 1000 == 0:
                print(f"[perimeters] relations: {len(rel_rows)} pairs", flush=True)
    # Lecture 8: positional error on a random sample (buffering is the slow part).
    rng = np.random.default_rng(42)
    pick = rng.choice(len(pairs), size=min(args.gps_sample, len(pairs)), replace=False)
    amb_rows = []
    for j, i in enumerate(pick):
        inc, ta, a, b = pairs[i]
        for s in args.sigmas:
            amb_rows.append({"incident_c": inc, "t0": ta, **perimeter_qc.positional_ambiguity(a, b, s)})
        if (j + 1) % 200 == 0:
            print(f"[perimeters] GPS-error sample: {j + 1}/{len(pick)}", flush=True)
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(OUT / "topology_relations.csv", index=False)
    rel_summary = (rel["relation"].value_counts().rename_axis("relation").reset_index(name="pairs"))
    rel_summary["pct"] = 100.0 * rel_summary["pairs"] / rel_summary["pairs"].sum()
    rel_summary.to_csv(OUT / "topology_relations_summary.csv", index=False)
    print(rel_summary.to_string(index=False))

    amb = pd.DataFrame(amb_rows)
    amb_summary = amb.groupby("sigma_m")["ambiguous_pct"].agg(["mean", "median"]).reset_index()
    amb_summary.to_csv(OUT / "positional_ambiguity_summary.csv", index=False)
    print(amb_summary.to_string(index=False))

    # Lecture 6: coordinate thinning on a sample of perimeters (largest first).
    sample = graw.assign(a=graw.area).sort_values("a", ascending=False).head(args.thin_sample)
    thin = []
    for inc, geom in zip(sample.incident_c, sample.geometry):
        for r in perimeter_qc.thinning_curve(geom, args.tolerances):
            thin.append({"incident_c": inc, **r})
    thin = pd.DataFrame(thin)
    thin_summary = thin.groupby("tolerance_m")[["vertex_reduction_pct", "area_change_pct", "hausdorff_m"]].mean().reset_index()
    thin_summary.to_csv(OUT / "thinning_summary.csv", index=False)
    print(thin_summary.to_string(index=False))

    # Lecture 7: projection distortion, one perimeter per incident (last one).
    last = g.groupby("incident_c").tail(1)
    proj = []
    for inc, geom in zip(last.incident_c, last.geometry):
        for r in perimeter_qc.projection_distortion(geom):
            proj.append({"incident_c": inc, "lat": geom.centroid.y, **r})
    proj = pd.DataFrame(proj)
    proj.to_csv(OUT / "projection_distortion.csv", index=False)
    proj_summary = (proj.groupby("crs")[["area_error_pct", "perimeter_error_pct"]]
                        .agg(["mean", "min", "max"]).round(3))
    proj_summary.to_csv(OUT / "projection_distortion_summary.csv")
    print(proj_summary.to_string())

    _perimeter_figure(rel_summary, amb_summary, thin_summary, proj)
    json.dump({"perimeters": int(len(g)), "incidents": int(g.incident_c.nunique()), "pairs": int(len(rel))},
              open(OUT / "perimeters_meta.json", "w"), indent=2)
    return 0


def _perimeter_figure(rel, amb, thin, proj) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    ax[0, 0].barh(rel["relation"], rel["pct"], color="#4c72b0")
    ax[0, 0].invert_yaxis()
    ax[0, 0].set_xlabel("% of consecutive perimeter pairs")
    ax[0, 0].set_title("L3 topology: relation of P(t) to P(t+1)")

    m = proj[proj["property"].isin(["conformal", "equal-area"])]
    for label, sub in m.groupby("crs"):
        ax[0, 1].scatter(sub["lat"], sub["area_error_pct"], s=8, label=label)
    lat = np.linspace(m["lat"].min(), m["lat"].max(), 50)
    ax[0, 1].plot(lat, 100 * (1 / np.cos(np.radians(lat)) ** 2 - 1), "k--", lw=1, label="theory 1/cos²φ − 1")
    ax[0, 1].set_xlabel("latitude (°)")
    ax[0, 1].set_ylabel("area error vs geodesic (%)")
    ax[0, 1].set_title("L7 projections: area distortion by latitude")
    ax[0, 1].legend(fontsize=7)

    ax[1, 0].plot(thin["tolerance_m"], thin["vertex_reduction_pct"], "o-", label="vertices removed (%)")
    ax[1, 0].plot(thin["tolerance_m"], thin["hausdorff_m"], "s-", label="Hausdorff shift (m)")
    ax[1, 0].plot(thin["tolerance_m"], thin["area_change_pct"].abs() * 10, "^-", label="|area change| ×10 (%)")
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_xlabel("Douglas-Peucker tolerance (m)")
    ax[1, 0].set_title("L6 coordinate thinning")
    ax[1, 0].legend(fontsize=7)

    ax[1, 1].bar([f"{s:g} m" for s in amb["sigma_m"]], amb["mean"], color="#dd8452")
    ax[1, 1].set_ylabel("growth ring within ±σ of a boundary (%)")
    ax[1, 1].set_xlabel("positional error σ")
    ax[1, 1].set_title("L8 GPS error: share of labels that could flip")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "course_perimeter_checks.png", dpi=140)
    print(f"[perimeters] wrote {FIG / 'course_perimeter_checks.png'}")


# --------------------------------------------------------------------------- dnbr
# USGS / Key & Benson (2006) dNBR severity classes (dNBR x 1000).
DNBR_CLASSES = [(-1e9, 100, "unburned"), (100, 270, "low"), (270, 440, "moderate-low"),
                (440, 660, "moderate-high"), (660, 1e9, "high")]


def _s2_nbr(grid, start, end, max_items: int):
    """Median NBR over [start, end] on ``grid`` using the pipeline's STAC helper."""
    from datetime import timedelta

    from anisofire import opendata

    days = max(1, (end - start).days)
    arr, prov = opendata.s2_prefire_indices(grid, end + timedelta(days=1), days=days, max_items=max_items)
    return arr[1], prov


def cmd_dnbr(args) -> int:
    """Lecture 2 remote sensing: Sentinel-2 dNBR vs the NIROPS final perimeter.

    NIROPS is airborne thermal IR (10.4-12.5 um band, Lecture 2 table): it sees
    heat through smoke. Sentinel-2 is optical/SWIR: it sees the burn *scar* once
    the smoke clears. Agreement between the two is an independent check of the
    perimeters we train on.
    """
    from datetime import timedelta

    import geopandas as gpd
    import rasterio.features

    from anisofire.opendata import FireGrid

    OUT.mkdir(parents=True, exist_ok=True)
    shp = next(Path(args.nirops).rglob("*.shp"))
    g = gpd.read_file(shp, where="UTC LIKE '2024%'")
    g = g.rename(columns={"Incident_C": "incident_c", "UTC": "utc"})
    g["utc"] = pd.to_datetime(g["utc"], utc=True)
    g = g.to_crs(5070)
    g["geometry"] = g.geometry.make_valid()
    last = g.sort_values("utc").groupby("incident_c").tail(1)
    first = g.sort_values("utc").groupby("incident_c").head(1).set_index("incident_c")["utc"]
    fires = last.assign(a=last.area).sort_values("a", ascending=False)
    if args.fires:
        fires = fires[fires.incident_c.isin(args.fires)]
    fires = fires.head(args.n_fires)

    rows, panels = [], []
    for _, f in fires.iterrows():
        inc, perim = f["incident_c"], f.geometry
        minx, miny, maxx, maxy = perim.buffer(args.buffer_m).bounds
        res = float(args.res_m)
        grid = FireGrid(minx=minx, maxy=maxy, width=int(np.ceil((maxx - minx) / res)),
                        height=int(np.ceil((maxy - miny) / res)), resolution_m=res)
        t_first, t_last = first[inc].to_pydatetime(), f["utc"].to_pydatetime()
        pre, prov_pre = _s2_nbr(grid, t_first - timedelta(days=60), t_first - timedelta(days=1), args.max_items)
        post, prov_post = _s2_nbr(grid, t_last + timedelta(days=10), t_last + timedelta(days=70), args.max_items)
        if not prov_pre["items"] or not prov_post["items"]:
            print(f"[dnbr] {inc}: no clear Sentinel-2 scenes, skipped")
            continue
        dnbr = (pre - post) * 1000.0
        inside = rasterio.features.geometry_mask([perim], out_shape=dnbr.shape, transform=grid.transform,
                                                 invert=True)
        valid = np.isfinite(dnbr)
        burned = valid & (dnbr >= args.burn_threshold)
        tp = float((burned & inside).sum())
        fp = float((burned & ~inside).sum())
        fn = float((valid & ~burned & inside).sum())
        sev = {}
        for lo, hi, name in DNBR_CLASSES:
            sev[f"pct_{name}"] = 100.0 * float(((dnbr >= lo) & (dnbr < hi) & inside & valid).sum()) / max(float((inside & valid).sum()), 1.0)
        rows.append({"incident_c": inc, "final_perimeter_utc": f["utc"].isoformat(),
                     "perimeter_km2": perim.area / 1e6,
                     "dnbr_burned_km2": float(burned.sum()) * res * res / 1e6,
                     "iou": tp / max(tp + fp + fn, 1.0), "precision": tp / max(tp + fp, 1.0),
                     "recall": tp / max(tp + fn, 1.0), "median_dnbr_inside": float(np.nanmedian(dnbr[inside & valid])),
                     "pre_scenes": len(prov_pre["items"]), "post_scenes": len(prov_post["items"]), **sev})
        panels.append((inc, dnbr, grid, perim))
        print(f"[dnbr] {inc}: IoU {rows[-1]['iou']:.2f}, recall {rows[-1]['recall']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dnbr_vs_nirops.csv", index=False)
    print(df.round(3).to_string(index=False))
    if panels:
        _dnbr_figure(panels[: args.n_panels])
    return 0


def _dnbr_figure(panels) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(["#1a9850", "#fee08b", "#fdae61", "#f46d43", "#a50026"])
    norm = BoundaryNorm([-1000, 100, 270, 440, 660, 1500], cmap.N)
    fig, ax = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2), squeeze=False)
    for a, (inc, dnbr, grid, perim) in zip(ax[0], panels):
        ext = (grid.minx, grid.maxx, grid.miny, grid.maxy)
        im = a.imshow(dnbr, cmap=cmap, norm=norm, extent=ext)
        for p in getattr(perim, "geoms", [perim]):
            if p.geom_type == "Polygon":
                a.plot(*p.exterior.xy, color="black", lw=0.8)
        a.set_title(inc.split("_", 1)[-1] + " (2024)", fontsize=10)
        a.set_axis_off()
    cb = fig.colorbar(im, ax=ax[0].tolist(), shrink=0.7, ticks=[-450, 185, 355, 550, 1080])
    cb.ax.set_yticklabels(["unburned", "low", "mod-low", "mod-high", "high"])
    fig.suptitle("Sentinel-2 dNBR burn severity (colour) vs NIROPS final perimeter (black line)", fontsize=11)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "course_dnbr_vs_nirops.png", dpi=130, bbox_inches="tight")
    print(f"[dnbr] wrote {FIG / 'course_dnbr_vs_nirops.png'}")


# --------------------------------------------------------------------------- exposure (SDSS)
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")


def _overpass(bbox_ll, cache: Path):
    """OSM buildings and roads in a lon/lat bbox (cached as GeoJSON)."""
    import time as _time

    import geopandas as gpd
    import requests
    from shapely.geometry import LineString, Polygon

    if cache.exists():
        return gpd.read_file(cache)
    s, w, n, e = bbox_ll[1], bbox_ll[0], bbox_ll[3], bbox_ll[2]
    q = (f"[out:json][timeout:120];(way['building']({s},{w},{n},{e});"
         f"way['highway']({s},{w},{n},{e}););out geom;")
    last = None
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": q}, timeout=180,
                              headers={"User-Agent": "anisofire-course-analysis/0.1"})
            r.raise_for_status()
            break
        except requests.RequestException as exc:  # pragma: no cover - network
            last = exc
            _time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"Overpass failed after retries: {last}")
    feats = []
    for el in r.json().get("elements", []):
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        tags = el.get("tags", {})
        if "building" in tags and len(pts) >= 4:
            feats.append({"kind": "building", "name": tags.get("name", ""), "geometry": Polygon(pts)})
        elif "highway" in tags and len(pts) >= 2:
            feats.append({"kind": "road", "name": tags.get("name", tags.get("ref", "")),
                          "highway": tags["highway"], "geometry": LineString(pts)})
    gdf = gpd.GeoDataFrame(feats, crs=4326)
    cache.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache, driver="GeoJSON")
    return gdf


def cmd_exposure(args) -> int:
    """Lecture 1 SDSS + Lecture 6 overlay/buffer/retrieval on one forecast.

    Decision rule (an example of an SDSS rule like "no child walks > 1.6 km"):
    a building is *exposed* if it lies inside, or within ``--buffer-m`` of, a
    cell the model predicts will burn by the next perimeter. The table lists
    exposed buildings and roads; the map is the decision product.
    """
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    OUT.mkdir(parents=True, exist_ok=True)
    path = Path(str(PRED).format(model=args.model))
    g = gpd.read_file(path, where=f"incident_c='{args.fire}' AND t0='{args.t0}'")
    cand = g[g.candidate == 1]
    pred = cand[cand.prob >= args.prob]
    obs = cand[cand.observed == 1]
    osm = _overpass(g.to_crs(4326).total_bounds, OUT / "osm" / f"{args.fire}.geojson").to_crs(5070)
    g5, pred5, obs5 = g.to_crs(5070), pred.to_crs(5070), obs.to_crs(5070)
    zone = pred5.union_all()
    zone_buf = zone.buffer(args.buffer_m)
    burned_next = obs5.union_all() if len(obs5) else None
    b = osm[osm.kind == "building"].copy()
    rd = osm[osm.kind == "road"].copy()
    b["in_zone"] = b.intersects(zone)
    b["in_buffer"] = b.intersects(zone_buf)
    b["burned_cell_next"] = b.intersects(burned_next) if burned_next is not None else False
    rd["in_buffer"] = rd.intersects(zone_buf)
    summary = {
        "fire": args.fire, "t0": args.t0, "model": args.model, "prob_threshold": args.prob,
        "buffer_m": args.buffer_m, "predicted_cells": int(len(pred)), "observed_cells": int(len(obs)),
        "buildings_total": int(len(b)), "buildings_in_predicted_zone": int(b.in_zone.sum()),
        "buildings_within_buffer": int(b.in_buffer.sum()),
        "buildings_in_observed_burn_cells": int(b.burned_cell_next.sum()),
        "exposed_buildings_that_were_in_burned_cells": int((b.in_buffer & b.burned_cell_next).sum()),
        "road_km_within_buffer": float(rd[rd.in_buffer].length.sum() / 1000.0),
        "named_roads_within_buffer": sorted({n for n in rd[rd.in_buffer]["name"] if n})[:25],
    }
    json.dump(summary, open(OUT / "exposure_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(9, 8))
    g5[g5.candidate != 1].plot(ax=ax, color="#d9d9d9", lw=0)
    gpd.GeoSeries([zone_buf], crs=5070).plot(ax=ax, color="#fde0dd", lw=0)
    pred5.plot(ax=ax, color="#f768a1", lw=0, alpha=0.8)
    obs5.boundary.plot(ax=ax, color="#7a0177", lw=0.4)
    rd.plot(ax=ax, color="#969696", lw=0.4)
    rd[rd.in_buffer].plot(ax=ax, color="#252525", lw=0.9)
    b[~b.in_buffer].centroid.plot(ax=ax, color="#4292c6", markersize=1)
    b[b.in_buffer].centroid.plot(ax=ax, color="#cb181d", markersize=4)
    x0, y0, x1, y1 = g5.total_bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    ax.legend(handles=[
        Patch(color="#d9d9d9", label="already burned / outside candidate zone"),
        Patch(color="#f768a1", label=f"predicted to burn (p ≥ {args.prob:g})"),
        Patch(color="#fde0dd", label=f"{args.buffer_m:g} m alert buffer"),
        Patch(facecolor="none", edgecolor="#7a0177", label="cells that actually burned"),
        Patch(color="#cb181d", label=f"exposed buildings ({summary['buildings_within_buffer']})"),
        Patch(color="#252525", label=f"roads in alert zone ({summary['road_km_within_buffer']:.1f} km)"),
    ], loc="lower left", fontsize=8)
    ax.set_title(f"SDSS view: {args.fire.split('_', 1)[-1]} Fire, forecast from {args.t0[:16]} UTC\n"
                 "OSM buildings/roads × AnisoFire-GAT prediction (overlay + buffer + retrieval)", fontsize=10)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "course_sdss_exposure.png", dpi=140, bbox_inches="tight")
    print(f"[exposure] wrote {FIG / 'course_sdss_exposure.png'}")
    return 0


# --------------------------------------------------------------------------- node tables (Kaggle side)
FUEL_GROUP = {**{c: "grass" for c in (1, 2, 3)}, **{c: "shrub" for c in (4, 5, 6, 7)},
              **{c: "timber" for c in (8, 9, 10)}, **{c: "slash" for c in (11, 12, 13)}}


def _graph_roots() -> list[Path]:
    """Every ``graphs/`` directory among the attached Kaggle inputs (data shards)."""
    return sorted(p for p in Path("/kaggle/input").rglob("graphs") if p.is_dir())


def _resolve(relpath: str, roots: list[Path]) -> Path | None:
    for r in roots:
        if (r / relpath).exists():
            return r / relpath
    return None


def node_table(manifest: Path, *, splits=("train", "val", "test"), max_per_split: int = 1500,
               seed: int = 42) -> pd.DataFrame:
    """Candidate-node rows with raw (unnormalized) features from saved graphs."""
    import torch

    from anisofire.feature_layout import FEATURE_DYNAMIC, FEATURE_STATIC

    man = pd.read_csv(manifest)
    roots = _graph_roots()
    rng = np.random.default_rng(seed)
    frames = []
    for split in splits:
        sub = man[man["split"] == split]
        if len(sub) > max_per_split:
            sub = sub.iloc[np.sort(rng.choice(len(sub), max_per_split, replace=False))]
        for _, row in sub.iterrows():
            p = _resolve(row["relpath"], roots)
            if p is None:
                continue
            d = torch.load(p, weights_only=False)
            m = d.target_mask.numpy().astype(bool)
            if m.sum() == 0:
                continue
            xs = d.x_static.numpy()[m]
            xd = d.x_dyn.numpy()
            xd = (xd[:, -1, :] if xd.ndim == 3 else xd)[m]
            df = pd.DataFrame(np.c_[xs, xd], columns=FEATURE_STATIC + FEATURE_DYNAMIC)
            df["fuel_id"] = d.fuel_id.numpy()[m]
            df["dt_hours"] = float(d.dt_hours_value)
            df["spread_score"] = d.spread_score.numpy()[m]
            df["persist_score"] = d.persist_score.numpy()[m]
            df["y"] = d.y.numpy()[m]
            df["split"], df["incident_c"], df["t0"] = split, d.incident_c, d.t0
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _manifest_path(args) -> Path:
    if args.manifest:
        return Path(args.manifest)
    return next(Path("/kaggle/input").rglob("graph_manifest.csv"))


def cmd_rf(args) -> int:
    """Lecture 4: classical ML baselines, as in GRASS ``r.learn.ml`` (scikit-learn).

    Random Forest and logistic regression on the same per-cell inputs as the
    GNN but without any graph message passing. Threshold chosen on validation
    with the same area-ratio rule; metrics on the 2024 test fires.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from anisofire import calibration, metrics

    OUT.mkdir(parents=True, exist_ok=True)
    tab = node_table(_manifest_path(args), max_per_split=args.max_snapshots, seed=args.seed)
    feats = [c for c in tab.columns if c not in ("y", "split", "incident_c", "t0")]
    tr, va, te = (tab[tab.split == s] for s in ("train", "val", "test"))
    if len(tr) > args.max_train_rows:
        tr = tr.sample(args.max_train_rows, random_state=args.seed)
    print(f"[rf] rows train {len(tr)} val {len(va)} test {len(te)}, {len(feats)} features")
    models = {
        "Random Forest (r.learn.ml-style)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=-1,
            class_weight="balanced_subsample", random_state=args.seed),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    rows = []
    for name, model in models.items():
        model.fit(tr[feats].to_numpy(), tr["y"].to_numpy())
        pv = model.predict_proba(va[feats].to_numpy())[:, 1]
        pt = model.predict_proba(te[feats].to_numpy())[:, 1]
        cal = calibration.select_threshold(va["y"].to_numpy(), pv, grid=[round(x, 3) for x in np.arange(0.05, 0.99, 0.025)])
        m = metrics.binary_metrics(te["y"].to_numpy(), pt, threshold=cal["threshold"])
        rows.append({"model": name, "threshold": cal["threshold"], "ap": m["ap"], "f1": m["f1"], "iou": m["iou"],
                     "precision": m["precision"], "recall": m["recall"],
                     "predicted_area_ratio": m["predicted_area_ratio"], "brier": m["brier"]})
        print(rows[-1])
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
            imp.to_csv(OUT / "rf_feature_importance.csv", header=["importance"])
            _importance_figure(imp.head(15))
    pd.DataFrame(rows).to_csv(OUT / "classical_ml_baselines.csv", index=False)
    return 0


def _importance_figure(imp: pd.Series) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index[::-1], imp.values[::-1], color="#55a868")
    ax.set_xlabel("mean decrease in impurity")
    ax.set_title("Random Forest feature importance (top 15)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "course_rf_importance.png", dpi=140)


def _predicates(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean spatial / non-spatial predicates, in the spirit of the slide's
    ``is_a(X, "hospital") ^ close_to(X, "city_center") => close_to(X, "road")``."""
    fg = df["fuel_id"].astype(int).map(FUEL_GROUP).fillna("other")
    return pd.DataFrame({
        "close_to(front, 400 m)": df["dist_to_front_m"] < 400,
        "downwind(X)": df["wind_align"] > 0.5,
        "upslope(X)": df["upslope_align"] > 0.5,
        "steep(X, >20°)": df["slope_deg"] > 20,
        "strong_wind(>6 m/s)": df["wind_speed_ms"] > 6,
        "dry(fm100 < 8%)": df["fm100_pct"] < 8,
        "high_erc(> 60)": df["erc"] > 60,
        "is_a(fuel, grass)": fg == "grass",
        "is_a(fuel, shrub)": fg == "shrub",
        "is_a(fuel, timber)": fg == "timber",
        "green(NDVI > 0.5)": df["ndvi"] > 0.5,
        "long_interval(> 36 h)": df["dt_hours"] > 36,
    })


def cmd_rules(args) -> int:
    """Lecture 1: spatial association rules A => burns_next [support %, confidence %].

    Mined on the training fires (2020-2022) and re-checked on the 2024 test
    fires, so a rule is reported only with its out-of-sample confidence too.
    Lift = confidence / base rate: how many times more likely than average.
    """
    from itertools import combinations

    OUT.mkdir(parents=True, exist_ok=True)
    tab = node_table(_manifest_path(args), splits=("train", "test"), max_per_split=args.max_snapshots, seed=args.seed)
    rows = []
    for split, df in tab.groupby("split"):
        preds = _predicates(df).to_numpy()
        names = list(_predicates(df.head(1)).columns)
        y = df["y"].to_numpy() == 1
        base = y.mean()
        for k in (1, 2, 3):
            for combo in combinations(range(len(names)), k):
                a = preds[:, combo].all(axis=1)
                n_a = a.sum()
                if n_a == 0:
                    continue
                rows.append({"split": split, "antecedent": " ^ ".join(names[i] for i in combo), "k": k,
                             "support_pct": 100.0 * (a & y).sum() / len(y),
                             "antecedent_pct": 100.0 * n_a / len(y),
                             "confidence_pct": 100.0 * (a & y).sum() / n_a,
                             "lift": ((a & y).sum() / n_a) / base if base > 0 else float("nan"),
                             "base_rate_pct": 100.0 * base})
    r = pd.DataFrame(rows)
    wide = r.pivot_table(index=["antecedent", "k"], columns="split",
                         values=["support_pct", "confidence_pct", "lift", "antecedent_pct"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    keep = wide[(wide["support_pct_train"] >= args.min_support) & (wide["antecedent_pct_train"] >= 1.0)]
    keep = keep.sort_values("lift_train", ascending=False)
    keep.to_csv(OUT / "association_rules.csv", index=False)
    print(keep.head(20).round(2).to_string(index=False))
    return 0


def cmd_maup(args) -> int:
    """Lecture 3: scale/resolution and MAUP using the H3 hierarchy (like a quadtree).

    Each Res-9 cell has one Res-8 and one Res-7 parent (about 7x and 49x the
    area). Aggregate predictions upward (max probability, any burn) and re-score.
    """
    import h3
    from sklearn.metrics import average_precision_score

    from anisofire import metrics

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        path = next(Path("/kaggle/input").rglob(f"predictions_{model}_test.csv"), None) or Path(args.csv_dir) / f"predictions_{model}_test.csv"
        df = pd.read_csv(path, usecols=["incident_c", "t0", "cell_id", "prob", "observed", "candidate"])
        for col in ("observed", "candidate"):
            df[col] = df[col].astype(str).str.lower().isin(("true", "1", "1.0")).astype(int)
        df = df[df.candidate == 1]
        for res in args.resolutions:
            if res == 9:
                agg = df
            else:
                parent = {c: h3.cell_to_parent(c, res) for c in df["cell_id"].unique()}
                agg = (df.assign(cell_id=df["cell_id"].map(parent))
                         .groupby(["incident_c", "t0", "cell_id"], as_index=False)
                         .agg(prob=("prob", "max"), observed=("observed", "max")))
            y, p = agg["observed"].to_numpy(), agg["prob"].to_numpy()
            m = metrics.binary_metrics(y, p, threshold=args.threshold)
            rows.append({"model": model, "h3_res": res, "cell_area_km2": h3.average_hexagon_area(res, unit="km^2"),
                         "cells": len(agg), "base_rate": float(y.mean()), "ap": average_precision_score(y, p),
                         "f1": m["f1"], "iou": m["iou"], "predicted_area_ratio": m["predicted_area_ratio"]})
            print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "maup_h3_hierarchy.csv", index=False)
    return 0


# --------------------------------------------------------------------------- fire regimes (unsupervised)
def _ward_silhouette(z: np.ndarray, labels: np.ndarray) -> float:
    from scipy.spatial.distance import cdist

    d = cdist(z, z)
    s = []
    for i in range(len(z)):
        same = labels == labels[i]
        if same.sum() <= 1:
            s.append(0.0)
            continue
        a = d[i, same].sum() / (same.sum() - 1)
        b = min(d[i, labels == k].mean() for k in np.unique(labels) if k != labels[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def cmd_regimes(args) -> int:
    """Lecture 5 'semi- and unsupervised learning' + Lecture 1 spatial patterns.

    Each of the 727 fires is described by how it grew between perimeters (no
    model output is used), the fires are grouped with Ward hierarchical
    clustering on standardized features, and the 2024 test fires' skill is then
    broken down by regime for both graph models.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import fcluster, linkage

    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(args.manifest)
    man["rate_cells_day"] = man["n_new_burn"] / man["dt_hours"].clip(lower=1) * 24.0
    f = man.groupby("incident_c").agg(
        snapshots=("t0", "size"), dt_median_h=("dt_hours", "median"),
        rate_median=("rate_cells_day", "median"), rate_max=("rate_cells_day", "max"),
        rate_mean=("rate_cells_day", "mean"), rate_sd=("rate_cells_day", "std"),
        new_cells_total=("n_new_burn", "sum"), domain_max=("n_nodes", "max"),
        year=("year", "first"), region=("region", "first"), lon=("lon", "first"), lat=("lat", "first"),
        split=("split", "first")).reset_index()
    f["burstiness_cv"] = (f["rate_sd"] / f["rate_mean"].replace(0, np.nan)).fillna(0)
    feats = {"log growth (median cells/day)": np.log1p(f["rate_median"]),
             "log growth (peak cells/day)": np.log1p(f["rate_max"]),
             "burstiness (CV of growth)": f["burstiness_cv"],
             "log snapshots": np.log(f["snapshots"]),
             "log fire size (cells)": np.log1p(f["new_cells_total"])}
    X = np.column_stack(list(feats.values()))
    Z = (X - X.mean(0)) / X.std(0)
    L = linkage(Z, method="ward")
    scores = {k: _ward_silhouette(Z, fcluster(L, k, "maxclust")) for k in range(2, 7)}
    k = args.k or max(scores, key=scores.get)
    lab = fcluster(L, k, "maxclust")
    f["regime_id"] = lab
    # Name regimes by their median growth so the labels mean something.
    order = f.groupby("regime_id")["rate_median"].median().sort_values().index.tolist()
    names = ["slow / smouldering", "moderate", "fast", "very fast", "extreme", "extreme+"][: len(order)]
    if len(order) == 2:
        names = ["slow", "fast"]
    burst = f.groupby("regime_id")["burstiness_cv"].median()
    name_map = {}
    for rid, nm in zip(order, names):
        name_map[rid] = nm + (" & bursty" if burst[rid] > f["burstiness_cv"].median() * 1.25 else "")
    f["regime"] = f["regime_id"].map(name_map)
    prof = f.groupby("regime").agg(fires=("incident_c", "size"), growth_median=("rate_median", "median"),
                                   growth_peak=("rate_max", "median"), burstiness=("burstiness_cv", "median"),
                                   snapshots=("snapshots", "median"), size_cells=("new_cells_total", "median"),
                                   test_fires=("split", lambda s: int((s == "test").sum()))).reset_index()

    # Skill of both models on 2024 test fires, pooled per regime.
    pf = {}
    for m in ("anisofire_gat", "isotropic_gat"):
        p = pd.read_csv(Path(args.metrics_dir) / f"per_fire_{m}.csv")
        p = p.merge(f[["incident_c", "regime"]], on="incident_c", how="left")
        pf[m] = p
    skill = []
    for reg, g in pf["anisofire_gat"].groupby("regime"):
        gi = pf["isotropic_gat"][pf["isotropic_gat"]["regime"] == reg]
        w = g["n"] * g["prevalence"]
        row = {"regime": reg, "test_snapshots": len(g)}
        for nm, df in (("aniso", g), ("iso", gi)):
            ok = df["ap"].notna()
            ww = (df["n"] * df["prevalence"])[ok]
            row[f"ap_{nm}"] = float(np.average(df.loc[ok, "ap"], weights=ww)) if ww.sum() else float("nan")
            row[f"f1_{nm}"] = float(np.average(df["f1"].fillna(0), weights=df["n"] * df["prevalence"] + 1e-9))
        row["ap_gain_aniso_minus_iso"] = row["ap_aniso"] - row["ap_iso"]
        row["base_rate"] = float(np.average(g["prevalence"], weights=g["n"]))
        skill.append(row)
    skill = pd.DataFrame(skill)
    out = prof.merge(skill, on="regime", how="left").sort_values("growth_median")
    out.to_csv(OUT / "fire_regimes.csv", index=False)
    f.to_csv(OUT / "fire_regimes_per_fire.csv", index=False)
    json.dump({"k": int(k), "silhouette": scores, "features": list(feats)}, open(OUT / "fire_regimes_meta.json", "w"), indent=2)
    print(f"[regimes] k={k}, silhouette={ {kk: round(v, 3) for kk, v in scores.items()} }")
    print(out.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    cols = plt.cm.viridis(np.linspace(0.1, 0.9, len(order)))
    cmap = {name_map[r]: c for r, c in zip(order, cols)}
    for reg, g in f.groupby("regime"):
        ax[0].scatter(g["lon"], g["lat"], s=10 + 4 * np.log1p(g["new_cells_total"]), color=cmap[reg],
                      alpha=0.75, label=f"{reg} ({len(g)})", edgecolor="none")
    ax[0].set_xlabel("longitude (°)")
    ax[0].set_ylabel("latitude (°)")
    ax[0].set_title("727 NIROPS fires coloured by growth regime (Ward clustering)")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_aspect(1 / np.cos(np.radians(40)))
    o = out.dropna(subset=["ap_aniso"])
    xx = np.arange(len(o))
    ax[1].bar(xx - 0.2, o["ap_aniso"], 0.4, label="AnisoFire-GAT", color="#c2410c")
    ax[1].bar(xx + 0.2, o["ap_iso"], 0.4, label="Isotropic GAT", color="#9ca3af")
    ax[1].scatter(xx, o["base_rate"], marker="_", s=400, color="k", label="base rate", zorder=3)
    ax[1].set_xticks(xx)
    ax[1].set_xticklabels([f"{r}\n({int(n)} test snapshots)" for r, n in zip(o["regime"], o["test_snapshots"])], fontsize=8)
    ax[1].set_ylabel("AP on 2024 test fires")
    ax[1].set_title("Skill by fire regime")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "course_fire_regimes.png", dpi=140)
    print(f"[regimes] wrote {FIG / 'course_fire_regimes.png'}")
    return 0


# --------------------------------------------------------------------------- GRASS lab inputs
def cmd_grass_prep(args) -> int:
    """Write the inputs for ``scripts/grass_lab.py`` (one forecast of one fire).

    static.tif   LANDFIRE elevation + fuels on a 30 m EPSG:5070 grid
    lab.gpkg     layers: perim_t0, perim_t1, cells (forecast hexagons with prob,
                 observed), buildings (OSM)
    """
    import geopandas as gpd

    from anisofire import opendata

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.nirops)
    if src.is_file():  # e.g. gee/line_fire_perimeters.geojson (one fire, already extracted)
        per = gpd.read_file(src).rename(columns={"Incident_C": "incident_c", "UTC": "utc"})
        per = per[per["incident_c"] == args.fire]
    else:
        per = gpd.read_file(next(src.rglob("*.shp")), where=f"Incident_C = '{args.fire}'")
        per = per.rename(columns={"Incident_C": "incident_c", "UTC": "utc"})
    per["utc"] = pd.to_datetime(per["utc"], utc=True)
    per = per.to_crs(5070)
    per["geometry"] = per.geometry.make_valid()
    t0 = pd.Timestamp(args.t0)
    p0 = per.iloc[(per["utc"] - t0).abs().argsort()[:1]]
    p1 = per[per["utc"] > p0["utc"].iloc[0]].sort_values("utc").head(1)
    pred = next(Path("/kaggle/input").rglob("predictions_anisofire_gat_test.gpkg"), None) or Path(args.pred)
    cells = gpd.read_file(pred, where=f"incident_c='{args.fire}' AND t0='{args.t0}'").to_crs(5070)
    cells = cells[["cell_id", "prob", "observed", "candidate", "geometry"]].copy()
    for c in ("observed", "candidate"):
        cells[c] = cells[c].astype(int)
    grid = opendata.fire_grid(list(cells.geometry) + list(p1.geometry), buffer_m=args.buffer_m, resolution_m=args.res_m)
    stack, prov = opendata.fetch_landfire_stack(grid, fire_year=int(t0.year))
    opendata.write_stack(out / "static.tif", stack, grid, opendata.STATIC_STACK_ORDER)
    if args.osm and Path(args.osm).exists():
        shutil.copy(args.osm, out / "osm.geojson")
    osm = _overpass(gpd.GeoSeries(cells.geometry, crs=5070).to_crs(4326).total_bounds, out / "osm.geojson").to_crs(5070)
    p0[["utc", "geometry"]].assign(utc=p0["utc"].astype(str)).to_file(out / "lab.gpkg", layer="perim_t0")
    p1[["utc", "geometry"]].assign(utc=p1["utc"].astype(str)).to_file(out / "lab.gpkg", layer="perim_t1")
    cells.to_file(out / "lab.gpkg", layer="cells")
    osm[osm.kind == "building"][["name", "geometry"]].to_file(out / "lab.gpkg", layer="buildings")
    json.dump({"fire": args.fire, "t0": str(p0["utc"].iloc[0]), "t1": str(p1["utc"].iloc[0]),
               "grid": [grid.minx, grid.maxy, grid.width, grid.height, grid.resolution_m],
               "bands": list(opendata.STATIC_STACK_ORDER), "landfire": prov},
              open(out / "lab_meta.json", "w"), indent=2, default=str)
    print(f"[grass-prep] wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hotspots")
    h.add_argument("--models", nargs="+", default=["anisofire_gat", "isotropic_gat"])
    h.add_argument("--permutations", type=int, default=299)
    h.add_argument("--seed", type=int, default=42)
    h.add_argument("--map-fire", default="CA-BDF-012520_Line")
    h.add_argument("--map-t0", default="2024-09-09T12:00:00+00:00")
    p = sub.add_parser("perimeters")
    p.add_argument("--nirops", default=str(ROOT / "data" / "raw" / "nirops"))
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 3.0, 15.0, 30.0])
    p.add_argument("--tolerances", type=float, nargs="+", default=[1, 5, 15, 30, 90, 200])
    p.add_argument("--thin-sample", type=int, default=300)
    p.add_argument("--gps-sample", type=int, default=1000, help="random pairs for the positional-error test")
    p.add_argument("--presimplify-m", type=float, default=5.0)
    d = sub.add_parser("dnbr")
    d.add_argument("--nirops", default=str(ROOT / "data" / "raw" / "nirops"))
    d.add_argument("--fires", nargs="*", default=None)
    d.add_argument("--n-fires", type=int, default=8)
    d.add_argument("--n-panels", type=int, default=3)
    d.add_argument("--res-m", type=float, default=30.0)
    d.add_argument("--buffer-m", type=float, default=3000.0)
    d.add_argument("--max-items", type=int, default=4)
    d.add_argument("--burn-threshold", type=float, default=100.0, help="dNBR x1000 burned/unburned cut")
    e = sub.add_parser("exposure")
    e.add_argument("--model", default="anisofire_gat")
    e.add_argument("--fire", default="CA-BDF-012520_Line")
    e.add_argument("--t0", default="2024-09-09T12:00:00+00:00")
    e.add_argument("--prob", type=float, default=0.9, help="validation threshold of the model")
    e.add_argument("--buffer-m", type=float, default=500.0)
    for name in ("rf", "rules"):
        s = sub.add_parser(name)
        s.add_argument("--manifest", default=None)
        s.add_argument("--max-snapshots", type=int, default=1500)
        s.add_argument("--max-train-rows", type=int, default=600000)
        s.add_argument("--min-support", type=float, default=0.3)
        s.add_argument("--seed", type=int, default=42)
    mp = sub.add_parser("maup")
    mp.add_argument("--models", nargs="+", default=["anisofire_gat", "isotropic_gat"])
    mp.add_argument("--resolutions", type=int, nargs="+", default=[9, 8, 7])
    mp.add_argument("--threshold", type=float, default=0.9)
    mp.add_argument("--csv-dir", default=str(ROOT / "kaggle" / "out_train" / "qgis"))
    rg = sub.add_parser("regimes")
    rg.add_argument("--manifest", default=str(ROOT / "kaggle" / "out_train" / "manifests" / "graph_manifest.csv"))
    rg.add_argument("--metrics-dir", default=str(ROOT / "kaggle" / "out_train" / "metrics"))
    rg.add_argument("--k", type=int, default=None, help="number of regimes (default: best silhouette, 2-6)")
    gp = sub.add_parser("grass-prep")
    gp.add_argument("--nirops", default=str(ROOT / "data" / "raw" / "nirops"))
    gp.add_argument("--fire", default="CA-BDF-012520_Line")
    gp.add_argument("--t0", default="2024-09-09T12:00:00+00:00")
    gp.add_argument("--pred", default=str(ROOT / "kaggle" / "out_train" / "qgis" / "predictions_anisofire_gat_test.gpkg"))
    gp.add_argument("--out", default=str(ROOT / "outputs" / "grass_lab"))
    gp.add_argument("--res-m", type=float, default=30.0)
    gp.add_argument("--buffer-m", type=float, default=2000.0)
    gp.add_argument("--osm", default=str(ROOT / "gee" / "line_fire_osm.geojson"), help="cached OSM GeoJSON")
    args = ap.parse_args()
    return {"hotspots": cmd_hotspots, "perimeters": cmd_perimeters, "dnbr": cmd_dnbr,
            "exposure": cmd_exposure, "rf": cmd_rf, "rules": cmd_rules, "maup": cmd_maup,
            "grass-prep": cmd_grass_prep, "regimes": cmd_regimes}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
