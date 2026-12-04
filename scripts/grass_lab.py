"""GRASS GIS lab on one forecast of one 2024 test fire (DAS 703 Lectures 2-6).

Run inside a GRASS session, after ``12_course_analyses.py grass-prep``:

    grass --tmp-location EPSG:5070 --exec python scripts/grass_lab.py outputs/grass_lab

Every step is a standard GRASS module, so the lab doubles as a worked example of
the course's analysis-function taxonomy (Lecture 6):

  classification / retrieval / measurement  r.mapcalc, r.univar, r.stats, v.to.db, v.select
  overlay                                   v.overlay (growth ring = P(t+1) NOT P(t)), r.mapcalc
  neighbourhood                             r.slope.aspect, r.neighbors, v.buffer, r.contour
  connectivity / visibility                 r.viewshed (successor of r.los in the Lecture 2 slides)

The visibility step is a small spatial decision support system (Lecture 1,
"siting facilities"): which hill-top would a fire lookout use to watch the most
cells the model predicts will burn next?
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import grass.script as gs

LAB = Path(sys.argv[1]).resolve()
OUT = LAB / "results"
OUT.mkdir(parents=True, exist_ok=True)
GPKG = str(LAB / "lab.gpkg")
LOG: list[str] = []


def run(module: str, **kw):
    LOG.append(module)
    return gs.run_command(module, quiet=True, overwrite=True, **kw)


def read(module: str, **kw) -> str:
    LOG.append(module)
    return gs.read_command(module, quiet=True, **kw)


def univar(rast: str) -> dict:
    return {k: float(v) for k, v in gs.parse_command("r.univar", map=rast, flags="g").items() if v not in ("", "nan")}


def main() -> int:
    meta = json.load(open(LAB / "lab_meta.json"))
    summary: dict = {"fire": meta["fire"], "t0": meta["t0"], "t1": meta["t1"]}

    # ---- import (Lecture 4: GDAL for raster, OGR for vector) ----------------
    run("r.in.gdal", input=str(LAB / "static.tif"), output="static")
    run("g.rename", raster="static.1,elev")
    run("g.rename", raster="static.2,fbfm13")
    run("g.region", raster="elev")
    for layer in ("perim_t0", "perim_t1", "cells", "buildings"):
        run("v.in.ogr", input=GPKG, layer=layer, output=layer, flags="o")

    # ---- neighbourhood / topographic functions (Lecture 6) ------------------
    run("r.slope.aspect", elevation="elev", slope="slope", aspect="aspect", format="degrees")
    run("r.neighbors", input="slope", output="slope_mean7", method="average", size=7)
    run("r.neighbors", input="elev", output="roughness", method="stddev", size=5)
    run("r.relief", input="elev", output="relief", zscale=2)
    run("r.contour", input="elev", output="contours", step=100)  # Lecture 3: isolines = vector field
    summary["elevation_m"] = {k: univar("elev")[k] for k in ("min", "max", "mean")}

    # ---- vector -> raster conversion and map algebra (Lectures 2, 3) --------
    run("v.to.rast", input="cells", output="prob", use="attr", attribute_column="prob")
    run("v.to.rast", input="cells", output="obs", use="attr", attribute_column="observed")
    run("v.to.rast", input="cells", output="cand", use="attr", attribute_column="candidate")
    run("r.mapcalc", expression="pred = if(cand == 1 && prob >= 0.9, 1, null())")
    run("r.mapcalc", expression=(
        "outcome = if(cand != 1, null(), if(prob >= 0.9 && obs == 1, 1, "
        "if(prob >= 0.9, 2, if(obs == 1, 3, null()))))"))
    gs.write_command("r.colors", map="outcome", rules="-", stdin="1 21:128:61\n2 234:138:12\n3 30:58:138\n")
    gs.write_command("r.category", map="outcome", separator=":", rules="-",
                     stdin="1:hit\n2:false alarm\n3:missed\n")
    LOG.append("r.category")
    stats = read("r.stats", input="outcome", flags="acn", separator="|")
    summary["outcome_km2"] = {
        {"1": "hit", "2": "false_alarm", "3": "missed"}[row.split("|")[0]]: float(row.split("|")[1]) / 1e6
        for row in stats.strip().splitlines() if row
    }

    # ---- zonal statistics: what terrain do hits, false alarms, misses sit on?
    zonal = read("r.univar", map="slope", zones="outcome", flags="t", separator="|").strip().splitlines()
    hdr = zonal[0].split("|")
    summary["slope_by_outcome_deg"] = {}
    for line in zonal[1:]:
        rec = dict(zip(hdr, line.split("|")))
        summary["slope_by_outcome_deg"][rec.get("label") or rec["zone"]] = round(float(rec["mean"]), 2)

    # ---- vector overlay: growth ring = P(t+1) NOT P(t) (Lecture 6) ----------
    run("v.overlay", ainput="perim_t1", binput="perim_t0", operator="not", output="growth")
    area = read("v.to.db", map="growth", option="area", units="kilometers", flags="p", separator="|")
    summary["growth_ring_km2"] = sum(float(r.split("|")[1]) for r in area.strip().splitlines()[1:] if "|" in r)

    # ---- buffer + retrieval: exposed buildings (Lecture 1 SDSS, Lecture 6) --
    run("r.to.vect", input="pred", output="pred_zone", type="area", flags="s")
    run("v.buffer", input="pred_zone", output="alert", distance=500)
    run("v.select", ainput="buildings", binput="alert", output="exposed", operator="overlap")
    topo = gs.vector_info_topo("exposed")
    summary["buildings_in_500m_alert_zone"] = int(topo.get("centroids", 0) or topo.get("areas", 0))
    summary["buildings_total"] = int(gs.vector_info_topo("buildings").get("centroids", 0))

    # ---- visibility: lookout siting with r.viewshed (Lecture 2 r.los) -------
    run("r.neighbors", input="elev", output="elev_max", method="maximum", size=51)
    run("r.mapcalc", expression="peak = if(elev == elev_max, elev, null())")
    peaks = []
    for row in read("r.out.xyz", input="peak", separator="|").strip().splitlines():
        x, y, z = (float(v) for v in row.split("|"))
        peaks.append((z, x, y))
    peaks.sort(reverse=True)
    chosen: list[tuple[float, float, float]] = []
    for z, x, y in peaks:  # greedy: highest peaks at least 3 km apart
        if all((x - cx) ** 2 + (y - cy) ** 2 >= 3000.0 ** 2 for _, cx, cy in chosen):
            chosen.append((z, x, y))
        if len(chosen) >= 8:
            break
    sites = []
    n_pred = univar("pred").get("n", 0.0)
    for i, (z, x, y) in enumerate(chosen):
        name = f"vs_{i}"
        run("r.viewshed", input="elev", output=name, coordinates=(x, y), observer_elevation=15,
            max_distance=25000, flags="b")
        run("r.mapcalc", expression=f"vis_pred_{i} = if({name} == 1 && isnull(pred) == 0, 1, null())")
        seen = univar(f"vis_pred_{i}").get("n", 0.0)
        sites.append({"site": i, "x": x, "y": y, "elev_m": z, "predicted_cells_visible_pct": 100.0 * seen / max(n_pred, 1.0)})
    best = max(sites, key=lambda s: s["predicted_cells_visible_pct"]) if sites else None
    summary["lookout_sites"] = sites
    summary["best_lookout"] = best

    # ---- exports (interoperability with QGIS) -------------------------------
    run("r.out.gdal", flags="f", input="outcome", output=str(OUT / "outcome.tif"), format="GTiff", type="Byte")
    run("r.out.gdal", flags="f", input="slope_mean7", output=str(OUT / "slope_mean7.tif"), format="GTiff", type="Float32")
    for v in ("growth", "alert", "exposed", "contours"):
        run("v.out.ogr", input=v, output=str(OUT / "grass_lab.gpkg"), output_layer=v, format="GPKG",
            flags="a" if (OUT / "grass_lab.gpkg").exists() else "")
    if best:
        run("r.out.gdal", flags="f", input=f"vs_{best['site']}", output=str(OUT / "best_viewshed.tif"), format="GTiff", type="Byte")

    json.dump(summary, open(OUT / "grass_lab_summary.json", "w"), indent=2)

    # ---- cartography by GRASS itself: legend, scale bar, north arrow --------
    os.environ.update({"GRASS_RENDER_IMMEDIATE": "cairo", "GRASS_RENDER_FILE": str(OUT / "grass_lab_map.png"),
                       "GRASS_RENDER_WIDTH": "1400", "GRASS_RENDER_HEIGHT": "1100",
                       "GRASS_RENDER_FILE_READ": "TRUE", "GRASS_RENDER_TRUECOLOR": "TRUE"})
    png = OUT / "grass_lab_map.png"
    if png.exists():
        png.unlink()
    run("d.rast", map="relief")
    if best:
        run("r.to.vect", input=f"vs_{best['site']}", output="vs_best", type="area")
        run("d.vect", map="vs_best", type="boundary", color="80:80:200", width=1)
    run("d.vect", map="contours", color="150:150:150", width=1)
    run("d.rast", map="outcome", values="1-3")
    run("d.vect", map="perim_t0", type="boundary", color="black", width=2)
    run("d.vect", map="alert", type="boundary", color="200:0:0", width=1)
    run("d.vect", map="exposed", type="area", fill_color="0:90:255", color="0:90:255")
    if best:
        gs.write_command("v.in.ascii", input="-", output="lookout", separator="|", overwrite=True, quiet=True,
                         stdin=f"{best['x']}|{best['y']}\n")
        run("d.vect", map="lookout", icon="basic/triangle", size=22, fill_color="yellow", color="black")
    run("d.legend", raster="outcome", at=(5, 25, 2, 5), fontsize=14, flags="c")
    run("d.barscale", at=(70, 6), length=5, units="kilometers", style="solid")
    run("d.northarrow", at=(92, 88), style="1a")
    run("d.text", text=f"{meta['fire'].split('_', 1)[-1]} Fire forecast {meta['t0'][:16]} UTC (GRASS GIS)",
        at=(2, 96), size=2.4, color="black")
    summary["grass_modules_used"] = sorted(set(LOG) | {"d.rast", "d.vect", "d.legend", "d.barscale", "d.northarrow", "d.text"})
    json.dump(summary, open(OUT / "grass_lab_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
