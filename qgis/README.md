# QGIS deliverables

The evaluation export writes one GeoPackage with all test predictions and a CSV
with WKT. QGIS can load either; GeoPackage is preferred.

## Layers and fields

| Field | Meaning |
|---|---|
| `incident_c` | NIROPS incident key; use this to filter one fire |
| `cell_id` | H3 res-9 cell |
| `t0`, `t1` | valid-time interval of the growth pair |
| `prob` | model probability for the candidate cell |
| `predicted` | `prob >= threshold` at the validation-selected threshold |
| `observed` | observed burned at `t1` |
| `candidate` | cell was unburned at `t0` and burnable; metrics are computed here |
| `burnable` | FBFM13 is a standard fuel model and not water |
| `residual` | `observed - prob` |

## Applying styles

1. Open `outputs/qgis/predictions_<tag>_test.gpkg` in QGIS.
2. Right-click the layer → **Properties → Symbology → Style → Load Style…**
3. Load `anisofire_cells.qml` for calibrated probability, or
   `anisofire_residual.qml` for spatial residual diagnostics.
4. Filter to one fire with `"incident_c" = '...'`; do not compare fires on
   different `t0`/`t1` intervals without checking `dt_hours` in the metrics CSV.

## Recommended map set

| Map | Layer | Style |
|---|---|---|
| Predicted spread probability | H3 cells, one test fire | `anisofire_cells.qml` |
| Observed vs predicted | H3 cells + observed burn perimeter | cells + outline |
| Residual map | H3 cells | `anisofire_residual.qml` |
| Terrain/fuel context | DEM hillshade + FBFM13 | QGIS native |
| Boundary error | predicted/observed union boundaries | line overlay |

For a static map, use EPSG:5070 (CONUS Albers) and a local inset; do not use Web
Mercator for area comparisons.

## Honest caveats to put on the map

- NIROPS starts after a fire is moderate/large; the first perimeter is not ignition.
- The last NIROPS perimeter is often not the final fire size.
- H3 res-9 cells are ~10.53 ha; sub-cell spread is not resolved.
- The active-domain boundary clips the candidate set; boundary metrics near the
  buffer edge are optimistic.
- LANDFIRE is a reference-year fuel layer, not a fire-year observation.
