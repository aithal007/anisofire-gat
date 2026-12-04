# AnisoFire-GAT

Forecasting where a wildfire will spread before the next aircraft flight, on a graph of H3 hexagons.

DAS 703 final project, Group 11.

- **Live demo:** https://aithal007.github.io/anisofire-gat/
- **Report (PDF):** https://aithal007.github.io/anisofire-gat/report.pdf
- **Slides:** [PPTX](https://aithal007.github.io/anisofire-gat/slides.pptx) · [PDF](https://aithal007.github.io/anisofire-gat/slides.pdf)

## Method

- Input: NIROPS fire perimeters, LANDFIRE fuels and terrain, Sentinel-2 NDVI/NBR, HRRR and GridMET weather.
- Graph: H3 resolution 9 cells within 9 rings (about 3 km) of the fire; 1-ring and 2-ring edges.
- Model: fuel-class embedding, GRU over the last 3 flights, FiLM on the time gap, 3 GATv2-style attention layers
  with a fixed bias for wind alignment, upslope and barriers.
- Split: 2020-2022 train, 2023 validation, 2024 test. The 0.9 cut-off was chosen on 2023.

## Test results (2024 fires)

| Model | AP | F1 | IoU |
|---|---|---|---|
| Persistence | 0.060 | 0.000 | 0.000 |
| GRASS r.ros + r.spread (uncalibrated) | 0.015 | 0.029 | 0.015 |
| Logistic regression | 0.093 | 0.155 | - |
| Random forest | 0.102 | 0.159 | - |
| ConvLSTM* | 0.216 | 0.316 | 0.188 |
| U-Net* | 0.260 | 0.330 | 0.198 |
| Isotropic GAT | 0.280 | 0.316 | 0.187 |
| Fusion: AnisoFire-GAT + r.spread | 0.283 | 0.344 | 0.208 |
| AnisoFire-GAT | 0.284 | 0.326 | 0.195 |

\*Scored on a 90 m square grid, so not directly comparable with the hexagon models.

The isotropic baseline has no physics bias and no 2-ring edges, but still receives wind features. The lead of
AnisoFire-GAT over it is small and the 95% confidence intervals overlap.

## Run

```bash
pip install -e ".[geo,db,hrrr,torch]"
python scripts/01_ingest_nirops.py --input data/raw/nirops/extracted
python scripts/02b_fetch_open_data.py
python scripts/05_build_cases.py --help
python scripts/04_grass_ros.py --help      # needs GRASS GIS
python scripts/06_build_graphs.py
python scripts/07_train.py --model anisofire_gat --config configs/kaggle.yaml
python scripts/08_evaluate.py --split test
```

| Path | Contents |
|---|---|
| `src/anisofire/` | model, features, graphs, training, metrics |
| `scripts/` | pipeline steps, spatial analyses, GRASS lab |
| `sql/` | PostGIS schema, growth pairs, checks |
| `qgis/` | map styles |
| `docs/` | web demo |

## Data

NIROPS perimeters: Magstadt et al., [doi:10.17632/95rj5d379g.1](https://doi.org/10.17632/95rj5d379g.1), CC BY 4.0.
The files in `docs/data/` are derived from it (rasterised and aggregated to H3) together with model predictions.
Roads and buildings: © OpenStreetMap contributors, ODbL. Raw data is not included in this repository.

Research project, not for emergency decisions.
