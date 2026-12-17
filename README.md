# Robust, open-data identification of bicycle-sharing station hotspots in Kathmandu

Code, data and results for the MSc thesis of Amit Kumar Karn (240754), MSc Data Science and Computational Intelligence, Softwarica College of IT & E-Commerce, in collaboration with Coventry University. Module STW7048CEM. Supervisor: Manoj Shrestha.

Kathmandu has no public bike-sharing system and no published trip records. This project uses open data to find where demand for station-based bike sharing is likely to concentrate, and tests how far the answer depends on the analyst's own choices.

## Main results

- **Ten hotspot zones.** In the main analysis (250 m grid, equal weights), 172 cells are hot, and 84% of them lie inside the Ring Road. Global Moran's I is 0.55–0.65 (p = 0.001) in every configuration.
- **A robust core of 93 cells (5.8 km²).** These are hot in at least 10 of 12 scenarios. Four zones hold 89 of them: the old core, Baneshwar, Koteshwar and Chabahil.
- **Grid size matters more than weighting.** Changing only the grid keeps 35% of the hotspot map on average. Changing only the weights keeps 73%.
- **Patan depends on scale.** It is hot at 250 m and never at 500 m.

![Robust hotspots](outputs/figures/fig07_robust_hotspots.png)

The index measures potential demand, not observed trips. It has not been validated against ridership, because no public trip data exist.

## Method

| Stage | Script | What it does |
| --- | --- | --- |
| 1 | `src/01_acquire.py` | Extracts the OpenStreetMap layers, derives the Ring Road boundary, reads population and elevation |
| 2 | `src/02_grid_features.py` | Builds aligned 250 m and 500 m grids and the features for each cell |
| 3 | `src/03_index.py` | Builds the demand index under three weightings; computes Global Moran's I |
| 4 | `src/04_hotspots_clusters.py` | Getis-Ord Gi* and LISA hotspots; DBSCAN and HDBSCAN on the raw points |
| 5 | `src/05_typology.py` | K-Means typology of urban form |
| 6 | `src/06_sensitivity.py` | 12 scenarios, robust cells, leave-one-out test, check of Lalitpur's proposed docks |
| 7 | `src/07_maps.py` | Figures |

`src/config.py` holds the settings (projection, buffer, cell sizes, weights, random seed). `src/lib.py` holds the shared functions.

## Run it

Python 3.14 was used. Run from the repository folder:

```bash
python -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.txt

.venv/bin/python src/02_grid_features.py
.venv/bin/python src/03_index.py
.venv/bin/python src/04_hotspots_clusters.py
.venv/bin/python src/05_typology.py
.venv/bin/python src/06_sensitivity.py
.venv/bin/python src/07_maps.py
```

Stage 1 is not needed for this, because its output is already in `data/kathmandu.gpkg`. To run stage 1 from the source data, download `nepal-latest.osm.pbf` from [Geofabrik](https://download.geofabrik.de/asia/nepal.html) into `data/raw/`, delete `data/kathmandu.gpkg`, and run `src/01_acquire.py`. Geofabrik updates the file daily, so a new download can give slightly different counts.

## Folders

- `data/`: the processed layers (`kathmandu.gpkg`), the clipped population and elevation rasters, and `manifest.json` with the source, retrieval time and size of each input
- `outputs/tables/`: the results as CSV and JSON
- `outputs/figures/`: the maps and charts
- `outputs/log_*.txt`: the console output of stages 4 to 7
- `thesis/`: the submitted thesis (PDF)
- `presentation/`: the defence slides

## Data sources and licences

- **OpenStreetMap**, Nepal extract by Geofabrik. © OpenStreetMap contributors, [Open Database License](https://www.openstreetmap.org/copyright). `data/kathmandu.gpkg` is derived from it and is shared under the same licence.
- **High Resolution Settlement Layer**, Meta and CIESIN. Population, used only as a relative measure.
- **Copernicus DEM GLO-30**, European Space Agency / Copernicus Programme. Elevation.

No personal data and no company data were used.
