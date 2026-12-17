"""Stages 3-4 (s.9.3-9.4): preprocessing, correlation screening, PBSDI under 3 schemes, Global Moran's I."""
import json
import sys
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
from config import COMPONENTS, GPKG, SCHEMES, TAB
from lib import components, global_moran, pbsdi, queen

res = {}
for layer in ("grid250", "grid500"):
    g = gpd.read_file(GPKG, layer=layer)
    comp = components(g)
    for k in COMPONENTS:
        g[k] = comp[k]
    for s, w in SCHEMES.items():
        g[f"pbsdi_{s}"] = pbsdi(comp, w)
    g.to_file(GPKG, layer=layer + "_idx", driver="GPKG")

    # Spearman correlation screening (s.9.3) on log-transformed raw indicators and on components
    raw = np.log1p(g[["pop_dens", "edu_dens", "com_dens", "transit_dens", "bldg_dens", "health_dens",
                      "rec_dens", "inter_dens", "road_dens_km"]]).join(g[["bldg_cover", "dist_transit_m",
                                                                         "slope_deg"]])
    raw.corr("spearman").round(2).to_csv(TAB / f"{layer}_spearman_indicators.csv")
    cc = comp.corr("spearman").round(2)
    cc.to_csv(TAB / f"{layer}_spearman_components.csv")
    flagged = [(a, b, float(cc.loc[a, b])) for a, b in combinations(COMPONENTS, 2) if abs(cc.loc[a, b]) > 0.8]

    # Scheme agreement (s.9.4): Spearman and top-10% overlap
    cols = [f"pbsdi_{s}" for s in SCHEMES]
    rho = g[cols].corr("spearman").round(3)
    rho.to_csv(TAB / f"{layer}_scheme_spearman.csv")
    top = {c: set(g.index[g[c] >= g[c].quantile(0.9)]) for c in cols}
    ov = pd.DataFrame({a: {b: len(top[a] & top[b]) / len(top[a] | top[b]) for b in cols} for a in cols}).round(3)
    ov.to_csv(TAB / f"{layer}_scheme_top10_jaccard.csv")

    # PCA-derived weights as a data-driven comparison
    pca = PCA(1).fit(comp.values)
    ld = np.abs(pca.components_[0])
    pcaw = dict(zip(COMPONENTS, (ld / ld.sum()).round(3)))

    w = queen(g)
    res[layer] = dict(
        n_cells=len(g), islands=len(w.islands), flagged_corr_gt_0_8=flagged, pca_weights=pcaw,
        pca_explained=float(pca.explained_variance_ratio_[0]),
        moran={s: global_moran(g[f"pbsdi_{s}"], w) for s in SCHEMES},
    )
    print(layer, json.dumps(res[layer], indent=1), flush=True)
    print(rho, "\n", ov, flush=True)

(TAB / "index_summary.json").write_text(json.dumps(res, indent=2))
