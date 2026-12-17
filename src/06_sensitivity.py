"""Stage 8 (s.9.8): 12 scenarios (2 grids x 3 schemes x 2 significance rules), robust hotspots,
leave-one-indicator-out, and a distance sanity check against Lalitpur's proposed pilot docks."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).parent))
from config import COMPONENTS, CRS, GPKG, SCHEMES, TAB
from lib import components, gistar, hot, pbsdi, queen, zone_name

g250 = gpd.read_file(GPKG, layer="grid250_typed")
g500 = gpd.read_file(GPKG, layer="grid500_idx")
w250, w500 = queen(g250), queen(g500)
RULES = ("fdr05", "raw01")

# Gi* is computed once per (grid, scheme); the two significance rules reuse it.
hot_cols = {}
for gname, g, w in (("250", g250, w250), ("500", g500, w500)):
    for s in SCHEMES:
        gi = gistar(g[f"pbsdi_{s}"], w)
        for r in RULES:
            h = hot(gi, r).values
            if gname == "500":  # map 500 m result onto the 250 m cells it contains
                key = dict(zip(zip(g.ix, g.iy), h))
                h = np.array([key.get((a // 2, b // 2), False) for a, b in zip(g250.ix, g250.iy)])
            hot_cols[f"{gname}m|{s}|{r}"] = h
H = pd.DataFrame(hot_cols)
g250["hot_share"] = H.mean(axis=1).values
g250["robust"] = g250["hot_share"] >= 0.8
print(f"12 scenarios; hot cells per scenario:\n{H.sum().to_string()}", flush=True)
print(f"cells hot in >=1 scenario: {(H.any(axis=1)).sum()}, robust (>=80%): {g250.robust.sum()}", flush=True)
H.sum().rename("hot_cells_250m").to_csv(TAB / "scenario_hot_counts.csv")
# pairwise Jaccard between scenarios
J = pd.DataFrame({a: {b: (H[a] & H[b]).sum() / max(1, (H[a] | H[b]).sum()) for b in H} for a in H}).round(3)
J.to_csv(TAB / "scenario_jaccard.csv")

# ------------------------------------------------ leave-one-indicator-out (equal weights, 250 m, FDR)
comp = components(g250)
base = g250["robust"].values
loo = []
for c in COMPONENTS:
    gi = gistar(pbsdi(comp, SCHEMES["equal"], omit=c), w250)
    h = hot(gi, "fdr05").values
    g250[f"hot_without_{c}"] = h
    loo.append(dict(dropped=c, hot_cells=int(h.sum()),
                    robust_cells_still_hot=int((h & base).sum()),
                    share_of_robust_retained=float((h & base).sum() / max(1, base.sum()))))
loo = pd.DataFrame(loo)
loo.to_csv(TAB / "leave_one_out.csv", index=False)
print(loo.round(3).to_string(), flush=True)
g250["loo_retained"] = g250[[f"hot_without_{c}" for c in COMPONENTS]].sum(axis=1)  # of 5 drops, how many keep it hot
g250["single_indicator_dependent"] = g250["robust"] & (g250["loo_retained"] < 5)

# ------------------------------------------------ robust hotspot zones + profile
robust = g250[g250.robust]
rz = []
if len(robust):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(g250.robust.values)
    n, lab = connected_components(csr_matrix(w250.sparse[idx][:, idx]), directed=False)
    g250["robust_zone"] = 0
    g250.loc[g250.index[idx], "robust_zone"] = lab + 1
    pl = gpd.read_file(GPKG, layer="places")
    pl["name"] = pl["name_en"].fillna(pl["name"])
    for z, d in g250[g250.robust_zone > 0].groupby("robust_zone"):
        geom = d.geometry.union_all()
        nm, inside = zone_name(geom, pl)
        rz.append(dict(robust_zone=z, name=nm, places_inside=inside, n_cells=len(d), area_km2=d.inside_km2.sum(),
                       population=d["pop"].sum(), mean_pbsdi=d.pbsdi_equal.mean(),
                       mean_hot_share=d.hot_share.mean(),
                       dominant_type=d.type_label.mode().iat[0],
                       **{k: d[k].mean() for k in COMPONENTS}, geometry=geom))
    rzg = gpd.GeoDataFrame(rz, crs=CRS)
    rzg.to_file(GPKG, layer="robust_zones", driver="GPKG")
    rzg.drop(columns="geometry").round(3).to_csv(TAB / "robust_zones.csv", index=False)
    print(rzg.drop(columns="geometry").round(2).to_string(), flush=True)
else:
    g250["robust_zone"] = 0

# ------------------------------------------------ sanity check: Lalitpur proposed pilot docks (approximate coords)
DOCKS = {"Pulchowk": (85.3175, 27.6785), "Bagalamukhi": (85.3190, 27.6690),
         "Patan Sundhara": (85.3249, 27.6733), "Lagankhel": (85.3220, 27.6667)}
dk = gpd.GeoDataFrame({"dock": list(DOCKS)}, geometry=[Point(v) for v in DOCKS.values()], crs=4326).to_crs(CRS)
if len(robust):
    ru = robust.geometry.union_all()
    dk["dist_to_nearest_robust_cell_m"] = dk.geometry.distance(ru).round(0)
    cell = g250.geometry.union_all()
    dk["hot_share_of_containing_cell"] = [
        float(g250.loc[g250.contains(p), "hot_share"].max()) if g250.contains(p).any() else np.nan
        for p in dk.geometry]
dk.drop(columns="geometry").to_csv(TAB / "pilot_dock_check.csv", index=False)
print(dk.drop(columns="geometry").to_string(), flush=True)

g250.to_file(GPKG, layer="grid250_final", driver="GPKG")
(TAB / "sensitivity_summary.json").write_text(json.dumps(dict(
    n_scenarios=H.shape[1], cells_hot_any=int(H.any(axis=1).sum()), cells_hot_all=int(H.all(axis=1).sum()),
    robust_cells=int(g250.robust.sum()), robust_area_km2=float(robust.inside_km2.sum()) if len(robust) else 0,
    robust_population=float(robust["pop"].sum()) if len(robust) else 0,
    n_robust_zones=len(rz)), indent=2))
