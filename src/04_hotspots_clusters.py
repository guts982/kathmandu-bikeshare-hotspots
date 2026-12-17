"""Stages 5-6 (s.9.5-9.6): Gi*, LISA, hotspot zones; DBSCAN/HDBSCAN on raw activity points; agreement."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).parent))
from config import COMPONENTS, CRS, GPKG, TAB
from lib import gistar, hot, lisa, queen, zone_name

g = gpd.read_file(GPKG, layer="grid250_idx")
study = gpd.read_file(GPKG, layer="boundary").query("name == 'study_area'").geometry.iloc[0]
w = queen(g)

# ------------------------------------------------------------------ Gi* and LISA (headline = equal weights)
gi = gistar(g["pbsdi_equal"], w)
li = lisa(g["pbsdi_equal"], w)
g = pd.concat([g, gi, li], axis=1)
g["hot_fdr"] = hot(gi, "fdr05").values
print(f"Gi* hot cells (FDR 0.05): {g.hot_fdr.sum()} / {len(g)}; LISA HH: {(g.lisa_cluster=='HH').sum()}, "
      f"HL: {(g.lisa_cluster=='HL').sum()}, LH: {(g.lisa_cluster=='LH').sum()}", flush=True)

# ------------------------------------------------------------------ hotspot zones = connected hot cells
hot_idx = np.flatnonzero(g.hot_fdr.values)
g["zone"] = 0
if len(hot_idx):
    sub = w.sparse[hot_idx][:, hot_idx]
    n, lab = connected_components(csr_matrix(sub), directed=False)
    g.loc[g.index[hot_idx], "zone"] = lab + 1

# name zones by nearest OSM place (saved by stage 1)
pl = gpd.read_file(GPKG, layer="places")
pl["name"] = pl["name_en"].fillna(pl["name"])
pl = pl[["name", "place", "geometry"]]

rows = []
for z, d in g[g.zone > 0].groupby("zone"):
    geom = d.geometry.union_all()
    name, inside = zone_name(geom, pl)
    rows.append(dict(zone=z, name=name, places_inside=inside, n_cells=len(d), area_km2=d.inside_km2.sum(), population=d["pop"].sum(),
                     mean_pbsdi=d.pbsdi_equal.mean(), **{k: d[k].mean() for k in COMPONENTS},
                     geometry=geom))
zones = gpd.GeoDataFrame(rows, crs=CRS) if rows else gpd.GeoDataFrame(columns=["zone", "geometry"], crs=CRS)

# ------------------------------------------------------------------ density clustering on raw points
pts = pd.concat([
    gpd.read_file(GPKG, layer="poi_education").assign(cat="education"),
    gpd.read_file(GPKG, layer="poi_commercial").assign(cat="commercial"),
    gpd.read_file(GPKG, layer="transit").assign(cat="transit")], ignore_index=True)[["cat", "geometry"]]
XY = np.c_[pts.geometry.x, pts.geometry.y]
print(f"{len(pts)} activity points", flush=True)

MIN_S = 10
kd = np.sort(NearestNeighbors(n_neighbors=MIN_S).fit(XY).kneighbors(XY)[0][:, -1])
pd.Series(kd).describe().to_csv(TAB / "kdistance_summary.csv")
np.save(TAB / "kdistance.npy", kd)


def run(labels):
    cl = labels[labels >= 0]
    return dict(n_clusters=int(len(set(cl))), noise_share=float((labels < 0).mean()),
                median_size=float(np.median(np.bincount(cl))) if len(cl) else 0)


def plateau_pick(table, key):
    """Pick the interior setting whose labels agree best with BOTH neighbouring settings (mean ARI), i.e.
    the most stable point of the sweep (s.9.6), among settings with 10-70% noise. Endpoints are excluded
    because they have only one neighbour."""
    ari = table["ari_vs_prev"].values
    score = np.full(len(table), -np.inf)
    for i in range(1, len(table) - 1):
        score[i] = (ari[i] + ari[i + 1]) / 2
    ok = (table["noise_share"].between(0.10, 0.70) & (table["n_clusters"] > 1)).values
    score[~ok] = -np.inf
    table["neighbour_ari"] = np.where(np.isfinite(score), score, np.nan)
    return table.iloc[int(np.argmax(score))][key]


eps_grid = np.arange(40, 301, 20)
db = {e: DBSCAN(eps=e, min_samples=MIN_S).fit_predict(XY) for e in eps_grid}
db_tab = pd.DataFrame([dict(eps=e, **run(l)) for e, l in db.items()])
db_tab["ari_vs_prev"] = [np.nan] + [adjusted_rand_score(db[a], db[b]) for a, b in zip(eps_grid[:-1], eps_grid[1:])]
eps_star = plateau_pick(db_tab, "eps")

mcs_grid = [15, 25, 40, 60, 100, 150]
hd = {m: HDBSCAN(min_cluster_size=m, min_samples=MIN_S).fit_predict(XY) for m in mcs_grid}
hd_tab = pd.DataFrame([dict(min_cluster_size=m, **run(l)) for m, l in hd.items()])
hd_tab["ari_vs_prev"] = [np.nan] + [adjusted_rand_score(hd[a], hd[b]) for a, b in zip(mcs_grid[:-1], mcs_grid[1:])]
mcs_star = plateau_pick(hd_tab, "min_cluster_size")
db_tab.to_csv(TAB / "dbscan_sweep.csv", index=False)
hd_tab.to_csv(TAB / "hdbscan_sweep.csv", index=False)
print(db_tab.round(3).to_string(), "\n-> eps* =", eps_star, flush=True)
print(hd_tab.round(3).to_string(), "\n-> min_cluster_size* =", mcs_star, flush=True)

pts["dbscan"] = db[eps_star]
pts["hdbscan"] = hd[mcs_star]
comp_rows = []
for m in ("dbscan", "hdbscan"):
    c = pts[pts[m] >= 0].groupby([m, "cat"]).size().unstack(fill_value=0)
    c.insert(0, "method", m)
    comp_rows.append(c.reset_index().rename(columns={m: "cluster"}))
pd.concat(comp_rows).to_csv(TAB / "activity_cluster_composition.csv", index=False)


def cluster_polys(method):
    ps = []
    for c, d in pts[pts[method] >= 0].groupby(method):
        ps.append(dict(cluster=int(c), n_points=len(d), geometry=d.geometry.union_all().convex_hull.buffer(50)))
    return gpd.GeoDataFrame(ps, crs=CRS)


cpoly = {m: cluster_polys(m) for m in ("dbscan", "hdbscan")}

# ------------------------------------------------------------------ agreement with Gi* zones (s.9.6)
agree = {}
for m, cp in cpoly.items():
    cp_union = cp.geometry.union_all() if len(cp) else None
    in_cl = g.geometry.intersects(cp_union).values if cp_union is not None else np.zeros(len(g), bool)
    g[f"cluster_{m}"] = in_cl
    hotc = g.hot_fdr.values
    jac = (in_cl & hotc).sum() / max(1, (in_cl | hotc).sum())
    zs, cs = zones, cp
    z_with = int(sum(zs.geometry.intersects(cp_union))) if len(zs) and cp_union is not None else 0
    c_in = int(sum(cs.geometry.intersects(zs.geometry.union_all()))) if len(zs) and len(cs) else 0
    agree[m] = dict(cell_jaccard=float(jac), n_zones=len(zs), zones_with_cluster=z_with,
                    zones_without_cluster_residential=len(zs) - z_with, n_clusters=len(cs),
                    clusters_in_zone=c_in, clusters_outside_zone_destination=len(cs) - c_in)
    if len(zs):
        zones[f"has_{m}"] = zs.geometry.intersects(cp_union).values
print(json.dumps(agree, indent=1), flush=True)

g.to_file(GPKG, layer="grid250_hot", driver="GPKG")
zones.to_file(GPKG, layer="hotspot_zones", driver="GPKG")
pts.to_file(GPKG, layer="activity_points_clustered", driver="GPKG")
for m, cp in cpoly.items():
    cp.to_file(GPKG, layer=f"clusters_{m}", driver="GPKG")
zones.drop(columns="geometry").round(3).to_csv(TAB / "hotspot_zones.csv", index=False)
(TAB / "clustering_summary.json").write_text(json.dumps(dict(
    eps_selected=float(eps_star), hdbscan_min_cluster_size_selected=int(mcs_star), min_samples=MIN_S,
    dbscan=run(db[eps_star]), hdbscan=run(hd[mcs_star]), agreement=agree,
    lisa_counts=g.lisa_cluster.value_counts().to_dict(), gi_hot_cells=int(g.hot_fdr.sum())), indent=2))
