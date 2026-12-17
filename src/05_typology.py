"""Stage 7 (s.9.7): K-Means urban typology on standardised cell features (not on the index)."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import GPKG, SEED, TAB
from lib import queen

g = gpd.read_file(GPKG, layer="grid250_hot")
FEATS = ["pop_dens", "edu_dens", "com_dens", "health_dens", "rec_dens", "transit_dens", "bldg_dens",
         "bldg_cover", "inter_dens", "road_dens_km", "dist_transit_m", "slope_deg"]
LOGGED = [f for f in FEATS if f not in ("bldg_cover", "slope_deg")]
X = g[FEATS].copy()
X[LOGGED] = np.log1p(X[LOGGED])
Z = StandardScaler().fit_transform(X)

rows = []
fits = {}
for k in range(3, 9):
    km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
    sizes = np.bincount(km.labels_, minlength=k) / len(Z)
    rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(Z, km.labels_),
                     davies_bouldin=davies_bouldin_score(Z, km.labels_),
                     calinski_harabasz=calinski_harabasz_score(Z, km.labels_),
                     min_cluster_share=sizes.min(), valid=bool(sizes.min() >= 0.03)))
    fits[k] = km
ev = pd.DataFrame(rows)
ev.to_csv(TAB / "kmeans_k_selection.csv", index=False)
print(ev.round(3).to_string(), flush=True)
cand = ev[ev.valid]
k = int(cand.loc[cand.silhouette.idxmax(), "k"])
print("selected k =", k, flush=True)
km = fits[k]

# bootstrap stability: refit on 80% subsamples, predict all cells, ARI vs full fit
rng = np.random.default_rng(SEED)
aris = []
for _ in range(50):
    idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
    b = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(Z[idx])
    aris.append(adjusted_rand_score(km.labels_, b.predict(Z)))

# spatial coherence: share of queen neighbour pairs with the same type vs expectation under random labels
w = queen(g)
lab = km.labels_
same = tot = 0
for i, nbrs in w.neighbors.items():
    for j in nbrs:
        tot += 1
        same += lab[i] == lab[j]
p = np.bincount(lab) / len(lab)
coherence = dict(observed_same_type_share=same / tot, expected_random=float((p ** 2).sum()))

g["type"] = lab
prof_raw = g.groupby("type")[FEATS + ["pop"]].mean()
prof_raw.insert(0, "n_cells", g.groupby("type").size())
prof_raw.insert(1, "share_cells", prof_raw.n_cells / len(g))
# descriptive names from the most elevated standardised features
zdf = pd.DataFrame(Z, columns=FEATS).groupby(lab).mean()
# Name types by rules on their z-profiles, so names do not depend on arbitrary cluster ids
names = {}
left = list(zdf.index)
t_open = zdf.loc[left, "bldg_dens"].idxmin()
if zdf.loc[t_open, "bldg_dens"] < -1:
    names[t_open] = "Open or non-built land"
    left.remove(t_open)
t_tr = zdf.loc[left, "transit_dens"].idxmax()
if zdf.loc[t_tr, "transit_dens"] > 1:
    names[t_tr] = "Transit-served commercial corridor"
    left.remove(t_tr)
for i, t in enumerate(sorted(left, key=lambda t: -zdf.loc[t, "com_dens"])):
    names[t] = ("Dense mixed-use core" if zdf.loc[t, "com_dens"] > 0 else "Lower-intensity residential") \
        + ("" if i < 2 else f" ({i})")
names = {t: f"T{t}: {n}" for t, n in names.items()}
prof_raw.insert(0, "label", prof_raw.index.map(names))
prof_raw.round(2).to_csv(TAB / "typology_profiles_original_units.csv")
zdf.round(2).assign(label=zdf.index.map(names)).to_csv(TAB / "typology_profiles_zscores.csv")
g["type_label"] = g["type"].map(names)

# cross-tab types x hotspot zones
ct = pd.crosstab(g["type_label"], g["hot_fdr"].map({True: "hot (Gi* FDR)", False: "not hot"}))
ct.to_csv(TAB / "typology_by_hotspot.csv")
print(ct, flush=True)

g.to_file(GPKG, layer="grid250_typed", driver="GPKG")
(TAB / "typology_summary.json").write_text(json.dumps(dict(
    k=k, bootstrap_ari_mean=float(np.mean(aris)), bootstrap_ari_sd=float(np.std(aris)),
    spatial_coherence=coherence, type_names={int(a): b for a, b in names.items()}), indent=2))
print(json.dumps(dict(k=k, ari=np.mean(aris), coherence=coherence)), flush=True)
