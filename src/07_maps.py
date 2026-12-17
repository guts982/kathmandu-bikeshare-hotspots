"""Stage 9 (s.9.9): maps and figures. All maps share one extent, scale and style."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).parent))
from config import CRS, FIG, GPKG, TAB

# ---- palette (reference palette, light mode; see dataviz skill references/palette.md)
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
CAT = ["#257de0", "#f47230", "#00b894"]           # categorical slots 1-3, fixed order
NEUTRAL = "#d9d9d9"
BLUE_RAMP = ["#eaf3fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f18a85", "#c62f30"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "figure.dpi": 150,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": SURF})

L = lambda n: gpd.read_file(GPKG, layer=n)
b = L("boundary")
ring, study = b[b.name == "ring_road_interior"], b[b.name == "study_area"]
g = L("grid250_final")
xmin, ymin, xmax, ymax = study.total_bounds
PAD = 300
DOCKS = {"Pulchowk": (85.3175, 27.6785), "Bagalamukhi": (85.3190, 27.6690),
         "Patan Sundhara": (85.3249, 27.6733), "Lagankhel": (85.3220, 27.6667)}
docks = gpd.GeoDataFrame({"name": list(DOCKS)}, geometry=[Point(v) for v in DOCKS.values()], crs=4326).to_crs(CRS)


def frame(ax, title=None):
    study.boundary.plot(ax=ax, color=AXIS, lw=0.8, zorder=5)
    ring.boundary.plot(ax=ax, color=INK, lw=1.1, zorder=6)
    ax.set_xlim(xmin - PAD, xmax + PAD)
    ax.set_ylim(ymin - PAD, ymax + PAD)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK, pad=6)


def scalebar(ax, km=2):
    x0, y0 = xmin + 200, ymin - 150
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=INK, lw=2, solid_capstyle="butt", zorder=7)
    ax.text(x0 + km * 500, y0 + 120, f"{km} km", ha="center", fontsize=8, color=INK2)
    ax.annotate("N", xy=(xmax, ymax - 300), xytext=(xmax, ymax - 1100), ha="center", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))


def choropleth(ax, col, title, cmap=SEQ, norm=None, cbar_label=None, vmin=None, vmax=None):
    g.plot(ax=ax, column=col, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, edgecolor=SURF, linewidth=0.15)
    frame(ax, title)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm or plt.Normalize(vmin if vmin is not None else g[col].min(),
                                                                     vmax if vmax is not None else g[col].max()))
    cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, color=AXIS)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8, color=INK2)


# One naming scheme shared by Table 4, Table 7 and Figures 3, 5 and 7
DISPLAY = {"Gyaneshwar / Tengal": "Old core", "Gyaneshwar / Ghattekulo": "Old core",
           "Sinamangal / Koteshwar": "Baneshwar-Koteshwar", "Jawalakhel / Pulchowk": "Patan",
           "Machhapokhari / Deepjyoti": "Machhapokhari-Deepjyoti"}


def display_name(r):
    return DISPLAY.get(r["name"], r["name"].split(" / ")[0])


def label_zones(ax, zones, col="name", color=INK):
    for _, r in zones.iterrows():
        if r.n_cells < 5:
            continue
        p = r.geometry.representative_point()
        ax.annotate(display_name(r), xy=(p.x, p.y), xytext=(10, 10), textcoords="offset points",
                    fontsize=7.5, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85), zorder=9)


# ---------------------------------------------------------------- fig 1: study area
fig, ax = plt.subplots(figsize=(7, 7))
g.boundary.plot(ax=ax, color=GRID, lw=0.3)
L("street_edges").plot(ax=ax, color="#c2c2c2", lw=0.25)
frame(ax, "Study area: Kathmandu Ring Road plus a 1.5 km buffer, 250 m grid (1,435 cells)")
docks.plot(ax=ax, color=CAT[1], markersize=26, edgecolor=SURF, linewidth=0.8, zorder=8)
ax.legend(handles=[Line2D([], [], color=INK, lw=1.1, label="Ring Road (interior boundary)"),
                   Line2D([], [], color=AXIS, lw=0.8, label="Study area (1.5 km buffer)"),
                   Line2D([], [], color="#c2c2c2", lw=0.6, label="Walkable streets (OSM)"),
                   Line2D([], [], marker="o", ls="", color=CAT[1], label="Lalitpur proposed pilot docks (approx.)")],
          loc="lower right", fontsize=7.5, frameon=False)
scalebar(ax)
fig.savefig(FIG / "fig01_study_area.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: feature distributions
fig, axs = plt.subplots(2, 2, figsize=(11, 10.5))
for ax, (col, t, lab) in zip(axs.flat, [
        ("pop_dens", "Population density (HRSL)", "people per km² (log scale)"),
        ("edu_dens", "Educational facilities", "per km² (log scale)"),
        ("com_dens", "Commercial activity (shops, offices, food, banks)", "per km² (log scale)"),
        ("transit_dens", "Public transport stops (merged within 25 m)", "per km² (log scale)")]):
    g["_v"] = np.log10(1 + g[col])
    lo, hi = np.nanpercentile(g["_v"], [2, 99])  # stretch: a full 0-max scale hides variation
    choropleth(ax, "_v", t, cbar_label=lab + ", 2nd-99th pct", vmin=lo, vmax=hi)
fig.tight_layout()
fig.savefig(FIG / "fig02_feature_distributions.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 3: PBSDI
fig, ax = plt.subplots(figsize=(7.5, 7))
choropleth(ax, "pbsdi_equal", "Potential Bike-Share Demand Index (equal weights)", vmin=0, vmax=1,
           cbar_label="PBSDI (0 = lowest, 1 = highest)")
scalebar(ax)
fig.savefig(FIG / "fig03_pbsdi_equal.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 4: Gi* and LISA
zones = L("hotspot_zones")
fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
lim = np.nanpercentile(np.abs(g.gi_z), 99)
choropleth(axs[0], "gi_z", "Getis-Ord Gi* (permutation z); outlined = hot zones, FDR q < 0.05", cmap=DIV,
           norm=TwoSlopeNorm(0, -lim, lim), cbar_label="Gi* z (blue = cold, red = hot)")
zones.boundary.plot(ax=axs[0], color=INK, lw=1.2, zorder=7)
label_zones(axs[0], zones)
lisa_cols = {"HH": "#c62f30", "LL": "#1757ac", "HL": "#f18a85", "LH": "#9dc8f7", "NS": "#efefef"}
lisa_names = {"HH": "High-High cluster", "LL": "Low-Low cluster", "HL": "High-Low outlier",
              "LH": "Low-High outlier", "NS": "Not significant (FDR)"}
g.plot(ax=axs[1], color=g.lisa_cluster.map(lisa_cols), edgecolor=SURF, linewidth=0.15)
frame(axs[1], "Local Moran's I (LISA), FDR q < 0.05")
axs[1].legend(handles=[Patch(fc=lisa_cols[k], label=f"{lisa_names[k]} ({(g.lisa_cluster == k).sum()})")
                       for k in lisa_cols], loc="upper left", bbox_to_anchor=(1.0, 0.35), fontsize=7.5, frameon=False)
scalebar(axs[1])
fig.tight_layout()
fig.savefig(FIG / "fig04_gistar_lisa.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 5: density clusters vs Gi* zones
pts = L("activity_points_clustered")
fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
cs = json.loads((TAB / "clustering_summary.json").read_text())
for ax, m, t in ((axs[0], "dbscan", f"DBSCAN (eps = {cs['eps_selected']:.0f} m, min_samples = 10)"),
                 (axs[1], "hdbscan", f"HDBSCAN (min cluster size = {cs['hdbscan_min_cluster_size_selected']})")):
    noise = pts[pts[m] < 0]
    ax.scatter(noise.geometry.x, noise.geometry.y, s=0.6, color="#c2c2c2", lw=0, zorder=2)
    L(f"clusters_{m}").plot(ax=ax, color=CAT[0], alpha=0.35, edgecolor=CAT[0], lw=0.5, zorder=3)
    clp = pts[pts[m] >= 0]
    ax.scatter(clp.geometry.x, clp.geometry.y, s=0.6, color=CAT[0], lw=0, zorder=4)
    zones.boundary.plot(ax=ax, color=CAT[1], lw=1.4, zorder=6)
    frame(ax, t)
    ax.legend(handles=[Patch(fc=CAT[0], alpha=0.5, label=f"Activity cluster ({cs[m]['n_clusters']})"),
                       Line2D([], [], marker="o", ls="", ms=3, color="#c2c2c2",
                              label=f"Noise points ({cs[m]['noise_share']:.0%})"),
                       Line2D([], [], color=CAT[1], lw=1.4, label="Gi* hotspot zone")],
              loc="lower right", fontsize=7.5, frameon=False)
scalebar(axs[1])
fig.tight_layout()
fig.savefig(FIG / "fig05_density_clusters.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 6: typology map + profile heatmap
prof = pd.read_csv(TAB / "typology_profiles_zscores.csv", index_col=0)
labels = prof["label"]
order = sorted(labels.index, key=lambda t: ("Open" in labels[t], t))
tcol = {}
i = 0
for t in order:
    if "Open" in labels[t]:
        tcol[t] = NEUTRAL
    else:
        tcol[t] = CAT[i] if i < 3 else "#6a4ce2"
        i += 1
fig = plt.figure(figsize=(13, 6.5))
ax = fig.add_axes([0.0, 0.0, 0.5, 0.93])
g.plot(ax=ax, color=g["type"].map(tcol), edgecolor=SURF, linewidth=0.15)
zones.boundary.plot(ax=ax, color=INK, lw=1.1, zorder=7)
frame(ax, "Urban typology (K-Means, k = 4); outlined = Gi* hotspot zones")
ax.legend(handles=[Patch(fc=tcol[t], label=f"{labels[t].split(': ', 1)[1]} ({(g['type'] == t).sum()})")
                   for t in order], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7.5, frameon=False)
scalebar(ax)
hx = fig.add_axes([0.6, 0.12, 0.37, 0.72])
feats = [c for c in prof.columns if c != "label"]
nice = {"pop_dens": "Population density", "edu_dens": "Education", "com_dens": "Commercial", "health_dens": "Health",
        "rec_dens": "Recreation", "transit_dens": "Transit stops", "bldg_dens": "Building count",
        "bldg_cover": "Building coverage", "inter_dens": "Intersections", "road_dens_km": "Road length",
        "dist_transit_m": "Distance to stop", "slope_deg": "Slope"}
M = prof.loc[order, feats].T.values
hx.imshow(M, cmap=DIV, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect="auto")
hx.set_yticks(range(len(feats)), [nice.get(f, f) for f in feats], fontsize=8)
hx.set_xticks(range(len(order)), [labels[t].split(": ", 1)[1].replace(" ", "\n", 2) for t in order], fontsize=7.5)
for (r, c), v in np.ndenumerate(M):
    hx.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=7, color=INK if abs(v) < 1.6 else SURF)
hx.tick_params(length=0)
for s in hx.spines.values():
    s.set_visible(False)
hx.set_title("Type profiles (mean z-score; red = above average)", loc="left", fontsize=10, fontweight="bold")
fig.savefig(FIG / "fig06_typology.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 7: robustness (headline)
rz = L("robust_zones")
fig, ax = plt.subplots(figsize=(8, 7.5))
g["_hs"] = np.where(g.hot_share > 0, g.hot_share, np.nan)
g[g.hot_share == 0].plot(ax=ax, color="#f4f4f4", edgecolor=SURF, linewidth=0.15)
g.plot(ax=ax, column="_hs", cmap=SEQ, vmin=0, vmax=1, edgecolor=SURF, linewidth=0.15)
rz.boundary.plot(ax=ax, color=INK, lw=1.6, zorder=7)
frame(ax, "Robust hotspots: hot in at least 10 of 12 scenarios (outlined)")
label_zones(ax, rz)
docks.plot(ax=ax, color=CAT[1], markersize=26, edgecolor=SURF, linewidth=0.8, zorder=8)
sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
cb.outline.set_visible(False)
cb.set_label("Share of 12 scenarios in which the cell is hot", fontsize=8, color=INK2)
cb.ax.tick_params(labelsize=7.5)
ax.legend(handles=[Line2D([], [], color=INK, lw=1.6, label="Robust area (4 zones + 4 single cells)"),
                   Patch(fc="#f4f4f4", ec=AXIS, lw=0.6, label="Never hot"),
                   Line2D([], [], marker="o", ls="", color=CAT[1], label="Lalitpur proposed pilot docks (approx.)")],
          loc="lower right", fontsize=7.5, frameon=False)
scalebar(ax)
fig.savefig(FIG / "fig07_robust_hotspots.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 8: diagnostics
kd = np.load(TAB / "kdistance.npy")
db = pd.read_csv(TAB / "dbscan_sweep.csv")
hd = pd.read_csv(TAB / "hdbscan_sweep.csv")
km = pd.read_csv(TAB / "kmeans_k_selection.csv")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for a in axs:
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
axs[0].plot(np.arange(len(kd)), kd, color=CAT[0], lw=2)
axs[0].axhline(cs["eps_selected"], color=CAT[1], lw=1.2, ls="--")
axs[0].text(len(kd) * 0.02, cs["eps_selected"] + 8, f"selected eps = {cs['eps_selected']:.0f} m", fontsize=7.5, color=INK)
axs[0].set_ylim(0, np.percentile(kd, 99.5))
axs[0].set_title("k-distance plot (k = 10), sorted points", loc="left", fontsize=9, fontweight="bold")
axs[0].set_ylabel("distance to 10th neighbour (m)")
axs[1].plot(db.eps, db.n_clusters, color=CAT[0], lw=2, marker="o", ms=4, label="DBSCAN clusters")
axs[1].axvline(cs["eps_selected"], color=CAT[1], lw=1.2, ls="--")
axs[1].set_xlabel("eps (m)")
axs[1].set_ylabel("number of clusters")
axs[1].set_title("DBSCAN sweep (selected eps dashed)", loc="left", fontsize=9, fontweight="bold")
axs[2].plot(km.k, km.silhouette, color=CAT[0], lw=2, marker="o", ms=4)
sel = json.loads((TAB / "typology_summary.json").read_text())["k"]
axs[2].axvline(sel, color=CAT[1], lw=1.2, ls="--")
axs[2].set_xlabel("k")
axs[2].set_ylabel("silhouette score")
axs[2].set_title("K-Means silhouette by k (selected dashed)", loc="left", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig08_diagnostics.png")
plt.close(fig)
print("figures written:", sorted(p.name for p in FIG.glob("*.png")))
