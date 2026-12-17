"""Stage 2 (proposal s.9.2): 250 m and 500 m grids and per-cell feature aggregation.

The 500 m grid is aligned so each 500 m cell contains exactly four 250 m cells.
Cells less than half inside the study area are dropped; densities use inside-area.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).parent))
from config import CELL_COARSE, CELL_FINE, CRS, GPKG, RAW

study = gpd.read_file(GPKG, layer="boundary").query("name == 'study_area'").geometry.iloc[0]
L = {n: gpd.read_file(GPKG, layer=n) for n in
     ["poi_education", "poi_commercial", "poi_health", "poi_recreation", "transit",
      "buildings", "street_nodes", "street_edges"]}

minx, miny, maxx, maxy = study.bounds
X0, Y0 = np.floor(minx / 500) * 500, np.floor(miny / 500) * 500
NX, NY = int(np.ceil((maxx - X0) / 500)), int(np.ceil((maxy - Y0) / 500))


def make_grid(size):
    nx, ny = int(NX * 500 / size), int(NY * 500 / size)
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    ix, iy = ix.ravel(), iy.ravel()
    geoms = shapely.box(X0 + ix * size, Y0 + iy * size, X0 + (ix + 1) * size, Y0 + (iy + 1) * size)
    g = gpd.GeoDataFrame({"ix": ix, "iy": iy}, geometry=geoms, crs=CRS)
    inter = shapely.area(shapely.intersection(g.geometry.values, study))
    g["inside_m2"] = inter
    g = g[g["inside_m2"] >= 0.5 * size * size].reset_index(drop=True)
    g.insert(0, "cell_id", np.arange(len(g)))
    g["inside_km2"] = g["inside_m2"] / 1e6
    return g


def count_in(g, pts, name):
    j = gpd.sjoin(pts[["geometry"]], g[["cell_id", "geometry"]], how="inner", predicate="within")
    return g["cell_id"].map(j.groupby("cell_id").size()).fillna(0).astype(int).rename(name)


def pop_by_cell(g, size):
    """Zonal sum of population pixels. HRSL pixels are ~30 m (<1/8 of a 250 m cell side), so each pixel
    is assigned to the cell containing its centre; pixels falling in excluded cells are dropped."""
    with rasterio.open(RAW / "population.tif") as src:
        a = src.read(1).astype("float64")
        nod = src.nodata
        bad = ~np.isfinite(a) | (a < 0)
        if nod is not None:
            bad |= a == nod
        a[bad] = 0
        rows, cols = np.nonzero(a > 0)
        x, y = src.transform * (cols + 0.5, rows + 0.5)
        pts = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=src.crs).to_crs(CRS)
        vals = a[rows, cols]
    in_study = shapely.contains_xy(study, pts.x.values, pts.y.values)
    df = pd.DataFrame({"ix": np.floor((pts.x.values - X0) / size).astype(int),
                       "iy": np.floor((pts.y.values - Y0) / size).astype(int), "pop": vals})[in_study]
    s = df.groupby(["ix", "iy"])["pop"].sum()
    key = pd.MultiIndex.from_frame(g[["ix", "iy"]])
    return pd.Series(s.reindex(key).fillna(0).values, index=g.index, name="pop"), df["pop"].sum()


def slope_by_cell(g, size):
    """Mean slope (deg) and elevation per cell from Copernicus GLO-30 (pixel centres -> cell index)."""
    with rasterio.open(RAW / "copernicus_dem.tif") as src:
        z = src.read(1).astype("float64")
        t = src.transform
        h, w = z.shape
        rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        lon, lat = t * (cc + 0.5, rr + 0.5)
        dxm = abs(t.a) * 111320 * np.cos(np.radians(lat))
        dym = abs(t.e) * 110540
        gy, gx = np.gradient(z, axis=(0, 1))
        slope = np.degrees(np.arctan(np.hypot(gx / dxm, gy / dym)))
        pts = gpd.GeoSeries(gpd.points_from_xy(lon.ravel(), lat.ravel()), crs=src.crs).to_crs(CRS)
    ix = np.floor((pts.x.values - X0) / size).astype(int)
    iy = np.floor((pts.y.values - Y0) / size).astype(int)
    df = pd.DataFrame({"ix": ix, "iy": iy, "slope": slope.ravel(), "elev": z.ravel()})
    m = df.groupby(["ix", "iy"]).mean()
    key = pd.MultiIndex.from_frame(g[["ix", "iy"]])
    return pd.Series(m["slope"].reindex(key).values, index=g.index, name="slope_deg"), \
           pd.Series(m["elev"].reindex(key).values, index=g.index, name="elev_m")


def build(size):
    g = make_grid(size)
    print(f"{size} m grid: {len(g)} cells", flush=True)
    f = {}
    f["pop"], pop_src = pop_by_cell(g, size)
    f["n_edu"] = count_in(g, L["poi_education"], "n_edu")
    f["n_com"] = count_in(g, L["poi_commercial"], "n_com")
    f["n_health"] = count_in(g, L["poi_health"], "n_health")
    f["n_rec"] = count_in(g, L["poi_recreation"], "n_rec")
    f["n_transit"] = count_in(g, L["transit"], "n_transit")
    f["n_bldg"] = count_in(g, L["buildings"], "n_bldg")
    f["n_inter"] = count_in(g, L["street_nodes"], "n_inter")
    # building footprint coverage
    bj = gpd.sjoin(L["buildings"][["footprint_m2", "geometry"]], g[["cell_id", "geometry"]],
                   how="inner", predicate="within")
    f["bldg_m2"] = g["cell_id"].map(bj.groupby("cell_id")["footprint_m2"].sum()).fillna(0).rename("bldg_m2")
    # nearest transit stop from cell centroid
    cen = g.copy()
    cen["geometry"] = g.geometry.centroid
    nn = gpd.sjoin_nearest(cen[["cell_id", "geometry"]], L["transit"][["geometry"]],
                           distance_col="dist_transit_m").drop_duplicates("cell_id")
    f["dist_transit_m"] = g["cell_id"].map(nn.set_index("cell_id")["dist_transit_m"]).rename("dist_transit_m")
    # road length per cell
    ov = gpd.overlay(L["street_edges"][["geometry"]], g[["cell_id", "geometry"]], how="intersection",
                     keep_geom_type=True)
    ov["len"] = ov.length
    f["road_m"] = g["cell_id"].map(ov.groupby("cell_id")["len"].sum()).fillna(0).rename("road_m")
    f["slope_deg"], f["elev_m"] = slope_by_cell(g, size)
    out = pd.concat([g, pd.DataFrame(f)], axis=1)
    a = out["inside_km2"]
    out["pop_dens"] = out["pop"] / a
    for c in ("edu", "com", "health", "rec", "transit", "bldg", "inter"):
        out[f"{c}_dens"] = out[f"n_{c}"] / a
    out["bldg_cover"] = out["bldg_m2"] / out["inside_m2"]
    out["road_dens_km"] = out["road_m"] / 1000 / a
    out["slope_deg"] = out["slope_deg"].fillna(out["slope_deg"].median())
    out["elev_m"] = out["elev_m"].fillna(out["elev_m"].median())
    # validation of totals against source layers (s.9.2)
    chk = {"pop(grid)": out["pop"].sum(), "pop(source,window)": pop_src}
    for n, k in [("n_edu", "poi_education"), ("n_com", "poi_commercial"), ("n_transit", "transit"),
                 ("n_bldg", "buildings"), ("n_inter", "street_nodes")]:
        chk[n + "(grid)"], chk[n + "(source)"] = out[n].sum(), len(L[k])
    print("  totals check:", {k: round(float(v)) for k, v in chk.items()}, flush=True)
    return out


for size, layer in ((CELL_FINE, "grid250"), (CELL_COARSE, "grid500")):
    build(size).to_file(GPKG, layer=layer, driver="GPKG")
print("Grids written.")
