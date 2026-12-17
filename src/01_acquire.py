"""Stage 1 (proposal s.9.1): derive boundary, extract OSM layers, window-read rasters.

OSM data come from a local Geofabrik Nepal extract (data/raw/nepal-latest.osm.pbf) read through GDAL's
OSM driver, because the public Overpass servers refused or failed automated queries. Everything lands in
data/kathmandu.gpkg (EPSG:32645) plus data/manifest.json. Steps are idempotent (existing layers skipped).
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.windows import from_bounds
from shapely.geometry import Point, Polygon
from shapely.ops import polygonize, unary_union

sys.path.insert(0, str(Path(__file__).parent))
from config import BUFFER_M, CRS, GPKG, MANIFEST, RAW

PBF = RAW / "nepal-latest.osm.pbf"
OSMCONF = RAW / "osmconf.ini"
if not PBF.exists():
    raise SystemExit(f"Missing {PBF}. Download nepal-latest.osm.pbf from download.geofabrik.de/asia/nepal.html")

# GDAL OSM driver config: promote the tags we need to real columns (default config hides most in other_tags)
OSMCONF.write_text("""[general]
closed_ways_are_polygons=aeroway,amenity,boundary,building,craft,geological,historic,landuse,leisure,military,natural,office,place,shop,sport,tourism
attribute_name_laundering=yes
[points]
osm_id=yes
attributes=name,name:en,highway,public_transport,amenity,shop,office,leisure,tourism,place
[lines]
osm_id=yes
attributes=name,highway,public_transport,amenity,ref
[multipolygons]
osm_id=yes
attributes=name,amenity,shop,office,leisure,tourism,building,place
[multilinestrings]
[other_relations]
""")
os.environ["OSM_CONFIG_FILE"] = str(OSMCONF)
os.environ["OGR_INTERLEAVED_READING"] = "NO"

manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
now = lambda: dt.datetime.now().isoformat(timespec="seconds")


def have(layer):
    return GPKG.exists() and layer in [l[0] for l in pyogrio.list_layers(GPKG)]


def save(gdf, layer, source):
    gdf = gdf.to_crs(CRS)
    gdf.to_file(GPKG, layer=layer, driver="GPKG")
    manifest[layer] = dict(source=source, retrieved=now(), n_features=int(len(gdf)))
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"  saved {layer}: {len(gdf)} features", flush=True)


def read_pbf(layer, bbox):
    return pyogrio.read_dataframe(PBF, layer=layer, bbox=bbox, use_arrow=False)


# ---------------------------------------------------------------- boundary
RING_BBOX = (85.26, 27.60, 85.41, 27.77)  # lon/lat search window around Kathmandu
if not have("boundary"):
    print("Deriving Ring Road boundary...", flush=True)
    lines = read_pbf("lines", RING_BBOX)
    nm = lines["name"].fillna("").str.lower()
    is_ring = (nm.str.contains(r"ring\s?road") | nm.str.contains("रिंग रोड") | nm.str.contains("चक्रपथ")
               | (lines["ref"].fillna("") == "NH39"))  # Ring Road = national highway NH39
    ring = lines[is_ring & lines["highway"].isin(["trunk", "trunk_link", "primary"])].to_crs(CRS)
    print(f"  {len(ring)} Ring Road ways", flush=True)
    if len(ring) < 5:
        raise SystemExit("Too few Ring Road ways found; check name filter.")
    centre = gpd.GeoSeries([Point(85.3240, 27.7172)], crs=4326).to_crs(CRS).iloc[0]
    closed = unary_union(ring.geometry.buffer(15).boundary)  # close tiny gaps
    inside = [p for p in polygonize(closed) if p.contains(centre)]
    if inside:
        poly, method = max(inside, key=lambda p: p.area), "polygonised Ring Road linework"
    else:
        poly, method = unary_union(ring.geometry).convex_hull, "convex hull of Ring Road ways (linework not closed)"
    poly = Polygon(poly.exterior)
    print(f"  ring polygon {poly.area/1e6:.1f} km2 via {method}", flush=True)
    b = gpd.GeoDataFrame({"name": ["ring_road_interior", "study_area"],
                          "area_km2": [poly.area / 1e6, poly.buffer(BUFFER_M).area / 1e6],
                          "method": [method] * 2}, geometry=[poly, poly.buffer(BUFFER_M)], crs=CRS)
    save(b, "boundary", "OSM Ring Road geometry (Geofabrik extract); study area = ring interior + 1.5 km buffer")

study = gpd.read_file(GPKG, layer="boundary").query("name == 'study_area'").geometry.iloc[0]
study_ll = gpd.GeoSeries([study], crs=CRS).to_crs(4326).iloc[0]
BB = tuple(study_ll.bounds)

# ---------------------------------------------------------------- POIs, transit, buildings
POI = {  # layer -> {column: allowed values (True = any non-null)}
    "poi_education": {"amenity": ["school", "college", "university"]},
    "poi_commercial": {"shop": True, "office": True,
                       "amenity": ["marketplace", "restaurant", "cafe", "fast_food", "bank"]},
    "poi_health": {"amenity": ["hospital", "clinic"]},
    "poi_recreation": {"leisure": ["park", "sports_centre", "stadium", "playground"],
                       "tourism": ["attraction", "museum"]},
}


def match(df, spec):
    m = pd.Series(False, index=df.index)
    for col, vals in spec.items():
        if col in df.columns:
            m |= df[col].notna() if vals is True else df[col].isin(vals)
    return m


places_ok = have("places") and "name_en" in list(pyogrio.read_info(GPKG, layer="places")["fields"])
need = [l for l in list(POI) + ["transit", "buildings"] if not have(l)] + ([] if places_ok else ["places"])
if need:
    print("Reading points / polygons from the extract (scans the whole file; a few minutes)...", flush=True)
    pts = read_pbf("points", BB)
    mp = read_pbf("multipolygons", BB)
    pts = pts.to_crs(CRS)
    mp = mp[mp.geometry.notna()].to_crs(CRS)
    mp_pt = mp.copy()
    mp_pt["geometry"] = mp.geometry.representative_point()
    both = pd.concat([pts, mp_pt], ignore_index=True)
    both = both[both.within(study)]
    print(f"  {len(pts)} points, {len(mp)} polygons read", flush=True)

    for layer, spec in POI.items():
        if not have(layer):
            g = both[match(both, spec)]
            g = g.drop_duplicates(subset="geometry")
            keep = [c for c in ("name", "amenity", "shop", "office", "leisure", "tourism") if c in g.columns]
            save(g[keep + ["geometry"]].reset_index(drop=True), layer, "OpenStreetMap (Geofabrik extract)")

    if not places_ok:  # neighbourhood names (English where tagged), used to label hotspot zones
        pl = both[both["place"].isin(["neighbourhood", "suburb", "quarter", "locality", "village"])
                  & both["name"].notna()]
        pl["name_en"] = pl["name_en"].fillna(pl["name"]) if "name_en" in pl else pl["name"]
        save(pl[["name", "name_en", "place", "geometry"]].reset_index(drop=True), "places", "OSM place nodes (Geofabrik)")

    if not have("transit"):
        t = pts[(pts["highway"] == "bus_stop") | pts["public_transport"].isin(["platform", "station", "stop_position"])
                | (pts["amenity"] == "bus_station")]
        t = t[t.within(study)]
        print(f"  transit: {len(t)} raw features", flush=True)
        cl = t.geometry.buffer(12.5).union_all()  # merge duplicates within 25 m (s.8.3)
        parts = list(cl.geoms) if hasattr(cl, "geoms") else [cl]
        merged = gpd.GeoDataFrame(geometry=[p.centroid for p in parts], crs=CRS)
        print(f"  transit: {len(merged)} after 25 m merge", flush=True)
        save(merged, "transit", "OSM bus stops/platforms/stations (Geofabrik), merged within 25 m")

    if not have("buildings"):
        bd = mp[mp["building"].notna()].copy()
        bd["footprint_m2"] = bd.area
        bd["geometry"] = bd.geometry.representative_point()
        bd = bd[bd.within(study)]
        save(bd[["footprint_m2", "geometry"]].reset_index(drop=True), "buildings",
             "OSM building footprints (representative point + footprint area; Geofabrik)")

# ---------------------------------------------------------------- street network (walkable ways)
WALK = ["trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service",
        "pedestrian", "footway", "path", "track", "cycleway", "trunk_link", "primary_link", "secondary_link",
        "tertiary_link", "steps"]
if not have("street_edges"):
    print("Reading street network...", flush=True)
    ln = read_pbf("lines", BB)
    ln = ln[ln["highway"].isin(WALK)].to_crs(CRS)
    ln = gpd.clip(ln[["highway", "geometry"]], study)
    ln = ln[ln.geom_type.isin(["LineString", "MultiLineString"])].explode(index_parts=False).reset_index(drop=True)
    ln["length"] = ln.length
    save(ln[["length", "geometry"]], "street_edges", "OSM walkable highways (Geofabrik); clipped to study area")
    # intersections: vertices where >=3 street ends meet (interior vertex counts 2, endpoint counts 1)
    rows = []
    for geom in ln.geometry:
        c = shapely.get_coordinates(geom).round(1)
        if len(c) < 2:
            continue
        rows.append(pd.DataFrame({"x": c[:, 0], "y": c[:, 1], "w": np.r_[1, np.full(len(c) - 2, 2), 1]}))
    v = pd.concat(rows).groupby(["x", "y"])["w"].sum().reset_index()
    inter = v[v.w >= 3]
    ig = gpd.GeoSeries(gpd.points_from_xy(inter.x, inter.y), crs=CRS)
    cl = ig.buffer(7.5).union_all()  # consolidate intersections within 15 m
    parts = list(cl.geoms) if hasattr(cl, "geoms") else [cl]
    save(gpd.GeoDataFrame(geometry=[p.centroid for p in parts], crs=CRS), "street_nodes",
         "Intersections (>=3 street ends) consolidated within 15 m")

# ---------------------------------------------------------------- rasters
minx, miny, maxx, maxy = gpd.GeoSeries([study.buffer(500)], crs=CRS).to_crs(4326).total_bounds


def window_read(urls, out, label):
    if out.exists():
        print(f"  {label}: already have {out.name}", flush=True)
        return
    for url in urls:
        try:
            with rasterio.Env(GDAL_HTTP_TIMEOUT=60, GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=5,
                              GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                with rasterio.open("/vsicurl/" + url) as src:
                    win = from_bounds(minx, miny, maxx, maxy, src.transform).round_offsets().round_lengths()
                    arr = src.read(1, window=win)
                    prof = src.profile | dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                                              transform=src.window_transform(win), compress="deflate")
                    for k in ("blockxsize", "blockysize", "tiled"):
                        prof.pop(k, None)
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(arr, 1)
            manifest[label] = dict(source=url, retrieved=now(), shape=list(arr.shape))
            MANIFEST.write_text(json.dumps(manifest, indent=2))
            print(f"  {label}: read {arr.shape} from {url}", flush=True)
            return
        except Exception as e:
            print(f"  {label}: {url} failed ({type(e).__name__}: {str(e)[:100]})", flush=True)
    raise SystemExit(f"Could not obtain {label}")


# WorldPop (the proposal's source) reset every connection from this machine on 15 Dec 2026, so population
# comes from Meta/CIESIN HRSL (30 m, building-constrained), with WorldPop kept as a fallback.
print("Population raster (Meta HRSL, WorldPop fallback)...", flush=True)
WP = "https://data.worldpop.org/GIS/Population/"
window_read(["https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt",
             WP + "Global_2000_2020_Constrained/2020/BSGM/NPL/npl_ppp_2020_constrained.tif",
             WP + "Global_2000_2020/2020/NPL/npl_ppp_2020.tif"], RAW / "population.tif", "population")

print("Elevation raster (Copernicus GLO-30)...", flush=True)
window_read(["https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N27_00_E085_00_DEM/"
             "Copernicus_DSM_COG_10_N27_00_E085_00_DEM.tif"], RAW / "copernicus_dem.tif", "copernicus_dem")
print("Acquisition complete.", flush=True)
