"""Shared configuration for the Kathmandu bike-share hotspot pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
GPKG = DATA / "kathmandu.gpkg"
MANIFEST = DATA / "manifest.json"
for p in (RAW, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:32645"            # WGS 84 / UTM 45N (proposal s.7)
BUFFER_M = 1500               # Ring Road buffer (s.7)
CELL_FINE, CELL_COARSE = 250, 500
SEED = 42

# Index components and the three weighting schemes (s.9.4)
COMPONENTS = ["P", "E", "C", "T", "B"]
SCHEMES = {
    "equal":    dict(P=.20, E=.20, C=.20, T=.20, B=.20),
    "pop":      dict(P=.40, E=.15, C=.15, T=.15, B=.15),
    "activity": dict(P=.10, E=.25, C=.30, T=.20, B=.15),
}
