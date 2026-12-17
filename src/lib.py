"""Reusable analysis functions: index components, PBSDI, hotspot statistics."""
import numpy as np
import pandas as pd
from esda.getisord import G_Local
from esda.moran import Moran, Moran_Local
from libpysal.weights import Queen

from config import COMPONENTS, SEED


def winsor_scale(s, lo=1, hi=99):
    """Winsorise at the 1st/99th percentile and rescale to 0-1 (s.9.3)."""
    a, b = np.nanpercentile(s, [lo, hi])
    s = s.clip(a, b)
    return (s - a) / (b - a) if b > a else s * 0.0


def components(df, drop=None):
    """Five normalised index components P, E, C, T, B (s.9.4). `drop` is unused here but kept for clarity."""
    c = pd.DataFrame(index=df.index)
    c["P"] = winsor_scale(np.log1p(df["pop_dens"]))
    c["E"] = winsor_scale(np.log1p(df["edu_dens"]))
    c["C"] = winsor_scale(np.log1p(df["com_dens"]))
    c["T"] = winsor_scale(0.5 * winsor_scale(np.log1p(df["transit_dens"]))
                          + 0.5 * (1 - winsor_scale(df["dist_transit_m"])))
    c["B"] = winsor_scale(0.5 * winsor_scale(np.log1p(df["bldg_dens"]))
                          + 0.5 * winsor_scale(df["bldg_cover"]))
    return c


def pbsdi(comp, weights, omit=None):
    """Weighted sum; if a component is omitted the remaining weights are renormalised."""
    w = {k: v for k, v in weights.items() if k != omit}
    tot = sum(w.values())
    return sum(comp[k] * v / tot for k, v in w.items())


def queen(gdf):
    w = Queen.from_dataframe(gdf, use_index=False)
    w.transform = "r"
    return w


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    adj[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(adj, 0, 1)


def gistar(y, w, perms=999):
    g = G_Local(np.asarray(y, float), w, transform="R", star=True, permutations=perms, seed=SEED)
    p_two = np.minimum(1.0, 2 * g.p_sim)
    return pd.DataFrame({"gi_z": g.z_sim, "gi_p": p_two, "gi_q": bh_fdr(p_two)})  # permutation z (Zs is mis-scaled with star + row-standardised weights)


def lisa(y, w, perms=999):
    m = Moran_Local(np.asarray(y, float), w, permutations=perms, seed=SEED)
    p = m.p_sim
    q = bh_fdr(p)
    lab = np.array(["NS", "HH", "LH", "LL", "HL"])[m.q]
    lab = np.where(q < 0.05, lab, "NS")
    return pd.DataFrame({"lisa_I": m.Is, "lisa_p": p, "lisa_q": q, "lisa_cluster": lab})


def hot(gi, rule):
    """Hot cell under a significance rule: 'fdr05' (BH q<0.05) or 'raw01' (p<0.01); z>0 required."""
    if rule == "fdr05":
        return (gi["gi_z"] > 0) & (gi["gi_q"] < 0.05)
    return (gi["gi_z"] > 0) & (gi["gi_p"] < 0.01)


def global_moran(y, w, perms=999):
    np.random.seed(SEED)  # global Moran in esda takes no seed argument
    m = Moran(np.asarray(y, float), w, permutations=perms)
    return dict(I=float(m.I), z_sim=float(m.z_sim), p_sim=float(m.p_sim))


def zone_name(geom, places, buffer=150):
    """Label a zone by the OSM suburbs it contains (else its neighbourhoods/localities, else the nearest place).
    Returns (label, semicolon-separated list of every place inside)."""
    inside = places[places.within(geom.buffer(buffer))]
    rank = {"suburb": 0, "quarter": 1, "neighbourhood": 2, "locality": 3}
    inside = inside.assign(r=inside["place"].map(rank).fillna(4)).sort_values("r")
    names = list(dict.fromkeys(inside["name"]))
    subs = list(dict.fromkeys(inside.loc[inside.r <= 1, "name"]))
    if subs:
        label = " / ".join(subs[:2])
    elif names:
        label = " / ".join(names[:2])
    else:
        label = places.iloc[places.distance(geom.centroid).argmin()]["name"] + " (nearest)"
    return label, "; ".join(names)
