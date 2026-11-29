"""Q3: ML redshift predictions vs spectroscopic lower limits (docs/q3_protocol.md).

Groups (BL Lacs): K = Shaw+13 gave only limits, 4LAC-DR3 now has z (control);
C = Shaw+13 limits, still no z (featureless). A violation is z_pred < L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u


def _num(s):
    s = s.strip()
    return float(s) if s else np.nan


def read_shaw(path) -> pd.DataFrame:
    """Shaw et al. 2013 Table 3 (byte-by-byte format from the MRT header)."""
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.startswith("2FGL J"):
            continue
        s = line.rstrip("\n").ljust(140)
        rows.append({
            "name_2fgl": s[0:17].strip(), "shaw_ra": _num(s[18:28]), "shaw_dec": _num(s[29:39]),
            "shaw_name": s[40:50].strip(), "shaw_z": _num(s[88:93]), "zmin": _num(s[97:102]),
            "z22_5": _num(s[103:107]), "z22_9": _num(s[108:112]), "shaw_type": s[118:122].strip(),
            "shaw_sed": s[123:126].strip(),
        })
    return pd.DataFrame(rows)


def counterpart_positions(lac_path) -> pd.DataFrame:
    d = fits.getdata(lac_path, 1)
    return pd.DataFrame({
        "Source_Name": np.char.strip(np.asarray(d["Source_Name"]).astype(str)),
        "cp_ra": np.asarray(d["RA_Counterpart"]).astype(float),
        "cp_dec": np.asarray(d["DEC_Counterpart"]).astype(float),
    })


def match_shaw(shaw, cp, radius_arcsec, dec_shift_arcmin=0.0):
    """Nearest 4LAC counterpart within radius; if several Shaw rows hit one source, keep the nearest."""
    cs = SkyCoord(shaw["shaw_ra"].values * u.deg, (shaw["shaw_dec"].values + dec_shift_arcmin / 60.0) * u.deg)
    cl = SkyCoord(cp["cp_ra"].values * u.deg, cp["cp_dec"].values * u.deg)
    j, sep, _ = cs.match_to_catalog_sky(cl)
    m = shaw.assign(Source_Name=np.where(sep.arcsec <= radius_arcsec, cp["Source_Name"].values[j], None),
                    sep_arcsec=sep.arcsec)
    m = m.dropna(subset=["Source_Name"]).sort_values("sep_arcsec")
    return m.drop_duplicates("Source_Name", keep="first").reset_index(drop=True)


def build_groups(matched, feats, host_col="z22_5"):
    """Groups K and C with L_firm, L_host and L_best."""
    g = matched.merge(feats[["Source_Name", "CLASS", "has_z", "Redshift", "SED_class"]], on="Source_Name")
    g = g[(g["CLASS"] == "bll") & g["shaw_z"].isna()].copy()
    g["L_firm"] = g["zmin"]
    g["L_host"] = g[host_col]
    g["L_best"] = g[["L_firm", "L_host"]].max(axis=1, skipna=True)
    g = g[g["L_best"].notna()]
    g["group"] = np.where(g["has_z"], "K", "C")
    return g.reset_index(drop=True)


def viol_below(pred_long: pd.DataFrame, limits: pd.Series) -> pd.Series:
    """Per source: fraction of draws with z_pred < L (sources without L are dropped)."""
    p = pred_long.assign(L=pred_long["Source_Name"].map(limits)).dropna(subset=["L"])
    return (p["z_pred"] < p["L"]).groupby(p["Source_Name"]).mean()


def paired_improvement(v_ml, v_const, n_boot, seed):
    """H10: mean(v_ml - v_const) < 0, paired bootstrap over sources."""
    d = np.asarray(v_ml, float) - np.asarray(v_const, float)
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"V_ml": float(np.mean(v_ml)), "V_const": float(np.mean(v_const)), "diff": float(d.mean()),
            "ci95_lo": float(np.percentile(b, 2.5)), "ci95_hi": float(np.percentile(b, 97.5)),
            "p_one_sided": float((np.sum(b >= 0) + 1) / (n_boot + 1)), "n": int(len(d))}
