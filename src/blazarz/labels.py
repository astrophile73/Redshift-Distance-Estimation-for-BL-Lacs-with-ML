"""Redshift-label provenance from NED (label-quality census; descriptive).

Per BL Lac: the nearest non-absorber NED object within the radius gives NED's preferred
redshift, flag and reference; NED absorber entries (type AbLS) within the radius give
intervening-absorber redshifts, which are firm lower limits on the source redshift.

Categories for sources with a 4LAC-DR3 redshift (first matching rule wins):
  absorber_conflict  a NED absorber lies beyond the 4LAC z (z_abs > z_4LAC + tol)
  no_ned_z           no NED redshift for the object
  disagree           |z_NED - z_4LAC| > tol
  nonspec            NED technique is not spectroscopic (flag does not start with 'S')
  tentative          spectroscopic but questionable ('?') or single-line method ('1L')
  secure             spectroscopic, not questionable, multi-line or other method, agrees
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

ORDER = ["secure", "tentative", "nonspec", "disagree", "absorber_conflict", "no_ned_z"]


def assign_rows(raw: pd.DataFrame, pos: pd.DataFrame, radius_arcsec: float) -> pd.DataFrame:
    cr = SkyCoord(raw["ra"].values * u.deg, raw["dec"].values * u.deg)
    cp = SkyCoord(pos["ra"].values * u.deg, pos["dec"].values * u.deg)
    j, sep, _ = cr.match_to_catalog_sky(cp)
    out = raw.assign(Source_Name=pos["Source_Name"].values[j], sep_arcsec=sep.arcsec)
    return out[out["sep_arcsec"] <= radius_arcsec]


def per_source(rows: pd.DataFrame) -> pd.DataFrame:
    is_abs = rows["prefphytype"].astype(str).str.strip() == "AbLS"
    main = (rows[~is_abs & ~rows["prefphytype"].astype(str).str.strip().isin(["Neb"])]
            .sort_values("sep_arcsec").groupby("Source_Name", as_index=False).first())
    main = main.rename(columns={"z": "ned_z", "zflag": "ned_zflag", "z_bibcode": "ned_z_ref",
                                "prefname": "ned_name", "prefphytype": "ned_type", "sep_arcsec": "ned_sep"})
    ab = rows[is_abs].groupby("Source_Name")["z"].agg(ned_zabs_max="max", ned_n_abs="count").reset_index()
    return main[["Source_Name", "ned_name", "ned_type", "ned_sep", "ned_z", "ned_zflag", "zunc",
                 "ned_z_ref", "n_zdf"]].merge(ab, on="Source_Name", how="outer")


def classify(df: pd.DataFrame, tol=0.01) -> pd.Series:
    flag = df["ned_zflag"].fillna("").astype(str).str.strip()
    tech = flag.str[:1]
    method = flag.str[1:3]
    quest = flag.str.contains(r"\?", regex=True)
    has = df["ned_z"].notna()
    agree = has & ((df["ned_z"] - df["Redshift"]).abs() <= tol)
    absc = df["ned_zabs_max"].notna() & (df["ned_zabs_max"] > df["Redshift"] + tol)
    cat = np.select(
        [absc, ~has, ~agree, tech != "S", quest | (method == "1L")],
        ["absorber_conflict", "no_ned_z", "disagree", "nonspec", "tentative"], default="secure")
    return pd.Series(cat, index=df.index)
