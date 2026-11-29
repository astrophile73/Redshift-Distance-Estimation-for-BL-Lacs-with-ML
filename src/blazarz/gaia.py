"""Turn the raw Gaia DR3 cross-match into per-source features (Q1 protocol, section 4 and log).

Rules (fixed before modelling; see docs/q1_protocol.md, deviations log):
* nearest Gaia source within 1 arcsec of the unshifted counterpart position;
* counterparts from RASS / NVSS / SUMSS have positions uncertain by 16-32 arcsec,
  so their Gaia features are set to missing and ``gaia_position_unreliable`` = 1;
* matches with parallax_over_error > 5 or total proper motion > 10 mas/yr are
  likely foreground stars and are treated as unmatched (``gaia_star_like`` = 1);
* Gaia DSC class probabilities are not used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

UNRELIABLE_CATALOGS = ("rass", "nvss", "sumss")


def load_gaia_features(raw_dir, lac_path, parallax_snr_max=5.0, pm_max_masyr=10.0) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    pos = pd.read_csv(raw_dir / "input_positions.csv")
    raw = pd.read_csv(raw_dir / "gaia_dr3_matches_raw.csv")

    m = raw.merge(pos[["pid", "source_name", "shift_arcmin"]], on="pid")
    m = m[m["shift_arcmin"] == 0].copy()
    m["sep_arcsec"] = SkyCoord(m["pra"].values * u.deg, m["pdec"].values * u.deg).separation(
        SkyCoord(m["ra"].values * u.deg, m["dec"].values * u.deg)).arcsec
    n_matches = m.groupby("source_name").size().rename("gaia_n_matches")
    nearest = m.sort_values("sep_arcsec").groupby("source_name", as_index=False).first()

    names = pos.loc[pos["shift_arcmin"] == 0, ["source_name"]].drop_duplicates()
    df = names.merge(nearest, on="source_name", how="left").merge(
        n_matches, left_on="source_name", right_index=True, how="left")
    df["gaia_n_matches"] = df["gaia_n_matches"].fillna(0).astype(int)

    d = fits.getdata(lac_path, 1)
    cat = pd.Series(np.char.strip(np.asarray(d["Counterpart_Catalog"]).astype(str)),
                    index=np.char.strip(np.asarray(d["Source_Name"]).astype(str)))
    df["counterpart_catalog"] = df["source_name"].map(cat)

    has_match = df["source_id"].notna()
    pm = np.hypot(df["pmra"], df["pmdec"])
    star = has_match & ((df["parallax_over_error"] > parallax_snr_max) | (pm > pm_max_masyr))
    unreliable = df["counterpart_catalog"].isin(UNRELIABLE_CATALOGS)
    matched = has_match & ~star & ~unreliable

    return pd.DataFrame({
        "Source_Name": df["source_name"],
        "gaia_source_id": df["source_id"].where(matched),
        "gaia_sep_arcsec": df["sep_arcsec"].where(matched),
        "gaia_n_matches": df["gaia_n_matches"],
        "gaia_G": df["phot_g_mean_mag"].where(matched),
        "gaia_bp_rp": df["bp_rp"].where(matched),
        "gaia_matched": matched.astype(int),
        "gaia_position_unreliable": unreliable.astype(int),
        "gaia_star_like": star.astype(int),
        "counterpart_catalog": df["counterpart_catalog"],
    })
