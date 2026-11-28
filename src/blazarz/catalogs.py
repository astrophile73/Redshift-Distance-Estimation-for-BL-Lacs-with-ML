"""Read the Fermi-LAT catalogs and build the analysis sample.

Sample definition (Phase 0)
---------------------------
* Parent catalog: 4LAC-DR3 high-latitude table (|b| > 10 deg), Ajello et al. 2022.
* Classes kept: BL Lac (bll), FSRQ (fsrq), blazar of uncertain type (bcu).
  Upper- and lower-case labels (identified vs associated) are merged.
* Known redshift: ``Redshift > 0``. The catalog stores unknown redshifts as -inf.
* Gamma-ray spectral quantities (band fluxes, indices, significance, variability)
  come from 4FGL-DR3 (gll_psc_v31), the source catalog 4LAC-DR3 was built on.
  Sources are matched by name; names that are not found are matched by position.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

# Energy edges of the eight 4FGL bands, in MeV.
BAND_EDGES_MEV = [50, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000]
N_BANDS = 8


def _str(col) -> np.ndarray:
    return np.char.strip(np.asarray(col).astype(str))


def _num(col) -> np.ndarray:
    # astype(float) also converts FITS big-endian data to native byte order.
    return np.asarray(col).astype(float)


def read_4lac(path) -> pd.DataFrame:
    """Read the 4LAC table: identification, class, redshift and multiwavelength columns."""
    d = fits.getdata(path, 1)
    df = pd.DataFrame({
        "Source_Name": _str(d["Source_Name"]),
        "RAJ2000": _num(d["RAJ2000"]),
        "DEJ2000": _num(d["DEJ2000"]),
        "GLAT": _num(d["GLAT"]),
        "CLASS": np.char.lower(_str(d["CLASS"])),
        "ASSOC1": _str(d["ASSOC1"]),
        "Redshift": _num(d["Redshift"]),
        "SED_class": _str(d["SED_class"]),
        "nu_syn": _num(d["nu_syn"]),
        "nuFnu_syn": _num(d["nuFnu_syn"]),
        "HE_EPeak": _num(d["HE_EPeak"]),
        "Highest_energy": _num(d["Highest_energy"]),
    })
    # -inf (and any non-positive value) means "no spectroscopic redshift".
    df.loc[~(df["Redshift"] > 0), "Redshift"] = np.nan
    return df


def read_4fgl(path) -> pd.DataFrame:
    """Read the 4FGL source catalog: spectral parameters and the eight band fluxes."""
    d = fits.getdata(path, 1)
    df = pd.DataFrame({
        "Source_Name": _str(d["Source_Name"]),
        "FGL_RAJ2000": _num(d["RAJ2000"]),
        "FGL_DEJ2000": _num(d["DEJ2000"]),
        "Signif_Avg": _num(d["Signif_Avg"]),
        "PL_Index": _num(d["PL_Index"]),
        "LP_Index": _num(d["LP_Index"]),
        "LP_beta": _num(d["LP_beta"]),
        "Energy_Flux100": _num(d["Energy_Flux100"]),
        "Variability_Index": _num(d["Variability_Index"]),
    })
    flux = _num(d["Flux_Band"])
    unc = _num(d["Unc_Flux_Band"])  # shape (N, 8, 2): lower, upper
    sqrt_ts = _num(d["Sqrt_TS_Band"])
    for i in range(N_BANDS):
        df[f"Flux_Band_{i + 1}"] = flux[:, i]
        # In 4FGL a NaN lower uncertainty marks the band value as an upper limit.
        df[f"Band_UL_{i + 1}"] = np.isnan(unc[:, i, 0])
        df[f"Sqrt_TS_Band_{i + 1}"] = sqrt_ts[:, i]
    return df


def build_sample(lac_path, fgl_path, classes, match_radius_arcmin=1.0):
    """Join 4LAC and 4FGL and keep the requested classes.

    Returns
    -------
    sample : DataFrame
        One row per blazar, with ``has_z`` marking the sources with a known redshift.
    log : dict
        Counts for every selection step, so the sample can be audited.
    """
    lac = read_4lac(lac_path)
    fgl = read_4fgl(fgl_path)
    log = {"4lac_rows": int(len(lac)), "4fgl_rows": int(len(fgl))}

    lac = lac[lac["CLASS"].isin(classes)].reset_index(drop=True)
    log["4lac_rows_in_classes"] = int(len(lac))

    # 1) Match by source name.
    merged = lac.merge(fgl, on="Source_Name", how="left", indicator=True)
    by_name = merged["_merge"] == "both"
    log["matched_by_name"] = int(by_name.sum())
    merged["match_method"] = np.where(by_name, "name", "none")
    merged = merged.drop(columns="_merge")

    # 2) Match the remaining sources by position.
    missing = merged.index[~by_name]
    if len(missing):
        c_lac = SkyCoord(merged.loc[missing, "RAJ2000"].values * u.deg,
                         merged.loc[missing, "DEJ2000"].values * u.deg)
        c_fgl = SkyCoord(fgl["FGL_RAJ2000"].values * u.deg, fgl["FGL_DEJ2000"].values * u.deg)
        idx, sep, _ = c_lac.match_to_catalog_sky(c_fgl)
        ok = sep.arcmin <= match_radius_arcmin
        fgl_cols = [c for c in fgl.columns if c != "Source_Name"]
        for row, j, good in zip(missing, idx, ok):
            if good:
                merged.loc[row, fgl_cols] = fgl.iloc[j][fgl_cols].values
                merged.loc[row, "match_method"] = "position"
        log["matched_by_position"] = int(ok.sum())
        log["unmatched_dropped"] = [str(n) for n in merged.loc[missing[~ok], "Source_Name"]]
    else:
        log["matched_by_position"] = 0
        log["unmatched_dropped"] = []

    sample = merged[merged["match_method"] != "none"].reset_index(drop=True)
    for i in range(N_BANDS):
        sample[f"Band_UL_{i + 1}"] = sample[f"Band_UL_{i + 1}"].astype(bool)
    sample["has_z"] = sample["Redshift"].notna()

    log["sample_rows"] = int(len(sample))
    log["known_z"] = int(sample["has_z"].sum())
    log["unknown_z"] = int((~sample["has_z"]).sum())
    log["known_z_by_class"] = sample[sample["has_z"]]["CLASS"].value_counts().to_dict()
    log["unknown_z_by_class"] = sample[~sample["has_z"]]["CLASS"].value_counts().to_dict()
    return sample, log


def band_detection_summary(sample: pd.DataFrame) -> pd.DataFrame:
    """Fraction of sources per band whose flux is only an upper limit, or detected above 3 sigma."""
    rows = []
    for i in range(N_BANDS):
        lo, hi = BAND_EDGES_MEV[i], BAND_EDGES_MEV[i + 1]
        rows.append({
            "band": i + 1,
            "energy_range": f"{_fmt_energy(lo)} - {_fmt_energy(hi)}",
            "frac_upper_limit": float(sample[f"Band_UL_{i + 1}"].mean()),
            "frac_detected_3sigma": float((sample[f"Sqrt_TS_Band_{i + 1}"] > 3).mean()),
        })
    return pd.DataFrame(rows)


def _fmt_energy(mev: float) -> str:
    return f"{mev / 1000:g} GeV" if mev >= 1000 else f"{mev:g} MeV"
