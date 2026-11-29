"""Q1 feature ladder (docs/q1_protocol.md, section 5 and deviations log).

Changes relative to the Phase 0 features:
* band fluxes that 4FGL flags as upper limits are set to missing (not used as values);
* hardness ratios are adjacent bands only and missing if either band is an upper limit;
* 4LAC placeholders (-inf, 0, NaN) become missing, with explicit has-value flags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BANDS = 8
HE_BANDS = (6, 7, 8)  # above 10 GeV


def _log_positive(x) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce").astype(float)
    return np.log10(x.where(np.isfinite(x) & (x > 0)))


def build_features(sample: pd.DataFrame, gaia: pd.DataFrame) -> pd.DataFrame:
    df = sample.merge(gaia, on="Source_Name", how="left", validate="one_to_one")
    out = df[["Source_Name", "CLASS", "Redshift", "has_z", "SED_class"]].copy()

    # L1-L2: 4FGL spectral parameters
    for c in ["PL_Index", "LP_Index", "LP_beta", "Signif_Avg", "Variability_Index"]:
        out[c] = df[c].astype(float)
    out["Log_Energy_Flux100"] = _log_positive(df["Energy_Flux100"])

    # L3: band fluxes with upper limits set to missing
    for i in range(1, N_BANDS + 1):
        ul = df[f"Band_UL_{i}"].astype(bool)
        out[f"LogF{i}"] = _log_positive(df[f"Flux_Band_{i}"]).where(~ul)
        out[f"UL{i}"] = ul.astype(int)
    for i in range(1, N_BANDS):
        out[f"HR_{i}_{i + 1}"] = out[f"LogF{i + 1}"] - out[f"LogF{i}"]

    # L4: 4LAC synchrotron peak, highest-energy photon, gamma-ray peak
    out["log_nu_syn"] = _log_positive(df["nu_syn"])
    out["log_nuFnu_syn"] = _log_positive(df["nuFnu_syn"])
    out["has_sed_fit"] = out["log_nu_syn"].notna().astype(int)
    out["log_highest_energy"] = _log_positive(df["Highest_energy"])
    out["has_hep"] = out["log_highest_energy"].notna().astype(int)
    out["log_he_epeak"] = _log_positive(df["HE_EPeak"])
    out["has_he_epeak"] = out["log_he_epeak"].notna().astype(int)

    # L5: Gaia DR3
    for c in ["gaia_G", "gaia_bp_rp", "gaia_matched", "gaia_position_unreliable", "gaia_star_like"]:
        out[c] = df[c]
    return out


def ladder() -> dict[str, list[str]]:
    l1 = ["PL_Index"]
    l2 = l1 + ["LP_Index", "LP_beta", "Log_Energy_Flux100", "Signif_Avg", "Variability_Index"]
    bands = [f"LogF{i}" for i in range(1, N_BANDS + 1)]
    flags = [f"UL{i}" for i in range(1, N_BANDS + 1)]
    hrs = [f"HR_{i}_{i + 1}" for i in range(1, N_BANDS)]
    l3 = l2 + bands + flags + hrs
    he = {f"LogF{i}" for i in HE_BANDS} | {f"UL{i}" for i in HE_BANDS} | \
         {f"HR_{i}_{i + 1}" for i in range(1, N_BANDS) if (i + 1) in HE_BANDS}
    l3he = [f for f in l3 if f not in he]
    l4 = l3 + ["log_nu_syn", "log_nuFnu_syn", "has_sed_fit",
               "log_highest_energy", "has_hep", "log_he_epeak", "has_he_epeak"]
    l5 = l4 + ["gaia_G", "gaia_bp_rp", "gaia_matched", "gaia_position_unreliable"]
    return {"L1": l1, "L2": l2, "L3": l3, "L3-HE": l3he, "L4": l4, "L5": l5}
