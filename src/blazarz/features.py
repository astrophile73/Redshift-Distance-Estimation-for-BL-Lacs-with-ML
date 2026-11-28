"""Feature engineering.

Phase 0 deliberately keeps the *original* feature set (``v0_original``) unchanged,
so that the only difference from the earlier analysis is the corrected sample and
the evaluation protocol. Known limitation, to be addressed in Q1: band fluxes that
are upper limits are used as if they were measurements.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .catalogs import N_BANDS

SPECTRAL = ["Signif_Avg", "PL_Index", "LP_Index", "LP_beta", "Variability_Index"]
LOG_FLUX = ["Log_Energy_Flux100"] + [f"Log_Flux_Band_{i}" for i in range(1, N_BANDS + 1)]
HARDNESS = [f"HR_{i}_{i + 1}" for i in range(1, N_BANDS)] + ["HR_1_8", "HR_4_8"]

FEATURE_SETS = {
    # The 23 features used by the original notebook.
    "v0_original": SPECTRAL + LOG_FLUX + HARDNESS,
}


def engineer_features(df: pd.DataFrame, log_floor: float = 1e-20) -> pd.DataFrame:
    """Add log10 fluxes and hardness ratios.

    A hardness ratio here is the difference of log10 photon fluxes between two
    bands, HR_i_j = log10 F_j - log10 F_i; more negative values mean a softer
    (steeper) spectrum between those bands.
    """
    out = df.copy()
    out["Log_Energy_Flux100"] = np.log10(out["Energy_Flux100"] + log_floor)
    for i in range(1, N_BANDS + 1):
        out[f"Log_Flux_Band_{i}"] = np.log10(out[f"Flux_Band_{i}"] + log_floor)
    for i in range(1, N_BANDS):
        out[f"HR_{i}_{i + 1}"] = out[f"Log_Flux_Band_{i + 1}"] - out[f"Log_Flux_Band_{i}"]
    out["HR_1_8"] = out["Log_Flux_Band_8"] - out["Log_Flux_Band_1"]
    out["HR_4_8"] = out["Log_Flux_Band_8"] - out["Log_Flux_Band_4"]
    return out


def feature_columns(name: str) -> list[str]:
    return list(FEATURE_SETS[name])
