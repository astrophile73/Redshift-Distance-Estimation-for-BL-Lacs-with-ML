"""Gamma-ray horizon redshift limits from the highest-energy photon (Q2 protocol, section 2.1).

z_max(E) is the redshift at which the EBL optical depth for a photon of observed energy
E reaches tau_crit. A source at z > z_max would have attenuated that photon by more than
exp(-tau_crit). Optical depths come from the ``ebltable`` package.
"""

from __future__ import annotations

import numpy as np
from ebltable.tau_from_model import OptDepth

Z_GRID = np.round(np.arange(0.001, 3.0 + 1e-9, 0.001), 3)


def zmax_from_hep(e_gev, tau_crit=3.0, model="saldana-lopez", energy_scale=1.0):
    """z_max for each photon energy (GeV). Returns NaN where e_gev is missing, +inf if unconstrained (z > 3)."""
    e = np.asarray(e_gev, float) * energy_scale
    out = np.full(e.shape, np.nan)
    ok = np.isfinite(e) & (e > 0)
    if not ok.any():
        return out
    tau = OptDepth.readmodel(model=model).opt_depth(Z_GRID, e[ok] / 1000.0)  # (n_z, n_e)
    tau = np.atleast_2d(tau)
    if tau.shape[0] != len(Z_GRID):
        tau = tau.T
    above = tau >= tau_crit
    first = np.where(above.any(axis=0), above.argmax(axis=0), -1)
    out[ok] = np.where(first >= 0, Z_GRID[np.clip(first, 0, None)], np.inf)
    return out
