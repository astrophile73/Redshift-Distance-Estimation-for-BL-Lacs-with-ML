"""Q2: ML redshift predictions vs gamma-ray horizon limits (docs/q2_protocol.md).

Groups (BL Lacs only): A = known z, true z; B = known z, cross-validated predictions;
C = unknown z (featureless), predictions. A source's violation probability is the
fraction of its predictions (10 CV repeats for B, 10 final-model seeds for C) that
exceed its limit z_max. Published catalogs give a single prediction (0 or 1).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from joblib import Parallel, delayed

from . import q1cv

HEP_FEATURES = ("log_highest_energy", "has_hep")


# ----------------------------------------------------------------------------- predictions
def cv_predictions(known, feats, name, q1cfg):
    """Out-of-fold predictions for known-z BL Lacs (BL Lac-only, z target, XGBoost), Q1 folds/configs."""
    cfg = copy.deepcopy(q1cfg)
    cfg["setups"], cfg["targets"], cfg["models"] = ["bll_only"], ["z"], ["xgb"]
    tasks = []
    for r in range(cfg["cv"]["n_repeats"]):
        for f, (tr, te) in enumerate(q1cv.outer_folds(known, cfg["cv"]["n_splits"], cfg["cv"]["base_seed"] + r)):
            tasks.append((r, f, tr, te))
    out = Parallel(n_jobs=cfg["cv"]["n_jobs"])(
        delayed(q1cv.run_task)(r, f, tr, te, known, {name: feats}, cfg) for r, f, tr, te in tasks)
    oof = pd.concat([o[0] for o in out], ignore_index=True)
    return oof[oof["model"] == "xgb"].rename(columns={"repeat": "draw"})[["draw", "Source_Name", "z_true", "z_pred"]]


def _final_one(seed, train, test, feats, q1cfg):
    xc, cvc = q1cfg["xgboost"], q1cfg["cv"]
    rng = np.random.default_rng([cvc["base_seed"], 1000 + seed])
    configs = q1cv.sample_xgb_configs(rng, xc["n_configs"], xc["search_space"])
    p, info = q1cv.fit_predict_xgb(train[feats].to_numpy(float), train["Redshift"].to_numpy(float),
                                   test[feats].to_numpy(float), configs, cvc["inner_splits"], seed,
                                   xc["max_rounds"], xc["early_stopping_rounds"], seed)
    return pd.DataFrame({"draw": seed, "Source_Name": test["Source_Name"].values, "z_pred": p}), \
        {"seed": seed, **info}


def final_predictions(train, test, feats, q1cfg, n_seeds):
    """Final models trained on all known-z BL Lacs with the Q1 nested tuning procedure, one per seed."""
    res = Parallel(n_jobs=min(n_seeds, q1cfg["cv"]["n_jobs"]))(
        delayed(_final_one)(s, train, test, feats, q1cfg) for s in range(n_seeds))
    return pd.concat([r[0] for r in res], ignore_index=True), pd.DataFrame([r[1] for r in res])


# ----------------------------------------------------------------------------- violation statistics
def violation_prob(pred_long: pd.DataFrame, zmax: pd.Series) -> pd.Series:
    """Per source: fraction of draws with z_pred > z_max (sources without a limit are dropped)."""
    p = pred_long.assign(zmax=pred_long["Source_Name"].map(zmax)).dropna(subset=["zmax"])
    return (p["z_pred"] > p["zmax"]).groupby(p["Source_Name"]).mean()


def strata_edges(zmax_c: np.ndarray, n: int = 5) -> np.ndarray:
    """Quintile edges of group C's z_max (+inf allowed; no interpolation across inf)."""
    q = np.quantile(np.asarray(zmax_c, float), np.linspace(0, 1, n + 1)[1:-1], method="inverted_cdf")
    return np.unique(q)


def assign_strata(zmax, edges):
    return np.searchsorted(edges, np.asarray(zmax, float), side="left")


def reweighted_rate(v_b, s_b, s_c, n_strata):
    """V_B reweighted to group C's stratum shares."""
    shares = np.bincount(s_c, minlength=n_strata) / len(s_c)
    rate = 0.0
    for k in range(n_strata):
        if shares[k] == 0:
            continue
        mk = s_b == k
        if not mk.any():
            return np.nan
        rate += shares[k] * v_b[mk].mean()
    return rate


def excess_test(v_b, z_b, v_c, z_c, n_boot, seed, n_strata=5):
    """ΔV = V_C − V_B,w with an independent bootstrap of groups B and C."""
    v_b, z_b, v_c, z_c = map(lambda a: np.asarray(a, float), (v_b, z_b, v_c, z_c))
    edges = strata_edges(z_c, n_strata)
    k = len(edges) + 1
    s_b, s_c = assign_strata(z_b, edges), assign_strata(z_c, edges)
    vbw = reweighted_rate(v_b, s_b, s_c, k)
    point = v_c.mean() - vbw
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ib = rng.integers(0, len(v_b), len(v_b))
        ic = rng.integers(0, len(v_c), len(v_c))
        r = reweighted_rate(v_b[ib], s_b[ib], s_c[ic], k)
        if np.isfinite(r):
            boots.append(v_c[ic].mean() - r)
    boots = np.asarray(boots)
    return {"V_C": float(v_c.mean()), "V_B_w": float(vbw), "delta_V": float(point),
            "ci95_lo": float(np.percentile(boots, 2.5)), "ci95_hi": float(np.percentile(boots, 97.5)),
            "p_one_sided": float((np.sum(boots <= 0) + 1) / (len(boots) + 1)),
            "n_B": int(len(v_b)), "n_C": int(len(v_c)), "n_strata": int(k),
            "strata_edges": [float(e) for e in edges], "n_boot_valid": int(len(boots))}


def rate_ci(v, n_boot, seed):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    b = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]) if len(v) else np.array([np.nan])
    return {"n": int(len(v)), "rate": float(v.mean()) if len(v) else np.nan,
            "ci95_lo": float(np.nanpercentile(b, 2.5)), "ci95_hi": float(np.nanpercentile(b, 97.5))}


# ----------------------------------------------------------------------------- external catalogs
def match_names(names, sample, fgl_paths, radius_arcmin=1.0):
    """Map external 4FGL names onto sample names: by name, else via 4FGL coordinates and a position match."""
    names = pd.Series(pd.unique(pd.Series(names).str.strip()))
    in_sample = set(sample["Source_Name"])
    mapping = {n: n for n in names if n in in_sample}
    method = {n: "name" for n in mapping}
    todo = [n for n in names if n not in mapping]
    coords = {}
    for p in fgl_paths:
        d = fits.getdata(p, 1)
        nm = np.char.strip(np.asarray(d["Source_Name"]).astype(str))
        idx = {n: i for i, n in enumerate(nm)}
        for n in todo:
            if n not in coords and n in idx:
                coords[n] = (float(d["RAJ2000"][idx[n]]), float(d["DEJ2000"][idx[n]]))
    if coords:
        cs = SkyCoord(sample["RAJ2000"].values * u.deg, sample["DEJ2000"].values * u.deg)
        keys = list(coords)
        ce = SkyCoord([coords[k][0] for k in keys] * u.deg, [coords[k][1] for k in keys] * u.deg)
        j, sep, _ = ce.match_to_catalog_sky(cs)
        for k, jj, s in zip(keys, j, sep.arcmin):
            if s <= radius_arcmin:
                mapping[k] = sample["Source_Name"].iloc[jj]
                method[k] = "position"
    out = pd.DataFrame({"external_name": names})
    out["Source_Name"] = out["external_name"].map(mapping)
    out["match_method"] = out["external_name"].map(method).fillna("unmatched")
    return out


def read_narendra(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("4FGL J") and len(line) >= 28:
            rows.append({"external_name": line[0:17].strip(), "zPred": float(line[18:22]), "zCor": float(line[23:28])})
    return pd.DataFrame(rows)
