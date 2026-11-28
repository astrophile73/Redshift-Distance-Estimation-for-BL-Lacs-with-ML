"""Repeated cross-validation with baselines and per-class metrics.

Why baselines matter here
-------------------------
BL Lacs are on average much closer than FSRQs. A model can therefore score a
respectable pooled R^2 just by telling the two classes apart, without knowing
anything about the distance of an individual BL Lac. The ``class_mean`` baseline
measures exactly that, and the per-class metrics show whether a model has any skill
*within* a class.

Metric definitions (dz = z_pred - z_true, dz_n = dz / (1 + z_true))
-------------------------------------------------------------------
r2           1 - sum(dz^2) / sum((z_true - mean(z_true))^2), computed within the subset,
             so a per-class R^2 below 0 is worse than predicting that class's mean.
rmse         sqrt(mean(dz^2))
sigma_nmad   1.4826 * median(|dz_n - median(dz_n)|)
bias         mean(dz)
outlier_frac fraction with |dz_n| > threshold (default 0.15)
slope        slope of a straight-line fit of z_pred against z_true (1 = no shrinkage)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold

MODELS = {
    "mean": "Predict the mean training redshift for every source",
    "class_mean": "Predict the mean training redshift of the source's class (bll/fsrq/bcu)",
    "linear_pl_index": "Straight-line fit of redshift on the power-law photon index only",
    "xgb_v0": "XGBoost on the original 23 gamma-ray features (original hyperparameters)",
}


def regression_metrics(z_true, z_pred, outlier_threshold=0.15) -> dict:
    z_true = np.asarray(z_true, float)
    z_pred = np.asarray(z_pred, float)
    dz = z_pred - z_true
    dzn = dz / (1 + z_true)
    ss_tot = np.sum((z_true - z_true.mean()) ** 2)
    return {
        "n": int(len(z_true)),
        "r2": float(1 - np.sum(dz ** 2) / ss_tot) if ss_tot > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean(dz ** 2))),
        "sigma_nmad": float(1.4826 * np.median(np.abs(dzn - np.median(dzn)))),
        "bias": float(np.mean(dz)),
        "outlier_frac": float(np.mean(np.abs(dzn) > outlier_threshold)),
        "slope": float(np.polyfit(z_true, z_pred, 1)[0]),
    }


def _fit_predict(model, train, test, features, xgb_cfg, seed):
    y = train["Redshift"].values
    if model == "mean":
        return np.full(len(test), y.mean())
    if model == "class_mean":
        means = train.groupby("CLASS")["Redshift"].mean()
        return test["CLASS"].map(means).fillna(y.mean()).values
    if model == "linear_pl_index":
        lr = LinearRegression().fit(train[["PL_Index"]].values, y)
        return lr.predict(test[["PL_Index"]].values)
    if model == "xgb_v0":
        booster = train_xgb(train, features, xgb_cfg, seed)
        return booster.predict(xgb.DMatrix(test[features]))
    raise ValueError(f"unknown model {model!r}")


def train_xgb(df, features, xgb_cfg, seed):
    params = {**xgb_cfg["params"], "seed": int(seed)}
    dtrain = xgb.DMatrix(df[features], label=df["Redshift"].values)
    return xgb.train(params, dtrain, num_boost_round=xgb_cfg["num_boost_round"])


def cross_validate(df, features, xgb_cfg, cv_cfg, models=tuple(MODELS)):
    """Out-of-fold predictions for every model and every CV repeat.

    Returns a long DataFrame with one row per (repeat, source, model).
    Folds are stratified by class so every fold has the same class mix.
    """
    df = df.reset_index(drop=True)
    strat = df[cv_cfg["stratify_by"]].values
    rows = []
    for r in range(cv_cfg["n_repeats"]):
        seed = cv_cfg["base_seed"] + r
        skf = StratifiedKFold(n_splits=cv_cfg["n_splits"], shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(df, strat)):
            train, test = df.iloc[tr], df.iloc[te]
            for m in models:
                pred = _fit_predict(m, train, test, features, xgb_cfg, seed)
                rows.append(pd.DataFrame({
                    "repeat": r, "fold": fold, "model": m,
                    "Source_Name": test["Source_Name"].values,
                    "CLASS": test["CLASS"].values,
                    "z_true": test["Redshift"].values,
                    "z_pred": pred,
                }))
    return pd.concat(rows, ignore_index=True)


def summarise(oof: pd.DataFrame, outlier_threshold=0.15) -> pd.DataFrame:
    """Metrics per model and subset (all sources, then each class): mean and std over repeats."""
    recs = []
    for (model, rep), g in oof.groupby(["model", "repeat"]):
        subsets = [("all", g)] + [(c, gc) for c, gc in g.groupby("CLASS")]
        for name, s in subsets:
            m = regression_metrics(s["z_true"], s["z_pred"], outlier_threshold)
            recs.append({"model": model, "subset": name, "repeat": rep, **m})
    per_rep = pd.DataFrame(recs)
    metric_cols = ["r2", "rmse", "sigma_nmad", "bias", "outlier_frac", "slope"]
    agg = per_rep.groupby(["model", "subset"]).agg(
        n=("n", "first"), **{f"{c}_mean": (c, "mean") for c in metric_cols},
        **{f"{c}_std": (c, "std") for c in metric_cols})
    order = {m: i for i, m in enumerate(MODELS)}
    sub_order = {"all": 0, "bll": 1, "fsrq": 2, "bcu": 3}
    agg = agg.reset_index()
    agg["_m"] = agg["model"].map(order)
    agg["_s"] = agg["subset"].map(sub_order)
    return agg.sort_values(["_m", "_s"]).drop(columns=["_m", "_s"]).reset_index(drop=True)


def gain_importance(booster, top=None) -> pd.DataFrame:
    """Feature importance by total gain (the accuracy improvement a feature brings), normalised to 1."""
    g = booster.get_score(importance_type="total_gain")
    s = pd.Series(g, name="gain_fraction").sort_values(ascending=False)
    s = s / s.sum()
    out = s.rename_axis("feature").reset_index()
    return out.head(top) if top else out
