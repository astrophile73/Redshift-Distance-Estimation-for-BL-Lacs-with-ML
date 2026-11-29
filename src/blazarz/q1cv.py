"""Nested repeated cross-validation for Q1 (docs/q1_protocol.md, sections 6-8).

Outer loop: repeated stratified K-fold on all known-z sources (class x within-class
redshift tercile). Each (repeat, fold) is one task; tasks run in parallel.
Inner loop: K-fold on the outer training set only, for hyperparameter selection.
Nothing from an outer test fold is used for tuning or preprocessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------- folds
def strata(known: pd.DataFrame) -> np.ndarray:
    """Class x within-class redshift tercile."""
    terc = known.groupby("CLASS")["Redshift"].transform(
        lambda z: pd.qcut(z.rank(method="first"), 3, labels=False))
    return (known["CLASS"] + "_" + terc.astype(int).astype(str)).values


def outer_folds(known: pd.DataFrame, n_splits: int, seed: int):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(known, strata(known)))


# ----------------------------------------------------------------------------- targets
def to_target(z, kind):
    z = np.asarray(z, float)
    return z if kind == "z" else 1.0 / (1.0 + z)


def from_target(t, kind):
    t = np.asarray(t, float)
    if kind == "z":
        return t
    return 1.0 / np.clip(t, 1e-3, None) - 1.0


# ----------------------------------------------------------------------------- models
def sample_xgb_configs(rng: np.random.Generator, n: int, space: dict) -> list[dict]:
    def logu(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    out = []
    for _ in range(n):
        out.append({
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "nthread": 1,
            "max_depth": int(rng.integers(space["max_depth"][0], space["max_depth"][1] + 1)),
            "eta": logu(*space["eta"]),
            "min_child_weight": logu(*space["min_child_weight"]),
            "subsample": float(rng.uniform(*space["subsample"])),
            "colsample_bytree": float(rng.uniform(*space["colsample_bytree"])),
            "reg_lambda": logu(*space["reg_lambda"]),
        })
    return out


def fit_predict_xgb(Xtr, ytr, Xte, configs, inner_splits, inner_seed, max_rounds, early_stop, seed):
    inner = list(KFold(inner_splits, shuffle=True, random_state=inner_seed).split(Xtr))
    best = None
    for cfg in configs:
        scores, iters = [], []
        for a, b in inner:
            dtr = xgb.DMatrix(Xtr[a], label=ytr[a])
            dva = xgb.DMatrix(Xtr[b], label=ytr[b])
            bst = xgb.train({**cfg, "seed": seed, "eval_metric": "rmse"}, dtr, max_rounds,
                            evals=[(dva, "val")], early_stopping_rounds=early_stop, verbose_eval=False)
            scores.append(bst.best_score)
            iters.append(bst.best_iteration + 1)
        s = float(np.mean(scores))
        if best is None or s < best[0]:
            best = (s, cfg, int(round(np.mean(iters))))
    _, cfg, n_rounds = best
    bst = xgb.train({**cfg, "seed": seed}, xgb.DMatrix(Xtr, label=ytr), max(n_rounds, 1))
    return bst.predict(xgb.DMatrix(Xte)), {**cfg, "n_rounds": n_rounds, "inner_rmse": best[0]}


def fit_predict_ridge(Xtr, ytr, Xte, alphas, inner_splits, inner_seed):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), Ridge())
    gs = GridSearchCV(pipe, {"ridge__alpha": alphas},
                      cv=KFold(inner_splits, shuffle=True, random_state=inner_seed),
                      scoring="neg_mean_squared_error")
    gs.fit(Xtr, ytr)
    return gs.predict(Xte), {"alpha": float(gs.best_params_["ridge__alpha"])}


# ----------------------------------------------------------------------------- one task
def run_task(repeat, fold, tr_idx, te_idx, known, levels, cfg):
    """All setups x targets x levels x models for one outer (repeat, fold)."""
    cvc, xc = cfg["cv"], cfg["xgboost"]
    seed = cvc["base_seed"] * 1000 + repeat * 10 + fold
    rng = np.random.default_rng([cvc["base_seed"], repeat, fold])
    configs = sample_xgb_configs(rng, xc["n_configs"], xc["search_space"])
    preds, chosen = [], []

    for setup in cfg["setups"]:
        if setup == "bll_only":
            tr = known.iloc[tr_idx].query("CLASS == 'bll'")
            te = known.iloc[te_idx].query("CLASS == 'bll'")
        else:
            tr, te = known.iloc[tr_idx], known.iloc[te_idx]
        z_tr = tr["Redshift"].values

        # L0 baseline (z scale; independent of the target transform)
        if setup == "bll_only":
            base = np.full(len(te), z_tr.mean())
        else:
            means = tr.groupby("CLASS")["Redshift"].mean()
            base = te["CLASS"].map(means).fillna(z_tr.mean()).values
        preds.append(_rows(repeat, fold, setup, "z", "baseline", "L0", te, base))

        for kind in cfg["targets"]:
            y_tr = to_target(z_tr, kind)
            for level, feats in levels.items():
                Xtr = tr[feats].to_numpy(float)
                Xte = te[feats].to_numpy(float)
                if "ridge" in cfg["models"]:
                    p, info = fit_predict_ridge(Xtr, y_tr, Xte, cfg["ridge"]["alphas"],
                                                cvc["inner_splits"], seed)
                    preds.append(_rows(repeat, fold, setup, kind, "ridge", level, te, from_target(p, kind)))
                    chosen.append({"repeat": repeat, "fold": fold, "setup": setup, "target": kind,
                                   "model": "ridge", "level": level, **info})
                if "xgb" in cfg["models"]:
                    p, info = fit_predict_xgb(Xtr, y_tr, Xte, configs, cvc["inner_splits"], seed,
                                              xc["max_rounds"], xc["early_stopping_rounds"], seed)
                    preds.append(_rows(repeat, fold, setup, kind, "xgb", level, te, from_target(p, kind)))
                    chosen.append({"repeat": repeat, "fold": fold, "setup": setup, "target": kind,
                                   "model": "xgb", "level": level, **info})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)


def _rows(repeat, fold, setup, target, model, level, te, z_pred):
    return pd.DataFrame({
        "repeat": repeat, "fold": fold, "setup": setup, "target": target, "model": model,
        "level": level, "Source_Name": te["Source_Name"].values, "CLASS": te["CLASS"].values,
        "z_true": te["Redshift"].values, "z_pred": np.asarray(z_pred, float),
    })
