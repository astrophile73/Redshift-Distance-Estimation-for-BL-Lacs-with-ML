"""Q1 statistics: skill scores, paired bootstrap, Holm decisions, transfer diagnostic.

SS = 1 - mean_i(e_model,i) / mean_i(e_base,i), where e_i is source i's squared error
averaged over CV repeats (docs/q1_protocol.md, deviations log item 5). Bootstrap
resamples sources; all models/levels share the same resamples (paired).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

KEY = ["setup", "target", "model", "level"]


def per_source_errors(oof: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = (setup, Source_Name), columns = 'target|model|level', values = mean sq. error."""
    e = oof.assign(se=(oof["z_pred"] - oof["z_true"]) ** 2)
    g = e.groupby(KEY + ["Source_Name", "CLASS"], as_index=False)["se"].mean()
    g["col"] = g["target"] + "|" + g["model"] + "|" + g["level"]
    return g.pivot_table(index=["setup", "Source_Name", "CLASS"], columns="col", values="se").reset_index()


def _subsets(setup):
    return ["bll"] if setup == "bll_only" else ["all", "bll", "fsrq", "bcu"]


def bootstrap_tables(oof, n_boot, seed, levels):
    """SS for every (setup, target, model, level, subset) and adjacent-level contrasts, with CIs."""
    wide = per_source_errors(oof)
    rng = np.random.default_rng(seed)
    ss_rows, boot_store = [], {}
    for setup in wide["setup"].unique():
        w0 = wide[wide["setup"] == setup]
        for subset in _subsets(setup):
            w = w0 if subset == "all" else w0[w0["CLASS"] == subset]
            base = w["z|baseline|L0"].to_numpy()
            cols = [c for c in w.columns if "|" in c and not c.endswith("|L0")]
            E = w[cols].to_numpy()
            idx = rng.integers(0, len(w), size=(n_boot, len(w)))
            base_b = base[idx].mean(axis=1)
            ss_point = 1 - E.mean(axis=0) / base.mean()
            ss_boot = 1 - E[idx].mean(axis=1) / base_b[:, None]
            for j, c in enumerate(cols):
                target, model, level = c.split("|")
                boot_store[(setup, subset, target, model, level)] = ss_boot[:, j]
                ss_rows.append({"setup": setup, "subset": subset, "target": target, "model": model,
                                "level": level, "n": len(w), "ss": ss_point[j],
                                **_ci(ss_boot[:, j])})
    ss = pd.DataFrame(ss_rows)

    contrasts = [("L1", None), ("L2", "L1"), ("L3", None), ("L3", "L2"), ("L3", "L3-HE"),
                 ("L4", "L3"), ("L5", "L4"), ("L5", None)]  # ("L5", None) added for Q4 H11
    point_ss = ss.set_index(["setup", "subset", "target", "model", "level"])["ss"]
    c_rows = []
    for (setup, subset, target, model, level), b in boot_store.items():
        for hi, lo in contrasts:
            if level != hi:
                continue
            if lo is None:
                d = b
                point = point_ss[(setup, subset, target, model, hi)]
                name = f"{hi} - L0"
            else:
                d = b - boot_store[(setup, subset, target, model, lo)]
                point = (point_ss[(setup, subset, target, model, hi)]
                         - point_ss[(setup, subset, target, model, lo)])
                name = f"{hi} - {lo}"
            c_rows.append({"setup": setup, "subset": subset, "target": target, "model": model,
                           "contrast": name, "delta_ss": point, **_ci(d),
                           "p_le0": (np.sum(d <= 0) + 1) / (len(d) + 1),
                           "p_ge0": (np.sum(d >= 0) + 1) / (len(d) + 1)})
    return ss, pd.DataFrame(c_rows), boot_store


def _ci(b):
    return {"ci95_lo": float(np.percentile(b, 2.5)), "ci95_hi": float(np.percentile(b, 97.5)),
            "ci9875_lo": float(np.percentile(b, 0.625)), "ci9875_hi": float(np.percentile(b, 99.375))}


def hypothesis_tests(contrasts: pd.DataFrame, primary: dict, alpha=0.05) -> pd.DataFrame:
    """H1-H4 on the primary (setup, target, model, subset) with Holm correction."""
    sel = ((contrasts["setup"] == primary["setup"]) & (contrasts["target"] == primary["target"]) &
           (contrasts["model"] == primary["model"]) & (contrasts["subset"] == primary["subset"]))
    c = contrasts[sel].set_index("contrast")
    spec = [
        ("H1", "L3 - L0", "one-sided: skill > 0", lambda r: r["p_le0"], "supported unless rejected"),
        ("H2", "L3 - L3-HE", "two-sided", lambda r: min(1.0, 2 * min(r["p_le0"], r["p_ge0"])),
         "supported unless rejected"),
        ("H3", "L4 - L3", "one-sided: gain > 0", lambda r: r["p_le0"], "supported if rejected"),
        ("H4", "L5 - L4", "one-sided: gain > 0", lambda r: r["p_le0"], "supported if rejected"),
    ]
    rows = []
    for h, con, test, pfun, rule in spec:
        r = c.loc[con]
        rows.append({"hypothesis": h, "contrast": con, "test": test, "estimate": r["delta_ss"],
                     "ci95": f"[{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]",
                     "ci9875": f"[{r['ci9875_lo']:.3f}, {r['ci9875_hi']:.3f}]",
                     "p": pfun(r), "rule": rule})
    t = pd.DataFrame(rows)
    order = np.argsort(t["p"].values)
    m = len(t)
    reject = np.zeros(m, bool)
    thresholds = np.zeros(m)
    for k, i in enumerate(order):
        thresholds[i] = alpha / (m - k)
    for k, i in enumerate(order):
        if t["p"].iloc[i] <= thresholds[i]:
            reject[i] = True
        else:
            break
    t["holm_threshold"] = thresholds
    t["rejected"] = reject
    t["supported"] = [(not rej) if rule.startswith("supported unless") else rej
                      for rej, rule in zip(reject, t["rule"])]
    return t


def transfer_auc(known_bll, unknown_bll, feats, params, n_rounds, n_splits, n_repeats, n_boot, seed):
    """Adversarial validation: can L5 features tell known-z from unknown-z BL Lacs apart?"""
    X = pd.concat([known_bll[feats], unknown_bll[feats]]).to_numpy(float)
    y = np.r_[np.zeros(len(known_bll)), np.ones(len(unknown_bll))]
    probs = np.zeros((n_repeats, len(y)))
    gains = []
    for r in range(n_repeats):
        for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed + r).split(X, y):
            bst = xgb.train({**params, "objective": "binary:logistic", "seed": seed + r},
                            xgb.DMatrix(X[a], label=y[a], feature_names=feats), n_rounds)
            probs[r, b] = bst.predict(xgb.DMatrix(X[b], feature_names=feats))
            gains.append(bst.get_score(importance_type="total_gain"))
    p = probs.mean(axis=0)
    auc = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(roc_auc_score(y[i], p[i]))
    g = pd.DataFrame(gains).fillna(0).mean().sort_values(ascending=False)
    g = (g / g.sum()).rename("gain_fraction").rename_axis("feature").reset_index()
    return {"auc": float(auc), "ci95_lo": float(np.percentile(boots, 2.5)),
            "ci95_hi": float(np.percentile(boots, 97.5)),
            "n_known_bll": int(len(known_bll)), "n_unknown_bll": int(len(unknown_bll))}, g
