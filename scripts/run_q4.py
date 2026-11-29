"""Run Q4 (docs/q4_protocol.md): the Q1 within-BL Lac ladder on clean label tiers.

    python scripts/run_q4.py --config config/q4.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blazarz import provenance, q1cv, q1features, q1stats  # noqa: E402

LEVELS = ["L1", "L2", "L3-HE", "L3", "L4", "L5"]


def holm(p, alpha):
    order = np.argsort(p)
    m = len(p)
    thr = np.empty(m)
    rej = np.zeros(m, bool)
    for k, i in enumerate(order):
        thr[i] = alpha / (m - k)
    for i in order:
        if p[i] <= thr[i]:
            rej[i] = True
        else:
            break
    return rej, thr


def tier_trained(known_tier, levels, q1cfg):
    cfg = copy.deepcopy(q1cfg)
    cfg["setups"], cfg["targets"] = ["bll_only"], ["z"]
    tasks = []
    for r in range(cfg["cv"]["n_repeats"]):
        for f, (tr, te) in enumerate(q1cv.outer_folds(known_tier, cfg["cv"]["n_splits"], cfg["cv"]["base_seed"] + r)):
            tasks.append((r, f, tr, te))
    out = Parallel(n_jobs=cfg["cv"]["n_jobs"])(
        delayed(q1cv.run_task)(r, f, tr, te, known_tier, levels, cfg) for r, f, tr, te in tasks)
    return pd.concat([o[0] for o in out], ignore_index=True)


def main(config_path):
    t0 = time.time()
    cfg = provenance.load_config(ROOT / config_path)
    q1cfg = provenance.load_config(ROOT / cfg["q1_config"])
    res, figd = ROOT / cfg["outputs"]["results_dir"], ROOT / cfg["outputs"]["figures_dir"]
    res.mkdir(parents=True, exist_ok=True)
    figd.mkdir(parents=True, exist_ok=True)
    bs = cfg["bootstrap"]
    written = []

    feats = pd.read_csv(ROOT / cfg["inputs"]["features"])
    prov = pd.read_csv(ROOT / cfg["inputs"]["provenance"])
    levels = q1features.ladder()
    known_bll = feats[(feats["CLASS"] == "bll") & feats["has_z"]].reset_index(drop=True)
    q1oof = pd.read_csv(ROOT / cfg["inputs"]["q1_oof"]).query("setup=='bll_only' and target=='z'")

    ss_all, con_all, oof_all = [], [], []
    counts = {}
    for tier, rule in cfg["tiers"].items():
        names = prov[prov["label_cat"].isin(rule["label_cat"]) & prov["ref_kind"].isin(rule["ref_kind"])]["Source_Name"]
        kt = known_bll[known_bll["Source_Name"].isin(set(names))].reset_index(drop=True)
        counts[tier] = int(len(kt))
        # Primary design: tier-trained
        oof = tier_trained(kt, levels, q1cfg).assign(tier=tier, design="tier_trained")
        # Secondary design: Q1 predictions (all-trained) scored on tier sources
        sec = q1oof[q1oof["Source_Name"].isin(set(kt["Source_Name"]))].assign(tier=tier, design="all_trained_tier_tested")
        for design, o in [("tier_trained", oof), ("all_trained_tier_tested", sec)]:
            ss, con, _ = q1stats.bootstrap_tables(o, bs["n_boot"], bs["seed"], levels)
            ss_all.append(ss.assign(tier=tier, design=design))
            con_all.append(con.assign(tier=tier, design=design))
        oof_all.append(oof)
        print(f"tier {tier}: n={len(kt)} done ({time.time() - t0:.0f}s)", flush=True)

    pd.concat(oof_all).to_csv(res / "cv_oof_predictions.csv.gz", index=False)
    ss = pd.concat(ss_all, ignore_index=True)
    con = pd.concat(con_all, ignore_index=True)
    ss.to_csv(res / "skill_scores.csv", index=False)
    con.to_csv(res / "skill_contrasts.csv", index=False)
    written += [f"{cfg['outputs']['results_dir']}/{n}" for n in
                ["cv_oof_predictions.csv.gz", "skill_scores.csv", "skill_contrasts.csv"]]

    # Decisions: primary tier, tier-trained, xgb, z, bll
    pr = cfg["primary"]
    c = con[(con["tier"] == cfg["primary_tier"]) & (con["design"] == "tier_trained") & (con["model"] == pr["model"])
            & (con["target"] == pr["target"]) & (con["subset"] == pr["subset"])].set_index("contrast")
    spec = [("H11", "L5 - L0", "SS(L5) > 0"), ("H12", "L5 - L4", "Gaia gain > 0"),
            ("H13", "L4 - L3", "synchrotron-peak gain > 0")]
    p = np.array([c.loc[k, "p_le0"] for _, k, _ in spec])
    rej, thr = holm(p, cfg["alpha"])
    q1_ref = {"L5 - L0": 0.201, "L5 - L4": 0.100, "L4 - L3": 0.049}
    dec = pd.DataFrame([{"hypothesis": h, "contrast": k, "statement": s, "estimate": c.loc[k, "delta_ss"],
                         "ci95": f"[{c.loc[k, 'ci95_lo']:.3f}, {c.loc[k, 'ci95_hi']:.3f}]", "p": pi,
                         "holm_threshold": ti, "supported": bool(ri),
                         "q1_estimate": q1_ref[k],
                         "ci_includes_q1": bool(c.loc[k, "ci95_lo"] <= q1_ref[k] <= c.loc[k, "ci95_hi"])}
                        for (h, k, s), pi, ti, ri in zip(spec, p, thr, rej)])
    dec.to_csv(res / "hypothesis_tests.csv", index=False)
    written.append(f"{cfg['outputs']['results_dir']}/hypothesis_tests.csv")
    (res / "tier_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    written.append(f"{cfg['outputs']['results_dir']}/tier_counts.json")

    # Figure: skill by level, xgb, z
    q1ss = pd.read_csv(ROOT / "results/q1/skill_scores.csv").query(
        "setup=='bll_only' and target=='z' and model=='xgb' and subset=='bll'").set_index("level").reindex(LEVELS)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(LEVELS))
    ax.errorbar(x - 0.15, q1ss["ss"], yerr=[q1ss["ss"] - q1ss["ci95_lo"], q1ss["ci95_hi"] - q1ss["ss"]],
                color="0.4", marker="o", ms=4, capsize=2, label="Q1: all labels (n=860)")
    for k, (design, col, lab) in enumerate([("tier_trained", "C0", "Tier B, trained+tested on clean labels"),
                                            ("all_trained_tier_tested", "C2", "Tier B, trained on all, tested on clean")]):
        s = ss[(ss["tier"] == cfg["primary_tier"]) & (ss["design"] == design) & (ss["model"] == "xgb")
               & (ss["target"] == "z") & (ss["subset"] == "bll")].set_index("level").reindex(LEVELS)
        ax.errorbar(x + (k * 0.15), s["ss"], yerr=[s["ss"] - s["ci95_lo"], s["ci95_hi"] - s["ss"]],
                    color=col, marker="o", ms=4, capsize=2, label=f"{lab} (n={counts[cfg['primary_tier']]})")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, ["L1", "L2", "L3-HE", "L3", "L4\n+sync", "L5\n+Gaia"])
    ax.set_ylabel("Skill score vs BL Lac mean")
    ax.set_title("Within-BL Lac redshift skill: all labels vs clean labels (XGBoost, 95% CIs)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figd / "q4_skill_clean_labels.png", dpi=150)
    written.append(f"{cfg['outputs']['figures_dir']}/q4_skill_clean_labels.png")

    provenance.write_manifest(ROOT, cfg, ROOT / config_path, inputs=cfg["inputs"], outputs=written,
                              extra={"runtime_seconds": round(time.time() - t0), "tier_counts": counts})
    print(dec.to_string(index=False))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/q4.json")
    main(ap.parse_args().config)
