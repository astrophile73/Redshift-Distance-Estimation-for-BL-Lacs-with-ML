"""Run Q2 (docs/q2_protocol.md) end to end.

    python scripts/run_q2.py --config config/q2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blazarz import ebl, provenance, q1features, q2  # noqa: E402


def main(config_path):
    t0 = time.time()
    cfg = provenance.load_config(ROOT / config_path)
    q1cfg = provenance.load_config(ROOT / cfg["q1_config"])
    res, figd = ROOT / cfg["outputs"]["results_dir"], ROOT / cfg["outputs"]["figures_dir"]
    res.mkdir(parents=True, exist_ok=True)
    figd.mkdir(parents=True, exist_ok=True)
    lim, bs = cfg["limits"], cfg["bootstrap"]
    written = []

    def save(df, name):
        df.to_csv(res / name, index=False)
        written.append(f"{cfg['outputs']['results_dir']}/{name}")

    # ---------------------------------------------------------------- data
    f = pd.read_csv(ROOT / cfg["inputs"]["features"])
    sample = pd.read_csv(ROOT / cfg["inputs"]["sample"])
    known = f[f["has_z"]].reset_index(drop=True)
    bll = f[f["CLASS"] == "bll"].reset_index(drop=True)
    kb = bll[bll["has_z"]].reset_index(drop=True)
    ub = bll[~bll["has_z"]].reset_index(drop=True)
    l5 = q1features.ladder()["L5"]
    l5_nohep = [c for c in l5 if c not in q2.HEP_FEATURES]
    print(f"known-z BL Lacs {len(kb)}, featureless BL Lacs {len(ub)}", flush=True)

    # ---------------------------------------------------------------- predictions
    b_primary = q2.cv_predictions(known, l5_nohep, "L5-noHEP", q1cfg)
    q1oof = pd.read_csv(ROOT / cfg["inputs"]["q1_oof"])
    b_secondary = (q1oof.query("setup=='bll_only' and target=='z' and model=='xgb' and level=='L5'")
                   .rename(columns={"repeat": "draw"})[["draw", "Source_Name", "z_true", "z_pred"]])
    n_seeds = cfg["final_models"]["n_seeds"]
    c_primary, hp1 = q2.final_predictions(kb, ub, l5_nohep, q1cfg, n_seeds)
    c_secondary, hp2 = q2.final_predictions(kb, ub, l5, q1cfg, n_seeds)
    preds = pd.concat([b_primary.assign(group="B", predictor="L5-noHEP"),
                       b_secondary.assign(group="B", predictor="L5"),
                       c_primary.assign(group="C", predictor="L5-noHEP"),
                       c_secondary.assign(group="C", predictor="L5")], ignore_index=True)
    preds.to_csv(res / "predictions.csv.gz", index=False)
    written.append(f"{cfg['outputs']['results_dir']}/predictions.csv.gz")
    save(pd.concat([hp1.assign(predictor="L5-noHEP"), hp2.assign(predictor="L5")]), "final_model_hyperparameters.csv")
    print(f"predictions done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- limits
    e_hep = 10 ** bll["log_highest_energy"]

    def zmax_series(tau, model, scale=1.0):
        return pd.Series(ebl.zmax_from_hep(e_hep, tau, model, scale), index=bll["Source_Name"])

    zmax = zmax_series(lim["tau_crit"], lim["ebl_model"])
    lim_tab = bll[["Source_Name", "has_z", "Redshift", "SED_class"]].assign(E_hep_GeV=e_hep.values,
                                                                            z_max=zmax.values)
    save(lim_tab, "hep_limits.csv")

    def core(zm, n_boot, seed):
        a = kb[kb["Source_Name"].map(zm).notna()]
        v_a = (a["Redshift"].values > a["Source_Name"].map(zm).values).astype(float)
        c_names = ub["Source_Name"][ub["Source_Name"].map(zm).notna()]
        power = int((c_names.map(zm) < cfg["power_threshold"]["zmax_below"]).sum())
        out = {"V_A": float(v_a.mean()), "n_A": int(len(v_a)), "n_C_with_limit": int(len(c_names)),
               "n_C_unconstrained": int(np.isinf(c_names.map(zm)).sum()), "power_count": power}
        for name, bp, cp in [("L5-noHEP", b_primary, c_primary), ("L5", b_secondary, c_secondary)]:
            vb, vc = q2.violation_prob(bp, zm), q2.violation_prob(cp, zm)
            out[name] = q2.excess_test(vb.values, zm[vb.index].values, vc.values, zm[vc.index].values,
                                       n_boot, seed, cfg["n_strata"])
        return out

    primary = core(zmax, bs["n_boot"], bs["seed"])
    underpowered = primary["power_count"] < cfg["power_threshold"]["min_sources"]

    # ---------------------------------------------------------------- H7: Narendra+22
    nar = q2.read_narendra(ROOT / cfg["inputs"]["narendra"])
    m = q2.match_names(nar["external_name"], sample, [ROOT / p for p in cfg["inputs"]["fgl_catalogs_for_name_lookup"]],
                       lim["name_match_radius_arcmin"])
    nar = nar.merge(m, on="external_name", how="left")
    nar = nar.merge(f[["Source_Name", "CLASS", "has_z"]], on="Source_Name", how="left")
    nar_c = nar[(nar["CLASS"] == "bll") & (nar["has_z"] == False)].copy()  # noqa: E712
    nar_c["z_max"] = nar_c["Source_Name"].map(zmax)
    nar_c = nar_c.dropna(subset=["z_max"])
    save(nar, "narendra_matched.csv")
    vb_p = q2.violation_prob(b_primary, zmax)
    h7 = {}
    for col in ["zCor", "zPred"]:
        vc = (nar_c[col].values > nar_c["z_max"].values).astype(float)
        h7[col] = q2.excess_test(vb_p.values, zmax[vb_p.index].values, vc, nar_c["z_max"].values,
                                 bs["n_boot"], bs["seed"] + 1, cfg["n_strata"])
    nar_counts = {"rows": int(len(nar)), "matched_by_name": int((nar["match_method"] == "name").sum()),
                  "matched_by_position": int((nar["match_method"] == "position").sum()),
                  "unmatched": int((nar["match_method"] == "unmatched").sum()),
                  "now_known_z_in_dr3": int((nar["has_z"] == True).sum()),  # noqa: E712
                  "featureless_bll_with_limit": int(len(nar_c))}

    # ---------------------------------------------------------------- Domínguez+24 (descriptive)
    dom = pd.read_csv(ROOT / cfg["inputs"]["dominguez"])
    md = q2.match_names(dom["Source_Name"], sample, [ROOT / p for p in cfg["inputs"]["fgl_catalogs_for_name_lookup"]],
                        lim["name_match_radius_arcmin"]).rename(columns={"Source_Name": "sample_name"})
    dom = dom.merge(md, left_on="Source_Name", right_on="external_name", how="left")
    dom = dom.merge(f[["Source_Name", "CLASS", "has_z"]].rename(columns={"Source_Name": "sample_name"}),
                    on="sample_name", how="left")
    dom_c = dom[(dom["CLASS"] == "bll") & (dom["has_z"] == False)]  # noqa: E712
    save(dom, "dominguez_matched.csv")
    nar_by = nar.dropna(subset=["Source_Name"]).set_index("Source_Name")
    dom_rows = []
    for subset, d in [("TS>=4", dom_c[dom_c["TS_peak"] >= lim["dominguez_ts_min"]]), ("all", dom_c)]:
        ul = pd.Series(d["z_ul84"].values, index=d["sample_name"].values)
        for name, cp in [("L5-noHEP", c_primary), ("L5", c_secondary)]:
            v = q2.violation_prob(cp, ul)
            dom_rows.append({"subset": subset, "predictor": name, **q2.rate_ci(v.values, bs["n_boot"], bs["seed"])})
        for col in ["zCor", "zPred"]:
            dd = d[d["sample_name"].isin(nar_by.index)]
            v = (nar_by.loc[dd["sample_name"], col].values > dd["z_ul84"].values).astype(float)
            dom_rows.append({"subset": subset, "predictor": f"Narendra {col}",
                             **q2.rate_ci(v, bs["n_boot"], bs["seed"])})
    dom_tab = pd.DataFrame(dom_rows)
    save(dom_tab, "dominguez_violation_rates.csv")

    # ---------------------------------------------------------------- descriptive
    vc_p = q2.violation_prob(c_primary, zmax)
    cmean = c_primary.groupby("Source_Name")["z_pred"].mean()
    bmean = b_primary.groupby("Source_Name")["z_pred"].mean()
    edges = q2.strata_edges(zmax[vc_p.index].values, cfg["n_strata"])
    desc = []
    for grp, v, src in [("A_true", None, kb), ("B_L5-noHEP", vb_p, None), ("C_L5-noHEP", vc_p, None)]:
        if grp == "A_true":
            a = kb[kb["Source_Name"].map(zmax).notna()]
            v = pd.Series((a["Redshift"].values > a["Source_Name"].map(zmax).values).astype(float),
                          index=a["Source_Name"].values)
        s = q2.assign_strata(zmax[v.index].values, edges)
        sed = bll.set_index("Source_Name").loc[v.index, "SED_class"].fillna("none").values
        for k in np.unique(s):
            desc.append({"group": grp, "by": "zmax_stratum", "level": int(k), "n": int((s == k).sum()),
                         "rate": float(v.values[s == k].mean())})
        for c in np.unique(sed):
            desc.append({"group": grp, "by": "SED_class", "level": str(c), "n": int((sed == c).sum()),
                         "rate": float(v.values[sed == c].mean())})
    save(pd.DataFrame(desc), "violation_rates_by_stratum_and_sed.csv")
    viol = vc_p[vc_p > 0].index
    excess = pd.DataFrame({"Source_Name": viol, "violation_prob": vc_p[viol].values,
                           "z_pred_mean": cmean[viol].values, "z_max": zmax[viol].values})
    excess["excess"] = excess["z_pred_mean"] - excess["z_max"]
    save(excess, "c_primary_violators.csv")

    # ---------------------------------------------------------------- sensitivity
    sens = []
    for tau in lim["sensitivity"]["tau_crit"]:
        sens.append(("tau_crit", tau, zmax_series(tau, lim["ebl_model"])))
    for mod in lim["sensitivity"]["ebl_model"]:
        sens.append(("ebl_model", mod, zmax_series(lim["tau_crit"], mod)))
    for sc in lim["sensitivity"]["energy_scale"]:
        sens.append(("energy_scale", sc, zmax_series(lim["tau_crit"], lim["ebl_model"], sc)))
    sens_rows = []
    for kind, val, zm in sens:
        o = core(zm, 500, bs["seed"] + 7)
        sens_rows.append({"vary": kind, "value": val, "V_A": o["V_A"], "power_count": o["power_count"],
                          "n_C_unconstrained": o["n_C_unconstrained"],
                          **{f"L5-noHEP_{k}": o["L5-noHEP"][k] for k in ["V_C", "V_B_w", "delta_V", "ci95_lo",
                                                                          "ci95_hi", "p_one_sided"]}})
    save(pd.DataFrame(sens_rows), "sensitivity.csv")

    # ---------------------------------------------------------------- decisions
    h6 = primary["L5-noHEP"]
    h6_rej = h6["p_one_sided"] <= cfg["alpha"]
    h7p = h7["zCor"]["p_one_sided"]
    decisions = pd.DataFrame([
        {"hypothesis": "H5", "statement": "V_A <= 0.05 (limits conservative)", "estimate": primary["V_A"],
         "ci95": "", "p": np.nan, "outcome": "passed" if primary["V_A"] <= 0.05 else "failed"},
        {"hypothesis": "H6", "statement": "dV = V_C - V_B,w > 0 (L5-noHEP)", "estimate": h6["delta_V"],
         "ci95": f"[{h6['ci95_lo']:.4f}, {h6['ci95_hi']:.4f}]", "p": h6["p_one_sided"],
         "outcome": ("supported" if h6_rej else
                     ("not supported; UNDERPOWERED - no consistency conclusion" if underpowered else "not supported"))},
        {"hypothesis": "H7", "statement": "Narendra+22 zCor: V_C > V_B,w", "estimate": h7["zCor"]["delta_V"],
         "ci95": f"[{h7['zCor']['ci95_lo']:.4f}, {h7['zCor']['ci95_hi']:.4f}]", "p": h7p,
         "outcome": ("supported" if h7p <= cfg["alpha"] else
                     ("not supported; UNDERPOWERED" if underpowered else "not supported"))},
    ])
    save(decisions, "hypothesis_tests.csv")
    summary = {"primary_limits": {"tau_crit": lim["tau_crit"], "ebl_model": lim["ebl_model"]},
               "H5_V_A": primary["V_A"], "n_A": primary["n_A"],
               "power": {"count_zmax_below_0.6": primary["power_count"],
                         "threshold": cfg["power_threshold"]["min_sources"], "underpowered": bool(underpowered),
                         "n_C_with_limit": primary["n_C_with_limit"],
                         "n_C_unconstrained": primary["n_C_unconstrained"]},
               "H6_primary_L5-noHEP": h6, "H6_secondary_L5": primary["L5"], "H7_narendra": h7,
               "narendra_matching": nar_counts}
    (res / "q2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written.append(f"{cfg['outputs']['results_dir']}/q2_summary.json")

    # ---------------------------------------------------------------- figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    top = 3.3
    for name, mean, col, lab in [("B", bmean, "C0", "Known z, cross-validated (B)"),
                                 ("C", cmean, "C3", "Featureless, final models (C)")]:
        zz = zmax[mean.index].dropna()
        x = np.where(np.isinf(zz.values), top, zz.values)
        a1.scatter(x, mean[zz.index].values, s=6, alpha=0.4, color=col, label=lab)
    a1.plot([0, 3], [0, 3], "k--", lw=1, label="Violation boundary $z_{pred}=z_{max}$")
    a1.axvline(3.0, color="0.6", lw=0.8)
    a1.text(top, 0.05, "unconstrained", rotation=90, ha="center", va="bottom", fontsize=7, color="0.4")
    a1.set_xlabel(r"HEP horizon limit $z_{max}$ ($\tau=3$, Saldaña-Lopez+21)")
    a1.set_ylabel("Predicted redshift (L5 without HEP)")
    a1.set_xlim(0, top + 0.15)
    a1.set_ylim(0, 2)
    a1.set_title("(a) Highest-energy-photon limits")
    a1.legend(frameon=False, fontsize=7, loc="upper left")
    dd = dom_c[dom_c["TS_peak"] >= lim["dominguez_ts_min"]]
    dd = dd[dd["sample_name"].isin(cmean.index)]
    a2.scatter(dd["z_ul84"], cmean[dd["sample_name"]].values, s=12, alpha=0.6, color="C3",
               label=f"Featureless BL Lacs, TS$\\geq$4 (n={len(dd)})")
    a2.plot([0, 3.2], [0, 3.2], "k--", lw=1)
    a2.set_xlabel(r"Domínguez+24 upper limit (84% C.L.)")
    a2.set_ylabel("Predicted redshift (L5 without HEP)")
    a2.set_xlim(0, 3.3)
    a2.set_ylim(0, 2)
    a2.set_title("(b) Photon-level EBL limits")
    a2.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(figd / "q2_predictions_vs_limits.png", dpi=150)
    written.append(f"{cfg['outputs']['figures_dir']}/q2_predictions_vs_limits.png")

    provenance.write_manifest(ROOT, cfg, ROOT / config_path,
                              inputs={k: v for k, v in cfg["inputs"].items() if isinstance(v, str)},
                              outputs=written, extra={"runtime_seconds": round(time.time() - t0)})
    print(decisions.to_string(index=False))
    print(json.dumps({"power": summary["power"], "narendra": nar_counts}, indent=2))
    print(dom_tab.to_string(index=False))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/q2.json")
    main(ap.parse_args().config)
