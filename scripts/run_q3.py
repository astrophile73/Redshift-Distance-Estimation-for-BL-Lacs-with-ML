"""Run Q3 (docs/q3_protocol.md) end to end.

    python scripts/run_q3.py --config config/q3.json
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

from blazarz import provenance, q1features, q2, q3  # noqa: E402


def holm(pvals, alpha):
    order = np.argsort(pvals)
    m = len(pvals)
    rej = np.zeros(m, bool)
    thr = np.zeros(m)
    for k, i in enumerate(order):
        thr[i] = alpha / (m - k)
    for i in order:
        if pvals[i] <= thr[i]:
            rej[i] = True
        else:
            break
    return rej, thr


def main(config_path):
    t0 = time.time()
    cfg = provenance.load_config(ROOT / config_path)
    q1cfg = provenance.load_config(ROOT / cfg["q1_config"])
    res, figd = ROOT / cfg["outputs"]["results_dir"], ROOT / cfg["outputs"]["figures_dir"]
    res.mkdir(parents=True, exist_ok=True)
    figd.mkdir(parents=True, exist_ok=True)
    nb, seed = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"]
    written = []

    def save(df, name):
        df.to_csv(res / name, index=False)
        written.append(f"{cfg['outputs']['results_dir']}/{name}")

    # ---------------------------------------------------------------- data and groups
    feats = pd.read_csv(ROOT / cfg["inputs"]["features"])
    shaw = q3.read_shaw(ROOT / cfg["inputs"]["shaw"])
    cp = q3.counterpart_positions(ROOT / cfg["inputs"]["lac"])
    cp = cp[cp["Source_Name"].isin(feats["Source_Name"])].reset_index(drop=True)
    matched = q3.match_shaw(shaw, cp, cfg["match_radius_arcsec"])
    fm = [len(q3.match_shaw(shaw, cp, cfg["match_radius_arcsec"], s)) / len(shaw)
          for s in (+cfg["false_match_shift_arcmin"], -cfg["false_match_shift_arcmin"])]
    groups = q3.build_groups(matched, feats)
    save(groups, "groups.csv")
    K, C = groups[groups["group"] == "K"], groups[groups["group"] == "C"]
    match_info = {"shaw_rows": int(len(shaw)), "matched": int(len(matched)),
                  "false_match_rate": float(np.mean(fm)), "n_K": int(len(K)), "n_C": int(len(C)),
                  "n_K_firm": int(K["L_firm"].notna().sum()), "n_C_firm": int(C["L_firm"].notna().sum())}
    print(json.dumps(match_info), flush=True)

    # ---------------------------------------------------------------- H8 gate (true z, group K)
    def v_true(col):
        k = K.dropna(subset=[col])
        return float((k["Redshift"] < k[col]).mean()), int(len(k))

    vf, nf = v_true("L_firm")
    vh, nh = v_true("L_host")
    vb_, nb_ = v_true("L_best")
    firm_ok = vf <= cfg["gate"]["firm_max_violation"]
    host_ok = vh <= cfg["gate"]["host_max_violation"]
    if firm_ok and host_ok:
        primary_L = "L_best"
    elif firm_ok:
        primary_L = "L_firm"
    else:
        primary_L = None
    power_n = int((C[primary_L] >= cfg["power"]["L_at_least"]).sum()) if primary_L else 0
    power_min = cfg["power"]["min_sources_best"] if primary_L == "L_best" else cfg["power"]["min_sources_firm"]
    underpowered = primary_L is None or power_n < power_min
    gate = {"V_true_firm": vf, "n_firm": nf, "firm_valid": bool(firm_ok),
            "V_true_host": vh, "n_host": nh, "host_valid": bool(host_ok),
            "V_true_best": vb_, "n_best": nb_, "primary_limit": primary_L,
            "power_count": power_n, "power_threshold": power_min, "underpowered": bool(underpowered)}
    print(json.dumps(gate), flush=True)

    # ---------------------------------------------------------------- predictions
    q1oof = pd.read_csv(ROOT / cfg["inputs"]["q1_oof"]).query("setup=='bll_only' and target=='z'")
    q2p = pd.read_csv(ROOT / cfg["inputs"]["q2_predictions"])
    kb = feats[(feats["CLASS"] == "bll") & feats["has_z"]].reset_index(drop=True)
    ub = feats[(feats["CLASS"] == "bll") & ~feats["has_z"]].reset_index(drop=True)
    l3 = q1features.ladder()["L3"]
    c_l3, hp = q2.final_predictions(kb, ub, l3, q1cfg, cfg["final_models"]["n_seeds"])
    save(hp, "final_model_hyperparameters_L3.csv")
    const_c = float(kb["Redshift"].mean())

    def k_oof(level, model="xgb"):
        d = q1oof[(q1oof["level"] == level) & (q1oof["model"] == model)]
        return d.rename(columns={"repeat": "draw"})[["draw", "Source_Name", "z_pred"]]

    preds = {
        "L5": (k_oof("L5"), q2p.query("group=='C' and predictor=='L5'")[["draw", "Source_Name", "z_pred"]]),
        "L3": (k_oof("L3"), c_l3),
        "L5-noHEP": (q2p.query("group=='B' and predictor=='L5-noHEP'")[["draw", "Source_Name", "z_pred"]],
                     q2p.query("group=='C' and predictor=='L5-noHEP'")[["draw", "Source_Name", "z_pred"]]),
        "constant": (k_oof("L0", "baseline"),
                     pd.DataFrame({"draw": 0, "Source_Name": ub["Source_Name"], "z_pred": const_c})),
    }
    allp = pd.concat([pd.concat([k.assign(group="K"), c.assign(group="C")]).assign(predictor=n)
                      for n, (k, c) in preds.items()], ignore_index=True)
    allp = allp[allp["Source_Name"].isin(groups["Source_Name"])]
    allp.to_csv(res / "predictions_on_limited_sources.csv.gz", index=False)
    written.append(f"{cfg['outputs']['results_dir']}/predictions_on_limited_sources.csv.gz")
    print(f"predictions ready ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- statistics
    def stats_for(limit_col, n_boot, sd):
        Lk = K.set_index("Source_Name")[limit_col].dropna()
        Lc = C.set_index("Source_Name")[limit_col].dropna()
        out = {}
        vconst_c = q3.viol_below(preds["constant"][1], Lc)
        for name, (kp, cpd) in preds.items():
            vk, vc = q3.viol_below(kp, Lk), q3.viol_below(cpd, Lc)
            e = q2.excess_test(vk.values, Lk[vk.index].values, vc.values, Lc[vc.index].values, n_boot, sd,
                               cfg["n_strata"])
            e["V_K"] = float(vk.mean())
            out[name] = {"H9": e}
            if name != "constant":
                common = vc.index.intersection(vconst_c.index)
                out[name]["H10"] = q3.paired_improvement(vc[common].values, vconst_c[common].values, n_boot, sd + 1)
        return out

    results = {lc: stats_for(lc, nb if lc == primary_L else 1000, seed) for lc in ["L_best", "L_firm", "L_host"]}
    rows = []
    for lc, d in results.items():
        for pred, r in d.items():
            h9 = r["H9"]
            row = {"limit": lc, "predictor": pred, "n_K": h9["n_B"], "n_C": h9["n_C"], "V_K": h9["V_K"],
                   "V_K_w": h9["V_B_w"], "V_C": h9["V_C"], "dV": h9["delta_V"], "dV_lo": h9["ci95_lo"],
                   "dV_hi": h9["ci95_hi"], "p_H9": h9["p_one_sided"]}
            if "H10" in r:
                row.update({"V_const_C": r["H10"]["V_const"], "diff_vs_const": r["H10"]["diff"],
                            "diff_lo": r["H10"]["ci95_lo"], "diff_hi": r["H10"]["ci95_hi"],
                            "p_H10": r["H10"]["p_one_sided"]})
            rows.append(row)
    table = pd.DataFrame(rows)
    save(table, "violation_statistics.csv")

    # ---------------------------------------------------------------- decisions
    if primary_L:
        prim = results[primary_L]["L5"]
        p = np.array([prim["H9"]["p_one_sided"], prim["H10"]["p_one_sided"]])
        rej, thr = holm(p, cfg["alpha"])
    else:
        prim, p, rej, thr = None, np.array([np.nan, np.nan]), np.array([False, False]), np.array([np.nan, np.nan])

    def outcome(r):
        if primary_L is None:
            return "not tested (gate failed)"
        if r:
            return "supported"
        return "not supported; UNDERPOWERED" if underpowered else "not supported"

    dec = pd.DataFrame([
        {"hypothesis": "H8", "statement": "limits valid on group K (true z)",
         "estimate": f"firm {vf:.3f} (n={nf}), host {vh:.3f} (n={nh})", "ci95": "", "p": np.nan,
         "holm_threshold": np.nan, "outcome": f"firm {'valid' if firm_ok else 'INVALID'}, host "
                                              f"{'valid' if host_ok else 'INVALID'}; primary limit = {primary_L}"},
        {"hypothesis": "H9", "statement": "dV = V_C - V_K,w > 0 (L5)",
         "estimate": f"{prim['H9']['delta_V']:.4f}" if prim else "",
         "ci95": f"[{prim['H9']['ci95_lo']:.4f}, {prim['H9']['ci95_hi']:.4f}]" if prim else "",
         "p": p[0], "holm_threshold": thr[0], "outcome": outcome(rej[0])},
        {"hypothesis": "H10", "statement": "V_C(L5) < V_C(constant BL Lac mean)",
         "estimate": f"{prim['H10']['diff']:.4f}" if prim else "",
         "ci95": f"[{prim['H10']['ci95_lo']:.4f}, {prim['H10']['ci95_hi']:.4f}]" if prim else "",
         "p": p[1], "holm_threshold": thr[1], "outcome": outcome(rej[1])},
    ])
    save(dec, "hypothesis_tests.csv")

    # ---------------------------------------------------------------- descriptive
    if primary_L:
        Lc = C.set_index("Source_Name")[primary_L]
        cmean = preds["L5"][1].groupby("Source_Name")["z_pred"].mean()
        vc = q3.viol_below(preds["L5"][1], Lc)
        mag = pd.DataFrame({"Source_Name": vc.index, "violation_prob": vc.values, "L": Lc[vc.index].values,
                            "z_pred_mean": cmean[vc.index].values})
        mag["deficit"] = mag["L"] - mag["z_pred_mean"]
        mag["SED_class"] = mag["Source_Name"].map(feats.set_index("Source_Name")["SED_class"]).fillna("none")
        save(mag, "c_primary_per_source.csv")
        sed = mag.groupby("SED_class").agg(n=("violation_prob", "size"), rate=("violation_prob", "mean"))
        save(sed.reset_index(), "c_primary_by_sed.csv")
    nar = pd.read_csv(ROOT / cfg["inputs"]["narendra_matched"]).dropna(subset=["Source_Name"])
    nar_rows = []
    for lc in ["L_best", "L_firm", "L_host"]:
        Lc = C.set_index("Source_Name")[lc].dropna()
        ov = nar[nar["Source_Name"].isin(Lc.index)]
        for col in ["zCor", "zPred"]:
            v = (ov[col].values < Lc[ov["Source_Name"]].values).astype(float)
            nar_rows.append({"limit": lc, "column": col, **q2.rate_ci(v, 1000, seed)})
    save(pd.DataFrame(nar_rows), "narendra_violation_rates.csv")

    # ---------------------------------------------------------------- sensitivity
    sens = []
    for kind, kw in [("host_col", {"host_col": cfg["sensitivity"]["host_col"]}),
                     ("match_radius_arcsec", {"radius": cfg["sensitivity"]["match_radius_arcsec"]})]:
        mt = q3.match_shaw(shaw, cp, kw.get("radius", cfg["match_radius_arcsec"]))
        g = q3.build_groups(mt, feats, kw.get("host_col", "z22_5"))
        Kk, Cc = g[g["group"] == "K"], g[g["group"] == "C"]
        lc = primary_L or "L_firm"
        Lk, Lc = Kk.set_index("Source_Name")[lc].dropna(), Cc.set_index("Source_Name")[lc].dropna()
        vk, vc = q3.viol_below(preds["L5"][0], Lk), q3.viol_below(preds["L5"][1], Lc)
        e = q2.excess_test(vk.values, Lk[vk.index].values, vc.values, Lc[vc.index].values, 1000, seed, cfg["n_strata"])
        sens.append({"vary": kind, "value": list(kw.values())[0], "limit": lc,
                     "V_true_K": float((Kk.dropna(subset=[lc])["Redshift"] < Kk.dropna(subset=[lc])[lc]).mean()),
                     "n_K": e["n_B"], "n_C": e["n_C"], "V_C": e["V_C"], "V_K_w": e["V_B_w"], "dV": e["delta_V"],
                     "dV_lo": e["ci95_lo"], "dV_hi": e["ci95_hi"], "p": e["p_one_sided"]})
    save(pd.DataFrame(sens), "sensitivity.csv")

    summary = {"matching": match_info, "H8_gate": gate,
               "primary": {"limit": primary_L, "H9": prim["H9"] if prim else None,
                           "H10": prim["H10"] if prim else None}}
    (res / "q3_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    written.append(f"{cfg['outputs']['results_dir']}/q3_summary.json")

    # ---------------------------------------------------------------- figure
    # If the gate failed, the figure is descriptive and uses L_best.
    primary_L_fig = primary_L or "L_best"
    if True:
        fig, ax = plt.subplots(figsize=(6.2, 5))
        for grp, kp_or_cp, col, lab in [("K", preds["L5"][0], "C0", "Known z now (control K)"),
                                        ("C", preds["L5"][1], "C3", "Featureless (C)")]:
            gg = groups[groups["group"] == grp].set_index("Source_Name")[primary_L_fig].dropna()
            mean = kp_or_cp.groupby("Source_Name")["z_pred"].mean().reindex(gg.index)
            ax.scatter(gg.values, mean.values, s=14, alpha=0.6, color=col, label=f"{lab}, n={len(gg)}")
        kk = groups[groups["group"] == "K"].dropna(subset=[primary_L_fig])
        ax.scatter(kk[primary_L_fig], kk["Redshift"], s=10, marker="x", color="0.5", alpha=0.6, label="Control: true z")
        ax.plot([0, 2], [0, 2], "k--", lw=1, label="$z_{pred} = L$ (below: violation)")
        ax.axhline(const_c, color="0.4", ls=":", lw=1, label=f"BL Lac mean z = {const_c:.2f}")
        ax.set_xlabel("Shaw+13 spectroscopic lower limit $L$")
        ax.set_ylabel("Redshift (predicted: L5 model)")
        ax.set_xlim(0, 1.8)
        ax.set_ylim(0, 2.0)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        suffix = "" if primary_L else "\n(DESCRIPTIVE: validity gate H8 failed)"
        ax.set_title("ML redshifts vs Shaw+13 lower limits" + suffix, fontsize=10)
        fig.tight_layout()
        fig.savefig(figd / "q3_predictions_vs_lower_limits.png", dpi=150)
        written.append(f"{cfg['outputs']['figures_dir']}/q3_predictions_vs_lower_limits.png")

    provenance.write_manifest(ROOT, cfg, ROOT / config_path,
                              inputs={k: v for k, v in cfg["inputs"].items()}, outputs=written,
                              extra={"runtime_seconds": round(time.time() - t0)})
    print(dec.to_string(index=False))
    print(table.round(4).to_string(index=False))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/q3.json")
    main(ap.parse_args().config)
