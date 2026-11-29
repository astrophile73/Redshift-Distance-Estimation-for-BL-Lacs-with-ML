"""Run Q1 (docs/q1_protocol.md) end to end.

    python scripts/run_q1.py --config config/q1.json
    python scripts/run_q1.py --config config/q1.json --smoke --outdir <scratch dir>

--smoke runs a tiny version (1 repeat, 3 XGBoost configurations, 200 rounds, 100
bootstrap resamples) to check the pipeline end to end. Its numbers are not results.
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

from blazarz import evaluation, gaia, provenance, q1cv, q1features, q1stats  # noqa: E402

LEVEL_ORDER = ["L1", "L2", "L3-HE", "L3", "L4", "L5"]


def apply_smoke(cfg, outdir):
    cfg = copy.deepcopy(cfg)
    cfg["run_name"] = "q1_smoke"
    cfg["cv"]["n_repeats"] = 1
    cfg["xgboost"]["n_configs"] = 3
    cfg["xgboost"]["max_rounds"] = 200
    cfg["bootstrap"]["n_boot"] = 100
    cfg["transfer"]["n_repeats"] = 1
    cfg["transfer"]["n_boot"] = 100
    cfg["outputs"] = {"features": str(Path(outdir) / "q1_features.csv"),
                      "results_dir": str(Path(outdir) / "results"),
                      "figures_dir": str(Path(outdir) / "figures")}
    return cfg


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def plot_skill(ss, path):
    sub = ss[(ss["target"] == "z") & (ss["subset"] == "bll")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    styles = {("bll_only", "xgb"): ("C0", "-", "BL Lac-only, XGBoost (primary)"),
              ("bll_only", "ridge"): ("C0", "--", "BL Lac-only, ridge"),
              ("pooled", "xgb"): ("C3", "-", "Pooled, XGBoost"),
              ("pooled", "ridge"): ("C3", "--", "Pooled, ridge")}
    x = np.arange(len(LEVEL_ORDER))
    for k, ((setup, model), (col, ls, lab)) in enumerate(styles.items()):
        s = sub[(sub["setup"] == setup) & (sub["model"] == model)].set_index("level").reindex(LEVEL_ORDER)
        off = (k - 1.5) * 0.08
        ax.errorbar(x + off, s["ss"], yerr=[s["ss"] - s["ci95_lo"], s["ci95_hi"] - s["ss"]],
                    color=col, ls=ls, marker="o", ms=4, capsize=2, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, ["L1\nphoton idx", "L2\n+spectral", "L3-HE\n+bands<10 GeV", "L3\n+bands>10 GeV",
                      "L4\n+sync. peak", "L5\n+Gaia"])
    ax.set_ylabel("Skill score vs BL Lac mean (BL Lacs)")
    ax.set_title("Redshift skill within BL Lacs (95% bootstrap CIs)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(config_path, smoke=False, outdir=None):
    cfg = provenance.load_config(ROOT / config_path)
    if smoke:
        cfg = apply_smoke(cfg, outdir)
    res_dir, fig_dir = resolve(cfg["outputs"]["results_dir"]), resolve(cfg["outputs"]["figures_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    t0 = time.time()

    # 1. Features
    sample = pd.read_csv(ROOT / cfg["inputs"]["sample"])
    gfeat = gaia.load_gaia_features(ROOT / cfg["inputs"]["gaia_dir"], ROOT / cfg["inputs"]["lac"])
    feats = q1features.build_features(sample, gfeat)
    feats.to_csv(resolve(cfg["outputs"]["features"]), index=False)
    written.append(cfg["outputs"]["features"])
    levels = q1features.ladder()
    known = feats[feats["has_z"]].reset_index(drop=True)
    print(f"features built: {len(feats)} sources, {len(known)} known z; levels: "
          + ", ".join(f"{k}={len(v)}" for k, v in levels.items()), flush=True)

    # 2. Nested CV, (repeat, fold) tasks in parallel
    tasks = []
    for r in range(cfg["cv"]["n_repeats"]):
        for f, (tr, te) in enumerate(q1cv.outer_folds(known, cfg["cv"]["n_splits"], cfg["cv"]["base_seed"] + r)):
            tasks.append((r, f, tr, te))
    out = Parallel(n_jobs=cfg["cv"]["n_jobs"], verbose=5)(
        delayed(q1cv.run_task)(r, f, tr, te, known, levels, cfg) for r, f, tr, te in tasks)
    oof = pd.concat([o[0] for o in out], ignore_index=True)
    chosen = pd.concat([o[1] for o in out], ignore_index=True)
    oof.to_csv(res_dir / "cv_oof_predictions.csv.gz", index=False)
    chosen.to_csv(res_dir / "chosen_hyperparameters.csv", index=False)
    written += [f"{cfg['outputs']['results_dir']}/cv_oof_predictions.csv.gz",
                f"{cfg['outputs']['results_dir']}/chosen_hyperparameters.csv"]
    print(f"CV done in {time.time() - t0:.0f}s; {len(oof)} prediction rows", flush=True)

    # 3. Descriptive metrics per repeat (mean, std)
    recs = []
    for keys, g in oof.groupby(["setup", "target", "model", "level", "repeat"]):
        subsets = [("all", g)] if keys[0] == "pooled" else []
        subsets += [(c, gc) for c, gc in g.groupby("CLASS")]
        for name, s in subsets:
            recs.append({**dict(zip(["setup", "target", "model", "level", "repeat"], keys)), "subset": name,
                         **evaluation.regression_metrics(s["z_true"], s["z_pred"],
                                                         cfg["metrics"]["outlier_threshold"])})
    desc = (pd.DataFrame(recs).drop(columns="repeat")
            .groupby(["setup", "target", "model", "level", "subset"]).agg(["mean", "std"]))
    desc.columns = [f"{a}_{b}" for a, b in desc.columns]
    desc.reset_index().to_csv(res_dir / "descriptive_metrics.csv", index=False)
    written.append(f"{cfg['outputs']['results_dir']}/descriptive_metrics.csv")

    # 4. Skill scores, contrasts, hypothesis tests
    ss, contrasts, _ = q1stats.bootstrap_tables(oof, cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"], levels)
    ss.to_csv(res_dir / "skill_scores.csv", index=False)
    contrasts.to_csv(res_dir / "skill_contrasts.csv", index=False)
    tests = q1stats.hypothesis_tests(contrasts, cfg["primary"], cfg["holm_alpha"])
    tests.to_csv(res_dir / "hypothesis_tests.csv", index=False)
    written += [f"{cfg['outputs']['results_dir']}/{n}" for n in
                ["skill_scores.csv", "skill_contrasts.csv", "hypothesis_tests.csv"]]

    # 5. Transfer diagnostic
    tc = cfg["transfer"]
    bll = feats[feats["CLASS"] == "bll"]
    auc, auc_gain = q1stats.transfer_auc(bll[bll["has_z"]], bll[~bll["has_z"]], levels["L5"], tc["params"],
                                         tc["n_rounds"], tc["n_splits"], tc["n_repeats"], tc["n_boot"], tc["seed"])
    (res_dir / "transfer_auc.json").write_text(json.dumps(auc, indent=2), encoding="utf-8")
    auc_gain.to_csv(res_dir / "transfer_feature_gain.csv", index=False)
    written += [f"{cfg['outputs']['results_dir']}/transfer_auc.json",
                f"{cfg['outputs']['results_dir']}/transfer_feature_gain.csv"]

    # 6. Figure and manifest
    plot_skill(ss, fig_dir / "q1_skill_by_level.png")
    written.append(f"{cfg['outputs']['figures_dir']}/q1_skill_by_level.png")
    runtime = time.time() - t0
    if not smoke:
        provenance.write_manifest(ROOT, cfg, ROOT / config_path,
                                  inputs={"sample": cfg["inputs"]["sample"], "lac": cfg["inputs"]["lac"],
                                          "gaia_raw": f"{cfg['inputs']['gaia_dir']}/gaia_dr3_matches_raw.csv"},
                                  outputs=written, extra={"runtime_seconds": round(runtime)})
    print(f"finished in {runtime:.0f}s; outputs in {res_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/q1.json")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    if a.smoke and not a.outdir:
        ap.error("--smoke requires --outdir")
    main(a.config, a.smoke, a.outdir)
