"""EXPLORATORY (not pre-registered; decided after seeing the Q1 results).

Question: does the information in the >10 GeV bands (H2) survive once the
synchrotron peak (L4) or the synchrotron peak + Gaia (L5) are known? If the gain
disappears, it was most likely SED-type information rather than an EBL imprint.

    python scripts/run_q1_exploratory.py --config config/q1.json

Uses the primary setup only (BL Lac-only, z target), both models, and the same outer
folds, seeds and XGBoost candidate configurations as the main Q1 run, so L4 and L5
are recomputed identically (checked against results/q1) and every contrast is paired.
No Holm decisions are made: estimates and 95% bootstrap CIs only.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blazarz import provenance, q1cv, q1features  # noqa: E402

HE = {"LogF6", "LogF7", "LogF8", "UL6", "UL7", "UL8", "HR_5_6", "HR_6_7", "HR_7_8"}


def main(config_path):
    cfg = provenance.load_config(ROOT / config_path)
    cfg = copy.deepcopy(cfg)
    cfg["setups"], cfg["targets"] = ["bll_only"], ["z"]
    out_dir = ROOT / "results" / "q1_exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(ROOT / cfg["outputs"]["features"])
    known = feats[feats["has_z"]].reset_index(drop=True)
    lad = q1features.ladder()
    levels = {"L4": lad["L4"], "L4-HE": [f for f in lad["L4"] if f not in HE],
              "L5": lad["L5"], "L5-HE": [f for f in lad["L5"] if f not in HE]}

    tasks = []
    for r in range(cfg["cv"]["n_repeats"]):
        for f, (tr, te) in enumerate(q1cv.outer_folds(known, cfg["cv"]["n_splits"], cfg["cv"]["base_seed"] + r)):
            tasks.append((r, f, tr, te))
    res = Parallel(n_jobs=cfg["cv"]["n_jobs"], verbose=5)(
        delayed(q1cv.run_task)(r, f, tr, te, known, levels, cfg) for r, f, tr, te in tasks)
    oof = pd.concat([o[0] for o in res], ignore_index=True)
    oof.to_csv(out_dir / "cv_oof_predictions.csv.gz", index=False)

    # Reproducibility check against the main run (L4, L5 must be identical).
    main_oof = pd.read_csv(ROOT / cfg["outputs"]["results_dir"] / "cv_oof_predictions.csv.gz")
    key = ["repeat", "fold", "model", "level", "Source_Name"]
    a = oof[oof["level"].isin(["L4", "L5"])].set_index(key)["z_pred"]
    b = main_oof.query("setup=='bll_only' and target=='z' and level in ['L4','L5']").set_index(key)["z_pred"]
    max_diff = float((a - b.reindex(a.index)).abs().max())

    # Paired bootstrap on per-source squared errors averaged over repeats.
    e = oof.assign(se=(oof["z_pred"] - oof["z_true"]) ** 2)
    w = e.groupby(["Source_Name", "model", "level"])["se"].mean().unstack(["model", "level"])
    base = w[("baseline", "L0")].to_numpy()
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    idx = rng.integers(0, len(w), size=(cfg["bootstrap"]["n_boot"], len(w)))
    rows = []
    for model in ["xgb", "ridge"]:
        for hi, lo in [("L4", "L4-HE"), ("L5", "L5-HE")]:
            eh, el = w[(model, hi)].to_numpy(), w[(model, lo)].to_numpy()
            point = (el.mean() - eh.mean()) / base.mean()
            boot = (el[idx].mean(1) - eh[idx].mean(1)) / base[idx].mean(1)
            rows.append({"model": model, "contrast": f"{hi} - {lo}", "delta_ss": point,
                         "ci95_lo": np.percentile(boot, 2.5), "ci95_hi": np.percentile(boot, 97.5),
                         "p_two_sided": min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (len(boot) + 1),
                                                         (np.sum(boot >= 0) + 1) / (len(boot) + 1)))})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "he_band_contrasts.csv", index=False)
    info = {"status": "EXPLORATORY - not pre-registered", "reproducibility_max_abs_diff_L4_L5": max_diff,
            "n_bll": int(len(w)), "software": provenance.package_versions(),
            "git_commit": provenance.git_commit(ROOT)}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("reproducibility max |diff| vs main run (L4, L5):", max_diff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/q1.json")
    main(ap.parse_args().config)
