"""Run Phase 0 end to end from a config file.

    python scripts/run_phase0.py --config config/phase0.json

Steps: build the 4LAC-DR3 sample, engineer features, cross-validate the original
model against baselines, train the final model, predict the unknown-z sources,
make figures, and write a run manifest (config, input hashes, software versions).
The notebooks call the same functions; this script is the headless equivalent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import xgboost as xgb  # noqa: E402

from blazarz import catalogs, evaluation, features, plots, provenance  # noqa: E402


def main(config_path: str) -> None:
    cfg = provenance.load_config(ROOT / config_path)
    out = cfg["outputs"]
    res_dir = ROOT / out["results_dir"]
    fig_dir = ROOT / out["figures_dir"]
    for d in [res_dir, fig_dir, (ROOT / out["sample"]).parent,
              (ROOT / out["features_known"]).parent, (ROOT / out["model"]).parent]:
        d.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Sample
    sample, log = catalogs.build_sample(ROOT / cfg["catalogs"]["lac"], ROOT / cfg["catalogs"]["fgl"],
                                        cfg["sample"]["classes"],
                                        cfg["catalogs"]["position_match_radius_arcmin"])
    sample.to_csv(ROOT / out["sample"], index=False)
    written.append(out["sample"])
    (res_dir / "sample_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    written.append(f"{out['results_dir']}/sample_log.json")
    catalogs.band_detection_summary(sample).to_csv(res_dir / "band_detection_summary.csv", index=False)
    written.append(f"{out['results_dir']}/band_detection_summary.csv")
    print("sample:", {k: v for k, v in log.items() if k != "unmatched_dropped"})

    # 2. Features
    feats = features.engineer_features(sample, cfg["features"]["log_floor"])
    fcols = features.feature_columns(cfg["features"]["set"])
    known = feats[feats["has_z"]].reset_index(drop=True)
    unknown = feats[~feats["has_z"]].reset_index(drop=True)
    known.to_csv(ROOT / out["features_known"], index=False)
    unknown.to_csv(ROOT / out["features_unknown"], index=False)
    written += [out["features_known"], out["features_unknown"]]

    # 3. Cross-validation
    oof = evaluation.cross_validate(known, fcols, cfg["xgboost"], cfg["cv"])
    oof.to_csv(res_dir / "cv_oof_predictions.csv", index=False)
    summary = evaluation.summarise(oof, cfg["metrics"]["outlier_threshold"])
    summary.to_csv(res_dir / "cv_metrics.csv", index=False)
    written += [f"{out['results_dir']}/cv_oof_predictions.csv", f"{out['results_dir']}/cv_metrics.csv"]
    print(summary[["model", "subset", "n", "r2_mean", "r2_std", "sigma_nmad_mean", "slope_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 4. Final model on all known-z sources, importance, predictions for unknown-z sources
    booster = evaluation.train_xgb(known, fcols, cfg["xgboost"], cfg["cv"]["base_seed"])
    booster.save_model(ROOT / out["model"])
    written.append(out["model"])
    evaluation.gain_importance(booster).to_csv(res_dir / "feature_importance_gain.csv", index=False)
    written.append(f"{out['results_dir']}/feature_importance_gain.csv")
    preds = unknown[["Source_Name", "RAJ2000", "DEJ2000", "CLASS", "SED_class"]].copy()
    preds["z_pred_xgb_v0"] = booster.predict(xgb.DMatrix(unknown[fcols]))
    preds.to_csv(res_dir / "target_predictions_unvalidated.csv", index=False)
    written.append(f"{out['results_dir']}/target_predictions_unvalidated.csv")

    # 5. Figures
    plots.plot_sample(sample, fig_dir / "01_sample.png")
    plots.plot_skill_by_class(summary, fig_dir / "02_skill_by_class.png")
    plots.plot_pred_vs_true(oof, "xgb_v0", fig_dir / "03_pred_vs_true.png")
    written += [f"{out['figures_dir']}/{n}" for n in
                ["01_sample.png", "02_skill_by_class.png", "03_pred_vs_true.png"]]

    # 6. Manifest
    m = provenance.write_manifest(ROOT, cfg, ROOT / config_path,
                                  inputs={"lac": cfg["catalogs"]["lac"], "fgl": cfg["catalogs"]["fgl"]},
                                  outputs=written)
    print("manifest:", m.relative_to(ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/phase0.json")
    main(ap.parse_args().config)
