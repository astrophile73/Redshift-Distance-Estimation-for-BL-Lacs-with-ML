"""Label-quality census report (descriptive; see docs/label_census.md).

    python scripts/label_census_report.py

Inputs: data/raw/ned_census/ (from scripts/ned_label_census.py), data/processed/q1_features.csv,
results/q3/groups.csv. Outputs: results/label_census/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blazarz import labels  # noqa: E402

SDSS_PIPELINE = {"2016SDSSD.C...0000:", "2007SDSS6.C...0000:"}
COMPILATION_1CGH = "2025MNRAS.539.1458A"


def main():
    out = ROOT / "results" / "label_census"
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data/raw/ned_census/ned_objdir_raw.csv")
    pos = pd.read_csv(ROOT / "data/raw/ned_census/input_positions.csv")
    ps = labels.per_source(labels.assign_rows(raw, pos, 2.0))
    f = pd.read_csv(ROOT / "data/processed/q1_features.csv")
    b = f[f["CLASS"] == "bll"][["Source_Name", "has_z", "Redshift", "SED_class"]].merge(ps, on="Source_Name",
                                                                                         how="left")
    known = b[b["has_z"]].copy()
    known["label_cat"] = labels.classify(known)
    known["ref_kind"] = known["ned_z_ref"].map(
        lambda r: "sdss_pipeline" if r in SDSS_PIPELINE else ("1CGH_compilation" if r == COMPILATION_1CGH
                                                              else ("none" if pd.isna(r) else "other")))
    known.to_csv(out / "known_z_label_provenance.csv", index=False)

    unknown = b[~b["has_z"]]
    q3 = pd.read_csv(ROOT / "results/q3/groups.csv")
    kq = q3[q3["group"] == "K"].merge(known[["Source_Name", "label_cat"]], on="Source_Name", how="left")
    kq["violates_shaw"] = kq["Redshift"] < kq["L_best"]

    summary = {
        "n_known_z_bll": int(len(known)),
        "categories": known["label_cat"].value_counts().reindex(labels.ORDER).fillna(0).astype(int).to_dict(),
        "category_by_ref_kind": pd.crosstab(known["ref_kind"], known["label_cat"]).to_dict(orient="index"),
        "zflag_counts": known["ned_zflag"].fillna("NONE").value_counts().to_dict(),
        "top_references": known["ned_z_ref"].value_counts().head(15).to_dict(),
        "featureless_bll": {"n": int(len(unknown)), "ned_has_z": int(unknown["ned_z"].notna().sum()),
                            "ned_spectroscopic_flag": int((unknown["ned_zflag"].fillna("").str[:1] == "S").sum())},
        "q3_control_category_x_violation": pd.crosstab(kq["label_cat"], kq["violates_shaw"]).to_dict(orient="index"),
    }
    (out / "census_summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
