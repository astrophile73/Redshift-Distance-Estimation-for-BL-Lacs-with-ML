"""Figures used by both the notebooks and ``scripts/run_phase0.py``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_COLORS = {"bll": "#2a7ab9", "fsrq": "#d1495b", "bcu": "#7a7a7a"}
CLASS_LABELS = {"bll": "BL Lac", "fsrq": "FSRQ", "bcu": "BCU"}
MODEL_LABELS = {
    "mean": "Overall mean",
    "class_mean": "Class mean",
    "linear_pl_index": "Linear (photon index)",
    "xgb_v0": "XGBoost (23 features)",
}


def plot_sample(sample: pd.DataFrame, path=None):
    """Left: redshift distribution of the known-z sample by class. Right: class mix with and without z."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    known = sample[sample["has_z"]]
    bins = np.linspace(0, known["Redshift"].max(), 35)
    for c in ["bll", "bcu", "fsrq"]:
        a1.hist(known.loc[known["CLASS"] == c, "Redshift"], bins=bins, histtype="step", lw=2,
                color=CLASS_COLORS[c], label=f"{CLASS_LABELS[c]} (n={int((known['CLASS'] == c).sum())})")
    a1.set_xlabel("Spectroscopic redshift $z$")
    a1.set_ylabel("Number of sources")
    a1.set_title("Sources with a known redshift")
    a1.legend(frameon=False)

    counts = sample.groupby(["has_z", "CLASS"]).size().unstack(fill_value=0)
    x = np.arange(2)
    bottom = np.zeros(2)
    for c in ["bll", "fsrq", "bcu"]:
        vals = np.array([counts.loc[True].get(c, 0), counts.loc[False].get(c, 0)])
        a2.bar(x, vals, bottom=bottom, color=CLASS_COLORS[c], label=CLASS_LABELS[c], width=0.6)
        bottom += vals
    a2.set_xticks(x, ["Known $z$\n(training)", "Unknown $z$\n(target)"])
    a2.set_ylabel("Number of sources")
    a2.set_title("Class composition")
    a2.legend(frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_skill_by_class(summary: pd.DataFrame, path=None):
    """R^2 of each model, overall and within each class (error bars: std over CV repeats)."""
    subsets = ["all", "bll", "fsrq", "bcu"]
    models = [m for m in MODEL_LABELS if m in summary["model"].unique()]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        s = summary[summary["model"] == m].set_index("subset").reindex(subsets)
        ax.bar(np.arange(len(subsets)) + (k - (len(models) - 1) / 2) * w, s["r2_mean"], w,
               yerr=s["r2_std"], capsize=2, label=MODEL_LABELS[m])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(subsets)), ["All sources", "BL Lac only", "FSRQ only", "BCU only"])
    ax.set_ylabel("Cross-validated $R^2$")
    ax.set_title("Predictive skill overall and within each class")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_pred_vs_true(oof: pd.DataFrame, model="xgb_v0", path=None):
    """Out-of-fold predicted vs true redshift, averaged over CV repeats, one panel per class."""
    g = (oof[oof["model"] == model]
         .groupby(["Source_Name", "CLASS"], as_index=False)
         .agg(z_true=("z_true", "first"), z_pred=("z_pred", "mean")))
    zmax = max(g["z_true"].max(), g["z_pred"].max()) * 1.05
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, c in zip(axes, ["bll", "fsrq", "bcu"]):
        s = g[g["CLASS"] == c]
        ax.scatter(s["z_true"], s["z_pred"], s=8, alpha=0.5, color=CLASS_COLORS[c])
        ax.plot([0, zmax], [0, zmax], "k--", lw=1, label="Perfect prediction")
        ax.axhline(s["z_true"].mean(), color=CLASS_COLORS[c], lw=1, ls=":",
                   label="Class mean (baseline)")
        ax.set_title(f"{CLASS_LABELS[c]} (n={len(s)})")
        ax.set_xlabel("True redshift")
        ax.set_xlim(0, zmax)
        ax.set_ylim(0, zmax)
    axes[0].set_ylabel("Predicted redshift (out-of-fold)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{MODEL_LABELS.get(model, model)}: predicted vs true redshift", y=1.0)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
