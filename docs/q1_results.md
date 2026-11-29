# Q1 Results: Redshift Information Within the BL Lac Class

**Protocol:** [q1_protocol.md](q1_protocol.md) v1.0 and its deviations log (pre-registered: commits `37e4d22`, `020f54d`, `3aed331`, `7695f24`)
**Run:** 2026-11-29, code at commit `7695f24`, 39 min on 16 CPUs. Provenance: [results/q1/run_manifest.json](../results/q1/run_manifest.json)
**Command:** `python scripts/run_q1.py --config config/q1.json`

Everything in Sections 1–3 follows the pre-registered rules. Section 4 is interpretation. The exploratory follow-up is reported separately and is not used for the confirmatory conclusions.

## 1. Pre-registered decisions

Primary analysis: models trained on BL Lacs only and evaluated on BL Lacs (n = 860), target z, XGBoost. The skill score is SS = 1 − MSE(model)/MSE(training-fold BL Lac mean). Uncertainties come from a paired bootstrap over sources (1,000 resamples). Holm correction at α = 0.05.

| | Hypothesis | Contrast | Estimate | 95% CI | 98.75% CI | p | Holm threshold | Outcome |
|---|---|---|---|---|---|---|---|---|
| H1 | Gamma-ray features give no skill | SS(L3) | 0.053 | [0.026, 0.083] | [0.017, 0.090] | 0.001 | 0.0125 | **Rejected**: gamma-ray features have skill |
| H2 | Bands above 10 GeV add no skill | ΔSS(L3 − L3-HE) | 0.016 | [0.002, 0.030] | [−0.001, 0.034] | 0.028 | 0.050 | **Rejected** (marginal) |
| H3 | The synchrotron peak adds skill | ΔSS(L4 − L3) | 0.049 | [0.021, 0.075] | [0.011, 0.085] | 0.002 | 0.025 | **Supported** |
| H4 | Gaia photometry adds skill | ΔSS(L5 − L4) | 0.100 | [0.068, 0.130] | [0.057, 0.141] | 0.001 | 0.0167 | **Supported** |

H2 is rejected only at the last Holm step, and its Bonferroni 98.75% interval includes zero. It should be described as marginal.

## 2. Skill by feature level (BL Lacs, 95% CIs)

| Setup / target / model | L1 | L2 | L3-HE | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| **BL Lac-only / z / XGBoost (primary)** | 0.009 [−0.006, 0.022] | 0.038 [0.012, 0.066] | 0.037 [0.013, 0.062] | 0.053 [0.026, 0.083] | 0.102 [0.064, 0.140] | **0.201** [0.155, 0.245] |
| BL Lac-only / z / ridge | 0.015 | 0.031 | 0.025 | 0.067 | 0.119 | 0.229 [0.182, 0.280] |
| BL Lac-only / 1/(1+z) / XGBoost | −0.023 | 0.020 | 0.012 | 0.030 | 0.084 | 0.189 [0.150, 0.233] |
| Pooled / z / XGBoost | −0.248 | −0.102 | −0.113 | −0.088 | 0.051 | 0.174 [0.085, 0.260] |
| Pooled / z / ridge | −0.293 | −0.226 | −0.218 | −0.181 | −0.115 | 0.125 [0.014, 0.221] |

Full tables: [skill_scores.csv](../results/q1/skill_scores.csv), [skill_contrasts.csv](../results/q1/skill_contrasts.csv). Figure: [q1_skill_by_level.png](../figures/q1/q1_skill_by_level.png).

**Descriptive metrics, primary setup at L5** (mean over 10 repeats): R² = 0.20, RMSE = 0.351, σ_NMAD = 0.143, outlier fraction (|Δz|/(1+z) > 0.15) = 0.35, predicted-vs-true slope = 0.21. See [descriptive_metrics.csv](../results/q1/descriptive_metrics.csv).

## 3. Transfer diagnostic

An XGBoost classifier on L5 features separates known-z from unknown-z BL Lacs with **AUC = 0.68 [0.65, 0.70]** (860 vs 519 sources). The most informative features are Gaia BP−RP, `nuFnu_syn`, Gaia G and `nu_syn`: the same features that carry the redshift skill. See [transfer_auc.json](../results/q1/transfer_auc.json) and [transfer_feature_gain.csv](../results/q1/transfer_feature_gain.csv).

## 4. Interpretation

1. **There is a small but real within-class signal.** Once trained on BL Lacs only, with band upper limits treated as missing, gamma-ray catalog features reduce the error by about 5% relative to the BL Lac mean. The negative within-BL Lac R² found in Phase 0 came from training on all classes and from using upper limits as measurements. Models trained on all classes remain below zero for BL Lacs up to L3.
2. **Most of the information is not in the gamma rays.** The synchrotron peak adds about 0.05 and Gaia photometry about 0.10, consistent with the host galaxy acting as an approximate standard candle. The best model (L5) explains about 20% of the BL Lac redshift variance.
3. **The skill is too weak for individual redshifts.** Even at L5, predictions are strongly compressed toward the mean (slope 0.21), and about a third of sources are outliers. The information is suitable for population-level statistics only.
4. **H2 does not show EBL absorption.** Fluxes above 10 GeV also trace the SED type: high-synchrotron-peaked BL Lacs are hard-spectrum and nearer in the spectroscopic sample. The marginal gain is therefore described as "information above 10 GeV", not as an EBL imprint. An exploratory check follows separately.
5. **Transfer to featureless BL Lacs is not established.** See point 5 below and Section 5.

## 5. Exploratory follow-up (not pre-registered)

*Decided after seeing the H2 result. Not used for the confirmatory decisions above.*

**Question.** Does the information in the bands above 10 GeV survive once the synchrotron peak is known? The same primary setup was used (BL Lac-only, z target), with the same folds, seeds and XGBoost candidate configurations as the main run. The main run's L4 and L5 predictions were reproduced to within 3 × 10⁻¹⁵. Command: `python scripts/run_q1_exploratory.py`. Output: [results/q1_exploratory/](../results/q1_exploratory/he_band_contrasts.csv).

| Model | Contrast | ΔSS | 95% CI | p (two-sided) |
|---|---|---|---|---|
| XGBoost | L4 − (L4 without >10 GeV bands) | −0.007 | [−0.022, 0.006] | 0.31 |
| XGBoost | L5 − (L5 without >10 GeV bands) | 0.002 | [−0.009, 0.012] | 0.69 |
| Ridge | L4 − (L4 without >10 GeV bands) | −0.001 | [−0.013, 0.012] | 0.92 |
| Ridge | L5 − (L5 without >10 GeV bands) | −0.009 | [−0.019, 0.001] | 0.12 |

**Reading.** Once the synchrotron peak is included, the >10 GeV bands add nothing (all estimates are within ±0.01 of zero). The marginal H2 gain is therefore consistent with SED-type information that the synchrotron peak also carries, rather than with an independent EBL imprint. At the signal-to-noise of 4FGL-DR3 band fluxes, no EBL-specific redshift information is detected.

## 6. Transfer, restated

Transfer to featureless BL Lacs is not established. The features that carry the skill are also those in which featureless BL Lacs differ from spectroscopic ones (AUC 0.68), consistent with the selection caveat stated in the protocol. Q2 tests transfer directly, without using spectroscopic labels.
