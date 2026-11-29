# Q2 Protocol: Are ML Redshifts of Featureless BL Lacs Consistent With the Gamma-Ray Horizon?

**Status:** pre-registered. Committed before any Q2 data were acquired or analysed.
**Version:** 1.0 (2026-11-29)
**Depends on:** Phase 0 sample (`e3e8b0c`), Q1 pipeline and results (`7695f24`, `ecc4752`, `ab7b33c`).

Any change after this commit is recorded in the [Deviations log](#deviations-log) with its date and reason, and with whether results had been seen. Analyses outside this protocol are labelled *exploratory* and are not used for the conclusions.

---

## 1. Motivation and question

Q1 found a small within-BL Lac redshift signal (SS = 0.20 at L5) on spectroscopic BL Lacs. However, featureless BL Lacs differ from spectroscopic ones in the same features that carry the skill (transfer AUC = 0.68). Cross-validation cannot tell whether the skill transfers, because featureless sources have no redshifts.

The extragalactic background light (EBL) provides a test that needs no redshift labels. A photon of energy E detected from redshift z must have survived an optical depth τ(E, z), so the highest-energy photon from a source gives an approximate upper limit on its redshift.

**Question:** Do machine-learning redshift predictions for featureless BL Lacs exceed these physical upper limits more often than the predictions' known error would explain?

## 2. Redshift limits

### 2.1 Primary: highest-energy-photon (HEP) limit
- **Input:** 4LAC-DR3 `Highest_energy` (ULTRACLEAN_VETO photon above 10 GeV with association probability above 0.95). Sources without such a photon have no limit and are excluded; the counts excluded are reported per group.
- **Definition:** z_max is the redshift at which τ(E_HEP, z) = τ_crit, solved on a grid z ∈ [0.001, 3] with step 0.001. If τ(E_HEP, 3) < τ_crit, then z_max = +∞ (unconstrained; such a source can never be violated).
- **Primary settings:** τ_crit = 3, i.e. a survival probability of e⁻³ ≈ 5%. EBL model Saldaña-Lopez et al. (2021) via the `ebltable` package; if that model is not available there, Domínguez et al. (2011), with the substitution recorded in the log.
- **Sensitivity analyses** (reported, not used for decisions): τ_crit = 2 and 5; the alternative EBL models available in `ebltable` (Domínguez+11, Finke+22, Gilmore+12 where present); E_HEP × 0.9 to allow for LAT energy dispersion.

### 2.2 Secondary: Domínguez et al. (2024) limits
- 84% C.L. redshift upper limits from photon-level LAT likelihood fits with EBL attenuation (MNRAS 527, 4763; arXiv:2307.10083).
- Extracted from Table 1 of the arXiv source. Main subset: TS_peak ≥ 4 (178 sources); all 303 as a robustness check.
- Sources are matched to our sample by 4FGL name, then by position within 1′ where names differ between 4FGL-DR2 and DR3.
- No known-z control is tabulated, so this comparison is descriptive (Section 5.3).

## 3. Groups (BL Lacs only; BCUs exploratory)

| Group | Sources | Redshift used | Purpose |
|---|---|---|---|
| A | Known-z BL Lacs with an HEP limit | true z | Checks how conservative the limit is |
| B | Same as A | cross-validated (out-of-fold) predictions | Violation rate expected from the estimator's in-distribution error |
| C | Unknown-z (featureless) BL Lacs with an HEP limit | predictions | The test population |

## 4. Predictors

| Role | Predictor | Group B source | Group C source |
|---|---|---|---|
| **Primary** | Q1 L5 features **without** `log_highest_energy` and `has_hep` ("L5-noHEP"), BL Lac-only, XGBoost | New CV run, same folds, seeds and candidate configurations as Q1, 10 repeats | 10 final models (seeds 0–9) trained on all known-z BL Lacs with the Q1 nested tuning procedure |
| Secondary | Q1 L5 (full), BL Lac-only, XGBoost | Q1 out-of-fold predictions | 10 final models as above |
| Secondary (H7) | Narendra et al. 2022 published predictions (305 BL Lacs) | — | Their machine-readable Table 3 |
| Secondary (H7) | Zhu et al. 2026 published predictions, **if obtainable** | — | Their CDS catalog |

**Why the primary predictor excludes the HEP features:** the limit is built from the HEP. A model that uses the HEP as an input could respect the limit for that reason alone, which would weaken the test of whether the rest of its information transfers. Q1 found that information above 10 GeV is redundant once the synchrotron peak is known, so little skill is expected to be lost.

**Published catalogs:**
- Narendra+22 provide more than one prediction column. The column the paper designates as its final estimate is used. If two columns are presented on an equal footing, the bias-corrected one is primary and the other is reported as a sensitivity check. This choice is recorded in the log before any comparison with the limits.
- Zhu+26 is attempted via VizieR. If it cannot be obtained, H7 runs on Narendra+22 alone and this is stated. Zhu+26 may be added later only through a logged amendment made before its predictions are compared with any limit. For Zhu+26 the ensemble median is the point prediction.

**Violation probability per source:** for our models it is the fraction of the 10 models (CV repeats for group B, seeds for group C) whose prediction exceeds z_max. For published point predictions it is 0 or 1.

## 5. Hypotheses and statistics

The violation rate V of a group is the mean of the per-source violation probabilities.

### 5.1 Calibration check (H5)
**H5:** V_A ≤ 0.05 at τ_crit = 3.

If H5 fails, the primary τ_crit becomes the smallest value in {3, 4, 5} for which V_A ≤ 0.05. If none satisfies it, the HEP limit is declared unreliable and the Domínguez limits (Section 5.3) carry the result. This check uses only true redshifts and limits, never predictions.

### 5.2 Primary test (H6)
**H6:** ΔV = V_C − V_B,w > 0 (one-sided, α = 0.05), for the primary predictor.

- **Reweighting:** V_B,w reweights group B to group C's distribution of limit tightness. Strata are the quintiles of z_max in group C, with +∞ in the top stratum, and V_B,w = Σ_k (share of C in stratum k) × V_B,k. This stops differences in limit tightness between the groups from driving the result.
- **Uncertainty:** bootstrap over sources, resampling groups B and C independently (2,000 resamples). One-sided p = (#{ΔV* ≤ 0} + 1)/(B + 1), and a 95% percentile CI.
- **Interpretation:** if H6 is supported, predictions for featureless BL Lacs violate the physical limit more often than their in-distribution error explains, which is direct evidence that the skill does not transfer. If it is not supported, the predictions are consistent with the gamma-ray horizon at the available sensitivity, which is a weaker statement that depends on the power check (Section 6).
- **Secondary predictor** (full L5): the same statistic is reported, with no separate decision.

### 5.3 Published catalogs (H7) and Domínguez limits
- **H7:** V_C(catalog) > V_B,w for each available published catalog, one-sided. Holm correction is applied across the catalogs obtained. The primary predictor's V_B,w is the reference: the rate an estimator with Q1-level in-distribution error would show.
- **Domínguez+24 limits (descriptive):** for every predictor, the fraction of overlapping featureless BL Lacs whose prediction exceeds the 84% C.L. limit, with a 95% bootstrap CI. If the limits are calibrated, a correct redshift exceeds them at most about 16% of the time.

### 5.4 Descriptive
- The distribution of the excess z_pred − z_max among violations.
- Violation rates by z_max stratum and by SED class (LSP/ISP/HSP).
- Group A and B rates by stratum.

## 6. Power check (blind; run before any prediction is compared with any limit)

Count the group-C sources with z_max < 0.6, where Q1-quality predictions (mean BL Lac z ≈ 0.4, slope ≈ 0.2) could plausibly exceed the limit. If fewer than 50, H6 is declared **underpowered**: it is still reported, but no conclusion of consistency is drawn from a non-significant result, and Section 5.3 carries the result.

## 7. Reproducibility and deliverables
- `config/q2.json`, `scripts/run_q2.py`, `src/blazarz/q2*.py`, outputs in `results/q2/`, a run manifest, and fixed seeds, following the Phase 0 and Q1 conventions.
- Raw external inputs are saved under `data/raw/` with their source URL, retrieval date and checksum: the Domínguez+24 arXiv source, the Narendra+22 machine-readable table, and Zhu+26 if obtained.
- `ebltable` is pinned in `requirements.txt`; the EBL model name and the table file used are recorded in the manifest.
- **Figure:** z_pred against z_max for groups B and C, with the violation boundary (planned as panel (b) of the Research Note figure).
- **Tables:** H5–H7 decisions; violation rates by group, predictor, stratum and SED class; sensitivity analyses.

---

## Deviations log

| Date | Change | Reason | Seen results before change? |
|---|---|---|---|
| 2026-11-29 | **EBL model:** `saldana-lopez` is available in `ebltable` 0.6.4 (also `dominguez`, `finke2022`, `gilmore`). No substitution needed. | Implements §2.1. | No |
| 2026-11-29 | **Narendra+22 column choice (§4 rule applied):** their machine-readable Table 3 has `zPred` (SuperLearner O1) and `zCor` (bias-corrected), presented on an equal footing. `zCor` is primary and `zPred` is a sensitivity check. Input: `data/raw/narendra2022/apjsac545at3_mrt.txt` (305 rows). | Pre-specified rule. | No |
| 2026-11-29 | **Zhu+26 not obtainable.** The CDS archive host and VizieR catalog search are unreachable from this network, and the Zenodo record (10.5281/zenodo.22875440) holds only PNG plots. H7 runs on Narendra+22 alone, as §4 provides. | Data availability. | No |
| 2026-11-29 | **Domínguez+24 count correction.** Table 1 (parsed from the arXiv source, 303 rows: 157 bll, 145 bcu, 1 fsrq, which agrees with the paper) has **145** rows with 1 ≤ TS_peak < 4 and **158** with TS_peak ≥ 4. The paper's text says 125 and the protocol said 178. The rule (TS_peak ≥ 4) is unchanged; the table is authoritative. Confirmed verbatim (their §4.2): the 84% upper limit is "the redshift of the TS_peak plus upper uncertainties", so `z_ul84 = z_peak + err_hi`. | Discrepancy inside the source paper. | No |
| 2026-11-29 | **H5 outcome (calibration gate): passed.** With τ_crit = 3 and Saldaña-Lopez+21, 4 of 738 known-z BL Lacs with an HEP limit have z_true > z_max (V_A = 0.0054). For τ_crit = 2, 4 and 5: 0.0081, 0.0027 and 0.0014. τ_crit stays at 3. | §5.1. Uses true z only. | No |
| 2026-11-29 | **Power check outcome (§6): H6 declared UNDERPOWERED.** 434 of 519 unknown-z BL Lacs have an HEP above 10 GeV; 307 of these are unconstrained (z_max > 3) and only **5** have z_max < 0.6 (threshold 50). For reference, z_max at τ = 3 is > 3 for 50 GeV, 2.39 for 100 GeV, 0.69 for 300 GeV and 0.27 for 1 TeV photons. H6 will still be reported, but no consistency conclusion will be drawn from it. | §6 rule. Uses limits only. | No |
| 2026-11-29 | **Domínguez+24 coverage (descriptive, blind).** 235 of 303 rows match our sample by name; the rest are mostly low-latitude sources outside the 4LAC high-latitude sample (position matching per §2.2 is still to be applied). 164 unknown-z BL Lacs overlap (94 with TS_peak ≥ 4). Median z_ul84 is 1.61 (1.86 for TS ≥ 4); only 4 (1) are below 0.6. The secondary comparison is therefore also expected to be only weakly informative. | Context for §5.3. No predictions examined. | No |
