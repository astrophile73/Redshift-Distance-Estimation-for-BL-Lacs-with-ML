# Q1 Protocol: Redshift Information Within the BL Lac Class

**Status:** pre-registered. Committed before any Q1 analysis was run.
**Version:** 1.0 (2026-11-28)
**Depends on:** Phase 0 (commit `e3e8b0c`): 4LAC-DR3 + 4FGL-DR3 sample, 1,749 known-z blazars (860 BL Lacs).

Any change to this protocol after results are seen is recorded in the [Deviations log](#deviations-log) with its date and reason. Analyses outside this protocol are labelled *exploratory* and are not used for the conclusions.

---

## 1. Question

For BL Lacs with a spectroscopic redshift, does any combination of catalog features predict redshift better than assigning every BL Lac the mean BL Lac redshift?

## 2. Primary estimand

Skill score on BL Lacs, computed from out-of-fold predictions:

$$
\mathrm{SS} = 1 - \frac{\mathrm{MSE}_\mathrm{model}}{\mathrm{MSE}_\mathrm{baseline}}
$$

The baseline predicts, for each test fold, the mean BL Lac redshift **of the corresponding training fold**. SS > 0 means real skill; SS ≤ 0 means none. Contrasts between feature levels are differences ΔSS computed on the same folds (paired).

## 3. Hypotheses

| ID | Hypothesis | Decision rule |
|---|---|---|
| H1 | Gamma-ray features give no skill within BL Lacs | Supported if the 95% CI of SS(L3) includes 0 or lies below it |
| H2 | Bands above 10 GeV add no skill | Supported if the 95% CI of ΔSS(L3 − L3−HE) includes 0 |
| H3 | Synchrotron-peak features add skill | Supported if the 95% CI of ΔSS(L4 − L3) lies entirely above 0 |
| H4 | Gaia optical photometry adds skill | Supported if the 95% CI of ΔSS(L5 − L4) lies entirely above 0 |

The four tests use the Holm correction at family-wise α = 0.05 (i.e. ordered thresholds 0.0125, 0.0167, 0.025, 0.05 on bootstrap p-values), and the confidence intervals are adjusted to match.

**Interpretive caveat, stated in advance.** Skill measured on spectroscopic BL Lacs need not transfer to featureless ones. Whether a redshift can be measured depends on synchrotron peak and optical brightness, so part of any correlation with redshift may come from selection. Q2 tests transfer directly.

## 4. Data

- Sample: Phase 0 known-z BL Lacs (primary) and all known-z blazars (secondary), from `data/interim/sample_4lacdr3.csv`.
- **Leakage check (blocking, done before any modelling).** Check each candidate L4 column in Ajello et al. 2022 (4LAC-DR3). Exclude any quantity computed using the redshift (for example rest-frame peak frequencies or luminosities). `SED_class` is excluded as redundant with `nu_syn`. Outcomes are recorded in the deviations log.
- **`Highest_energy` check.** Confirm what value is stored for sources without a photon above 10 GeV, and encode that as missing if needed.
- **Gaia DR3 cross-match.**
  - Match 4LAC counterpart positions (`RA_Counterpart`, `DEC_Counterpart`) within 1″ via astroquery.
  - Keep `phot_g_mean_mag` and `bp_rp`.
  - False-match rate: repeat with positions shifted by 1′ and report the ratio.
  - Save the raw query result, the query text and the date to `data/raw/`.
  - Unmatched sources: missing value plus a flag.
- **Missing values** (for example `nu_syn`, missing for 17–39% of sources depending on class and redshift availability) are encoded as missing plus an indicator. Nothing is imputed using information from outside the training fold.

## 5. Feature ladder (cumulative)

| Level | Features added |
|---|---|
| L0 | none (mean baseline) |
| L1 | `PL_Index` |
| L2 | `LP_Index`, `LP_beta`, log `Energy_Flux100`, `Signif_Avg`, `Variability_Index` |
| L3 | log band fluxes 1–8 and adjacent hardness ratios. **Bands flagged as upper limits are set to missing** (plus a flag), and any ratio involving them is missing |
| L3−HE | L3 without bands 6–8 and their ratios (used for H2 only) |
| L4 | `nu_syn`, `nuFnu_syn`, `Highest_energy`, `HE_EPeak` (each only if it passes the leakage check) |
| L5 | Gaia DR3 `phot_g_mean_mag`, `bp_rp` |

No other features enter the confirmatory analysis.

## 6. Models

- **Ridge regression.** Features are standardised, missing values are filled with the training-fold median plus an indicator, and the regularisation strength is tuned in the inner CV.
- **XGBoost** (native missing-value handling). A random search of 20 configurations over `max_depth` 2–6, `eta` 0.01–0.2, `min_child_weight` 1–10, `subsample` 0.6–1, `colsample_bytree` 0.6–1 and `reg_lambda` 0.1–10, with early stopping on the inner validation fold (at most 2,000 rounds).

## 7. Training setups

- **Primary:** trained on BL Lacs only and evaluated on BL Lacs.
- **Secondary:** trained on all classes and evaluated overall and per class (for comparison with the literature). The L0 baseline is the training-fold class mean.

## 8. Validation

- **Outer loop:** 10 × repeated 5-fold CV, stratified by class and by redshift tercile within each class. Seeds 0–9.
- **Inner loop:** 3-fold CV on the outer training folds only, used for hyperparameter selection. Test folds are never used for tuning or preprocessing.
- **Target:** z (primary). A secondary run fits 1/(1+z) and transforms back before scoring.
- **Uncertainty:**
  - Paired bootstrap over sources: 1,000 resamples of out-of-fold predictions, averaged over the 10 repeats, giving 95% percentile CIs.
  - The spread across repeats is reported alongside but not used for decisions.
- **Also reported** for every model, level, setup and class: RMSE, σ_NMAD of Δz/(1+z), mean bias, outlier fraction (|Δz|/(1+z) > 0.15), and the slope of predicted against true z.

## 9. Transfer diagnostic (descriptive)

Adversarial validation: a classifier separating known-z from unknown-z BL Lacs using L5 features, with cross-validated AUC and a 95% bootstrap CI. AUC ≈ 0.5 supports transfer of CV skill; AUC well above 0.5 is reported as a limitation and motivates Q2.

## 10. Interpretation

| Outcome | Conclusion |
|---|---|
| H1 and H2 supported; H3 and H4 not | Catalog features give no individual BL Lac redshifts |
| H3 and/or H4 supported | Within-class skill comes from synchrotron/optical information, not gamma rays, subject to the selection caveat. Q2 tests transfer |
| H2 rejected | Evidence for an EBL imprint in catalog band fluxes, reported with care |

## 11. Deliverables and reproducibility

- `config/q1.json`, `scripts/run_q1.py`, outputs in `results/q1/`, and a run manifest (config, input checksums, software versions, git commit), following the Phase 0 conventions.
- A table of SS and ΔSS with 95% CIs, per level × setup × model × class.
- One figure: BL Lac skill against ladder level, BL Lac-only and pooled models side by side (planned as panel (a) of the Research Note figure).
- Estimated compute: about 1–3 CPU-hours.

---

## Deviations log

| Date | Change | Reason | Seen results before change? |
|---|---|---|---|
| 2026-11-28 | **Leakage check (§4) outcome: all four L4 features pass.** | Ajello et al. 2022, Table A1 (verbatim): `nu_syn` is the "synchrotron-peak frequency in the observer frame" and `HE_EPeak` the "Energy in the observer frame of the high-energy SED peak". `nuFnu_syn` and `HE_nuFnuPeak` are observed fluxes. The table has no luminosity or rest-frame columns. The rest-frame quantities with assumed z = 0.38 (BL Lac) and 0.56 (BCU) appear only in the figures of their Sec. 5. `SED_class` is an exact observer-frame partition of `nu_syn` at 10^14 and 10^15 Hz (checked on the FITS table) and stays excluded as redundant. Not a deviation. | No |
| 2026-11-28 | **Missing-value placeholders identified and encoded as missing plus a flag** (implements §4) | In `table-4LAC-DR3-h.fits`: `Highest_energy` = −inf for 1,286 / 3,407 sources (no ULTRACLEAN_VETO photon above 10 GeV with P > 0.95); `nu_syn` = `nuFnu_syn` = 0 for 777 (no SED fit; matches the blank `SED_class`); `HE_EPeak` = NaN for 518 (spectrum not significantly curved). Phase 0 used none of these columns, so its results are unaffected. Not a deviation. | No |
| 2026-11-28 | **Gaia service:** queried the IRSA mirror (`gaia_dr3_source`, the same Gaia DR3 content) instead of the ESA archive or CDS. | The ESA Gaia archive returned "down for maintenance" and CDS was unreachable from this network. The query text, service and UTC time are in `data/raw/gaia_dr3_xmatch/query_info.json`. | No |
| 2026-11-28 | **Gaia match quality (§4 outcome):** 2,909 of 3,342 sources (87.0%) have a Gaia DR3 source within 1″; 93.7% of these lie within 0.2″. Shifted-position false-match rate 0.46% (about 16 chance matches expected). | Reported as required by §4. No redshift-related Gaia quantity was examined. | No |
| 2026-11-28 | **Clarification of §4 Gaia handling** (rules fixed before modelling): (a) sources whose 4LAC counterpart comes from RASS, NVSS or SUMSS (positions uncertain at 16–32″; 141 sources, of which 118 are unknown-z BCUs and 9 are known-z BL Lacs) get Gaia features set to missing plus a `gaia_position_unreliable` flag, whatever the 1″ result. WHSP2 and WISE counterparts, despite a nominal 16.2″ uncertainty, match at 97–98% and are kept. (b) Matches with `parallax_over_error` > 5 or total proper motion > 10 mas/yr (3 sources, likely foreground stars; first reported as 4 because one source meets both criteria) are treated as unmatched plus a flag. (c) Where there are several matches within 1″ (6 sources), the nearest is used. (d) Gaia DSC class probabilities are not used: they label known blazars as stars (PKS 2155−304 and Mrk 421 both get P(star) ≈ 1). | §4 did not anticipate counterpart positions with arcsecond-scale or worse uncertainty, or stellar contaminants. These rules are needed for a well-defined feature. | No |
| 2026-11-29 | **Implementation details left open by §§5–8, fixed before any Q1 model was run.** (1) *Primary model for H1–H4:* XGBoost (the flexible model). Ridge is reported as secondary and not used for decisions. (2) *Feature transforms:* log10 for fluxes, `nu_syn`, `nuFnu_syn`, `Highest_energy` and `HE_EPeak`, with explicit has-value flags. Hardness ratios are adjacent bands only, missing if either band is an upper limit. Upper-limit flags are features in L3. The Gaia star-like flag is stored but not used as a feature (3 sources; captured by `gaia_matched` = 0). (3) *Outer folds* are defined once per repeat on all known-z sources (stratified by class × within-class redshift tercile). The BL Lac-only setup uses the BL Lac subset of the same folds, so its test sets match the pooled setup's BL Lac test sets. (4) *XGBoost candidate configurations* are drawn once per (repeat, fold) and shared by all levels and setups, so comparisons between levels are paired. Early stopping: 50 rounds, on the inner validation fold. The final number of rounds is the mean best iteration over the inner folds. (5) *"Averaged over the 10 repeats"* means each source's squared error is averaged over repeats before bootstrapping over sources: SS = 1 − mean(e_model)/mean(e_baseline). This estimates single-model error rather than the error of an ensemble average, which would be optimistic. (6) *Holm tests:* H1 is one-sided, p = P_boot(SS ≤ 0), and H1 is supported unless this is rejected. H2 is two-sided, p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), and H2 is supported unless rejected. H3 and H4 are one-sided, p = P_boot(Δ ≤ 0), and each is supported if rejected. Bootstrap p-values use (k+1)/(B+1). Both 95% and Bonferroni 98.75% CIs are reported. (7) *1/(1+z) secondary target:* the model is fitted on 1/(1+z), predictions are transformed back to z, and the result is scored on z against the same z-scale baseline. (8) *Transfer diagnostic:* XGBoost classifier (max_depth 3, eta 0.05, 300 rounds, subsample 0.8), known-z vs unknown-z BL Lacs on the L5 features, 5 × repeated stratified 5-fold, AUC of repeat-averaged out-of-fold probabilities with a 1,000-resample bootstrap CI. | The protocol did not specify these points. Fixing them before any run removes analyst freedom. | No |
