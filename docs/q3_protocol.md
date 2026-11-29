# Q3 Protocol: ML Redshifts of Featureless BL Lacs vs Spectroscopic Lower Limits

**Status:** pre-registered. Committed before any lower limit was compared with any true or predicted redshift.
**Version:** 1.0 (2026-11-29)
**Depends on:** Phase 0 sample, Q1 (`ecc4752`), Q2 (`10c52dd`).

**Known before this commit (blind census, counts only):** 138 featureless BL Lacs in our sample have a Shaw et al. (2013) lower limit (45 firm, 138 host-galaxy). 72 have a best limit ≥ 0.5. 105 known-z BL Lacs had only limits in Shaw+13 and now have a 4LAC-DR3 redshift. No limit was compared with any redshift or prediction.

Any change after this commit is recorded in the [Deviations log](#deviations-log) with its date and reason, and with whether results had been seen. Analyses outside this protocol are labelled *exploratory*.

---

## 1. Question

Q1 found that ML predictions for BL Lacs are strongly compressed toward the mean (slope 0.21), and that featureless BL Lacs differ from spectroscopic ones in exactly the features that carry the skill (AUC 0.68). Q2 could not test transfer because the gamma-ray horizon limits are too loose.

Spectroscopic **lower** limits fall in the range of the predictions and come with a matched control. The question here is:

**Do ML redshift predictions for featureless BL Lacs fall below spectroscopic lower limits more often than the same model does for comparable sources whose redshifts are known?**

## 2. Data

- **Shaw et al. 2013, ApJ 764, 135, Table 3** (machine-readable `apj458112t3_mrt.txt`, 2FGL BL Lacs). Columns used:
  - `zmin`: **firm** lower limit from intervening absorbers
  - `z22.5`: **host-galaxy** lower limit, assuming host absolute magnitude R = −22.5
  - `z22.9`: as above, for R = −22.9 (sensitivity only)
  - `z`: Shaw's spectroscopic redshift; rows that have one are excluded
- Saved under `data/raw/shaw2013/` with URL, retrieval time and checksum.
- **Matching:** Shaw RA/Dec against 4LAC-DR3 counterpart positions (`RA_Counterpart`, `DEC_Counterpart`), nearest within **5″**. If two Shaw rows match one source, the nearer is kept. False-match rate: repeat with positions shifted by ±1′ in declination and report it.

## 3. Groups (BL Lacs, class `bll` in our sample)

| Group | Definition | Role |
|---|---|---|
| K (calibration/control) | Matched; no Shaw redshift; **known z in 4LAC-DR3**; at least one Shaw lower limit | Checks the limits (true z) and gives the in-distribution violation rate (CV predictions) |
| C (test) | Matched; no Shaw redshift; **no z in 4LAC-DR3** (featureless); at least one Shaw lower limit | Test population |

## 4. Lower limits

- L_firm = `zmin`; L_host = `z22.5`; **L_best = max of the available limits (primary)**.
- A **violation** is z_pred < L. A source's violation probability is the fraction of its draws below L: 10 CV repeats for K, 10 final-model seeds for C. For published or constant predictors it is 0 or 1.

## 5. Predictors

| Role | Predictor | K source | C source |
|---|---|---|---|
| **Primary** | Q1 L5, BL Lac-only, XGBoost | Q1 out-of-fold predictions (`results/q1`, level L5, bll_only, z) | Q2 final models, seeds 0–9 (`results/q2/predictions.csv.gz`, predictor L5, group C) |
| Secondary | Q1 L3 (gamma-ray only), BL Lac-only, XGBoost | Q1 out-of-fold predictions (L3) | 10 new final models, seeds 0–9, Q1 nested tuning procedure |
| Secondary | L5 without HEP features (the Q2 primary) | Q2 out-of-fold predictions | Q2 final models |
| **Comparator** | Constant: the BL Lac mean redshift | Q1 baseline (training-fold BL Lac mean) | Mean z of all 860 known-z BL Lacs |
| Descriptive | Narendra et al. 2022 `zCor` (and `zPred`) | — | Overlap with group C |

## 6. Hypotheses and decision rules

### H8: Are the limits valid? (gate; uses true z in group K only)
V_true(L) is the fraction of K sources with z_true < L.

- **Firm limits** are valid if V_true(L_firm) ≤ 0.05.
- **Host limits** are valid if V_true(L_host) ≤ 0.10. This allows for the scatter in host luminosity, and is fixed in advance.
- **Primary limit:**
  - both valid → L_best is primary
  - host fails, firm valid → L_firm only is primary
  - firm fails → Q3 is declared invalid and only descriptive results are reported
- **Power:** the primary test needs at least 50 group-C sources with L ≥ 0.5 (for L_firm-only, at least 30). Otherwise it is declared underpowered and no consistency conclusion is drawn.

### H9 (primary): Do featureless sources violate the limits more often than the matched control?
**ΔV = V_C − V_K,w > 0** (one-sided), for the primary predictor and the primary limit.

- **Reweighting:** V_K,w reweights K to C's distribution of L, using strata at the quintiles of L in C (`inverted_cdf`, unique edges), as in Q2.
- **Uncertainty:** independent bootstrap of K and C, 2,000 resamples, a 95% CI, and p = (#{ΔV* ≤ 0} + 1)/(B + 1).
- **Interpretation if supported:** at a given lower limit, the model predicts lower redshifts for featureless BL Lacs than for comparable known-z ones. Its skill does not transfer, and its predictions are biased low for featureless sources.

### H10: Does the ML model beat the constant prediction on featureless sources?
**V_C(primary ML) < V_C(constant BL Lac mean)** (one-sided), paired over group-C sources, with a 2,000-resample paired bootstrap.

**Interpretation if supported:** the model carries information that helps it respect lower limits for featureless sources. If not, it adds nothing usable over the constant here.

**Multiplicity:** Holm correction over {H9, H10} at family-wise α = 0.05. H8 is a gate and is not tested.

### Secondary and descriptive analyses (no decisions)
- H9 and H10 statistics for L_firm only and L_host only, and for the secondary predictors (L3, L5 without HEP).
- Violation rates in group K for every predictor (the in-distribution reference).
- The size of violations (L − z_pred) and rates by SED class.
- Narendra+22 violation rates on the overlap with group C.
- **Sensitivity:** host limits with `z22.9`; a 3″ match radius.

## 7. Reproducibility and deliverables
- `config/q3.json`, `scripts/run_q3.py`, `src/blazarz/q3.py`, outputs in `results/q3/`, a run manifest and fixed seeds.
- Figure: z_pred against L for groups K and C, with the violation boundary (candidate panel (b) of the Research Note figure).
- `docs/q3_results.md`: the decisions exactly as the rules above give them.

---

## Deviations log

| Date | Change | Reason | Seen results before change? |
|---|---|---|---|
| 2026-11-29 | **H8 outcome: gate FAILED for both limit types.** In group K (110 BL Lacs), 4LAC-DR3 true z < limit for 14 of 25 firm limits (V = 0.56) and 50 of 110 host limits (V = 0.45). Per §6, Q3 is declared invalid as a test; H9 and H10 are not tested, and all statistics are descriptive. Parsing and matching were checked by hand: separations are below 0.4″ and the values agree with the raw MRT rows. Matching: 339 of 372 Shaw rows matched within 5″, with a false-match rate of 0 at ±1′ shifts. Group counts: n_K = 110 and n_C = 139, against 105 and 138 in the 3″ census, because of the 5″ radius. | Pre-registered rule. | Yes (this is the gate outcome) |
| 2026-11-29 | **Exploratory diagnostic (not pre-registered).** Where Shaw+13 has a spectroscopic redshift, 4LAC-DR3 agrees within 0.01 for 81 of 88 sources. The conflicts concern redshifts obtained *after* Shaw for previously featureless sources; among violators, the median 4LAC z is 0.30. It cannot be determined here whether Shaw's limits are too high or the later redshifts are unreliable. | Diagnose the gate failure. | Yes |
