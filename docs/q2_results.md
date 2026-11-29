# Q2 Results: ML Redshifts of Featureless BL Lacs vs the Gamma-Ray Horizon

**Protocol:** [q2_protocol.md](q2_protocol.md) v1.0 and its deviations log (pre-registered in commit `2488534`; inputs and blind checks in `f79889f`)
**Run:** 2026-11-29, 4 min. Command: `python scripts/run_q2.py --config config/q2.json`. Provenance: [results/q2/run_manifest.json](../results/q2/run_manifest.json)

## 1. Pre-registered decisions

| | Statement | Estimate | 95% CI | p | Outcome |
|---|---|---|---|---|---|
| H5 | HEP limits are conservative (V_A ≤ 0.05) | V_A = 0.0054 (4 of 738) | — | — | **Passed** |
| H6 | ΔV = V_C − V_B,w > 0, primary predictor (L5 without HEP) | −0.0014 (V_C = 0.0007, V_B,w = 0.0021) | [−0.0044, 0.0012] | 0.85 | **Not supported. UNDERPOWERED: no consistency conclusion** |
| H7 | Narendra+22 `zCor`: V_C > V_B,w | −0.0021 (V_C = 0 of 246) | [−0.0048, −0.0002] | 1.00 | **Not supported. UNDERPOWERED** |

The power check (§6) was carried out blind, before any prediction was compared with any limit. Only 5 of 434 featureless BL Lacs with an HEP limit have z_max < 0.6, against a threshold of 50, so H6 and H7 were declared underpowered in advance. The secondary predictor (full L5) gives ΔV = −0.0013 [−0.0037, 0.0003]. Narendra's `zPred` column gives the same result as `zCor`.

## 2. Domínguez et al. (2024) limits (descriptive)

Share of featureless BL Lacs whose prediction exceeds the 84% C.L. upper limit:

| Predictor | TS_peak ≥ 4 | All |
|---|---|---|
| L5 without HEP (ours, primary) | 0 / 94 | 0.1% of 164 (one source, in 2 of 10 seeds) |
| L5 (ours) | 0 / 94 | 0 / 164 |
| Narendra+22 `zCor` | 0 / 59 | 0 / 100 |
| Narendra+22 `zPred` | 0 / 59 | 0 / 100 |

The median 84% C.L. limit for these sources is z ≈ 1.6 (1.9 for TS_peak ≥ 4). Only 4 of them (1 with TS_peak ≥ 4) have limits below 0.6. See [dominguez_violation_rates.csv](../results/q2/dominguez_violation_rates.csv).

## 3. Sensitivity analyses (primary predictor)

Varying τ_crit (2, 5), the EBL model (Domínguez+11, Finke+22, Gilmore+12) and the photon energy (×0.9) changes nothing qualitatively:

- V_A stays between 0.001 and 0.008.
- The power count stays between 0 and 10.
- ΔV stays between −0.005 and −0.001, with every CI including zero or lying below it.

See [sensitivity.csv](../results/q2/sensitivity.csv).

## 4. Interpretation

1. **The test cannot discriminate at current sensitivity.** The ML predictions for featureless BL Lacs cluster at z ≈ 0.2–0.8, while the gamma-ray horizon limits lie at z ≳ 1–3 for almost all of them ([figure](../figures/q2/q2_predictions_vs_limits.png)). Catalog highest-energy photons of a few tens of GeV allow any redshift up to z ≈ 3. Photon-level likelihood limits are tighter, but their median is still about 1.6.
2. **What can be said.** Neither our predictions nor the published Narendra+22 catalog contradict any available EBL limit. Because the limits constrain z < 0.6 for only about 1% of featureless BL Lacs, this consistency is not evidence that the predictions are correct. It is the expected outcome for any estimator whose predictions are compressed toward the BL Lac mean (Q1: slope 0.21).
3. **Consequence for the field.** At the sensitivity of the Fermi-LAT catalogs and of 14-year photon-level analyses, gamma-ray horizon constraints cannot validate or falsify ML redshift estimates for featureless BL Lacs. Combined with Q1 (a weak signal that comes mostly from non-gamma-ray data, and an imperfect transfer to featureless sources, AUC 0.68), this means there is currently no physical cross-check for these estimates.

## 5. Future work (not part of this analysis)

**B. Label-free test from below: spectroscopic redshift lower limits.** For many featureless BL Lacs, deep optical spectroscopy yields *lower* limits on z, from the non-detection of the host galaxy (which is close to a standard candle) or from intervening absorption systems; examples are Shaw et al. 2013, the Paiano et al. series, and the ZBLLAC database. Because Q1 shows ML predictions are compressed toward the mean, they should fail precisely here, by predicting redshifts *below* the lower limits of distant objects. This test would be complementary to Q2 and powered where Q2 is not. It requires compiling the literature limits and a new pre-registered protocol, so it is left for a follow-up study.

Two further routes could make the horizon test informative:
- CTAO detections of featureless BL Lacs at hundreds of GeV, which give z_max ≲ 0.5.
- Stacked analyses that combine many sources' photons at fixed predicted redshift.
