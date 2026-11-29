# Q3 Results: ML Redshifts vs Spectroscopic Lower Limits

**Protocol:** [q3_protocol.md](q3_protocol.md) v1.0 (pre-registered in commit `a1db6f6`) and its deviations log
**Run:** 2026-11-29, 31 s. Command: `python scripts/run_q3.py --config config/q3.json`. Provenance: [results/q3/run_manifest.json](../results/q3/run_manifest.json)

## 1. Pre-registered outcome: the validity gate failed

| | Statement | Result | Outcome |
|---|---|---|---|
| **H8** | Shaw+13 limits respect the true redshifts in the control group K | Firm (absorber) limits: true z below the limit for **14 of 25 (56%)**, threshold 5%. Host-galaxy limits: **50 of 110 (45%)**, threshold 10% | **Both fail** |
| H9 | Featureless sources violate limits more often than the matched control | — | **Not tested** (gate failed, §6) |
| H10 | The ML model violates fewer limits than the constant BL Lac mean | — | **Not tested** (gate failed, §6) |

Matching: 339 of 372 Shaw rows matched to our sample within 5″, with a false-match rate of 0 at ±1′ shifts. Groups: K = 110 (control), C = 139 (featureless). Parsing and matching were verified by hand.

## 2. What the gate failure means

The control group consists of BL Lacs whose spectra were featureless in Shaw+13 (so only limits were given) and which now have a redshift in 4LAC-DR3. For about half of them, that redshift lies **below** the Shaw lower limit. This happens even for limits from intervening absorbers, which physically require z ≥ z_abs. For example, 4FGL J2236.5−1433 has z = 0.325 in 4LAC but an absorber at z = 0.608 in Shaw+13.

An exploratory check shows that where Shaw+13 itself measured a redshift, 4LAC-DR3 agrees in 81 of 88 cases. The conflicts concern redshifts obtained *later* for previously featureless sources; among the violators the median 4LAC z is 0.30. Two explanations fit, and this analysis cannot separate them:

1. **The Shaw+13 lower limits are often too high.** Later spectroscopy has noted that Shaw's limits are generally higher than those derived from better spectra.
2. **Many later redshifts of previously featureless BL Lacs are unreliable.** They may come from tentative features or host-galaxy imaging, and 4LAC-DR3 does not record the provenance or quality of a redshift.

Either way, the lower-limit test cannot be calibrated with these data.

## 3. Implication for Q1 (important)

If explanation 2 is even partly true, then some of the **training labels** in Q1 are unreliable for exactly the class of sources that matters: BL Lacs at the edge of spectroscopic detectability. Two consequences follow.
- Q1's within-BL Lac skill was measured against noisy labels, so it could be over- or underestimated.
- If some 4LAC BL Lac redshifts were derived from host-galaxy photometry (a standard-candle method), the Gaia contribution in Q1 (H4, ΔSS = 0.10) could partly reflect the model rediscovering that method rather than independent redshift information.

Neither can be checked without per-source redshift provenance. **A label-quality audit of 4LAC BL Lac redshifts** (spectroscopic with secure features, tentative, or imaging-based) is therefore a prerequisite for any stronger claim about within-class skill.

## 4. Descriptive statistics (not tests)

For orientation only, since the limits failed validation. Shown: the fraction of group-C sources predicted below L_best.

| Predictor | V_C | V_K (in-distribution) |
|---|---|---|
| L5 (Q1 best) | 0.52 | 0.44 |
| L3 (gamma-ray only) | 0.50 | 0.48 |
| L5 without HEP | 0.52 | 0.45 |
| Constant (BL Lac mean, z = 0.42) | 0.65 | 0.59 |
| *True z (control only)* | — | *0.53* |

The ML models fall below the limits less often than the constant prediction does (L5: −0.13 [−0.21, −0.05]). Because the true redshifts themselves "violate" the limits 53% of the time, this does not show that the predictions are more accurate. Full tables: [violation_statistics.csv](../results/q3/violation_statistics.csv) and [narendra_violation_rates.csv](../results/q3/narendra_violation_rates.csv). Figure: [q3_predictions_vs_lower_limits.png](../figures/q3/q3_predictions_vs_lower_limits.png).
