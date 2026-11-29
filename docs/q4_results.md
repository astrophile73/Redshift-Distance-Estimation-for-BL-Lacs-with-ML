# Q4 Results: Within-BL Lac Redshift Skill on Clean Labels

**Protocol:** [q4_protocol.md](q4_protocol.md) v1.0 (pre-registered in commit `a396b95`; code in `61baff9`, run unchanged)
**Run:** 2026-11-29, 10 min. Command: `python scripts/run_q4.py --config config/q4.json`. Provenance: [results/q4/run_manifest.json](../results/q4/run_manifest.json)

## 1. Pre-registered decisions

Primary analysis: label tier B (n = 399 BL Lacs with corroborated spectroscopic redshifts), models trained and tested on tier B, XGBoost, z target. Holm correction over H11–H13.

| | Hypothesis | Estimate | 95% CI | p | Holm threshold | Outcome | Q1 value (all labels) |
|---|---|---|---|---|---|---|---|
| H11 | Real skill on clean labels: SS(L5) > 0 | **0.193** | [0.068, 0.281] | 0.005 | 0.025 | **Supported** | 0.201 (inside CI) |
| H12 | The Gaia gain survives: ΔSS(L5 − L4) > 0 | **0.178** | [0.106, 0.244] | 0.001 | 0.017 | **Supported** | 0.100 (*below* the CI) |
| H13 | The synchrotron-peak gain survives: ΔSS(L4 − L3) > 0 | 0.021 | [−0.044, 0.064] | 0.27 | 0.050 | **Not supported, inconclusive** (the CI includes the Q1 value, §5 rule) | 0.049 |

## 2. Skill by level (XGBoost, z target, BL Lacs; 95% CIs)

| Tier / design | L3 (all gamma-ray) | L4 (+ synchrotron peak) | L5 (+ Gaia) |
|---|---|---|---|
| Q1, all labels (n = 860) | 0.053 [0.026, 0.083] | 0.102 [0.064, 0.140] | 0.201 [0.155, 0.245] |
| **B, tier-trained (n = 399, primary)** | **−0.005 [−0.028, 0.014]** | 0.016 [−0.060, 0.066] | **0.193 [0.068, 0.281]** |
| B, all-trained / tier-tested | 0.013 [−0.036, 0.060] | 0.055 [−0.019, 0.120] | 0.224 [0.140, 0.313] |
| A, tier-trained (n = 210, strict) | −0.033 [−0.133, 0.049] | −0.000 [−0.098, 0.086] | 0.127 [0.009, 0.224] |
| C, tier-trained (n = 535) | 0.027 [−0.013, 0.066] | 0.093 [0.028, 0.149] | 0.224 [0.133, 0.302] |

Ridge regression agrees (tier B, tier-trained: L3 0.026, L4 0.082, L5 0.215 [0.115, 0.290]). Full tables: [skill_scores.csv](../results/q4/skill_scores.csv), [skill_contrasts.csv](../results/q4/skill_contrasts.csv). Figure: [q4_skill_clean_labels.png](../figures/q4/q4_skill_clean_labels.png).

## 3. Interpretation

1. **Within-BL Lac redshift information is real and robust to label quality** (H11). On corroborated labels the best model explains about 19% of the BL Lac redshift variance, the same as on all labels.
2. **It is carried almost entirely by Gaia optical photometry** (H12). The Gaia gain is not an artefact of photometric or compilation labels: it is *larger* on clean labels (0.18 against 0.10) and positive in every tier. This removes the circularity concern raised in Q3 and the census.
3. **The gamma-ray contribution disappears on clean labels** (descriptive; not a Q4 hypothesis). With gamma-ray features alone (L3), the tier-B skill is −0.005 [−0.028, 0.014], against 0.053 in Q1, so the Q1 H1 result does not survive label cleaning. Its CI excludes the Q1 value, so this is a genuine change rather than a loss of power. The most plausible reading is that gamma-ray features partly tracked label provenance (which kinds of BL Lac get compilation or photometric redshifts) rather than redshift itself.
4. **The synchrotron-peak gain is inconclusive on tier B** (H13). The CI includes both zero and the Q1 value. It is significant in tier C, so it is not settled either way.

## 4. What this means physically, and for featureless BL Lacs

Secure spectroscopic redshifts of BL Lacs mostly come from **host-galaxy absorption features**, which are measurable when the host is bright relative to the jet. For exactly these sources, the Gaia magnitude partly measures the host, which is roughly a standard candle, so it predicts z. Featureless BL Lacs are the opposite case: the jet outshines the host, so the Gaia magnitude mostly measures the jet. This matches Q1's transfer diagnostic, where Gaia features dominate the separation between known-z and featureless BL Lacs (AUC 0.68).

**Conclusion:** the only robust within-class redshift information in these catalogs is optical, and it relies on the host galaxy being visible, which is precisely what featureless BL Lacs lack. The skill should therefore not be expected to transfer, and Q2 and Q3 could not test it at current sensitivity or with current limits.
