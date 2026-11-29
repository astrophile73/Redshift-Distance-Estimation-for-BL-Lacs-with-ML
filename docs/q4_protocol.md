# Q4 Protocol: Does the Q1 Skill Survive on Clean Redshift Labels?

**Status:** pre-registered. Committed before any Q4 model was run.
**Version:** 1.0 (2026-11-29)
**Depends on:** Q1 (`ecc4752`), Q3 (`ab55ce9`), label-quality census (`bb5ab4f`).

**Transparency note:** Q4 was designed *after* seeing the Q1 results and the label census. It is a confirmatory robustness test with decision rules fixed in advance, not a blind first analysis. The label tiers were defined in the census write-up before any model was trained on them.

Any change after this commit is recorded in the [Deviations log](#deviations-log).

---

## 1. Question

The census showed that 4LAC-DR3 BL Lac redshift labels mix corroborated spectroscopic values with SDSS-pipeline, compilation and photometric values, without flags. Two questions follow:

- Does the within-BL Lac skill found in Q1 remain when the models are trained and evaluated only on corroborated labels?
- Does the Gaia gain (Q1 H4) remain? If some labels come from host-galaxy photometry, part of that gain could be circular.

## 2. Label tiers (from `results/label_census/known_z_label_provenance.csv`)

| Tier | Definition | n |
|---|---|---|
| A (strict) | `label_cat == secure` and reference neither the SDSS pipeline nor 1CGH (`ref_kind == other`) | 210 |
| **B (primary)** | `label_cat == secure` and `ref_kind` ∈ {other, sdss_pipeline} | 399 |
| C | `label_cat == secure` (any reference) | 535 |

Tier B is primary because it balances label reliability against sample size; tier A gives wide intervals.

## 3. Designs

- **Primary: tier-trained.** BL Lac-only models trained and tested only on tier-B sources. Everything else follows the Q1 protocol and its log: 10 × repeated 5-fold outer CV stratified by redshift tercile (seeds 0–9), 3-fold inner CV with a random search over 20 XGBoost configurations and early stopping, and a ridge grid. The feature ladder L1–L5 is identical to Q1, and the L0 baseline is the training-fold mean.
- **Secondary: all-trained, tier-tested.** The Q1 out-of-fold predictions (trained on all 860 labels) are scored only on tier-B sources, with the Q1 baseline. This separates noise in the training labels from noise in the evaluation labels. No new models are needed.
- **Sensitivity:** both designs repeated for tiers A and C.

## 4. Hypotheses (primary: tier B, tier-trained, XGBoost, z target, BL Lacs)

| ID | Hypothesis | Test |
|---|---|---|
| H11 | Real skill survives on clean labels | SS(L5) > 0, one-sided |
| H12 | The Gaia gain survives | ΔSS(L5 − L4) > 0, one-sided |
| H13 | The synchrotron-peak gain survives | ΔSS(L4 − L3) > 0, one-sided |

- Skill score and bootstrap as in Q1: each source's squared error is averaged over repeats, then a paired bootstrap over sources (1,000 resamples), with p = (k+1)/(B+1).
- Holm correction over H11–H13 at α = 0.05.
- Ridge results and the 1/(1+z) target are not part of Q4.

## 5. Interpretation (fixed in advance)

| Outcome | Reading |
|---|---|
| H11, H12 and H13 supported | The Q1 conclusions hold on clean labels |
| H11 supported, H12 not | Skill exists, but the Gaia gain is not robust to label quality and may be partly circular. It must not be claimed |
| H11 not supported | The within-class skill in Q1 cannot be separated from label noise. The note must say so |

Effect sizes are compared with Q1 (SS(L5) = 0.20, ΔSS Gaia = 0.10, ΔSS synchrotron = 0.049) descriptively. A non-significant result on n = 399 is reported with its interval and is not treated as evidence of no effect if the interval is wide; "wide" means the 95% CI includes the Q1 point estimate.

## 6. Deliverables
`config/q4.json`, `scripts/run_q4.py`, outputs in `results/q4/`, a manifest, `docs/q4_results.md`, and a figure comparing skill by level for Q1 (all labels), tier-trained, and all-trained/tier-tested.

---

## Deviations log

| Date | Change | Reason | Seen results before change? |
|---|---|---|---|
| 2026-11-29 | **Run paused.** A first full run was started and then stopped on request before completion. No outputs were written or inspected. Q4 will be run later with the committed code (`scripts/run_q4.py`, `config/q4.json`). | Scheduling decision. | No |
| 2026-11-29 | **Implementation note:** the contrast SS(L5) − L0 was added to `src/blazarz/q1stats.py` (needed for H11). This is additive and leaves the Q1 outputs unchanged. | Implements §4. | No |
