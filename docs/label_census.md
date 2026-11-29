# Label-Quality Census: Provenance of 4LAC-DR3 BL Lac Redshifts

**Status:** descriptive census, prompted by the Q3 gate failure ([q3_results.md](q3_results.md)). No models were fitted.
**Date:** 2026-11-29

**Reproduce:**
```
python scripts/ned_label_census.py --features data/processed/q1_features.csv --lac data/raw/table-4LAC-DR3-h.fits --out data/raw/ned_census
python scripts/label_census_report.py
```
**Outputs:** [results/label_census/](../results/label_census/)

## Method

4LAC-DR3 does not record where a redshift comes from. For each of the 1,379 BL Lacs in the sample, NED (`NEDTAP.objdir`) was queried within 2″ of the 4LAC counterpart position: 2,050 objects, with the raw output saved in `data/raw/ned_census/`. The nearest non-absorber object gives NED's preferred redshift, its flag and its reference (`z_bibcode`). NED flags consist of a technique letter (S = spectroscopic, P = photometric, M/U = modelled or unknown), a two-letter method code, and a trailing `?` for questionable values.

Each 4LAC redshift (860 known-z BL Lacs) is classified as follows; the first rule that applies wins:

| Category | Rule |
|---|---|
| absorber_conflict | A NED absorber lies beyond the 4LAC z |
| no_ned_z | NED has no redshift |
| disagree | NED's preferred z differs from the 4LAC z by more than 0.01 |
| nonspec | NED's flag is not spectroscopic |
| tentative | Spectroscopic but questionable, or based on a single line |
| secure | Spectroscopic, not questionable, and agreeing with 4LAC |

## Results (860 known-z BL Lacs)

| Category | n | % |
|---|---|---|
| secure (agrees with a NED spectroscopic value) | 535 | 62% |
| disagree (NED prefers a different z) | 225 | 26% |
| nonspec (photometric or unknown technique) | 43 | 5% |
| no NED redshift | 44 | 5% |
| tentative | 13 | 2% |
| absorber conflict | 0 | 0% |

**Where the "secure" agreement comes from:**
- **SDSS pipeline redshifts (189).** These are automated fits. For BL Lacs they are often spurious: of the 312 SDSS-pipeline references, 123 disagree with 4LAC, for example z = −0.002 (a star template) against 4LAC z = 0.30, or 1.24 against 0.19.
- **The 1CGH compilation (136)** (Arsioli et al. 2025, MNRAS 539, 1458). This is a secondary compilation that includes photometric values, so agreement with it is weak corroboration.
- **Other, mostly original literature references (210).**

**Featureless BL Lacs** (no z in 4LAC-DR3, n = 519): NED lists a redshift for 340 of them (179 flagged spectroscopic). Compilations do not even agree on *which* BL Lacs have redshifts.

**Link to Q3 (exploratory):** of the 110 control-group BL Lacs, only 28 are "secure", and 12 of those 28 still fall below their Shaw lower limit. Label noise therefore explains part of the Q3 gate failure, but not all of it. Shaw's host-galaxy limits are probably also too high for some sources.

## Implications

1. **The redshift labels are a mix of measurement qualities.** Corroborated spectroscopic labels, SDSS-pipeline values, compilation values and photometric values are all present, and none of this is flagged in 4LAC-DR3. At most 62% of the labels have any independent spectroscopic corroboration, and only 210 (24%) are corroborated by a reference other than the SDSS pipeline or a compilation.
2. **Q1 must be checked on cleaner labels.** Two questions need answers: does the within-BL Lac skill survive when training and testing use only corroborated labels, and does the Gaia gain survive once the photometric and compilation labels are removed?

**Proposed tiers for such a check:**
- **Tier A (strict):** NED spectroscopic, agreeing with 4LAC, reference neither the SDSS pipeline nor 1CGH. n = 210.
- **Tier B:** Tier A plus agreeing SDSS-pipeline values. n = 399.
- **Tier C:** all "secure". n = 535.

## Caveats

- NED's "preferred" redshift is NED's choice, not necessarily the most reliable value. Disagreement means the label is not corroborated, not that it is wrong.
- The 0.01 agreement tolerance is strict for low-precision literature values; at z = 0.3 this is about 3%.
- The census checks consistency between compilations. It does not re-examine the original spectra.
