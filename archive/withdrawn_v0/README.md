# Withdrawn version (v0)

This folder holds the first version of the project, as committed on 2026-10-01 (commit `c51956d`). **It is kept for reference only. Its results are withdrawn and should not be cited or reused.**

## Why it was withdrawn

1. **Wrong catalog version.** `data/raw/table_4LAC.fits` is 4LAC-DR1 (v21, 2020, 2,863 rows), not DR3/DR4 as documented. It was matched by name to 4FGL-DR4.
2. **Wrong target population.** The "target set" was the 1,156 blazars absent from that table (420 within 10° of the Galactic plane). The actual sources without redshift (1,272 4LAC entries with z = −∞) were dropped at the finite-redshift filter.
3. **No skill for BL Lacs.** The model's R² ≈ 0.3 is matched by a class-label-only baseline. Within BL Lacs, R² < 0.
4. **Circular or ill-posed downstream analyses.** The blazar sequence test reused photon index through the predicted z. V/Vmax depended on an arbitrary flux limit. The top "new" VHE target, RGB J2056+496, is a known VERITAS source.

See the main [README](../../README.md) and `notebooks/02_redshift_estimation_and_analysis.ipynb`, Section 6, for details.

## Contents

| Folder | Content |
|---|---|
| `notebooks/` | Original notebooks 01 and 02 (notebook 02 is in a legacy Windows-1252 encoding) |
| `data/raw/` | 4LAC-DR1 table |
| `data/interim/`, `data/processed/` | Original sample split and features |
| `models/` | Original XGBoost model |
| `results/`, `figures/` | Original catalogs and figures for the five withdrawn results |
