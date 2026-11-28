# Data

## Raw catalogs (`raw/`)

All files were downloaded from the Fermi Science Support Center (FSSC) on 2026-11-28.

| File | Catalog | Used in Phase 0 | SHA-256 |
|---|---|---|---|
| `table-4LAC-DR3-h.fits` | 4LAC-DR3, high latitude (\|b\| > 10°), v28, 3,407 AGN | Yes: class, redshift, synchrotron peak, highest-energy photon | `01ea965408db20baa007894b5710466d66bca6fbc794653710d6840d16381306` |
| `table-4LAC-DR3-l.fits` | 4LAC-DR3, low latitude, v28, 407 AGN | No (associations near the Galactic plane are less reliable) | `0ba0a50d21f51ceef3adede9d43ab4f7a074aa3d34c5e7e656af1e1ea6931286` |
| `gll_psc_v31.fit` | 4FGL-DR3 source catalog (6,659 sources) | Yes: spectral parameters and band fluxes | `57b0923893630b8b4a739134927dabc35cc7d751d2ce56554c9c95e0d0cbf951` |
| `gll_psc_v35.fit` | 4FGL-DR4 source catalog (7,195 sources) | No; kept for possible later comparison | — |

Download locations:
- https://fermi.gsfc.nasa.gov/ssc/data/access/lat/4LACDR3/
- https://fermi.gsfc.nasa.gov/ssc/data/access/lat/12yr_catalog/

4LAC-DR3 was built on 4FGL-DR3, so the two catalogs cover the same 12 years of data. The 4LAC-DR1 table (`table_4LAC.fits`, 2020) used by the earlier version is in `../archive/withdrawn_v0/data/raw/`.

## Derived files

| File | Content | Produced by |
|---|---|---|
| `interim/sample_4lacdr3.csv` | 3,342 blazars (bll/fsrq/bcu) with 4LAC and 4FGL columns, band upper-limit flags and band significances | `catalogs.build_sample` |
| `processed/features_known_z.csv` | 1,749 sources with known redshift, plus engineered features | `features.engineer_features` |
| `processed/features_unknown_z.csv` | 1,593 sources without redshift, plus engineered features | `features.engineer_features` |

Both are written by `scripts/run_phase0.py` or by the notebooks.

## Sample definition

- 4LAC-DR3 high-latitude sources classified as `bll`, `fsrq` or `bcu` (identified and associated labels merged): **3,342**.
- Matched to 4FGL-DR3: 3,327 by name, 15 by position (identical coordinates, name variants), 0 unmatched.
- **Known redshift** (`Redshift > 0`): 1,749 (860 BL Lac, 755 FSRQ, 134 BCU).
- **Unknown redshift** (catalog value −∞): 1,593 (519 BL Lac, 1,074 BCU).

## References

- 4LAC-DR3: Ajello et al. 2022, ApJS 263, 24
- 4FGL-DR3: Abdollahi et al. 2022, ApJS 260, 53
- 4FGL-DR4: Ballet et al. 2023, arXiv:2307.12546

The catalogs are public data products of the Fermi-LAT Collaboration. Cite the original papers when reusing them.
