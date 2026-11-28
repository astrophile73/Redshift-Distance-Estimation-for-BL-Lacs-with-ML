# Redshift Estimation for Fermi-LAT Blazars with Machine Learning

Many BL Lac objects have featureless optical spectra, so their redshifts cannot be measured spectroscopically. This project asks **how much redshift information is contained in Fermi-LAT gamma-ray catalog data**, and in particular whether a machine-learning model can estimate the redshift of an individual BL Lac.

> **Status: Phase 0 complete (under review).** The sample has been rebuilt from 4LAC-DR3 and the original model re-evaluated with baselines and per-class metrics. The science results of the earlier version have been **withdrawn**; see [Withdrawn results](#withdrawn-results).

## Phase 0 result in one table

Cross-validated $R^2$ (5 × repeated 5-fold, stratified by class; mean over repeats) on 1,749 4LAC-DR3 blazars with known redshift:

| Model | All sources | BL Lac only | FSRQ only | BCU only |
|---|---|---|---|---|
| Overall mean | 0.00 | −0.83 | −0.39 | 0.00 |
| **Class mean** (knows only bll/fsrq/bcu) | **0.31** | 0.00 | 0.00 | −0.03 |
| Linear fit on photon index | 0.26 | −0.30 | −0.03 | 0.16 |
| **XGBoost, original 23 gamma-ray features** | **0.28** | **−0.19** | −0.02 | 0.04 |

The model's overall skill comes from separating nearby BL Lacs from distant FSRQs, which the source class alone does better. **Within BL Lacs the model has no skill:** its predictions are less accurate than assigning every BL Lac the mean BL Lac redshift. Full metrics: [results/phase0/cv_metrics.csv](results/phase0/cv_metrics.csv).

## Research plan

| Phase | Question | Status |
|---|---|---|
| 0 | Correct sample, reproducible pipeline, honest re-evaluation | Done, under review |
| Q1 | How much redshift information exists *within* each blazar class, for gamma-ray, synchrotron-peak and optical features? | Planned |
| Q2 | Are machine-learning redshifts of featureless BL Lacs consistent with EBL-based redshift limits? | Planned |

The intended output is one AAS Research Note plus a Zenodo deposit of code and derived tables.

## Reproducing Phase 0

```bash
git clone https://github.com/astrophile73/Redshift-Distance-Estimation-for-BL-Lacs-with-ML.git
cd Redshift-Distance-Estimation-for-BL-Lacs-with-ML
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Headless: every output from one command
python scripts/run_phase0.py --config config/phase0.json

# Or step through the notebooks (same functions, same outputs)
jupyter lab notebooks/
```

Every run writes [results/phase0/run_manifest.json](results/phase0/run_manifest.json) with the config, the SHA-256 of each input catalog, the software versions and the git commit. Seeds are fixed in the config, and the script and notebooks give identical results.

| Notebook | Content |
|---|---|
| [01_data_extraction.ipynb](notebooks/01_data_extraction.ipynb) | Catalogs, cross-match, sample definition, band detection quality |
| [02_redshift_estimation_and_analysis.ipynb](notebooks/02_redshift_estimation_and_analysis.ipynb) | Features, evaluation protocol, baselines, per-class results, withdrawn analyses |

## Repository layout

```
├── config/phase0.json        all settings: catalogs, sample, features, CV, model, outputs
├── src/blazarz/              analysis package (catalogs, features, evaluation, plots, provenance)
├── scripts/run_phase0.py     runs Phase 0 end to end
├── notebooks/                annotated walkthrough of the same steps
├── data/
│   ├── raw/                  Fermi-LAT catalogs (see data/README.md)
│   ├── interim/              sample table
│   └── processed/            engineered features (known z / unknown z)
├── models/xgb_phase0.json    final model trained on all known-z sources
├── results/phase0/           metrics, out-of-fold predictions, logs, manifest
├── figures/phase0/           figures
└── archive/withdrawn_v0/     earlier version, kept for reference only
```

## Withdrawn results

The earlier version (archived in [archive/withdrawn_v0/](archive/withdrawn_v0/)) reported five results. All are withdrawn:

| Earlier claim | Reason |
|---|---|
| Redshifts for 1,156 "featureless BL Lacs" | Wrong population. The target set was blazars missing from the (DR1) 4LAC table, many near the Galactic plane. The real sources without redshift were discarded. The model also has no BL Lac skill. |
| Blazar sequence confirmed | Circular: predicted $z$ is largely a function of photon index, so luminosity vs photon index reproduces the input. |
| $\langle V/V_\mathrm{max}\rangle = 0.272$, strong negative evolution | Set by the assumed flux limit (0.27 to 0.55 depending on the choice); no photon-index-dependent sensitivity. |
| Two new VHE targets | The top candidate (RGB J2056+496) has been a known VERITAS source since 2016; the selection relied on unreliable predicted $z$. |
| EBL/IGMF probe catalog | Built on the withdrawn redshifts. |

## Known limitations of Phase 0

- Band fluxes that are upper limits (about 79% of sources in the 100 GeV–1 TeV band) are used as measurements. This will be addressed in Q1.
- The spectroscopic training set is not representative of featureless sources, so cross-validation cannot measure performance on them. Q2 provides a test that does not rely on known redshifts.
- `results/phase0/target_predictions_unvalidated.csv` holds model predictions for the 1,593 sources without redshift. **They are not redshift estimates.** They exist only as an input to Q2.

## Data and acknowledgements

This work uses public Fermi-LAT catalogs (4LAC-DR3, 4FGL-DR3); see [data/README.md](data/README.md) for references.

## License

Code is released under the [MIT License](LICENSE). Fermi-LAT catalogs remain the property of the Fermi-LAT Collaboration and are subject to its terms of use.
