# Redshift Estimation for Fermi-LAT Blazars with Machine Learning

Many BL Lac objects have featureless optical spectra, so their redshifts cannot be measured spectroscopically. This project asks **how much redshift information is contained in Fermi-LAT gamma-ray catalog data**, and in particular whether a machine-learning model can estimate the redshift of an individual BL Lac.

> **Status: Phase 0 and Q1–Q4 complete**, plus a label-quality census. Q1–Q4 were pre-registered before they were run. The science results of the earlier version have been **withdrawn**; see [Withdrawn results](#withdrawn-results).

## Main findings

1. **Within the BL Lac class, the only robust redshift information is optical** ([Q1](docs/q1_results.md), [Q4](docs/q4_results.md)). On 399 BL Lacs with corroborated spectroscopic redshifts, the best model (gamma-ray + synchrotron peak + Gaia DR3) reaches a skill score of **0.19** [0.07, 0.28] relative to the BL Lac mean, the same as on all labels. Gaia photometry alone adds **0.18** [0.11, 0.24]. Gamma-ray features alone give **no** skill on clean labels (−0.005 [−0.028, 0.014]); the small gamma-ray skill seen on all labels (0.053) does not survive label cleaning. Predictions remain strongly compressed toward the mean (slope 0.21).
2. **No EBL signal is detected at catalog quality.** Bands above 10 GeV add nothing once the synchrotron peak is known (exploratory, Q1 §5).
3. **Featureless BL Lacs differ from spectroscopic ones** in exactly the features that carry the skill (classifier AUC 0.68 [0.65, 0.70]), so the skill measured on spectroscopic BL Lacs need not transfer.
4. **Gamma-ray horizon limits cannot currently validate ML redshifts** ([Q2 results](docs/q2_results.md)). They constrain z < 0.6 for only about 1% of featureless BL Lacs: 5 of 434 from highest-energy photons, 4 of 164 from photon-level fits. No predictor, ours or published (Narendra+22), violates them, but the test is underpowered by design.
5. **The redshift labels themselves are in doubt for previously featureless BL Lacs** ([Q3 results](docs/q3_results.md)). Of 110 BL Lacs that had only lower limits in Shaw+13 and now carry a 4LAC-DR3 redshift, 53% have a redshift *below* the Shaw limit (14 of 25 below a firm absorber limit). Either those limits are too high or the later redshifts are unreliable. A [NED census](docs/label_census.md) finds that only 62% of BL Lac labels agree with a NED spectroscopic value, and only 24% are corroborated by an independent original reference.
6. **Why the skill should not transfer to featureless BL Lacs** ([Q4 §4](docs/q4_results.md)). Secure BL Lac redshifts mostly come from host-galaxy features, so for those sources Gaia brightness partly measures a near-standard-candle host. In featureless BL Lacs the jet outshines the host, which removes exactly the information the model relies on.

## Phase 0 result in one table

Cross-validated $R^2$ (5 × repeated 5-fold, stratified by class; mean over repeats) on 1,749 4LAC-DR3 blazars with known redshift:

| Model | All sources | BL Lac only | FSRQ only | BCU only |
|---|---|---|---|---|
| Overall mean | 0.00 | −0.83 | −0.39 | 0.00 |
| **Class mean** (knows only bll/fsrq/bcu) | **0.31** | 0.00 | 0.00 | −0.03 |
| Linear fit on photon index | 0.26 | −0.30 | −0.03 | 0.16 |
| **XGBoost, original 23 gamma-ray features** | **0.28** | **−0.19** | −0.02 | 0.04 |

The model's overall skill comes from separating nearby BL Lacs from distant FSRQs, which the source class alone does better. **Trained this way, the model has no skill within BL Lacs:** its predictions are less accurate than assigning every BL Lac the mean BL Lac redshift. Q1 shows this comes from training on all classes and treating upper limits as measurements. Trained on BL Lacs only, a small skill appears. Full metrics: [results/phase0/cv_metrics.csv](results/phase0/cv_metrics.csv).

## Research plan

| Phase | Question | Status |
|---|---|---|
| 0 | Correct sample, reproducible pipeline, honest re-evaluation | Done |
| Q1 | How much redshift information exists *within* the BL Lac class, for gamma-ray, synchrotron-peak and optical features? | Done: [protocol](docs/q1_protocol.md), [results](docs/q1_results.md) |
| Q2 | Are machine-learning redshifts of featureless BL Lacs consistent with EBL-based redshift limits? | Done: [protocol](docs/q2_protocol.md), [results](docs/q2_results.md) |
| Q3 | Do ML redshifts of featureless BL Lacs violate spectroscopic *lower* limits (Shaw+13) more often than a matched control? | Done: [protocol](docs/q3_protocol.md), [results](docs/q3_results.md). **The validity gate failed**, so results are descriptive only |
| Census | Provenance and quality of 4LAC BL Lac redshift labels (NED) | Done: [write-up](docs/label_census.md) |
| Q4 | Does the Q1 skill survive on clean (corroborated) labels? | Done: [protocol](docs/q4_protocol.md), [results](docs/q4_results.md). Skill and Gaia gain survive; gamma-ray-only skill does not |

Reproduce Q1 and Q2 with `python scripts/run_q1.py --config config/q1.json` (about 40 min on 16 CPUs), then `python scripts/run_q2.py --config config/q2.json`. The Gaia cross-match (`scripts/gaia_xmatch.py`) and the Domínguez+24 table extraction (`scripts/extract_dominguez2024.py`) produce inputs that are already committed under `data/raw/`.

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

This work uses public Fermi-LAT catalogs (4LAC-DR3, 4FGL-DR3); see [data/README.md](data/README.md) for references. Also, I have used Claude Code as my coding and writing assistance.

## License

Code is released under the [MIT License](LICENSE). Fermi-LAT catalogs remain the property of the Fermi-LAT Collaboration and are subject to its terms of use.
