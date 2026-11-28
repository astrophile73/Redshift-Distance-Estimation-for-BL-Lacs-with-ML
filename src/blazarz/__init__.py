"""blazarz: redshift estimation and validation for Fermi-LAT blazars.

Modules
-------
catalogs    read the 4LAC-DR3 and 4FGL-DR3 FITS tables and build the analysis sample
features    feature engineering (log fluxes, hardness ratios)
evaluation  repeated cross-validation, baselines and per-class metrics
plots       figures shared by the notebooks and the command-line script
provenance  config loading, file hashes and the run manifest
"""

__version__ = "0.1.0"
