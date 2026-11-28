"""Cross-match 4LAC-DR3 counterpart positions with Gaia DR3 (Q1 protocol, section 4).

    python scripts/gaia_xmatch.py --lac data/raw/table-4LAC-DR3-h.fits \
        --sample data/interim/sample_4lacdr3.csv --out data/raw/gaia_dr3_xmatch

What it does
------------
1. Takes the counterpart positions (RA_Counterpart, DEC_Counterpart) of every source
   in the Phase 0 sample.
2. Uploads them to the IRSA TAP service (NASA/IPAC), which hosts the full Gaia DR3
   source table, and returns ALL Gaia DR3 sources within the match radius (default
   1 arcsec). The ESA Gaia archive was down for maintenance on 2026-11-28 and CDS
   was unreachable from this network; the catalog content is the same.
   IRSA does not accept text columns in uploads or the ADQL DISTANCE() function,
   so only (pid, ra, dec) are uploaded and separations are computed locally later.
3. Repeats the query with positions shifted by +/- 1 arcmin in declination. Matches
   to shifted positions can only be chance coincidences, so their rate estimates the
   false-match rate.

Everything returned by the archive is saved unmodified, together with the exact ADQL
query, the service URL and the UTC time, so the cross-match can be audited and rerun.
Selecting the nearest match and building features is done later, in the Q1 pipeline.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

GAIA_TAP = "https://irsa.ipac.caltech.edu/TAP"
GAIA_TABLE = "gaia_dr3_source"

ADQL = """
SELECT u.pid, u.pra, u.pdec,
       g.source_id, g.ra, g.dec,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp,
       g.parallax, g.parallax_over_error, g.pmra, g.pmdec, g.ruwe,
       g.astrometric_excess_noise, g.astrometric_excess_noise_sig,
       g.classprob_dsc_combmod_quasar, g.classprob_dsc_combmod_galaxy, g.classprob_dsc_combmod_star
FROM {table} g, TAP_UPLOAD.positions u
WHERE CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.pra, u.pdec, {radius_deg}))=1
"""


def counterpart_positions(lac_path, sample_path) -> pd.DataFrame:
    d = fits.getdata(lac_path, 1)
    cp = pd.DataFrame({
        "source_name": np.char.strip(np.asarray(d["Source_Name"]).astype(str)),
        "ra": np.asarray(d["RA_Counterpart"]).astype(float),
        "dec": np.asarray(d["DEC_Counterpart"]).astype(float),
        "unc_counterpart_deg": np.asarray(d["Unc_Counterpart"]).astype(float),
    })
    names = pd.read_csv(sample_path, usecols=["Source_Name"])["Source_Name"]
    cp = cp[cp["source_name"].isin(set(names))].reset_index(drop=True)
    missing = set(names) - set(cp["source_name"])
    if missing:
        raise ValueError(f"{len(missing)} sample sources have no 4LAC counterpart row")
    if cp[["ra", "dec"]].isna().any().any():
        raise ValueError("some counterpart positions are missing")
    return cp


def run_query(positions: pd.DataFrame, radius_arcsec: float):
    import pyvo

    tab = Table({"pid": positions["pid"].to_numpy(np.int64),
                 "pra": positions["ra"].to_numpy(float),
                 "pdec": positions["dec"].to_numpy(float)})
    query = ADQL.format(table=GAIA_TABLE, radius_deg=f"{radius_arcsec / 3600.0:.9f}")
    svc = pyvo.dal.TAPService(GAIA_TAP)
    job = svc.submit_job(query, uploads={"positions": tab})
    job.run()
    job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=1800)
    job.raise_if_error()
    result = job.fetch_result().to_table().to_pandas()
    job.delete()
    return result, query


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lac", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True, help="output directory (created; must not already hold results)")
    ap.add_argument("--radius-arcsec", type=float, default=1.0)
    ap.add_argument("--shift-arcmin", type=float, default=1.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("gaia_*.csv")):
        raise SystemExit(f"{out} already contains results; refusing to overwrite raw data")

    cp = counterpart_positions(args.lac, args.sample)
    runs = []
    for shift in [0.0, +args.shift_arcmin, -args.shift_arcmin]:
        p = cp.copy()
        p["shift_arcmin"] = shift
        p["dec"] = p["dec"] + shift / 60.0
        runs.append(p)
    positions = pd.concat(runs, ignore_index=True)
    positions.insert(0, "pid", np.arange(len(positions), dtype=np.int64))
    positions.to_csv(out / "input_positions.csv", index=False)

    started = dt.datetime.now(dt.timezone.utc)
    result, query = run_query(positions, args.radius_arcsec)
    finished = dt.datetime.now(dt.timezone.utc)
    result.to_csv(out / "gaia_dr3_matches_raw.csv", index=False)

    import pyvo
    info = {
        "service": GAIA_TAP,
        "catalog": f"{GAIA_TABLE} at IRSA (Gaia DR3 gaia_source)",
        "query_adql": query.strip(),
        "match_radius_arcsec": args.radius_arcsec,
        "shifts_arcmin": [0.0, args.shift_arcmin, -args.shift_arcmin],
        "n_sources": int(len(cp)),
        "n_uploaded_positions": int(len(positions)),
        "n_rows_returned": int(len(result)),
        "query_started_utc": started.isoformat(timespec="seconds"),
        "query_finished_utc": finished.isoformat(timespec="seconds"),
        "pyvo_version": pyvo.__version__,
        "note": "ESA Gaia archive was down for maintenance and CDS unreachable at query time; IRSA mirror used.",
        "position_source": "4LAC-DR3 RA_Counterpart / DEC_Counterpart (" + Path(args.lac).name + ")",
    }
    (out / "query_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "query_adql"}, indent=2))


if __name__ == "__main__":
    main()
