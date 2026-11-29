"""Label-quality census: NED redshift provenance for all BL Lacs in the sample (descriptive).

    python scripts/ned_label_census.py --features data/processed/q1_features.csv \
        --lac data/raw/table-4LAC-DR3-h.fits --out data/raw/ned_census

Queries NED's TAP service (NEDTAP.objdir) for every object within RADIUS of each 4LAC
counterpart position, in batches of OR'ed cone conditions (NED TAP does not accept
uploads). All returned rows are saved unmodified, together with the query text and
UTC times. Classification is done by ``src/blazarz/labels.py``.

NED redshift flag (zflag): first character = technique (S spectroscopic, P photometric,
others modeled/inferred/unknown), two characters = method, optional '?' = questionable.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

NED_TAP = "https://ned.ipac.caltech.edu/tap"
COLS = "prefname, prefphytype, ra, dec, z, zflag, zunc, z_bibcode, n_zdf, n_crosref"


def batch_query(svc, rows, radius_deg):
    cond = " OR ".join(
        f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {r.ra:.7f}, {r.dec:.7f}, {radius_deg:.7f}))=1"
        for r in rows.itertuples())
    q = f"SELECT {COLS} FROM NEDTAP.objdir WHERE {cond}"
    # Synchronous mode: pyvo cannot parse the timezone-offset timestamps in NED's async (UWS) responses.
    for attempt in range(3):
        try:
            return svc.run_sync(q).to_table().to_pandas(), q
        except Exception:
            if attempt == 2:
                raise


def main():
    import pyvo

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--lac", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius-arcsec", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ned_objdir_raw.csv").exists():
        raise SystemExit("raw NED results already exist; refusing to overwrite")

    f = pd.read_csv(a.features, usecols=["Source_Name", "CLASS"])
    d = fits.getdata(a.lac, 1)
    cp = pd.DataFrame({"Source_Name": np.char.strip(np.asarray(d["Source_Name"]).astype(str)),
                       "ra": np.asarray(d["RA_Counterpart"]).astype(float),
                       "dec": np.asarray(d["DEC_Counterpart"]).astype(float)})
    pos = cp[cp["Source_Name"].isin(f.loc[f["CLASS"] == "bll", "Source_Name"])].reset_index(drop=True)
    pos.to_csv(out / "input_positions.csv", index=False)

    svc = pyvo.dal.TAPService(NED_TAP)
    started = dt.datetime.now(dt.timezone.utc)
    parts, example_q = [], None
    for i in range(0, len(pos), a.batch):
        t, q = batch_query(svc, pos.iloc[i:i + a.batch], a.radius_arcsec / 3600.0)
        parts.append(t)
        example_q = example_q or q
        print(f"batch {i // a.batch + 1}/{-(-len(pos) // a.batch)}: {len(t)} rows", flush=True)
    raw = pd.concat(parts, ignore_index=True).drop_duplicates("prefname")
    for c in raw.columns:
        if raw[c].dtype == object:
            raw[c] = raw[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    raw.to_csv(out / "ned_objdir_raw.csv", index=False)
    info = {"service": NED_TAP, "table": "NEDTAP.objdir", "radius_arcsec": a.radius_arcsec,
            "n_positions": int(len(pos)), "n_rows": int(len(raw)), "batch_size": a.batch,
            "example_query": example_q[:2000] + (" ..." if len(example_q) > 2000 else ""),
            "query_started_utc": started.isoformat(timespec="seconds"),
            "query_finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "pyvo_version": pyvo.__version__}
    (out / "query_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "example_query"}, indent=2))


if __name__ == "__main__":
    main()
