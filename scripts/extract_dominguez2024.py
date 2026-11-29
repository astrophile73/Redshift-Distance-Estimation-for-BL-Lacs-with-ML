"""Parse Table 1 of Domínguez et al. 2024 (MNRAS 527, 4763; arXiv:2307.10083) from the arXiv LaTeX source.

    python scripts/extract_dominguez2024.py --src data/raw/dominguez2024/source \
        --out data/raw/dominguez2024/table1_parsed.csv

Column (2) is the redshift at the peak of the TS profile, with 68% C.L. errors. The
paper quotes the upper limit at 84% C.L. as peak + upper error (e.g. Ton 116,
"zEBL < 0.632 at 84% C.L."), so ``z_ul84 = z_peak + err_hi``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROW = re.compile(
    r"^(?P<name>J\d{4}\.\d(?:\$-\$|\+|-)\d{4}[a-z]?)\s*&\s*"
    r"\$(?P<z>[\d.]+)_\{-(?P<lo>[\d.]+)\}\^\{\+(?P<hi>[\d.]+)\}\$\s*&\s*"
    r"(?P<ts>[\d.]+)\s*&\s*(?P<hep>[\d.]+|--)\s*&\s*(?P<type>\w+)\s*&\s*(?P<assoc>.*?)\s*&\s*"
    r"(?P<tev>[YN])\s*&\s*(?P<cta>[\d.]+)\s*\\\\")


def parse(src: Path) -> pd.DataFrame:
    rows, unparsed = [], []
    for f in sorted(src.glob("table1*.tex")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s.startswith("J"):
                continue
            m = ROW.match(s)
            if not m:
                unparsed.append(s)
                continue
            g = m.groupdict()
            rows.append({
                "Source_Name": "4FGL " + g["name"].replace("$-$", "-"),
                "z_peak": float(g["z"]), "err_lo": float(g["lo"]), "err_hi": float(g["hi"]),
                "z_ul84": float(g["z"]) + float(g["hi"]),
                "TS_peak": float(g["ts"]),
                "HEP_GeV": None if g["hep"] == "--" else float(g["hep"]),
                "type": g["type"], "association": g["assoc"], "TeV": g["tev"], "CTA_sigma": float(g["cta"]),
                "table_file": f.name,
            })
    if unparsed:
        raise ValueError(f"{len(unparsed)} rows did not parse, e.g. {unparsed[:2]}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = parse(Path(a.src))
    df.to_csv(a.out, index=False)
    print(f"parsed {len(df)} rows; types {df['type'].value_counts().to_dict()}; "
          f"TS>=4: {(df['TS_peak'] >= 4).sum()}; duplicates: {df['Source_Name'].duplicated().sum()}")
