"""Convert the raw FAA Wildlife Strike export (xlsx) to parquet once.

The xlsx holds ~1.4 GB of XML and takes minutes to read; parquet loads in seconds.
Only lossless cleanup happens here (whitespace, empty strings -> NA, types).
Feature selection and leakage removal belong to the modeling step.

Usage:  .venv/bin/python src/01_convert_to_parquet.py
"""
from pathlib import Path
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Public 2.xlsx"
OUT = ROOT / "data" / "strikes.parquet"

NUMERIC = [
    "INCIDENT_MONTH", "INCIDENT_YEAR", "LATITUDE", "LONGITUDE",
    "AC_MASS", "NUM_ENGS", "HEIGHT", "SPEED", "DISTANCE", "AOS",
    "COST_REPAIRS", "COST_OTHER", "COST_REPAIRS_INFL_ADJ", "COST_OTHER_INFL_ADJ",
    "INDICATED_DAMAGE", "NR_INJURIES", "NR_FATALITIES",
]


def main() -> None:
    t0 = time.time()
    df = pd.read_excel(RAW, engine="calamine", dtype=str)
    print(f"read {df.shape} in {time.time() - t0:.0f}s")

    # Strip padding (e.g. AC_CLASS "A  ") and turn empty strings into NA.
    for c in df.columns:
        df[c] = df[c].str.strip().replace("", pd.NA)

    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["INCIDENT_DATE"] = pd.to_datetime(df["INCIDENT_DATE"], errors="coerce")
    df["INDICATED_DAMAGE"] = df["INDICATED_DAMAGE"].astype("int8")

    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.0f} MB) "
          f"in {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
