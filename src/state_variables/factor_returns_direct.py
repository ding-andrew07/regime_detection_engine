"""Download Fama-French factors directly, without pandas_datareader.

Why this exists
---------------
`factor_returns.py` fetches the factors through `pandas_datareader`, which no
longer works on a modern stack. Two independent breakages, both unfixable from
our side:

1. `pandas_datareader` imports `distutils`, removed from the standard library in
   Python 3.12. Installing `setuptools` restores a shim and clears this one.
2. Underneath that, `pandas_datareader` 0.10.0 (released 2021, effectively
   unmaintained) calls `pandas.util._decorators.deprecate_kwarg` with a
   signature pandas 3.x changed. There is no release that fixes it.

So the dependency itself is the problem. This module reads the same files from
Ken French's data library over plain HTTP, using only the standard library plus
pandas, and writes a byte-identical `cache/df_factors.pkl`.

The output contract is deliberately identical to `download_factor_data`:
columns MKT, SMB, HML, RMW, CMA, MOM; a month-end DatetimeIndex; returns in
decimal (the source publishes percent); truncated at
`state_variables.factor_returns.end_date`.
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

import pandas as pd
import yaml

FRENCH_BASE = ("https://mba.tuck.dartmouth.edu/pages/faculty/"
               "ken.french/ftp/")

FIVE_FACTOR_ZIP = "F-F_Research_Data_5_Factors_2x3_CSV.zip"
MOMENTUM_ZIP = "F-F_Momentum_Factor_CSV.zip"

# Ken French CSVs begin with a prose header, then a monthly block keyed by
# YYYYMM, then a blank line and an annual block keyed by YYYY. Matching exactly
# six digits keeps us in the monthly block and drops the annual rows, which
# would otherwise be silently misparsed as dates in the year 1964.
_MONTH_KEY = re.compile(r"^\s*(\d{6})\s*,")


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _fetch_zip_csv(filename: str, timeout: int = 60) -> str:
    """Download a zipped CSV from the data library and return its text."""
    url = FRENCH_BASE + filename
    print(f"  GET {url}")
    request = urllib.request.Request(
        url,
        # The library rejects requests without a conventional user agent.
        headers={"User-Agent": "Mozilla/5.0 (research replication script)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise RuntimeError(f"no CSV inside {filename}: {archive.namelist()}")
        with archive.open(names[0]) as fh:
            return fh.read().decode("utf-8-sig", errors="replace")


def _parse_monthly_block(text: str) -> pd.DataFrame:
    """Extract the monthly rows and their column names from a French CSV."""
    lines = text.splitlines()

    header = None
    rows: Dict[str, list] = {}
    index = []

    for i, line in enumerate(lines):
        if not _MONTH_KEY.match(line):
            continue
        if header is None:
            # The nearest preceding comma-led line is the column header.
            for back in range(i - 1, -1, -1):
                candidate = lines[back].strip()
                if candidate.startswith(","):
                    header = [c.strip() for c in candidate.split(",")[1:]]
                    break
            if header is None:
                raise RuntimeError("could not locate the column header row")
            rows = {name: [] for name in header}

        parts = [p.strip() for p in line.split(",")]
        index.append(parts[0])
        for name, value in zip(header, parts[1:]):
            rows[name].append(float(value))

    if not index:
        raise RuntimeError("no monthly rows found in the downloaded CSV")

    df = pd.DataFrame(rows, index=index)
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    return df


def _vintage(text: str) -> str:
    """The CRSP vintage line French stamps at the top of each file."""
    first = text.splitlines()[0].strip() if text else ""
    return first if "CRSP" in first else "unknown"


def download_factor_data_direct(save: bool = True, backup: bool = True) -> pd.DataFrame:
    """Fetch FF5 + Momentum and write cache/df_factors.pkl.

    `save=True` overwrites the cached factor data, which every result in
    `reports/research/` was computed from. French revises the library as CRSP is
    updated, so a fresh download will not reproduce older numbers exactly — the
    momentum factor in particular re-sorts portfolios monthly and shifts broadly
    between vintages. The previous pickle is copied aside first unless
    `backup=False`.
    """
    cfg = load_config()
    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    end_date = pd.to_datetime(cfg["state_variables"]["factor_returns"]["end_date"])

    print("Downloading Fama-French 5-Factor data...")
    ff5_text = _fetch_zip_csv(FIVE_FACTOR_ZIP)
    print("Downloading Fama-French Momentum factor...")
    mom_text = _fetch_zip_csv(MOMENTUM_ZIP)
    print(f"  vintage: {_vintage(ff5_text)}")

    ff5 = _parse_monthly_block(ff5_text)
    mom = _parse_monthly_block(mom_text)

    # French uses -99.99 for missing observations.
    ff5 = ff5.mask(ff5 <= -99.0)
    mom = mom.mask(mom <= -99.0)

    ff5 = ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]
    ff5.columns = ["MKT", "SMB", "HML", "RMW", "CMA"]
    mom = mom[[c for c in mom.columns if c.lower().startswith("mom")][:1]]
    mom.columns = ["MOM"]

    factors_df = (
        pd.concat([ff5, mom], axis=1)
          .sort_index()
          .loc[:end_date]
          .dropna()
          .astype("float64")
          .div(100)          # published in percent
    )

    if save:
        pickle_file = cache_dir / "df_factors.pkl"
        if backup and pickle_file.exists():
            import shutil
            backup_file = pickle_file.with_suffix(".pkl.bak")
            shutil.copy2(pickle_file, backup_file)
            print(f"Backed up the previous factor data to {backup_file}")
            print("NOTE: downstream results were computed from the previous "
                  "vintage and will shift slightly. Re-run the pipeline to "
                  "refresh them, or restore the .bak to reproduce the report.")
        factors_df.to_pickle(pickle_file)
        print(f"Saved factor data to {pickle_file}")

    print(f"  {factors_df.shape[0]} months, "
          f"{factors_df.index.min().date()} to {factors_df.index.max().date()}")
    return factors_df


def verify_against_cache(tolerance: float = 1e-12) -> bool:
    """Compare a fresh direct download against the existing cached pickle.

    A mismatch here is expected and is not necessarily a bug: French revises the
    library whenever CRSP is updated. What this check distinguishes is a
    *parsing* fault (index misalignment, wrong column, an off-by-one month —
    which shows up as large, structured disagreement) from ordinary *vintage
    drift* (small differences concentrated in the revision-sensitive factors).

    Returns True only on an exact match, but prints enough to tell the two
    apart when it returns False.
    """
    cfg = load_config()
    cached_path = Path(cfg["paths"]["cache_dir"]) / "df_factors.pkl"
    if not cached_path.exists():
        print(f"no existing cache at {cached_path} to compare against")
        return False

    cached = pd.read_pickle(cached_path)
    fresh = download_factor_data_direct(save=False)

    common_idx = cached.index.intersection(fresh.index)
    common_cols = [c for c in cached.columns if c in fresh.columns]
    print(f"\nComparing {len(common_idx)} overlapping months, "
          f"{len(common_cols)} columns")

    if len(common_idx) == 0:
        print("  no overlap - the parsers disagree on the index")
        return False

    diff = (cached.loc[common_idx, common_cols]
            - fresh.loc[common_idx, common_cols]).abs()
    worst = diff.max().max()
    n_diff = (diff > 1e-9).sum()

    print(f"  rows: cached {len(cached)}, fresh {len(fresh)}")
    print(f"  index aligned: {cached.index.equals(fresh.index)}")
    print(f"  max absolute difference: {worst:.2e}")
    print(f"\n  months differing per column (of {len(common_idx)}):")
    for col, count in n_diff.items():
        print(f"    {col:<5s} {count:>4d}")

    if worst <= tolerance:
        print("\n  MATCH - identical to the cached vintage")
        return True

    # An off-by-one month is the classic parsing fault; check for it explicitly
    # so vintage drift is never mistaken for one.
    shifted = (cached[common_cols].shift(1).loc[common_idx]
               - fresh.loc[common_idx, common_cols]).abs().max().max()
    print(f"\n  same data shifted by one month? max diff {shifted:.2e} "
          f"({'YES - parsing fault' if shifted < worst / 10 else 'no'})")
    print("  DIFFERS from the cached vintage. Small, factor-concentrated")
    print("  differences are ordinary revisions; MOM is the most sensitive")
    print("  because its portfolios re-sort on prior returns every month.")
    return False


if __name__ == "__main__":
    import sys

    if "--verify" in sys.argv:
        raise SystemExit(0 if verify_against_cache() else 1)

    df = download_factor_data_direct()
    print("\nPreview:")
    print(df.head())
    print(df.tail())
