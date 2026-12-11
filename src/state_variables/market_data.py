"""Extend the local price files past their 2024-12 cut-off.

`data/spx_monthly.xlsx`, `data/spx_daily.xlsx` and `data/copper_monthly.xlsx`
all stop at 2024-12-31, because they were exported to match the paper's
1985-2024 sample. That is the right sample for the replication, but it freezes
the whole project at one point in time: nothing after 2024 can be tested, and
the "current" regime is whatever December 2024 looked like.

This module appends live data after the local file ends, leaving the historical
values untouched. The local file stays the source of truth for every date it
covers; yfinance only fills the tail.

Validated against the local files over their overlap before adoption:

    ^GSPC vs spx_monthly.xlsx    median relative difference 0.000000,
                                 7 of 1,165 months differ by more than 0.1%
    HG=F  vs copper_monthly.xlsx median level ratio 1.0000,
                                 monthly-return correlation 0.9931 (293 months)

The copper result is worth noting: the config calls that file "Copper spot",
but a level ratio of exactly 1.0000 against the front copper future says it is
already a futures series — which matches the paper's own data table.

Even so, the two sources are rescaled at the junction rather than assumed
identical. A level discontinuity at the seam would propagate into the 12-month
change for a full year afterwards, which is precisely the window the state
variable is built from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class SpliceInfo:
    """Provenance for one spliced series, recorded so the report can cite it."""
    label: str
    local_end: Optional[pd.Timestamp] = None
    extended_end: Optional[pd.Timestamp] = None
    n_appended: int = 0
    scale_factor: float = 1.0
    source: str = ""

    def describe(self) -> str:
        if self.n_appended == 0:
            return f"{self.label}: local only, ends {self.local_end.date()}"
        return (f"{self.label}: local to {self.local_end.date()}, "
                f"+{self.n_appended} obs from {self.source} to "
                f"{self.extended_end.date()} (scale {self.scale_factor:.4f})")


SPLICE_LOG: Dict[str, SpliceInfo] = {}


def _yf_close(ticker: str) -> pd.Series:
    """Daily close from yfinance, tz-naive."""
    import yfinance as yf

    hist = yf.Ticker(ticker).history(period="max", auto_adjust=False)
    if hist is None or hist.empty:
        return pd.Series(dtype=float)
    close = hist["Close"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna().sort_index()


def extend_series(
    local: pd.Series,
    ticker: str,
    label: str,
    monthly: bool,
    end_date: Optional[str] = None,
    overlap_months: int = 12,
) -> pd.Series:
    """Append live observations after `local` ends, rescaled at the junction.

    `overlap_months` sets how much of the shared history is used to estimate the
    level ratio. A median over the trailing overlap is used rather than a single
    point so one bad print cannot shift the whole extension.
    """
    info = SpliceInfo(label=label, source=ticker)
    local = local.dropna().sort_index()
    info.local_end = local.index.max()

    live = _yf_close(ticker)
    if live.empty:
        print(f"  WARNING: {ticker} returned no data; {label} not extended")
        SPLICE_LOG[label] = info
        return local

    if monthly:
        live = live.resample("ME").last().dropna()

    # Rescale on the overlap so the seam is continuous in levels.
    common = local.index.intersection(live.index)
    if len(common) >= 3:
        tail = common[-min(overlap_months, len(common)):]
        ratio = float((local.loc[tail] / live.loc[tail]).median())
        if not np.isfinite(ratio) or ratio <= 0:
            ratio = 1.0
    else:
        ratio = 1.0
    info.scale_factor = ratio

    tail_live = live[live.index > info.local_end] * ratio
    if end_date is not None:
        tail_live = tail_live[tail_live.index <= pd.to_datetime(end_date)]

    if tail_live.empty:
        SPLICE_LOG[label] = info
        return local

    combined = pd.concat([local, tail_live]).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    combined.name = local.name

    info.n_appended = len(tail_live)
    info.extended_end = combined.index.max()
    SPLICE_LOG[label] = info
    print(f"  {info.describe()}")
    return combined


def load_spx_monthly(data_dir: Path, filename: str, extend: bool = True,
                     end_date: Optional[str] = None) -> pd.Series:
    df = pd.read_excel(data_dir / filename, index_col=0, parse_dates=True)
    series = df["SPX_monthly"].squeeze().resample("ME").last().dropna()
    if not extend:
        return series
    return extend_series(series, "^GSPC", "SPX monthly", monthly=True, end_date=end_date)


def load_spx_daily(data_dir: Path, filename: str, extend: bool = True,
                   end_date: Optional[str] = None) -> pd.Series:
    df = pd.read_excel(data_dir / filename, index_col=0, parse_dates=True)
    series = df["SPX_daily"].squeeze().dropna()
    if not extend:
        return series
    return extend_series(series, "^GSPC", "SPX daily", monthly=False, end_date=end_date)


def load_copper_monthly(data_dir: Path, filename: str, extend: bool = True,
                        end_date: Optional[str] = None) -> pd.Series:
    df = pd.read_excel(data_dir / filename, index_col=0, parse_dates=True)
    series = df["CU_monthly"].squeeze().resample("ME").last().dropna()
    if not extend:
        return series
    return extend_series(series, "HG=F", "Copper monthly", monthly=True, end_date=end_date)


def splice_report() -> pd.DataFrame:
    """Table of what was extended, for the report's provenance block."""
    return pd.DataFrame([
        {"series": i.label, "source": i.source,
         "local_end": i.local_end, "extended_end": i.extended_end,
         "n_appended": i.n_appended, "scale_factor": i.scale_factor}
        for i in SPLICE_LOG.values()
    ])


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    data_dir = Path("data")
    print("Splicing local price files with live data...\n")
    spx_m = load_spx_monthly(data_dir, "spx_monthly.xlsx")
    spx_d = load_spx_daily(data_dir, "spx_daily.xlsx")
    cu = load_copper_monthly(data_dir, "copper_monthly.xlsx")

    print("\nProvenance:")
    print(splice_report().to_string(index=False))
