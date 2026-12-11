"""Stress-testing the post-shift entry result before believing it.

The grid test found that the market earns roughly +6%/yr above its unconditional
mean in the twelve months after an EWMA-detected regime shift, and that three
cells survive Holm correction. Two things have to be ruled out before that counts
as a finding.

**1. The null was the wrong shape.** The grid bootstrap drew k random months from
block resamples of the return series. But the real strategy does not hold k
scattered months — it holds 34 *contiguous windows* placed at particular dates.
The correct null asks: if you placed 34 windows of the same length at arbitrary
points in this history, how often would you see a gap this large? That is tested
here by random window placement.

**2. It might simply be buy-the-dip.** The EWMA of similarity distances spikes
during crises, so "enter after a distance spike, hold a year" may be nothing more
than "buy after the market falls". If a naive drawdown or volatility trigger
produces the same edge, the regime machinery is decoration. Three naive triggers
are run head-to-head on identical window geometry.

A result that survives both is interesting. A result that fails the second is
still worth reporting — it would say the effect is real but has nothing to do
with regimes, which is a useful thing to know about a regime paper.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd

from .post_shift_entry import detector_shift_dates, load_instruments

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

OUT = Path("reports/research")
CACHE = Path("cache")


def window_gap(returns: np.ndarray, starts: Sequence[int], hold: int) -> float:
    """In-window mean minus out-of-window mean, in percentage points."""
    n = len(returns)
    covered = np.zeros(n, dtype=bool)
    for s in starts:
        if 0 <= s < n:
            covered[s:min(s + hold, n)] = True
    if covered.all() or not covered.any():
        return np.nan
    return float((returns[covered].mean() - returns[~covered].mean()) * 100)


def random_window_null(
    returns: np.ndarray,
    n_windows: int,
    hold: int,
    n_perm: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Null from placing the same number of windows of the same length at random."""
    rng = np.random.default_rng(seed)
    n = len(returns)
    out = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        starts = rng.integers(0, n - hold, size=n_windows)
        out[i] = window_gap(returns, starts, hold)
    return out[np.isfinite(out)]


# -----------------------------------------------------------------------------#
# Naive triggers: could anything simpler do the same job?
# -----------------------------------------------------------------------------#
def drawdown_trigger(mkt: pd.Series, threshold: float = -0.10,
                     window: int = 12) -> List[pd.Timestamp]:
    """Months where the trailing `window`-month market return crosses below `threshold`."""
    trailing = (1 + mkt).rolling(window).apply(np.prod, raw=True) - 1
    hit = (trailing < threshold) & ~(trailing.shift() < threshold)
    return list(trailing.index[hit.fillna(False)])


def big_down_month_trigger(mkt: pd.Series, threshold: float = -0.07) -> List[pd.Timestamp]:
    """Months following a single large market decline."""
    hit = (mkt < threshold) & ~(mkt.shift() < threshold)
    return list(mkt.index[hit.fillna(False)])


def vol_spike_trigger(mkt: pd.Series, window: int = 12,
                      quantile: float = 0.90) -> List[pd.Timestamp]:
    """Months where trailing realised volatility crosses an expanding high percentile."""
    vol = mkt.rolling(window).std()
    thresh = vol.expanding(60).quantile(quantile)
    hit = (vol > thresh) & ~(vol.shift() > thresh.shift())
    return list(vol.index[hit.fillna(False)])


def evaluate_trigger(
    name: str,
    mkt: pd.Series,
    dates: Sequence[pd.Timestamp],
    lag: int = 1,
    hold: int = 12,
    n_perm: int = 10_000,
) -> Dict[str, object]:
    idx = mkt.index
    arr = mkt.to_numpy(dtype=float)
    starts = [idx.searchsorted(d) + lag for d in dates]
    starts = [s for s in starts if 0 <= s < len(arr)]
    if len(starts) < 3:
        return {"trigger": name, "n_windows": len(starts)}

    observed = window_gap(arr, starts, hold)
    null = random_window_null(arr, len(starts), hold, n_perm=n_perm)
    p = float((null >= observed).mean()) if null.size else np.nan

    covered = np.zeros(len(arr), dtype=bool)
    for s in starts:
        covered[s:min(s + hold, len(arr))] = True

    return {
        "trigger": name,
        "n_windows": len(starts),
        "coverage_pct": float(covered.mean() * 100),
        "in_window_pct": float(arr[covered].mean() * 100),
        "out_window_pct": float(arr[~covered].mean() * 100),
        "gap_pp": observed,
        "gap_ann_pct": observed * 12,
        "null_median": float(np.median(null)) if null.size else np.nan,
        "null_p95": float(np.quantile(null, 0.95)) if null.size else np.nan,
        "p_random_windows": p,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inst = load_instruments()
    mkt = inst["MKT"].dropna()
    labels = joblib.load(CACHE / "detector_labels.pkl")

    print("=" * 108)
    print("STRESS TEST 1 — is the gap larger than randomly placed windows would give?")
    print("=" * 108)
    print("\nThe grid bootstrap drew scattered months. The strategy holds contiguous")
    print("windows, so the null must place windows, not months.\n")

    rows = []
    ewma_shifts = detector_shift_dates(labels["D1_ewma"], [1])
    for lag in (0, 1, 2):
        rows.append(evaluate_trigger(f"EWMA shift, {lag}m lag", mkt, ewma_shifts,
                                     lag=lag, hold=12))
    if "D2_jump_model" in labels:
        jump_shifts = detector_shift_dates(labels["D2_jump_model"], [1])
        rows.append(evaluate_trigger("jump-model shift, 1m lag", mkt, jump_shifts,
                                     lag=1, hold=12))
    tbl1 = pd.DataFrame(rows)
    print(tbl1.round(4).to_string(index=False))

    print("\n" + "=" * 108)
    print("STRESS TEST 2 — can anything simpler do the same job?")
    print("=" * 108)
    print("\nIdentical window geometry (1-month lag, 12-month hold); only the")
    print("trigger differs. If a drawdown rule matches the detector, the regime")
    print("machinery is not what is producing the edge.\n")

    naive = [
        ("EWMA regime shift", ewma_shifts),
        ("trailing 12m return < -10%", drawdown_trigger(mkt, -0.10, 12)),
        ("single month < -7%", big_down_month_trigger(mkt, -0.07)),
        ("trailing vol > 90th pct", vol_spike_trigger(mkt)),
    ]
    rows2 = [evaluate_trigger(name, mkt, dates, lag=1, hold=12) for name, dates in naive]
    tbl2 = pd.DataFrame(rows2)
    print(tbl2.round(4).to_string(index=False))

    print("\n" + "=" * 108)
    print("READING")
    print("=" * 108)
    best_naive = tbl2[tbl2["trigger"] != "EWMA regime shift"]["gap_pp"].max()
    ewma_gap = tbl2.loc[tbl2["trigger"] == "EWMA regime shift", "gap_pp"].iloc[0]
    ewma_p = tbl2.loc[tbl2["trigger"] == "EWMA regime shift", "p_random_windows"].iloc[0]
    print(f"  EWMA-shift gap        {ewma_gap:+.3f} pp/month  (p vs random windows = {ewma_p:.4f})")
    print(f"  best naive trigger    {best_naive:+.3f} pp/month")
    if ewma_gap > best_naive:
        print("\n  The regime detector beats every naive trigger on the same geometry.")
    else:
        print("\n  A naive trigger matches or beats the regime detector. The edge is")
        print("  post-drawdown mean reversion, not regime identification.")

    payload = {"random_window_test": tbl1.to_dict("records"),
               "trigger_comparison": tbl2.to_dict("records")}
    (OUT / "post_shift_stress.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {OUT / 'post_shift_stress.json'}")


if __name__ == "__main__":
    main()
