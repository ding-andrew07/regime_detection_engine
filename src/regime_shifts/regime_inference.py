"""Inference for the regime analyses, shared by alpha_by_regime / regime_age / left_tail.

These three modules reported point estimates with no uncertainty attached, or
tests that quietly assume independent observations. Both are a problem on this
data specifically:

* `alpha_by_regime.py` compared Sharpe ratios across regimes with **no test at
  all**, and some regimes hold as few as 45 months. A 1.12 against a 0.25 looks
  decisive until you attach an interval to it.
* `regime_age.py` and `left_tail_analysis.py` use Spearman, Kruskal-Wallis,
  Mann-Whitney and an IID bootstrap. Monthly strategy returns here are heavily
  autocorrelated — adjacent evaluation months share nearly all of their analog
  months under the expanding window — and regime labels come in runs by
  construction. IID resampling understates the standard errors on both counts.

This module wraps `src.research.evaluate` so all three get the same treatment:
the Politis-Romano stationary bootstrap with geometric blocks, resampling the
*paired* (return, label) series so the autocorrelation of the returns and the
run-structure of the labels both survive.

One convention is preserved deliberately: regime Sharpe is the regime's mean
return divided by the **full-sample** volatility, not the within-regime
volatility. That is how `alpha_by_regime.calculate_regime_metrics` defines it
(a deliberate earlier fix), and changing it here would make these intervals
incomparable to the exhibit they annotate.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# `evaluate` is a leaf utility (stdlib + numpy/pandas/scipy only), so importing
# it here does not couple the replication code to the research narrative.
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from ..research import evaluate as ev
except ImportError:  # running as a script rather than a package
    from research import evaluate as ev

PERIODS_PER_YEAR = 12
DEFAULT_BLOCK = 12.0
DEFAULT_BOOT = 5_000


def _regime_sharpe(returns: np.ndarray, mask: np.ndarray, full_vol: float) -> float:
    """Regime mean over full-sample vol, annualised — the exhibit's convention."""
    if full_vol <= 0 or mask.sum() == 0:
        return np.nan
    return float(returns[mask].mean() / full_vol * np.sqrt(PERIODS_PER_YEAR))


def regime_sharpe_ci(
    returns: pd.Series,
    labels: pd.Series,
    regime: str,
    n_boot: int = DEFAULT_BOOT,
    expected_block: float = DEFAULT_BLOCK,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Block-bootstrap confidence interval for one regime's Sharpe ratio."""
    df = pd.concat([returns.rename("r"), labels.rename("lab")],
                   axis=1, join="inner").dropna()
    if df.empty:
        return {"regime": regime, "n_months": 0, "sharpe": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "p_le_zero": np.nan}

    r = df["r"].to_numpy(dtype=float)
    lab = df["lab"].to_numpy()
    full_vol = r.std(ddof=1)
    observed = _regime_sharpe(r, lab == regime, full_vol)

    rng = np.random.default_rng(seed)
    n = len(r)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = ev.stationary_bootstrap_indices(n, expected_block, rng)
        rb, lb = r[idx], lab[idx]
        vol_b = rb.std(ddof=1)
        boot[b] = _regime_sharpe(rb, lb == regime, vol_b)
    boot = boot[np.isfinite(boot)]

    if boot.size == 0:
        return {"regime": regime, "n_months": int((lab == regime).sum()),
                "sharpe": observed, "ci_low": np.nan, "ci_high": np.nan,
                "p_le_zero": np.nan}

    return {
        "regime": regime,
        "n_months": int((lab == regime).sum()),
        "sharpe": observed,
        "ci_low": float(np.quantile(boot, alpha / 2)),
        "ci_high": float(np.quantile(boot, 1 - alpha / 2)),
        "p_le_zero": float((boot <= 0).mean()),
    }


def test_regime_difference(
    returns: pd.Series,
    labels: pd.Series,
    regime_a: str,
    regime_b: str,
    n_boot: int = DEFAULT_BOOT,
    expected_block: float = DEFAULT_BLOCK,
    seed: int = 42,
) -> Dict[str, float]:
    """Is regime_a's Sharpe different from regime_b's?

    Both legs are resampled on a *shared* index path, so the comparison keeps the
    correlation between the two subsets rather than treating them as independent
    samples.
    """
    df = pd.concat([returns.rename("r"), labels.rename("lab")],
                   axis=1, join="inner").dropna()
    if df.empty:
        return {"comparison": f"{regime_a} - {regime_b}", "diff": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "p_two_sided": np.nan,
                "n_a": 0, "n_b": 0}

    r = df["r"].to_numpy(dtype=float)
    lab = df["lab"].to_numpy()
    full_vol = r.std(ddof=1)
    observed = (_regime_sharpe(r, lab == regime_a, full_vol)
                - _regime_sharpe(r, lab == regime_b, full_vol))

    rng = np.random.default_rng(seed)
    n = len(r)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = ev.stationary_bootstrap_indices(n, expected_block, rng)
        rb, lb = r[idx], lab[idx]
        vol_b = rb.std(ddof=1)
        diffs[b] = (_regime_sharpe(rb, lb == regime_a, vol_b)
                    - _regime_sharpe(rb, lb == regime_b, vol_b))
    diffs = diffs[np.isfinite(diffs)]

    if diffs.size == 0:
        p = np.nan
        lo = hi = np.nan
    else:
        lo = float(np.quantile(diffs, 0.025))
        hi = float(np.quantile(diffs, 0.975))
        p = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))

    return {
        "comparison": f"{regime_a} - {regime_b}",
        "diff": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_two_sided": p,
        "n_a": int((lab == regime_a).sum()),
        "n_b": int((lab == regime_b).sum()),
    }


def regime_inference_table(
    backtest_returns: pd.DataFrame,
    labels: pd.Series,
    regimes: Sequence[str],
    n_boot: int = 2_000,
) -> pd.DataFrame:
    """Per-strategy, per-regime Sharpe with a bootstrap interval."""
    rows = []
    for strategy in backtest_returns.columns:
        for regime in regimes:
            res = regime_sharpe_ci(backtest_returns[strategy], labels, regime,
                                   n_boot=n_boot)
            rows.append({"strategy": strategy, **res})
    return pd.DataFrame(rows)


def compare_across_strategies(
    backtest_returns: pd.DataFrame,
    labels: pd.Series,
    regime_a: str,
    regime_b: str,
    n_boot: int = 2_000,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run one regime comparison for every strategy, Holm-corrected.

    The correction matters: with seven strategy columns, testing each against the
    same hypothesis and quoting the smallest p-value would be exactly the
    multiple-comparisons error this project spent a section warning about.
    """
    rows = [{"strategy": s,
             **test_regime_difference(backtest_returns[s], labels,
                                      regime_a, regime_b, n_boot=n_boot)}
            for s in backtest_returns.columns]
    table = pd.DataFrame(rows)

    holm = ev.holm_correct(dict(zip(table["strategy"], table["p_two_sided"])),
                           alpha=alpha)
    return table.merge(holm.rename(columns={"test": "strategy"}), on="strategy",
                       how="left")


def bucket_sharpe_ci(
    returns: pd.Series,
    buckets: pd.Series,
    n_boot: int = 2_000,
    expected_block: float = DEFAULT_BLOCK,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap interval per bucket — used by the regime-age analysis.

    Identical machinery to `regime_sharpe_ci`, just driven by an arbitrary
    categorical rather than a regime label.
    """
    df = pd.concat([returns.rename("r"), buckets.rename("bucket")],
                   axis=1, join="inner").dropna()
    if df.empty:
        return pd.DataFrame()

    order = [b for b in df["bucket"].astype(str).unique()]
    r = df["r"].to_numpy(dtype=float)
    lab = df["bucket"].astype(str).to_numpy()
    full_vol = r.std(ddof=1)

    rng = np.random.default_rng(seed)
    n = len(r)
    draws = {b: np.empty(n_boot, dtype=float) for b in order}
    for b in range(n_boot):
        idx = ev.stationary_bootstrap_indices(n, expected_block, rng)
        rb, lb = r[idx], lab[idx]
        vol_b = rb.std(ddof=1)
        for bucket in order:
            draws[bucket][b] = _regime_sharpe(rb, lb == bucket, vol_b)

    rows = []
    for bucket in order:
        d = draws[bucket][np.isfinite(draws[bucket])]
        rows.append({
            "bucket": bucket,
            "n_months": int((lab == bucket).sum()),
            "sharpe": _regime_sharpe(r, lab == bucket, full_vol),
            "ci_low": float(np.quantile(d, 0.025)) if d.size else np.nan,
            "ci_high": float(np.quantile(d, 0.975)) if d.size else np.nan,
        })
    return pd.DataFrame(rows)
