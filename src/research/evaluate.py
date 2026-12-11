"""The single statistics harness every experiment in this study reports through.

Why this exists: the naive way to compare two strategies here — eyeball the
Sharpe ratios — is badly misleading in this dataset. Two reasons.

1. **Serial dependence.** Adjacent evaluation months share nearly all of their
   analog months (the history grows by one month at a time), so signals are
   heavily autocorrelated. IID resampling would overstate significance. Every
   confidence interval here uses the Politis-Romano *stationary bootstrap* with
   geometric block lengths, and t-stats use Newey-West.

2. **Selection.** This program runs many hypotheses. The Sharpe of the winner is
   biased upward simply because it won. `deflated_sharpe_ratio` corrects for the
   number of trials, and `TrialCounter` keeps that number honest rather than
   letting us quietly forget the failures.

All Sharpe ratios are annualised (x sqrt(12)) unless a function says otherwise.
Deflated-Sharpe internals work in per-period units, as the original paper does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

PERIODS_PER_YEAR = 12
EULER_MASCHERONI = 0.5772156649015329


# -----------------------------------------------------------------------------#
# Trial accounting
# -----------------------------------------------------------------------------#
@dataclass
class TrialCounter:
    """Counts every strategy variant evaluated, for the deflated Sharpe.

    Reporting a deflated Sharpe against `n_trials=1` when you actually tried
    forty variants is the single easiest way to fool yourself, so the count is
    persisted next to the results rather than recalled from memory.
    """

    path: Optional[Path] = None
    trials: List[Dict[str, object]] = field(default_factory=list)

    def record(self, name: str, sharpe: float, family: str = "default") -> None:
        self.trials.append({"name": name, "sharpe": float(sharpe), "family": family})
        if self.path is not None:
            self.save()

    def count(self, family: Optional[str] = None) -> int:
        if family is None:
            return len(self.trials)
        return sum(1 for t in self.trials if t["family"] == family)

    def sharpes(self, family: Optional[str] = None) -> np.ndarray:
        vals = [t["sharpe"] for t in self.trials
                if family is None or t["family"] == family]
        return np.asarray(vals, dtype=float)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.trials, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TrialCounter":
        tc = cls(path=path)
        if path.exists():
            tc.trials = json.loads(path.read_text(encoding="utf-8"))
        return tc


# -----------------------------------------------------------------------------#
# Point statistics
# -----------------------------------------------------------------------------#
def _clean(returns: pd.Series) -> pd.Series:
    return pd.Series(returns).dropna().astype(float)


def annualised_sharpe(returns: pd.Series) -> float:
    r = _clean(returns)
    if len(r) < 2 or r.std(ddof=1) == 0:
        return np.nan
    return float(r.mean() / r.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))


def max_drawdown(returns: pd.Series) -> float:
    r = _clean(returns)
    if r.empty:
        return np.nan
    cum = (1 + r).cumprod()
    return float((cum / cum.expanding().max() - 1).min())


def newey_west_tstat(returns: pd.Series, lags: int = 3) -> float:
    """t-stat on the mean with a Newey-West HAC correction.

    Implemented directly rather than via statsmodels so the harness has no hard
    dependency for its most-used statistic.
    """
    r = _clean(returns).values
    n = len(r)
    if n < lags + 2:
        return np.nan
    demeaned = r - r.mean()
    gamma0 = float(demeaned @ demeaned / n)
    var = gamma0
    for lag in range(1, lags + 1):
        cov = float(demeaned[lag:] @ demeaned[:-lag] / n)
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * cov
    if var <= 0:
        return np.nan
    return float(r.mean() / np.sqrt(var / n))


def turnover(signals: pd.DataFrame) -> float:
    """Mean absolute position change per period, averaged across columns."""
    s = signals.dropna(how="all")
    if len(s) < 2:
        return np.nan
    return float(s.diff().abs().mean(axis=1).mean())


# -----------------------------------------------------------------------------#
# Stationary bootstrap (Politis & Romano 1994)
# -----------------------------------------------------------------------------#
def stationary_bootstrap_indices(
    n: int, expected_block: float, rng: np.random.Generator
) -> np.ndarray:
    """One resampled index path of length n with geometric block lengths.

    Blocks wrap around the end of the sample, which is what makes the resampled
    series stationary (hence the name) and preserves local autocorrelation.
    """
    if n == 0:
        return np.empty(0, dtype=int)
    p = 1.0 / max(expected_block, 1.0)
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    restart = rng.random(n) < p
    steps = rng.integers(0, n, size=n)
    for i in range(1, n):
        idx[i] = steps[i] if restart[i] else (idx[i - 1] + 1) % n
    return idx


def bootstrap_statistic(
    series: Sequence[float],
    statistic,
    n_boot: int = 10_000,
    expected_block: float = 12.0,
    seed: int = 42,
) -> np.ndarray:
    """Bootstrap distribution of `statistic` over a single series."""
    arr = np.asarray(pd.Series(series).dropna(), dtype=float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=float)
    n = len(arr)
    for b in range(n_boot):
        out[b] = statistic(arr[stationary_bootstrap_indices(n, expected_block, rng)])
    return out


def _sharpe_arr(a: np.ndarray) -> float:
    sd = a.std(ddof=1)
    return float(a.mean() / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else np.nan


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_boot: int = 10_000,
    expected_block: float = 12.0,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    dist = bootstrap_statistic(returns, _sharpe_arr, n_boot, expected_block, seed)
    dist = dist[np.isfinite(dist)]
    if dist.size == 0:
        return {"sharpe": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_gt_zero": np.nan}
    return {
        "sharpe": annualised_sharpe(returns),
        "ci_low": float(np.quantile(dist, alpha / 2)),
        "ci_high": float(np.quantile(dist, 1 - alpha / 2)),
        "p_gt_zero": float((dist <= 0).mean()),
    }


def bootstrap_sharpe_diff_ci(
    returns: pd.Series,
    baseline: pd.Series,
    n_boot: int = 10_000,
    expected_block: float = 12.0,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """CI on Sharpe(returns) - Sharpe(baseline), resampling both on the same path.

    Using a shared index path matters: the two series are usually strongly
    correlated, and resampling them independently would inflate the variance of
    the difference and hide real improvements.
    """
    joined = pd.concat([_clean(returns), _clean(baseline)], axis=1, join="inner").dropna()
    if joined.empty:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_le_zero": np.nan}
    a = joined.iloc[:, 0].values
    b = joined.iloc[:, 1].values
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, expected_block, rng)
        diffs[i] = _sharpe_arr(a[idx]) - _sharpe_arr(b[idx])
    diffs = diffs[np.isfinite(diffs)]
    return {
        "diff": _sharpe_arr(a) - _sharpe_arr(b),
        "ci_low": float(np.quantile(diffs, alpha / 2)),
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)),
        "p_le_zero": float((diffs <= 0).mean()),
    }


# -----------------------------------------------------------------------------#
# Deflated Sharpe ratio (Bailey & Lopez de Prado 2014)
# -----------------------------------------------------------------------------#
def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe across n_trials under a zero-skill null."""
    if n_trials < 2 or not np.isfinite(sharpe_variance) or sharpe_variance <= 0:
        return 0.0
    g = EULER_MASCHERONI
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sharpe_variance) * ((1 - g) * z1 + g * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    trial_sharpes: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Probability the observed Sharpe reflects skill rather than selection.

    Works in per-period (monthly) units internally, as the source paper does,
    and accounts for the non-normality of the return series through its skew and
    kurtosis. `trial_sharpes` should be the *annualised* Sharpes of every variant
    tried; their dispersion is what sets the selection hurdle.
    """
    r = _clean(returns)
    n = len(r)
    if n < 4 or r.std(ddof=1) == 0:
        return {"dsr": np.nan, "sr_periodic": np.nan, "sr_threshold": np.nan,
                "n_trials": n_trials}

    sr = float(r.mean() / r.std(ddof=1))          # per-period
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    if trial_sharpes is not None and len(np.atleast_1d(trial_sharpes)) > 1:
        var_ann = float(np.var(np.asarray(trial_sharpes, dtype=float), ddof=1))
        sr_var = var_ann / PERIODS_PER_YEAR       # annualised -> per-period
    else:
        sr_var = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) / max(n - 1, 1)

    sr0 = expected_max_sharpe(n_trials, sr_var)
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return {"dsr": np.nan, "sr_periodic": sr, "sr_threshold": sr0,
                "n_trials": n_trials}

    z = (sr - sr0) * np.sqrt(n - 1) / np.sqrt(denom)
    return {
        "dsr": float(stats.norm.cdf(z)),
        "sr_periodic": sr,
        "sr_threshold": sr0,
        "sr_threshold_annualised": sr0 * np.sqrt(PERIODS_PER_YEAR),
        "skew": skew,
        "kurtosis": kurt,
        "n_trials": n_trials,
    }


# -----------------------------------------------------------------------------#
# Headline summary
# -----------------------------------------------------------------------------#
def performance_summary(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    name: str = "strategy",
    n_boot: int = 2_000,
    seed: int = 42,
    with_bootstrap: bool = True,
) -> Dict[str, float]:
    """Everything we report about a single return stream."""
    r = _clean(returns)
    out: Dict[str, float] = {
        "name": name,
        "n_months": len(r),
        "ann_return": float(r.mean() * PERIODS_PER_YEAR),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)),
        "sharpe": annualised_sharpe(r),
        "max_drawdown": max_drawdown(r),
        "hit_rate": float((r > 0).mean()),
        "skew": float(stats.skew(r, bias=False)) if len(r) > 2 else np.nan,
        "kurtosis": float(stats.kurtosis(r, fisher=False, bias=False)) if len(r) > 3 else np.nan,
        "nw_tstat": newey_west_tstat(r),
    }
    if benchmark is not None:
        b = _clean(benchmark)
        joined = pd.concat([r, b], axis=1, join="inner").dropna()
        if not joined.empty:
            out["corr_to_benchmark"] = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    if with_bootstrap:
        out.update({f"boot_{k}": v for k, v in
                    bootstrap_sharpe_ci(r, n_boot=n_boot, seed=seed).items()
                    if k != "sharpe"})
    return out


def subperiod_table(returns: pd.Series, split: str = "2010-01-01") -> pd.DataFrame:
    """Sharpe by decade plus the design/hold-out split."""
    r = _clean(returns)
    rows = []
    for decade, grp in r.groupby(r.index.year // 10 * 10):
        rows.append({"period": f"{decade}s", "n_months": len(grp),
                     "ann_return": grp.mean() * PERIODS_PER_YEAR,
                     "sharpe": annualised_sharpe(grp)})
    cut = pd.Timestamp(split)
    for label, grp in [("design (pre-split)", r[r.index < cut]),
                       ("hold-out (post-split)", r[r.index >= cut])]:
        rows.append({"period": label, "n_months": len(grp),
                     "ann_return": grp.mean() * PERIODS_PER_YEAR if len(grp) else np.nan,
                     "sharpe": annualised_sharpe(grp)})
    return pd.DataFrame(rows)


def breakeven_cost_bps(returns: pd.Series, turnover_per_period: float) -> float:
    """Cost (bps per unit of turnover) that would drive mean return to zero."""
    r = _clean(returns)
    if turnover_per_period is None or turnover_per_period <= 0 or r.empty:
        return np.nan
    return float(r.mean() / turnover_per_period * 10_000)


def holm_correct(pvalues: Dict[str, float], alpha: float = 0.05) -> pd.DataFrame:
    """Holm-Bonferroni across a family of tests."""
    items = [(k, v) for k, v in pvalues.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    rows, prev = [], 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        rows.append({"test": k, "p_raw": p, "p_holm": adj, "reject": adj < alpha})
    return pd.DataFrame(rows)
