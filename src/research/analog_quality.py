"""S2 — The applicability domain: does the analog forecast work when analogs are good?

S1 established that the analog forecast has no *unconditional* content: pooled
beta of realised on predicted factor returns is -0.008 (t = -0.38) across 2,874
factor-months, and the Q1 bucket's timing component is 0.004%/yr (t = 0.01).

That leaves one live possibility, and it is the interesting one. Nearest-
neighbour forecasting is not supposed to work everywhere — it works inside the
model's *applicability domain*, the region where genuinely close neighbours
exist. Averaged over all months, skill in the good months could be diluted to
nothing by noise in the months where the present has no real historical
precedent. If so, the method is not worthless, just applied indiscriminately.

We measure five quality axes per month, each from data <= T only:

  novelty     how far the nearest analogs actually are, as an expanding
              percentile of that quantity's own history. High = the present has
              no close precedent ("is this time different?").
  coherence   do the analogs agree? Share of analogs whose forward return has
              the same sign as the bucket mean, averaged over factors.
  precision   |t-stat| of the analog mean per factor: |mean| / (std/sqrt(n)).
  ambiguity   how arbitrary the Q1/Q2 boundary is: (d(Q2) - d(Q1)) / d(Q1).
              Small = the bucket cut is meaningless.
  turbulence  Kritzman-style Mahalanobis distance of the current state vector
              from its trailing mean, using an expanding covariance estimate.

The test is an interaction in the pooled panel regression:

    r_ft = a_f + b*pred_ft + c*(pred_ft x quality_t) + d*quality_t + e

c > 0 (for a quality measure oriented so higher = better) is the finding.

Two controls are mandatory, because both failure modes are easy to fall into:
  - novelty may simply proxy trailing volatility, in which case this is a
    volatility result wearing a regime costume. We re-run controlling for it.
  - a placebo on randomly permuted analog sets must show c vanishing. If a
    permuted analog set produces the same interaction, the measure is picking up
    something about the calendar, not about the analogs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl

_CACHE = Path("cache")


# -----------------------------------------------------------------------------#
# Inputs
# -----------------------------------------------------------------------------#
def load_factors_shifted() -> pd.DataFrame:
    """Factor frame with the same -1 shift the backtest uses (row s = s -> s+1)."""
    return pd.read_pickle(_CACHE / "df_factors.pkl").shift(-1)


def load_state() -> pd.DataFrame:
    return joblib.load(_CACHE / "df_winsorized.pkl")


# -----------------------------------------------------------------------------#
# Quality measures (all strictly backward-looking)
# -----------------------------------------------------------------------------#
def expanding_percentile(s: pd.Series, min_periods: int = 60) -> pd.Series:
    """Rank of each value within its own history, in [0, 1]."""
    out = s.expanding(min_periods=min_periods).apply(
        lambda w: (w[:-1] <= w[-1]).mean() if len(w) > 1 else np.nan, raw=True
    )
    return out


def compute_coherence_and_precision(panel: Dict, quintile: int = 1) -> pd.DataFrame:
    """Per-month analog agreement and estimate precision.

    Both are computed from the analogs' own forward returns, every one of which
    is at least 37 months old at evaluation time, so neither peeks.
    """
    factors = panel["factor_names"]
    df_factors = load_factors_shifted()
    rows = []
    for rec in panel["diagnostics"]:
        if rec["quintile"] != quintile:
            continue
        months = rec["analog_months"]
        if len(months) == 0:
            continue
        block = df_factors.loc[months, factors]
        mean = block.mean()
        std = block.std()
        n = block.notna().sum()

        # Coherence: share of analogs agreeing with the bucket-mean sign.
        agree = (np.sign(block) == np.sign(mean)).mean()
        # Precision: |t| of the analog mean.
        tstat = (mean.abs() / (std / np.sqrt(n.clip(lower=1)))).replace(
            [np.inf, -np.inf], np.nan
        )
        rows.append({
            "T": rec["T"],
            "coherence": float(agree.mean()),
            "precision": float(tstat.mean()),
        })
    return pd.DataFrame(rows).set_index("T").sort_index()


def compute_turbulence(state: pd.DataFrame, min_periods: int = 120) -> pd.Series:
    """Mahalanobis distance of each month's state vector from its trailing mean.

    Expanding mean and covariance, so month T uses only months < T.
    """
    X = state.dropna()
    vals = X.values
    out = pd.Series(index=X.index, dtype=float)
    for i in range(min_periods, len(X)):
        hist = vals[:i]
        mu = hist.mean(axis=0)
        cov = np.cov(hist, rowvar=False)
        try:
            inv = np.linalg.pinv(cov)
        except np.linalg.LinAlgError:
            continue
        d = vals[i] - mu
        out.iloc[i] = float(np.sqrt(max(d @ inv @ d, 0.0)))
    return out.dropna()


def build_quality_frame(panel: Dict, quintile: int = 1) -> pd.DataFrame:
    """All five quality axes on one index, oriented so HIGHER = BETTER analogs."""
    w = pnl.wide(panel, quintile=quintile)
    n_buckets = panel["params"]["n_buckets"]
    w2 = pnl.wide(panel, quintile=min(2, n_buckets))

    q = pd.DataFrame(index=w.index)
    q["dist_mean"] = w["dist_mean"]
    q["dist_min"] = w["dist_min"]

    # Novelty: high percentile = far analogs = NOVEL. Flip so high = good.
    q["novelty_pct"] = expanding_percentile(w["dist_mean"])
    q["proximity"] = 1.0 - q["novelty_pct"]

    cp = compute_coherence_and_precision(panel, quintile=quintile)
    q = q.join(cp)

    # Ambiguity: small Q1->Q2 gap = arbitrary cut. Flip so high = good.
    gap = (w2["dist_mean"] - w["dist_mean"]) / w["dist_mean"]
    q["separation"] = gap

    turb = compute_turbulence(load_state())
    q["turbulence"] = turb.reindex(q.index)
    q["calm"] = -q["turbulence"]

    return q


QUALITY_AXES = ["proximity", "coherence", "precision", "separation", "calm"]


# -----------------------------------------------------------------------------#
# The interaction test
# -----------------------------------------------------------------------------#
def _zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * np.nan


def interaction_test(
    panel: Dict,
    quality: pd.DataFrame,
    axis: str,
    quintile: int = 1,
    controls: Optional[List[str]] = None,
) -> Dict[str, float]:
    """r_ft = a_f + b*pred + c*(pred x quality) + d*quality [+ controls] + e.

    Standard errors clustered by month: the six factors in a month share one
    analog set, so their residuals are not independent.
    """
    import statsmodels.api as sm

    df = pnl.long(panel, quintile=quintile).dropna(subset=["pred", "real"]).copy()

    # Standardise within factor so b and c are comparable across factors.
    for f, grp in df.groupby("factor"):
        df.loc[grp.index, "pred"] = _zscore(grp["pred"])
        df.loc[grp.index, "real"] = _zscore(grp["real"])

    qs = _zscore(quality[axis]).rename("q")
    df = df.join(qs, on="T").dropna(subset=["pred", "real", "q"])
    if df.empty:
        return {"axis": axis, "c": np.nan, "c_t": np.nan, "c_p": np.nan, "n_obs": 0}

    X = pd.get_dummies(df["factor"], prefix="fe").astype(float)
    X["pred"] = df["pred"].values
    X["q"] = df["q"].values
    X["pred_x_q"] = (df["pred"] * df["q"]).values

    if controls:
        for c in controls:
            cs = _zscore(quality[c]).rename(f"ctl_{c}")
            joined = df.join(cs, on="T")
            X[f"ctl_{c}"] = joined[f"ctl_{c}"].values
            X[f"ctl_{c}_x_pred"] = (joined[f"ctl_{c}"] * df["pred"]).values
        X = X.dropna()
        df = df.loc[X.index]

    groups = pd.factorize(df["T"])[0]
    res = sm.OLS(df["real"].values, X.values, hasconst=True).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    cols = list(X.columns)
    ib, ic = cols.index("pred"), cols.index("pred_x_q")
    return {
        "axis": axis,
        "b": float(res.params[ib]),
        "b_t": float(res.tvalues[ib]),
        "c": float(res.params[ic]),
        "c_t": float(res.tvalues[ic]),
        "c_p": float(res.pvalues[ic]),
        "n_obs": int(res.nobs),
        "n_clusters": int(len(np.unique(groups))),
    }


def tercile_table(panel: Dict, quality: pd.DataFrame, axis: str,
                  quintile: int = 1) -> pd.DataFrame:
    """Forecast correlation within terciles of a quality axis.

    A cleaner read than the regression coefficient: if the applicability-domain
    story is right, the correlation between predicted and realised returns
    should climb monotonically from the worst tercile to the best.
    """
    df = pnl.long(panel, quintile=quintile).dropna(subset=["pred", "real"]).copy()
    for f, grp in df.groupby("factor"):
        df.loc[grp.index, "pred"] = _zscore(grp["pred"])
        df.loc[grp.index, "real"] = _zscore(grp["real"])

    q = quality[axis].dropna()
    labels = pd.qcut(q, 3, labels=["low", "mid", "high"])
    df = df.join(labels.rename("bucket"), on="T").dropna(subset=["bucket"])

    rows = []
    for b in ["low", "mid", "high"]:
        sub = df[df["bucket"] == b]
        if sub.empty:
            continue
        rows.append({
            "axis": axis,
            "tercile": b,
            "n_obs": len(sub),
            "n_months": sub["T"].nunique(),
            "corr_pred_real": float(sub["pred"].corr(sub["real"])),
            "mean_real_when_pred_pos": float(sub.loc[sub["pred"] > 0, "real"].mean()),
            "mean_real_when_pred_neg": float(sub.loc[sub["pred"] < 0, "real"].mean()),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["spread"] = out["mean_real_when_pred_pos"] - out["mean_real_when_pred_neg"]
    return out


def placebo_test(panel: Dict, quality: pd.DataFrame, axis: str,
                 n_perm: int = 200, seed: int = 42) -> Dict[str, float]:
    """Permute the quality series across months; the interaction must vanish.

    This is the guard against the measure picking up a calendar effect rather
    than anything about the analogs themselves.
    """
    rng = np.random.default_rng(seed)
    observed = interaction_test(panel, quality, axis)["c_t"]
    vals = quality[axis].dropna()
    null = []
    for _ in range(n_perm):
        shuffled = quality.copy()
        shuffled[axis] = pd.Series(
            rng.permutation(vals.values), index=vals.index
        ).reindex(quality.index)
        t = interaction_test(panel, shuffled, axis)["c_t"]
        if np.isfinite(t):
            null.append(t)
    null = np.asarray(null)
    return {
        "axis": axis,
        "observed_c_t": float(observed),
        "null_mean_c_t": float(null.mean()) if null.size else np.nan,
        "null_sd_c_t": float(null.std(ddof=1)) if null.size > 1 else np.nan,
        "p_two_sided": float((np.abs(null) >= abs(observed)).mean()) if null.size else np.nan,
        "n_perm": int(null.size),
    }


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200)

    p = pnl.load_panel()
    q = build_quality_frame(p, quintile=1)

    print("=" * 78)
    print("S2  APPLICABILITY DOMAIN")
    print("=" * 78)
    print("\nQuality measures (higher = better analogs):\n")
    print(q[QUALITY_AXES + ["dist_mean", "dist_min"]].describe().round(4).to_string())

    print("\nCross-correlation of quality axes (are they measuring the same thing?):\n")
    print(q[QUALITY_AXES].corr().round(3).to_string())

    print("\n" + "=" * 78)
    print("INTERACTION TEST   r = a_f + b*pred + c*(pred x quality) + d*quality")
    print("c > 0 means the analog forecast works better when analogs are better")
    print("=" * 78 + "\n")
    results = [interaction_test(p, q, axis) for axis in QUALITY_AXES]
    print(pd.DataFrame(results).round(4).to_string(index=False))

    print("\nHolm-Bonferroni across the five axes:\n")
    print(ev.holm_correct({r["axis"]: r["c_p"] for r in results}).round(4).to_string(index=False))

    print("\n" + "=" * 78)
    print("TERCILE VIEW  (corr between predicted and realised, by quality tercile)")
    print("=" * 78 + "\n")
    for axis in QUALITY_AXES:
        t = tercile_table(p, q, axis)
        if not t.empty:
            print(t.round(4).to_string(index=False))
            print()
