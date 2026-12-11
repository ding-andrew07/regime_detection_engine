"""S1 — Does the regime-analog method actually *time*, or just tilt?

This is the decisive test of the whole approach.

Each bucket's realised return is the equal-weighted average of signal x factor
return. Its expectation splits exactly into two pieces:

    E[r] = (1/F) * sum_f  E[s_f] * E[r_f]   +   (1/F) * sum_f  Cov(s_f, r_f)
           \___________________________/        \_______________________/
                    static tilt                     conditional timing

The first term is what you would earn from the bucket's *average* exposure even
if the signal carried no information at all — it is just a long/short tilt on
factors that have non-zero unconditional premia. The second is the only part
that requires knowing *when* to be long, and it is the Grinblatt-Titman timing
measure.

This matters here because all six Fama-French factors have positive
unconditional premia, and the paper's +/-1 rule is long ~87% of the time. A
bucket that happens to be long more often will out-earn one that is long less
often with zero forecasting skill involved. If the Q1-Q5 spread is all tilt,
then "similar periods predict returns" does not follow from the spread being
positive.

Companion test: a pooled panel regression of realised on predicted factor
returns across all (month, factor) pairs, which has far more statistical power
than comparing Sharpe ratios of aggregated portfolios.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl


# -----------------------------------------------------------------------------#
# The decomposition
# -----------------------------------------------------------------------------#
def decompose_bucket(panel: Dict, quintile: int) -> Dict[str, object]:
    """Split one bucket's mean monthly return into tilt and timing."""
    w = pnl.wide(panel, quintile=quintile)
    factors = panel["factor_names"]
    F = len(factors)

    per_factor = []
    for f in factors:
        s = w[f"sig_{f}"].astype(float)
        r = w[f"real_{f}"].astype(float)
        ok = s.notna() & r.notna()
        s, r = s[ok], r[ok]
        # Population covariance so tilt + timing sums exactly to E[s*r].
        cov = float(((s - s.mean()) * (r - r.mean())).mean())
        per_factor.append({
            "factor": f,
            "mean_signal": float(s.mean()),
            "pct_long": float((s > 0).mean()),
            "mean_factor_return": float(r.mean()),
            "tilt": float(s.mean() * r.mean()) / F,
            "timing": cov / F,
            "total": float((s * r).mean()) / F,
        })

    df = pd.DataFrame(per_factor)
    return {
        "quintile": quintile,
        "per_factor": df,
        "tilt": float(df["tilt"].sum()),
        "timing": float(df["timing"].sum()),
        "total": float(df["total"].sum()),
    }


def timing_series(panel: Dict, quintile: int) -> pd.Series:
    """Monthly series whose mean equals the bucket's timing component.

    Demeaning uses full-sample means, so this is an in-sample decomposition —
    it answers "was there timing in this history", not "could you have traded
    it". The bootstrap below therefore tests the former.
    """
    w = pnl.wide(panel, quintile=quintile)
    factors = panel["factor_names"]
    F = len(factors)
    total = None
    for f in factors:
        s = w[f"sig_{f}"].astype(float)
        r = w[f"real_{f}"].astype(float)
        contrib = (s - s.mean()) * (r - r.mean()) / F
        total = contrib if total is None else total + contrib
    return total.dropna()


def decompose_all(panel: Dict) -> pd.DataFrame:
    """Tilt/timing table for every bucket plus the Q1-QN spread."""
    n_buckets = panel["params"]["n_buckets"]
    rows = []
    parts = {}
    for q in range(1, n_buckets + 1):
        d = decompose_bucket(panel, q)
        parts[q] = d
        rows.append({
            "bucket": f"Q{q}",
            "tilt_ann_pct": d["tilt"] * 12 * 100,
            "timing_ann_pct": d["timing"] * 12 * 100,
            "total_ann_pct": d["total"] * 12 * 100,
            "timing_share": d["timing"] / d["total"] if d["total"] else np.nan,
        })
    spread_tilt = parts[1]["tilt"] - parts[n_buckets]["tilt"]
    spread_timing = parts[1]["timing"] - parts[n_buckets]["timing"]
    spread_total = parts[1]["total"] - parts[n_buckets]["total"]
    rows.append({
        "bucket": f"Q1-Q{n_buckets}",
        "tilt_ann_pct": spread_tilt * 12 * 100,
        "timing_ann_pct": spread_timing * 12 * 100,
        "total_ann_pct": spread_total * 12 * 100,
        "timing_share": spread_timing / spread_total if spread_total else np.nan,
    })
    return pd.DataFrame(rows)


def test_timing_component(
    panel: Dict, quintile: int = 1, n_boot: int = 10_000, seed: int = 42
) -> Dict[str, float]:
    """Is this bucket's timing component significantly positive?"""
    ts = timing_series(panel, quintile)
    boot = ev.bootstrap_statistic(
        ts, lambda a: float(a.mean()), n_boot=n_boot, expected_block=12.0, seed=seed
    )
    return {
        "quintile": quintile,
        "timing_ann_pct": float(ts.mean() * 12 * 100),
        "nw_tstat": ev.newey_west_tstat(ts),
        "ci_low_ann_pct": float(np.quantile(boot, 0.025) * 12 * 100),
        "ci_high_ann_pct": float(np.quantile(boot, 0.975) * 12 * 100),
        "p_le_zero": float((boot <= 0).mean()),
    }


def test_spread_timing(panel: Dict, n_boot: int = 10_000, seed: int = 42) -> Dict[str, float]:
    """The headline test: is the Q1-QN *timing* component significantly positive?

    Resamples both legs on a shared index path, since they are computed from the
    same months and are strongly correlated.
    """
    n_buckets = panel["params"]["n_buckets"]
    t1 = timing_series(panel, 1)
    tn = timing_series(panel, n_buckets)
    joined = pd.concat([t1, tn], axis=1, join="inner").dropna()
    diff = (joined.iloc[:, 0] - joined.iloc[:, 1])

    boot = ev.bootstrap_statistic(
        diff, lambda a: float(a.mean()), n_boot=n_boot, expected_block=12.0, seed=seed
    )
    return {
        "comparison": f"Q1-Q{n_buckets} timing",
        "timing_ann_pct": float(diff.mean() * 12 * 100),
        "nw_tstat": ev.newey_west_tstat(diff),
        "ci_low_ann_pct": float(np.quantile(boot, 0.025) * 12 * 100),
        "ci_high_ann_pct": float(np.quantile(boot, 0.975) * 12 * 100),
        "p_le_zero": float((boot <= 0).mean()),
    }


# -----------------------------------------------------------------------------#
# Pooled panel regression
# -----------------------------------------------------------------------------#
def panel_regression(
    panel: Dict,
    quintile: int = 1,
    standardise: bool = True,
) -> Dict[str, object]:
    """Regress realised on predicted factor returns, clustering by month.

    r_{f,t} = a_f + b * pred_{f,t} + e_{f,t}

    b > 0 means the analog mean has forecasting content *as a magnitude*,
    independently of whether the sign rule manages to exploit it. Factor fixed
    effects strip out the unconditional premia, so b cannot be picked up from
    "factors go up on average". Standard errors are clustered by month because
    the six factors in a given month share the same analog set.
    """
    import statsmodels.api as sm

    df = pnl.long(panel, quintile=quintile).dropna(subset=["pred", "real"])
    if standardise:
        # Per-factor standardisation keeps b comparable across factors with very
        # different volatilities.
        df = df.copy()
        for f, grp in df.groupby("factor"):
            df.loc[grp.index, "pred"] = (grp["pred"] - grp["pred"].mean()) / grp["pred"].std()
            df.loc[grp.index, "real"] = (grp["real"] - grp["real"].mean()) / grp["real"].std()

    X = pd.get_dummies(df["factor"], prefix="fe", drop_first=False).astype(float)
    X["pred"] = df["pred"].values
    y = df["real"].values

    model = sm.OLS(y, X.values, hasconst=True)
    groups = pd.factorize(df["T"])[0]
    res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})

    idx = list(X.columns).index("pred")
    return {
        "quintile": quintile,
        "beta": float(res.params[idx]),
        "se": float(res.bse[idx]),
        "tstat": float(res.tvalues[idx]),
        "pvalue": float(res.pvalues[idx]),
        "n_obs": int(res.nobs),
        "n_clusters": int(len(np.unique(groups))),
        "r2": float(res.rsquared),
    }


def panel_regression_by_factor(panel: Dict, quintile: int = 1) -> pd.DataFrame:
    """Same regression run separately per factor — where does the content live?"""
    import statsmodels.api as sm

    df = pnl.long(panel, quintile=quintile).dropna(subset=["pred", "real"])
    rows = []
    for f, grp in df.groupby("factor"):
        X = sm.add_constant(grp["pred"].values)
        res = sm.OLS(grp["real"].values, X).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}
        )
        rows.append({
            "factor": f,
            "beta": float(res.params[1]),
            "tstat": float(res.tvalues[1]),
            "pvalue": float(res.pvalues[1]),
            "n_obs": int(res.nobs),
        })
    return pd.DataFrame(rows).sort_values("tstat", ascending=False)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200)

    p = pnl.load_panel()

    print("=" * 78)
    print("S1  TIMING vs TILT DECOMPOSITION")
    print("=" * 78)
    print("\nAnnualised contribution to each bucket's return (%):\n")
    print(decompose_all(p).round(3).to_string(index=False))

    print("\n" + "-" * 78)
    print("Is the Q1 timing component significantly positive?")
    print("-" * 78)
    for k, v in test_timing_component(p, 1).items():
        print(f"  {k:22s} {v:.4f}" if isinstance(v, float) else f"  {k:22s} {v}")

    print("\n" + "-" * 78)
    print("HEADLINE: is the Q1-Q5 SPREAD's timing component significantly positive?")
    print("-" * 78)
    for k, v in test_spread_timing(p).items():
        print(f"  {k:22s} {v:.4f}" if isinstance(v, float) else f"  {k:22s} {v}")

    print("\n" + "-" * 78)
    print("Per-factor decomposition for Q1 (most similar)")
    print("-" * 78)
    d1 = decompose_bucket(p, 1)["per_factor"].copy()
    d1[["tilt", "timing", "total"]] *= 12 * 100
    print(d1.round(4).to_string(index=False))

    print("\n" + "=" * 78)
    print("POOLED PANEL REGRESSION  r_ft = a_f + b*pred_ft + e")
    print("=" * 78)
    for q in (1, 5):
        r = panel_regression(p, quintile=q)
        print(f"\n  Q{q}: beta={r['beta']:+.4f}  se={r['se']:.4f}  t={r['tstat']:+.2f}  "
              f"p={r['pvalue']:.4f}  n={r['n_obs']}  clusters={r['n_clusters']}")

    print("\n  Per-factor (Q1):")
    print(panel_regression_by_factor(p, 1).round(4).to_string(index=False))
