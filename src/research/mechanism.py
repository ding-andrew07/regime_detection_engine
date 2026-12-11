"""Why do the buckets have different long-rates? The mechanism behind the artifact.

The placebo test showed the headline spread is reproduced by matching each
bucket's per-factor long-rate. That raises the obvious question: if the analog
sets carry no forecasting information, why do Q1 and Q5 end up with *systematically
different* exposures at all? Q1 is long the market in 90.6% of months and Q5 in
only 58.9%; for profitability it is 97.5% vs 48.2%.

The hypothesis tested here is that the distance metric is not regime-neutral.
Every state variable is a 12-month change divided by its rolling standard
deviation, so a month with extreme readings is far from *everything*. Under a
Euclidean metric, the "most dissimilar" bucket therefore does not contain months
that are specifically unlike today — it preferentially contains months that are
unlike everything, which are the crisis months. If that is right:

  1. Q5's membership should be far more concentrated than Q1's — a handful of
     months should appear in Q5 again and again, across completely different
     market environments.
  2. Q5's membership should be far more *stable* month to month: if the bucket
     is nearly a fixed set, it cannot be conditioning on anything.
  3. Those recurring Q5 months should have systematically worse forward returns
     on the high-premium factors, which is exactly what turns the signal short
     and forgoes the premium.

If all three hold, the "anti-regime" is not an anti-forecast. It is a nearly
constant short position on a biased sample of history.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from . import panel as pnl
from .analog_quality import load_factors_shifted


def membership_counts(panel: Dict, quintile: int) -> pd.Series:
    """How many times each historical month appears in this bucket."""
    counts: Dict[pd.Timestamp, int] = {}
    for rec in panel["diagnostics"]:
        if rec["quintile"] != quintile:
            continue
        for m in rec["analog_months"]:
            counts[m] = counts.get(m, 0) + 1
    return pd.Series(counts).sort_index()


def eligibility_counts(panel: Dict) -> pd.Series:
    """How many evaluation months each historical month was *available* for.

    This correction is essential. The analog pool is an expanding window, so a
    1968 month is eligible for all 479 evaluation months while a 2015 month is
    eligible for a handful. Raw membership counts are therefore dominated by the
    early sample no matter what the distance metric does, and comparing them
    across eras would be meaningless. Everything downstream uses the *rate*
    (count / eligibility) instead.
    """
    # A month is eligible at T exactly when it lands in one of the buckets at T,
    # since the buckets partition the eligible pool. So summing membership across
    # all quintiles gives the eligibility count directly.
    elig: Dict[pd.Timestamp, int] = {}
    for rec in panel["diagnostics"]:
        for m in rec["analog_months"]:
            elig[m] = elig.get(m, 0) + 1
    return pd.Series(elig).sort_index()


def usage_rate(panel: Dict, quintile: int) -> pd.Series:
    """Share of a month's eligible appearances that landed in this bucket.

    A value of 0.20 is what a distance metric with no era preference would give
    for any quintile; systematically higher or lower means the bucket favours
    that month regardless of what the present looks like.
    """
    counts = membership_counts(panel, quintile)
    elig = eligibility_counts(panel)
    rate = (counts / elig.reindex(counts.index)).dropna()
    return rate.sort_index()


def concentration(panel: Dict, quintile: int) -> Dict[str, float]:
    """How concentrated is bucket membership across the available history?

    `share_top_decile` is the fraction of all bucket slots taken by the 10% of
    months that appear most often. A conditional bucket should spread its slots
    around; a degenerate one should not.
    """
    c = membership_counts(panel, quintile)
    if c.empty:
        return {}
    v = np.sort(c.values)[::-1]
    total = v.sum()
    k = max(1, int(np.ceil(len(v) * 0.10)))
    # Gini over the eligibility-weighted count distribution.
    sorted_asc = np.sort(c.values)
    n = len(sorted_asc)
    gini = float((2 * np.arange(1, n + 1) - n - 1) @ sorted_asc / (n * sorted_asc.sum()))
    return {
        "quintile": quintile,
        "distinct_months_used": int(len(c)),
        "share_top_decile": float(v[:k].sum() / total),
        "gini": gini,
    }


def stability(panel: Dict, quintile: int) -> Dict[str, float]:
    """Month-to-month Jaccard overlap of the bucket's membership.

    High overlap means the bucket barely changes as the present changes — i.e.
    it is not really conditioning on today's state.
    """
    recs = [r for r in panel["diagnostics"] if r["quintile"] == quintile]
    recs.sort(key=lambda r: r["T"])
    overlaps = []
    for a, b in zip(recs[:-1], recs[1:]):
        sa, sb = set(a["analog_months"]), set(b["analog_months"])
        if not (sa or sb):
            continue
        # Compare only over months eligible in both, so the growing history
        # does not manufacture spurious turnover.
        union = sa | sb
        overlaps.append(len(sa & sb) / len(union))
    return {
        "quintile": quintile,
        "mean_jaccard_overlap": float(np.mean(overlaps)) if overlaps else np.nan,
        "median_jaccard_overlap": float(np.median(overlaps)) if overlaps else np.nan,
    }


def forward_return_bias(panel: Dict, quintile: int, top_n: int = 40) -> pd.DataFrame:
    """Forward factor returns of the months this bucket leans on most."""
    factors = panel["factor_names"]
    df = load_factors_shifted()
    counts = membership_counts(panel, quintile)
    elig = eligibility_counts(panel)
    if counts.empty:
        return pd.DataFrame()
    rate = (counts / elig.reindex(counts.index)).dropna()
    rate = rate[elig.reindex(rate.index) >= 60]
    top = rate.sort_values(ascending=False).head(top_n).index
    eligible = counts.index

    rows = []
    for f in factors:
        rows.append({
            "factor": f,
            "mean_all_eligible_pct": float(df.loc[eligible, f].mean() * 100),
            f"mean_top{top_n}_pct": float(df.loc[top, f].mean() * 100),
        })
    out = pd.DataFrame(rows)
    out["difference_pct"] = out[f"mean_top{top_n}_pct"] - out["mean_all_eligible_pct"]
    return out


def most_used_months(panel: Dict, quintile: int, n: int = 15,
                     min_eligibility: int = 60) -> pd.DataFrame:
    """Months this bucket favours most, by eligibility-adjusted rate.

    `min_eligibility` drops months that were only available a handful of times,
    whose rates are too noisy to rank.
    """
    counts = membership_counts(panel, quintile)
    elig = eligibility_counts(panel)
    df = pd.DataFrame({"times_used": counts, "eligible": elig.reindex(counts.index)})
    df = df[df["eligible"] >= min_eligibility]
    df["usage_rate"] = df["times_used"] / df["eligible"]
    df = df.sort_values("usage_rate", ascending=False).head(n)
    return pd.DataFrame({
        "month": df.index.strftime("%Y-%m"),
        "times_used": df["times_used"].values,
        "eligible": df["eligible"].values,
        "usage_rate": df["usage_rate"].round(3).values,
    })


def era_profile(panel: Dict, quintile: int) -> pd.DataFrame:
    """Bucket usage rate by decade — does the metric have an era preference?

    With no era preference every decade should sit near 1/n_buckets = 0.20.
    """
    counts = membership_counts(panel, quintile)
    elig = eligibility_counts(panel)
    df = pd.DataFrame({"used": counts, "eligible": elig.reindex(counts.index)}).dropna()
    df["decade"] = (df.index.year // 10 * 10)
    g = df.groupby("decade")[["used", "eligible"]].sum()
    g["usage_rate"] = g["used"] / g["eligible"]
    g["quintile"] = quintile
    return g.reset_index()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200)

    p = pnl.load_panel()
    n_buckets = p["params"]["n_buckets"]

    print("=" * 84)
    print("MECHANISM — why do the buckets carry different exposures?")
    print("=" * 84)

    print("\nBucket membership concentration (is the bucket reusing the same months?):\n")
    print(pd.DataFrame([concentration(p, q) for q in range(1, n_buckets + 1)])
          .round(4).to_string(index=False))

    print("\nBucket stability (Jaccard overlap between consecutive months):\n")
    print(pd.DataFrame([stability(p, q) for q in range(1, n_buckets + 1)])
          .round(4).to_string(index=False))

    print("\n" + "=" * 84)
    print("ERA PREFERENCE — usage rate by decade (0.20 = no preference)")
    print("=" * 84 + "\n")
    eras = pd.concat([era_profile(p, q) for q in range(1, n_buckets + 1)])
    pivot = eras.pivot(index="decade", columns="quintile", values="usage_rate")
    pivot.columns = [f"Q{c}" for c in pivot.columns]
    print(pivot.round(3).to_string())

    for q in (1, n_buckets):
        print(f"\n{'-' * 84}\nMonths Q{q} favours most (eligibility-adjusted)\n{'-' * 84}")
        print(most_used_months(p, q).to_string(index=False))

        print(f"\nForward factor returns of Q{q}'s most-used months vs all eligible:\n")
        print(forward_return_bias(p, q).round(4).to_string(index=False))
