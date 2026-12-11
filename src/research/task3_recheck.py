"""Did Task 3's null results come from the market, or from the labelling rule?

Every Task 3 conclusion in this project is a null: regime age does not predict
alpha (rho = 0.06, p = 0.20), elevated months do not predict crisis onset
(lift 0.87x, p = 0.31), the left-tail advantage is not significant (p = 0.58).

There was always an obvious alternative explanation. The incumbent labels flip
40% of the time and have a median episode length of one month, which puts 346 of
479 months into the "0-6 month" age bucket and leaves crisis episodes far too
short to test. Nulls measured on labels that noisy might say nothing about
markets at all.

The horse race gave us the control we needed: the jump model produces labels
with a 24-month median episode and a 2.4% flip rate on the same data. Re-running
the same Task 3 questions on those labels separates the two explanations.

  If the nulls flip  -> the original results were a labelling artifact.
  If the nulls hold  -> they are real, and Task 3's conclusions stand on
                        firmer ground than they did before.

This is the test that closes Task 3 either way.
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from . import evaluate as ev
from . import panel as pnl

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)


def months_since_change(labels: pd.Series) -> pd.Series:
    """Regime age: months since the label last changed (0 at the change)."""
    ages, age, prev = [], 0, None
    for v in labels:
        age = 0 if (prev is None or v != prev) else age + 1
        ages.append(age)
        prev = v
    return pd.Series(ages, index=labels.index, name="age")


def age_analysis(returns: pd.Series, labels: pd.Series,
                 edges=(0, 6, 12, 24)) -> dict:
    """Does alpha rise with regime age? Same question, better labels."""
    age = months_since_change(labels)
    df = pd.concat([returns.rename("r"), age], axis=1, join="inner").dropna()
    if df.empty:
        return {}

    bins = list(edges) + [np.inf]
    lbls = ["0-6", "6-12", "12-24", "24+"]
    df["bucket"] = pd.cut(df["age"], bins=bins, labels=lbls,
                          right=False, include_lowest=True)

    table = df.groupby("bucket", observed=True)["r"].agg(
        n="size", mean_pct=lambda s: s.mean() * 100,
        sharpe=lambda s: ev.annualised_sharpe(s)
    ).reset_index()

    rho, p_rho = stats.spearmanr(df["age"], df["r"])
    groups = [g["r"].values for _, g in df.groupby("bucket", observed=True) if len(g) > 2]
    kw_p = stats.kruskal(*groups).pvalue if len(groups) > 1 else np.nan
    return {"table": table, "spearman_rho": float(rho), "spearman_p": float(p_rho),
            "kruskal_p": float(kw_p), "n": len(df)}


def main() -> None:
    labels = joblib.load("cache/detector_labels.pkl")
    panel = pnl.load_panel()
    spread = panel["returns"]["Q1_minus_Q5"].dropna()
    long_only = panel["returns"]["long_only"].dropna()

    incumbent = labels["D1_ewma"]
    stabilised = labels["D2_jump_model"]

    print("=" * 96)
    print("TASK 3 RE-CHECK — do the nulls survive stabilised labels?")
    print("=" * 96)

    print("\nLabel quality being compared:\n")
    from . import jump_model as jm
    cmp = pd.DataFrame([
        {"labels": "D1 EWMA (incumbent)", **jm.episode_stats(incumbent)},
        {"labels": "D2 jump model", **jm.episode_stats(stabilised)},
    ])
    print(cmp[["labels", "n_episodes", "median_episode_months",
               "mean_episode_months", "flip_rate"]].round(3).to_string(index=False))

    print("\n" + "=" * 96)
    print("REGIME AGE — 'does alpha increase as regimes age?'")
    print("Original verdict on incumbent labels: NOT SUPPORTED (rho=0.059, p=0.195)")
    print("=" * 96)

    for name, lab in [("D1 EWMA (incumbent)", incumbent),
                      ("D2 jump model (stabilised)", stabilised)]:
        res = age_analysis(spread, lab)
        if not res:
            continue
        print(f"\n--- {name} ---")
        print(res["table"].round(3).to_string(index=False))
        print(f"    Spearman rho = {res['spearman_rho']:+.4f}  p = {res['spearman_p']:.4f}"
              f"   Kruskal-Wallis p = {res['kruskal_p']:.4f}   n = {res['n']}")
        verdict = ("SUPPORTED" if res["spearman_rho"] > 0 and res["spearman_p"] < 0.05
                   else "NOT SUPPORTED")
        print(f"    Verdict: {verdict}")

    print("\n" + "=" * 96)
    print("BUCKET SIZE — the reason the original test had no power")
    print("=" * 96 + "\n")
    for name, lab in [("D1 EWMA", incumbent), ("D2 jump model", stabilised)]:
        age = months_since_change(lab)
        share = (age < 6).mean()
        print(f"  {name:16s} share of months in the '0-6' bucket: {share:.1%}")

    print("\n" + "=" * 96)
    print("SUB-PERIOD STABILITY of the headline spread")
    print("=" * 96 + "\n")
    print(ev.subperiod_table(spread).round(3).to_string(index=False))

    print("\nLong-only, same split (for context):\n")
    print(ev.subperiod_table(long_only).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
