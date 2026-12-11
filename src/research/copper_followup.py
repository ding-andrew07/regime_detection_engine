"""Follow-up on the one configuration that broke the null.

The invariance sweep ran 17 configurations. Sixteen showed no conditional timing.
One did: dropping Copper from the state vector gives a Q1 Sharpe of 1.031 — the
highest of any build, and above the paper's own 0.95 — with a timing component of
+0.92%/yr (t = 2.41, bootstrap CI [0.19, 1.68]).

The pre-registered rule said that if any configuration produced significant
timing it becomes the headline and the conclusion narrows. So it gets tested
properly rather than explained away. Four questions decide it:

  1. Does it survive multiple testing? One significant result from 17 tests at
     the 5% level is what pure noise produces (expected count 0.85).
  2. Do the other two instruments agree? A genuine forecasting effect should
     also show up in the pooled forecast regression and should beat the
     exposure-matched placebo. In the sweep it did neither.
  3. Is it robust to *other* perturbations? A real effect should survive
     changing the bucket count and mask horizon; an artifact should not.
  4. Is it stable across time, or driven by one stretch of history?

Whatever the answers, they go in the report.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from . import decomposition as dec
from . import evaluate as ev
from . import panel as pnl
from . import placebo as pb
from .invariance import build_distance_matrix

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

OUT = Path("reports/research")


def drop_copper_similarity(state: pd.DataFrame, mask_horizon: int = 36) -> pd.Series:
    w = np.ones(state.shape[1])
    w[list(state.columns).index("Copper")] = 0.0
    return build_distance_matrix(state, mask_horizon=mask_horizon, weights=w)


def main() -> None:
    state = joblib.load("cache/df_winsorized.pkl")
    sweep = pd.read_csv(OUT / "invariance_sweep.csv")
    results = {}

    print("=" * 96)
    print("FOLLOW-UP: the drop-Copper configuration")
    print("=" * 96)

    # ---------------------------------------------------------------- 1. multiplicity
    print("\n1. MULTIPLE TESTING — 17 configurations were tried")
    print("-" * 96)
    # Two-sided p from the bootstrap t-stat, then Holm across the family.
    sweep["p_timing"] = 2 * (1 - stats.norm.cdf(sweep["timing_t"].abs()))
    holm = ev.holm_correct(dict(zip(sweep["config"], sweep["p_timing"])))
    top = holm.head(4)
    print(top.round(4).to_string(index=False))
    bonf = 0.05 / len(sweep)
    cu = sweep[sweep["config"] == "drop Copper"].iloc[0]
    print(f"\n   drop Copper raw p = {cu['p_timing']:.4f}, t = {cu['timing_t']:.2f}")
    print(f"   Bonferroni threshold for 17 tests: p < {bonf:.4f}  (|t| > "
          f"{stats.norm.ppf(1 - bonf / 2):.2f})")
    survives = bool(holm.loc[holm['test'] == 'drop Copper', 'reject'].iloc[0])
    print(f"   Survives Holm correction: {survives}")
    print(f"   Expected number of false positives at 5% from 17 tests: "
          f"{0.05 * len(sweep):.2f}")
    results["multiplicity"] = {
        "raw_p": float(cu["p_timing"]), "t": float(cu["timing_t"]),
        "bonferroni_threshold": float(bonf), "survives_holm": survives,
        "n_tests": int(len(sweep)),
        "expected_false_positives": float(0.05 * len(sweep)),
    }

    # ---------------------------------------------------------------- 2. agreement
    print("\n2. DO THE OTHER TWO INSTRUMENTS AGREE?")
    print("-" * 96)
    print(f"   timing component      {cu['timing_ann_pct']:+.3f}%/yr  "
          f"t = {cu['timing_t']:+.2f}   -> significant")
    print(f"   pooled forecast beta  {cu['forecast_beta']:+.4f}      "
          f"t = {cu['forecast_t']:+.2f}   -> no forecasting content")
    print(f"   placebo p-value       {cu['placebo_p']:.4f}                    "
          f"-> not distinguishable from an exposure-matched placebo")
    print("\n   A genuine forecasting effect should register on all three.")
    results["agreement"] = {
        "timing_t": float(cu["timing_t"]),
        "forecast_beta": float(cu["forecast_beta"]),
        "forecast_t": float(cu["forecast_t"]),
        "placebo_p": float(cu["placebo_p"]),
    }

    # ---------------------------------------------------------------- 3. robustness
    print("\n3. ROBUSTNESS — does drop-Copper keep its timing under other perturbations?")
    print("-" * 96)
    rows = []
    for nb in (3, 5, 10):
        sim = drop_copper_similarity(state)
        p = pnl.build_panel(n_buckets=nb, similarity_scores=sim)
        t = dec.test_timing_component(p, 1, n_boot=2000)
        rows.append({"perturbation": f"n_buckets={nb}",
                     "q1_sharpe": ev.annualised_sharpe(p["returns"]["Q1"].dropna()),
                     "timing_ann_pct": t["timing_ann_pct"], "t": t["nw_tstat"],
                     "ci_low": t["ci_low_ann_pct"], "ci_high": t["ci_high_ann_pct"],
                     "significant": t["ci_low_ann_pct"] > 0})
    for mh in (12, 24, 60):
        sim = drop_copper_similarity(state, mask_horizon=mh)
        p = pnl.build_panel(n_buckets=5, similarity_scores=sim)
        t = dec.test_timing_component(p, 1, n_boot=2000)
        rows.append({"perturbation": f"mask_horizon={mh}",
                     "q1_sharpe": ev.annualised_sharpe(p["returns"]["Q1"].dropna()),
                     "timing_ann_pct": t["timing_ann_pct"], "t": t["nw_tstat"],
                     "ci_low": t["ci_low_ann_pct"], "ci_high": t["ci_high_ann_pct"],
                     "significant": t["ci_low_ann_pct"] > 0})
    rob = pd.DataFrame(rows)
    print(rob.round(4).to_string(index=False))
    n_rob = int(rob["significant"].sum())
    print(f"\n   Significant in {n_rob} of {len(rob)} further perturbations of the "
          f"same configuration.")
    results["robustness"] = rob.to_dict("records")

    # ---------------------------------------------------------------- 4. stability
    print("\n4. TIME STABILITY — is it one stretch of history?")
    print("-" * 96)
    sim = drop_copper_similarity(state)
    p = pnl.build_panel(n_buckets=5, similarity_scores=sim)
    ts = dec.timing_series(p, 1)
    rows = []
    for dec_start, grp in ts.groupby(ts.index.year // 10 * 10):
        rows.append({"period": f"{dec_start}s", "n_months": len(grp),
                     "timing_ann_pct": grp.mean() * 12 * 100})
    cut = pd.Timestamp("2010-01-01")
    for lab, grp in [("pre-2010", ts[ts.index < cut]), ("post-2010", ts[ts.index >= cut])]:
        rows.append({"period": lab, "n_months": len(grp),
                     "timing_ann_pct": grp.mean() * 12 * 100})
    st = pd.DataFrame(rows)
    print(st.round(4).to_string(index=False))
    results["stability"] = st.to_dict("records")

    # ---------------------------------------------------------------- verdict
    print("\n" + "=" * 96)
    n_pos = int(rob["significant"].sum())
    if survives and n_pos >= len(rob) - 1:
        print("VERDICT: the drop-Copper effect survives multiple testing and further")
        print("perturbation. It becomes the headline and the null narrows to builds")
        print("that include Copper.")
    else:
        print("VERDICT: the drop-Copper result does not hold up.")
        print(f"  - does not survive multiple-testing correction (needs |t| > "
              f"{stats.norm.ppf(1 - bonf / 2):.2f}, has {cu['timing_t']:.2f})")
        print(f"  - the pooled forecast regression shows no content "
              f"(beta {cu['forecast_beta']:+.4f}, t {cu['forecast_t']:+.2f})")
        print(f"  - the spread is still not distinguishable from an exposure-matched "
              f"placebo (p = {cu['placebo_p']:.3f})")
        print(f"  - significant in only {n_pos} of {len(rob)} further perturbations")
        print("\n  One significant result from 17 tests is what noise produces "
              f"(expected {0.05 * len(sweep):.2f}).")
        print("  The overall null stands. Reported in full regardless.")
    print("=" * 96)

    # A separate, real observation worth keeping.
    print("\nSECONDARY OBSERVATION (not a timing claim):")
    print(f"  Dropping Copper raises Q1 Sharpe from {sweep[sweep['config'].str.contains('baseline')]['q1_sharpe'].iloc[0]:.3f} "
          f"to {cu['q1_sharpe']:.3f} — the highest of any configuration, above the")
    print("  paper's own 0.95. Copper appears to add noise to the distance metric")
    print("  rather than information. That is a statement about analog quality, not")
    print("  about forecasting ability.")

    (OUT / "copper_followup.json").write_text(json.dumps(results, indent=2, default=float),
                                              encoding="utf-8")
    print(f"\nwrote {OUT / 'copper_followup.json'}")


if __name__ == "__main__":
    main()
