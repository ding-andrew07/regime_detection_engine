"""Are the detector Sharpe gaps real, and what are they actually timing?

The horse race produced one eye-catching number: months flagged by D6
(autocorrelation breakdown) show a Q1-Q5 Sharpe of 0.93 against 0.45 elsewhere,
and D6's score runs +0.37 standard deviations hot in the six months before a
shock. The competing D5 (critical slowing down) shows the reverse.

Before treating that as a finding, two things have to be ruled out.

1. **Noise.** Eight detectors were raced. The best of eight conditional splits
   will look impressive even under a pure null, so the gap needs a bootstrap
   test and a multiple-comparison correction across the whole family.

2. **What is being timed.** We already know the Q1-Q5 spread carries no analog
   forecasting skill — it is a static factor tilt. So a higher conditional
   Sharpe cannot be evidence that the *analogs* work better in those months. It
   could simply mean the underlying factor premia paid better. The way to tell
   is to run the identical split on the long-only benchmark, which contains no
   analog information at all. If long-only improves by a similar amount in
   flagged months, the detector is timing the factor premium, not the regime
   method — a real but very different claim.
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)


def conditional_sharpe_test(returns: pd.Series, labels: pd.Series,
                            n_boot: int = 5_000, seed: int = 42) -> dict:
    """Bootstrap the Sharpe difference between flagged and calm months.

    Resampling is done on the *paired* (return, label) series with the
    stationary bootstrap, so the block structure of both the returns and the
    regime episodes is preserved.
    """
    df = pd.concat([returns.rename("r"), labels.rename("lab")],
                   axis=1, join="inner").dropna()
    if df.empty or df["lab"].nunique() < 2:
        return {}
    r, lab = df["r"].values, df["lab"].values

    def gap(idx):
        rr, ll = r[idx], lab[idx]
        on, off = rr[ll == 1], rr[ll == 0]
        if len(on) < 12 or len(off) < 12:
            return np.nan
        so = on.mean() / on.std(ddof=1) * np.sqrt(12) if on.std(ddof=1) > 0 else np.nan
        sf = off.mean() / off.std(ddof=1) * np.sqrt(12) if off.std(ddof=1) > 0 else np.nan
        return so - sf

    rng = np.random.default_rng(seed)
    n = len(r)
    boot = np.array([gap(ev.stationary_bootstrap_indices(n, 12.0, rng))
                     for _ in range(n_boot)])
    boot = boot[np.isfinite(boot)]

    on, off = r[lab == 1], r[lab == 0]
    observed = (on.mean() / on.std(ddof=1) - off.mean() / off.std(ddof=1)) * np.sqrt(12)
    return {
        "n_flagged": int((lab == 1).sum()),
        "n_calm": int((lab == 0).sum()),
        "sharpe_flagged": float(on.mean() / on.std(ddof=1) * np.sqrt(12)),
        "sharpe_calm": float(off.mean() / off.std(ddof=1) * np.sqrt(12)),
        "gap": float(observed),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_two_sided": float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
    }


def main() -> None:
    labels = joblib.load("cache/detector_labels.pkl")
    panel = pnl.load_panel()
    spread = panel["returns"]["Q1_minus_Q5"].dropna()
    long_only = panel["returns"]["long_only"].dropna()

    print("=" * 104)
    print("ARE THE DETECTOR SHARPE GAPS REAL?  (block bootstrap, 5000 resamples)")
    print("=" * 104)
    print("\nQ1-Q5 spread, flagged vs calm months:\n")

    rows = []
    for name, lab in sorted(labels.items()):
        res = conditional_sharpe_test(spread, lab)
        if res:
            rows.append({"detector": name, **res})
    tbl = pd.DataFrame(rows).sort_values("gap", ascending=False)
    print(tbl.round(4).to_string(index=False))

    print("\nHolm-Bonferroni across the detector family:\n")
    print(ev.holm_correct(dict(zip(tbl["detector"], tbl["p_two_sided"])))
          .round(4).to_string(index=False))

    print("\n" + "=" * 104)
    print("WHAT IS BEING TIMED?  Same split applied to LONG-ONLY")
    print("Long-only contains no analog information. If it improves too, the")
    print("detector is timing the factor premium, not the regime method.")
    print("=" * 104 + "\n")

    rows2 = []
    for name, lab in sorted(labels.items()):
        res_s = conditional_sharpe_test(spread, lab, n_boot=2000)
        res_l = conditional_sharpe_test(long_only, lab, n_boot=2000)
        if res_s and res_l:
            rows2.append({
                "detector": name,
                "spread_flagged": res_s["sharpe_flagged"],
                "spread_calm": res_s["sharpe_calm"],
                "spread_gap": res_s["gap"],
                "LO_flagged": res_l["sharpe_flagged"],
                "LO_calm": res_l["sharpe_calm"],
                "LO_gap": res_l["gap"],
                "excess_gap": res_s["gap"] - res_l["gap"],
            })
    print(pd.DataFrame(rows2).sort_values("spread_gap", ascending=False)
          .round(3).to_string(index=False))

    print("\nREADING: `excess_gap` is the part of the spread's improvement that")
    print("long-only does NOT also capture. Near zero means the detector is")
    print("timing factor premia generally, not the analog method specifically.")


if __name__ == "__main__":
    main()
