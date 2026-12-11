"""How much of the measured performance survives a routine data revision?

This test was not planned. It surfaced when the inputs were refreshed from the
January-2026 data vintage to the June-2026 one — no code change, no change to the
evaluation window, just the same series re-downloaded after Ken French and FRED
pushed their normal revisions.

Both series saw most of their monthly values change — revisions touch a lot of
history. What differs is whether it mattered. Long-only correlates 0.9999 across
the two vintages and its Sharpe moved 0.002. Q1 correlates 0.83 and its Sharpe
moved 0.13.

That asymmetry is the point. Long-only holds the factors directly, so revisions
wash out in the average. The analog strategy converts those same returns into a
*sign* — long if the analog mean is positive, short otherwise — and near the zero
boundary a revision of a few basis points flips the position for that month. A
strategy whose measured Sharpe swings by 0.13 under revisions the benchmark
absorbs without moving is being driven by the noise in its signal construction,
not by information in it.

Read alongside the placebo and decomposition results, this is a third
independent line of evidence for the same conclusion — and arguably the most
practical one, since it says the reported number would not have reproduced even
with identical code.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev


warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

OUT = Path("reports/research")
FIXTURES = Path("tests/fixtures")

OLD_VINTAGE = FIXTURES / "baseline_quintile_returns_vintage_2026-01.pkl"
NEW_VINTAGE = FIXTURES / "baseline_quintile_returns.pkl"


def compare() -> Dict[str, object]:
    old = joblib.load(OLD_VINTAGE)
    new = joblib.load(NEW_VINTAGE)
    idx = old.index.intersection(new.index)
    old, new = old.loc[idx], new.loc[idx]

    rows = []
    for col in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q1_minus_Q5", "long_only"]:
        if col not in old.columns or col not in new.columns:
            continue
        o, n = old[col].dropna(), new[col].dropna()
        common = o.index.intersection(n.index)
        o, n = o.loc[common], n.loc[common]
        same = np.isclose(o.values, n.values, rtol=0, atol=1e-12)
        rows.append({
            "series": col,
            "sharpe_2026_01": ev.annualised_sharpe(o),
            "sharpe_2026_06": ev.annualised_sharpe(n),
            "delta_sharpe": ev.annualised_sharpe(n) - ev.annualised_sharpe(o),
            "pct_months_identical": float(same.mean()),
            "corr_across_vintages": float(o.corr(n)),
        })
    table = pd.DataFrame(rows)
    return {"table": table, "n_months": int(len(idx)),
            "window": (idx.min().strftime("%Y-%m"), idx.max().strftime("%Y-%m"))}


def main() -> None:
    if not OLD_VINTAGE.exists():
        raise SystemExit(f"missing {OLD_VINTAGE} - nothing to compare against")

    res = compare()
    table = res["table"]

    print("=" * 96)
    print("VINTAGE SENSITIVITY - what a routine data revision does to the result")
    print("=" * 96)
    print(f"\nIdentical evaluation window: {res['window'][0]} to {res['window'][1]} "
          f"({res['n_months']} months). Same code, same window; only the data "
          f"vintage differs\n(Jan-2026 -> Jun-2026 Fama-French / FRED releases).\n")
    print(table.round(4).to_string(index=False))

    lo = table[table["series"] == "long_only"].iloc[0]
    q1 = table[table["series"] == "Q1"].iloc[0]
    spread = table[table["series"] == "Q1_minus_Q5"].iloc[0]

    print("\n" + "-" * 96)
    print("READING")
    print("-" * 96)
    print("  Revisions touched most months in every series, so the informative")
    print("  contrast is how much that mattered, not how many months moved:")
    print()
    print(f"  long-only  Sharpe {lo['delta_sharpe']:+.4f}   "
          f"cross-vintage correlation {lo['corr_across_vintages']:.4f}")
    print(f"  Q1         Sharpe {q1['delta_sharpe']:+.4f}   "
          f"cross-vintage correlation {q1['corr_across_vintages']:.4f}")
    print(f"  Q1-Q5      Sharpe {spread['delta_sharpe']:+.4f}   "
          f"cross-vintage correlation {spread['corr_across_vintages']:.4f}")
    ratio = (abs(q1["delta_sharpe"]) / abs(lo["delta_sharpe"])
             if lo["delta_sharpe"] else float("inf"))
    print(f"\n  The timed bucket is ~{ratio:.0f}x more sensitive to the revision than")
    print("  the untimed benchmark built from the same factor returns. Revisions of a")
    print("  few basis points flip the sign of the analog mean near zero, and the")
    print("  strategy trades that sign.")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "window": res["window"], "n_months": res["n_months"],
        "series": table.to_dict("records"),
        "sensitivity_ratio_q1_vs_long_only": float(ratio),
    }
    (OUT / "vintage_sensitivity.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {OUT / 'vintage_sensitivity.json'}")


if __name__ == "__main__":
    main()
