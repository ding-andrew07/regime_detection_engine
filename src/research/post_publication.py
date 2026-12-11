"""Out-of-sample evidence the paper's authors could not have seen.

Every out-of-sample claim elsewhere in this study is out-of-sample only with
respect to *my* design choices — I picked the tests after seeing 1985-2024, so a
2010 split protects against my overfitting but not against the paper's.

Data from 2025-01 onward is different in kind. The paper was published in
September 2025 with a sample ending December 2024, so months after that were
unavailable to its authors when the method and its parameters were fixed. That
makes this the only genuinely post-publication test available.

The obvious caveat, stated up front rather than buried: this window is about 20
months. A Sharpe ratio estimated on 20 monthly observations has a standard error
of roughly sqrt(12/20) = 0.77, so anything short of a Sharpe near 1.5 is
indistinguishable from zero. Nothing here can confirm or refute the method on its
own. It is reported because a small amount of genuinely untouched evidence is
worth more than none, and because its *direction* is still informative when read
alongside the 479-month result.

Also produced here: what the model says about the present. With the inputs now
running to the current vintage rather than stopping at the paper's cut-off, the
analog method can be asked the question it was designed for — which historical
months most resemble today.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

OUT = Path("reports/research")
SPLIT = "2024-12-31"          # the paper's sample end


def load_full_panel() -> Dict:
    """Panel over the whole available history, ignoring the replication cut-off."""
    return pnl.load_panel(back_test_end_date=None)


def window_summary(returns: pd.DataFrame, lo: Optional[str], hi: Optional[str],
                   label: str) -> pd.DataFrame:
    """Headline statistics for one date window."""
    sl = returns.loc[lo:hi] if lo or hi else returns
    rows = []
    for col in ["Q1", "Q5", "Q1_minus_Q5", "long_only"]:
        if col not in sl.columns:
            continue
        s = sl[col].dropna()
        if s.empty:
            continue
        rows.append({
            "window": label,
            "series": col,
            "n_months": len(s),
            "ann_return_pct": s.mean() * 12 * 100,
            "sharpe": ev.annualised_sharpe(s),
            "cum_return_pct": ((1 + s).prod() - 1) * 100,
            "hit_rate": (s > 0).mean(),
        })
    return pd.DataFrame(rows)


def current_regime(panel: Dict, n_show: int = 10) -> pd.DataFrame:
    """The historical months most similar to the latest evaluation month."""
    recs = [r for r in panel["diagnostics"] if r["quintile"] == 1]
    if not recs:
        return pd.DataFrame()
    latest = max(recs, key=lambda r: r["T"])
    months = pd.DatetimeIndex(latest["analog_months"])
    dists = np.asarray(latest["analog_dists"], dtype=float)
    order = np.argsort(dists)[:n_show]
    return pd.DataFrame({
        "as_of": latest["T"].strftime("%Y-%m"),
        "analog_month": months[order].strftime("%Y-%m"),
        "distance": np.round(dists[order], 4),
    })


def main() -> None:
    panel = load_full_panel()
    rets = panel["returns"]
    results: Dict[str, object] = {}

    print("=" * 92)
    print("POST-PUBLICATION OUT-OF-SAMPLE TEST")
    print("=" * 92)
    print(f"\nEvaluation months available: {rets.index.min().date()} -> "
          f"{rets.index.max().date()}  ({len(rets)} months)")

    post = rets.loc["2025-01-01":]
    n_post = len(post.dropna(how="all"))
    se = np.sqrt(12.0 / n_post) if n_post else np.nan
    print(f"Post-publication window: {n_post} months")
    print(f"Standard error on a Sharpe estimated from {n_post} months: ~{se:.2f}")
    print("  -> only a Sharpe well above that is distinguishable from zero.")

    print("\n" + "-" * 92)
    print("IN-SAMPLE (the paper's window) vs POST-PUBLICATION")
    print("-" * 92 + "\n")
    table = pd.concat([
        window_summary(rets, None, SPLIT, "1985-2024 (paper sample)"),
        window_summary(rets, "2025-01-01", None, "2025+ (post-publication)"),
    ])
    print(table.round(4).to_string(index=False))
    results["windows"] = table.to_dict("records")

    # Direction agreement is the only thing this window can really speak to.
    print("\n" + "-" * 92)
    print("READING")
    print("-" * 92)
    try:
        ins = table[(table["window"].str.startswith("1985")) &
                    (table["series"] == "Q1_minus_Q5")].iloc[0]
        oos = table[(table["window"].str.startswith("2025")) &
                    (table["series"] == "Q1_minus_Q5")].iloc[0]
        lo_ins = table[(table["window"].str.startswith("1985")) &
                       (table["series"] == "long_only")].iloc[0]
        lo_oos = table[(table["window"].str.startswith("2025")) &
                       (table["series"] == "long_only")].iloc[0]
        print(f"  Q1-Q5 spread : {ins['sharpe']:+.3f} in sample -> "
              f"{oos['sharpe']:+.3f} post-publication")
        print(f"  long-only    : {lo_ins['sharpe']:+.3f} in sample -> "
              f"{lo_oos['sharpe']:+.3f} post-publication")
        beat = oos["sharpe"] > lo_oos["sharpe"]
        print(f"\n  Post-publication, the timed spread "
              f"{'beats' if beat else 'still trails'} doing nothing.")
        print(f"  With {n_post} months this is directional only; the confidence")
        print(f"  interval on either figure spans roughly +/-{1.96 * se:.2f}.")
        results["summary"] = {
            "n_months": int(n_post),
            "sharpe_se": float(se),
            "spread_in_sample": float(ins["sharpe"]),
            "spread_post": float(oos["sharpe"]),
            "long_only_in_sample": float(lo_ins["sharpe"]),
            "long_only_post": float(lo_oos["sharpe"]),
            "spread_beats_long_only_post": bool(beat),
        }
    except (IndexError, KeyError):
        print("  insufficient post-publication data to compare")

    print("\n" + "=" * 92)
    print("WHAT THE MODEL SAYS ABOUT NOW")
    print("=" * 92 + "\n")
    cr = current_regime(panel)
    if not cr.empty:
        print(f"Months most similar to {cr['as_of'].iloc[0]}:\n")
        print(cr[["analog_month", "distance"]].to_string(index=False))
        results["current_regime"] = cr.to_dict("records")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "post_publication.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nwrote {OUT / 'post_publication.json'}")


if __name__ == "__main__":
    main()
