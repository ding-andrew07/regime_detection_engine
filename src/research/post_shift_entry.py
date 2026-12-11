"""The back-end trade: is there money in stepping in after a regime shift?

`task_overview.md` frames the two opportunities around a regime jump. The front
end — predicting the jump — is hard and is tested separately. The back end is the
one the notes call "more reliable and actionable":

    When an unexpected shock hits, risk tolerance collapses and risk premiums
    widen aggressively. Because the transition is abrupt, the sell-off tends to
    overshoot — prices fall further than fundamentals justify. You can step in as
    a liquidity provider, earning the risk premium as uncertainty resolves.

Nothing in this project tested that. Detection quality answers "did we notice the
shift", which is the precondition, not the trade.

The test here is deliberately literal. After a shift is *detected* — using only
information available at the time — enter L months later, hold H months, and
compare the realised return against the same asset's unconditional mean over the
same history. If the overshoot story is right, entering shortly after a detected
shift should beat buying at a random time.

Three deliberate choices:

* **Entry is lagged, never coincident with the shock trough.** A test that buys
  at the bottom is a test of hindsight. Detection lag is part of the strategy.
* **The grid is 5 lags x 4 holds = 20 cells per instrument.** Holm correction is
  applied across the whole grid; otherwise one lucky cell is guaranteed.
* **Known crisis events are run alongside detector-based shifts.** The events
  come from the configured catalogue and are ground truth with hindsight, so they
  are the *upper bound* on what perfect detection could deliver. If the trade
  does not work even there, no detector can rescue it.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import yaml

from . import evaluate as ev

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

OUT = Path("reports/research")
CACHE = Path("cache")
ENTRY_LAGS = [0, 1, 2, 3, 6]
HOLD_PERIODS = [1, 3, 6, 12]


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_instruments() -> pd.DataFrame:
    """The assets a liquidity provider might step into, all monthly returns.

    MKT is the direct expression of the story — it *is* the equity risk premium.
    The equal-weight factor basket and the Q1-Q5 spread are included so the test
    is not a single-asset result.
    """
    factors = pd.read_pickle(CACHE / "df_factors.pkl").shift(-1)
    out = pd.DataFrame(index=factors.index)
    out["MKT"] = factors["MKT"]
    out["factor_basket"] = factors.mean(axis=1)

    panel_files = sorted(CACHE.glob("research_panel_*.pkl"))
    if panel_files:
        panel = joblib.load(panel_files[0])
        rets = panel["returns"]
        if "Q1_minus_Q5" in rets:
            out["Q1_minus_Q5"] = rets["Q1_minus_Q5"]
    return out.dropna(how="all")


def detector_shift_dates(labels: pd.Series, shift_states: Sequence) -> List[pd.Timestamp]:
    """Months where the label *enters* a stressed state — the detection moment."""
    lab = labels.dropna()
    entering = lab.isin(shift_states) & ~lab.shift().isin(shift_states)
    return list(lab.index[entering.fillna(False)])


def known_event_dates(anchor: str = "shock_start") -> List[pd.Timestamp]:
    cfg = load_config()
    events = cfg.get("regime_shifts", {}).get("known_events", [])
    return [pd.to_datetime(e[anchor]) for e in events if anchor in e]


def entry_grid(
    returns: pd.Series,
    shift_dates: Sequence[pd.Timestamp],
    lags: Sequence[int] = ENTRY_LAGS,
    holds: Sequence[int] = HOLD_PERIODS,
    n_boot: int = 3_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Mean monthly return for every (entry lag, holding period) after a shift.

    The comparison is against the asset's own unconditional mean, and the
    bootstrap resamples the underlying return series in blocks so the interval
    reflects how much of the gap could arise by picking any set of windows of the
    same size.
    """
    r = returns.dropna()
    idx = r.index
    uncond = float(r.mean())
    rng = np.random.default_rng(seed)
    arr = r.to_numpy(dtype=float)
    n = len(arr)

    rows = []
    for lag in lags:
        for hold in holds:
            picked: List[float] = []
            n_windows = 0
            for d in shift_dates:
                pos = idx.searchsorted(d)
                start = pos + lag
                stop = start + hold
                if start >= n:
                    continue
                picked.extend(arr[start:min(stop, n)])
                n_windows += 1
            if len(picked) < 6:
                continue
            observed = float(np.mean(picked)) - uncond

            # Null: windows of the same total length drawn from block resamples
            # of the same series, i.e. "does entering after a shift beat
            # entering at an arbitrary time?"
            k = len(picked)
            null = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                path = ev.stationary_bootstrap_indices(n, 12.0, rng)
                sample = arr[path][:k]
                null[b] = float(np.mean(sample)) - float(np.mean(arr[path]))
            p = float((null >= observed).mean())

            rows.append({
                "entry_lag": lag,
                "hold_months": hold,
                "n_windows": n_windows,
                "n_months": k,
                "mean_pct": float(np.mean(picked)) * 100,
                "uncond_pct": uncond * 100,
                "excess_pct": observed * 100,
                "ann_excess_pct": observed * 12 * 100,
                "p_one_sided": p,
            })

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    keys = table["entry_lag"].astype(str) + "m lag / " + table["hold_months"].astype(str) + "m hold"
    holm = ev.holm_correct(dict(zip(keys, table["p_one_sided"])))
    holm = holm.drop(columns=["p_raw"]).rename(columns={"test": "cell"})
    table["cell"] = keys.values
    return table.merge(holm, on="cell", how="left")


def summarise(name: str, table: pd.DataFrame) -> Dict[str, object]:
    if table.empty:
        print(f"  {name}: no usable windows")
        return {}
    print(f"\n{name}")
    print(table[["entry_lag", "hold_months", "n_windows", "n_months", "mean_pct",
                 "uncond_pct", "excess_pct", "ann_excess_pct",
                 "p_one_sided", "p_holm", "reject"]].round(4).to_string(index=False))
    n_sig = int(table["reject"].sum())
    best = table.loc[table["excess_pct"].idxmax()]
    print(f"\n  Cells beating the unconditional mean after Holm correction: "
          f"{n_sig} of {len(table)}")
    print(f"  Largest excess: {best['entry_lag']:.0f}m lag / {best['hold_months']:.0f}m hold "
          f"= {best['excess_pct']:+.3f}%/mo ({best['ann_excess_pct']:+.2f}%/yr), "
          f"raw p = {best['p_one_sided']:.3f}")
    return {"n_significant": n_sig, "n_cells": len(table),
            "cells": table.drop(columns=["cell"]).to_dict("records")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    instruments = load_instruments()
    results: Dict[str, object] = {}

    labels = joblib.load(CACHE / "detector_labels.pkl") if (CACHE / "detector_labels.pkl").exists() else {}

    sources: List[tuple] = [("known crisis events (hindsight upper bound)",
                             known_event_dates())]
    if "D1_ewma" in labels:
        sources.append(("EWMA detector shifts", detector_shift_dates(labels["D1_ewma"], [1])))
    if "D2_jump_model" in labels:
        sources.append(("jump-model shifts", detector_shift_dates(labels["D2_jump_model"], [1])))

    print("=" * 116)
    print("BACK-END TEST: does entering after a detected regime shift beat entering at a random time?")
    print("=" * 116)

    for source_name, dates in sources:
        if not dates:
            continue
        print("\n" + "=" * 116)
        print(f"SHIFT SOURCE: {source_name}  ({len(dates)} shifts)")
        print("=" * 116)
        block: Dict[str, object] = {"n_shifts": len(dates)}
        for inst in instruments.columns:
            table = entry_grid(instruments[inst], dates)
            block[inst] = summarise(f"--- {inst} ---", table)
        results[source_name] = block

    print("\n" + "=" * 116)
    print("READING")
    print("=" * 116)
    print("  The known-event rows are the ceiling: they use hindsight to place the")
    print("  shift dates, so no real-time detector can do better. If the trade does")
    print("  not clear the bar there, the detector rows cannot rescue it.")

    (OUT / "post_shift_entry.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {OUT / 'post_shift_entry.json'}")


if __name__ == "__main__":
    main()
