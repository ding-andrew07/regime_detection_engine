# current_regime.py | Where are we now?
# ------------------------------------------------------------------------------
# Rebuilds the seven state variables from live sources up to the latest month
# every input has published, and reports what this project's regime machinery
# says about that month:
#
#   * nearest historical analogs (the paper's similarity metric, 36-month mask)
#   * how unusual the month is (mean distance to its 10 nearest analogs, ranked
#     against every earlier month's)
#   * the EWMA phase label (stable / elevated / crisis onset / resolution) with
#     expanding thresholds, i.e. no look-ahead
#   * the D1 EWMA shift flag and whether a post-shift entry window is open
#   * the online jump-model state (calm / turbulent)
#
# Everything is computed in memory. Nothing in cache/ is overwritten, so the
# published replication numbers are untouched; output goes to
# reports/current_regime/.
#
# Run from the project root:
#     python -m src.analysis.current_regime
#     python -m src.analysis.current_regime --month 2026-08
#     python -m src.analysis.current_regime --allow-stale   # latest month, lagging series carried forward

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import yaml

from src.state_variables import build
from src.regime_shifts.regime_shift import calculate_ewma_for_period
from src.regime_shifts.regime_labels import (
    REGIME_DISPLAY_NAMES, compute_months_since_transition, label_regimes,
)
from src.research.detectors import binarise
from src.research import jump_model as jm

warnings.filterwarnings("ignore")

OUT_DIR = Path("reports/current_regime")

PHASE_MEANING = {
    "stable": "today looks like the recent past (EWMA distance below its 40th percentile)",
    "elevated": "today is drifting away from the recent past (EWMA distance 40th-75th percentile)",
    "crisis_onset": "today is far from the recent past and moving further (EWMA > 75th pct, rising)",
    "resolution": "today is far from the recent past but converging back (EWMA > 75th pct, falling)",
}


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# -----------------------------------------------------------------------------#
# Similarity, vectorised
# -----------------------------------------------------------------------------#
def masked_distances(state: pd.DataFrame, weights: Dict[str, float],
                     mask_horizon: int) -> np.ndarray:
    """Weighted Euclidean distance matrix with the similarity_score.py mask.

    Row T holds distances from month T to every month i <= T, NaN where
    T - i <= mask_horizon (and above the diagonal). Equivalent to
    `calculate_global_scores` without its O(n^2) Python loop.
    """
    z = state.to_numpy(dtype=float)
    w = np.array([weights.get(c, 1.0) for c in state.columns])
    d = np.sqrt((((z[:, None, :] - z[None, :, :]) ** 2) * w).sum(-1))
    n = len(z)
    lag = np.arange(n)[:, None] - np.arange(n)[None, :]   # T - i
    d[lag <= mask_horizon] = np.nan
    return d


def ewma_history(dist: np.ndarray, index: pd.DatetimeIndex,
                 lookbacks) -> pd.DataFrame:
    """EWMA regime-shift series, identical to regime_shift.py's construction."""
    cols = {}
    for lb in lookbacks:
        cols[f"{lb // 12}-year"] = [
            calculate_ewma_for_period(pd.Series(dist[t, : t + 1]), lb)
            for t in range(len(index))
        ]
    out = pd.DataFrame(cols, index=index)
    out["mean"] = out.mean(axis=1)
    return out


def knn_unusualness(dist: np.ndarray, index: pd.DatetimeIndex, k: int = 10) -> pd.Series:
    """Mean distance to the k nearest eligible analogs, per month."""
    vals = {}
    for t in range(len(index)):
        row = dist[t][~np.isnan(dist[t])]
        if len(row) >= k:
            vals[index[t]] = float(np.sort(row)[:k].mean())
    return pd.Series(vals)


# -----------------------------------------------------------------------------#
# Main
# -----------------------------------------------------------------------------#
def resolve_as_of(last_obs: pd.Series, requested: Optional[str],
                  allow_stale: bool = False) -> pd.Timestamp:
    """Latest month-end that every input has genuinely published.

    With `allow_stale`, the latest complete calendar month instead; series that
    have not published it are forward-filled by `combine_raw` and listed in the
    output as stale.
    """
    last_complete = pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)
    month_ends = last_obs.apply(lambda d: d + pd.offsets.MonthEnd(0))
    available = last_complete if allow_stale else min(last_complete, month_ends.min())
    if requested is None:
        return available
    target = pd.to_datetime(requested + "-01") + pd.offsets.MonthEnd(0)
    if target > available:
        lagging = month_ends[month_ends < target].index.tolist()
        raise SystemExit(
            f"{target:%Y-%m} is not fully published yet "
            f"(latest complete month: {available:%Y-%m}; lagging: {lagging})"
        )
    return target


def run(requested_month: Optional[str] = None, n_analogs: int = 5,
        allow_stale: bool = False) -> dict:
    cfg = load_config()
    sv_cfg = cfg["state_variables"]
    sim_cfg = sv_cfg["similarity_score"]
    rs_cfg = cfg["regime_shifts"]

    # 1 -- fresh inputs ---------------------------------------------------------
    today = pd.Timestamp.today().normalize()
    raw = build.load_raw_series(cfg, end_date=today.strftime("%Y-%m-%d"))
    last_obs = build.last_observations(raw)
    as_of = resolve_as_of(last_obs, requested_month, allow_stale)
    stale = [k for k, d in last_obs.items() if d + pd.offsets.MonthEnd(0) < as_of]

    df_raw = build.combine_raw(raw, as_of.strftime("%Y-%m-%d"))
    _, state, _ = build.transform(df_raw, cfg)

    window = sim_cfg.get("similarity_window", 1)
    if window > 1:
        state_for_sim = state.rolling(window, min_periods=window).mean().dropna()
    else:
        state_for_sim = state

    # Vintage drift against the cached replication inputs, for context.
    drift = None
    cache_file = Path(cfg["paths"]["cache_dir"]) / "df_winsorized.pkl"
    if cache_file.exists():
        cached = joblib.load(cache_file)
        common = cached.index.intersection(state.index)
        if len(common):
            diff = (state.loc[common] - cached.loc[common]).abs()
            drift = {"cache_end": f"{cached.index.max():%Y-%m}",
                     "max_abs_z_diff": float(diff.max().max()),
                     "months_differing_gt_0.1": int((diff > 0.1).any(axis=1).sum())}

    # 2 -- similarity, analogs, unusualness ------------------------------------
    mask = sim_cfg.get("mask_horizon", 36)
    dist = masked_distances(state_for_sim, sim_cfg.get("variable_weights") or {}, mask)
    idx = state_for_sim.index
    t = len(idx) - 1

    row = pd.Series(dist[t], index=idx).dropna()
    analogs = row.nsmallest(n_analogs)

    knn = knn_unusualness(dist, idx)
    knn_now = float(knn.iloc[-1])
    knn_pct = float((knn.iloc[:-1] < knn_now).mean())

    # 3 -- EWMA phase label (expanding thresholds: no look-ahead) --------------
    ab_cfg = rs_cfg["alpha_by_regime"]
    gate_cfg = rs_cfg.get("regime_gating", {})
    ewma = ewma_history(dist, idx, rs_cfg["regime_shift"]["lookback_periods"])
    phases = label_regimes(
        ewma, method="phase",
        low_threshold_percentile=ab_cfg["low_threshold_percentile"],
        high_threshold_percentile=ab_cfg["high_threshold_percentile"],
        expanding=True, delta_window=gate_cfg.get("delta_window", 1), verbose=False,
    )
    phase_now = phases.iloc[-1]
    phase_age = int(compute_months_since_transition(phases).iloc[-1])
    ewma_now = float(ewma["mean"].iloc[-1])
    ewma_pct = float((ewma["mean"].dropna().iloc[:-1] < ewma_now).mean())

    # 4 -- D1 shift flag and the post-shift entry window -----------------------
    # Same construction as the horse race: EWMA mean above its expanding 75th
    # percentile. A "shift" is the month the flag switches on. The research
    # window is entry lag 1 / hold 12 — returns of months d+2 .. d+13.
    d1 = binarise(ewma["mean"].dropna(), percentile=0.75)
    entering = d1.eq(1) & d1.shift().ne(1)
    shifts = list(d1.index[entering])
    last_shift = shifts[-1] if shifts else None
    window_open = None
    if last_shift is not None:
        start = last_shift + pd.offsets.MonthEnd(2)
        end = last_shift + pd.offsets.MonthEnd(13)
        window_open = {"shift_month": f"{last_shift:%Y-%m}",
                       "window": f"{start:%Y-%m} to {end:%Y-%m}",
                       "open_for_next_month": bool(start <= as_of + pd.offsets.MonthEnd(1) <= end)}

    # 5 -- online jump model ----------------------------------------------------
    jump = jm.online_labels(state, n_states=2, jump_penalty=50.0, refit_every=12,
                            min_train=120, key_col="Volatility")
    jump_now = int(jump.iloc[-1])
    jump_age = int(compute_months_since_transition(jump).iloc[-1])

    result = {
        "as_of": f"{as_of:%Y-%m}",
        "built_on": f"{today:%Y-%m-%d}",
        "last_observation": {k: f"{v:%Y-%m-%d}" for k, v in last_obs.items()},
        "stale_series": stale,
        "state_z": state.iloc[-1].round(3).to_dict(),
        "analogs": [{"month": f"{d:%Y-%m}", "distance": round(float(v), 3)}
                    for d, v in analogs.items()],
        "unusualness": {"knn10_distance": round(knn_now, 3),
                        "percentile_vs_history": round(knn_pct, 3)},
        "ewma_phase": {"label": phase_now, "months_in_phase": phase_age,
                       "ewma_mean": round(ewma_now, 3),
                       "percentile_vs_history": round(ewma_pct, 3),
                       "recent": {f"{d:%Y-%m}": v for d, v in phases.iloc[-12:].items()}},
        "d1_shift": {"flag_now": int(d1.iloc[-1]), "last_shift": window_open},
        "jump_model": {"state": "turbulent" if jump_now == 1 else "calm",
                       "months_in_state": jump_age},
        "vintage_drift_vs_cache": drift,
    }
    return result


def _months(n: int) -> str:
    return f"{n} month" if n == 1 else f"{n} months"


def render(r: dict) -> str:
    lines = [f"# Current regime — {r['as_of']}", "",
             f"Built {r['built_on']} from live FRED / yfinance data. "
             "Nothing in `cache/` was modified.", ""]
    if r["stale_series"]:
        lines += [f"> **Provisional:** {', '.join(r['stale_series'])} not yet published for "
                  f"{r['as_of']}; carried forward from the prior month.", ""]

    ph = r["ewma_phase"]
    lines += ["## Headline", "",
              f"- **EWMA phase: {REGIME_DISPLAY_NAMES[ph['label']]}** "
              f"({_months(ph['months_in_phase'])} since the label last changed) — "
              f"{PHASE_MEANING[ph['label']]}.",
              f"- **Jump model: {r['jump_model']['state']}** "
              f"({_months(r['jump_model']['months_in_state'])} since the state last changed).",
              f"- **D1 shift flag: {'on' if r['d1_shift']['flag_now'] else 'off'}.**"]
    ls = r["d1_shift"]["last_shift"]
    if ls:
        status = "open" if ls["open_for_next_month"] else "closed"
        lines.append(f"  Last shift {ls['shift_month']}; its post-shift window "
                     f"({ls['window']}) is **{status}** for next month.")
    u = r["unusualness"]
    lines += [f"- **Unusualness:** mean distance to the 10 nearest analogs is "
              f"{u['knn10_distance']:.2f}, higher than {u['percentile_vs_history']:.0%} "
              "of earlier months.", ""]

    lines += ["## Nearest analogs (36-month mask)", "", "| Month | Distance |", "|---|---|"]
    lines += [f"| {a['month']} | {a['distance']:.2f} |" for a in r["analogs"]]

    lines += ["", "## State variables (winsorized z-scores)", "",
              "| Variable | z |", "|---|---|"]
    lines += [f"| {k} | {v:+.2f} |" for k, v in r["state_z"].items()]

    lines += ["", "## EWMA phase, last 12 months", "", "| Month | Phase |", "|---|---|"]
    lines += [f"| {m} | {REGIME_DISPLAY_NAMES[p]} |" for m, p in ph["recent"].items()]

    lines += ["", "## Data freshness", "", "| Series | Last observation |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in r["last_observation"].items()]
    if r["vintage_drift_vs_cache"]:
        d = r["vintage_drift_vs_cache"]
        lines += ["", f"Against the cached replication inputs (through {d['cache_end']}), "
                  f"the fresh build differs by at most {d['max_abs_z_diff']:.3f} in z; "
                  f"{d['months_differing_gt_0.1']} months differ by more than 0.1 "
                  "(routine FRED / price revisions)."]

    lines += ["", "## How much to read into this", "",
              "This project's own tests say these labels describe the present; they do "
              "not forecast factor returns. No detector produced a significant conditional "
              "Sharpe gap, the EWMA phase label is unstable (median episode 1–4 months), "
              "and the post-shift entry effect was +1.8%/yr (p = 0.35) after 2010. "
              "See `reports/research/FINDINGS.md`."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Report the current regime from live data.")
    parser.add_argument("--month", help="YYYY-MM to report instead of the latest complete month")
    parser.add_argument("--allow-stale", action="store_true",
                        help="report the latest calendar month even if some series "
                             "have not published it (they are carried forward)")
    args = parser.parse_args(argv)

    result = run(args.month, allow_stale=args.allow_stale)
    text = render(result)
    print("\n" + text)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"current_regime_{result['as_of']}" + ("_provisional" if result["stale_series"] else "")
    (OUT_DIR / f"{stem}.md").write_text(text, encoding="utf-8")
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {OUT_DIR / (stem + '.md')}")


if __name__ == "__main__":
    main()
