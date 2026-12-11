"""Pre-specified mechanism diagnostic: does a magnitude-free metric remove Q5 crisis concentration?

REPORT section "Why the buckets differ at all" argues that weighted Euclidean
distance over standardised 12-month changes is not regime-neutral: crisis months
are extreme on every variable, so they are far from everything and the
"most dissimilar" bucket (Q5) converges on a fixed set of crises.

Cosine similarity ignores vector magnitude (it is the dot product of the two
L2-normalised vectors, as with TF-IDF documents). If magnitude is the mechanism,
swapping the metric should break the concentration.

What changes:   only the metric. d_cos(T, i) = 1 - cos(sqrt(w) * x_T, sqrt(w) * x_i).
                Ranking ascending on d_cos puts the most similar months in Q1,
                exactly as ascending Euclidean distance does.
What does not:  state variables (cache/df_winsorized.pkl), weights (config), the
                36-month mask, similarity window, sample, eligibility rules,
                bucket construction, signal rule, evaluation window. The cosine
                matrix is handed to the unchanged engine through its existing
                `similarity_scores` override.

Pre-specified before running (no tuning afterwards):
  * Headline metrics: Nov-2008 Q5 rate over eligible evaluation months; mean
    month-to-month Jaccard overlap Q5 vs Q3; distinct months ever in Q5 vs Q3.
  * Top-10 Q5 months via the existing `mechanism.most_used_months` ranking
    (eligibility-adjusted rate, eligibility >= 60), plus raw counts.
  * Small-norm months: weighted L2 norm ||sqrt(w) * x|| below 0.5 and below 1.0
    (for reference, an all-1-sigma vector over 7 variables has norm 2.65).
    Reported only; nothing is adjusted for them.
  * Q1-Q5 Sharpe and Newey-West t (lags=3), for information only.

Nothing is written to cache/; the baseline panel and similarity caches are only read.

Run from the repo root:  python -m src.research.cosine_diagnostic
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import mechanism as mech
from . import panel as pnl

NORM_THRESHOLDS = (0.5, 1.0)  # pre-specified; do not change after seeing results
TARGET_MONTH = pd.Timestamp("2008-11-30")
OUT_JSON = Path("reports/research/cosine_diagnostic.json")


# -----------------------------------------------------------------------------#
# Distance matrices in the exact shape the engine consumes
# -----------------------------------------------------------------------------#
def _weighted_vectors(df: pd.DataFrame, weights: Dict[str, float]) -> np.ndarray:
    w = np.array([float(weights.get(c, 1.0)) for c in df.columns])
    return df.values.astype(float) * np.sqrt(w)


def _to_series_of_series(D: np.ndarray, dates: pd.DatetimeIndex, mask_horizon: int) -> pd.Series:
    """Mirror similarity_score.calculate_global_scores' layout and masking.

    Row T holds months dates[:T+1]; months with T - i <= mask_horizon are NaN.
    """
    out = {}
    for T in range(len(dates)):
        row = D[T, : T + 1].copy()
        if mask_horizon > 0:
            lo = max(0, T - mask_horizon)
            row[lo : T + 1] = np.nan
        out[dates[T]] = pd.Series(row, index=dates[: T + 1])
    s = pd.Series(out, dtype=object)
    return s


def euclidean_scores(df: pd.DataFrame, weights, mask_horizon: int) -> pd.Series:
    """Vectorised copy of the baseline metric, used only to prove the inputs match."""
    z = _weighted_vectors(df, weights)
    diff = z[:, None, :] - z[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=2))
    return _to_series_of_series(D, df.index, mask_horizon)


def cosine_scores(df: pd.DataFrame, weights, mask_horizon: int) -> pd.Series:
    """Cosine distance 1 - cos(sqrt(w) x_T, sqrt(w) x_i); smaller = more similar."""
    z = _weighted_vectors(df, weights)
    norms = np.linalg.norm(z, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = z / norms[:, None]
    C = np.clip(u @ u.T, -1.0, 1.0)
    return _to_series_of_series(1.0 - C, df.index, mask_horizon)


def max_abs_diff(a: pd.Series, b: pd.Series, through: Optional[str] = None) -> float:
    """Largest absolute gap between two matrices, over rows T <= `through`."""
    worst = 0.0
    assert list(a.index) == list(b.index), "row dates differ"
    rows = a.index if through is None else a.index[a.index <= pd.Timestamp(through)]
    for T in rows:
        x, y = a[T], b[T]
        assert list(x.index) == list(y.index), f"column dates differ at {T}"
        nx, ny = x.isna().values, y.isna().values
        assert (nx == ny).all(), f"mask differs at {T}"
        if (~nx).any():
            worst = max(worst, float(np.max(np.abs(x.values[~nx] - y.values[~ny]))))
    return worst


# -----------------------------------------------------------------------------#
# Metrics
# -----------------------------------------------------------------------------#
def summarise(panel: Dict, label: str) -> Dict:
    n_b = panel["params"]["n_buckets"]
    q5_counts = mech.membership_counts(panel, n_b)
    elig = mech.eligibility_counts(panel)
    nov_in, nov_elig = int(q5_counts.get(TARGET_MONTH, 0)), int(elig.get(TARGET_MONTH, 0))

    stab = {q: mech.stability(panel, q)["mean_jaccard_overlap"] for q in (3, n_b)}
    conc = {q: mech.concentration(panel, q) for q in (3, n_b)}

    rets = panel["returns"]
    spread = rets[f"Q1_minus_Q{n_b}"].dropna()

    top_rate = mech.most_used_months(panel, n_b, n=10)
    raw = q5_counts.sort_values(ascending=False).head(10)
    top_raw = pd.DataFrame({
        "month": raw.index.strftime("%Y-%m"),
        "times_used": raw.values,
        "eligible": elig.reindex(raw.index).values,
    })

    return {
        "label": label,
        "n_eval_months": int(len({r["T"] for r in panel["diagnostics"]})),
        "nov2008_q5": nov_in,
        "nov2008_eligible": nov_elig,
        "nov2008_rate": nov_in / nov_elig if nov_elig else float("nan"),
        "overlap_q5": stab[n_b],
        "overlap_q3": stab[3],
        "distinct_q5": conc[n_b]["distinct_months_used"],
        "distinct_q3": conc[3]["distinct_months_used"],
        "gini_q5": conc[n_b]["gini"],
        "gini_q3": conc[3]["gini"],
        "sharpe_q1": ev.annualised_sharpe(rets["Q1"].dropna()),
        "sharpe_q5": ev.annualised_sharpe(rets[f"Q{n_b}"].dropna()),
        "sharpe_spread": ev.annualised_sharpe(spread),
        "nw_t_spread": ev.newey_west_tstat(spread),
        "top10_q5_by_rate": top_rate.to_dict("records"),
        "top10_q5_by_count": top_raw.to_dict("records"),
    }


def norm_report(df: pd.DataFrame, weights, eval_start: str, eval_end: Optional[str]) -> Dict:
    z = _weighted_vectors(df, weights)
    norms = pd.Series(np.linalg.norm(z, axis=1), index=df.index)
    # Pool = every month that can enter an analog set in the evaluation window.
    pool = norms.loc[:eval_end] if eval_end else norms
    evalm = pool.loc[eval_start:]
    out = {
        "n_pool": int(len(pool)),
        "n_eval": int(len(evalm)),
        "pool_quantiles": {f"p{int(q*100)}": float(pool.quantile(q)) for q in (0.01, 0.05, 0.10, 0.25, 0.5)},
        "zero_norm": int((pool == 0).sum()),
        "smallest_10": [{"month": d.strftime("%Y-%m"), "norm": float(v)}
                        for d, v in pool.nsmallest(10).items()],
    }
    for t in NORM_THRESHOLDS:
        out[f"pool_below_{t}"] = int((pool < t).sum())
        out[f"eval_below_{t}"] = int((evalm < t).sum())
    return out


def _fmt(s: Dict) -> str:
    return (f"{s['label']:<22} Nov08 Q5 {s['nov2008_q5']}/{s['nov2008_eligible']} "
            f"({s['nov2008_rate']:.0%})  overlap Q5 {s['overlap_q5']:.3f} vs Q3 {s['overlap_q3']:.3f}  "
            f"distinct Q5 {s['distinct_q5']} vs Q3 {s['distinct_q3']}  "
            f"spread SR {s['sharpe_spread']:.3f} t {s['nw_t_spread']:.2f}")


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = pnl.load_config()
    sv = cfg["state_variables"]["similarity_score"]
    weights, mask_h, window = sv["variable_weights"], int(sv["mask_horizon"]), int(sv["similarity_window"])
    assert window == 1, "diagnostic written for the baseline similarity_window=1"
    end = cfg.get("backtest", {}).get("back_test_end_date")
    start = "1985-01-31"

    df = joblib.load(Path(cfg["paths"]["cache_dir"]) / "df_winsorized.pkl")
    cached = joblib.load(Path(cfg["paths"]["cache_dir"]) / "similarity_scores_window1.pkl")

    # Step 1a: the cached baseline panel, exactly as the report reads it.
    base_cached = summarise(pnl.load_panel(), "Euclidean (cached panel)")
    print(_fmt(base_cached))

    # Step 1b: the same engine rerun now from the cached similarity matrix (not saved).
    base_rerun = summarise(pnl.build_panel(back_test_start_date=start, similarity_scores=cached),
                           "Euclidean (rerun)")
    print(_fmt(base_rerun))

    # Step 1c: prove our vectors/weights/mask reproduce the cached Euclidean matrix
    # over every row the evaluation window can read (T <= end). Rows after `end`
    # are reported, not asserted: the latest state vectors can be revised after
    # the matrix was cached, and those rows never enter a 1985-2024 analog set.
    euc = euclidean_scores(df, weights, mask_h)
    euc_diff = max_abs_diff(cached, euc, through=end)
    euc_diff_all = max_abs_diff(cached, euc)
    late_rows = [T.strftime("%Y-%m") for T in cached.index
                 if (cached[T] - euc[T]).abs().max() > 1e-9]
    print(f"Vectorised Euclidean vs cached matrix: max |diff| through {end} = {euc_diff:.3e}; "
          f"all rows = {euc_diff_all:.3e}; rows differing: {late_rows}")
    assert euc_diff < 1e-9, "inputs do not reproduce the cached baseline matrix"

    # Step 2: the test. Only the metric changes.
    cos = cosine_scores(df, weights, mask_h)
    cos_res = summarise(pnl.build_panel(back_test_start_date=start, similarity_scores=cos), "Cosine")
    print(_fmt(cos_res))

    norms = norm_report(df, weights, start, end)
    print("Norms:", json.dumps({k: v for k, v in norms.items() if k != "smallest_10"}, indent=1))

    for s in (base_rerun, cos_res):
        print(f"\nTop-10 Q5 by eligibility-adjusted rate, {s['label']}")
        print(pd.DataFrame(s["top10_q5_by_rate"]).to_string(index=False))
        print(f"Top-10 Q5 by raw count, {s['label']}")
        print(pd.DataFrame(s["top10_q5_by_count"]).to_string(index=False))

    OUT_JSON.write_text(json.dumps({
        "params": {"weights": weights, "mask_horizon": mask_h, "similarity_window": window,
                   "start": start, "end": end, "norm_thresholds": NORM_THRESHOLDS},
        "euclidean_rebuild_max_abs_diff_eval_window": euc_diff,
        "euclidean_rebuild_max_abs_diff_all_rows": euc_diff_all,
        "euclidean_rebuild_rows_differing": late_rows,
        "euclidean_cached_panel": base_cached,
        "euclidean_rerun": base_rerun,
        "cosine": cos_res,
        "norms": norms,
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
