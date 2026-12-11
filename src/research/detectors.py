"""Wave 1 — a head-to-head race between regime-transition detectors.

`task_overview.md` lists six transition-detection methods. Exactly one (the EWMA
of similarity distances) was ever built, and every Task 3 conclusion rests on it.
Since that detector produces labels with a median episode length of 1.0 month, the
downstream nulls could easily be measuring the labelling rule rather than the
market. The only way to tell is to build the alternatives and judge them all on
one protocol.

Detectors implemented here, every one restricted to data <= T:

  D1  ewma            the incumbent: EWMA of distances, percentile thresholds
  D2  jump            statistical jump model (see jump_model.py)
  D5  csd             critical slowing down — rolling lag-1 autocorrelation AND
                      variance both RISING, per Scheffer et al.'s early-warning
                      theory
  D6  acf_breakdown   the opposite prediction, from task_overview item 2:
                      autocorrelation FALLING signals a shift
  D7  velocity        first difference of mean k-nearest-analog distance
  D8  uncertainty     k-NN distance shrinking = locking into a new regime
  D9  absorption      Kritzman absorption ratio: share of state-variable
                      variance captured by the leading eigenvectors
  D10 turbulence      Mahalanobis distance of the state vector from its
                      trailing mean

D5 and D6 are the interesting pair: they make *opposite* sign predictions from
the same statistic, one from the ecology/complex-systems early-warning
literature and one from this project's own notes. Running both on one protocol
settles it.

Every detector emits a continuous score (higher = more transition-like), which
the protocol converts to binary states via an expanding-window percentile so no
detector gets an in-sample threshold advantage. They are then scored on:

  persistence     median episode length, flip rate  <- the binding constraint
  detection       recall against the 10 known crisis events, lag
  false positives share of calm months flagged
  economics       does conditioning the strategy on the detector do anything?
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import jump_model as jm

_CACHE = Path("cache")


# -----------------------------------------------------------------------------#
# Inputs
# -----------------------------------------------------------------------------#
def load_state() -> pd.DataFrame:
    return joblib.load(_CACHE / "df_winsorized.pkl")


def load_similarity(masked: bool = True, window: int = 1) -> pd.Series:
    name = (f"similarity_scores_window{window}.pkl" if masked
            else f"similarity_scores_unmasked_window{window}.pkl")
    return joblib.load(_CACHE / name)


def load_ewma() -> pd.DataFrame:
    return joblib.load(_CACHE / "ewma_regime_shifts.pkl")


def knn_distance_series(similarity: pd.Series, k: int = 10) -> pd.Series:
    """Mean distance to the k nearest eligible analogs, per month.

    This is the single most informative quantity the repo never computed: the
    EWMA collapses the whole distance vector to one number, discarding how close
    the *closest* months actually are.
    """
    out = {}
    for T, dists in similarity.items():
        d = pd.Series(dists).dropna()
        if len(d) >= k:
            out[T] = float(np.sort(d.values)[:k].mean())
    return pd.Series(out).sort_index()


# -----------------------------------------------------------------------------#
# Detector scores (higher = more transition-like)
# -----------------------------------------------------------------------------#
def d1_ewma(state: pd.DataFrame, similarity: pd.Series) -> pd.Series:
    return load_ewma()["mean"].dropna()


def d5_critical_slowing_down(state: pd.DataFrame, similarity: pd.Series,
                             window: int = 36) -> pd.Series:
    """Rising lag-1 autocorrelation AND rising variance (Scheffer et al.).

    Averaged across the seven state variables, then combined as the mean of the
    two standardised trends so both must move for the score to be high.
    """
    X = state.dropna()
    ac = X.rolling(window).apply(
        lambda w: pd.Series(w).autocorr(lag=1), raw=False
    ).mean(axis=1)
    var = X.rolling(window).var().mean(axis=1)
    # Trend over the last year of each statistic.
    ac_trend = ac.diff(12)
    var_trend = var.diff(12)
    z = lambda s: (s - s.expanding(60).mean()) / s.expanding(60).std()
    return (z(ac_trend) + z(var_trend)).dropna() / 2.0


def d6_acf_breakdown(state: pd.DataFrame, similarity: pd.Series,
                     window: int = 36) -> pd.Series:
    """task_overview item 2: FALLING autocorrelation signals a shift.

    Exactly the negation of the autocorrelation half of D5, so the two cannot
    both be right.
    """
    X = state.dropna()
    ac = X.rolling(window).apply(
        lambda w: pd.Series(w).autocorr(lag=1), raw=False
    ).mean(axis=1)
    return (-ac.diff(12)).dropna()


def d7_distance_velocity(state: pd.DataFrame, similarity: pd.Series,
                         k: int = 10) -> pd.Series:
    """Rate of change of the k-NN distance: how fast we are moving through
    regime space."""
    return knn_distance_series(similarity, k=k).diff().dropna()


def d8_uncertainty_reduction(state: pd.DataFrame, similarity: pd.Series,
                             k: int = 10) -> pd.Series:
    """Distance to nearest analogs *shrinking* = locking into a new regime.

    Scored as the negative change so that "high = transition-like" stays the
    convention across detectors.
    """
    return (-knn_distance_series(similarity, k=k).diff()).dropna()


def d9_absorption_ratio(state: pd.DataFrame, similarity: pd.Series,
                        window: int = 60, n_eig: Optional[int] = None) -> pd.Series:
    """Kritzman absorption ratio: variance share taken by the top eigenvectors.

    High = the state variables have become tightly coupled = fragile market.
    Default n_eig is one fifth of the rank, as in the original paper.
    """
    X = state.dropna()
    n_eig = n_eig or max(1, round(X.shape[1] / 5))
    out = {}
    for i in range(window, len(X)):
        w = X.iloc[i - window:i].values
        cov = np.cov(w, rowvar=False)
        eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
        total = eig.sum()
        if total > 0:
            out[X.index[i]] = float(eig[:n_eig].sum() / total)
    return pd.Series(out).sort_index()


def d10_turbulence(state: pd.DataFrame, similarity: pd.Series,
                   min_periods: int = 120) -> pd.Series:
    """Mahalanobis distance of the state vector from its expanding-window mean."""
    X = state.dropna()
    vals = X.values
    out = {}
    for i in range(min_periods, len(X)):
        hist = vals[:i]
        mu = hist.mean(axis=0)
        try:
            inv = np.linalg.pinv(np.cov(hist, rowvar=False))
        except np.linalg.LinAlgError:
            continue
        d = vals[i] - mu
        out[X.index[i]] = float(np.sqrt(max(d @ inv @ d, 0.0)))
    return pd.Series(out).sort_index()


CONTINUOUS_DETECTORS = {
    "D1_ewma": d1_ewma,
    "D5_critical_slowing_down": d5_critical_slowing_down,
    "D6_acf_breakdown": d6_acf_breakdown,
    "D7_distance_velocity": d7_distance_velocity,
    "D8_uncertainty_reduction": d8_uncertainty_reduction,
    "D9_absorption_ratio": d9_absorption_ratio,
    "D10_turbulence": d10_turbulence,
}


# -----------------------------------------------------------------------------#
# Score -> binary state, without an in-sample threshold
# -----------------------------------------------------------------------------#
def binarise(score: pd.Series, percentile: float = 0.75,
             min_periods: int = 60) -> pd.Series:
    """Flag months whose score exceeds an EXPANDING-window percentile.

    The incumbent labelling uses a full-sample quantile, which is look-ahead.
    Using an expanding percentile puts every detector on the same honest footing
    and is also the fix `task_overview` item 4.3 asks for.
    """
    s = score.dropna()
    thresh = s.expanding(min_periods).apply(
        lambda w: np.quantile(w[:-1], percentile) if len(w) > 1 else np.nan, raw=True
    )
    return (s > thresh).where(thresh.notna()).dropna().astype(int)


# -----------------------------------------------------------------------------#
# Scoring battery
# -----------------------------------------------------------------------------#
def known_events(cfg: dict) -> pd.DataFrame:
    ev_list = cfg.get("regime_shifts", {}).get("known_events", [])
    df = pd.DataFrame(ev_list)
    for c in ("shock_start", "shock_end"):
        df[c] = pd.to_datetime(df[c])
    return df


def detection_metrics(labels: pd.Series, events: pd.DataFrame,
                      window_months: int = 24,
                      buffer_months: int = 6) -> Dict[str, float]:
    """Recall against known crises, detection lag, and calm-month false positives."""
    lab = labels.dropna()
    detected, lags = 0, []
    for _, e in events.iterrows():
        lo, hi = e["shock_start"], e["shock_start"] + pd.DateOffset(months=window_months)
        win = lab[(lab.index >= lo) & (lab.index <= hi)]
        hits = win[win == 1]
        if not hits.empty:
            detected += 1
            lags.append((hits.index[0].to_period("M") - lo.to_period("M")).n)

    calm = lab.copy()
    for _, e in events.iterrows():
        lo = e["shock_start"] - pd.DateOffset(months=buffer_months)
        hi = e["shock_end"] + pd.DateOffset(months=buffer_months)
        calm = calm[(calm.index < lo) | (calm.index > hi)]

    return {
        "recall": detected / len(events) if len(events) else np.nan,
        "n_detected": detected,
        "n_events": len(events),
        "median_lag_months": float(np.median(lags)) if lags else np.nan,
        "false_positive_rate": float((calm == 1).mean()) if len(calm) else np.nan,
        "n_calm_months": int(len(calm)),
    }


def score_detector(name: str, labels: pd.Series, events: pd.DataFrame,
                   returns: Optional[pd.Series] = None) -> Dict[str, float]:
    """Persistence + detection + (optionally) economic value, in one row."""
    row: Dict[str, float] = {"detector": name}
    row.update(jm.episode_stats(labels))
    row.update(detection_metrics(labels, events))

    if returns is not None:
        r = returns.reindex(labels.index).dropna()
        lab = labels.reindex(r.index)
        on = r[lab == 1]
        off = r[lab == 0]
        row["sharpe_when_flagged"] = ev.annualised_sharpe(on)
        row["sharpe_when_calm"] = ev.annualised_sharpe(off)
        row["n_flagged"] = int((lab == 1).sum())
    return row
