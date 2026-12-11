"""The decisive test: can the headline result be reproduced with no analog information?

S1 showed the Q1-Q5 spread is 67% static tilt with an insignificant timing
component. S2 showed no conditional skill on any of five quality axes. Both are
statements about decompositions and regressions.

This module makes the same point in the most direct way available: rebuild the
strategy with the analog information *destroyed* but the exposure profile kept,
and see whether the headline Sharpe survives. If it does, then "similar periods
predict factor returns" is not what produces the result.

Two placebos, because they falsify different things.

  tilt-matched      Each (bucket, factor) draws an IID +/-1 signal with the same
                    long-probability as the real signal, independent of which
                    months were selected as analogs. Keeps the average exposure,
                    destroys all timing. If the real Sharpe sits inside this
                    distribution, the result is pure static tilt.

  block-permuted    Takes the *actual* signal series and permutes it in blocks,
                    preserving each factor's long-rate AND its persistence
                    (signals run in long streaks), while decoupling it from the
                    returns it was meant to forecast. This is the stricter test:
                    it isolates the alignment between signal and outcome, which
                    is the only thing forecasting skill could mean.

The block permutation matters. The real signals are extremely persistent — MOM
is long in all 479 months — so an IID placebo would have the wrong
autocorrelation and hence the wrong volatility for the spread. Permuting blocks
keeps the serial structure intact.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl


def _signal_and_return_matrices(panel: Dict, quintile: int):
    """(signals, returns) as aligned (months x factors) arrays for one bucket."""
    w = pnl.wide(panel, quintile=quintile)
    factors = panel["factor_names"]
    S = w[[f"sig_{f}" for f in factors]].to_numpy(dtype=float)
    R = w[[f"real_{f}" for f in factors]].to_numpy(dtype=float)
    return S, R, w.index


def _portfolio_returns(S: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Engine arithmetic: mean of signal x factor return across factors."""
    return np.nansum(S * R, axis=1) / S.shape[1]


def observed_sharpes(panel: Dict) -> Dict[str, float]:
    n_buckets = panel["params"]["n_buckets"]
    S1, R1, idx = _signal_and_return_matrices(panel, 1)
    SN, RN, _ = _signal_and_return_matrices(panel, n_buckets)
    q1 = pd.Series(_portfolio_returns(S1, R1), index=idx)
    qn = pd.Series(_portfolio_returns(SN, RN), index=idx)
    return {
        "Q1": ev.annualised_sharpe(q1),
        f"Q{n_buckets}": ev.annualised_sharpe(qn),
        f"Q1_minus_Q{n_buckets}": ev.annualised_sharpe(q1 - qn),
    }


# -----------------------------------------------------------------------------#
# Placebo 1: tilt-matched IID signals
# -----------------------------------------------------------------------------#
def tilt_matched_placebo(
    panel: Dict, n_sims: int = 2_000, seed: int = 42
) -> pd.DataFrame:
    """Redraw signals IID at each (bucket, factor)'s observed long-rate."""
    n_buckets = panel["params"]["n_buckets"]
    rng = np.random.default_rng(seed)

    mats = {q: _signal_and_return_matrices(panel, q) for q in (1, n_buckets)}
    p_long = {q: np.nanmean(mats[q][0] > 0, axis=0) for q in mats}

    rows = []
    for _ in range(n_sims):
        sims = {}
        for q, (S, R, idx) in mats.items():
            draw = (rng.random(S.shape) < p_long[q]).astype(float) * 2 - 1
            sims[q] = pd.Series(_portfolio_returns(draw, R), index=idx)
        spread = sims[1] - sims[n_buckets]
        rows.append({
            "Q1": ev.annualised_sharpe(sims[1]),
            f"Q{n_buckets}": ev.annualised_sharpe(sims[n_buckets]),
            f"Q1_minus_Q{n_buckets}": ev.annualised_sharpe(spread),
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------#
# Placebo 2: block-permuted real signals
# -----------------------------------------------------------------------------#
def _block_permute(S: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Cut each factor's signal column into blocks and reorder them."""
    n = S.shape[0]
    n_blocks = int(np.ceil(n / block))
    out = np.empty_like(S)
    for j in range(S.shape[1]):
        col = S[:, j]
        blocks = [col[i * block:(i + 1) * block] for i in range(n_blocks)]
        order = rng.permutation(n_blocks)
        out[:, j] = np.concatenate([blocks[k] for k in order])[:n]
    return out


def block_permuted_placebo(
    panel: Dict, n_sims: int = 2_000, block: int = 24, seed: int = 42
) -> pd.DataFrame:
    """Keep the real signals and their persistence; destroy signal/return alignment."""
    n_buckets = panel["params"]["n_buckets"]
    rng = np.random.default_rng(seed)
    mats = {q: _signal_and_return_matrices(panel, q) for q in (1, n_buckets)}

    rows = []
    for _ in range(n_sims):
        sims = {}
        for q, (S, R, idx) in mats.items():
            sims[q] = pd.Series(
                _portfolio_returns(_block_permute(S, block, rng), R), index=idx
            )
        spread = sims[1] - sims[n_buckets]
        rows.append({
            "Q1": ev.annualised_sharpe(sims[1]),
            f"Q{n_buckets}": ev.annualised_sharpe(sims[n_buckets]),
            f"Q1_minus_Q{n_buckets}": ev.annualised_sharpe(spread),
        })
    return pd.DataFrame(rows)


def summarise(observed: Dict[str, float], sims: pd.DataFrame, label: str) -> pd.DataFrame:
    """Where does the real result sit inside the placebo distribution?"""
    rows = []
    for col in sims.columns:
        d = sims[col].dropna().values
        obs = observed[col]
        rows.append({
            "placebo": label,
            "series": col,
            "observed_sharpe": obs,
            "placebo_mean": float(d.mean()),
            "placebo_p5": float(np.quantile(d, 0.05)),
            "placebo_p95": float(np.quantile(d, 0.95)),
            "pct_of_placebos_below_observed": float((d < obs).mean()),
            "p_value_one_sided": float((d >= obs).mean()),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 220)

    p = pnl.load_panel()
    obs = observed_sharpes(p)

    print("=" * 96)
    print("DECISIVE TEST — can the headline result survive destroying analog information?")
    print("=" * 96)
    print("\nObserved (real strategy):")
    for k, v in obs.items():
        print(f"  {k:16s} Sharpe {v:+.4f}")

    print("\nPer-factor long-rate by bucket (what the tilt placebo preserves):\n")
    factors = p["factor_names"]
    rate_rows = []
    for q in (1, 5):
        S, _, _ = _signal_and_return_matrices(p, q)
        rate_rows.append({"bucket": f"Q{q}",
                          **{f: f"{r:.1%}" for f, r in zip(factors, np.nanmean(S > 0, axis=0))}})
    print(pd.DataFrame(rate_rows).to_string(index=False))

    print("\n" + "-" * 96)
    print("PLACEBO 1 — tilt-matched IID signals (same long-rate, zero timing)")
    print("-" * 96 + "\n")
    s1 = tilt_matched_placebo(p, n_sims=2000)
    print(summarise(obs, s1, "tilt-matched").round(4).to_string(index=False))

    print("\n" + "-" * 96)
    print("PLACEBO 2 — block-permuted real signals (same long-rate AND persistence)")
    print("-" * 96 + "\n")
    s2 = block_permuted_placebo(p, n_sims=2000, block=24)
    print(summarise(obs, s2, "block-permuted").round(4).to_string(index=False))

    print("\n" + "=" * 96)
    print("READING: p_value_one_sided is the share of placebos matching or beating the")
    print("real strategy. Large p means the real result is NOT distinguishable from one")
    print("built with the analog information destroyed.")
    print("=" * 96)
