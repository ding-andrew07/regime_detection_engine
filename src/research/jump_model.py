"""Statistical jump model — regime labels that actually persist.

Every Task 3 conclusion in this project is undermined by one number: the median
regime episode is **1.0 month** and onset/resolution labels flip 40% of the time.
That is not a property of markets; it comes from `regime_labels.py:85`, where the
phase rule keys off a raw one-month `mean_ewma.diff()`. A single wiggle above the
75th percentile flips the label. Downstream, 346 of 479 months land in the "0-6
month" age bucket, crisis episodes are too short for the left-tail test to have
power, and the resolution-only gate ends up trading 45 months out of 479.

The statistical jump model (Bemporad et al.; Nystrup, Kolm & Lindstrom; applied
to finance by Shu & Mulvey) fixes this at the source by making persistence part
of the objective rather than a post-hoc smoothing step:

    min over (theta, s)   sum_t  0.5*||x_t - theta_{s_t}||^2  +  lambda * sum_t 1{s_t != s_{t-1}}

The first term is ordinary k-means; the second charges `lambda` every time the
state sequence switches. lambda = 0 recovers k-means exactly (and its flicker);
large lambda collapses everything to one state. In between you get regimes that
only change when the data genuinely justify paying the switching cost.

Fitting alternates two exact steps until the labels stop moving:
  - given labels, each centroid is the mean of its assigned points;
  - given centroids, the optimal state *sequence* is found by dynamic
    programming in O(T*K^2) — not greedy assignment, which is what makes this
    different from smoothing k-means output after the fact.

`online_labels` is the honest version: parameters are refit on an expanding
window at a fixed interval, and the label for month T is inferred from data
through T only. No full-sample fitting touches anything used for evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------#
# Core fit
# -----------------------------------------------------------------------------#
def _viterbi_states(loss: np.ndarray, jump_penalty: float) -> np.ndarray:
    """Optimal state sequence given per-state losses and a switching penalty.

    loss : (T, K) array where loss[t, k] is the cost of assigning t to state k.
    Returns the sequence minimising total loss + jump_penalty * (#switches).
    """
    T, K = loss.shape
    V = np.empty((T, K), dtype=float)
    back = np.zeros((T, K), dtype=int)
    V[0] = loss[0]
    for t in range(1, T):
        # cost of arriving in k from j: V[t-1, j] + penalty if j != k
        prev = V[t - 1]
        stay = prev.copy()
        best_switch_val = prev.min() + jump_penalty
        best_switch_idx = int(prev.argmin())
        for k in range(K):
            if stay[k] <= best_switch_val:
                V[t, k] = loss[t, k] + stay[k]
                back[t, k] = k
            else:
                V[t, k] = loss[t, k] + best_switch_val
                back[t, k] = best_switch_idx
    states = np.empty(T, dtype=int)
    states[-1] = int(V[-1].argmin())
    for t in range(T - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]
    return states


def _objective(X: np.ndarray, centroids: np.ndarray, states: np.ndarray,
               jump_penalty: float) -> float:
    fit = 0.5 * float(((X - centroids[states]) ** 2).sum())
    switches = int((states[1:] != states[:-1]).sum())
    return fit + jump_penalty * switches


def fit_jump_model(
    X: np.ndarray,
    n_states: int = 2,
    jump_penalty: float = 50.0,
    n_init: int = 10,
    max_iter: int = 50,
    seed: int = 42,
) -> Dict[str, object]:
    """Coordinate descent with random restarts; keeps the best objective."""
    X = np.asarray(X, dtype=float)
    T, d = X.shape
    rng = np.random.default_rng(seed)
    best: Optional[Dict[str, object]] = None

    for _ in range(n_init):
        # k-means++-ish seeding: first centre at random, rest far from existing.
        idx = [int(rng.integers(0, T))]
        for _ in range(n_states - 1):
            dist = np.min(
                ((X[:, None, :] - X[idx][None, :, :]) ** 2).sum(-1), axis=1
            )
            probs = dist / dist.sum() if dist.sum() > 0 else np.full(T, 1 / T)
            idx.append(int(rng.choice(T, p=probs)))
        centroids = X[idx].copy()

        states = np.zeros(T, dtype=int)
        for _ in range(max_iter):
            loss = 0.5 * ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
            new_states = _viterbi_states(loss, jump_penalty)
            for k in range(n_states):
                mask = new_states == k
                if mask.any():
                    centroids[k] = X[mask].mean(axis=0)
            if np.array_equal(new_states, states):
                states = new_states
                break
            states = new_states

        obj = _objective(X, centroids, states, jump_penalty)
        if best is None or obj < best["objective"]:
            best = {"objective": obj, "states": states.copy(),
                    "centroids": centroids.copy()}
    return best


# -----------------------------------------------------------------------------#
# Ordering and online inference
# -----------------------------------------------------------------------------#
def order_states_by(centroids: np.ndarray, X: np.ndarray, states: np.ndarray,
                    key_col: int) -> np.ndarray:
    """Relabel states so 0 = lowest value on `key_col` (keeps labels comparable
    across refits, which otherwise permute arbitrarily)."""
    order = np.argsort(centroids[:, key_col])
    remap = np.empty(len(order), dtype=int)
    for new, old in enumerate(order):
        remap[old] = new
    return remap[states]


def online_labels(
    features: pd.DataFrame,
    n_states: int = 2,
    jump_penalty: float = 50.0,
    refit_every: int = 12,
    min_train: int = 120,
    key_col: Optional[str] = None,
    n_init: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Expanding-window labels: month T uses only data through T.

    Parameters are refit every `refit_every` months on all data available at
    that point; between refits the state sequence is re-inferred by dynamic
    programming with the centroids held fixed, which is the standard online
    procedure. The returned label for T is the last element of the sequence
    inferred using data up to T — never a smoothed full-sample label.
    """
    X_all = features.dropna()
    idx = X_all.index
    vals = X_all.values
    key_idx = list(X_all.columns).index(key_col) if key_col else 0

    out = pd.Series(index=idx, dtype=float)
    centroids: Optional[np.ndarray] = None
    mu = sd = None

    for t in range(min_train, len(idx)):
        if centroids is None or (t - min_train) % refit_every == 0:
            train = vals[: t + 1]
            mu, sd = train.mean(axis=0), train.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            fit = fit_jump_model((train - mu) / sd, n_states=n_states,
                                 jump_penalty=jump_penalty, n_init=n_init, seed=seed)
            centroids = fit["centroids"]
            order = np.argsort(centroids[:, key_idx])
            centroids = centroids[order]

        Z = (vals[: t + 1] - mu) / sd
        loss = 0.5 * ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
        seq = _viterbi_states(loss, jump_penalty)
        out.iloc[t] = int(seq[-1])

    return out.dropna().astype(int)


# -----------------------------------------------------------------------------#
# Persistence diagnostics
# -----------------------------------------------------------------------------#
def episode_stats(labels: pd.Series) -> Dict[str, float]:
    """The metrics that decide whether a label series is usable for Task 3."""
    lab = labels.dropna()
    if lab.empty:
        return {}
    changes = (lab != lab.shift()).fillna(True)
    episode_id = changes.cumsum()
    lengths = lab.groupby(episode_id).size()
    return {
        "n_months": int(len(lab)),
        "n_episodes": int(len(lengths)),
        "median_episode_months": float(lengths.median()),
        "mean_episode_months": float(lengths.mean()),
        "max_episode_months": int(lengths.max()),
        "flip_rate": float(changes.iloc[1:].mean()),
        "pct_in_state_1": float((lab == lab.max()).mean()),
    }


def sweep_jump_penalty(
    features: pd.DataFrame,
    penalties: List[float],
    n_states: int = 2,
    key_col: Optional[str] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """How persistence responds to lambda — the knob the EWMA rule does not have."""
    X = features.dropna()
    mu, sd = X.values.mean(axis=0), X.values.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X.values - mu) / sd
    key_idx = list(X.columns).index(key_col) if key_col else 0

    rows = []
    for lam in penalties:
        fit = fit_jump_model(Z, n_states=n_states, jump_penalty=lam, n_init=10, seed=seed)
        states = order_states_by(fit["centroids"], Z, fit["states"], key_idx)
        lab = pd.Series(states, index=X.index)
        rows.append({"jump_penalty": lam, **episode_stats(lab)})
    return pd.DataFrame(rows)
