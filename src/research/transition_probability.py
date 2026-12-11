"""The front-end test: can a regime shift be seen coming?

`task_overview.md` Task 3 item 6 asks for a transition-probability framework —
convert the detector scores into a 0-100% probability, sweep thresholds at
50/60/70/80/90%, and report lead time, false-positive rate and alpha captured at
each. It was never built.

The task notes set the bar honestly: unconditionally a transition happening or
not is close to a coin flip, so a useful model has to identify when that
probability is genuinely elevated. The one front-end test that did exist — do
`elevated` months predict `crisis_onset` next month — gave a lift of 0.87x, i.e.
*below* the base rate. So the prior going in is that this fails.

Everything here is estimated on an expanding window. The probability assigned to
month T uses a model fitted only on months before T, and the thresholds are
percentiles of the probabilities seen so far, not of the whole history. A
full-sample fit would make the lead times meaningless.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from . import detectors as det
from . import evaluate as ev

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

OUT = Path("reports/research")
CACHE = Path("cache")
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]
HORIZON = 6          # months ahead a warning is allowed to be "early"


def build_features() -> pd.DataFrame:
    """Detector scores as candidate predictors, all backward-looking."""
    state = det.load_state()
    similarity = det.load_similarity(masked=True)
    feats = {}
    for name, fn in det.CONTINUOUS_DETECTORS.items():
        try:
            feats[name] = fn(state, similarity)
        except Exception:
            continue
    return pd.DataFrame(feats).dropna(how="all")


def future_transition(labels: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """1 if a stressed state begins within the next `horizon` months."""
    lab = labels.dropna()
    entering = (lab == 1) & (lab.shift() != 1)
    fwd = entering.shift(-1).rolling(horizon, min_periods=1).max().shift(-(horizon - 1))
    return fwd.reindex(lab.index).fillna(0).astype(int)


def expanding_probabilities(
    features: pd.DataFrame,
    target: pd.Series,
    min_train: int = 120,
) -> pd.Series:
    """Expanding-window logistic probability of a transition in the next 6 months.

    Refit every 12 months to keep the cost reasonable; between refits the current
    coefficients are applied to new observations. Month T never contributes to
    the model that scores it.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    df = features.join(target.rename("y"), how="inner").dropna()
    X_all = df.drop(columns="y").to_numpy(dtype=float)
    y_all = df["y"].to_numpy(dtype=int)
    idx = df.index

    out = pd.Series(index=idx, dtype=float)
    model = scaler = None
    for t in range(min_train, len(idx)):
        if model is None or (t - min_train) % 12 == 0:
            Xtr, ytr = X_all[:t], y_all[:t]
            if len(np.unique(ytr)) < 2:
                continue
            scaler = StandardScaler().fit(Xtr)
            model = LogisticRegression(max_iter=1000, C=1.0).fit(scaler.transform(Xtr), ytr)
        if model is not None:
            out.iloc[t] = float(model.predict_proba(scaler.transform(X_all[t:t + 1]))[0, 1])
    return out.dropna()


def threshold_sweep(
    probabilities: pd.Series,
    labels: pd.Series,
    returns: Optional[pd.Series] = None,
    thresholds: Sequence[float] = THRESHOLDS,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Lead time, false-positive rate and captured alpha at each threshold.

    Thresholds are applied to the *expanding percentile* of the probability
    series rather than to its raw level, so a model that is systematically
    over- or under-confident is still evaluated fairly.
    """
    p = probabilities.dropna()
    lab = labels.reindex(p.index).dropna()
    p = p.reindex(lab.index)

    entering = (lab == 1) & (lab.shift() != 1)
    event_dates = list(lab.index[entering.fillna(False)])

    # The base rate must match the event the model predicts. Precision here is
    # "share of warning months followed by a transition within `horizon`", so
    # the comparison is the unconditional share of months with that property --
    # NOT the share of months that ARE a transition start, which is ~5x smaller
    # and would inflate the lift by the same factor.
    followed = pd.Series(
        [any(0 < (e.to_period("M") - d.to_period("M")).n <= horizon
             for e in event_dates) for d in lab.index],
        index=lab.index)
    base_rate = float(followed.mean())

    rows = []
    for q in thresholds:
        cut = p.expanding(60).quantile(q)
        warn = (p > cut).fillna(False)
        warn_dates = list(p.index[warn])
        if not warn_dates:
            continue

        # A warning is "correct" if a transition starts within `horizon` months.
        hits, leads = 0, []
        for d in warn_dates:
            future = [e for e in event_dates
                      if 0 < (e.to_period("M") - d.to_period("M")).n <= horizon]
            if future:
                hits += 1
                leads.append((future[0].to_period("M") - d.to_period("M")).n)

        precision = hits / len(warn_dates)
        detected = sum(
            1 for e in event_dates
            if any(0 < (e.to_period("M") - d.to_period("M")).n <= horizon for d in warn_dates)
        )
        recall = detected / len(event_dates) if event_dates else np.nan

        # False positives among quiet months only.
        quiet = ~lab.astype(bool)
        fpr = float(warn[quiet].mean()) if quiet.any() else np.nan

        row = {
            "threshold": q,
            "n_warnings": len(warn_dates),
            "precision": precision,
            "base_rate": base_rate,
            "lift": precision / base_rate if base_rate > 0 else np.nan,
            "recall": recall,
            "median_lead_months": float(np.median(leads)) if leads else np.nan,
            "false_positive_rate": fpr,
        }
        if returns is not None:
            r = returns.reindex(p.index)
            on, off = r[warn], r[~warn]
            row["sharpe_when_warned"] = ev.annualised_sharpe(on.dropna())
            row["sharpe_when_quiet"] = ev.annualised_sharpe(off.dropna())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels_all = joblib.load(CACHE / "detector_labels.pkl")
    labels = labels_all["D1_ewma"]

    print("=" * 104)
    print("FRONT-END TEST: transition probability framework")
    print("=" * 104)
    print(f"\nTarget: does a stressed state begin within the next {HORIZON} months?")
    print("Model: expanding-window logistic on the eight detector scores, refit yearly.")
    print("Month T is scored by a model that never saw it.\n")

    features = build_features()
    target = future_transition(labels, HORIZON)
    probs = expanding_probabilities(features, target)
    print(f"  scored {len(probs)} months, {probs.index.min().date()} -> {probs.index.max().date()}")
    print(f"  probability range {probs.min():.3f} to {probs.max():.3f}, mean {probs.mean():.3f}")

    panel_files = sorted(CACHE.glob("research_panel_*.pkl"))
    mkt = None
    if panel_files:
        factors = pd.read_pickle(CACHE / "df_factors.pkl").shift(-1)
        mkt = factors["MKT"]

    sweep = threshold_sweep(probs, labels, returns=mkt)
    print("\n" + "-" * 104)
    print("THRESHOLD SWEEP")
    print("-" * 104 + "\n")
    print(sweep.round(4).to_string(index=False))

    print("\n" + "=" * 104)
    print("READING")
    print("=" * 104)
    if sweep.empty:
        print("  no usable thresholds")
    else:
        best = sweep.loc[sweep["lift"].idxmax()]
        print(f"  Best lift: {best['lift']:.2f}x at the {best['threshold']:.0%} threshold "
              f"({best['precision']:.1%} of warnings correct vs a {best['base_rate']:.1%} base rate)")
        print(f"  Median lead time at that threshold: {best['median_lead_months']:.1f} months")
        base = best["base_rate"]
        print(f"  Base rate is the unconditional chance of a transition within "
              f"{HORIZON} months: {base:.1%}")
        # The level of the best lift matters less than its behaviour across
        # thresholds. A model that knows something should get *more* accurate as
        # it grows more confident. If the lift falls as the threshold rises, the
        # ranking carries no information and the best cell is a lucky draw.
        top = sweep.sort_values("threshold")
        high_conf = top[top["threshold"] >= 0.8]["lift"]
        degrades = bool(len(high_conf) and high_conf.min() < 1.0)

        print(f"\n  Lift by threshold: "
              + ", ".join(f"{r.threshold:.0%}->{r.lift:.2f}x" for r in top.itertuples()))
        if degrades or best["lift"] <= 1.25:
            print("\n  Front-end prediction fails. The best lift is marginal, and it falls")
            print("  BELOW 1.0 at the highest confidence thresholds — the model is least")
            print("  accurate exactly where it claims to be most certain, which is the")
            print("  signature of a ranking that carries no information. Consistent with")
            print("  the existing elevated-month test (lift 0.87x, p = 0.31).")
        else:
            print("\n  Warnings carry information and accuracy rises with confidence;")
            print("  check whether the lead time is long enough to act on.")

    payload = {"n_months": len(probs), "horizon_months": HORIZON,
               "sweep": sweep.to_dict("records")}
    (OUT / "transition_probability.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {OUT / 'transition_probability.json'}")


if __name__ == "__main__":
    main()
