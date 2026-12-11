"""Run the Wave 1 detector horse race and print the comparison tables."""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
import yaml

from . import detectors as det
from . import jump_model as jm
from . import panel as pnl

warnings.filterwarnings("ignore")
pd.set_option("display.width", 240)


def main() -> None:
    cfg = yaml.safe_load(open("config.yaml", "r", encoding="utf-8"))
    state = det.load_state()
    similarity = det.load_similarity(masked=True)
    events = det.known_events(cfg)

    panel = pnl.load_panel()
    spread = panel["returns"]["Q1_minus_Q5"].dropna()

    print("=" * 108)
    print("WAVE 1 — REGIME DETECTOR HORSE RACE")
    print("=" * 108)

    # ---------------------------------------------------------------- jump model
    print("\n" + "-" * 108)
    print("D2  STATISTICAL JUMP MODEL — how the jump penalty buys persistence")
    print("-" * 108)
    print("\nFull-sample fit on the 7 state variables (descriptive: shows the lambda knob):\n")
    sweep = jm.sweep_jump_penalty(
        state, penalties=[0.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0],
        n_states=2, key_col="Volatility",
    )
    print(sweep.round(3).to_string(index=False))
    print("\n  lambda = 0 IS k-means. Note its episode length — that is the flicker")
    print("  problem, and it is what the incumbent EWMA rule effectively has.")

    # ---------------------------------------------------------------- all detectors
    print("\n" + "-" * 108)
    print("ALL DETECTORS — expanding-window threshold, no in-sample tuning")
    print("-" * 108)

    label_sets = {}
    for name, fn in det.CONTINUOUS_DETECTORS.items():
        try:
            score = fn(state, similarity)
            label_sets[name] = det.binarise(score, percentile=0.75)
        except Exception as exc:  # keep the race going if one detector fails
            print(f"  !! {name} failed: {type(exc).__name__}: {exc}")

    print("\nD2 jump model, online (expanding refit every 12 months):")
    jump_lab = jm.online_labels(
        state, n_states=2, jump_penalty=50.0, refit_every=12,
        min_train=120, key_col="Volatility",
    )
    label_sets["D2_jump_model"] = jump_lab
    print(f"  {len(jump_lab)} months labelled, "
          f"{jump_lab.index.min().date()} -> {jump_lab.index.max().date()}")

    rows = [det.score_detector(n, l, events, returns=spread)
            for n, l in sorted(label_sets.items())]
    table = pd.DataFrame(rows)

    print("\n\nPERSISTENCE  (the binding constraint on every Task 3 result)\n")
    print(table[["detector", "n_months", "n_episodes", "median_episode_months",
                 "mean_episode_months", "max_episode_months", "flip_rate"]]
          .sort_values("median_episode_months", ascending=False)
          .round(3).to_string(index=False))

    print("\n\nDETECTION QUALITY  (vs the 10 configured crisis events)\n")
    print(table[["detector", "recall", "n_detected", "median_lag_months",
                 "false_positive_rate", "n_calm_months"]]
          .sort_values("recall", ascending=False)
          .round(3).to_string(index=False))

    print("\n\nECONOMIC READ  (Q1-Q5 Sharpe conditioned on the detector's state)\n")
    print(table[["detector", "n_flagged", "sharpe_when_flagged", "sharpe_when_calm"]]
          .sort_values("sharpe_when_flagged", ascending=False)
          .round(3).to_string(index=False))

    # ------------------------------------------------- the D5 vs D6 hypothesis clash
    print("\n" + "=" * 108)
    print("D5 vs D6 — CRITICAL SLOWING DOWN vs AUTOCORRELATION BREAKDOWN")
    print("Opposite sign predictions from the same statistic. Both cannot be right.")
    print("=" * 108 + "\n")

    clash = table[table["detector"].isin(
        ["D5_critical_slowing_down", "D6_acf_breakdown"])]
    print(clash[["detector", "recall", "median_lag_months", "false_positive_rate",
                 "median_episode_months"]].round(3).to_string(index=False))

    # Lead-lag: does either score rise BEFORE a shock start?
    print("\nMean detector score in the 6 months before each shock start,")
    print("standardised (positive = elevated ahead of the event):\n")
    lead_rows = []
    for name in ["D5_critical_slowing_down", "D6_acf_breakdown",
                 "D10_turbulence", "D9_absorption_ratio"]:
        fn = det.CONTINUOUS_DETECTORS[name]
        s = fn(state, similarity).dropna()
        z = (s - s.expanding(60).mean()) / s.expanding(60).std()
        pre = []
        for _, e in events.iterrows():
            lo = e["shock_start"] - pd.DateOffset(months=6)
            w = z[(z.index >= lo) & (z.index < e["shock_start"])]
            if not w.empty:
                pre.append(w.mean())
        lead_rows.append({"detector": name,
                          "mean_z_6mo_before_shock": float(np.mean(pre)) if pre else np.nan,
                          "n_events_covered": len(pre)})
    print(pd.DataFrame(lead_rows).round(3).to_string(index=False))

    joblib.dump(label_sets, "cache/detector_labels.pkl", compress=3)
    print("\n\nSaved detector labels to cache/detector_labels.pkl")


if __name__ == "__main__":
    main()
