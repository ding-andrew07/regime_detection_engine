"""Which factors earn what in which regime — and can you trade it?

This is `task_overview.md` item 3.2.3, the one flagged in red: *find out what
positions to take in which securities depending on the regime label*. It is a
different question from the rest of this study. Everything else asks whether the
analog method **forecasts**; this asks whether the six factors earn different
premia in different regimes, which does not require the analogs to forecast
anything at all.

There is an angle here that is genuinely not in the literature. The standard
regime/factor results condition on the *level* of macro variables — inflation
high or low, growth accelerating or not — and find that value and size prefer
rising inflation while momentum and quality prefer falling. The regimes in this
project are built from something else entirely: the **distance** of the current
macro state from its own history. They measure novelty, not direction. So the
question this framework can ask, and the inflation-conditioned literature cannot,
is:

    do equity factors behave differently when the macro environment is
    unprecedented, as opposed to when it merely has a particular sign?

Two design decisions matter more than anything else here.

**The null is the factor's own premium, not zero.** All six factors have positive
unconditional means, so testing "is HML's return in crisis months different from
zero" would find significance almost everywhere and prove nothing. Every test
below asks whether a factor's return *in a regime* differs from that same
factor's *unconditional* return.

**24 cells is a lot of tests.** Four regimes times six factors, with as few as 44
months in the smallest regime. Holm correction is applied across the whole family,
and any allocation rule is fitted on 1985-2009 and evaluated once on 2010-2024.
Without both, this analysis would find something whether or not anything is there.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import panel as pnl

warnings.filterwarnings("ignore")
pd.set_option("display.width", 240)

OUT = Path("reports/research")
CACHE = Path("cache")
SPLIT = "2010-01-01"          # design / hold-out boundary
FACTORS = ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"]


# -----------------------------------------------------------------------------#
# Inputs
# -----------------------------------------------------------------------------#
def load_factors() -> pd.DataFrame:
    """Factor returns with the engine's -1 shift: row T is the T -> T+1 return."""
    return pd.read_pickle(CACHE / "df_factors.pkl").shift(-1).dropna(how="all")


def load_phase_labels(expanding: bool = True) -> pd.Series:
    """Four-phase EWMA labels, on expanding thresholds so nothing peeks."""
    import sys
    src = Path(__file__).resolve().parent.parent
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from regime_shifts.regime_labels import label_regimes, load_ewma_regime_shifts

    ewma = load_ewma_regime_shifts()
    return label_regimes(ewma, method="phase",
                         low_threshold_percentile=0.40,
                         high_threshold_percentile=0.75,
                         expanding=expanding, verbose=False).dropna()


def load_jump_labels() -> Optional[pd.Series]:
    """Jump-model states — persistent labels, as a robustness check."""
    path = CACHE / "detector_labels.pkl"
    if not path.exists():
        return None
    labels = joblib.load(path).get("D2_jump_model")
    if labels is None:
        return None
    return labels.map({0: "calm", 1: "stressed"}).dropna()


# -----------------------------------------------------------------------------#
# The 24-cell table
# -----------------------------------------------------------------------------#
def factor_regime_table(
    factors: pd.DataFrame,
    labels: pd.Series,
    n_boot: int = 4_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Per (regime, factor): mean return, and how far it sits from the factor's own mean.

    The bootstrap resamples the paired (returns, label) series with the
    stationary block bootstrap, so the factor autocorrelation and the run
    structure of the labels both survive. The statistic is the *difference*
    between the in-regime mean and the unconditional mean, which is what
    isolates a regime effect from the premium.
    """
    df = factors.join(labels.rename("regime"), how="inner").dropna(subset=["regime"])
    regimes = [r for r in ["stable", "elevated", "crisis_onset", "resolution",
                           "calm", "stressed"] if r in set(df["regime"])]

    rng = np.random.default_rng(seed)
    lab = df["regime"].to_numpy()
    n = len(df)

    # One shared set of resample paths keeps the 24 cells comparable.
    paths = [ev.stationary_bootstrap_indices(n, 12.0, rng) for _ in range(n_boot)]

    rows = []
    for f in FACTORS:
        if f not in df.columns:
            continue
        r = df[f].to_numpy(dtype=float)
        uncond = float(np.nanmean(r))
        for regime in regimes:
            mask = lab == regime
            if mask.sum() < 6:
                continue
            observed = float(np.nanmean(r[mask]) - uncond)
            boot = np.empty(len(paths), dtype=float)
            for i, idx in enumerate(paths):
                rb, lb = r[idx], lab[idx]
                m = lb == regime
                boot[i] = (np.nanmean(rb[m]) - np.nanmean(rb)) if m.sum() else np.nan
            boot = boot[np.isfinite(boot)]
            p = float(2 * min((boot <= 0).mean(), (boot >= 0).mean())) if boot.size else np.nan
            rows.append({
                "factor": f,
                "regime": regime,
                "n_months": int(mask.sum()),
                "mean_pct": float(np.nanmean(r[mask]) * 100),
                "uncond_pct": uncond * 100,
                "excess_pct": observed * 100,
                "ci_low_pct": float(np.quantile(boot, 0.025) * 100) if boot.size else np.nan,
                "ci_high_pct": float(np.quantile(boot, 0.975) * 100) if boot.size else np.nan,
                "p_raw": p,
            })

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    keys = table["factor"] + " in " + table["regime"]
    holm = ev.holm_correct(dict(zip(keys, table["p_raw"])))
    # holm_correct also emits p_raw; drop it so the merge does not collide.
    holm = holm.drop(columns=["p_raw"]).rename(columns={"test": "cell"})
    table["cell"] = keys.values
    return table.merge(holm, on="cell", how="left")


# -----------------------------------------------------------------------------#
# Joint test: is there any regime x factor structure at all?
# -----------------------------------------------------------------------------#
def joint_interaction_test(
    factors: pd.DataFrame,
    labels: pd.Series,
    n_perm: int = 2_000,
    block: int = 12,
    seed: int = 42,
) -> Dict[str, float]:
    """Is there ANY regime x factor structure, asking once rather than 24 times?

    A regression with factor fixed effects, regime dummies and every interaction
    is rank-deficient here — the regime main effect is the sum of its own
    interactions — and statsmodels duly returns an F of 0.0 with p = 1.0, which
    looks like a decisive null but is simply an uninformative test. A permutation
    test avoids the problem entirely and needs no distributional assumption.

    Statistic: sum over cells of n_cell * (in-regime mean - factor mean)^2, i.e.
    how far the whole 24-cell surface departs from "no regime effect anywhere".

    Null: the regime labels carry no information about factor returns. Generated
    by permuting the label series **in blocks**, which preserves the run
    structure of the regimes — labels arrive in stretches, and shuffling them
    month-by-month would make the null far too easy to beat.
    """
    df = factors.join(labels.rename("regime"), how="inner").dropna(subset=["regime"])
    cols = [f for f in FACTORS if f in df.columns]
    R = df[cols].to_numpy(dtype=float)
    lab = df["regime"].to_numpy()
    regimes = sorted(set(lab))
    n = len(df)

    def statistic(labels_arr: np.ndarray) -> float:
        total = 0.0
        for j in range(R.shape[1]):
            col = R[:, j]
            uncond = np.nanmean(col)
            for regime in regimes:
                m = labels_arr == regime
                k = int(m.sum())
                if k < 6:
                    continue
                total += k * (np.nanmean(col[m]) - uncond) ** 2
        return float(total)

    observed = statistic(lab)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        blocks = [lab[b * block:(b + 1) * block] for b in range(n_blocks)]
        order = rng.permutation(n_blocks)
        null[i] = statistic(np.concatenate([blocks[k] for k in order])[:n])

    return {
        "n_obs": int(n * len(cols)),
        "n_months": n,
        "n_cells": len([1 for r in regimes]) * len(cols),
        "observed_statistic": observed,
        "null_median": float(np.median(null)),
        "null_p95": float(np.quantile(null, 0.95)),
        "p_permutation": float((null >= observed).mean()),
        "n_permutations": n_perm,
    }


# -----------------------------------------------------------------------------#
# Does it trade? Fit on the design period, evaluate once out of sample.
# -----------------------------------------------------------------------------#
def regime_conditional_strategy(
    factors: pd.DataFrame,
    labels: pd.Series,
    split: str = SPLIT,
    top_k: int = 3,
) -> Dict[str, object]:
    """Hold the `top_k` factors that did best in the current regime, in-sample.

    Weights come only from the design period, and the regime label at month T is
    known at T, so this is implementable. The comparison is against equal weight
    on all six factors over the identical months — the honest benchmark, since
    the strategy is a reweighting of the same universe.
    """
    df = factors.join(labels.rename("regime"), how="inner").dropna(subset=["regime"])
    cut = pd.Timestamp(split)
    design, holdout = df[df.index < cut], df[df.index >= cut]
    cols = [f for f in FACTORS if f in df.columns]

    # Rank factors within each regime using design-period data only.
    ranking = {r: grp[cols].mean().sort_values(ascending=False).index.tolist()
               for r, grp in design.groupby("regime")}
    fallback = design[cols].mean().sort_values(ascending=False).index.tolist()

    def run(block: pd.DataFrame) -> pd.Series:
        out = []
        for t, row in block.iterrows():
            chosen = ranking.get(row["regime"], fallback)[:top_k]
            out.append(float(np.nanmean([row[c] for c in chosen])))
        return pd.Series(out, index=block.index)

    result: Dict[str, object] = {"ranking": ranking, "top_k": top_k, "split": split}
    for name, block in [("design", design), ("holdout", holdout)]:
        if block.empty:
            continue
        strat = run(block)
        bench = block[cols].mean(axis=1)
        result[name] = {
            "n_months": len(block),
            "strategy_sharpe": ev.annualised_sharpe(strat),
            "benchmark_sharpe": ev.annualised_sharpe(bench),
            "diff": ev.annualised_sharpe(strat) - ev.annualised_sharpe(bench),
            "boot": ev.bootstrap_sharpe_diff_ci(strat, bench, n_boot=4000),
        }
    return result


# -----------------------------------------------------------------------------#
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    factors = load_factors()
    results: Dict[str, object] = {}

    for label_name, labels in [("EWMA phase (expanding thresholds)", load_phase_labels()),
                               ("Jump model (persistent)", load_jump_labels())]:
        if labels is None:
            continue
        print("=" * 108)
        print(f"REGIME-CONDITIONAL FACTOR PERFORMANCE — {label_name}")
        print("=" * 108)

        table = factor_regime_table(factors, labels)
        if table.empty:
            print("  no usable cells")
            continue

        print("\nExcess return vs each factor's OWN unconditional mean (%/month).")
        print("Testing against zero would be meaningless here — every factor has a positive premium.\n")
        show = table[["factor", "regime", "n_months", "mean_pct", "uncond_pct",
                      "excess_pct", "ci_low_pct", "ci_high_pct", "p_raw", "p_holm", "reject"]]
        print(show.round(4).to_string(index=False))

        n_sig = int(table["reject"].sum())
        print(f"\n  Cells surviving Holm correction across {len(table)} tests: {n_sig}")
        if n_sig:
            print(table[table["reject"]][["factor", "regime", "excess_pct",
                                          "p_raw", "p_holm"]].round(4).to_string(index=False))

        print("\n" + "-" * 108)
        print("JOINT TEST — is there ANY regime x factor structure? (block permutation)")
        print("-" * 108)
        joint = joint_interaction_test(factors, labels)
        for k, v in joint.items():
            print(f"  {k:22s} {v:.6f}" if isinstance(v, float) else f"  {k:22s} {v}")

        print("\n" + "-" * 108)
        print(f"DOES IT TRADE?  weights fitted pre-{SPLIT[:4]}, evaluated once after")
        print("-" * 108)
        strat = regime_conditional_strategy(factors, labels)
        print("\n  Best factors per regime, from the design period only:")
        for r, order in strat["ranking"].items():
            print(f"    {r:14s} {', '.join(order[:strat['top_k']])}")
        for period in ("design", "holdout"):
            if period not in strat:
                continue
            s = strat[period]
            print(f"\n  {period:8s} n={s['n_months']:3d}  "
                  f"strategy {s['strategy_sharpe']:+.3f}  "
                  f"equal-weight {s['benchmark_sharpe']:+.3f}  "
                  f"diff {s['diff']:+.3f}  "
                  f"CI [{s['boot']['ci_low']:+.3f}, {s['boot']['ci_high']:+.3f}]")

        key = "phase" if "EWMA" in label_name else "jump"
        results[key] = {
            "label_source": label_name,
            "cells": table.drop(columns=["cell"]).to_dict("records"),
            "n_significant": n_sig,
            "joint": joint,
            "strategy": {k: v for k, v in strat.items() if k != "ranking"},
            "ranking": {k: v[:strat["top_k"]] for k, v in strat["ranking"].items()},
        }
        print()

    (OUT / "regime_factor_allocation.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {OUT / 'regime_factor_allocation.json'}")


if __name__ == "__main__":
    main()
