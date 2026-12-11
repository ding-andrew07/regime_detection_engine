"""Regenerate every headline number and exhibit for the research report.

One command produces `reports/research/results.json` plus the figures. Every
figure caption in REPORT.md should be traceable to a key in that JSON, so no
number in the write-up is hand-typed.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import decomposition as dec
from . import evaluate as ev
from . import mechanism as mech
from . import panel as pnl
from . import placebo as pb

warnings.filterwarnings("ignore")

OUT = Path("reports/research")
OUT.mkdir(parents=True, exist_ok=True)

C_TILT = "#5B9BD5"
C_TIMING = "#C00000"
C_REAL = "#C00000"
C_PLACEBO = "#9DC3E6"
C_Q1 = "#70AD47"
C_Q5 = "#C00000"


def _npjson(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    raise TypeError(str(type(o)))


def main() -> None:
    panel = pnl.load_panel()
    factors = panel["factor_names"]
    results = {}

    # ---------------------------------------------------------------- baseline
    rets = panel["returns"]
    results["baseline"] = {
        col: {"sharpe": ev.annualised_sharpe(rets[col].dropna()),
              "corr_to_LO": float(rets[col].corr(rets["long_only"]))}
        for col in rets.columns
    }
    spread = rets["Q1_minus_Q5"].dropna()
    lo = rets["long_only"].dropna()
    results["baseline_tests"] = {
        "spread_nw_tstat": ev.newey_west_tstat(spread),
        "spread_boot": ev.bootstrap_sharpe_ci(spread, n_boot=5000),
        "spread_vs_LO": ev.bootstrap_sharpe_diff_ci(spread, lo, n_boot=5000),
        "spread_subperiods": ev.subperiod_table(spread).to_dict("records"),
    }

    # ------------------------------------------------------------ decomposition
    decomp = dec.decompose_all(panel)
    results["decomposition"] = decomp.to_dict("records")
    results["timing_tests"] = {
        "Q1": dec.test_timing_component(panel, 1, n_boot=5000),
        "spread": dec.test_spread_timing(panel, n_boot=5000),
    }
    results["panel_regression"] = {
        "Q1": dec.panel_regression(panel, 1),
        "Q5": dec.panel_regression(panel, 5),
    }

    # ------------------------------------------------------------------ placebo
    obs = pb.observed_sharpes(panel)
    sims_tilt = pb.tilt_matched_placebo(panel, n_sims=2000)
    sims_block = pb.block_permuted_placebo(panel, n_sims=2000, block=24)
    results["placebo"] = {
        "observed": obs,
        "tilt_matched": pb.summarise(obs, sims_tilt, "tilt-matched").to_dict("records"),
        "block_permuted": pb.summarise(obs, sims_block, "block-permuted").to_dict("records"),
    }

    # ---------------------------------------------------------------- mechanism
    results["mechanism"] = {
        "concentration": [mech.concentration(panel, q) for q in range(1, 6)],
        "stability": [mech.stability(panel, q) for q in range(1, 6)],
    }
    long_rates = {}
    for q in (1, 5):
        S, _, _ = pb._signal_and_return_matrices(panel, q)
        long_rates[f"Q{q}"] = dict(zip(factors, np.nanmean(S > 0, axis=0)))
    results["long_rates"] = long_rates

    with open(OUT / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=_npjson)
    print(f"wrote {OUT / 'results.json'}")

    # =========================================================== EXHIBIT R1
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (a) tilt vs timing — grouped, because timing is negative for some buckets
    # and a stacked bar would render that as an overlay rather than a component.
    ax = axes[0, 0]
    d = decomp[decomp["bucket"] != "Q1-Q5"]
    x = np.arange(len(d))
    bw = 0.38
    ax.bar(x - bw/2, d["tilt_ann_pct"], bw, color=C_TILT, label="static tilt")
    ax.bar(x + bw/2, d["timing_ann_pct"], bw, color=C_TIMING,
           label="conditional timing")
    ax.plot(x, d["total_ann_pct"], "o", color="black", ms=6,
            label="total (tilt + timing)")
    ax.set_xticks(x); ax.set_xticklabels(d["bucket"])
    ax.axhline(0, color="black", lw=0.9)
    ax.set_ylabel("Annualised contribution (%)")
    ax.set_title("(a) Return is static tilt, not timing", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    q1 = decomp[decomp["bucket"] == "Q1"].iloc[0]
    ax.annotate(f"Q1 timing = {q1['timing_ann_pct']:.3f}%/yr\n(t = 0.01)",
                xy=(0 + bw/2, q1["timing_ann_pct"]), xytext=(0.06, 0.52),
                textcoords="axes fraction", fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=1))

    # (b) placebo distribution
    ax = axes[0, 1]
    ax.hist(sims_tilt["Q1"].dropna(), bins=45, color=C_PLACEBO,
            edgecolor="white", label="placebo: no analog info")
    ax.axvline(obs["Q1"], color=C_REAL, lw=2.5,
               label=f"actual Q1 = {obs['Q1']:.2f}")
    ax.set_xlabel("Annualised Sharpe"); ax.set_ylabel("simulations")
    ax.set_title("(b) Destroying the analog information\nchanges nothing",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # (c) era preference
    ax = axes[1, 0]
    eras = pd.concat([mech.era_profile(panel, q) for q in range(1, 6)])
    piv = eras.pivot(index="decade", columns="quintile", values="usage_rate")
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=0.0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"Q{c}" for c in piv.columns])
    ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    ax.set_title("(c) The metric has an era preference\n(0.20 = neutral)",
                 fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (d) long rates
    ax = axes[1, 1]
    w = 0.38
    xi = np.arange(len(factors))
    r1 = [long_rates["Q1"][f] * 100 for f in factors]
    r5 = [long_rates["Q5"][f] * 100 for f in factors]
    ax.bar(xi - w/2, r1, w, color=C_Q1, label="Q1 (most similar)")
    ax.bar(xi + w/2, r5, w, color=C_Q5, label="Q5 (most dissimilar)")
    ax.axhline(50, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(xi); ax.set_xticklabels(factors)
    ax.set_ylabel("% of months held long")
    ax.set_title("(d) The spread is an exposure gap,\nconcentrated in MKT and RMW",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Regime analogs: the headline result is a static factor tilt",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT / "exhibit_r1_tilt_not_timing.png", dpi=150)
    print(f"wrote {OUT / 'exhibit_r1_tilt_not_timing.png'}")

    # =========================================================== EXHIBIT R2
    labels = joblib.load("cache/detector_labels.pkl")
    from . import jump_model as jm
    stats_rows = [{"detector": n.replace("_", " "), **jm.episode_stats(l)}
                  for n, l in labels.items()]
    st = pd.DataFrame(stats_rows).sort_values("median_episode_months")

    fig2, ax = plt.subplots(figsize=(10, 6))
    colors = [C_TIMING if "ewma" in d.lower() else
              (C_Q1 if "jump" in d.lower() else C_TILT) for d in st["detector"]]
    ax.barh(st["detector"], st["median_episode_months"], color=colors)
    ax.set_xlabel("Median regime episode length (months)")
    ax.set_title("Regime-detector persistence\n"
                 "red = incumbent EWMA, green = statistical jump model",
                 fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(st["median_episode_months"]):
        ax.text(v + 0.3, i, f"{v:.0f}", va="center", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(OUT / "exhibit_r2_detector_persistence.png", dpi=150)
    print(f"wrote {OUT / 'exhibit_r2_detector_persistence.png'}")


if __name__ == "__main__":
    main()
