#!/usr/bin/env python3
"""Rebuild every artefact in the project from one command.

Why this exists: the repository accumulated two parallel worlds — the original
replication (`src/state_variables`, `src/backtest`, `src/analysis`,
`src/regime_shifts`, `src/extensions`) and the later research package
(`src/research`) — each with its own outputs under `reports/`. Nothing tied them
together, so exhibits drifted out of date silently: after the August-2026 data
refresh, the appendix charts were still January-2026 renders and the cached EWMA
was from September 2025, several data vintages behind everything around it.

One command now regenerates the lot in dependency order, and prints what
succeeded, what failed and what each stage wrote.

    python run_all.py                  # rebuild everything from cached inputs
    python run_all.py --refresh-data   # re-download inputs first (slow, changes numbers)
    python run_all.py --stage research # just one stage
    python run_all.py --list           # show the stages and exit

`--refresh-data` is deliberately opt-out rather than the default. Ken French and
FRED revise history continuously, and this strategy is unusually sensitive to
that (see section 11 of the report), so pulling new data silently would change
published numbers without anyone noticing.
"""

from __future__ import annotations

import argparse
import runpy
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


@dataclass
class Step:
    name: str
    module: str
    stage: str
    writes: str = ""
    slow: bool = False
    optional: bool = False          # failures here do not fail the run
    env: dict = field(default_factory=dict)


STEPS: List[Step] = [
    # ---- data -------------------------------------------------------------
    Step("state variables", "src.state_variables.state_variables", "data",
         "cache/df_winsorized.pkl, Exhibits 2-5", slow=True),
    Step("factor returns", "src.state_variables.factor_returns_direct", "data",
         "cache/df_factors.pkl"),
    Step("similarity matrix", "src.state_variables.similarity_score", "data",
         "cache/similarity_scores_window1.pkl", slow=True),

    # ---- replication ------------------------------------------------------
    Step("backtest + Exhibits 1/10/11/12", "src.backtest.back_test", "backtest",
         "cache/backtest_summary.csv, reports/backtest/"),
    Step("appendix A1-A3", "src.backtest.appendix", "backtest",
         "reports/backtest/exhibit_a*.png", slow=True),

    # ---- analysis ---------------------------------------------------------
    Step("EWMA regime shifts (Exhibit 9)", "src.regime_shifts.regime_shift", "analysis",
         "cache/ewma_regime_shifts.pkl, reports/regime_shifts/exhibit9_ewma.png"),
    Step("detection quality", "src.regime_shifts.detection_quality", "analysis",
         "reports/regime_shifts/detection_quality_*.png"),
    Step("alpha by regime", "src.regime_shifts.alpha_by_regime", "analysis",
         "reports/regime_shifts/alpha_by_regime_exhibit.png"),
    Step("regime age", "src.regime_shifts.regime_age", "analysis",
         "reports/regime_shifts/regime_age_exhibit.png"),
    Step("left-tail events", "src.regime_shifts.left_tail_analysis", "analysis",
         "reports/regime_shifts/left_tail_exhibit.png"),
    Step("clustering (importable + cached labels)", "src.analysis.clustering", "analysis",
         "cache/cluster_labels.pkl"),
    Step("clustering exhibits", "src.analysis.clustering_analysis", "analysis",
         "reports/analysis/clustering analysis/", slow=True, optional=True),
    Step("similar periods", "src.analysis.similar_periods", "analysis",
         "reports/analysis/similar periods/", optional=True),

    # ---- research ---------------------------------------------------------
    Step("diagnostic panel", "src.research.panel", "research",
         "cache/research_panel_*.pkl", slow=True),
    Step("tilt vs timing", "src.research.decomposition", "research", "section 3"),
    Step("applicability domain", "src.research.analog_quality", "research", "section 4"),
    Step("placebo", "src.research.placebo", "research", "section 5"),
    Step("mechanism", "src.research.mechanism", "research", "section 6"),
    Step("detector horse race", "src.research.run_horserace", "research",
         "cache/detector_labels.pkl", slow=True),
    Step("detector economics", "src.research.test_detector_economics", "research",
         "section 7 significance", slow=True),
    Step("Task 3 re-check", "src.research.task3_recheck", "research", "section 7"),
    Step("invariance sweep", "src.research.invariance", "research",
         "reports/research/invariance_sweep.csv", slow=True),
    Step("vintage sensitivity", "src.research.vintage_sensitivity", "research",
         "reports/research/vintage_sensitivity.json"),
    Step("post-publication OOS", "src.research.post_publication", "research",
         "reports/research/post_publication.json"),
    Step("regime-conditional factors", "src.research.regime_factor_allocation", "research",
         "reports/research/regime_factor_allocation.json", slow=True),
    Step("post-shift entry (back end)", "src.research.post_shift_entry", "research",
         "reports/research/post_shift_entry.json", slow=True),
    Step("post-shift stress tests", "src.research.post_shift_stress", "research",
         "reports/research/post_shift_stress.json", slow=True),
    Step("transition probability (front end)", "src.research.transition_probability", "research",
         "reports/research/transition_probability.json"),

    # ---- report -----------------------------------------------------------
    Step("results.json + exhibits", "src.research.build_report_assets", "report",
         "reports/research/results.json, exhibit_r*.png", slow=True),
    Step("HTML report", "src.research.build_report_page", "report",
         "reports/research/report.html"),
    Step("PDF report", "src.research.build_report_pdf", "report",
         "reports/research/REPORT.pdf"),
]

STAGES = ["data", "backtest", "analysis", "research", "report"]


def run_step(step: Step, timeout: int = 3600) -> tuple[bool, float, str]:
    """Run one module in a fresh interpreter so module-level scripts behave."""
    start = time.time()
    # Force UTF-8 for the child: several modules print emoji, which crashes on
    # a cp1252 console the moment output is captured rather than shown.
    env = {"MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    env.update(step.env)
    proc = subprocess.run(
        [PYTHON, "-m", step.module],
        cwd=ROOT, capture_output=True, text=True, timeout=timeout,
        env={**dict(__import__("os").environ), **env},
    )
    elapsed = time.time() - start
    if proc.returncode == 0:
        return True, elapsed, ""
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return False, elapsed, tail[-1] if tail else f"exit {proc.returncode}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=STAGES, help="run only one stage")
    parser.add_argument("--refresh-data", action="store_true",
                        help="re-download inputs (slow; will change published numbers)")
    parser.add_argument("--skip-slow", action="store_true", help="skip long-running steps")
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    args = parser.parse_args()

    if args.list:
        for stage in STAGES:
            print(f"\n{stage}")
            for s in STEPS:
                if s.stage == stage:
                    flags = " ".join(f for f, on in
                                     [("[slow]", s.slow), ("[optional]", s.optional)] if on)
                    print(f"  - {s.name:34s} {s.writes} {flags}")
        return 0

    steps = [s for s in STEPS if not args.stage or s.stage == args.stage]
    if not args.refresh_data:
        steps = [s for s in steps if s.stage != "data"]
        print("Skipping the data stage; pass --refresh-data to re-download inputs.\n"
              "(Refreshing changes the numbers — Ken French and FRED revise history.)\n")
    if args.skip_slow:
        steps = [s for s in steps if not s.slow]

    print(f"Running {len(steps)} steps\n" + "=" * 72)
    failures, results = [], []
    for i, step in enumerate(steps, 1):
        label = f"[{i}/{len(steps)}] {step.stage}: {step.name}"
        print(f"{label:<62s}", end="", flush=True)
        try:
            ok, elapsed, err = run_step(step)
        except subprocess.TimeoutExpired:
            ok, elapsed, err = False, 0.0, "timed out"
        if ok:
            print(f"ok  {elapsed:6.1f}s")
        else:
            print(f"FAIL {elapsed:5.1f}s  {err[:70]}")
            if not step.optional:
                failures.append((step.name, err))
        results.append((step, ok, elapsed))

    print("=" * 72)
    total = sum(r[2] for r in results)
    n_ok = sum(1 for r in results if r[1])
    print(f"{n_ok}/{len(results)} steps succeeded in {total/60:.1f} min")
    if failures:
        print("\nFailures (non-optional):")
        for name, err in failures:
            print(f"  {name}: {err}")
        return 1
    print("\nAll artefacts are consistent with the current cache.")
    print("Report: reports/research/REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
