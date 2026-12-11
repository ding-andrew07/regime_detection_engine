"""Cached per-month diagnostic panel for the regime-analog backtest.

`run_backtest` takes ~30 seconds because the analog ranking is an O(n) pass over
a growing history. Every research question in this program needs the *same*
underlying quantities — which months were selected as analogs, how far away they
were, what they predicted, and what actually happened — so we run the loop once,
cache the panel, and derive everything else from it.

Two shapes are exposed:

`wide(quintile)`  a tidy per-month frame for one bucket: predicted vs realised
                  return per factor, plus distance and dispersion columns.
`long()`          one row per (month, quintile, factor), which is what the
                  pooled panel regressions want.

Nothing here re-derives signals; it reports what the engine actually did.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import yaml

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from backtest.back_test import run_backtest  # noqa: E402

PANEL_VERSION = 1


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _cache_path(cfg: dict, n_buckets: int, start: str, similarity_window: int,
                mask_horizon: Optional[int] = None,
                end: Optional[str] = None) -> Path:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"b{n_buckets}_s{start.replace('-', '')}_w{similarity_window}"
    # Only non-default horizons extend the tag, so the baseline panel keeps its
    # existing filename and does not need rebuilding.
    if mask_horizon is not None and mask_horizon != 36:
        tag += f"_m{mask_horizon}"
    if end:
        tag += "_e" + str(end).replace("-", "")
    return cache_dir / f"research_panel_{tag}_v{PANEL_VERSION}.pkl"


def build_panel(
    n_buckets: int = 5,
    back_test_start_date: str = "1985-01-31",
    forward_look_months: int = 1,
    similarity_window: int = 1,
    mask_horizon: Optional[int] = None,
    similarity_scores: Optional[pd.Series] = None,
    back_test_end_date: Optional[str] = "__from_config__",
) -> Dict[str, Any]:
    """Run the backtest once with diagnostics on and package the result.

    `back_test_end_date` defaults to the replication window pinned in config so
    that direct callers (the invariance sweep, the copper follow-up) evaluate the
    same sample the headline numbers come from. Pass None explicitly to run
    through the latest data.
    """
    if back_test_end_date == "__from_config__":
        back_test_end_date = load_config().get("backtest", {}).get("back_test_end_date")
    qr = run_backtest(
        n_buckets=n_buckets,
        back_test_start_date=back_test_start_date,
        forward_look_months=forward_look_months,
        similarity_window=similarity_window,
        show_alignment_message=False,
        collect_diagnostics=True,
        mask_horizon=mask_horizon,
        similarity_scores=similarity_scores,
        back_test_end_date=back_test_end_date,
    )
    return {
        "version": PANEL_VERSION,
        "params": {
            "n_buckets": n_buckets,
            "back_test_start_date": back_test_start_date,
            "forward_look_months": forward_look_months,
            "similarity_window": similarity_window,
            "mask_horizon": mask_horizon,
            "back_test_end_date": back_test_end_date,
        },
        "returns": qr[[c for c in qr.columns]],
        "diagnostics": qr.attrs["diagnostics"],
        "factor_names": qr.attrs["factor_names"],
    }


def load_panel(
    n_buckets: int = 5,
    back_test_start_date: str = "1985-01-31",
    forward_look_months: int = 1,
    similarity_window: int = 1,
    rebuild: bool = False,
    cfg: Optional[dict] = None,
    mask_horizon: Optional[int] = None,
    back_test_end_date: Optional[str] = "__from_config__",
) -> Dict[str, Any]:
    """Load the cached panel, building it on first use."""
    cfg = cfg or load_config()
    # Default to the replication window pinned in config, so every research
    # module evaluates the same sample the headline numbers come from.
    if back_test_end_date == "__from_config__":
        back_test_end_date = cfg.get("backtest", {}).get("back_test_end_date")
    path = _cache_path(cfg, n_buckets, back_test_start_date, similarity_window,
                       mask_horizon, back_test_end_date)
    if path.exists() and not rebuild:
        panel = joblib.load(path)
        if panel.get("version") == PANEL_VERSION:
            return panel
    panel = build_panel(
        n_buckets=n_buckets,
        back_test_start_date=back_test_start_date,
        forward_look_months=forward_look_months,
        similarity_window=similarity_window,
        mask_horizon=mask_horizon,
        back_test_end_date=back_test_end_date,
    )
    joblib.dump(panel, path, compress=3)
    return panel


# -----------------------------------------------------------------------------#
# Reshaping
# -----------------------------------------------------------------------------#
def wide(panel: Dict[str, Any], quintile: int = 1) -> pd.DataFrame:
    """Per-month frame for one bucket.

    Columns: pred_<F> (analog mean), real_<F> (realised), sig_<F> (emitted
    signal), std_<F> / n_<F> (analog dispersion and count), plus dist_mean,
    dist_min and n_hist.
    """
    factors = panel["factor_names"]
    rows = []
    for rec in panel["diagnostics"]:
        if rec["quintile"] != quintile:
            continue
        row: Dict[str, Any] = {"T": rec["T"], "dist_mean": rec["dist_mean"],
                               "dist_min": rec["dist_min"], "n_hist": rec["n_hist"],
                               "n_analogs": len(rec["analog_months"])}
        for i, f in enumerate(factors):
            row[f"pred_{f}"] = rec["analog_mean"][i]
            row[f"real_{f}"] = rec["realized_factor_returns"][i]
            row[f"sig_{f}"] = rec["signal"][i]
            row[f"std_{f}"] = rec["analog_std"][i]
            row[f"n_{f}"] = rec["analog_n"][i]
        rows.append(row)
    out = pd.DataFrame(rows).set_index("T").sort_index()
    out.index.name = "Date"
    return out


def long(panel: Dict[str, Any], quintile: Optional[int] = 1) -> pd.DataFrame:
    """One row per (month, quintile, factor) — the shape panel regressions want."""
    factors = panel["factor_names"]
    rows = []
    for rec in panel["diagnostics"]:
        if quintile is not None and rec["quintile"] != quintile:
            continue
        for i, f in enumerate(factors):
            rows.append({
                "T": rec["T"],
                "quintile": rec["quintile"],
                "factor": f,
                "pred": rec["analog_mean"][i],
                "real": rec["realized_factor_returns"][i],
                "signal": rec["signal"][i],
                "analog_std": rec["analog_std"][i],
                "analog_n": rec["analog_n"][i],
                "dist_mean": rec["dist_mean"],
                "dist_min": rec["dist_min"],
            })
    return pd.DataFrame(rows).sort_values(["T", "quintile", "factor"]).reset_index(drop=True)


def analog_months(panel: Dict[str, Any], quintile: int = 1) -> Dict[pd.Timestamp, pd.DatetimeIndex]:
    """Month -> the analog set used for that bucket (needed for reweighting tests)."""
    return {
        rec["T"]: rec["analog_months"]
        for rec in panel["diagnostics"]
        if rec["quintile"] == quintile
    }


def analog_distances(panel: Dict[str, Any], quintile: int = 1) -> Dict[pd.Timestamp, np.ndarray]:
    """Month -> the distances of that bucket's analogs, aligned with analog_months."""
    return {
        rec["T"]: np.asarray(rec["analog_dists"], dtype=float)
        for rec in panel["diagnostics"]
        if rec["quintile"] == quintile
    }


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    panel = load_panel(rebuild=True)
    print(f"panel version {panel['version']}  params={panel['params']}")
    print(f"factors: {panel['factor_names']}")
    print(f"diagnostic records: {len(panel['diagnostics'])}")

    w = wide(panel, quintile=1)
    print(f"\nwide(Q1) shape: {w.shape}, {w.index.min().date()} -> {w.index.max().date()}")
    print(w[["dist_mean", "dist_min", "n_analogs", "n_hist"]].describe().round(3))

    lg = long(panel, quintile=None)
    print(f"\nlong(all quintiles) shape: {lg.shape}")
    print(lg.head())
