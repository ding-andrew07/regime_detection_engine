"""Regression guard for the back_test.py engine.

Originally captured before the signal_fn / diagnostics refactor to prove that
change was behaviour-preserving; it was, and the fixture has since been
re-baselined onto the refreshed data vintage. It now guards against future
code regressions rather than that one refactor.

Note the fixture is vintage-specific by nature. Fama-French and FRED both
revise history, and this strategy turns out to be unusually sensitive to that:
refreshing from the 2026-01 to the 2026-06 vintage changed 85% of monthly Q1
returns and moved its Sharpe by 0.13, while long-only moved by 0.002. If this
test fails after a data refresh, that is expected - re-baseline it and record
the delta. `baseline_quintile_returns_vintage_2026-01.pkl` keeps the earlier
vintage for that comparison.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtest.back_test import CACHE_DIR, run_backtest, sign_signal  # noqa: E402

# The engine reads its inputs from cache/, which is not committed (it is built
# from licensed price data). Skip rather than fail on a fresh clone.
_REQUIRED_CACHE = [CACHE_DIR / "similarity_scores_window1.pkl", CACHE_DIR / "df_factors.pkl"]
pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in _REQUIRED_CACHE),
    reason="cache/ inputs missing; run `python run_all.py` to build them first",
)

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "baseline_quintile_returns.pkl")

BACKTEST_KWARGS = dict(
    n_buckets=5,
    back_test_start_date="1985-01-31",
    # Pinned so the fixture stays valid as the input data extends forward.
    back_test_end_date="2024-12-31",
    forward_look_months=1,
    similarity_window=1,
    show_alignment_message=False,
)


@pytest.fixture(scope="module")
def baseline():
    if not os.path.exists(FIXTURE):
        pytest.skip(f"baseline fixture missing: {FIXTURE}")
    return joblib.load(FIXTURE)


@pytest.fixture(scope="module")
def current():
    return run_backtest(**BACKTEST_KWARGS)


def test_default_path_matches_prerefactor_baseline(baseline, current):
    """Default arguments must reproduce the pre-refactor series exactly."""
    pd.testing.assert_frame_equal(current, baseline, check_exact=True)


def test_explicit_sign_signal_matches_default(baseline):
    """Passing sign_signal explicitly is identical to the default."""
    explicit = run_backtest(signal_fn=sign_signal, **BACKTEST_KWARGS)
    pd.testing.assert_frame_equal(explicit, baseline, check_exact=True)


def test_collect_diagnostics_does_not_change_returns(baseline):
    """Turning diagnostics on must not perturb the return series."""
    with_diag = run_backtest(collect_diagnostics=True, **BACKTEST_KWARGS)
    pd.testing.assert_frame_equal(
        with_diag[baseline.columns], baseline, check_exact=True
    )


def test_diagnostics_panel_shape_and_contents(baseline):
    """The panel covers every (month, quintile) pair with coherent fields."""
    qr = run_backtest(collect_diagnostics=True, **BACKTEST_KWARGS)
    panel = qr.attrs["diagnostics"]
    factor_names = qr.attrs["factor_names"]

    assert len(factor_names) == 6
    assert len(panel) == len(baseline) * 5, "expected one record per month per quintile"

    months = sorted({rec["T"] for rec in panel})
    assert months == list(baseline.index)

    rec = panel[0]
    for key in ("analog_mean", "analog_std", "signal", "realized_factor_returns"):
        assert len(rec[key]) == len(factor_names), f"{key} wrong width"

    # The default rule is sign(analog_mean), with exactly-zero mapping to -1.
    for rec in panel[:200]:
        mean = np.asarray(rec["analog_mean"], dtype=float)
        if np.isnan(mean).any():
            continue
        expected = np.where(mean > 0, 1.0, -1.0)
        np.testing.assert_array_equal(rec["signal"], expected)


def test_diagnostics_reproduce_realised_returns(baseline):
    """Realised return must equal mean(signal * forward return) across factors."""
    qr = run_backtest(collect_diagnostics=True, **BACKTEST_KWARGS)
    panel = qr.attrs["diagnostics"]
    n_factors = len(qr.attrs["factor_names"])

    checked = 0
    for rec in panel:
        if rec["quintile"] != 1:
            continue
        recomputed = np.nansum(
            np.asarray(rec["signal"]) * np.asarray(rec["realized_factor_returns"])
        ) / n_factors
        actual = baseline.loc[rec["T"], "Q1"]
        if np.isnan(actual):
            continue
        assert recomputed == pytest.approx(actual, abs=1e-12)
        checked += 1
    assert checked > 400, "expected to verify most months"


def test_q1_is_most_similar_bucket(baseline):
    """Q1 must hold the smallest distances; Q5 the largest."""
    qr = run_backtest(collect_diagnostics=True, **BACKTEST_KWARGS)
    by_month = {}
    for rec in qr.attrs["diagnostics"]:
        by_month.setdefault(rec["T"], {})[rec["quintile"]] = rec["dist_mean"]

    violations = [
        T for T, q in by_month.items()
        if not (np.isnan(q.get(1, np.nan)) or np.isnan(q.get(5, np.nan)))
        and q[1] >= q[5]
    ]
    assert not violations, f"Q1 mean distance >= Q5 in {len(violations)} months"
