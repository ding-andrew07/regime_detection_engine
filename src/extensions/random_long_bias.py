# random_long_bias.py | Random Long Bias Investigation
# ------------------------------------------------------------------------------
# Generates exhibit comparing Q1-Q5 spread with random long bias vs original strategy.

import pandas as pd
import numpy as np

try:
    from ..backtest.back_test import run_backtest
except ImportError:  # running as a script rather than a package
    from backtest.back_test import run_backtest
from typing import Optional
import matplotlib.pyplot as plt
from pathlib import Path
import yaml

# -----------------------------------------------------------------------------#
# 0  Config helpers
# -----------------------------------------------------------------------------#
def load_config() -> dict:
    """Read parameters from config.yaml."""
    with open("config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)

cfg = load_config()
REPORTS_DIR = Path(cfg["paths"]["reports_dir"])
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Import backtest functions
try:
    from ..backtest.back_test import compute_performance_metrics, load_similarity_scores, load_factors
except ImportError:
    from backtest.back_test import compute_performance_metrics, load_similarity_scores, load_factors

# -----------------------------------------------------------------------------#
# 0  Random Long Bias Backtest
# -----------------------------------------------------------------------------#
def random_long_bias_signal(long_bias: float = 0.75, random_seed: int = 42):
    """Signal rule that ignores the analogs and flips a biased coin per factor.

    Returned as a closure so the RNG is seeded once per backtest rather than
    per month, which is what makes a run reproducible.
    """
    rng = np.random.default_rng(random_seed)

    def _signal(mean_rets, ctx):
        draws = rng.random(len(mean_rets))
        return np.where(draws < long_bias, 1.0, -1.0)

    return _signal


def run_random_long_bias_backtest(
    n_buckets: int = 5,
    back_test_start_date: str = "1985-01-31",
    forward_look_months: int = 1,
    similarity_window: int = 1,
    random_seed: int = 42,
    long_bias: float = 0.75,
    back_test_end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Backtest with random +/-1 signals at a fixed long bias.

    This is the null model for the question "is the edge just a structural long
    bias?". It used to carry its own copy of the backtest loop, which meant it
    drifted out of sync every time the real engine changed. It now runs through
    `run_backtest` with a signal function, so bucketing, alignment, the -1 shift
    and the evaluation window are guaranteed identical to the strategy it is
    being compared against — the only difference is where the signal comes from.

    A stronger null lives in `src/research/placebo.py`: rather than one fixed
    probability for every factor, it matches each bucket's *observed* long-rate
    per factor, which is what isolates the exposure profile from the timing.
    """
    return run_backtest(
        n_buckets=n_buckets,
        back_test_start_date=back_test_start_date,
        back_test_end_date=back_test_end_date,
        forward_look_months=forward_look_months,
        similarity_window=similarity_window,
        show_alignment_message=False,
        signal_fn=random_long_bias_signal(long_bias, random_seed),
    )


# -----------------------------------------------------------------------------#
# 1  Random Long Bias Exhibit
# -----------------------------------------------------------------------------#
def generate_random_long_bias_exhibit(
    original_quintile_returns: pd.DataFrame,
    n_buckets: int = 5,
    back_test_start_date: str = "1985-01-31",
    forward_look_months: int = 1,
    similarity_window: int = 1,
    random_seed: int = 42,
    long_bias: float = 0.75,
) -> None:
    """
    Generate exhibit comparing Q1-Q5 spread with random long bias vs original strategy.
    
    Parameters:
    -----------
    original_quintile_returns : pd.DataFrame
        DataFrame containing original Q1-Q5 returns from normal backtest
    n_buckets : int
        Number of buckets/quintiles
    back_test_start_date : str
        Start date for the backtest period
    forward_look_months : int
        Number of months to look forward for returns
    similarity_window : int
        Rolling window size used for similarity calculation
    random_seed : int
        Random seed for reproducibility
    long_bias : float
        Probability of long signal (default 0.75 = 75% long bias)
    """
    print("Generating Random Long Bias Exhibit...")
    
    # Run backtest with random long bias signals
    random_quintile_returns = run_random_long_bias_backtest(
        n_buckets=n_buckets,
        back_test_start_date=back_test_start_date,
        forward_look_months=forward_look_months,
        similarity_window=similarity_window,
        random_seed=random_seed,
        long_bias=long_bias,
    )
    
    # Get Q1-Q5 spread for both strategies
    original_col = f"Q1_minus_Q{n_buckets}"
    random_col = f"Q1_minus_Q{n_buckets}"
    
    original_ls = original_quintile_returns[original_col].dropna()
    random_ls = random_quintile_returns[random_col].dropna()
    
    # Align indices for comparison
    common_dates = original_ls.index.intersection(random_ls.index)
    original_ls = original_ls.loc[common_dates]
    random_ls = random_ls.loc[common_dates]
    
    # Calculate performance metrics for both
    original_returns_df = pd.DataFrame({
        "original": original_ls,
        "long_only": original_quintile_returns.loc[common_dates, "long_only"]
    })
    random_returns_df = pd.DataFrame({
        "random": random_ls,
        "long_only": original_quintile_returns.loc[common_dates, "long_only"]
    })
    
    original_metrics = compute_performance_metrics(original_returns_df, risk_free=None)
    random_metrics = compute_performance_metrics(random_returns_df, risk_free=None)
    
    # Get SR and corr to LO
    orig_sr = original_metrics.loc["original", "AnnSharpe"]
    orig_corr = original_metrics.loc["original", "CorrWithLO"]
    rand_sr = random_metrics.loc["random", "AnnSharpe"]
    rand_corr = random_metrics.loc["random", "CorrWithLO"]
    
    # Calculate cumulative returns using same method as Exhibit 10
    cumrets_original = ((1 + original_ls).cumprod() - 1) * 100
    cumrets_random = ((1 + random_ls).cumprod() - 1) * 100
    
    # Create the plot (similar to right plot in Exhibit 10)
    plt.figure(figsize=(12, 7))
    
    # Plot both series
    plt.plot(cumrets_original.index, cumrets_original.values, 
             label=f"Original Q1-Q5 (SR: {orig_sr:.2f}, corr to LO: {orig_corr:.2f})",
             linewidth=2, color='blue')
    plt.plot(cumrets_random.index, cumrets_random.values, 
             label=f"Random Long Bias {int(long_bias*100)}% (SR: {rand_sr:.2f}, corr to LO: {rand_corr:.2f})",
             linewidth=2, color='red', linestyle='--')
    
    plt.title(f"Random Long Bias {int(long_bias*100)}% on Q1-Q5 Spread: Comparison with Original Strategy", 
              fontsize=14, fontweight='bold')
    plt.ylabel("Cumulative return (%)", fontsize=12)
    plt.xlabel("Date", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    reports_dir = REPORTS_DIR / "extensions" / "random_long_bias"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(reports_dir / "exhibit_random_long_bias_comparison.png", dpi=150)
    # plt.show()  # (disabled: report is saved instead)
    
    print(f"Original Q1-Q5 SR: {orig_sr:.2f}, Corr to LO: {orig_corr:.2f}")
    print(f"Random Long Bias {int(long_bias*100)}% Q1-Q5 SR: {rand_sr:.2f}, Corr to LO: {rand_corr:.2f}")
