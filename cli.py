#!/usr/bin/env python3
"""
Command Line Interface for Regimes Replication Project

Usage examples:
    python cli.py state-variables
    python cli.py similarity-score --mask-horizon 36
    python cli.py factor-returns
    python cli.py backtest --start-date 1990-01-31 --vol-target 0.12
    python cli.py similar-periods --target-month 2008-10
    python cli.py appendix
    python cli.py current-regime --allow-stale

Run from the project root: every module reads "config.yaml" by relative path.

Note on imports: each command imports its module *inside* the handler rather
than at module scope. That is deliberate. `factor_returns` pulls in
`pandas_datareader`, which fails to import on Python 3.12+ (it uses `distutils`,
removed from the standard library). With eager imports that one broken
dependency took down every command, including the ones that never touch it.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

import yaml

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

CONFIG_PATH = "config.yaml"

# Maps a CLI flag (argparse dest) to the dotted path it overrides in config.yaml.
# The previous version passed `vars(args)` straight into the config, which wrote
# keys like `save_config` at the top level and never reached the real settings,
# so command-line overrides were silently ignored.
ARG_TO_CONFIG = {
    "start_date": "backtest.back_test_start_date",
    "vol_target": "backtest.vol_target",
    "n_buckets": "backtest.n_buckets",
    "forward_look_months": "backtest.forward_look_months",
    "mask_horizon": "state_variables.similarity_score.mask_horizon",
    "similarity_window": "state_variables.similarity_score.similarity_window",
    "target_month": "analysis.similar_periods.target_month",
}


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Write any supplied CLI flags into their real config locations."""
    for dest, dotted in ARG_TO_CONFIG.items():
        value = getattr(args, dest, None)
        if value is None:
            continue
        keys = dotted.split(".")
        node = config
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
        print(f"  override: {dotted} = {value}")
    return config


def save_config_snapshot(config: dict, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(config, fh, default_flow_style=False, indent=2, sort_keys=False)
    print(f"Config snapshot saved to: {path}")


def _prepare(args: argparse.Namespace, snapshot_name: str) -> dict:
    config = apply_overrides(load_config(), args)
    if getattr(args, "save_config", None):
        save_config_snapshot(config, f"cache/config_{snapshot_name}_{args.save_config}.yaml")
    return config


# -----------------------------------------------------------------------------#
# Commands
# -----------------------------------------------------------------------------#
def run_state_variables(args):
    """Build the 7 state variables and Exhibits 2-5."""
    print("Calculating state variables...")
    _prepare(args, "state_vars")
    # state_variables.py is a flat script: all of its work happens at import
    # time and it exposes no callable entry point. runpy executes it exactly as
    # `python src/state_variables/state_variables.py` would.
    import runpy
    runpy.run_module("src.state_variables.state_variables", run_name="__main__")
    print("State variables calculation completed.")


def run_similarity_score(args):
    """Compute the pairwise similarity matrix and cache it."""
    print("Calculating similarity scores...")
    config = _prepare(args, "similarity")

    import joblib
    from src.state_variables.similarity_score import calculate_global_scores

    sim_cfg = config["state_variables"]["similarity_score"]
    cache_dir = Path(config["paths"]["cache_dir"])
    winsorized_path = cache_dir / "df_winsorized.pkl"
    if not winsorized_path.exists():
        raise FileNotFoundError(
            f"{winsorized_path} not found. Run `python cli.py state-variables` first."
        )

    df_winsorized = joblib.load(winsorized_path)
    calculate_global_scores(
        df_winsorized,
        use_cache=True,
        mask_horizon=sim_cfg.get("mask_horizon", 36),
        variable_weights=sim_cfg.get("variable_weights"),
        similarity_window=sim_cfg.get("similarity_window", 1),
    )
    print("Similarity score calculation completed.")


def run_factor_returns(args):
    """Download Fama-French factors. Requires a working pandas_datareader."""
    print("Downloading factor data...")
    _prepare(args, "factor_returns")
    # pandas_datareader 0.10.0 (2021, unmaintained) breaks on a modern stack in
    # two separate ways, so both are caught here and explained rather than
    # surfacing as a bare TypeError from deep inside a dependency.
    try:
        from src.state_variables.factor_returns import download_factor_data
    except (ModuleNotFoundError, TypeError, ImportError) as exc:
        message = str(exc)
        if "distutils" in message:
            cause = ("pandas_datareader imports `distutils`, removed from the\n"
                     "standard library in Python 3.12.\n\n"
                     "  Fix: pip install setuptools   (restores a distutils shim)\n")
        elif "deprecate_kwarg" in message:
            cause = ("pandas_datareader 0.10.0 calls pandas' `deprecate_kwarg`\n"
                     "with a signature pandas 3.x changed. There is no released\n"
                     "version of pandas_datareader that fixes this - the project\n"
                     "has been unmaintained since 2021.\n\n"
                     "  Fix: use the direct downloader instead (below), or pin\n"
                     "  pandas < 2.0, which would break the rest of this project.\n")
        else:
            raise
        raise SystemExit(
            f"\npandas_datareader cannot be used here.\n\n{cause}\n"
            "Recommended: python cli.py fetch-factors-direct\n"
            "  Reads the same Ken French files over HTTP using only the standard\n"
            "  library and pandas, and writes an identically shaped\n"
            "  cache/df_factors.pkl.\n"
        ) from exc
    download_factor_data()
    print("Factor returns download completed.")


def run_fetch_factors_direct(args):
    """Download Ken French factors directly, bypassing pandas_datareader."""
    print("Downloading Fama-French factors directly...")
    _prepare(args, "factor_returns_direct")
    from src.state_variables.factor_returns_direct import download_factor_data_direct
    download_factor_data_direct()
    print("Factor returns download completed.")


def run_backtest(args):
    """Run the main backtest (Exhibits 1, 10-12)."""
    print("Running backtest...")
    config = _prepare(args, "backtest")

    from src.backtest.back_test import compute_performance_metrics
    from src.backtest.back_test import run_backtest as execute_backtest

    params = dict(
        n_buckets=config["backtest"].get("n_buckets", 5),
        back_test_start_date=config["backtest"].get("back_test_start_date", "1985-01-31"),
        # Without this the CLI silently evaluates the full extended sample rather
        # than the pinned 1985-2024 replication window.
        back_test_end_date=config["backtest"].get("back_test_end_date"),
        forward_look_months=config["backtest"].get("forward_look_months", 1),
        similarity_window=config["state_variables"]["similarity_score"].get("similarity_window", 1),
    )

    efficacy_config = config.get("extensions", {}).get("efficacy_score", {})
    use_efficacy = efficacy_config.get("enabled", False)
    if use_efficacy:
        print("WARNING: the efficacy extension is look-ahead contaminated "
              "(see README, Known issues). Do not report its output as performance.")

    gating = config.get("regime_shifts", {}).get("regime_gating", {})
    if gating.get("enabled", False):
        print(f"Regime gating enabled: mode={gating.get('mode', 'resolution_only')}")

    quintile_returns = execute_backtest(
        **params,
        use_efficacy=use_efficacy,
        efficacy_config=efficacy_config,
        regime_gating_config=gating,
    )

    print("\nSummary Performance Metrics:")
    print(compute_performance_metrics(quintile_returns).round(4))
    print("\nBacktest completed.")


def run_similar_periods(args):
    """Plot the most similar historical periods to a target month."""
    print("Finding similar periods...")
    config = _prepare(args, "similar_periods")

    from src.analysis.similar_periods import plot_similar_periods

    sim_cfg = config["state_variables"]["similarity_score"]
    plot_similar_periods(
        target_month=config["analysis"]["similar_periods"].get("target_month"),
        mask_horizon=sim_cfg.get("mask_horizon", 36),
        similarity_window=sim_cfg.get("similarity_window", 1),
    )
    print("Similar periods analysis completed.")


def run_appendix(args):
    """Generate the per-factor appendix exhibits A1-A3."""
    print("Generating appendix...")
    config = _prepare(args, "appendix")
    from src.backtest.appendix import generate_appendix
    generate_appendix(config)
    print("Appendix generation completed.")


def run_current_regime(args):
    """Report the current regime from live data (writes no caches)."""
    from src.analysis.current_regime import main as current_regime_main
    argv = ["--month", args.month] if args.month else []
    if args.allow_stale:
        argv.append("--allow-stale")
    current_regime_main(argv)


# -----------------------------------------------------------------------------#
# Parser
# -----------------------------------------------------------------------------#
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regimes Replication Project CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--traceback", action="store_true",
                        help="Show the full traceback on error")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    def add(name, help_text, func):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--save-config", help="Save a config snapshot under this name")
        sub.set_defaults(func=func)
        return sub

    add("state-variables", "Calculate state variables (Exhibits 2-5)", run_state_variables)

    sim = add("similarity-score", "Calculate and cache similarity scores", run_similarity_score)
    sim.add_argument("--mask-horizon", type=int, help="Months to mask (default from config)")
    sim.add_argument("--similarity-window", type=int, help="Rolling window (1, 3 or 6)")

    add("factor-returns", "Download Fama-French factors via pandas_datareader",
        run_factor_returns)
    add("fetch-factors-direct",
        "Download Fama-French factors over HTTP (no pandas_datareader)",
        run_fetch_factors_direct)

    bt = add("backtest", "Run the main backtest", run_backtest)
    bt.add_argument("--start-date", help="Backtest start date (YYYY-MM-DD)")
    bt.add_argument("--vol-target", type=float, help="Volatility target (e.g. 0.15)")
    bt.add_argument("--n-buckets", type=int, help="Number of similarity buckets")
    bt.add_argument("--forward-look-months", type=int, help="Forward return horizon")

    sp = add("similar-periods", "Plot similar historical periods", run_similar_periods)
    sp.add_argument("--target-month", help="Target month (YYYY-MM)")
    sp.add_argument("--similarity-window", type=int, help="Rolling window (1, 3 or 6)")

    add("appendix", "Generate per-factor appendix exhibits A1-A3", run_appendix)

    cr = subparsers.add_parser("current-regime",
                               help="Report the current regime from live data")
    cr.add_argument("--month", help="Month to report (YYYY-MM); default latest complete")
    cr.add_argument("--allow-stale", action="store_true",
                    help="Use the latest calendar month, carrying lagging series forward")
    cr.set_defaults(func=run_current_regime)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        args.func(args)
    except SystemExit:
        raise
    except Exception as exc:
        if args.traceback:
            traceback.print_exc()
        else:
            print(f"Error: {type(exc).__name__}: {exc}")
            print("Re-run with --traceback for the full stack trace.")
        sys.exit(1)


if __name__ == "__main__":
    main()
