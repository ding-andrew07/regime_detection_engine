"""Research modules for the Regimes discovery program.

These sit alongside the replication code rather than inside it: the modules in
`src/backtest`, `src/state_variables` and `src/regime_shifts` reproduce the
paper, while everything here investigates *why* the method behaves the way it
does.

Layout
------
panel.py       Cached per-month diagnostic panel (analog sets, distances,
               per-factor analog means, signals, realised returns). Every other
               module reads this instead of re-running the ~30s backtest loop.
evaluate.py    The single statistics harness every experiment reports through:
               block-bootstrap CIs, Newey-West t-stats, deflated Sharpe.
"""
