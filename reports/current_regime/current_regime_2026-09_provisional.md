# Current regime — 2026-09

Built 2026-10-04 from live FRED / yfinance data. Nothing in `cache/` was modified.

> **Provisional:** Oil not yet published for 2026-09; carried forward from the prior month.

## Headline

- **EWMA phase: Resolution** (0 months since the label last changed) — today is far from the recent past but converging back (EWMA > 75th pct, falling).
- **Jump model: calm** (21 months since the state last changed).
- **D1 shift flag: on.**
  Last shift 2025-12; its post-shift window (2026-02 to 2027-01) is **open** for next month.
- **Unusualness:** mean distance to the 10 nearest analogs is 1.43, higher than 26% of earlier months.

## Nearest analogs (36-month mask)

| Month | Distance |
|---|---|
| 2004-04 | 0.97 |
| 2004-06 | 1.08 |
| 2004-05 | 1.26 |
| 2004-07 | 1.40 |
| 2011-07 | 1.40 |

## State variables (winsorized z-scores)

| Variable | z |
|---|---|
| Market | +1.15 |
| Yield curve | +0.84 |
| Oil | +0.99 |
| Copper | +2.45 |
| Monetary policy | +0.01 |
| Volatility | +0.01 |
| Stock-bond correlation | -0.03 |

## EWMA phase, last 12 months

| Month | Phase |
|---|---|
| 2025-10 | Elevated |
| 2025-11 | Elevated |
| 2025-12 | Crisis Onset |
| 2026-01 | Crisis Onset |
| 2026-02 | Crisis Onset |
| 2026-03 | Resolution |
| 2026-04 | Crisis Onset |
| 2026-05 | Crisis Onset |
| 2026-06 | Resolution |
| 2026-07 | Crisis Onset |
| 2026-08 | Crisis Onset |
| 2026-09 | Resolution |

## Data freshness

| Series | Last observation |
|---|---|
| Market | 2026-09-30 |
| Yield curve | 2026-09-30 |
| Oil | 2026-08-31 |
| Copper | 2026-09-30 |
| Monetary policy | 2026-09-30 |
| Volatility | 2026-10-31 |
| Stock-bond correlation | 2026-10-31 |

Against the cached replication inputs (through 2026-08), the fresh build differs by at most 0.170 in z; 1 months differ by more than 0.1 (routine FRED / price revisions).

## How much to read into this

This project's own tests say these labels describe the present; they do not forecast factor returns. No detector produced a significant conditional Sharpe gap, the EWMA phase label is unstable (median episode 1–4 months), and the post-shift entry effect was +1.8%/yr (p = 0.35) after 2010. See `reports/research/FINDINGS.md`.
