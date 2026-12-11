# Findings

| | |
|---|---|
| **Question** | Does the regime-similarity method of Mulliner, Harvey, Xia, Fang & van Hemert (2025) predict factor returns? |
| **Answer** | No. Its returns come from static factor exposure, not regime prediction. |
| **Analysis run** | 18 August 2026 |
| **Replication window** | 1985-01 → 2024-12, 480 months, matched to the paper |
| **Data vintage** | CRSP `202606`, FRED 2026-08, prices to 2026-08 |
| **Post-publication** | 2025-01 → 2026-05, 17 months |

---

## Replication

| | Paper | Here |
|---|---|---|
| Q1 (most similar) Sharpe | 0.95 | 0.920 |
| Q5 (most dissimilar) Sharpe | 0.17 | 0.280 |
| **Q1 − Q5 Sharpe** | **0.82** | **0.484** |
| **Long-only Sharpe** | **1.0** | **0.971** |

Q1 and long-only match the paper closely; the Q1−Q5 spread does not (0.48 vs
0.82) and the cause is unresolved (data sources / sample start are candidates).
That gap does not change the tilt-not-timing conclusion: across 17 build
configurations, Q1 Sharpe spans 0.63–0.92 and **0 of 17** show significant timing.

The paper's own table already shows long-only (1.0) beating both the top bucket
(0.95) and the headline spread (0.82). The timing strategy loses to never trading.
The similarity gradient is flat: Q1–Q4 Sharpes are noise (0.92 / 0.66 / 0.83 /
0.66); only Q5 separates (0.28). The spread is evidence that dissimilar months
differ in exposure, not that similar months forecast well.

---

## Five tests, all pointing the same way

| # | Test | Result |
|---|---|---|
| 1 | Pooled forecast regression, 2,880 factor-months | β = **−0.003** (t = −0.17) — a precise zero |
| 2 | Conditional skill on 5 analog-quality axes | all insignificant, **\|t\| < 0.65 on every axis** |
| 3 | Tilt vs timing (Grinblatt–Titman) | spread timing **0.90%/yr, t = 1.04**; ~65% is static tilt |
| 4 | Invariance across 17 build configurations | **0 of 17** show significant timing |
| 5 | Exposure-matched placebo | not rejected (spread p = 0.19) — *weakest of the five* |

On an earlier data vintage the placebo *beat* the real strategy; on the current
vintage real Q1 sits above the placebo mean (p = 0.14). Conclusion unchanged;
placebo is weaker evidence than it first appeared — and that flip is itself an
instance of finding 6 below.

**Sixth (practical):** Jan-2026 → Jun-2026 vintage refresh, same code and 480
months, moved Q1 Sharpe by **0.134** (cross-vintage corr **0.83**). Long-only
moved **0.002** (corr **0.9999**). The strategy is ~59× more sensitive to routine
revisions than its benchmark — a sign-based rule flips near zero.

Momentum is long in **480 of 480 months**, so its timing contribution is exactly
zero, yet it supplies about a quarter of Q1's return as pure static exposure.

---

## Why it happens

The distance metric is not regime-neutral. Every state variable is a standardised
12-month change, so extreme months are far from *everything*. Q5's month-to-month
membership overlap is **0.82**; October 2008 sits in it for **96%** of eligible
evaluation months. A near-fixed crisis bucket produces near-fixed signals that
differ from Q1 in *exposure*: +26pp market and +50pp profitability — the two
highest-premium factors. **The "anti-regime" is a standing underweight of those
factors, not an anti-forecast.**

Sub-periods: the spread survives post-2010 in aggregate but is **negative in the
2020s** while long-only stays positive; long-only beats the spread in every decade
except the 2010s.

---

## Post-publication out-of-sample

Over the 17 months after the paper's sample (genuinely untouched by the paper),
the spread Sharpe is **1.33** vs long-only **0.87** — opposite the in-sample
pattern. SE ≈ ±0.84, so the interval spans roughly −0.3 to +3.0; it cannot settle
skill vs luck. Reported at full strength because it runs against the conclusion.
Worth revisiting at three to five years.

As of May 2026 the nearest analogs are July 2021, April–May 2004, April 2010, and
September 2021 — a post-stimulus recovery grouping, not a stress grouping.

---

## Regime detection (Task 3)

The project's EWMA phase labels are ultra-unstable (median episode about
**1–4 months**, high flip rate), so many Task 3 nulls could have been measuring
the labelling rule rather than the market. Eight detectors were raced on one
protocol with expanding thresholds: jump model reaches ~24-month episodes, but
**no detector produces a significant conditional Sharpe gap** (largest Holm
p ≥ 0.81). Persistence and recall trade off; neither "falling autocorrelation"
nor "critical slowing down" settles economically.

Regime-age effects appear under one labelling persistence and vanish under
another — **unanswerable with labels this construction-sensitive**; not reported
as supported or refuted.

---

## The regime label, tested on its own terms

Separable from whether *analogs* forecast: is the regime *label* worth
conditioning on? Full detail in REPORT §12.

| Question | Result |
|---|---|
| **Which factors to hold in which regime** | **No.** 0 of 24 cells survive Holm; joint permutation finds *less* structure than shuffled labels (p = 0.58); regime-conditional strategy −0.06 Sharpe OOS |
| **Front end** — can a shift be predicted? | **No.** Lift by threshold 1.07 → 1.21 → 1.16 → **0.96 → 0.97** — worst exactly where confidence is highest |
| **Back end** — enter after a shift? | **Promising, then fails out of sample** — see below |

### The one result worth continuing

Enter the market one month after an EWMA-detected shift, hold a year:
**+8.3%/yr** above the market's unconditional mean (p = 0.017 vs randomly placed
windows). Beats simpler triggers on identical geometry:

| Trigger | Excess |
|---|---|
| **EWMA regime shift** | **+8.3%/yr** |
| single month < −7% | +3.3%/yr |
| trailing vol > 90th pct | +1.5%/yr |
| trailing 12m return < −10% | **−4.5%/yr** |

Buying after a drawdown *loses*. Effect sits in the market, not market-neutral
factors. Then: **1985–1999 +11.0%/yr, 2000–2009 +11.3%/yr, 2010–2026 +1.8%/yr
(p = 0.35).** Twenty-five years of excess, then nothing — too few late shifts to
separate edge decay from a bad decade for stress-signal waiting. Promising and
unconfirmed, not a finding.

---

## What generalises beyond this paper

- **A long–short spread between buckets is not a test of the signal** unless the
  legs are exposure-matched. The right null is an exposure-matched portfolio with
  the signal destroyed, not zero.
- **Distance metrics on standardised change variables are not regime-neutral.**
  Extremes are far from everything; the most-dissimilar bucket converges on a
  fixed crisis set. Membership-stability detects this in one line.
- **Sign-based signals inherit data fragility.** `sign(estimate)` flips when a
  revision crosses zero — hence ~59× more vintage sensitivity than the benchmark.

---

## Limitations

- Grinblatt–Titman timing uses full-sample means: "was there timing in this
  history," not "could it have been traded."
- Q1 matches the paper; the spread does not (0.48 vs 0.82); cause unresolved.
  Invariance (0/17 significant timing across Q1 0.63–0.92) limits the damage to
  the *level*, not the decomposition.
- No transaction costs anywhere; if returns are static exposure, costs would only
  widen the gap vs buy-and-hold.
- Placebo and some point estimates moved under a routine vintage refresh; treat
  single-vintage drama cautiously.

---

## Two defects found in the original code

Both affected results previously recorded as successes.

- **`efficacy_score.py:190`** sized the month's position with the T→T+1 return
  about to be earned — look-ahead. Now raises unless `allow_lookahead=True`.
- **`regime_labels.py:82`** set phase thresholds from full-sample percentiles
  while gating was on, so the backtest used future data. Gating now defaults to
  expanding thresholds.

---

## Reproducing

```bash
pip install -r requirements.txt
python run_all.py --list        # what runs, in what order
python run_all.py               # rebuild every exhibit from cached inputs
python run_all.py --refresh-data  # also re-download (changes the numbers)
```

`FINDINGS.pdf` is a print of this file (no `run_all` step). Rebuild with headless
Chrome, e.g. render the markdown to HTML then
`google-chrome --headless --print-to-pdf=reports/research/FINDINGS.pdf <html>`.

Full methods, tables, and exhibits: [`REPORT.md`](REPORT.md) / `REPORT.pdf`.
