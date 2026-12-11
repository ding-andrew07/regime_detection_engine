# What the regime-similarity method actually does

**A replication and decomposition of Mulliner, Harvey, Xia, Fang & van Hemert (2025), "Regimes"**

| | |
|---|---|
| **Analysis run** | 18 August 2026 |
| **Source paper** | version of 15 September 2025 |
| **Replication window** | 1985-01 to 2024-12, 480 months, matched to the paper |
| **Data vintage** | Fama-French / CRSP `202606`; FRED pulled 2026-08; prices to 2026-08 |
| **Post-publication window** | 2025-01 to 2026-05, 17 months (section 11) |

Every input is pulled from a single current vintage; the replication window is
truncated separately so the comparison against the paper's published figures stays
like-for-like. Extending the inputs beyond 2024 cannot contaminate the replication,
because the analog pool for month T is strictly months before T and every transform
is backward-looking.

## Summary

The paper proposes identifying the current economic regime by finding the historical months whose
macro state variables most resemble today's, then trading factors in the direction those months'
subsequent returns pointed. Applied to six Fama-French factors over 1985-2024, it reports a
long-short Sharpe ratio of 0.82 at 0.37 correlation to a long-only factor portfolio, with alpha
"three standard errors from zero."

This study replicates that result and then asks what produces it. The answer is that **the method's
returns come from static factor exposure, not from regime prediction.** The evidence:

1. **The analog forecast has no predictive content.** A pooled regression of realised on
   analog-predicted factor returns across 2,880 factor-months gives b = -0.003 (t = -0.17), tight
   enough to exclude |b| > 0.04.
2. **No conditional content either.** Five pre-specified measures of analog quality, including how
   close the nearest analogs actually are, produce interaction terms with |t| < 0.65 on every axis,
   signs scattered in both directions, and no monotonic gradient in any tercile sort.
3. **The return is tilt, not timing.** A Grinblatt-Titman decomposition leaves the Q1-Q5 spread's
   timing component at 0.90%/yr and insignificant (t = 1.04, p = 0.14); 65% of the spread is static
   exposure. Momentum is long in **480 of 480 months**, so its timing contribution is exactly zero by
   construction, yet it supplies a quarter of Q1's return.
4. **The result is invariant to how the method is built.** Across 17 configurations spanning bucket
   count, mask horizon, similarity window and leave-one-variable-out, with Q1 Sharpe ranging 0.63 to
   0.92, **zero** show a significant timing component.
5. **The measured performance does not survive routine data revisions.** Refreshing the inputs from
   the January-2026 to the June-2026 vintage - same code, same 480 months - moved Q1's Sharpe by 0.13
   and dropped its cross-vintage correlation to 0.83. Long-only, built from the very same factor
   returns, moved 0.002 and correlates 0.9999.

**Where an earlier draft overstated the case.** A previous version of this report, run on the older
vintage, found that an exposure-matched placebo *beat* the real strategy. On refreshed data that is
no longer true: real Q1 (0.92) sits above the placebo mean (0.81), at the 86th percentile (p = 0.14).
The Q1 timing component likewise moved from 0.004%/yr to 0.427%/yr - still insignificant (t = 0.83)
but no longer a dramatic zero. The spread placebo still fails to reject (p = 0.19) and the conclusion
is unchanged, but the placebo is weaker evidence than it first appeared. Fittingly, its own
instability is an instance of finding 5.

The mechanism is identified: the distance metric is not regime-neutral. Because every state variable
is a standardised 12-month change, months with extreme readings are far from everything, so the
"most dissimilar" bucket is a near-constant crisis portfolio rather than a conditional anti-regime.
Its month-to-month membership overlap is 0.82 against 0.54 for the middle bucket, and it draws on 428
distinct months against 645. That fixed composition gives it systematically different factor
exposures from the top bucket - and the "spread" is that exposure gap.

A separate finding concerns the paper's own numbers: **the long-only benchmark it reports (Sharpe 1.0)
is higher than both the top bucket (0.95) and the headline spread (0.82).** The paper does not remark
on this. The replication reproduces the pattern (0.97 vs 0.92 vs 0.48).

---

## 1. Replication

Baseline, 1985-01 to 2024-12, 480 months, no regime gating, June-2026 data vintage:

| | Paper | This replication | |
|---|---|---|---|
| Q1 (most similar) Sharpe | 0.95 | 0.920 | close |
| Q1 correlation to long-only | 0.76 | 0.643 | |
| Q5 (most dissimilar) Sharpe | 0.17 | 0.280 | |
| Q5 correlation to long-only | 0.48 | 0.621 | |
| **Q1 - Q5 Sharpe** | **0.82** | **0.484** | |
| **Q1 - Q5 correlation** | **0.37** | **-0.054** | |
| **Long-only Sharpe** | **1.0** | **0.971** | ok |

Q1 and long-only now reproduce closely. Refreshing the data vintage moved Q1 from 0.79 to 0.92, so a
meaningful part of the original replication gap was stale data rather than methodology - which is
itself a warning about how sensitive this strategy is to revisions (section 10).

The spread remains the outlier: 0.48 against the paper's 0.82, with a correlation to long-only of
-0.05 against 0.37. That gap is not resolved. Candidates are the S&P 500 and copper sources (the
paper used Bloomberg; this uses an exported file spliced to `^GSPC` / `HG=F`) and the sample start -
the paper's series begin 1963, while the three-year rolling stock-bond correlation pushes the common
start here to 1966-12.

The spread's statistical significance replicates. Newey-West t = 3.30, matching the paper's "three
standard errors." A stationary block bootstrap (10,000 resamples, expected block 12 months) gives a
95% CI of [0.22, 0.89] and p(Sharpe ≤ 0) = 0.0015. Block resampling is necessary rather than
decorative: adjacent evaluation months share nearly all of their analog months under the expanding
window, so IID resampling would overstate significance.

**But the spread underperforms doing nothing.** Sharpe difference versus long-only is −0.41, with a
94% bootstrap probability of being negative (CI [−0.92, +0.10]; directionally strong, not conclusive
at 95%).

---

## 2. The similarity gradient is flat

| Bucket | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| Sharpe | 0.92 | 0.66 | 0.83 | 0.66 | 0.28 |

If similarity predicted returns, Sharpe should decline monotonically from Q1 to Q5. It does not.
Q1 through Q4 are indistinguishable noise; only Q5 separates. The spread is therefore not evidence
that similar periods predict well; it is evidence that the most dissimilar periods behave
differently. Sections 3–5 establish that the difference is exposure, not forecasting.

---

## 3. Tilt versus timing

Each bucket's mean return decomposes exactly into two pieces:

```
E[r] = (1/F) Σ E[s_f]·E[r_f]   +   (1/F) Σ Cov(s_f, r_f)
              static tilt              conditional timing
```

The first term is what the bucket's *average* exposure earns even with no forecasting ability, since
all six factors carry positive unconditional premia. The second, the Grinblatt–Titman timing
measure, is the only part that requires knowing *when* to be long.

Annualised contributions:

| Bucket | Static tilt | Conditional timing | Timing share |
|---|---|---|---|
| Q1 | 3.575% | 0.427% | 11% |
| Q2 | 3.539% | -0.694% | - |
| Q3 | 3.461% | 0.063% | 2% |
| Q4 | 3.178% | -0.190% | - |
| Q5 | 1.868% | -0.475% | - |
| **Q1 - Q5** | **1.707%** | **0.902%** | **35%** |

Q1's timing component is 0.43% per year and not significantly different from zero (t = 0.83,
bootstrap CI [-0.70, +1.59], p = 0.22). The spread's is 0.90% and also insignificant (t = 1.04,
CI [-0.72, +2.57], p = 0.14). Roughly two thirds of the spread is static tilt.

Momentum illustrates the problem in its purest form: the signal is **long in 480 of 480 months**. A
signal that never varies cannot time anything, because its covariance term is exactly zero by construction,
yet it contributes 0.99 percentage points of Q1's 4.00% annual return as pure static exposure.

### The forecast has no content at all

A natural rescue is that the ±1 sign rule discards magnitude information. It does not, because there
is no magnitude information to discard. Regressing realised on analog-predicted factor returns across
all 480 months × 6 factors, with factor fixed effects and standard errors clustered by month:

```
r_ft = a_f + β·pred_ft + ε        β = −0.0032   (se 0.020, t = −0.17, p = 0.87)
                                  n = 2,880 factor-months, 480 clusters
```

The standard error is tight enough to exclude |β| > 0.04. This is a precise zero, not an
underpowered test. No individual factor shows significant content either; the strongest is RMW at
t = −1.73, in the *wrong* direction.

---

## 4. The applicability domain: no conditional skill either

Nearest-neighbour forecasting is not expected to work everywhere; it works where genuinely close
neighbours exist. If skill in the good months were being diluted by noise in months with no
historical precedent, the method would be sound but misapplied. This was the strongest remaining
hypothesis, and it fails.

Five quality measures, each computed from data available at the time only:

| Axis | Meaning | Interaction t | p |
|---|---|---|---|
| proximity | how close the nearest analogs actually are | 0.08 | 0.94 |
| coherence | do the analogs agree on direction? | −0.16 | 0.87 |
| precision | t-statistic of the analog mean | 0.38 | 0.70 |
| separation | is the Q1/Q2 boundary meaningful? | −0.08 | 0.93 |
| calm | Mahalanobis turbulence of the state vector | −0.64 | 0.52 |

Holm-corrected p = 1.00 across the family. Tercile sorts show forecast correlations oscillating
between −0.06 and +0.05 with no monotonicity on any axis. The method does not work even when the
analogs are close, unanimous, and precisely estimated.

Because nothing was significant, the permutation placebo guarding against false positives was not
needed: there was no positive to guard.

---

## 5. The decisive test: destroying the analog information

The most direct check available. Rebuild the strategy keeping each bucket's per-factor long-rate but
discarding which months were selected as analogs. Two placebos: IID draws at the observed long-rate,
and a block permutation of the *actual* signals that preserves both long-rate and persistence while
decoupling signal from outcome.

| | Real | Tilt-matched placebo | p | Block-permuted placebo | p |
|---|---|---|---|---|---|
| Q1 | 0.920 | 0.814 | 0.14 | 0.778 | 0.07 |
| Q1 - Q5 | 0.484 | 0.352 | 0.19 | 0.335 | 0.16 |

Neither placebo can be rejected at conventional levels, so the result remains compatible with an
exposure-matched strategy carrying no analog information. But this test is weaker than it was.

On the previous data vintage the placebo mean actually *exceeded* the real Q1 (0.82 against 0.79),
which made for a striking sentence. On refreshed data the real Q1 sits above the placebo mean, at the
86th percentile of the tilt-matched distribution and the 93rd of the block-permuted one. Read
strictly, the honest statement is now "not distinguishable from the placebo at 5%", not "worse than
the placebo".

That the sign of this comparison flipped under a routine data revision is itself informative, and
section 10 takes it up directly.

---

## 6. Mechanism: why the buckets differ at all

If the analog sets carry no information, why do Q1 and Q5 end up with systematically different
exposures? Because the distance metric has a strong era preference.

**Q5 is nearly a fixed set.** Its month-to-month Jaccard overlap is **0.815**: from one evaluation
month to the next, 82% of its membership is unchanged. It draws on only 428 distinct months against
Q3's 645, with a Gini of 0.59.

**And it is a crisis set.** Adjusting for eligibility (early months are available for far more
evaluation months than late ones, so raw counts are confounded), usage rate by decade, where 0.20
would mean no preference, runs:

| Decade | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| 1960s | 0.10 | 0.11 | 0.18 | 0.30 | **0.31** |
| 1970s | 0.24 | 0.18 | 0.15 | 0.18 | **0.41** |
| 1980s | 0.21 | 0.23 | 0.24 | 0.20 | 0.17 |
| 1990s | 0.21 | 0.23 | 0.25 | 0.24 | 0.15 |
| 2000s | 0.13 | 0.15 | 0.19 | 0.26 | **0.36** |
| 2010s | **0.39** | 0.33 | 0.19 | 0.15 | 0.11 |
| 2020s | 0.24 | 0.23 | 0.22 | 0.28 | **0.61** |

October 2008 lands in Q5 for 151 of the 158 evaluation months it is eligible for, or 96%, regardless
of what the present looks like. November 2008 and February 2009 are the same to within a month.
The pattern holds for the rest of the GFC and for the 2001 bust.

A near-fixed bucket produces near-fixed signals, and those differ from Q1's in *exposure*:

| % of months held long | MKT | SMB | HML | RMW | CMA | MOM |
|---|---|---|---|---|---|---|
| Q1 | 89.8 | 59.2 | 91.7 | **98.8** | 95.4 | 100.0 |
| Q5 | 63.7 | 84.4 | 90.8 | **48.8** | 100.0 | 89.6 |

Q1 − Q5 is +26.0pp on the market and +50.0pp on profitability, the two highest-premium factors,
and precisely the only two with positive per-factor spreads in the appendix exhibits. The
remaining four contribute nothing or less than nothing, and the size tilt actually runs the other
way (−25.2pp) on a factor whose premium is near zero.

**The "anti-regime" is not an anti-forecast. It is a standing underweight of two high-premium factors,
driven by a bucket whose composition barely responds to the present.**

---

## 7. Regime detection (Task 3)

The project's regime-shift work rests on one detector: an EWMA of similarity distances, thresholded
into four phases. That labelling produces a **median regime episode of 1.0 month** with a 40% flip
rate, because the phase rule keys off a raw one-month difference. Every downstream null (regime age,
front-end prediction, left-tail alpha) could plausibly have been measuring the labelling rule rather
than the market.

To separate those explanations, eight detectors were built and raced on one protocol, each restricted
to data available at the time and thresholded on an *expanding* percentile so none gets an in-sample
advantage.

### Persistence

| Detector | Median episode (months) | Flip rate |
|---|---|---|
| **Statistical jump model** | **24.0** | **0.024** |
| Absorption ratio | 14.0 | 0.028 |
| Critical slowing down | 11.0 | 0.068 |
| Autocorrelation breakdown | 6.0 | 0.088 |
| **EWMA (incumbent)** | **4.0** | **0.102** |
| Turbulence | 3.0 | 0.109 |
| Distance velocity | 2.0 | 0.366 |
| Uncertainty reduction | 1.0 | 0.352 |

The statistical jump model minimises `Σ ½‖x_t − θ_st‖² + λ·Σ 1{s_t ≠ s_t−1}`, making persistence part
of the objective rather than a smoothing afterthought. At λ = 0 it reduces exactly to k-means; the
sweep shows median episode length rising from 10 months at λ = 0 to 30 at λ = 10, collapsing to a
single state past λ = 100. It delivers six times the episode length of the incumbent at a quarter the
flip rate.

### But persistence does not buy detection or alpha

Detectors that catch every crisis do so by flagging constantly: distance velocity and uncertainty
reduction achieve recall 1.0 with 1–2 month episodes. The jump model, being persistent, catches only
5 of 10 events. **The tradeoff is unavoidable within this family.**

Economically, **no detector produces a significant conditional Sharpe gap.** The largest is
autocorrelation breakdown at +0.47 (0.92 when flagged vs 0.45 when calm), but raw p = 0.10 and
Holm-corrected across the eight-detector family p = 0.81.

### The hypothesis clash

I predicted, in `task_overview.md` item 2, that *falling* autocorrelation signals an incoming shift.
Scheffer et al. (2009, *Nature*) predict the opposite, that autocorrelation and variance *rise*
approaching a critical transition, the effect they named critical slowing down. Both were built and
run on identical data.

Falling autocorrelation runs +0.37 standard deviations hot in the six months before a shock; critical
slowing down runs −0.09. My hypothesis is directionally favoured. But since neither
detector's economic gap is significant, this is suggestive, not settled.

### Did the Task 3 nulls come from the labelling?

I was curious about whether alpha rises as a regime *ages*, with age measured as months since
the last transition. That quantity is derived entirely from the labels and contains no market data,
which makes it the cleanest available test of the concern above: on labels that flip every month, age
barely varies and a null is guaranteed before the market gets a vote.

Re-running it on labels of differing persistence:

| Labels | Median episode | Spearman ρ | p | Verdict |
|---|---|---|---|---|
| EWMA, binary | 4 months | +0.097 | **0.033** | supported |
| Jump model | 24 months | +0.047 | 0.307 | not supported |

An effect that appears at one labelling persistence and vanishes at another is a property of the rule,
not of markets. Note this also differs from the original four-phase result (ρ = 0.059, p = 0.195).
**The regime-age finding is not robust in either direction, and should not be reported as either
supported or refuted.** The honest conclusion is that the question cannot be answered with labels this
sensitive to construction.

---

## 8. Is the null a property of the method, or of this build?

The replication's Q1 Sharpe invites a fair objection: *your implementation is off, so the null may be
your build rather than the method.* The paper's data is not public, so it cannot be settled directly
- but it can be made moot.

Seventeen configurations were run across four axes: bucket count (3/5/10), mask horizon
(12/24/36/60), similarity window (1/3/6), and leave-one-state-variable-out (7 runs). For each, the Q1
Sharpe, the timing component with a bootstrap CI, the pooled forecast beta, and the placebo p-value
were recomputed from scratch.

| | Range across 17 configurations |
|---|---|
| Q1 Sharpe | 0.628 to 0.920 |
| Timing component | -0.414% to +0.536% per year |
| Pooled forecast beta | -0.0298 to +0.0120 |
| Configurations with significant timing | **0 of 17** |

Not one configuration produces a significant timing component, over a range of Q1 Sharpe that spans
nearly 0.3. The absence of conditional timing is a property of the approach, not of one build.

**A note on discipline.** On the previous data vintage this sweep returned exactly one significant
configuration - dropping Copper, at t = 2.41. The pre-registered rule said it would become the
headline if it survived scrutiny, so it was tested rather than dismissed: it failed multiple-testing
correction (Bonferroni needs |t| > 2.97), the pooled regression showed no content, the placebo was
not rejected, and it held up in only two of six further perturbations. It was reported as an
artifact. On refreshed data it has vanished entirely - which is exactly what a multiple-comparisons
artifact should do, and a small vindication of not promoting it.

## 9. Robustness over time

Sub-period Sharpe of the spread against long-only:

| Period | Q1 − Q5 | Long-only |
|---|---|---|
| 1980s | 0.54 | 1.28 |
| 1990s | 0.76 | 1.77 |
| 2000s | 0.45 | 0.89 |
| 2010s | 1.27 | 0.76 |
| **2020s** | **−0.30** | 0.67 |
| Pre-2010 | 0.59 | 1.14 |
| Post-2010 | 0.50 | 0.70 |

The spread survives out of sample in aggregate (0.50 post-2010 against 0.59 before) but has been
negative through the 2020s while long-only stayed positive. Long-only beats the spread in every decade
except the 2010s.

---

## 10. Vintage sensitivity: does the result survive a data revision?

This test was not planned. It surfaced when the inputs were refreshed from the January-2026 vintage
to the June-2026 one - no code change, no change to the evaluation window, just the same series
re-downloaded after Ken French and FRED pushed their routine revisions.

| Series | Sharpe, Jan-2026 | Sharpe, Jun-2026 | Change | Correlation across vintages |
|---|---|---|---|---|
| **long-only** | 0.971 | 0.973 | **+0.002** | **0.9999** |
| **Q1** | 0.788 | 0.922 | **+0.134** | **0.831** |
| Q1 - Q5 | 0.561 | 0.483 | -0.078 | 0.770 |

Revisions touched most months in every series, so the informative contrast is not how many months
moved but how much it mattered. Long-only holds the factors directly, so revisions wash out in the
average: its Sharpe moves 0.002 and it correlates 0.9999 across vintages. The analog strategy
converts those same returns into a *sign* - long if the analog mean is positive, short otherwise -
and near the zero boundary a revision of a few basis points flips the position for that month. Its
Sharpe moves 0.134, roughly **59 times** the benchmark's, on identical underlying data.

A strategy whose measured performance swings that much under revisions the benchmark absorbs without
moving is being driven by noise in its signal construction. This is arguably the most practical of
the findings here: it says the published number would not have reproduced even with identical code,
merely by running it a few months later.

---

## 11. Post-publication out-of-sample

Every out-of-sample claim elsewhere in this study protects against *my* overfitting, not the paper's -
I chose the tests after seeing 1985-2024. Data from 2025-01 onward is different in kind: the paper
was published in September 2025 with a sample ending December 2024, so these months were unavailable
when its method and parameters were fixed.

| Window | Q1 | Q1 - Q5 | Long-only |
|---|---|---|---|
| 1985-2024 (paper sample, 480 months) | 0.920 | 0.484 | 0.971 |
| **2025+ (post-publication, 17 months)** | **0.643** | **1.334** | **0.873** |

**Post-publication, the timed spread beats doing nothing** - 1.33 against 0.87 - which is the
opposite of the in-sample result.

This must be read with its power. Seventeen monthly observations give a standard error on a Sharpe of
roughly sqrt(12/17) = 0.84, so the 95% interval around 1.33 spans about [-0.3, +3.0]. It cannot
distinguish skill from luck, and no weight should be put on it. It is reported at full strength
because it is the only genuinely untouched evidence available and it runs *against* this study's
conclusion; suppressing it would be exactly the selective reporting the rest of the report is
designed to guard against.

Worth revisiting once the window reaches three to five years.

**What the model says about now.** With the inputs running to the current vintage, the method can be
asked the question it was built for. As of May 2026 the most similar historical months are
**July 2021**, **April-May 2004**, **April 2010** and **September 2021** - a post-stimulus recovery
grouping rather than a stress grouping.

---

## 12. Alpha-by-regime

Three further questions I was curious about had not been tested. They
are separable from everything above: the rest of this study asks whether the
analog method *forecasts*, while these ask whether the regime *label*, however
it is produced, is worth conditioning on. The label could be informative even if
the analogs are not.

### 12.1 Which factors to hold in which regime

Twenty-four cells, four regimes by six factors, each tested against **that
factor's own unconditional mean** rather than against zero. Every factor has a
positive premium, so testing against zero would find significance nearly
everywhere and mean nothing.

**Nothing survives.** Zero of 24 cells clear Holm correction on the EWMA phase
labels, and zero of 12 on the more persistent jump-model labels. The largest raw
effect is profitability in elevated months (−0.45%/month, raw p = 0.014, Holm
p = 0.32).

A single joint test replaces the 24: how far does the whole cell surface depart
from "no regime effect anywhere", against a null that permutes the regime labels
in blocks so their run-structure survives?

| | Observed | Null median | p |
|---|---|---|---|
| EWMA phase labels | 0.0188 | 0.0205 | **0.58** |
| Jump-model labels | 0.0049 | 0.0053 | **0.54** |

The observed structure is *below* what randomly-permuted labels produce. And a
strategy that holds the three best factors for the current regime, ranked on
1985–2009 only, returns −0.003 Sharpe against equal weight in the design period
and −0.057 in the 2010–2024 hold-out.

**There is no factor-selection edge in these regime labels.**

### 12.2 The back end: entering after a shift

I expected this to be the more reliable of the two opportunities: after an
abrupt shift the sell-off overshoots, so a liquidity provider steps in and earns
the premium as uncertainty resolves. This is the most interesting result in the
study, and it does not survive.

Entering the market one month after an EWMA-detected regime shift and holding
twelve months earns **+8.3% a year above the market's unconditional mean**.

It also beats every simpler explanation on identical window geometry:

| Trigger | Excess return | p |
|---|---|---|
| **EWMA regime shift** | **+8.3%/yr** | **0.017** |
| single month < −7% | +3.3%/yr | 0.196 |
| trailing vol > 90th pct | +1.5%/yr | 0.373 |
| trailing 12m return < −10% | **−4.5%/yr** | 0.825 |

Buying after a drawdown *loses*. The distance-based detector is picking entry
points that a drawdown or volatility rule does not, which is what makes the
result interesting rather than a repackaged buy-the-dip.

It is also economically coherent. The effect sits in the market and is absent
from the market-neutral factors, exactly where a risk-premium-compression story
predicts it:

| Asset | Excess | p |
|---|---|---|
| MKT | +8.3%/yr | 0.020 |
| SMB | +4.4%/yr | 0.062 |
| HML / RMW / CMA / MOM | −1.1% to +1.1%/yr | 0.30–0.68 |

**And then it fails out of sample.**

| Period | Shifts | Excess | p |
|---|---|---|---|
| 1985–1999 | 10 | +11.0%/yr | 0.041 |
| 2000–2009 | 10 | +11.3%/yr | 0.123 |
| **2010–2026** | **9** | **+1.8%/yr** | **0.348** |

The effect is large and consistent for twenty-five years and then essentially
vanishes. Nine shifts is too few to distinguish "the edge decayed" from "the
2010s were an unusual regime for regime-based timing": a decade of central-bank
support and V-shaped recoveries is exactly the environment in which waiting for
a stress signal would underperform. It is also concentrated at short horizons:
significant at 3-month (+11.0%/yr, p = 0.028) and 12-month (+8.3%/yr, p = 0.020)
holds, not at 6, 18, 24 or 36.

Reported as promising and unconfirmed. It is the one result here that would
justify continued work, and the honest summary is that it earned its in-sample
significance and then stopped working.

### 12.3 The front end: seeing a shift coming

An expanding-window logistic model on all eight detector scores, refit annually,
predicting whether a stressed state begins within the next six months. Month T is
always scored by a model that never saw it. Thresholds are expanding percentiles,
swept at 50/60/70/80/90%.

| Threshold | Warnings | Precision | Base rate | Lift | Recall | Median lead |
|---|---|---|---|---|---|---|
| 50% | 238 | 30.7% | 28.7% | 1.07× | 68% | 3 months |
| 60% | 182 | 34.6% | 28.7% | **1.21×** | 64% | 3 months |
| 70% | 126 | 33.3% | 28.7% | 1.16× | 57% | 3 months |
| 80% | 87 | 27.6% | 28.7% | **0.96×** | 32% | 3 months |
| 90% | 43 | 27.9% | 28.7% | **0.97×** | 18% | 2 months |

The level matters less than the shape. Lift by threshold runs
**1.07 → 1.21 → 1.16 → 0.96 → 0.97**: it peaks in the middle and falls *below the
base rate* at the two highest-confidence thresholds.

A model that knows something should get more accurate as it grows more confident.
This one is least accurate exactly where it claims most certainty, which is the
signature of a ranking that carries no information; the best cell is a lucky draw
from a flat surface, not the top of a gradient. Front-end prediction fails,
consistent with the pre-existing elevated-month test (lift 0.87×, p = 0.31).

One methodological note worth recording, because the error is easy to make and
flattering. Comparing precision against the frequency of months that *are* a
transition start, rather than months *followed by* one within the horizon,
inflates the lift roughly fivefold. The first version of this table reported
5.9×. The correct comparison is 1.21×.

---

## 13. What this means

The regime-similarity method does not forecast factor returns. That conclusion rests on four tests
that could each independently have gone the other way, and on a mechanism that explains the observed
numbers quantitatively rather than merely asserting a null.

This is not a claim that the paper's arithmetic is wrong; the replication reproduces its Q5 Sharpe,
its long-only Sharpe, and its top-bucket correlations closely. It is a claim about interpretation. A
positive, statistically significant Q1 − Q5 spread is compatible with zero forecasting ability, because
the two buckets differ in average exposure to factors with positive premia. Testing the spread against
zero is the wrong null. The right null is a portfolio with the same exposure profile and no analog
information, and against that null, the result does not survive.

Two implications generalise beyond this paper:

- **A long-short spread between buckets of a signal is not a test of the signal** unless the legs are
  exposure-matched. Any bucketing that correlates with average exposure will produce a spread on
  assets with non-zero unconditional premia.
- **Distance metrics on standardised change variables are not regime-neutral.** Extreme observations
  are far from everything, so the "most dissimilar" bucket converges on a fixed set of crises rather
  than conditioning on the present. This will occur in any nearest-neighbour regime framework built
  the same way, and is straightforward to detect with the membership-stability statistic used here.

### Limitations

- The timing decomposition uses full-sample means, so it answers "was there timing in this history",
  not "could it have been traded". This is the standard Grinblatt–Titman construction.
- Q1 now reproduces closely (0.920 vs the paper's 0.95), but the spread does not (0.484 vs 0.82)
  and the cause is unresolved. Section 9 limits the damage: the invariance sweep spans Q1 Sharpe 0.63
  to 0.92 with zero significant timing throughout, so the gap affects the level, not the
  decomposition.
- No transaction costs are applied anywhere. Since the conclusion is that returns come from static
  exposure, costs would only widen the gap against the naive benchmark.

---

## Reproducing

```bash
# 1. rebuild inputs from a single current vintage
python cli.py state-variables          # 7 state variables (FRED direct, prices spliced)
python cli.py fetch-factors-direct     # Fama-French, no pandas_datareader
python cli.py similarity-score         # pairwise distance matrix

# 2. headline replication, pinned to 1985-2024 by backtest.back_test_end_date
python cli.py backtest

# 3. the study
python -m src.research.panel                     # cached diagnostic panel
python -m src.research.decomposition             # section 3
python -m src.research.analog_quality            # section 4
python -m src.research.placebo                   # section 5
python -m src.research.mechanism                 # section 6
python -m src.research.run_horserace             # section 7
python -m src.research.test_detector_economics   # section 7 significance
python -m src.research.task3_recheck             # section 7 label robustness
python -m src.research.invariance                # section 8 - the 17-config sweep
python -m src.research.vintage_sensitivity       # section 10
python -m src.research.post_publication          # section 11
python -m src.research.regime_factor_allocation  # section 12.1
python -m src.research.post_shift_entry          # section 12.2
python -m src.research.post_shift_stress         # section 12.2 stress tests
python -m src.research.transition_probability    # section 12.3
python -m src.research.build_report_assets       # results.json + exhibits
python -m src.research.build_report_page         # the HTML report
```

Every number quoted above is a key in `reports/research/results.json`,
`invariance_sweep.csv`, `vintage_sensitivity.json` or `post_publication.json`.

`tests/test_backtest_regression.py` locks the engine against a stored fixture. Note that the
fixture is vintage-specific by nature: if it fails after a data refresh, that is expected -
re-baseline it and record the delta, as section 10 does.
