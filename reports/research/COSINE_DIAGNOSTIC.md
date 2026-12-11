# Cosine vs Euclidean: does a magnitude-free metric remove Q5 crisis concentration?

A single pre-specified mechanism diagnostic for REPORT §3, "Why the buckets differ at all". It is not a search for alpha.
Code: [`src/research/cosine_diagnostic.py`](../../src/research/cosine_diagnostic.py) · raw output: [`cosine_diagnostic.json`](cosine_diagnostic.json) ·
run with `python -m src.research.cosine_diagnostic`.

**Design.** Only the distance metric changes. Cosine distance is `1 − cos(√w ⊙ x_T, √w ⊙ x_i)`, the dot product of
L2-normalised vectors as in the SimilarityClustering slides, with each dimension scaled by √weight. All weights are
currently 1.0. Everything else is held fixed: the same `df_winsorized` vectors, 36-month mask, 1-month window,
1985–2024 sample, eligibility rule, 5 equal-count buckets and sign rule. The cosine matrix goes into the unchanged
backtest engine through its existing `similarity_scores` argument. No baseline code or cache was modified, the
31 existing tests pass, and the thresholds below were fixed before the run.

## Step 1: baseline reproduction

| Metric | REPORT.pdf | Reproduced |
|---|---|---|
| Nov 2008 in Q5 | 150 of 156 (96%) | **150 of 157 (95.5%)** |
| Q5 vs Q3 month-to-month overlap | 0.81 vs 0.54 | **0.815 vs 0.535** |
| Distinct months ever in Q5 vs Q3 | 428 vs 645 | **428 vs 645** |
| Q1−Q5 Sharpe, NW t | 0.48, t = 2.74 | **0.484, t = 2.74** |

Two small gaps, neither of which affects the evaluated results:

- **Eligibility denominator: 157, not 156.** Under the 36-month mask, Nov 2008 first becomes eligible in Dec 2011.
  Dec 2011 through Dec 2024 is 157 evaluation months. The "156" was hand-typed in
  `src/research/build_report_page.py:650`; nothing computed it. REPORT.md's companion figure, Oct 2008 at 151 of 158,
  is consistent with 157. The count of 150 and the rounded 96% both match. *Corrected after this diagnostic:*
  the page source, `report.html` and REPORT.pdf now read 157. The reprinted PDF differs from the old one only in
  that sentence.
- **The cached matrix is stale for two rows outside the sample.** Rebuilding the Euclidean matrix from
  `df_winsorized.pkl` matches the cache exactly (max |diff| = 0) for every row through Dec 2024. Only the Jul and
  Aug 2026 rows differ, because those state vectors were revised after the matrix was cached. They never enter a
  1985–2024 evaluation, and this exact match is what makes the cosine run use the same vectors as the baseline.

(REPORT.md rounds the Q5 overlap to 0.82 in two places. The exact value is 0.8149, so 0.81, as REPORT.pdf has it, is
the correct rounding.)

## Step 3: comparison

| | Euclidean (baseline) | Cosine |
|---|---|---|
| Nov 2008 in Q5, of eligible months | 150 / 157 = **96%** | 81 / 157 = **52%** |
| *(no-preference rate for any bucket)* | *20%* | *20%* |
| Q5 month-to-month overlap | **0.815** | **0.682** |
| Q3 month-to-month overlap | 0.535 | 0.410 |
| Q5 − Q3 overlap gap | 0.280 | 0.272 |
| Distinct months ever in Q5 | **428** | **622** |
| Distinct months ever in Q3 | 645 | 647 |
| Gini of Q5 membership counts (Q3) | 0.59 (0.43) | 0.43 (0.33) |
| Highest single-month Q5 rate | 0.956 (Oct 2008) | 0.631 (Aug 2001) |
| *For information only:* Q1 / Q5 Sharpe | 0.92 / 0.28 | 0.70 / 0.55 |
| *For information only:* Q1−Q5 Sharpe, NW t | 0.484, t = 2.74 | 0.183, t = 1.08 |

### Top 10 months in Q5

This list uses the pipeline's existing ranking, `mechanism.most_used_months`: share of eligible months spent in Q5,
counting only months eligible at least 60 times. Raw counts are listed separately below because they mostly reward
early months, which are eligible longer.

| # | Euclidean | rate | Cosine | rate |
|---|---|---|---|---|
| 1 | 2008-10 | 151/158 = 0.956 | 2001-08 | 154/244 = 0.631 |
| 2 | 2008-11 | 150/157 = 0.955 | 2001-06 | 155/246 = 0.630 |
| 3 | 2009-02 | 147/154 = 0.955 | 2001-09 | 148/243 = 0.609 |
| 4 | 2009-01 | 147/155 = 0.948 | 2001-07 | 146/245 = 0.596 |
| 5 | 2008-09 | 150/159 = 0.943 | 2001-10 | 142/242 = 0.587 |
| 6 | 2008-12 | 147/156 = 0.942 | 2002-06 | 137/234 = 0.585 |
| 7 | 2001-11 | 215/241 = 0.892 | 2002-08 | 135/232 = 0.582 |
| 8 | 1970-12 | 426/480 = 0.888 | 2001-03 | 143/249 = 0.574 |
| 9 | 2008-03 | 146/165 = 0.885 | 2001-04 | 142/248 = 0.573 |
| 10 | 2001-10 | 214/242 = 0.884 | 2002-07 | 133/233 = 0.571 |

By raw count, the Euclidean top 10 are all 1970–74 months, each in Q5 for 404–426 of 480 evaluation months. The
cosine top 10 by raw count are 1982 and 1974–75 months, at 197–239 of roughly 480.

### Calm months (small vector norms)

These are weighted L2 norms ‖√w ⊙ x‖ over all 697 months from Dec 1966 to Dec 2024. For scale, a vector at 1σ on all
seven variables has norm 2.65.

| | Count |
|---|---|
| Norm < 0.5 | 0 of 697 (0 of the 480 evaluation months) |
| Norm < 1.0 | 15 of 697 (10 of the 480 evaluation months) |
| Smallest norm | 0.65 (Mar 1972) |
| 1st / 5th / 50th percentile | 0.91 / 1.19 / 2.81 |

Reported only, with no adjustment. Near-zero vectors, where cosine direction would be pure noise, essentially do
not occur in this sample.

## What changed and what didn't

Taking magnitude out of the metric clearly loosens Q5's grip on the 2008 crisis. November 2008 drops from 96% of
its eligible months in Q5 to 52%. Q5 now draws on 622 distinct months, nearly as many as Q3's 647, against 428
before. The top Q5 months now peak around 0.6 rather than 0.96. So a large part of *which* months Q5 collects under
Euclidean distance is explained by magnitude, as §3 argues.

It does not make Q5 an ordinary bucket. November 2008 still lands in Q5 at 2.6 times the 20% no-preference rate.
Q5's concentration moves to a new fixed cluster, March 2001 to August 2002, rather than spreading out. Cosine lowers
month-to-month overlap in every bucket measured, yet Q5 stays about 0.27 above Q3, almost exactly the 0.28 gap under
Euclidean distance.

The magnitude story is therefore real but incomplete. Q5 under either metric is more stable than a bucket that is
conditioning on the present. This diagnostic does not identify what drives the remaining stability, and no follow-up
variant was run to find out. The Q1−Q5 spread falls to Sharpe 0.18 (t = 1.08), mainly because Q5's Sharpe rises
from 0.28 to 0.55. That is consistent with Q5 being less crisis-heavy, but factor exposures were not measured here,
and the spread is reported for information only.

## Two-sentence summary

Swapping weighted Euclidean distance for cosine similarity on the same vectors, weights and buckets roughly halves
the crisis concentration in the "most dissimilar" bucket: November 2008 falls from 96% to 52% of eligible months in
Q5 (20% would mean no preference), and Q5 now draws on 622 distinct months against Q3's 647. It does not remove the
anomaly, though: Q5 re-concentrates on 2001–02 and stays about 0.27 more persistent month-to-month than Q3 under
both metrics, so magnitude explains much of *which* months Q5 collects but not why Q5 behaves as a near-fixed set.
