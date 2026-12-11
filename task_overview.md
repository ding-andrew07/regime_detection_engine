# Task overview — with outcomes

> **This file is the task history. The conclusions live in
> [`FINDINGS.md`](reports/research/FINDINGS.md) and the full write-up in
> [`reports/research/REPORT.md`](reports/research/REPORT.md).**
>
> Items below carry their outcome inline rather than just a tick, because several
> things marked done turned out to be wrong, and several marked "not supported"
> turned out to be unanswerable rather than answered.

## Where each task landed

| Task | Outcome | Where |
|---|---|---|
| **1. Replicate the paper** | Reproduces at bucket level: Q1 0.920 vs paper 0.95, long-only 0.971 vs 1.0. The spread does not (0.484 vs 0.82) and the gap is unresolved. | REPORT §1 |
| **2. State variables** | Left at the paper's 7. Leave-one-out shows no single variable carries the result. `TB3MS` is used twice (as *Monetary policy* and inside *Yield curve*), so Euclidean distance double-counts it. | REPORT §9 |
| **2. Similarity method** | Euclidean kept. The metric turns out **not to be regime-neutral** — this is the mechanism behind the headline finding, not a footnote. | REPORT §6 |
| **2. Backtest extensions** | Efficacy score **retracted** (look-ahead). Random-long-bias generalised into the placebo test. Magnitude/Bayesian variants became moot once the forecast was shown to have no content to weight. | REPORT §5, §8 |
| **3. Alpha by regime** | The phase labels are too unstable to support the questions asked of them (median episode **1.0 month**, 40% flip rate). Rebuilt with a statistical jump model at 24-month episodes; the nulls do not survive as *answers* — they were never testable. | REPORT §7 |
| **3. Regime detection** | Eight detectors raced on one protocol. None produces a significant conditional Sharpe gap (all Holm p ≥ 0.81). Persistence and recall trade off unavoidably. | REPORT §7 |

## Corrections to items marked ✅ below

| Item | Was recorded as | Actually |
|---|---|---|
| 2.2.2 Efficacy score | "Performs better (SR and corr to LO)" | **Look-ahead bias.** `efficacy_score.py:190` sized each month's position with that month's realised return. Retracted. |
| 3.2.1 / 3.2.2 Regime gating | "✅" | Traded on labels whose thresholds used the full sample, including the future. Now defaults to expanding thresholds. |
| 3-age Regime age | "Not statistically significant" | **Not answerable as posed.** Significant on 4-month-episode labels (ρ = 0.097, p = 0.033), not on 24-month ones (p = 0.31). The result tracks the labelling rule, not the market. |

## Results that changed once they were tested

Adding inference to the regime analyses (`src/regime_shifts/regime_inference.py`)
settled two things that had been read off point estimates:

| Claim | Point estimate | With a block-bootstrap interval |
|---|---|---|
| Crisis onset < resolution ("Ash hypothesis") | Q1: 0.20 vs 1.05 | **Not significant for any of the 7 strategies** (all Holm p = 1.00). Resolution holds 44 months; its interval is [−0.50, +2.79]. |
| Alpha rises with regime age | 0–6: 0.46 → 24+: 0.84 | **Intervals overlap.** The apparent trend is within sampling error. |

Neither is evidence of anything. Both had been reported as findings.

## What was never attempted

Clustering as a regime classifier (the script is descriptive only and orphaned),
HMM, Mahalanobis/metric-learning overlay, jump-regime and turbulence overlays as
*trading* signals, per-regime factor weights, QMJ as a seventh factor, sentiment.
Several of these became moot once the forecast was shown to carry no content —
there is nothing for a better weighting scheme to weight — but they remain open
as method extensions.

---

# **TASK 1: Replicate the Paper**

1. **Identifying regimes**  
	1. Replicate the paper. Identify problems, apply extensions, note assumptions. ✅

# **TASK 2: Extensions & Analysis**

1. **State variables**  
	1. **Choose better state variables that have autocorrelations that aren’t overly persistent or random, and there should be low cross correlation between the variables.**  
	      1. Explore adding macro variables like inflation surprises, employment growth, PMI or industrial production, consumer sentiment, and credit spreads or liquidity indicators.  
	      2. For more distinct clustering, maybe add variables that directly encode regime axes like inflation level/surprise, growth slack (unemployment/output gap), credit spreads, liquidity/financial-conditions indices, or an explicit stress/turbulence measure.  
	      3. Detrending extension ✅ <font color="#92d050">Paper already detrends by converting each state variable to a 12-month change, standardizing on a rolling 10-year window, and capping outliers (±3).  </font>
	   2. Weight state variables dynamically rather than all the same. This can flag some structural changes and down-weight economic variables that become less relevant during certain times. ✅<font color="#92d050">Config</font>

2. **Better Similarity Score Method (regime classification)**
	1. **METHOD 1: Euclidian Distance** ✅<font color="#2DC26B">Paper</font>
	2. **METHOD 2: Clustering Distance (*Do their states cluster?)***
		1. **Clustering** solves the problems that some months may appear similar due to random fluctuations and not true macro resemblance, long-lasting regimes (e.g., 2012–2019 QE) dominate the neighbor count, and outliers (e.g., COVID) distort distances but don’t repeat. Cluster the historical state variables into a finite set of regime centers using algorithms like K-means or Gaussian Mixture Models. These cluster centers become prototypical regimes.  
		2. For any new month like December 2024: calculate its distance to each regime center (rather than all historical months). The closest center indicates which archetypal regime December 2024 resembles most.  
		3. Best practice is to use clustering as a coarse regime filter, then compute similarity within the chosen cluster (or nearest two clusters) using a continuous distance metric rather than relying on cluster labels alone. This keeps regime consistency while preserving the fine-grained ranking of “most similar” periods.
	3. **OVERLAY FOR METHOD 1 & 2 (DISTANCE)**
		1. **Metric learning / covariance-aware Overlay:** Instead of relying on plain Euclidean distance, which treats every state variable as independent and equally scaled, you can use Mahalanobis distance (with a shrinkage covariance estimator for stability). This adjusts the similarity measure so it accounts for the fact that some variables naturally move together (like the yield curve slope and 3-month bills) and that some have larger swings than others (like oil vs. copper). In practice, this prevents the model from double-counting correlated signals or letting a single volatile variable dominate the similarity score. 
	4. **METHOD 3: HMM (ML technique)**
		1. **HMM** can replace the z-score similarity method by learning latent regime structures and transitions directly from the data, enabling more dynamic, probabilistic, and potentially less noisy regime classification.

3. **OTHER OVERLAYS:**
	1. What if we are in a NEW UNIQUE REGIME.   
		1. **Jump-regime overlay (Shu & Mulvey 2025):** Detect jump months (regimes that are unlike any other) and treat them as a separate overlay: either exclude jump months from the analog set or run a jump-only neighbor search so COVID-like episodes don’t pollute calm-regime analogs (you can see how much the strategy drawdowns in 2020).  
		2. **Turbulence/Fragility gating (Kritzman et al. 2012; Kritzman–Kulasekaran–Turkington 2023):** Add a real-time “market turbulence/fragility” score (e.g., Kritzman turbulence or Isolation-Forest on state diffs) as a confidence or leverage knob: down-weight similarity signals or widen the neighbor set (instead of 20% most similar, expand to 40% most similar) when turbulence is high.   
		3. **Ambiguity index for position sizing (Kritzman–Kulasekaran–Turkington 2023):** When the top-k distances are nearly tied, label the month ambiguous and shrink exposure (or diversify across the tied archetypes). This formalizes “low-conviction” states. Add to `back_test.py`: compute a Gini or entropy over regime weights each month; map to a convex exposure scaler.
	2. **Back testing logic**  
		1. Extension: Random long bias to test on the Q1–Q5 spread return series: for the signal generation of each month of each factor choose a random number between 0 and 1 and if it's below 0.75 then go long, short if it's above 0.75. ✅<font color="#92d050">SR degraded a lot and corr to LO remained around the same</font>.  
		    1. "We had this problem in other signals before."  
		    2. Your SR might degrade a lot.  
		2. 1. **Extension:** Compute a monthly “efficacy score” by correlating the factor return forecasts implied by the most-similar historical months with the factors’ realized returns next month. ❌ <font color="#ff0000">**RETRACTED — look-ahead bias.** `efficacy_score.py:190` uses `df_factors.loc[T]`, the T→T+1 return the strategy is about to earn, to size that same month's position. The multiplier is largest exactly when the forecast turns out right. The "performs better" result reflects that bias, not skill. The function now raises unless `allow_lookahead=True` is passed explicitly.</font>
			1. Implement it by bootstrapping the set of similar months 1000 times each month, recomputing the predicted 6-factor return vector each time, averaging those predictions (or the resulting efficacy correlations), and using the averaged efficacy as a smoother confidence multiplier.  
		3. Explore whether **anti-regimes** (most dissimilar 20% of periods) provide distinct alpha signals, perhaps not just as a short leg, but with their own patterns. Track future returns following dissimilar months and analyse for patterns. Do certain factors perform especially well or poorly after dissimilar months? Do they signal regime transitions or late-cycle behavior? E.g., contrarian setups that are ripe for a mean reversion (crowded positioning unwinds)  
		4. Explore whether going LO all 5 quintiles (1/5 each) might be better (ALL NOISE). Might not get a good correlation though. ✅<font color="#92d050">SR is better but correlation to LO is much higher (0.93)  </font>
		5.  Flaw with the paper: when the market is up 20%, it counts as the same signal as when a market is only up 10 bps. **Decide magnitude of signal by factor returns magnitude and see if it improves**  
		6. **Signal strength:** using a Bayesian approach, we treat the average next-month return across all historical months as the prior (the full-history return distribution to support the argument that the entire past contributes to the current regime), and the next-month returns following the most similar historical months (e.g., top 20%) as the likelihood. The final signal is a confidence-weighted blend of these two, producing a smoother, more robust estimate. Confidence is based on the distribution of similar-month returns — strong when the mean is far from zero, skewed, and stable; weak when it's near zero, symmetric, or highly volatile. This yields a continuous signal between \-1 and 1\.  
		7. In different regimes different factors will perform better so have variable weights in the back testing process. Based on historical performance of each factor, assign higher weights for better performing ones (have as parameters).  
		8. Instead of filtering tails out, decompose performance by return buckets: report the strategy’s results separately for normal months (middle 80–90 percent) versus left-tail and right-tail months. This shows whether the edge comes from steady conditions, crash protection, or rebound exposure without deleting the very events regimes are meant to capture.
		9. **New exploration (in appendix):** Add a chart that shows the positions of each factor over time to get a good visualization. Factor position by quintile? How often do we go long or short for each factor? ✅

# **TASK 3: Alpha by Regime Investigation

In a low-volatility regime, risk premiums are compressed: investors feel safe, demand less extra return for holding risky assets, and equity prices climb. The interesting event is the _jump_ into a high-aversion regime. When an unexpected shock hits, investors' risk tolerance collapses and risk premiums widen aggressively as they demand higher returns to compensate for uncertainty. Because this transition is typically abrupt and catches the market off-guard, the resulting sell-off tends to overshoot — prices fall further than fundamentals justify.

This creates two distinct opportunities, with very different levels of difficulty:

1. **Front end — predict before the jump.** The goal is to detect rising transition probability early enough to buy protection cheaply, before the panic. This is hard: unconditionally, a transition happening or not is close to a coin flip (50/50). A model would need to reliably identify when that probability is elevated to make a pre-emptive hedge worthwhile.
2. **Back end — react after the jump.** Once a regime shift has already occurred, the overshoot logic kicks in: the sell-off is likely overdone relative to fundamentals. You can step in as a liquidity provider, earning the risk premium as uncertainty resolves and premiums compress back toward normal. This is the more reliable and actionable use case — you're reacting to something you've already identified, not forecasting something that hasn't happened yet.

The practical implication for this project is that the most valuable output is **confident identification that a regime shift has occurred** (back end), which triggers the liquidity-providing trade. Front-end prediction of _when_ a shift will happen is a secondary, harder problem.

### **Investigation Roadmap**

1. **Prove phase hypothesis** ✅
	1. Implemented four-bucket EWMA labelling in `alpha_by_regime.py`:
		1. **Stable** — EWMA ≤ 40th percentile
		2. **Elevated** — EWMA between 40th and 75th percentile
		3. **Crisis onset** — EWMA > 75th percentile and rising
		4. **Resolution** — EWMA > 75th percentile and falling/flat
	2. Fixed Sharpe: regime mean return normalized by full-sample vol (not within-regime vol)
	3. **Finding:** Onset < resolution Sharpe ordering holds for Q1–Q4, Q1−Q5, and long-only. Most cumulative return comes from stable + elevated; crisis/resolution are smaller slices but Sharpe differs sharply between them.
	4. **Limitation:** Ex post only — back test trades every month unconditionally; we slice returns by regime label afterward. Validates the economic phases but does not trade on them.
2. **Regime-conditional strategy (highest priority)**
	1. Gated back test: full exposure in stable / elevated / resolution; reduced or flat in crisis onset ✅ <font color="#ff0000">**Caveat: the original run used full-sample percentile thresholds (`regime_labels.py:82`), i.e. 1985's exposure depended on data through 2024.** `regime_gating` now defaults to `expanding_thresholds: true`. The gated result was also never a baseline — it cut Q1−Q5 Sharpe 0.56 → 0.32 while trading only 45 of 479 months.</font>
	2. Or "resolution-only" variant: scale up when label = resolution ✅ <font color="#ff0000">Same look-ahead caveat.</font>
		1. However, right now the engine does not:
			1. pick different factors in resolution vs stable;
			2. flip signals by regime;
			3. down-weight factors that fail in crisis/resolution;
			4. build a resolution-specific portfolio
	3.  <font color="#ff0000">Find out what positions to take in which securities depending on the regime label...</font>
3. **Detection quality** ✅
	1. Focus on confident identification that a shift has occurred — not whether average alpha looks right within each regime bucket
	2. Shift detection recall: the share of known crisis events where the labels show `crisis_onset` followed by `resolution` within the configured window after the shock start date.
	3. False positive rate: share of calm (stable) months mislabeled as crisis onset or resolution
	4. Lag: months from a known shock until the first resolution label appears
	5. Label persistence: how often labels flip month-to-month between crisis onset and resolution
	6. Timeline exhibit: EWMA with regime colors over history (GFC, COVID) for visual validation
	7. Front-end test: do elevated months predict crisis onset in the next month?
		1. Hit rate: the share of elevated months that are immediately followed by crisis onset next month.
		2. Baseline: the share of all months (any regime) that are followed by crisis onset next month.
		3. Lift: how many times more (or less) likely crisis onset is after elevated months, relative to the baseline rate.
		4. Fisher exact p-value: the probability that the hit rate and baseline would differ this much by chance alone; low values suggest a real association.
4. **Robustness**
	1. Sensitivity to 40th/75th percentile choices (e.g. 35/70, 45/80)
	2. Smoothed delta (3-month change in EWMA) vs raw month-over-month diff
	3. Rolling/OOS percentile thresholds to reduce in-sample look-ahead in label construction
### **Transition Detection Methods**

1. **EWMA-Based Detection (Already Implemented in Section 4\)**  
	1. Calculate exponentially weighted moving average of global similarity scores  
	2. Rapid increases in EWMA signal regime shifts  
	3. Use 4 lookback periods (12, 24, 36, 48 months) \+ mean  
2. **Autocorrelation-Based Detection**  
	1. **Logic:** High autocorrelation \= STICKY regime → hasn't changed much over time → likely been in this regime for a long time → higher chance of transition  
	2. **Signal:** When autocorrelation starts falling → possible regime shift incoming  
	3. Track autocorrelation patterns of similarity scores or state variables  
	4. Detect when persistence breaks down  
3. **Changing correlation structures, e.g., fixed income slopes vs. equities, as potential early signs of an incoming regime shift**  
4. **Uncertainty Reduction Detection**  
	1. **Logic:** Distance to the last period was larger (high uncertainty) → distance this period is smaller (less uncertainty) → shows entering a new regime  
	2. Measure rate of uncertainty reduction as market "locks in" to a new regime  
	3. . Track how quickly distance to nearest neighbors decreases  
	4. Captures the stabilization phase after a transition  
5. **Distance Velocity Analysis**  
	1. Analyze the time series of average dissimilarity (mean distance to k nearest neighbors)  
	2. Calculate first difference of dissimilarity (velocity of movement through regime space)  
	3. Group observations into quintiles by distance velocity  
	4. **Insight:** Approaching or drifting away from known regimes may correlate with alpha generation or signal confidence  
	5. Reframes regime behavior as a dynamic process rather than static classification  
6. **Transition Probability Framework**  
	1. Develop probabilistic transition scoring (0-100% probability)  
	2. Identify threshold calibration: e.g., "if probability of regime continuing \< 80% → transition incoming"  
	3. Create parameter sweep table: Test different probability thresholds (50%, 60%, 70%, 80%, 90%) and measure:  
		1. Lead time before actual transitions  
		2. False positive rate  
		3. Alpha captured per threshold

### **Other Alpha Decomposition Analysis**

1. **Regime Age Analysis**  ⚠️ <font color="#ff0000">**Labelling-dependent — not answerable as posed.** Re-tested across labels of differing persistence: ρ = +0.097 (p = 0.033, *significant*) on 4-month episodes from binary EWMA labels, but ρ = +0.047 (p = 0.31, *not significant*) on 24-month episodes from a statistical jump model. An effect that appears at one labelling persistence and vanishes at another is a property of the rule, not the market — and the original four-phase result (ρ = 0.059, p = 0.195) is a third answer again. Root cause: `regime_labels.py:85` uses a raw one-month `mean_ewma.diff()`, giving a median episode of 1.0 month and putting 346 of 479 months in the "0-6" bucket. See `src/research/task3_recheck.py`.</font>
	1. **Calculate "months since last transition" for each observation**  
	2. **Group by regime age buckets (0-6 months, 6-12, 12-24, 24+)**  
	3. **Plot alpha generation vs regime age**  
	4. **Test hypothesis: Does alpha increase as regimes age?**  
2. **Left-Tail Event Analysis**  ✅<font color="#00b050">hypothesis is partially supported</font>
	1. **Isolate transitions following left-tail risk events (market crashes, crises)**  
		1. A transition is any month where the phase label changes. Each transition starts an episode that runs until the next label change.
		2. An episode is crisis-linked if both hold:
			1. A known event’s anchor date (`shock_end` by default) falls within 6 months before the transition (`transition_lookback_months`).
			2. Within 12 months after the transition (`post_event_window_months`), the episode enters `crisis_onset` or `resolution`.
		3. Otherwise it is gradual (no nearby known event, or the episode stays in `stable`/`elevated` only).
	2. **Test if post-crisis transitions generate disproportionate alpha**  
	3. **Compare crisis-driven transitions vs gradual transitions**  
	4. **Hypothesis**: the most substantial alpha may be generated near transition points following left-tail risk events, before the new regime stabilizes and excess returns normalize.
		1. Verdict logic:
			1. Supported — crisis-linked 0–6 month Sharpe > gradual 0–6 Sharpe and > stable baseline and Mann-Whitney p < 0.05 at the 6-month window.
			2. Partially supported — crisis-linked beats gradual or stable on Sharpe, but not all three conditions.
			3. Not supported — neither Sharpe advantage holds.
3. **Statistical Significance Testing**  
	1. **Use t-tests or bootstrap methods to determine if differences are statistically significant**
	2. **Calculate confidence intervals for alpha in different regime states**  
	3. **Test null hypothesis: "Alpha is uniform across regime lifecycle"**

## **EXTENSIONS FROM OTHER SOURCES**

1. **Volatility-regime conditioning (Ang & Bekaert 2004):** Run a simple two-state vol regime (high/low) in parallel. Scale the factor-timing signal size based on the state (e.g., same signal, half risk in high-vol state). Keeps the similarity method but recognizes volatility’s structural role.  
2. **“Don’t-time-unless” guardrails (Asness 2016):** Because factor timing is hard, require minimum edge before flipping signs: e.g., mean (similar-month forward returns) must exceed a t-stat (mean relative to variability) or hurdle net of costs (expected return exceeds estimated costs); otherwise default to neutral/benchmark. Also add turnover caps and cool-off windows after sign changes.  
3. **Factor set stress-test & Quality add-on (Asness–Frazzini–Pedersen 2019):** Include QMJ (Quality Minus Junk) as a seventh factor in your out-of-sample checks and specifically test performance during  inflation-heavy windows; log how “resilient” each factor is by regime so you can reweight the basket by regime. E.g., overweigh a factor that has performed better in past inflation heavy regimes when the current regime is inflation heavy.  
4. **“Current-conditions emphasis” via distance weighting (Kaya–Lee–Pornrojnangkool 2010):** Instead of hard quintiles, where each distance in the first quintile gets the same weight (1st most similar and 100th most similar month count equally), give each historical month in the quintile a weight based on how close it is.  
5. **Asymmetric dependence / tail-co-movement feature (Gundersen et al. 2023):** Add a left-tail co-movement macro regime indicator (e.g., local-Gaussian or simple downside-correlation proxy) to the state variables vector to capture stress linkages that aren’t visible in linear correlation—useful for crisis/time-to-hedge cues. In normal times, stocks and bonds may be weakly or negatively correlated, but in crises they often fall together, with correlations spiking just when diversification is needed most. A high downside correlation is therefore a signal of a fragile regime.  
6. **Live implementation hygiene from factor-timing literature:** Borrow process lessons: anchored OOS / walk-forward, no in-sample parameter tuning, cost & slippage stress, and ADV/participation-aware turnover budgeting baked into the backtest so results are “production-credible.”  
7. **Time-series sentiment analysis could add information but is more complex—e.g., analyzing sentiment in 1991 would require historical NLP-compatible data**