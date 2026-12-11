# Regimes Replication

Replication of regime-based factor timing analysis. Run scripts from the project root via `python cli.py <command>` or directly (e.g. `python src/state_variables/state_variables.py`).

> ## Start here
>
> | | |
> |---|---|
> | **What this concluded** | [`FINDINGS.md`](reports/research/FINDINGS.md) — short summary |
> | **Full write-up** | [`reports/research/REPORT.md`](reports/research/REPORT.md) |
> | **Task history + outcomes** | [`task_overview.md`](task_overview.md) |
> | **Rebuild everything** | `python run_all.py` |
> | **Which regime are we in now?** | `python cli.py current-regime` — see [Current regime](#current-regime) |
>
> Short version: the paper's Q1−Q5 spread is a static factor-exposure artifact, not
> regime prediction. Two look-ahead defects were found in code previously treated as
> working — see [Known issues](#known-issues).

## Data

The three price files the pipeline starts from are **not included**. They were
exported from a licensed data terminal and can't be redistributed. Put your own
copies in `data/` (the folder is set by `paths.data_dir` in `config.yaml`):

| File | Columns | Coverage used |
|---|---|---|
| `data/spx_monthly.xlsx` | `Date`, `SPX_monthly` (S&P 500 month-end level) | 1927 – 2024-12 |
| `data/spx_daily.xlsx` | `Date`, `SPX_daily` (S&P 500 daily close) | 1928 – 2024-12 |
| `data/copper_monthly.xlsx` | `Date`, `CU_monthly` (front copper future, USD/lb) | 1959 – 2024-12 |

Each file is one sheet with the date in the first column. After 2024 the pipeline
appends live data from yfinance (`^GSPC`, `HG=F`), and the FRED, Ken French and
`^VIX` inputs are downloaded automatically, so only the pre-2025 history has to
be supplied. `data/df_raw.xlsx` is an output written by `state-variables`, not an
input. Tests that need the price files or a built `cache/` are skipped until you
supply the files and run `python run_all.py`.

## Table of contents

- [Data](#data)
- [Run order](#run-order)
- [Operational notes](#operational-notes)
- [Caches and reports](#caches-and-reports)
- [Module reference](#module-reference)
- [Exhibit index](#exhibit-index)

## Run order

**The short version:** `python run_all.py` rebuilds every exhibit in the repo from the
cached inputs, in dependency order, and reports what succeeded. Add `--refresh-data`
to re-download first — note that this *changes the published numbers*, because Ken
French and FRED revise history and this strategy is unusually sensitive to that
(REPORT §11). `python run_all.py --list` shows the stages.

The individual steps below still work and are what `run_all.py` calls.

### Main

Run these in sequence:

| Step | Script | CLI |
|------|--------|-----|
| 1 | `src/state_variables/state_variables.py` | `python cli.py state-variables` |
| 2 | `src/state_variables/similarity_score.py` | `python cli.py similarity-score` |
| 3 | `src/state_variables/factor_returns_direct.py` | `python cli.py fetch-factors-direct` |
| 4 | `src/backtest/back_test.py` | `python cli.py backtest` |
| 5 *(optional)* | `src/backtest/appendix.py` | `python cli.py appendix` |

- Step 1 caches winsorized state variables (`cache/df_winsorized.pkl`) and produces Exhibits 2–5.
- Step 2 computes pairwise similarity scores (`cache/similarity_scores_window*.pkl`).
- Step 3 is independent of steps 1–2 but must complete before the backtest (`cache/df_factors.pkl`).
  Use `fetch-factors-direct`; the legacy `factor-returns` command needs `pandas_datareader`, which no
  longer works (see Known issues).
- Step 4 is the main backtesting engine (Exhibits 1, 10–12). When `analysis.equal_weighted.enabled: true`, it also triggers the equal-weighted exhibit at the end of the run.
- Step 5 requires similarity scores and factor data from steps 2–3.

### Extensions

Optional analyses beyond the core paper replication. Enable via `extensions.*` in `config.yaml`; triggered automatically from `back_test.py` when enabled.

| Extension | Script | Config flag |
|-----------|--------|-------------|
| Efficacy score | `src/extensions/efficacy_score.py` | `extensions.efficacy_score.enabled: true` |
| Random long bias | `src/extensions/random_long_bias.py` | `extensions.random_long_bias.enabled: true` |

### Analysis

Run after the main pipeline. These scripts depend on cached outputs from the steps above:

| Step | Script | CLI |
|------|--------|-----|
| 1 | `src/analysis/similar_periods.py` | `python cli.py similar-periods` |
| 2 | `src/analysis/clustering_analysis.py` | *(standalone only)* |
| 3 | `src/regime_shifts/regime_shift.py` | *(standalone or via alpha_by_regime / detection_quality)* |
| 4 | `src/regime_shifts/detection_quality.py` | *(standalone only)* |
| 5 | `src/regime_shifts/alpha_by_regime.py` | *(standalone only)* |
| 6 | `src/regime_shifts/regime_age.py` | *(standalone only)* |
| 7 | `src/regime_shifts/left_tail_analysis.py` | *(standalone only)* |

`src/analysis/equal_weighted_exhibit.py` is not run standalone; enable via `analysis.equal_weighted.enabled: true` in `config.yaml` and it runs at the end of `back_test.py`.

### Current regime

`src/analysis/current_regime.py` (`python cli.py current-regime`) rebuilds the seven
state variables from FRED and yfinance up to the latest month **every** input has
published, and reports for that month: the nearest analogs, how unusual the month is,
the EWMA phase label (expanding thresholds), the D1 shift flag and post-shift window,
and the online jump-model state. It runs in about 15 seconds and writes only
`reports/current_regime/current_regime_YYYY-MM.{md,json}`; nothing in `cache/` changes,
so the published numbers are unaffected.

FRED's monthly WTI (`WTISPLC`) usually lags the other inputs by a few weeks. `--allow-stale`
reports the latest calendar month anyway, carries the lagging series forward, and marks the
output provisional. `--month YYYY-MM` reports an earlier month.

The loading and z-score transform it uses live in `src/state_variables/build.py`;
`state_variables.py` calls the same functions, so the two cannot drift apart.

### Shared statistics

`src/research/evaluate.py` is the statistics harness — block bootstrap, Newey-West,
deflated Sharpe, Holm correction. It is a leaf module (stdlib plus numpy/pandas/scipy),
so both the replication and research code depend on it without coupling them to each
other.

`src/regime_shifts/regime_inference.py` wraps it for the regime analyses. Before this,
`alpha_by_regime.py` compared Sharpe ratios across regimes with **no test at all**, and
`regime_age.py` / `left_tail_analysis.py` used tests that assume independent
observations — a problem here, because adjacent months share nearly all their analogs
and regime labels come in runs. All three now report block-bootstrap intervals.

### Research (`src/research/`)

Analysis of *why* the method behaves as it does, kept separate from the replication itself. Every module
is runnable standalone and reads a cached diagnostic panel rather than re-running the backtest.

| Module | Purpose |
|--------|---------|
| `panel.py` | Cached per-month panel: analog sets, distances, per-factor analog means, signals, realised returns. Everything else reads this. |
| `evaluate.py` | The statistics harness — Newey-West t-stats, stationary block bootstrap CIs, deflated Sharpe, Holm correction. Also used by `src/regime_shifts/regime_inference.py` |
| `decomposition.py` | Tilt vs. timing (Grinblatt–Titman) + pooled forecast regression |
| `analog_quality.py` | Applicability-domain test: does the forecast work when analogs are good? |
| `placebo.py` | Rebuilds the strategy with analog information destroyed |
| `mechanism.py` | Bucket membership stability, concentration, era preference |
| `jump_model.py` | Statistical jump model — regime labels with a persistence penalty |
| `detectors.py` / `run_horserace.py` | Eight regime detectors on one evaluation protocol |
| `invariance.py` | 17-configuration sweep testing whether the null is build-specific |
| `copper_followup.py` | Investigates the one configuration that broke the null |
| `build_report_assets.py` / `build_report_page.py` / `build_report_pdf.py` | Regenerate `results.json`, exhibits, the HTML report, and `REPORT.pdf` (Chrome `--print-to-pdf`) |

Run order: `panel` first (builds the cache), then any of the others, then `build_report_assets`.

## Known issues

- **`python cli.py backtest` does not write exhibits.** It calls `run_backtest()` and
  prints the metrics table; the Exhibit 1/10/11/12 rendering lives in `back_test.py`'s
  `__main__` block. Use `python -m src.backtest.back_test` (or `run_all.py`) when you
  want the charts. The two paths otherwise agree exactly.

- **`efficacy_score.py` looks ahead.** `compute_efficacy_with_realized` uses the T→T+1 return — the one
  the strategy is about to earn — to size that month's position. It now raises unless
  `allow_lookahead=True` is passed. Do not report performance from this path.
- **Phase thresholds were full-sample.** `regime_labels.get_phase_thresholds` now takes `expanding=True`;
  `regime_gating` (the only trading consumer) defaults to it. Descriptive callers keep the original
  behaviour, where a full-sample quantile is defensible.
- **`pandas_datareader` does not work on a modern stack**, so `python cli.py factor-returns` fails.
  Two independent breakages in v0.10.0 (2021, unmaintained): it imports `distutils`, removed from the
  stdlib in Python 3.12 (fixed by `pip install setuptools`), and beneath that it calls pandas'
  `deprecate_kwarg` with a signature pandas 3.x changed, which has no released fix.
  **Use `python cli.py fetch-factors-direct` instead** — `src/state_variables/factor_returns_direct.py`
  reads the same Ken French files over HTTP using only the standard library and pandas, and writes an
  identically shaped `cache/df_factors.pkl`.
  Note that French revises the library as CRSP updates, so a fresh download will not reproduce the
  cached vintage exactly. Verify with
  `python -m src.state_variables.factor_returns_direct --verify`, which distinguishes ordinary revision
  drift from a parsing fault. The downloader backs up the previous pickle to `df_factors.pkl.bak`.
- **`tests/test_state_variables.py` fails to collect** for the same reason — it imports
  `state_variables.py`, which pulls in `pandas_datareader` transitively. Run
  `pytest tests/ --ignore=tests/test_state_variables.py`.
- **`clustering_analysis.py` is descriptive only** and runs everything at import, so it
  cannot be imported. `src/analysis/clustering.py` is the importable version: it reads the
  cached z-scores, caches labels to `cache/cluster_labels.pkl`, and exposes
  distance-to-centroid for the METHOD 2 regime classifier. Note the silhouette peaks at
  roughly 0.20 whichever K is chosen — a partitioned continuum, not separated regimes.
- **`similar_periods.py` calls `plt.show()`**, which blocks in a headless run. Prefix with
  `MPLBACKEND=Agg` for unattended use; the PNG is written either way.

## Operational notes

**Cache invalidation is manual.** Changing a config parameter does not automatically re-run upstream steps.

- If you change `state_variables.similarity_score.similarity_window` or `variable_weights`, delete `cache/similarity_scores_window*.pkl` and `cache/similarity_scores_unmasked_window*.pkl`, then re-run `python cli.py similarity-score` before running `backtest`.
- Similarity cache filenames: `similarity_scores_window{N}.pkl` (the default 36-month mask),
  `similarity_scores_window{N}_mask{H}.pkl` (any other horizon), and
  `similarity_scores_unmasked_window{N}.pkl` (`mask_horizon: 0`). The mask horizon used to be omitted
  from the name, so a run with a different horizon silently overwrote the default cache; non-default
  horizons now get their own file. `variable_weights` is still **not** encoded in the filename — pass
  in-memory matrices via `run_backtest(similarity_scores=...)` when varying weights, as
  `src/research/invariance.py` does.

## Caches and reports

### Cache files

| Cache file | Producer |
|------------|----------|
| `cache/df_winsorized.pkl` | `state_variables.py` |
| `cache/similarity_scores_window{N}.pkl` | `similarity_score.py` |
| `cache/similarity_scores_unmasked_window{N}.pkl` | `similarity_score.py` |
| `cache/df_factors.pkl` | `factor_returns.py` |
| `cache/ewma_regime_shifts.pkl` | `regime_shift.py` |
| `cache/backtest_summary.csv` | `back_test.py` |

Note: `df_zscored` (unwinsorized z-scores) lives in memory inside `state_variables.py` and is used by `clustering_analysis.py` via module import; it is not written to cache.

### Report layout

| Folder | Contents |
|--------|----------|
| `reports/state variables/` | Exhibits 2–5 (raw, transformed, autocorrelations, correlation heatmap) |
| `reports/backtest/` | Core backtest exhibits (Exhibits 1, 10–12) and appendix (A1–A3) |
| `reports/analysis/clustering analysis/` | Clustering evaluation, PCA scatter, means table |
| `reports/analysis/similar periods/` | Similar-period plots |
| `reports/analysis/equal_weighted/` | Equal-weighted performance exhibit |
| `reports/regime_shifts/` | Exhibit 9 (EWMA), detection-quality summary exhibit, detection-quality timeline, alpha-by-regime exhibit, regime-age exhibit, left-tail exhibit, gated backtest exhibits (`gated_backtest/<mode>/`) |
| `reports/extensions/efficacy_score/backtest/` | Backtest exhibits when efficacy extension is enabled |
| `reports/extensions/random_long_bias/` | Random long bias comparison exhibit |

When `extensions.efficacy_score.enabled: true`, all backtest report outputs route to `reports/extensions/efficacy_score/backtest/` instead of `reports/backtest/`.

## Module reference

### `src/state_variables/state_variables.py`

**Purpose:** Load and transform 7 macro state variables into winsorized z-scores. Produce Exhibits 2–5.

**CLI:** `python cli.py state-variables`

**Inputs:**
- `data/spx_monthly.xlsx` — SPX monthly levels (log price state variable)
- `data/spx_daily.xlsx` — daily SPX for realized vol (pre-VIX) and stock-bond correlation
- `data/copper_monthly.xlsx` — copper spot
- FRED tickers via API: `GS10` (10Y yield), `TB3MS` (3M T-bill), `WTISPLC` (WTI), `DGS10` (daily 10Y for correlation series)
- `^VIX` via yfinance — post-1990 volatility

**Config:** `state_variables.end_date`, `diff_months`, `rolling_years`, `rolling_min_periods`, `winsorize.lower` / `.upper`

**Outputs:**
- `cache/df_winsorized.pkl` — 7 winsorized z-score series, trimmed to earliest common date (~1967)
- In-memory `df_zscored` — unwinsorized z-scores (used by `clustering_analysis.py`)
- `reports/state variables/exhibit2_raw_state_variables.png`
- `reports/state variables/exhibit3_transformed_state_variables.png`
- `reports/state variables/exhibit4_autocorrelations.png`
- `reports/state variables/exhibit5_correlation_heatmap.png`

**Notes:**
- `df_winsorized` starts at the earliest date where all 7 variables have a valid `diff_months`-period difference and a `rolling_years`-year rolling σ (~1967). This date is exported as `common_start_date` and used as the start anchor by downstream modules.

---

### `src/state_variables/factor_returns.py`

**Purpose:** Download Fama-French 5-factor + Momentum from `pandas_datareader`, divide by 100, apply a −1-row shift so that each row T holds the return earned from T to T+1.

**CLI:** `python cli.py factor-returns`

**Inputs:**
- Internet (Kenneth French data library via `pandas_datareader`)

**Config:** `state_variables.factor_returns.end_date` (default: `"2024-12-31"`)

**Outputs:**
- `cache/df_factors.pkl` — 6-column DataFrame (MKT, SMB, HML, RMW, CMA, MOM); returns in decimal; last row is NaN after the −1 shift

**Notes:**
- After `df.shift(-1)`, row T holds the factor return from T to T+1. The last row becomes NaN and is dropped before backtest alignment.
- Factors are already long-short portfolios net of the risk-free rate. Do **not** add back RF in Sharpe calculations.

---

### `src/state_variables/similarity_score.py`

**Purpose:** Compute pairwise Euclidean distances between all month-pairs in the 7-dimensional z-score space. Produce a square similarity matrix with the mask applied, plus an unmasked version for plotting.

**CLI:** `python cli.py similarity-score [--target-month YYYY-MM]`

**Inputs:**
- `cache/df_winsorized.pkl`

**Config:** `state_variables.similarity_score.mask_horizon` (default: `36`), `similarity_window` (default: `1`), `variable_weights`

**Outputs:**
- `cache/similarity_scores_window{N}.pkl` — square DataFrame; index and columns are month-end dates; masked entries are `NaN`
- `cache/similarity_scores_unmasked_window{N}.pkl` — same matrix without masking (needed by `similar_periods.py` for the continuous global-score line)

**Notes:**
- Calculation is an O(n²) Python loop over all month pairs. The full matrix is rebuilt on every run; there is no partial-update mechanism.
- Cache is not auto-invalidated on config changes. If `mask_horizon`, `similarity_window`, or `variable_weights` change, delete the `.pkl` files and re-run.
- `similar_periods.py` requires **both** cache files: the masked one ranks similar months; the unmasked one provides the raw distance trace for the chart background.

---

### `src/backtest/back_test.py`

**Purpose:** Expanding-window backtest. For each evaluation month T, rank valid historical months by distance, split into buckets, derive ±1 factor signals from mean bucket returns, and compute a realised monthly return. Produces Exhibits 1, 10, 11, 12.

**CLI:** `python cli.py backtest [--start-date YYYY-MM-DD] [--vol-target 0.15] [--n-buckets 5]`

**Inputs:**
- `cache/similarity_scores_window{N}.pkl`
- `cache/df_factors.pkl`

**Config:** `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `backtest.vol_target`, `backtest.vol_window`, `backtest.exhibit12_enabled`, `state_variables.similarity_score.similarity_window`, `extensions.efficacy_score.enabled`, `regime_shifts.regime_gating.enabled`, `regime_shifts.regime_gating.mode`, `analysis.equal_weighted.enabled`, `extensions.random_long_bias.enabled`

**Outputs:**
- In-memory `pd.DataFrame` of quintile returns (Q1…QN, long-short, long-only) used by appendix, alpha_by_regime, etc.
- `cache/backtest_summary.csv`
- `reports/backtest/exhibit10_quintile_performance.png`
- `reports/backtest/exhibit11_drawdown_comparison.png`
- `reports/backtest/exhibit12_quantile_sweeps.png`
- `reports/backtest/exhibit1_volatility_targeting.png`
- When efficacy extension enabled: all backtest reports route to `reports/extensions/efficacy_score/backtest/` instead (plus `efficacy_series.csv` and `efficacy_series_plot.png` when `extensions.efficacy_score.save_series: true`)
- When regime gating enabled: exhibits route to `reports/regime_shifts/gated_backtest/<mode>/` (e.g. `resolution_only`, `exclude_crisis_onset`)

**Notes:**
- Date alignment: `similarity_scores` and `df_factors` are trimmed to their shared date range, then the last row is dropped from both (NaN in `df_factors` after the −1 shift).
- Signal rule: mean bucket return > 0 → +1 (long), < 0 → −1 (short). No flat/zero positions.
- Long-only benchmark: equal-weight exposure to all 6 factors each month, no timing signals.
- **Regime gating** (optional): when `regime_shifts.regime_gating.enabled: true`, monthly realised returns are multiplied by 0 or 1 based on phase regime labels. Requires `regime_shifts.alpha_by_regime.regime_method: "phase"`. Modes: `resolution_only` (trade only in resolution) or `exclude_crisis_onset` (flat in crisis onset, full elsewhere).
- **Exhibit 12** runs six extra full backtests when `backtest.exhibit12_enabled: true` (default `false` for faster iteration). Set to `true` when you need `exhibit12_quantile_sweeps.png`.

---

### `src/backtest/appendix.py`

**Purpose:** Run the backtest separately for each of the 6 individual factors and produce three consolidated exhibits — A1 (quintile performance per factor), A2 (Q1−Q5 long-short per factor), A3 (position signals over time per factor).

**CLI:** `python cli.py appendix`

**Inputs:**
- `cache/similarity_scores_window{N}.pkl`
- `cache/df_factors.pkl`

**Config:** Same as backtest: `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/backtest/exhibit_a1_quintile_performance.png`
- `reports/backtest/exhibit_a2_long_short_performance.png`
- `reports/backtest/exhibit_a3_positions.png`

---

### `src/analysis/similar_periods.py`

**Purpose:** Plot the global score over time for a chosen target month and highlight the top-percentile most similar historical periods.

**CLI:** `python cli.py similar-periods [--target-month YYYY-MM]`

**Inputs:**
- `cache/similarity_scores_window{N}.pkl` (masked) — for ranking and selecting the most similar months
- `cache/similarity_scores_unmasked_window{N}.pkl` — for plotting the continuous global-score background line
- `cache/df_winsorized.pkl` — for reference date index

**Config:** `analysis.similar_periods.target_month` (default: `"2024-12"`), `state_variables.similarity_score.mask_horizon`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/analysis/similar periods/similar_periods_<target_month>_window<N>.png` per call

**Notes:**
- Both cache files are required. The masked file enforces recency exclusion when selecting similar months; the unmasked file gives the full unbroken distance trace for the chart background.

---

### `src/analysis/clustering_analysis.py`

**Purpose:** K-means clustering (K = `k_min`–`k_max`) on winsorized z-scored state variables. Selects best K by silhouette score, then produces evaluation plots, a PCA 2D scatter, and a cluster-means heatmap.

**CLI:** `python src/analysis/clustering_analysis.py` — standalone script only, no CLI subcommand.

**Inputs:**
- Imports `state_variables.df_zscored` directly (triggers `state_variables.py` to run if not already imported)

**Config:** `analysis.clustering_analysis.k_min`, `k_max`, `random_state`, `n_init`, `max_iter`, `pca_n_components`

**Outputs:**
- `reports/analysis/clustering analysis/clustering_evaluation.png`
- `reports/analysis/clustering analysis/clustering_pca_scatter.png`
- `reports/analysis/clustering analysis/clustering_means_table.png`

**Notes:**
- The script runs module-level code on import and cannot be cleanly imported into other modules. Run it directly only.
- It temporarily monkey-patches `plt.show` to suppress the exhibit plots that `state_variables.py` emits during its module-level execution.

---

### `src/regime_shifts/regime_shift.py`

**Purpose:** For each evaluation month T, compute an EWMA of historical distances to T across four lookback windows (1, 2, 3, 4 years). Produce Exhibit 9.

**CLI:** No direct subcommand. Called internally by `alpha_by_regime.py`, or run directly via `python src/regime_shifts/regime_shift.py`.

**Inputs:**
- `cache/similarity_scores_window{N}.pkl`

**Config:** `regime_shifts.regime_shift.lookback_periods` (default: `[12, 24, 36, 48]`)

**Outputs:**
- `cache/ewma_regime_shifts.pkl` — DataFrame with columns `1-year`, `2-year`, `3-year`, `4-year`, `mean`; indexed by month-end date
- `reports/regime_shifts/exhibit9_ewma.png`

**Notes:**
- The `mean` column is only valid from **1974-02-28** onward. The 48-month lookback needs 48 months of unmasked distances, which only become available 36 months (mask burn-in) after the ~1967 data start: 1967 + 3yr (mask) + 4yr (longest EWMA) ≈ 1974.

---

### `src/regime_shifts/known_events.py`

**Purpose:** Shared loader and helpers for the configured left-tail market crisis catalog. Single source of truth used by `detection_quality.py` and `left_tail_analysis.py`.

**CLI:** Not run standalone; imported by other regime-shift modules.

**Config:** `regime_shifts.known_events` — list of episodes, each with `name`, `shock_start`, `shock_end` (month-end dates). Default catalog: 1987 crash, 1990 recession, 1998 LTCM, dot-com bust, GFC, 2011 downgrade, 2015 China scare, 2018 Q4, COVID, 2022 bear market.

**Notes:**
- Expanding the catalog increases the detection-quality recall denominator and the number of crisis-linked transition episodes in left-tail analysis.
- Legacy fallback: if `regime_shifts.known_events` is absent, reads `regime_shifts.detection_quality.known_events`.

---

### `src/regime_shifts/detection_quality.py`

**Purpose:** Evaluate whether phase regime labels reliably identify shifts (timing and stability), separate from economic validation in `alpha_by_regime.py`. Measures shift detection recall, false positive rate, resolution lag, label persistence, and whether elevated months predict crisis onset in the next month; produces a summary exhibit and a regime-colored timeline exhibit.

**CLI:** `python src/regime_shifts/detection_quality.py [--low-threshold-percentile 0.4] [--high-threshold-percentile 0.75] [--no-cache] [--no-plot]`

**Inputs:**
- `cache/ewma_regime_shifts.pkl` (from `regime_shift.py`)

**Config:** `regime_shifts.known_events`; `regime_shifts.detection_quality.stable_buffer_months`, `lag_anchor` (`shock_end` | `shock_start`), `detection_window_months`; labeling thresholds from `regime_shifts.alpha_by_regime` (`regime_method` must be `"phase"`, `low_threshold_percentile`, `high_threshold_percentile`)

**Outputs:**
- `reports/regime_shifts/detection_quality_summary.png` — multi-section summary exhibit (aggregate metrics, per-event shift detection, resolution lag, elevated prediction, contingency table)
- `reports/regime_shifts/detection_quality_timeline.png` — EWMA with threshold lines, regime bands, and known-event annotations

**Notes:**
- Requires `regime_method: "phase"`. Does not use backtest returns.
- **Stable months** for false-positive rate: all labeled months outside buffered known-event windows (`stable_buffer_months` before `shock_start` and after `shock_end`).
- **Shift detection recall:** per configured event, checks for `crisis_onset` then `resolution` within `detection_window_months` after `shock_start`.
- **Elevated prediction (exploratory):** tests whether `elevated` at month *t* predicts `crisis_onset` at *t+1*. Reports hit rate, baseline, lift, and Fisher exact p-value in the summary exhibit.
- Run after `regime_shift.py` and before `alpha_by_regime.py` to validate labels before trusting gated backtest results.

---

### `src/regime_shifts/alpha_by_regime.py`

**Purpose:** Label each month by regime based on the mean EWMA, then compute separate Sharpe ratios and cumulative-return contributions for each regime across all backtest strategies.

**CLI:** `python src/regime_shifts/alpha_by_regime.py [--method phase|percentile|absolute] [--low-threshold-percentile 0.4] [--high-threshold-percentile 0.75] [--threshold-percentile 0.75] [--threshold-absolute <value>] [--no-cache]`

**Inputs:**
- `cache/ewma_regime_shifts.pkl` (from `regime_shift.py`)
- Backtest returns (re-run internally via `back_test.run_backtest`)

**Config:** `regime_shifts.alpha_by_regime.regime_method` (default: `"phase"`), `low_threshold_percentile`, `high_threshold_percentile` (for `phase` method), `regime_threshold_percentile` (for `percentile`), `regime_threshold_absolute` (for `absolute`); plus `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/regime_shifts/alpha_by_regime_exhibit.png` — colour-coded table; higher Sharpe cell highlighted green

**Notes:**
- Regime labels derive from the `mean` EWMA column. Months before 1974-02-28 (where `mean` is NaN) are excluded.
- **`phase` method** (default): four regimes — stable, elevated, crisis onset, resolution — using low/high percentile thresholds on EWMA level and direction.
- **`percentile` method:** transition (above threshold) vs stable (at or below).
- **`absolute` method:** transition vs stable using a fixed EWMA value threshold.
- Labeling logic lives in `regime_labels.py` (shared with regime gating).

---

### `src/regime_shifts/regime_age.py`

**Purpose:** Test whether alpha increases as regimes age by computing months since the last regime transition, bucketing into age groups (0–6, 6–12, 12–24, 24+ months), and comparing mean return and Sharpe across buckets with hypothesis tests.

**CLI:** `python src/regime_shifts/regime_age.py [--method phase|percentile|absolute] [--strategy Q1_minus_Q5] [--low-threshold-percentile 0.4] [--high-threshold-percentile 0.75] [--no-cache]`

**Inputs:**
- `cache/ewma_regime_shifts.pkl` (from `regime_shift.py`)
- Backtest returns (re-run internally via `back_test.run_backtest`)

**Config:** `regime_shifts.regime_age.age_bin_edges`, `age_bin_labels`, `strategy`; labeling thresholds from `regime_shifts.alpha_by_regime`; plus `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/regime_shifts/regime_age_exhibit.png` — mean monthly return and Sharpe by regime-age bucket, with Spearman and trend-test statistics

**Notes:**
- Regime age = consecutive months in the current regime label since the last transition (0 at the transition month).
- Default strategy is `Q1_minus_Q5` (long-short quintile spread).
- Shared age utilities (`compute_months_since_transition`, `bucket_regime_age`) live in `regime_labels.py`.
- Run after `regime_shift.py` and alongside `alpha_by_regime.py`.

---

### `src/regime_shifts/left_tail_analysis.py`

**Purpose:** Load configured known left-tail events, classify regime transitions as crisis-linked vs gradual, and test whether post-crisis transition windows (especially pre-stabilization) generate disproportionate alpha compared to gradual transitions and stable months.

**CLI:** `python src/regime_shifts/left_tail_analysis.py [--method phase|percentile|absolute] [--strategy Q1_minus_Q5] [--low-threshold-percentile 0.4] [--high-threshold-percentile 0.75] [--no-cache]`

**Inputs:**
- `regime_shifts.known_events` from `config.yaml` (via `known_events.py`)
- `cache/ewma_regime_shifts.pkl` (from `regime_shift.py`)
- Backtest returns (re-run internally via `back_test.run_backtest`)
- `data/spx_monthly.xlsx` — SPX levels for exhibit chart context only

**Config:** `regime_shifts.known_events`; `regime_shifts.left_tail` (`event_anchor`, `transition_lookback_months`, `post_event_window_months`, `post_transition_windows`, `stabilization_age_months`, `strategy`); labeling thresholds from `regime_shifts.alpha_by_regime`; age buckets from `regime_shifts.regime_age`; plus `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/regime_shifts/left_tail_exhibit.png` — timeline (SPX drawdown, regime phases, known-event bands), post-transition alpha/Sharpe by window, age-curve comparison, summary statistics table

**Notes:**
- Uses **ungated** backtest returns (same as `regime_age.py`) to measure economic performance during those months.
- **crisis_linked** episode: known event anchor (`event_anchor`, default `shock_end`) in lookback window AND episode enters `crisis_onset` or `resolution` within `post_event_window_months`.
- **gradual** episode: stable/elevated-only path OR no known event in lookback.
- Statistical tests: Mann-Whitney U (crisis vs gradual pooled returns), bootstrap 95% CI, Spearman age trend within crisis-linked episodes.
- Run after `regime_shift.py` and alongside `alpha_by_regime.py` / `regime_age.py`.

---

### `src/regime_shifts/regime_gating.py`

**Purpose:** Regime-conditional exposure for the main backtest (Step 2). When enabled, scales each month's strategy return by 0 (cash) or 1 (full exposure) based on phase regime labels from EWMA.

**CLI:** No separate subcommand. Enable via `regime_shifts.regime_gating.enabled: true` in `config.yaml` and run `python cli.py backtest`.

**Inputs:**
- `cache/ewma_regime_shifts.pkl` (via `regime_labels.py`)
- Same backtest inputs as `back_test.py`

**Config:** `regime_shifts.regime_gating.enabled`, `regime_shifts.regime_gating.mode` (`resolution_only` | `exclude_crisis_onset`); labeling thresholds from `regime_shifts.alpha_by_regime` (`regime_method` must be `"phase"`, `low_threshold_percentile`, `high_threshold_percentile`)

**Outputs:**
- Gated backtest exhibits under `reports/regime_shifts/gated_backtest/<mode>/` (Exhibits 1, 10, 11, 12)
- `quintile_returns.attrs['regime_exposure']` and `attrs['regime_labels']` on the returned DataFrame

**Notes:**
- `resolution_only`: exposure 1 only when label is resolution; flat otherwise.
- `exclude_crisis_onset`: exposure 0 in crisis onset; full in stable, elevated, and resolution.
- Efficacy extension takes priority for report routing when both are enabled.

---

### `src/analysis/equal_weighted_exhibit.py`

**Purpose:** Plot the cumulative return of a portfolio holding equal 1/N weight in each of the N quintile buckets simultaneously — a long-only alternative with no similarity-based tilts.

**CLI:** Not run independently. Triggered at the end of a backtest run when `analysis.equal_weighted.enabled: true` in `config.yaml`.

**Inputs:**
- `quintile_returns` DataFrame passed in from `back_test.py` (already in memory)

**Config:** `analysis.equal_weighted.enabled` (default: `false`)

**Outputs:**
- `reports/analysis/equal_weighted/exhibit_equal_weighted_performance.png`

---

### `src/extensions/efficacy_score.py`

**Purpose:** Per-month scaling hook inside `back_test.py`. Computes a bootstrap-estimated cross-sectional correlation between predicted and realised factor returns, converts it to an exposure multiplier in [0, 1], and applies that multiplier to all six factor signals before computing the realised return. Also reroutes all backtest report outputs to a separate folder.

**CLI:** No separate subcommand. Enable via `extensions.efficacy_score.enabled: true` in `config.yaml` and run `python cli.py backtest` as normal.

**Inputs (at backtest time):**
- Q1 similar-month pool S(T) for each evaluation month T
- `cache/df_factors.pkl` — used to compute predicted returns from S(T) and the realised return at T

**Config:** `extensions.efficacy_score.enabled` (default: `true`), `bootstrap_iterations` (default: `200`), `random_seed`, `save_series` (default: `true`)

**Outputs (when enabled):**
- All `back_test.py` reports route to `reports/extensions/efficacy_score/backtest/` instead of `reports/backtest/`

**Notes:**
- **Multiplier formula:** `m(T) = clip((eff(T) + 1) / 2, 0, 1)`. Efficacy +1 → multiplier 1.0; 0 → 0.5; −1 → 0.0. All six factor signals at T are multiplied by this scalar before the equal-weighted average is taken.
- `get_reports_dir(base_dir, cfg, subfolder)` handles path routing — when any extension is active it returns `base_dir / "extensions" / <extension_name> / subfolder`; otherwise returns the default path.

---

### `src/extensions/random_long_bias.py`

**Purpose:** Re-run the backtest with randomly assigned ±1 signals (biased toward long by a configurable probability) instead of mean-return signals, then compare the Q1−Q5 spread against the original strategy. Tests whether the strategy's edge comes from similarity-based selection or merely from a structural long bias in the signal rule.

**CLI:** Not run independently. Triggered at the end of a backtest run when `extensions.random_long_bias.enabled: true` in `config.yaml`.

**Inputs:**
- `original_quintile_returns` DataFrame passed in from `back_test.py`
- `cache/similarity_scores_window{N}.pkl` and `cache/df_factors.pkl` (reloaded internally for the random backtest)

**Config:** `extensions.random_long_bias.enabled`, `random_long_bias` (default: `0.75`), `random_seed`; plus `backtest.n_buckets`, `backtest.back_test_start_date`, `backtest.forward_look_months`, `state_variables.similarity_score.similarity_window`

**Outputs:**
- `reports/extensions/random_long_bias/exhibit_random_long_bias_comparison.png`

---

## Exhibit index

| Script | Exhibits / outputs |
|--------|---------------------|
| `state_variables/state_variables.py` | Exhibit 2 (raw), Exhibit 3 (transformed), Exhibit 4 (autocorrelations), Exhibit 5 (correlation heatmap) |
| `state_variables/similarity_score.py` | Caches similarity scores only (no exhibits) |
| `analysis/similar_periods.py` | Similar-period plots |
| `analysis/clustering_analysis.py` | Clustering evaluation, PCA scatter, means table |
| `regime_shifts/regime_shift.py` | Exhibit 9 (EWMA) |
| `regime_shifts/detection_quality.py` | Detection-quality summary exhibit, detection-quality timeline exhibit |
| `backtest/back_test.py` | Exhibit 1 (volatility targeting), Exhibit 10 (quintile performance), Exhibit 11 (drawdown comparison), Exhibit 12 (quantile sweeps); triggers equal-weighted exhibit when `analysis.equal_weighted.enabled: true` |
| `analysis/equal_weighted_exhibit.py` | Equal-weighted performance exhibit (`reports/analysis/equal_weighted/`; triggered from `back_test.py`, not run standalone) |
| `regime_shifts/alpha_by_regime.py` | Alpha-by-regime exhibit |
| `regime_shifts/regime_age.py` | Regime-age exhibit |
| `regime_shifts/left_tail_analysis.py` | Left-tail event exhibit |
| `extensions/random_long_bias.py` | Random long bias comparison exhibit |
| `backtest/appendix.py` | Appendix exhibits A1–A3 |
