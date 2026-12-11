# build.py | State-variable construction as importable functions
# ------------------------------------------------------------------------------
# The loading and z-score transform that `state_variables.py` runs at import,
# moved here so other code can rebuild the seven state variables in memory —
# for a different end date, without writing caches or exhibits.
# `state_variables.py` calls these and keeps its module-level names
# (df_raw, df_zscored, df_winsorized, common_start_date), so nothing that reads
# those changes.

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# FRED access. pandas_datareader is preferred when it works, but v0.10.0 (2021,
# unmaintained) cannot be imported on Python 3.12+ / pandas 3.x. fred_direct
# reads the same series from FRED's plain CSV endpoint and exposes the same
# get_data_fred signature.
try:
    from pandas_datareader import data as pdr
except (ImportError, TypeError):
    try:
        from . import fred_direct as pdr
    except ImportError:
        import fred_direct as pdr

try:
    from . import market_data
except ImportError:
    import market_data


def load_raw_series(cfg: dict, end_date: Optional[str] = None) -> Dict[str, pd.Series]:
    """Download / read the seven raw state variables, one Series each.

    Series are returned before alignment, so each one's last genuine
    observation is still visible — `combine_raw` forward-fills gaps, which
    would otherwise hide a series that has not published the latest month.
    """
    sv_cfg = cfg['state_variables']
    src = sv_cfg['data_sources']
    end_date = end_date or sv_cfg['end_date']

    # The local price files stop at 2024-12. `extend_price_data` appends live
    # data after that so the pipeline is not frozen at the paper's sample; the
    # local file remains authoritative for every date it covers. See market_data.py.
    extend = sv_cfg.get('extend_price_data', True)
    data_dir = Path(cfg['paths']['data_dir'])
    raw: Dict[str, pd.Series] = {}

    # 1.1 Market Level (S&P 500)
    print("1. Loading Market data…")
    spx_monthly = market_data.load_spx_monthly(
        data_dir, src['market_file'], extend=extend, end_date=end_date,
    )
    raw['Market'] = (
        spx_monthly.apply(np.log)   # log-level
          .resample('ME').last()
          .rename('Market')
          .loc[:end_date]
    )

    # 1.2 Yield Curve (10Y – 3M)
    print("2. Loading Yield-Curve data…")
    gs10_ticker, tb3ms_ticker = src['gs10'], src['tb3ms']
    yield_data = pdr.get_data_fred([gs10_ticker, tb3ms_ticker],
                                   start='1962-01-01', end=end_date)
    raw['Yield curve'] = (
        (yield_data[gs10_ticker] - yield_data[tb3ms_ticker])
          .resample('ME').last()
          .rename('Yield curve')
    )

    # 1.3 Oil Price (WTI spot)
    print("3. Loading Oil-Price data…")
    wti_ticker = src['wti']
    raw['Oil'] = (
        pdr.get_data_fred(wti_ticker, start='1946-01-01', end=end_date)[wti_ticker]
          .resample('ME').last()
          .rename('Oil')
    )

    # 1.4 Copper Price
    print("4. Loading Copper-Price data…")
    copper_monthly = market_data.load_copper_monthly(
        data_dir, src['copper_file'], extend=extend, end_date=end_date,
    )
    raw['Copper'] = (
        copper_monthly
          .resample('ME').last()
          .rename('Copper')
          .loc['1959-07-31':end_date]
    )

    # 1.5 Monetary Policy (3-month T-bill)
    print("5. Loading Monetary-Policy data…")
    raw['Monetary policy'] = (
        pdr.get_data_fred(tb3ms_ticker, start='1954-01-01', end=end_date)[tb3ms_ticker]
          .resample('ME').last()
          .rename('Monetary policy')
    )

    # 1.6 Volatility (realised σ + VIX)
    print("6. Loading and constructing Volatility series…")
    spx_daily = market_data.load_spx_daily(
        data_dir, src['spx_daily_file'], extend=extend, end_date=end_date,
    )

    # 6A – realised σ pre-1990
    first_vol_date = pd.to_datetime('1929-01-31')
    start_daily = first_vol_date - pd.Timedelta(days=100)
    spx_daily_sub = spx_daily.loc[start_daily:]
    # Compute log returns, then 30-day rolling std, annualize and convert to percent
    log_returns = np.log(spx_daily_sub / spx_daily_sub.shift(1))
    realised_vol_daily = log_returns.rolling(30, min_periods=30).std() * np.sqrt(252) * 100
    realised_vol_monthly = realised_vol_daily.resample('ME').last()  # Annualized percent
    realised_vol = realised_vol_monthly.loc[first_vol_date:'1989-12-31']

    # 6B – VIX post-1990
    vix_data = yf.download(src['vix_ticker'], start='1990-01-01', end=end_date, progress=False)
    if vix_data is not None and not vix_data.empty:
        vix_close = vix_data['Close'].squeeze()
        vix_monthly = vix_close.resample('ME').last()  # VIX already in annualized percent
    else:
        print("Warning: VIX download failed. Using realized volatility for entire period.")
        vix_monthly = realised_vol.loc['1990-01-01':end_date]

    # 6C – splice
    volatility = realised_vol.combine_first(vix_monthly)
    volatility.name = 'Volatility'
    raw['Volatility'] = volatility

    # 1.7 Stock-Bond Correlation
    print("7. Loading and constructing Stock-Bond Correlation series…")
    spx_ret = spx_daily.pct_change()
    spx_ret.name = 'stock_ret'

    dgs10_ticker = src['dgs10']
    yield_daily = pdr.get_data_fred(dgs10_ticker,
                                    start='1962-01-02', end=end_date)[dgs10_ticker]
    bond_chg = yield_daily.diff()
    bond_chg.name = 'bond_yield_chg'

    corr_df = pd.DataFrame({'stock_ret': spx_ret, 'bond_yield_chg': bond_chg}).dropna().ffill()
    rolling_corr = (
        corr_df['stock_ret']
          .rolling(window=3*252)             # 3 years
          .corr(corr_df['bond_yield_chg'])
          .resample('ME').last()
    )
    rolling_corr.name = 'Stock-bond correlation'
    raw['Stock-bond correlation'] = rolling_corr

    return raw


def combine_raw(raw: Dict[str, pd.Series], end_date: str) -> pd.DataFrame:
    """Align the raw series on a common month-end calendar.

    Gaps inside each history are forward-filled — including a missing final
    month, which is why callers that care about freshness should check
    `last_observations(raw)` first.
    """
    print("Combining series and aligning on common month-end index…")
    first_date = min(s.index.min() for s in raw.values())
    month_index = pd.date_range(first_date, end_date, freq='ME')

    df_raw = pd.concat([s.reindex(month_index) for s in raw.values()], axis=1)
    df_raw.columns = list(raw.keys())        # preserve order

    # forward-fill inside each history, then 0s for pre-inception gaps
    df_raw = df_raw.ffill().fillna(0)

    # Remove leading zeros for exhibition generation
    for col in df_raw.columns:
        first_real = df_raw[col].ne(0).idxmax()      # first non-zero → real data
        df_raw.loc[df_raw.index < first_real, col] = np.nan

    # Enforce uniform float64 dtype
    return df_raw.astype('float64')


def last_observations(raw: Dict[str, pd.Series]) -> pd.Series:
    """Month-end of each series' last genuine (non-NaN) observation."""
    return pd.Series({k: s.dropna().index.max() for k, s in raw.items()})


def transform(df_raw: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """12-month change / rolling σ z-scores, winsorized.

    Returns (df_zscored, df_winsorized, common_start_date). df_winsorized is
    cut to the first month where all seven variables exist; df_zscored is not.
    """
    print("Transforming variables to z-scores...")
    sv_cfg = cfg['state_variables']
    diff_months = sv_cfg['diff_months']
    rolling_window = sv_cfg['rolling_years'] * 12
    rolling_min_periods = sv_cfg['rolling_min_periods']
    winsorize_lower = sv_cfg['winsorize']['lower']
    winsorize_upper = sv_cfg['winsorize']['upper']

    df_zscored = pd.DataFrame(index=df_raw.index)
    df_winsorized = pd.DataFrame(index=df_raw.index)

    for col in df_raw.columns:
        # 1. Compute difference (using config parameter)
        diff_12m = df_raw[col].diff(diff_months)
        # 2. Compute rolling standard deviation of the differences
        rolling_std = diff_12m.rolling(window=rolling_window, min_periods=rolling_min_periods).std()
        # 3. Compute the raw z-score
        raw_zscore = diff_12m / rolling_std
        df_zscored[col] = raw_zscore
        # 4. Winsorize (using config parameters)
        df_winsorized[col] = raw_zscore.clip(winsorize_lower, winsorize_upper)

    # Find the earliest date where all 7 variables have non-NaN z-score data
    common_start_date = df_winsorized.dropna().index[0]
    df_winsorized = df_winsorized.loc[common_start_date:]
    return df_zscored, df_winsorized, common_start_date
