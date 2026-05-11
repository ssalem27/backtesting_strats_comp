"""
Data preparation pipeline for the Mean Reversion (pairs trading) strategy.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint

# ---------------------------------------------------------------------------
# Constants — change these to experiment with different pairs / windows
# ---------------------------------------------------------------------------

DEFAULT_START = "2019-01-01"
DEFAULT_END   = "2024-12-31"
ZSCORE_WINDOW = 60          # rolling window (trading days) for z-score
MIN_HISTORY   = 500         # minimum valid trading days required after cleaning
P_VALUE  = 0.05        # significance threshold for cointegration test

PAIRS = [
    ("AAPL", "GOOG"),
    ("KO", "PEP"),
    ("PG", "UL"),
    ("JPM","BAC"),
    ("CVX", "XOM")
]

# ===========================================================================
# Stage 1 — Download price data
# ===========================================================================

def fetch_prices(
    ticker_a: str,
    ticker_b: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
) -> pd.DataFrame:
    pair_pr = yf.download([ticker_a, ticker_b], start=start, end=end, auto_adjust=True)["Close"]
    return pair_pr

# ===========================================================================
# Stage 2 — Clean & align the series
# ===========================================================================

def clean_and_align(prices: pd.DataFrame) -> pd.DataFrame:
    to_drop = (prices <= 0).any(axis=1) | prices.isna().any(axis=1)
    clean = prices.loc[~to_drop]
    if clean.shape[0] < MIN_HISTORY:
        raise ValueError("Clean Values Less than Min History")
    return clean

# ===========================================================================
# Stage 3 — Test for cointegration
# ===========================================================================

def test_cointegration(prices: pd.DataFrame) -> dict:
    cols = prices.columns.tolist()
    output = {
        "ticker_a": cols[0],
        "ticker_b": cols[1],
        "coint_pvalue": "",
        "is_cointegrated": False,
        "adf_spread_pvalue": "",
        "hedge_ratio_initial": "",
    }
    output["coint_pvalue"] = coint(prices.iloc[:,0],prices.iloc[:,1])[1]
    output["is_cointegrated"] = output["coint_pvalue"] < P_VALUE
    output["hedge_ratio_initial"] = OLS(prices[cols[0]],add_constant(prices[cols[1]])).fit().params.iloc[1]
    output["adf_spread_pvalue"] = adfuller(prices[cols[0]] - output["hedge_ratio_initial"]*prices[cols[1]])[1]
    return output

# ===========================================================================
# Stage 4 — Compute hedge ratio & spread
# ===========================================================================

def compute_spread(prices: pd.DataFrame, lookback: Optional[int] = None) -> pd.DataFrame:

    cols = prices.columns.tolist()
    a = prices[cols[0]]
    b = prices[cols[1]]
    if lookback is None:
        output = prices.copy()

        model = OLS(a,add_constant(b)).fit()
        beta = model.params.iloc[1]

        spread = a - beta*b
        output["hedge_ratio"] = beta
        output["spread"] = spread
        return output

    hedge_ratios = np.full(len(prices), np.nan)

    for t in range(lookback -1, len(prices)):
        window_a =  a.iloc[t-lookback +1: t+1]
        window_b =  b.iloc[t-lookback +1: t+1]

        model = OLS(window_a,add_constant(window_b)).fit()
        hedge_ratios[t]=model.params.iloc[1]

    hedge_ratios = pd.Series(hedge_ratios, index=prices.index)
    spread = a-hedge_ratios*b

    valid = hedge_ratios.notna()
    output = prices.loc[valid].copy()
    output["spread"] = spread[valid]
    output["hedge_ratio"] = hedge_ratios[valid]
    return output
# ===========================================================================
# Stage 5 — Compute rolling z-score
# ===========================================================================

def compute_zscore(spread_df: pd.DataFrame, window: int = ZSCORE_WINDOW) -> pd.DataFrame:
    spread = spread_df["spread"]
    spread_mean = spread.rolling(window).mean()
    spread_std = spread.rolling(window).std()
    spread_std = spread_std.replace(0,np.nan)
    zscore = (spread - spread_mean) / spread_std
    output = spread_df.copy()
    output["zscore"] = zscore
    output["spread_mean"] = spread_mean
    output["spread_std"] = spread_std

    return output


# ===========================================================================
# Wiring — runs all 5 stages in order
# ===========================================================================

def prepare_pair(
    ticker_a: str,
    ticker_b: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    zscore_window: int = ZSCORE_WINDOW,
    rolling_hedge_lookback: Optional[int] = None,
    save_to: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, dict]:
    prices = fetch_prices(ticker_a,ticker_b,start=start,end=end)
    prices = clean_and_align(prices)
    coint_output = test_cointegration(prices)
    if not coint_output["is_cointegrated"]:
        print(f"{ticker_a} and {ticker_b} are not cointegrated.")

    spread_df = compute_spread(prices, rolling_hedge_lookback)
    output = compute_zscore(spread_df, zscore_window)
    return output, coint_output


# ===========================================================================
# Quick smoke-test  —  run:  python -m mean_reversion.data_prep
# ===========================================================================

if __name__ == "__main__":
    """
    When you have implemented all stages, run this script to verify your work.

    Expected output (approximate):
        Fetching KO and PEP from 2015-01-01 to 2024-12-31...
        KO/PEP cointegration p-value: 0.0xx  ✓ cointegrated
        ADF on spread p-value: 0.0xx
        Final DataFrame shape: (2456, 7)
        Columns: ['KO', 'PEP', 'hedge_ratio', 'spread', 'spread_mean', 'spread_std', 'zscore']
        NaNs in zscore: 59   (first window-1 rows, expected)
        Saved to data/ko_pep.parquet
    """
    import os
    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)

    print("Fetching KO and PEP from 2019-01-01 to 2024-12-31...")
    df, stats = prepare_pair(
        ticker_a="PEP",
        ticker_b="KO",
        save_to=out_dir / "ko_pep.parquet",
    )

    print(f"\nFinal DataFrame shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"NaNs in zscore: {df['zscore'].isna().sum()}")
    print(f"Z-score range: [{df['zscore'].min():.2f}, {df['zscore'].max():.2f}]")
    print(f"\nFirst 5 rows with signal:\n{df[['KO', 'PEP', 'spread', 'zscore']].dropna().head()}")
