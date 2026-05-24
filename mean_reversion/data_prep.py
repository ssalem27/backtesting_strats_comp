"""
Data preparation pipeline for the Mean Reversion (pairs trading) strategy.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

if TYPE_CHECKING:
    from db import DB

# ---------------------------------------------------------------------------
# Constants — change these to experiment with different pairs / windows
# ---------------------------------------------------------------------------

DEFAULT_START = "2004-01-01"
DEFAULT_END   = "2024-12-31"
ZSCORE_WINDOW = 60          # rolling window (trading days) for z-score
MIN_HISTORY   = 500         # minimum valid trading days required after cleaning
P_VALUE  = 0.05        # significance threshold for cointegration test

PAIRS = [
    ("AAPL", "GOOG"),
    ("KO",   "PEP"),
    ("PG",   "UL"),
    ("JPM",  "BAC"),
    ("CVX",  "XOM"),
    ("SPY",  "IVV"),   # sanity check — same index, different wrappers; should always cointegrate
]

ROLLING_COINT_WINDOW = 252  # 1 trading year for rolling cointegration tests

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
    # yfinance sorts columns alphabetically regardless of input order; restore
    # the caller's intended order so ticker_a is always column 0.
    return pair_pr[[ticker_a, ticker_b]]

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
    """
    Run two cointegration tests on a price pair and return a unified result dict.

    Tests used:
      - Engle-Granger (EG): statsmodels `coint()`.  Simple 2-step residual test;
        lower power than Johansen but intuitive and widely cited.
      - Johansen: tests cointegrating rank directly via trace statistic.
        More powerful under structural breaks; the industry standard for 2-asset pairs.

    is_cointegrated is True only when BOTH tests agree at the 5% level.
    This conservative AND-gate reduces false positives on noisy equity data.
    """
    cols = prices.columns.tolist()

    # --- Engle-Granger ---
    eg_pvalue = coint(prices.iloc[:, 0], prices.iloc[:, 1])[1]
    eg_cointegrated = eg_pvalue < P_VALUE

    # --- Johansen ---
    # det_order=0: constant inside the cointegration space (most common for prices)
    # k_ar_diff=1: one lag difference (VAR(2) in levels); sufficient for daily data
    joh = coint_johansen(prices, det_order=0, k_ar_diff=1)
    # lr1[0] = trace statistic for H0: rank=0 (no cointegrating vectors)
    # cvt[0, 1] = 5% critical value for that hypothesis
    joh_trace_stat   = joh.lr1[0]
    joh_crit_5pct    = joh.cvt[0, 1]
    joh_cointegrated = joh_trace_stat > joh_crit_5pct

    # --- Hedge ratio & spread stationarity (ADF) ---
    hedge_ratio = OLS(prices[cols[0]], add_constant(prices[cols[1]])).fit().params.iloc[1]
    spread      = prices[cols[0]] - hedge_ratio * prices[cols[1]]
    adf_pvalue  = adfuller(spread)[1]

    return {
        "ticker_a":              cols[0],
        "ticker_b":              cols[1],
        # Engle-Granger
        "eg_pvalue":             eg_pvalue,
        "eg_cointegrated":       eg_cointegrated,
        # Johansen
        "johansen_trace_stat":   joh_trace_stat,
        "johansen_crit_5pct":    joh_crit_5pct,
        "johansen_cointegrated": joh_cointegrated,
        # ADF on the spread (independent check on spread stationarity)
        "adf_spread_pvalue":     adf_pvalue,
        # Both tests must agree — conservative gate to reduce false positives
        "is_cointegrated":       eg_cointegrated and joh_cointegrated,
        "hedge_ratio_initial":   hedge_ratio,
    }

# ===========================================================================
# Stage 3b — Rolling cointegration (regime detection)
# ===========================================================================

def rolling_cointegration(
    prices: pd.DataFrame,
    window: int = ROLLING_COINT_WINDOW,
) -> pd.DataFrame:
    """
    Slide a fixed-length window across the full price series and run both
    Engle-Granger and Johansen cointegration tests at each step.

    Why rolling?  A pair that cointegrated over the full sample may only have
    done so during certain regimes (e.g. pre-2020).  Rolling tests reveal
    *when* the relationship was active, which is essential for knowing whether
    a strategy would have had valid entry conditions at any given point in time.

    Parameters
    ----------
    prices : DataFrame with two price columns (ticker_a in col 0, ticker_b in col 1).
    window : Number of trading days per rolling window (default 252 = 1 year).

    Returns
    -------
    DataFrame indexed by the window-end date with columns:
        eg_pvalue, eg_cointegrated,
        johansen_trace_stat, johansen_crit_5pct, johansen_cointegrated,
        both_cointegrated   (True only when both tests agree)
    """
    cols = prices.columns.tolist()
    records = []

    for end_idx in range(window - 1, len(prices)):
        win = prices.iloc[end_idx - window + 1 : end_idx + 1]
        date = prices.index[end_idx]

        # Engle-Granger
        try:
            eg_pvalue       = coint(win.iloc[:, 0], win.iloc[:, 1])[1]
            eg_cointegrated = eg_pvalue < P_VALUE
        except Exception:
            eg_pvalue, eg_cointegrated = np.nan, False

        # Johansen
        try:
            joh              = coint_johansen(win, det_order=0, k_ar_diff=1)
            joh_trace_stat   = joh.lr1[0]
            joh_crit_5pct    = joh.cvt[0, 1]
            joh_cointegrated = joh_trace_stat > joh_crit_5pct
        except Exception:
            joh_trace_stat, joh_crit_5pct, joh_cointegrated = np.nan, np.nan, False

        records.append({
            "date":                  date,
            "eg_pvalue":             eg_pvalue,
            "eg_cointegrated":       eg_cointegrated,
            "johansen_trace_stat":   joh_trace_stat,
            "johansen_crit_5pct":    joh_crit_5pct,
            "johansen_cointegrated": joh_cointegrated,
            "both_cointegrated":     eg_cointegrated and joh_cointegrated,
        })

    return pd.DataFrame(records).set_index("date")


def summarise_rolling_cointegration(rolling_df: pd.DataFrame, pair_label: str = "") -> None:
    """Print a human-readable summary of rolling cointegration results."""
    n = len(rolling_df)
    eg_pct   = rolling_df["eg_cointegrated"].sum()   / n * 100
    joh_pct  = rolling_df["johansen_cointegrated"].sum() / n * 100
    both_pct = rolling_df["both_cointegrated"].sum() / n * 100

    label = f" [{pair_label}]" if pair_label else ""
    print(f"\n--- Rolling Cointegration Summary{label} (window={n} windows) ---")
    print(f"  Engle-Granger cointegrated  : {eg_pct:5.1f}% of windows")
    print(f"  Johansen cointegrated       : {joh_pct:5.1f}% of windows")
    print(f"  Both tests agree (AND-gate) : {both_pct:5.1f}% of windows")

    # Find contiguous cointegrated runs (both tests) for regime awareness
    both = rolling_df["both_cointegrated"]
    if both.any():
        runs = both.astype(int).diff().fillna(both.astype(int))
        starts = rolling_df.index[runs == 1].tolist()
        ends   = rolling_df.index[runs == -1].tolist()
        # If still cointegrated at the end, close the last run
        if len(starts) > len(ends):
            ends.append(rolling_df.index[-1])
        print(f"  Cointegrated regimes (both tests):")
        for s, e in zip(starts, ends):
            print(f"    {s.date()} → {e.date()}")
    else:
        print("  No windows where both tests agree — pair not tradeable under strict criteria.")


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
    run_rolling_coint: bool = False,
    rolling_coint_window: int = ROLLING_COINT_WINDOW,
    db: Optional["DB"] = None,
) -> tuple[pd.DataFrame, dict, Optional[pd.DataFrame]]:
    """
    Full data preparation pipeline for a single pair.

    Returns
    -------
    (spread_df, coint_stats, rolling_coint_df)
        rolling_coint_df is None unless run_rolling_coint=True.
    """
    prices = fetch_prices(ticker_a, ticker_b, start=start, end=end)
    prices = clean_and_align(prices)

    coint_output = test_cointegration(prices)
    eg_flag  = "✓" if coint_output["eg_cointegrated"]       else "✗"
    joh_flag = "✓" if coint_output["johansen_cointegrated"] else "✗"
    print(
        f"{ticker_a}/{ticker_b} — EG: {eg_flag} (p={coint_output['eg_pvalue']:.3f})  "
        f"Johansen: {joh_flag} (trace={coint_output['johansen_trace_stat']:.2f} "
        f"vs crit={coint_output['johansen_crit_5pct']:.2f})  "
        f"ADF spread: p={coint_output['adf_spread_pvalue']:.3f}  "
        f"→ is_cointegrated={coint_output['is_cointegrated']}"
    )

    # Rolling cointegration (optional — can be slow for long histories)
    rolling_coint_df: Optional[pd.DataFrame] = None
    if run_rolling_coint:
        print(f"  Running rolling cointegration ({rolling_coint_window}-day window)…")
        rolling_coint_df = rolling_cointegration(prices, window=rolling_coint_window)
        summarise_rolling_cointegration(rolling_coint_df, pair_label=f"{ticker_a}/{ticker_b}")

    spread_df = compute_spread(prices, rolling_hedge_lookback)
    output    = compute_zscore(spread_df, zscore_window)

    if db is not None:
        pair_id = db.save_pair_data(
            ticker_a=ticker_a,
            ticker_b=ticker_b,
            start_date=start,
            end_date=end,
            df=output,
            coint_stats=coint_output,
        )
        print(f"  Saved to DB: prepared_pairs.id={pair_id}")

    return output, coint_output, rolling_coint_df


# ===========================================================================
# Quick smoke-test  —  run:  python -m mean_reversion.data_prep
# ===========================================================================

if __name__ == "__main__":
    import sys
    # Ensure repo root is on sys.path whether run as `python -m` or directly
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from db import DB

    START = "2015-01-01"
    END   = "2024-12-31"

    db_path = Path(__file__).resolve().parent.parent / "data" / "backtesting.db"
    db_path.parent.mkdir(exist_ok=True)
    db = DB(db_path)

    # -----------------------------------------------------------------------
    # 1. Run all pairs through full static cointegration + rolling window
    # -----------------------------------------------------------------------
    print("=" * 70)
    print(f"Running cointegration screening for all pairs ({START} → {END})")
    print("=" * 70)

    for ticker_a, ticker_b in PAIRS:
        try:
            df, stats, rolling_df = prepare_pair(
                ticker_a=ticker_a,
                ticker_b=ticker_b,
                start=START,
                end=END,
                run_rolling_coint=True,
                rolling_coint_window=ROLLING_COINT_WINDOW,
                db=db,
            )
        except Exception as exc:
            print(f"  {ticker_a}/{ticker_b} — ERROR: {exc}")

    # -----------------------------------------------------------------------
    # 2. Detailed inspection of KO/PEP
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Detailed output — KO / PEP")
    print("=" * 70)
    df, stats, rolling_df = prepare_pair(
        ticker_a="KO",
        ticker_b="PEP",
        start=START,
        end=END,
        run_rolling_coint=True,
        rolling_coint_window=ROLLING_COINT_WINDOW,
    )

    print(f"\nStatic cointegration results:")
    print(f"  Engle-Granger p-value      : {stats['eg_pvalue']:.4f}  ({'PASS' if stats['eg_cointegrated'] else 'FAIL'})")
    print(f"  Johansen trace stat        : {stats['johansen_trace_stat']:.4f}  (5% crit: {stats['johansen_crit_5pct']:.4f})  ({'PASS' if stats['johansen_cointegrated'] else 'FAIL'})")
    print(f"  ADF spread p-value         : {stats['adf_spread_pvalue']:.4f}")
    print(f"  Hedge ratio                : {stats['hedge_ratio_initial']:.4f}")
    print(f"  Cointegrated (AND-gate)    : {stats['is_cointegrated']}")
    print(f"\nSpread DataFrame shape : {df.shape}")
    print(f"Z-score range          : [{df['zscore'].min():.2f}, {df['zscore'].max():.2f}]")
    print(f"NaNs in zscore         : {df['zscore'].isna().sum()}")
    print(f"\nFirst 5 rows:\n{df[['KO', 'PEP', 'spread', 'hedge_ratio', 'zscore']].dropna().head()}")

    # -----------------------------------------------------------------------
    # 3. SPY/IVV sanity check — should cointegrate strongly
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Sanity check — SPY / IVV (same index, different wrappers)")
    print("=" * 70)
    _, spy_stats, _ = prepare_pair(
        ticker_a="SPY",
        ticker_b="IVV",
        start=START,
        end=END,
        run_rolling_coint=False,   # skip rolling for speed; static is sufficient here
    )
    eg_ok  = "✓ PASS" if spy_stats["eg_cointegrated"]       else "✗ FAIL (unexpected)"
    joh_ok = "✓ PASS" if spy_stats["johansen_cointegrated"] else "✗ FAIL (unexpected)"
    print(f"  Engle-Granger : {eg_ok}  (p={spy_stats['eg_pvalue']:.4f})")
    print(f"  Johansen      : {joh_ok}  (trace={spy_stats['johansen_trace_stat']:.2f})")

    # Round-trip check: reload from DB
    df2, stats2 = db.get_pair_data("KO", "PEP", START, END)
    assert df2.shape == df.shape, "Round-trip shape mismatch!"
    print(f"\nRound-trip from DB OK — shape {df2.shape} ✓")
