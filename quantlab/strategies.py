# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Trading signals.

Every function takes a prices DataFrame (dates x assets) and returns a DataFrame
of the same shape with target positions in [-1, 1] (1 = fully long,
-1 = fully short, 0 = flat). Signals at date t only use information up to t;
the backtester is responsible for delaying them by one bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(prices: pd.DataFrame) -> pd.DataFrame:
    """Benchmark: always fully long."""
    return pd.DataFrame(1.0, index=prices.index, columns=prices.columns)


def sma_crossover(
    prices: pd.DataFrame, fast: int = 50, slow: int = 200, long_short: bool = False
) -> pd.DataFrame:
    """Trend following: long when the fast SMA is above the slow SMA."""
    if fast >= slow:
        raise ValueError("fast window must be smaller than slow window")
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    long = (fast_ma > slow_ma).astype(float)  # NaN comparisons -> False -> 0
    if long_short:
        return (2.0 * long - 1.0).where(slow_ma.notna(), 0.0)
    return long


def momentum(prices: pd.DataFrame, lookback: int = 120, skip: int = 5) -> pd.DataFrame:
    """Time-series momentum: go long/short following the sign of the past return.

    The return is measured between t-lookback and t-skip; skipping the most
    recent days avoids contamination from short-term reversal.
    """
    past_ret = prices.shift(skip) / prices.shift(lookback) - 1.0
    return np.sign(past_ret).fillna(0.0)


def zscore_mean_reversion(
    prices: pd.DataFrame, window: int = 20, entry_z: float = 1.0
) -> pd.DataFrame:
    """Mean reversion: fade moves that are > entry_z standard deviations away
    from the rolling mean. Position size scales with the z-score (capped at 2)."""
    z = (prices - prices.rolling(window).mean()) / prices.rolling(window).std()
    position = (-z).where(z.abs() > entry_z, 0.0).clip(-2.0, 2.0) / 2.0
    return position.fillna(0.0)
