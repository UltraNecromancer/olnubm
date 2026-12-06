# free signals: https://194-242-56-10.sslip.io/m/gh
"""Vectorised backtester for a portfolio of independent per-asset signals."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series      # daily net portfolio returns
    equity: pd.Series      # equity curve (starts at initial_capital)
    positions: pd.DataFrame  # positions actually held each day (after the lag)
    turnover: pd.Series    # average absolute position change per day


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    cost_bps: float = 5.0,
    initial_capital: float = 1.0,
) -> BacktestResult:
    """Backtest target-position signals.

    Conventions / assumptions
    -------------------------
    * No look-ahead: the signal computed at close of day t is traded and held
      during day t+1 (``signals.shift(1)``).
    * Capital is split equally across assets (1/N each), rebalanced daily.
    * Transaction costs = ``cost_bps`` basis points per unit of position change.
    * No slippage model, no financing/borrow costs, no leverage constraints.
    """
    if not prices.index.equals(signals.index) or not prices.columns.equals(signals.columns):
        raise ValueError("prices and signals must share the same index and columns")

    asset_ret = prices.pct_change().fillna(0.0)
    positions = signals.shift(1).fillna(0.0)

    gross = positions * asset_ret

    trades = positions.diff().abs()
    trades.iloc[0] = positions.iloc[0].abs()  # cost of opening the initial position
    costs = trades * (cost_bps / 10_000.0)

    net_by_asset = gross - costs
    port_ret = net_by_asset.mean(axis=1)
    port_ret.name = "returns"

    equity = initial_capital * (1.0 + port_ret).cumprod()
    equity.name = "equity"

    return BacktestResult(
        returns=port_ret,
        equity=equity,
        positions=positions,
        turnover=trades.mean(axis=1),
    )
