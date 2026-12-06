"""Performance and risk metrics computed from a Series of daily returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TRADING_DAYS


def annualized_return(returns: pd.Series) -> float:
    """Geometric annualised return (CAGR)."""
    n = len(returns)
    if n == 0:
        return np.nan
    return float((1.0 + returns).prod() ** (TRADING_DAYS / n) - 1.0)


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    """Annualised Sharpe ratio. ``rf`` is the annual risk-free rate."""
    excess = returns - rf / TRADING_DAYS
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return np.nan
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    """Like Sharpe, but only penalises downside deviation."""
    excess = returns - rf / TRADING_DAYS
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if downside == 0:
        return np.nan
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown from the running peak of the equity curve (values <= 0)."""
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)  # the starting capital counts as a peak
    return equity / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series) -> float:
    mdd = abs(max_drawdown(returns))
    return np.nan if mdd == 0 else float(annualized_return(returns) / mdd)


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """1-day historical Value-at-Risk, reported as a positive loss."""
    return float(-returns.quantile(1.0 - level))


def historical_cvar(returns: pd.Series, level: float = 0.95) -> float:
    """1-day Expected Shortfall: average loss on days worse than the VaR."""
    cutoff = returns.quantile(1.0 - level)
    return float(-returns[returns <= cutoff].mean())


def performance_summary(returns: pd.Series, rf: float = 0.0) -> pd.Series:
    return pd.Series(
        {
            "Ann. return": annualized_return(returns),
            "Ann. volatility": annualized_volatility(returns),
            "Sharpe": sharpe_ratio(returns, rf),
            "Sortino": sortino_ratio(returns, rf),
            "Max drawdown": max_drawdown(returns),
            "Calmar": calmar_ratio(returns),
            "VaR 95% (1d)": historical_var(returns),
            "CVaR 95% (1d)": historical_cvar(returns),
            "Hit rate": float((returns > 0).mean()),
        }
    )


def compare(returns_by_name: dict[str, pd.Series], rf: float = 0.0) -> pd.DataFrame:
    """Side-by-side summary table, one column per strategy."""
    return pd.DataFrame({k: performance_summary(v, rf) for k, v in returns_by_name.items()})
