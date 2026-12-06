# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Run with:  pytest -q   (or: python -m pytest)"""
import numpy as np
import pandas as pd

from quantlab import metrics, strategies as strat
from quantlab.backtest import run_backtest
from quantlab.data import simulate_prices


def test_max_drawdown_known_case():
    # equity: 1.10 -> 0.88 -> 0.924  => max drawdown = 0.88 / 1.10 - 1 = -20%
    r = pd.Series([0.10, -0.20, 0.05])
    assert np.isclose(metrics.max_drawdown(r), -0.20)


def test_sharpe_of_constant_returns_is_nan():
    assert np.isnan(metrics.sharpe_ratio(pd.Series([0.001] * 50)))


def test_cvar_is_at_least_var():
    r = pd.Series(np.linspace(-0.10, 0.10, 201))
    assert np.isclose(metrics.historical_var(r, 0.95), 0.09, atol=1e-6)
    assert metrics.historical_cvar(r, 0.95) > metrics.historical_var(r, 0.95)


def test_buy_and_hold_equals_equal_weight_when_no_costs():
    prices = simulate_prices(n_assets=3, n_days=300)
    res = run_backtest(prices, strat.buy_and_hold(prices), cost_bps=0)
    expected = prices.pct_change().fillna(0.0).mean(axis=1)
    assert np.allclose(res.returns, expected)


def test_signal_is_lagged_one_day():
    prices = simulate_prices(n_assets=2, n_days=100)
    signals = strat.sma_crossover(prices, 5, 20)
    res = run_backtest(prices, signals)
    pd.testing.assert_frame_equal(res.positions.iloc[1:], signals.shift(1).iloc[1:])
    assert (res.positions.iloc[0] == 0).all()


def test_transaction_costs_are_charged():
    prices = simulate_prices(n_assets=2, n_days=50)
    no_cost = run_backtest(prices, strat.buy_and_hold(prices), cost_bps=0)
    with_cost = run_backtest(prices, strat.buy_and_hold(prices), cost_bps=10)
    # buy & hold only trades once (entry on day 1): one-off cost of 10 bps
    diff = (no_cost.returns - with_cost.returns)
    assert np.isclose(diff.sum(), 0.001)


def test_signals_are_causal():
    """Signals at date t must not change if future prices are removed."""
    prices = simulate_prices(n_assets=2, n_days=500)
    cut = 300
    builders = [
        lambda p: strat.sma_crossover(p, 20, 100, long_short=True),
        lambda p: strat.momentum(p, 60, 5),
        lambda p: strat.zscore_mean_reversion(p, 20, 1.0),
    ]
    for build in builders:
        pd.testing.assert_frame_equal(build(prices).iloc[:cut], build(prices.iloc[:cut]))
