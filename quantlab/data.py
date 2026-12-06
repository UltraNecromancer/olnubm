# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Data utilities: load prices from a CSV or simulate a synthetic market."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_prices_csv(path: str) -> pd.DataFrame:
    """Load a price table from CSV.

    Expected format: first column = dates, one column per asset (adjusted close).
    Example: download several tickers from Yahoo Finance and merge them.
    """
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices = prices.sort_index().apply(pd.to_numeric, errors="coerce")
    return prices.dropna(how="all").ffill().dropna()


def simulate_prices(
    n_assets: int = 5,
    n_days: int = TRADING_DAYS * 10,
    seed: int = 42,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Simulate correlated prices with a two-regime (bull/bear) market factor.

    Model (single-factor, log-returns):
        r_i,t = beta_i * r_market,t + eps_i,t

    The market factor follows a 2-state Markov chain: a calm, positive-drift
    "bull" regime and a volatile, negative-drift "bear" regime. Regimes are
    persistent, which gives the series some trend structure. Idiosyncratic
    noise eps is i.i.d. normal.

    NOTE: this is synthetic data for demonstrating the pipeline. It says
    nothing about real-world performance.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS

    # --- 1) Market regime path (0 = bull, 1 = bear) --------------------------
    mu = np.array([0.15, -0.25])        # annual drift per regime
    sigma = np.array([0.12, 0.30])      # annual volatility per regime
    p_stay = np.array([0.995, 0.970])   # P(stay in regime) per day

    regime = np.zeros(n_days, dtype=int)
    u = rng.random(n_days)
    for t in range(1, n_days):
        stays = u[t] < p_stay[regime[t - 1]]
        regime[t] = regime[t - 1] if stays else 1 - regime[t - 1]

    market_ret = (mu[regime] - 0.5 * sigma[regime] ** 2) * dt \
        + sigma[regime] * np.sqrt(dt) * rng.standard_normal(n_days)

    # --- 2) Single-factor model for the assets -------------------------------
    betas = rng.uniform(0.7, 1.3, size=n_assets)
    idio_vol = rng.uniform(0.08, 0.20, size=n_assets)
    idio = idio_vol * np.sqrt(dt) * rng.standard_normal((n_days, n_assets))

    log_ret = market_ret[:, None] * betas + idio
    prices = 100.0 * np.exp(np.cumsum(log_ret, axis=0))

    index = pd.bdate_range(start=start, periods=n_days)
    columns = [f"ASSET_{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=index, columns=columns)
