# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Demo: backtest a few classic strategies, compare risk/return, and check
for overfitting with a simple in-sample / out-of-sample split.

Usage:
    python main.py                      # synthetic data
    python main.py --csv prices.csv     # your own prices (date + one column/asset)
    python main.py --plot               # also save equity curve (needs matplotlib)
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from quantlab import strategies as strat
from quantlab.backtest import run_backtest
from quantlab.data import load_prices_csv, simulate_prices
from quantlab.metrics import compare, drawdown_series, sharpe_ratio

pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
pd.set_option("display.width", 120)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--csv", help="CSV with dates in the first column and one price column per asset")
    p.add_argument("--cost-bps", type=float, default=5.0, help="transaction cost per unit traded, in bps")
    p.add_argument("--train-frac", type=float, default=0.7, help="fraction of data used as in-sample")
    p.add_argument("--seed", type=int, default=42, help="seed for the synthetic data")
    p.add_argument("--plot", action="store_true", help="save an equity-curve plot (requires matplotlib)")
    return p.parse_args()


def section(title: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def grid_search_sma(prices, cost_bps, train_frac):
    """Pick SMA windows by in-sample Sharpe, then report out-of-sample Sharpe."""
    split = int(len(prices) * train_frac)
    rows = []
    for fast, slow in itertools.product([10, 20, 30, 50], [100, 150, 200, 250]):
        res = run_backtest(prices, strat.sma_crossover(prices, fast, slow), cost_bps)
        rows.append(
            {
                "fast": fast,
                "slow": slow,
                "Sharpe (train)": sharpe_ratio(res.returns.iloc[:split]),
                "Sharpe (test)": sharpe_ratio(res.returns.iloc[split:]),
            }
        )
    grid = pd.DataFrame(rows).sort_values("Sharpe (train)", ascending=False)
    return grid, split


def main() -> None:
    args = parse_args()
    prices = load_prices_csv(args.csv) if args.csv else simulate_prices(seed=args.seed)
    source = args.csv or f"synthetic (seed={args.seed})"
    print(f"Data: {source} | {prices.shape[1]} assets | "
          f"{prices.index[0].date()} -> {prices.index[-1].date()} ({len(prices)} days)")

    # ---- 1) Strategy comparison ---------------------------------------------
    signals = {
        "Buy & Hold": strat.buy_and_hold(prices),
        "SMA 50/200": strat.sma_crossover(prices, 50, 200),
        "Momentum 120d": strat.momentum(prices, 120, 5),
        "Mean-rev z(20)": strat.zscore_mean_reversion(prices, 20, 1.0),
    }
    results = {name: run_backtest(prices, s, args.cost_bps) for name, s in signals.items()}

    section(f"Full-sample performance (costs = {args.cost_bps} bps)")
    table = compare({name: r.returns for name, r in results.items()})
    print(table)

    section("Average daily turnover")
    print(pd.Series({n: r.turnover.mean() for n, r in results.items()}, name="turnover"))

    # ---- 2) Overfitting check -----------------------------------------------
    grid, split = grid_search_sma(prices, args.cost_bps, args.train_frac)
    section(f"SMA grid search: train until {prices.index[split - 1].date()}, "
            f"test afterwards")
    print(grid.head(5).to_string(index=False))
    best = grid.iloc[0]
    print(f"\nBest in-sample: SMA {int(best['fast'])}/{int(best['slow'])} -> "
          f"Sharpe train {best['Sharpe (train)']:.2f} vs test {best['Sharpe (test)']:.2f}")
    print(f"Average test Sharpe across the whole grid: {grid['Sharpe (test)'].mean():.2f}")

    # ---- 3) Save outputs -----------------------------------------------------
    out = Path("results")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "summary.csv")
    pd.DataFrame({n: r.equity for n, r in results.items()}).to_csv(out / "equity_curves.csv")
    print(f"\nSaved tables to {out}/")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1]})
        for name, r in results.items():
            ax1.plot(r.equity, label=name)
        ax1.set_title("Equity curves (start = 1.0)")
        ax1.legend()
        ax2.fill_between(results["SMA 50/200"].returns.index,
                         drawdown_series(results["SMA 50/200"].returns), 0, alpha=0.5)
        ax2.set_title("SMA 50/200 drawdown")
        fig.tight_layout()
        fig.savefig(out / "equity_curves.png", dpi=120)
        print(f"Saved plot to {out / 'equity_curves.png'}")


if __name__ == "__main__":
    main()
