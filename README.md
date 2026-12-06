> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# quantlab: a small vectorised backtesting toolkit

A compact backtesting project built **only with NumPy and pandas**. It includes three classic strategies, a vectorised backtester with transaction costs and a one-bar signal lag (so there is no look-ahead bias), a set of standard risk/return metrics, and an in-sample / out-of-sample check that shows how easily parameter tuning can overfit.

![equity curves](results/equity_curves.png)

## What's inside

| Module | Content |
|---|---|
| `quantlab/data.py` | CSV loader plus a synthetic market simulator (a 2-regime Markov chain driving a single-factor model) |
| `quantlab/strategies.py` | Buy & hold benchmark, SMA crossover, time-series momentum, z-score mean reversion |
| `quantlab/backtest.py` | Vectorised backtester: signal lag, equal-weight portfolio, costs in bps, turnover |
| `quantlab/metrics.py` | CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, historical VaR / CVaR, hit rate |
| `main.py` | End-to-end demo: strategy comparison + SMA grid search with train/test split |
| `tests/` | Unit tests (known drawdown, cost accounting, signal lag, **causality of signals**) |

## Run it

```bash
pip install -r requirements.txt
python main.py                    # synthetic data
python main.py --csv prices.csv   # your own data: dates in col 0, one price column per asset
python main.py --plot --cost-bps 10
pytest -q
```

## Sample output (synthetic data, seed 42, 5 bps costs)

```
                 Buy & Hold  SMA 50/200  Momentum 120d  Mean-rev z(20)
Ann. return           0.132       0.060          0.032          -0.028
Ann. volatility       0.160       0.109          0.117           0.076
Sharpe                0.856       0.587          0.326          -0.344
Max drawdown         -0.257      -0.185         -0.208          -0.403

Best in-sample: SMA 50/100 -> Sharpe train 0.93 vs test 0.17
Average test Sharpe across the whole grid: 0.05
```

## Design decisions and what the results mean

* **No look-ahead bias.** A signal computed at the close of day *t* is traded on day *t+1* (`signals.shift(1)`). A test verifies that signals never depend on future prices.
* **Costs matter.** Mean reversion has ~40x the turnover of the SMA strategy, which is why costs hurt it so much.
* **Overfitting check.** The best SMA parameters in-sample lose most of their Sharpe out-of-sample. That is what you should expect when you pick the maximum from a grid.
* **Synthetic data is not evidence of alpha.** The simulator exists only so the project can run without downloading any data. Here buy & hold wins, which is a legitimate result: the trend strategies mostly trade return for lower volatility and drawdown. Run it on real prices with `--csv` for something meaningful.

## Limitations (deliberately out of scope)

The project has no slippage model, borrow/financing costs, volatility-based position sizing, or survivorship-bias handling. Portfolio weights are 1/N and rebalanced daily.

## Possible extensions

Volatility targeting, walk-forward optimisation, transaction cost sensitivity sweep, bootstrap confidence intervals for the Sharpe ratio.

---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
