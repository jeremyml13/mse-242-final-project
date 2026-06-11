# Ethan Updates

## June 11, 2026: Corrected P&L Accounting

The original backtest mixed two different meanings of the hedge ratio.

The spread regression is:

```text
Price1 = alpha + beta * Price2 + error
```

In this equation, `beta` is a share hedge ratio. A long-spread position owns
one share of stock 1 and shorts `beta` shares of stock 2. The old code instead
multiplied `beta` by each stock's percentage return, which treated `beta` like
a portfolio weight:

```text
(return1 - beta * return2) / (1 + abs(beta))
```

That calculation is inconsistent when the two stocks have different prices.
The corrected backtest first computes dollar P&L from the share positions:

```text
dollar P&L = position * (change in Price1 - beta * change in Price2)
```

It then divides by the prior day's gross dollar exposure:

```text
pair return = dollar P&L / (Price1 + abs(beta) * Price2)
```

Transaction costs remain measured in basis points of gross capital and are
charged whenever the spread position changes. The corrected implementation is
in `src/backtest.py`, with hand-checkable tests in `tests/test_backtest.py`.

All downstream backtest outputs were regenerated after this change, including:

- `data/processed/method_daily_returns.csv`
- `results/tables/method_comparison.csv`
- `results/tables/pair_backtest_summaries.csv`
- `results/tables/trades.csv`
- `results/figures/cumulative_returns.png`

The corrected default results still rank K-Means and hierarchical clustering
above the manual, correlation, and cointegration baselines, but the exact
returns, Sharpe ratios, drawdowns, and trade returns changed.
