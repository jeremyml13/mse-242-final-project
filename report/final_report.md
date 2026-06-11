# Clustering-Based Pairs Trading Report

## Research Question

Can clustering-based pair selection uncover stock pairs with stronger mean reversion and better out-of-sample trading performance than correlation-based, cointegration-based, or manually selected industry pairs?

## Data

Use adjusted close prices from Yahoo Finance over the configured sample period. The default run uses 2015-01-01 through 2025-01-01, with a train/test split on 2020-01-01.

Discuss:

- stock universe construction,
- missing-data filtering,
- adjusted prices,
- survivorship bias from using a current liquid-stock universe.

## Feature Engineering

Features are computed using only the training period:

- mean daily return,
- annualized return,
- volatility,
- beta to SPY,
- 3-month, 6-month, and 12-month momentum,
- maximum drawdown,
- correlation with SPY,
- average absolute return,
- skewness,
- kurtosis.

Features are standardized before clustering.

## Pair Selection Methods

Compare five methods:

- Manual Industry Pairs,
- Correlation-Based,
- Cointegration-Based,
- K-Means Clustering,
- Hierarchical Clustering.

For clustering methods, pairs are generated only within the same cluster and ranked by training-period correlation.

## Spread Construction

For each pair, estimate the hedge ratio on the training period:

```text
P1_t = alpha + beta * P2_t + error_t
```

The test-period spread uses the fixed training-period alpha and beta.

## Backtest

Use an out-of-sample z-score strategy:

- enter short spread when z-score > 2,
- enter long spread when z-score < -2,
- exit when |z-score| < 0.5,
- include transaction costs when positions change.

Because beta is a share hedge ratio, daily strategy returns are calculated
from dollar price changes:

```text
dollar P&L_t = position_(t-1) * (change in P1_t - beta * change in P2_t)
return_t = dollar P&L_t / (P1_(t-1) + |beta| * P2_(t-1))
```

This normalizes each pair by its prior gross dollar exposure before pairs are
combined into an equal-weight portfolio.

## Results

After running `python main.py`, insert the method comparison table from:

```text
results/tables/method_comparison.csv
```

Include cumulative return plots from:

```text
results/figures/cumulative_returns.png
```

## Interpretation

Discuss whether clustering-based pairs outperform benchmarks on:

- cumulative return,
- annualized return,
- Sharpe ratio,
- maximum drawdown,
- win rate,
- number of trades,
- average holding period.

A valid conclusion may be positive, negative, or mixed. The key is to connect performance to pair selection quality, mean reversion, transaction costs, and out-of-sample robustness.

## Limitations

- Current-ticker universe may create survivorship bias.
- Yahoo Finance data may have vendor issues.
- Simple z-score rules may not be optimal.
- Transaction costs are simplified.
- Clustering similar stocks does not guarantee cointegrated spreads.
