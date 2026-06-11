# Clustering-Based Pairs Trading

This project tests whether clustering methods can identify pairs with stronger mean reversion and better out-of-sample trading performance than traditional pair-selection methods.

The pipeline:

1. Downloads adjusted close prices with `yfinance`.
2. Computes log returns and splits data into train/test periods by date.
3. Builds return-based stock features using only the training period.
4. Runs K-Means and hierarchical clustering.
5. Generates same-cluster candidate pairs.
6. Compares clustering-selected pairs against manual industry, correlation-based, and cointegration-based benchmarks.
7. Backtests a z-score spread strategy out of sample with transaction costs.
8. Saves tables and figures under `results/`.

## Setup

```bash
cd final_project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Useful options:

```bash
python main.py --start 2015-01-01 --end 2025-01-01 --split 2020-01-01
python main.py --max-pairs 20 --clusters 10 --entry-z 2.0 --exit-z 0.5 --cost-bps 5
python main.py --tickers AAPL MSFT NVDA AMD JPM BAC KO PEP XOM CVX
```

## Outputs

Key files:

- `data/raw/adjusted_close_prices.csv`
- `data/processed/log_returns.csv`
- `data/processed/features.csv`
- `results/tables/cluster_assignments.csv`
- `results/tables/selected_pairs.csv`
- `results/tables/method_comparison.csv`
- `results/tables/pair_backtest_summaries.csv`
- `results/figures/cumulative_returns.png`
- `results/figures/kmeans_pca_clusters.png`
- `results/figures/hierarchical_pca_clusters.png`
- `results/figures/hierarchical_dendrogram.png`

## Methodology Notes

Pair selection, feature construction, clustering, correlation ranking, cointegration ranking, and hedge-ratio estimation are performed using the training period only. The test period is reserved for out-of-sample backtesting.

The default universe is a liquid cross-sector U.S. stock list plus SPY as the market feature benchmark. Using current liquid stocks introduces survivorship bias, which should be discussed in the final report.

The backtest uses a simple spread z-score rule:

- short spread when z-score is above the entry threshold,
- long spread when z-score is below the negative entry threshold,
- exit when absolute z-score falls below the exit threshold,
- optionally stop out when absolute z-score exceeds the stop threshold,
- subtract transaction costs when positions change.

The regression coefficient is treated as a share hedge ratio. Daily dollar
P&L is computed as the change in stock 1 minus the hedge ratio times the change
in stock 2, then divided by the prior day's gross dollar exposure.

## Repository Structure

```text
final_project/
├── main.py
├── requirements.txt
├── src/
├── data/
├── results/
├── notebooks/
└── report/
```
