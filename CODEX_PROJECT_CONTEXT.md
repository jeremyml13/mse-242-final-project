# Clustering-Based Pairs Trading Project

## Project Goal

Build a machine learning-based pairs trading project that tests whether clustering methods can identify profitable stock pairs better than traditional pair-selection methods.

The main research question is:

> Can clustering-based pair selection uncover stock pairs with stronger mean-reversion and better out-of-sample trading performance than correlation-based, cointegration-based, or manually selected industry pairs?

This project is for MS&E 242: Machine Learning for Algorithmic Trading. It should connect to the course topics of pairs trading, statistical arbitrage, machine learning, return modeling, and portfolio/trading performance evaluation.

---

## High-Level Project Description

Traditional pairs trading often starts with pairs chosen manually, such as KO/PEP, XOM/CVX, or JPM/BAC. This project instead uses clustering methods to group stocks with similar return behavior and financial characteristics. Candidate pairs are then generated from within each cluster. For each pair, we construct a spread, test for mean reversion, run a simple pairs trading strategy, and compare the out-of-sample performance against traditional benchmarks.

The final goal is not necessarily to prove that clustering always wins. A good result could be either:
- clustering finds better pairs than traditional methods, or
- traditional cointegration/correlation methods still perform better, showing that clustering alone is not enough.

Either result is useful if the analysis is careful.

---

## Suggested Data

Use a stock universe such as:

- S&P 500 stocks
- Top 100 or top 200 U.S. stocks by market cap
- A fixed list of liquid stocks across several sectors

Potential data sources:
- Yahoo Finance via `yfinance`
- Stooq
- Alpha Vantage
- WRDS/CRSP if available
- Kaggle datasets if needed

Recommended sample period:
- Example: 2015-2024
- Use earlier years for training/pair selection
- Use later years for out-of-sample testing

Important: avoid look-ahead bias. Pair selection and parameter estimation should only use past data relative to the test period.

---

## Stock Features for Clustering

Each stock should be represented as a vector of characteristics.

### Return-Based Features

These are probably the most important for pairs trading.

Examples:
- Mean daily return
- Volatility
- Beta to SPY or market index
- 3-month momentum
- 6-month momentum
- 12-month momentum
- Maximum drawdown
- Correlation with SPY
- Average absolute return
- Skewness of returns
- Kurtosis of returns

### Fundamental Features, Optional

These may be harder to collect but could improve the project.

Examples:
- Market capitalization
- P/E ratio
- P/B ratio
- Revenue growth
- Profit margin
- Debt-to-equity ratio
- Return on equity

### Trading/Liquidity Features, Optional

Examples:
- Average daily volume
- Dollar volume
- Bid-ask spread, if available
- Turnover

Start with return-based features first. Add fundamental or liquidity features only if time permits.

---

## Methodology

### 1. Download and Clean Data

Tasks:
- Download adjusted close prices for chosen stock universe.
- Drop stocks with too much missing data.
- Compute daily log returns.
- Align all stocks on the same trading dates.
- Split data into training and testing periods.

Possible folder:
```text
src/data_loader.py
```

Possible functions:
```python
download_prices(tickers, start_date, end_date)
compute_log_returns(prices)
train_test_split_by_date(data, split_date)
```

---

### 2. Build Stock Feature Matrix

For each stock, compute features using only the training period.

Possible file:
```text
src/features.py
```

Possible functions:
```python
compute_return_features(returns, market_returns=None)
standardize_features(feature_df)
```

The final feature matrix should look like:

| ticker | mean_return | volatility | beta | momentum_6m | momentum_12m | max_drawdown |
|--------|-------------|------------|------|-------------|--------------|--------------|
| AAPL   | ...         | ...        | ...  | ...         | ...          | ...          |
| MSFT   | ...         | ...        | ...  | ...         | ...          | ...          |

Standardize features before clustering.

---

### 3. Apply Clustering Methods

Use at least two clustering methods:

1. K-Means clustering
2. Hierarchical clustering

Optional:
3. Spectral clustering

Possible file:
```text
src/clustering.py
```

Possible functions:
```python
run_kmeans(features, n_clusters)
run_hierarchical(features, n_clusters)
assign_clusters(features, method)
```

For K-Means:
- Try different values of `K`, such as 5, 10, 15, 20.
- Use validation or silhouette score to choose K.

For hierarchical clustering:
- Try linkage methods such as `ward`, `average`, or `complete`.
- Cut the dendrogram to get a chosen number of clusters.

---

### 4. Generate Candidate Pairs

After clustering, generate pairs only from stocks inside the same cluster.

Possible file:
```text
src/pairs.py
```

Possible functions:
```python
generate_pairs_from_clusters(cluster_assignments)
filter_pairs_by_min_history(pairs, prices)
```

Example:

If a cluster contains:
```text
AAPL, MSFT, NVDA, AMD
```

Candidate pairs:
```text
AAPL/MSFT
AAPL/NVDA
AAPL/AMD
MSFT/NVDA
MSFT/AMD
NVDA/AMD
```

To keep the project manageable, limit the number of pairs by selecting:
- top pairs by within-cluster correlation, or
- top pairs by cointegration p-value, or
- a maximum number of pairs per cluster.

---

### 5. Construct the Spread

For each pair, estimate:

```text
P1_t = alpha + beta * P2_t + error_t
```

The spread is:

```text
spread_t = P1_t - beta * P2_t - alpha
```

Use the training period to estimate `alpha` and `beta`.

Possible file:
```text
src/spread.py
```

Possible functions:
```python
estimate_spread(price1, price2)
compute_zscore(spread, lookback_window)
test_cointegration(price1, price2)
estimate_mean_reversion_speed(spread)
```

---

### 6. Trading Strategy

Use a simple z-score pairs trading rule.

Example rules:

- Enter short-spread trade when z-score > 2
  - Short stock 1
  - Long beta shares of stock 2

- Enter long-spread trade when z-score < -2
  - Long stock 1
  - Short beta shares of stock 2

- Exit when abs(z-score) < 0.5

- Optional stop-loss when abs(z-score) > 3 or 4

Possible file:
```text
src/backtest.py
```

Possible functions:
```python
backtest_pair(price1, price2, alpha, beta, entry_z=2.0, exit_z=0.5)
backtest_many_pairs(pairs, prices)
```

Include transaction costs if possible:
- Example: 5-10 basis points per trade
- Or a simple fixed cost per position change

---

## Benchmarks

Compare clustering-selected pairs against at least two traditional approaches.

### Benchmark 1: Manual Industry Pairs

Examples:
- KO / PEP
- XOM / CVX
- JPM / BAC
- WMT / TGT
- V / MA
- HD / LOW

These are pairs chosen by business similarity.

### Benchmark 2: Correlation-Based Pairs

Compute pairwise correlations during the training period and select the highest-correlation pairs.

### Benchmark 3: Cointegration-Based Pairs

Run cointegration tests on candidate pairs and select pairs with the strongest cointegration evidence.

This is probably the most important benchmark because pairs trading is usually based on mean reversion and stable long-run relationships.

---

## Evaluation Metrics

Use at least three metrics. Suggested metrics:

- Cumulative return
- Annualized return
- Sharpe ratio
- Maximum drawdown
- Win rate
- Number of trades
- Average holding period
- Average return per trade
- Turnover
- Profit after transaction costs

The project instructions ask for careful performance evaluation and benchmark comparison, so include both numerical results and financial interpretation.

---

## Suggested Repository Structure

```text
pairs-trading-clustering/
│
├── README.md
├── requirements.txt
├── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_clustering.ipynb
│   ├── 03_backtesting.ipynb
│   └── 04_results.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── clustering.py
│   ├── pairs.py
│   ├── spread.py
│   ├── backtest.py
│   ├── metrics.py
│   └── plots.py
│
├── results/
│   ├── figures/
│   └── tables/
│
└── report/
    └── final_report.md
```

---

## Suggested Implementation Order for Codex

### Phase 1: Data Pipeline

Ask Codex to:
1. Create the repo structure.
2. Write `data_loader.py`.
3. Download adjusted close prices using `yfinance`.
4. Compute log returns.
5. Save processed prices and returns.

### Phase 2: Feature Engineering

Ask Codex to:
1. Write `features.py`.
2. Compute return-based features for each stock.
3. Standardize the feature matrix.
4. Save the feature matrix to CSV.

### Phase 3: Clustering

Ask Codex to:
1. Implement K-Means clustering.
2. Implement hierarchical clustering.
3. Save cluster assignments.
4. Make visualizations such as PCA scatter plots and dendrograms.

### Phase 4: Pair Generation

Ask Codex to:
1. Generate pairs within clusters.
2. Rank or filter pairs using correlation or cointegration.
3. Save selected candidate pairs.

### Phase 5: Spread Construction

Ask Codex to:
1. Estimate hedge ratios using OLS.
2. Compute spreads.
3. Compute z-scores.
4. Test for cointegration and mean reversion.

### Phase 6: Backtesting

Ask Codex to:
1. Implement the z-score trading strategy.
2. Backtest each pair out of sample.
3. Include transaction costs.
4. Compute returns and trade-level statistics.

### Phase 7: Benchmark Comparison

Ask Codex to:
1. Implement manual industry-pair benchmark.
2. Implement correlation-based pair benchmark.
3. Implement cointegration-based pair benchmark.
4. Compare all methods in a single results table.

### Phase 8: Results and Report

Ask Codex to:
1. Generate summary tables.
2. Create plots of cumulative returns.
3. Create plots of spreads and z-scores.
4. Draft a final report outline.

---

## Example Main Script Flow

```python
def main():
    # 1. Load/download data
    prices = download_prices(tickers, start_date, end_date)
    returns = compute_log_returns(prices)

    # 2. Split train/test
    train_prices, test_prices = split_prices(prices, split_date)
    train_returns, test_returns = split_returns(returns, split_date)

    # 3. Build features using training data only
    features = compute_return_features(train_returns)
    features_scaled = standardize_features(features)

    # 4. Cluster stocks
    kmeans_clusters = run_kmeans(features_scaled, n_clusters=10)
    hierarchical_clusters = run_hierarchical(features_scaled, n_clusters=10)

    # 5. Generate candidate pairs
    kmeans_pairs = generate_pairs_from_clusters(kmeans_clusters)
    hierarchical_pairs = generate_pairs_from_clusters(hierarchical_clusters)

    # 6. Estimate spreads using training data
    # 7. Backtest using test data
    # 8. Compare against benchmarks
    # 9. Save results and plots
```

---

## Important Modeling Notes

### Avoid Look-Ahead Bias

Do not use the test period to:
- choose pairs,
- estimate hedge ratios,
- select clusters,
- choose z-score thresholds,
- choose hyperparameters.

Use the training or validation period for those decisions.

### Use Adjusted Prices

Use adjusted close prices so that dividends and splits are accounted for.

### Standardize Features

K-Means and hierarchical clustering depend on distances, so standardization is important.

### Be Careful With Survivorship Bias

If using current S&P 500 constituents, acknowledge survivorship bias as a limitation.

### Be Careful With Transaction Costs

Pairs trading can look profitable before costs and weak after costs. Include simple transaction costs or at least discuss them.

---

## Possible Final Results Table

| Method | Number of Pairs | Cumulative Return | Sharpe | Max Drawdown | Win Rate | Avg Holding Period |
|--------|-----------------|-------------------|--------|--------------|----------|--------------------|
| Manual Industry Pairs | | | | | | |
| Correlation-Based | | | | | | |
| Cointegration-Based | | | | | | |
| K-Means Clustering | | | | | | |
| Hierarchical Clustering | | | | | | |

---

## Possible Research Findings

Possible positive finding:

> Clustering-based pair selection produced higher Sharpe ratios than manual industry pairs, suggesting that data-driven similarity can uncover non-obvious relationships between stocks.

Possible negative finding:

> Cointegration-based selection outperformed clustering, suggesting that similarity in stock characteristics does not necessarily imply a tradable mean-reverting spread.

Possible mixed finding:

> Clustering generated intuitive groups and some profitable pairs, but performance was sensitive to the number of clusters, transaction costs, and the training/testing split.

All of these are acceptable project outcomes.

---

## Dependencies

Suggested Python packages:

```text
pandas
numpy
scikit-learn
statsmodels
matplotlib
scipy
yfinance
seaborn
```

Optional:
```text
plotly
cvxpy
pandas-datareader
```

---

## First Prompt to Give Codex

Use this prompt to start:

```text
I am building a Python project for clustering-based pairs trading. Please create the repository structure and implement the initial data pipeline. The project should download adjusted close prices for a list of liquid U.S. stocks using yfinance, compute log returns, split the data into training and testing periods by date, and save processed prices and returns to CSV files. Please write clean modular code with files under src/, include a requirements.txt, and create a README with instructions for running the project.
```

---

## Second Prompt to Give Codex

After the data pipeline works, use:

```text
Now implement the feature engineering and clustering modules. Compute return-based features for each stock using only the training period, including mean return, volatility, beta to SPY, momentum, max drawdown, skewness, and kurtosis. Standardize the features and implement K-Means and hierarchical clustering. Save cluster assignments and create simple visualizations of the clusters.
```

---

## Third Prompt to Give Codex

After clustering works, use:

```text
Now implement pair generation, spread estimation, and backtesting. Generate candidate pairs from within each cluster, estimate hedge ratios using OLS on the training period, compute spreads and z-scores, and backtest a z-score pairs trading strategy on the test period. Include transaction costs and calculate cumulative return, Sharpe ratio, maximum drawdown, win rate, number of trades, and average holding period.
```

---

## Fourth Prompt to Give Codex

After the backtest works, use:

```text
Now implement benchmark comparisons. Add manual industry pairs, correlation-selected pairs, and cointegration-selected pairs. Run the same backtesting framework on each method and produce a results table comparing cumulative return, Sharpe ratio, max drawdown, win rate, and average holding period across all methods.
```
