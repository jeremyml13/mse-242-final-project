"""Run the clustering-based pairs trading project end to end."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.backtest import backtest_many_pairs
from src.clustering import assignments_to_frame, choose_k_by_silhouette, run_hierarchical, run_kmeans
from src.config import (
    DEFAULT_TICKERS,
    FIGURES_DIR,
    MANUAL_INDUSTRY_PAIRS,
    MARKET_TICKER,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.data_loader import compute_log_returns, download_prices, save_dataframe, split_by_date
from src.features import compute_return_features, standardize_features
from src.pairs import (
    all_universe_pairs,
    available_manual_pairs,
    generate_pairs_from_clusters,
    rank_pairs_by_cointegration,
    rank_pairs_by_correlation,
    select_top_pairs,
)
from src.plots import plot_cluster_pca, plot_cumulative_returns, plot_dendrogram


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clustering-based pairs trading research pipeline.")
    parser.add_argument("--start", default="2015-01-01", help="Download start date.")
    parser.add_argument("--end", default="2025-01-01", help="Download end date; yfinance treats it as exclusive.")
    parser.add_argument("--split", default="2020-01-01", help="Train/test split date.")
    parser.add_argument("--max-pairs", type=int, default=15, help="Maximum pairs per method.")
    parser.add_argument("--clusters", type=int, default=None, help="Fixed number of clusters. If omitted, use silhouette.")
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=5.0)
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS, help="Stock tickers to include.")
    return parser.parse_args()


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    tickers = sorted(set(args.tickers + [MARKET_TICKER]))
    prices = download_prices(tickers, args.start, args.end, RAW_DATA_DIR / "adjusted_close_prices.csv")
    returns = compute_log_returns(prices)
    save_dataframe(returns, PROCESSED_DATA_DIR / "log_returns.csv")

    train_prices, test_prices = split_by_date(prices, args.split)
    train_returns, test_returns = split_by_date(returns, args.split)
    save_dataframe(train_prices, PROCESSED_DATA_DIR / "train_prices.csv")
    save_dataframe(test_prices, PROCESSED_DATA_DIR / "test_prices.csv")
    save_dataframe(train_returns, PROCESSED_DATA_DIR / "train_returns.csv")
    save_dataframe(test_returns, PROCESSED_DATA_DIR / "test_returns.csv")

    market_returns = train_returns[MARKET_TICKER] if MARKET_TICKER in train_returns else None
    stock_returns = train_returns.drop(columns=[MARKET_TICKER], errors="ignore")
    stock_prices = prices.drop(columns=[MARKET_TICKER], errors="ignore")
    train_stock_prices = train_prices.drop(columns=[MARKET_TICKER], errors="ignore")
    test_stock_prices = test_prices.drop(columns=[MARKET_TICKER], errors="ignore")

    features = compute_return_features(stock_returns, market_returns=market_returns)
    scaled_features, _ = standardize_features(features)
    save_dataframe(features, PROCESSED_DATA_DIR / "features.csv")
    save_dataframe(scaled_features, PROCESSED_DATA_DIR / "features_scaled.csv")

    if args.clusters is None:
        n_clusters, silhouette_scores = choose_k_by_silhouette(scaled_features, [5, 8, 10, 12, 15, 20])
        save_table(silhouette_scores, TABLES_DIR / "silhouette_scores.csv")
    else:
        n_clusters = args.clusters

    kmeans_clusters = run_kmeans(scaled_features, n_clusters=n_clusters)
    hierarchical_clusters = run_hierarchical(scaled_features, n_clusters=n_clusters)
    cluster_assignments = pd.concat(
        [
            assignments_to_frame(kmeans_clusters, "K-Means Clustering"),
            assignments_to_frame(hierarchical_clusters, "Hierarchical Clustering"),
        ],
        ignore_index=True,
    )
    save_table(cluster_assignments, TABLES_DIR / "cluster_assignments.csv")

    plot_cluster_pca(scaled_features, kmeans_clusters, FIGURES_DIR / "kmeans_pca_clusters.png", "K-Means Clusters")
    plot_cluster_pca(
        scaled_features,
        hierarchical_clusters,
        FIGURES_DIR / "hierarchical_pca_clusters.png",
        "Hierarchical Clusters",
    )
    plot_dendrogram(scaled_features, FIGURES_DIR / "hierarchical_dendrogram.png")

    universe_pairs = all_universe_pairs(train_stock_prices.columns.tolist())
    manual_pairs = available_manual_pairs(MANUAL_INDUSTRY_PAIRS, train_stock_prices)
    correlation_pairs = select_top_pairs(rank_pairs_by_correlation(universe_pairs, stock_returns), args.max_pairs)
    cointegration_pairs = select_top_pairs(rank_pairs_by_cointegration(universe_pairs, train_stock_prices), args.max_pairs)

    kmeans_candidates = generate_pairs_from_clusters(kmeans_clusters)
    hierarchical_candidates = generate_pairs_from_clusters(hierarchical_clusters)
    kmeans_pairs = select_top_pairs(rank_pairs_by_correlation(kmeans_candidates, stock_returns), args.max_pairs)
    hierarchical_pairs = select_top_pairs(rank_pairs_by_correlation(hierarchical_candidates, stock_returns), args.max_pairs)

    selected_pairs = pd.concat(
        [
            pd.DataFrame(manual_pairs, columns=["ticker1", "ticker2"]).assign(method="Manual Industry Pairs"),
            pd.DataFrame(correlation_pairs, columns=["ticker1", "ticker2"]).assign(method="Correlation-Based"),
            pd.DataFrame(cointegration_pairs, columns=["ticker1", "ticker2"]).assign(method="Cointegration-Based"),
            pd.DataFrame(kmeans_pairs, columns=["ticker1", "ticker2"]).assign(method="K-Means Clustering"),
            pd.DataFrame(hierarchical_pairs, columns=["ticker1", "ticker2"]).assign(method="Hierarchical Clustering"),
        ],
        ignore_index=True,
    )
    save_table(selected_pairs, TABLES_DIR / "selected_pairs.csv")

    backtest_kwargs = {
        "entry_z": args.entry_z,
        "exit_z": args.exit_z,
        "lookback_window": args.lookback,
        "transaction_cost_bps": args.cost_bps,
    }
    methods = {
        "Manual Industry Pairs": manual_pairs,
        "Correlation-Based": correlation_pairs,
        "Cointegration-Based": cointegration_pairs,
        "K-Means Clustering": kmeans_pairs,
        "Hierarchical Clustering": hierarchical_pairs,
    }
    method_summaries = []
    method_returns = []
    pair_summaries = []
    all_trades = []
    for method, method_pairs in methods.items():
        result = backtest_many_pairs(method_pairs, train_stock_prices, test_stock_prices, method, **backtest_kwargs)
        method_summaries.append(result["method_summary"])
        method_returns.append(result["portfolio_returns"])
        if not result["pair_summaries"].empty:
            pair_summaries.append(result["pair_summaries"].assign(method=method))
        if not result["trades"].empty:
            all_trades.append(result["trades"])

    results_table = pd.DataFrame(method_summaries)
    ordered_cols = [
        "method",
        "number_of_pairs",
        "cumulative_return",
        "annualized_return",
        "sharpe",
        "max_drawdown",
        "win_rate",
        "num_trades",
        "avg_holding_period",
        "avg_trade_return",
    ]
    results_table = results_table[[col for col in ordered_cols if col in results_table.columns]]
    save_table(results_table, TABLES_DIR / "method_comparison.csv")

    if pair_summaries:
        save_table(pd.concat(pair_summaries, ignore_index=True), TABLES_DIR / "pair_backtest_summaries.csv")
    if all_trades:
        save_table(pd.concat(all_trades, ignore_index=True), TABLES_DIR / "trades.csv")
    if method_returns:
        returns_df = pd.concat(method_returns, axis=1)
        save_dataframe(returns_df, PROCESSED_DATA_DIR / "method_daily_returns.csv")
        plot_cumulative_returns(returns_df, FIGURES_DIR / "cumulative_returns.png")

    print("Pipeline complete.")
    print(f"Selected {n_clusters} clusters.")
    print(f"Results written to {TABLES_DIR / 'method_comparison.csv'}")
    print(results_table.to_string(index=False))


if __name__ == "__main__":
    main()
