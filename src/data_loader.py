"""Data download, cleaning, and splitting utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


def download_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    output_path: str | Path | None = None,
    min_non_null_fraction: float = 0.9,
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.

    Auto-adjusted close prices are used so dividends and splits are reflected in
    the price series. Securities with too much missing data are removed.
    """
    tickers = sorted(set(tickers))
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if data.empty:
        raise RuntimeError("No price data was downloaded. Check tickers and dates.")

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"].copy()
    else:
        prices = data[["Close"]].copy()
        prices.columns = tickers[:1]

    prices = clean_prices(prices, min_non_null_fraction=min_non_null_fraction)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(output_path)

    return prices


def clean_prices(prices: pd.DataFrame, min_non_null_fraction: float = 0.9) -> pd.DataFrame:
    """Align prices, drop sparse columns, and fill small gaps."""
    prices = prices.sort_index()
    keep = prices.notna().mean() >= min_non_null_fraction
    prices = prices.loc[:, keep]
    prices = prices.ffill().bfill()
    prices = prices.dropna(axis=1, how="any")
    prices = prices.loc[~prices.index.duplicated(keep="first")]
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from adjusted prices."""
    returns = np.log(prices / prices.shift(1))
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def split_by_date(data: pd.DataFrame, split_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a date-indexed DataFrame into train and test samples."""
    split_ts = pd.Timestamp(split_date)
    train = data.loc[data.index < split_ts].copy()
    test = data.loc[data.index >= split_ts].copy()
    if train.empty or test.empty:
        raise ValueError(f"Split date {split_date} produced an empty train or test set.")
    return train, test


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame to CSV, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load prices from a CSV created by this project."""
    return pd.read_csv(path, index_col=0, parse_dates=True)

