"""Feature engineering for stock clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _momentum_from_returns(series: pd.Series, window: int) -> float:
    trailing = series.dropna().tail(window)
    if trailing.empty:
        return np.nan
    return float(np.exp(trailing.sum()) - 1.0)


def _max_drawdown_from_returns(series: pd.Series) -> float:
    wealth = np.exp(series.dropna().cumsum())
    if wealth.empty:
        return np.nan
    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def _beta_to_market(stock_returns: pd.Series, market_returns: pd.Series | None) -> float:
    if market_returns is None:
        return np.nan
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    if aligned.shape[0] < 30 or aligned.iloc[:, 1].var() == 0:
        return np.nan
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1]
    return float(cov / aligned.iloc[:, 1].var())


def compute_return_features(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Compute return-based stock features using a training return matrix."""
    rows = []
    for ticker in returns.columns:
        series = returns[ticker].dropna()
        if series.empty:
            continue
        rows.append(
            {
                "ticker": ticker,
                "mean_daily_return": series.mean(),
                "annualized_return": series.mean() * periods_per_year,
                "volatility": series.std() * np.sqrt(periods_per_year),
                "beta": _beta_to_market(series, market_returns),
                "momentum_3m": _momentum_from_returns(series, 63),
                "momentum_6m": _momentum_from_returns(series, 126),
                "momentum_12m": _momentum_from_returns(series, 252),
                "max_drawdown": _max_drawdown_from_returns(series),
                "correlation_with_market": series.corr(market_returns) if market_returns is not None else np.nan,
                "avg_abs_return": series.abs().mean(),
                "skewness": series.skew(),
                "kurtosis": series.kurtosis(),
            }
        )

    features = pd.DataFrame(rows).set_index("ticker").sort_index()
    return features.replace([np.inf, -np.inf], np.nan)


def standardize_features(feature_df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Median-impute and standardize features for distance-based clustering."""
    cleaned = feature_df.copy()
    cleaned = cleaned.apply(lambda col: col.fillna(col.median()), axis=0)
    cleaned = cleaned.fillna(0.0)
    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(cleaned),
        index=cleaned.index,
        columns=cleaned.columns,
    )
    return scaled, scaler

