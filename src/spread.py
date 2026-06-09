"""Spread estimation and mean-reversion diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


def estimate_spread(price1: pd.Series, price2: pd.Series) -> dict[str, float | pd.Series]:
    """Estimate price1 = alpha + beta * price2 + error by OLS."""
    aligned = pd.concat([price1, price2], axis=1).dropna()
    aligned.columns = ["price1", "price2"]
    x = sm.add_constant(aligned["price2"])
    model = sm.OLS(aligned["price1"], x).fit()
    alpha = float(model.params["const"])
    beta = float(model.params["price2"])
    spread = aligned["price1"] - alpha - beta * aligned["price2"]
    return {"alpha": alpha, "beta": beta, "spread": spread, "r_squared": float(model.rsquared)}


def apply_spread(price1: pd.Series, price2: pd.Series, alpha: float, beta: float) -> pd.Series:
    """Compute spread using parameters estimated on a prior sample."""
    aligned = pd.concat([price1, price2], axis=1).dropna()
    aligned.columns = ["price1", "price2"]
    return aligned["price1"] - alpha - beta * aligned["price2"]


def compute_zscore(spread: pd.Series, lookback_window: int = 20) -> pd.Series:
    """Compute rolling z-score of a spread."""
    rolling_mean = spread.rolling(lookback_window).mean()
    rolling_std = spread.rolling(lookback_window).std()
    return ((spread - rolling_mean) / rolling_std).replace([np.inf, -np.inf], np.nan)


def test_cointegration(price1: pd.Series, price2: pd.Series) -> dict[str, float]:
    """Run an Engle-Granger cointegration test."""
    aligned = pd.concat([price1, price2], axis=1).dropna()
    stat, pvalue, _ = coint(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return {"coint_stat": float(stat), "coint_pvalue": float(pvalue)}


def estimate_mean_reversion_speed(spread: pd.Series) -> dict[str, float]:
    """Estimate AR(1)-style mean-reversion speed and half-life."""
    s = spread.dropna()
    if len(s) < 30:
        return {"adf_stat": np.nan, "adf_pvalue": np.nan, "half_life": np.nan}

    adf_stat, adf_pvalue, *_ = adfuller(s)
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    aligned = pd.concat([delta, lagged], axis=1).dropna()
    aligned.columns = ["delta", "lagged"]
    model = sm.OLS(aligned["delta"], sm.add_constant(aligned["lagged"])).fit()
    gamma = float(model.params["lagged"])
    half_life = float(-np.log(2) / gamma) if gamma < 0 else np.nan
    return {"adf_stat": float(adf_stat), "adf_pvalue": float(adf_pvalue), "half_life": half_life}

