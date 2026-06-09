"""Performance metrics for strategy equity curves and trades."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty or returns.std() == 0:
        return np.nan
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std())


def max_drawdown(returns: pd.Series) -> float:
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min()) if not drawdown.empty else np.nan


def cumulative_return(returns: pd.Series) -> float:
    returns = returns.fillna(0.0)
    if returns.empty:
        return np.nan
    return float((1.0 + returns).prod() - 1.0)


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.fillna(0.0)
    if returns.empty:
        return np.nan
    years = len(returns) / periods_per_year
    if years <= 0:
        return np.nan
    total = (1.0 + returns).prod()
    return float(total ** (1.0 / years) - 1.0)


def summarize_returns(returns: pd.Series, trades: pd.DataFrame | None = None) -> dict[str, float]:
    """Compute strategy metrics from daily returns and optional trade records."""
    summary = {
        "cumulative_return": cumulative_return(returns),
        "annualized_return": annualized_return(returns),
        "sharpe": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(returns),
    }
    if trades is None or trades.empty:
        summary.update({"win_rate": np.nan, "num_trades": 0, "avg_holding_period": np.nan, "avg_trade_return": np.nan})
    else:
        summary.update(
            {
                "win_rate": float((trades["return"] > 0).mean()),
                "num_trades": int(len(trades)),
                "avg_holding_period": float(trades["holding_period"].mean()),
                "avg_trade_return": float(trades["return"].mean()),
            }
        )
    return summary

