import numpy as np
import pandas as pd

from .metrics import summarize_returns
from .spread import apply_spread, compute_zscore, estimate_spread


def _position_from_zscore(
    zscores,
    entry_z,
    exit_z,
    stop_z,
):
    position = pd.Series(0.0, index=zscores.index)
    current = 0.0
    for date, z in zscores.items():
        if pd.isna(z):
            position.loc[date] = current
            continue
        if current == 0.0:
            if z > entry_z:
                current = -1.0
            elif z < -entry_z:
                current = 1.0
        elif abs(z) < exit_z:
            current = 0.0
        elif stop_z is not None and abs(z) > stop_z:
            current = 0.0
        position.loc[date] = current
    return position


def _extract_trades(position, daily_returns):
    records = []
    in_trade = False
    start_date = None
    trade_side = 0.0
    trade_returns = []

    for date in position.index:
        pos = position.loc[date]
        if not in_trade and pos != 0:
            in_trade = True
            start_date = date
            trade_side = pos
            trade_returns = []
        if in_trade:
            trade_returns.append(daily_returns.loc[date])
        if in_trade and pos == 0:
            trade_return = float(np.prod([1.0 + r for r in trade_returns]) - 1.0)
            records.append(
                {
                    "entry_date": start_date,
                    "exit_date": date,
                    "side": trade_side,
                    "holding_period": len(trade_returns),
                    "return": trade_return,
                }
            )
            in_trade = False

    return pd.DataFrame(records)


def _compute_pair_returns(
    price1,
    price2,
    position,
    beta,
    transaction_cost_bps,
):
    previous_position = position.shift(1).fillna(0.0)
    dollar_pnl = previous_position * (price1.diff().fillna(0.0) - beta * price2.diff().fillna(0.0))
    gross_exposure = price1.shift(1) + abs(beta) * price2.shift(1)
    gross_return = (dollar_pnl / gross_exposure).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    turnover = position.diff().abs().fillna(position.abs())
    costs = turnover * (transaction_cost_bps / 10000.0)
    return gross_return - costs, turnover


def backtest_pair(
    train_price1,
    train_price2,
    test_price1,
    test_price2,
    ticker1,
    ticker2,
    entry_z=2.0,
    exit_z=0.5,
    lookback_window=20,
    transaction_cost_bps=5.0,
    stop_z=4.0,
):
    estimated = estimate_spread(train_price1, train_price2)
    alpha = float(estimated["alpha"])
    beta = float(estimated["beta"])
    spread = apply_spread(test_price1, test_price2, alpha, beta)
    zscore = compute_zscore(spread, lookback_window=lookback_window)
    position = _position_from_zscore(zscore, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)

    aligned = pd.concat([test_price1, test_price2, position], axis=1).dropna()
    aligned.columns = ["price1", "price2", "position"]
    net_return, turnover = _compute_pair_returns(
        aligned["price1"],
        aligned["price2"],
        aligned["position"],
        beta,
        transaction_cost_bps,
    )
    trades = _extract_trades(aligned["position"], net_return)

    summary = summarize_returns(net_return, trades)
    summary.update(
        {
            "ticker1": ticker1,
            "ticker2": ticker2,
            "alpha": alpha,
            "beta": beta,
            "train_r_squared": float(estimated["r_squared"]),
            "total_turnover": float(turnover.sum()),
        }
    )
    return {
        "summary": summary,
        "returns": net_return.rename(f"{ticker1}_{ticker2}"),
        "position": aligned["position"].rename(f"{ticker1}_{ticker2}"),
        "spread": spread.rename(f"{ticker1}_{ticker2}"),
        "zscore": zscore.rename(f"{ticker1}_{ticker2}"),
        "trades": trades,
    }


def backtest_many_pairs(
    pairs,
    train_prices,
    test_prices,
    method,
    **kwargs,
):
    summaries = []
    returns = []
    trades = []
    for ticker1, ticker2 in pairs:
        if ticker1 not in train_prices or ticker2 not in train_prices or ticker1 not in test_prices or ticker2 not in test_prices:
            continue
        result = backtest_pair(
            train_prices[ticker1],
            train_prices[ticker2],
            test_prices[ticker1],
            test_prices[ticker2],
            ticker1,
            ticker2,
            **kwargs,
        )
        summaries.append(result["summary"])
        returns.append(result["returns"])
        pair_trades = result["trades"].copy()
        if not pair_trades.empty:
            pair_trades["ticker1"] = ticker1
            pair_trades["ticker2"] = ticker2
            pair_trades["method"] = method
            trades.append(pair_trades)

    if returns:
        pair_return_df = pd.concat(returns, axis=1).fillna(0.0)
        portfolio_returns = pair_return_df.mean(axis=1)
    else:
        pair_return_df = pd.DataFrame()
        portfolio_returns = pd.Series(dtype=float, name=method)

    trades_df = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    method_summary = summarize_returns(portfolio_returns, trades_df)
    method_summary.update({"method": method, "number_of_pairs": len(summaries)})

    return {
        "method_summary": method_summary,
        "pair_summaries": pd.DataFrame(summaries),
        "pair_returns": pair_return_df,
        "portfolio_returns": portfolio_returns.rename(method),
        "trades": trades_df,
    }
