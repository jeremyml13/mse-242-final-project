"""Tests for pairs-trading return accounting."""

from __future__ import annotations

import unittest

import pandas as pd

from src.backtest import _compute_pair_returns


class PairReturnAccountingTests(unittest.TestCase):
    def test_share_hedge_ratio_uses_dollar_price_changes(self) -> None:
        dates = pd.date_range("2024-01-01", periods=2)
        price1 = pd.Series([100.0, 110.0], index=dates)
        price2 = pd.Series([20.0, 21.0], index=dates)
        position = pd.Series([1.0, 1.0], index=dates)

        returns, turnover = _compute_pair_returns(
            price1,
            price2,
            position,
            beta=2.0,
            transaction_cost_bps=0.0,
        )

        # One share of stock 1 earns $10 and two short shares of stock 2
        # lose $2. The $8 P&L is divided by $140 of prior gross exposure.
        self.assertAlmostEqual(returns.iloc[1], 8.0 / 140.0)
        self.assertEqual(turnover.tolist(), [1.0, 0.0])

    def test_short_spread_reverses_the_dollar_pnl(self) -> None:
        dates = pd.date_range("2024-01-01", periods=2)
        price1 = pd.Series([100.0, 110.0], index=dates)
        price2 = pd.Series([20.0, 21.0], index=dates)
        position = pd.Series([-1.0, -1.0], index=dates)

        returns, _ = _compute_pair_returns(
            price1,
            price2,
            position,
            beta=2.0,
            transaction_cost_bps=0.0,
        )

        self.assertAlmostEqual(returns.iloc[1], -8.0 / 140.0)

    def test_transaction_costs_are_charged_on_position_changes(self) -> None:
        dates = pd.date_range("2024-01-01", periods=3)
        price1 = pd.Series([100.0, 100.0, 100.0], index=dates)
        price2 = pd.Series([20.0, 20.0, 20.0], index=dates)
        position = pd.Series([0.0, 1.0, 0.0], index=dates)

        returns, turnover = _compute_pair_returns(
            price1,
            price2,
            position,
            beta=2.0,
            transaction_cost_bps=5.0,
        )

        self.assertEqual(turnover.tolist(), [0.0, 1.0, 1.0])
        self.assertAlmostEqual(returns.iloc[1], -0.0005)
        self.assertAlmostEqual(returns.iloc[2], -0.0005)


if __name__ == "__main__":
    unittest.main()
