"""
Unit tests for Dynamic Risk Manager (Volatility Targeting, Kelly Sizing, ATR Envelopes)
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.risk.dynamic_risk_manager import DynamicRiskManager


class TestDynamicRiskManager(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n_bars = 100
        dates = [datetime(2026, 1, 1) + timedelta(minutes=15 * i) for i in range(n_bars)]
        
        price = 2650.0 + np.cumsum(np.random.normal(0.1, 1.5, size=n_bars))
        high = price + np.abs(np.random.normal(1.0, 0.5, size=n_bars))
        low = price - np.abs(np.random.normal(1.0, 0.5, size=n_bars))
        open_p = price + np.random.normal(0.0, 0.5, size=n_bars)
        close_p = price
        
        self.df_ohlcv = pd.DataFrame({
            "open": open_p,
            "high": high,
            "low": low,
            "close": close_p,
            "tick_volume": np.random.randint(100, 500, size=n_bars),
            "spread": np.ones(n_bars) * 0.2
        }, index=dates)
        
        self.risk_mgr = DynamicRiskManager(
            target_annualized_vol=0.15,
            max_leverage=3.0,
            kelly_lambda=0.50,
            atr_period=14,
            default_account_leverage=100.0
        )

    def test_atr_and_vol_computation(self):
        atr = self.risk_mgr.compute_atr(self.df_ohlcv, period=14)
        vol = self.risk_mgr.compute_garman_klass_vol(self.df_ohlcv, window=20)
        
        self.assertGreater(atr, 0.0)
        self.assertGreater(vol, 0.0)

    def test_buy_order_parameters(self):
        order = self.risk_mgr.calculate_position_and_bounds(
            action_weight=0.80,
            account_balance=10000.0,
            current_price=2650.0,
            df_ohlcv=self.df_ohlcv,
            symbol="XAUUSD",
            contract_size=100.0,
            regime="TRENDING"
        )
        
        self.assertEqual(order["direction"], "BUY")
        self.assertGreater(order["recommended_lot"], 0.0)
        self.assertLess(order["sl_price"], 2650.0)
        self.assertGreater(order["tp_price"], 2650.0)
        self.assertEqual(order["risk_reward_ratio"], 2.0)

    def test_sell_order_parameters(self):
        order = self.risk_mgr.calculate_position_and_bounds(
            action_weight=-0.75,
            account_balance=10000.0,
            current_price=2650.0,
            df_ohlcv=self.df_ohlcv,
            symbol="XAUUSD",
            contract_size=100.0,
            regime="CHOP"
        )
        
        self.assertEqual(order["direction"], "SELL")
        self.assertGreater(order["recommended_lot"], 0.0)
        self.assertGreater(order["sl_price"], 2650.0)
        self.assertLess(order["tp_price"], 2650.0)
        self.assertEqual(order["risk_reward_ratio"], 1.25)

    def test_flat_action(self):
        order = self.risk_mgr.calculate_position_and_bounds(
            action_weight=0.01,
            account_balance=10000.0,
            current_price=2650.0,
            df_ohlcv=self.df_ohlcv,
            symbol="XAUUSD"
        )
        
        self.assertEqual(order["direction"], "FLAT")
        self.assertEqual(order["recommended_lot"], 0.0)


if __name__ == "__main__":
    unittest.main()
