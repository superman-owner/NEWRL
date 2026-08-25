"""
Project Apeiron - Unit Tests for Quantitative Auto-Tuner
"""

import unittest
import numpy as np
import pandas as pd
from src.rl.auto_tuner import QuantAutoTuner


class TestQuantAutoTuner(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 500
        dates = pd.date_range("2026-01-01", periods=n, freq="5min")
        close = 2000.0 + np.cumsum(np.random.randn(n) * 2.0)
        high = close + np.random.uniform(0.5, 3.0, n)
        low = close - np.random.uniform(0.5, 3.0, n)
        open_p = close + np.random.uniform(-1.0, 1.0, n)
        self.df = pd.DataFrame({
            "time": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.random.randint(100, 5000, n)
        })

    def test_tune_xauusd_m5(self):
        result = QuantAutoTuner.tune_for_asset(self.df, "XAUUSD", "M5")
        self.assertEqual(result["symbol"], "XAUUSD")
        self.assertEqual(result["timeframe"], "M5")
        self.assertGreaterEqual(result["optimal_bars"], 1000)
        self.assertGreater(result["optimal_lr"], 0.0)
        self.assertGreater(result["optimal_cvar_weight"], 0.0)
        self.assertEqual(result["optimal_hidden_dim"], 64)

    def test_tune_btcusd_m1(self):
        result = QuantAutoTuner.tune_for_asset(self.df, "BTCUSD", "M1")
        self.assertEqual(result["optimal_bars"], 6000)
        self.assertEqual(result["tail_regime"], "FAT_TAILED_EXTREME")
        self.assertEqual(result["optimal_cvar_weight"], 3.0)


if __name__ == "__main__":
    unittest.main()
