"""
Unit tests for Walk-Forward Out-of-Sample Validation & DSR Engine
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from src.falsification.walk_forward_engine import WalkForwardStressTester


class TestWalkForwardEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n_bars = 400
        dates = [datetime(2026, 1, 1) + timedelta(minutes=15 * i) for i in range(n_bars)]
        
        # Generate synthetic price series with trend and noise
        returns = np.random.normal(0.0002, 0.003, size=n_bars)
        price = 2000.0 * np.exp(np.cumsum(returns))
        
        high = price * (1.0 + np.abs(np.random.normal(0.001, 0.001, size=n_bars)))
        low = price * (1.0 - np.abs(np.random.normal(0.001, 0.001, size=n_bars)))
        open_p = price * (1.0 + np.random.normal(0.0, 0.0005, size=n_bars))
        close_p = price
        volume = np.random.randint(100, 1000, size=n_bars)
        spread = np.random.uniform(0.1, 0.3, size=n_bars)
        
        self.df_y = pd.DataFrame({
            "open": open_p,
            "high": high,
            "low": low,
            "close": close_p,
            "tick_volume": volume,
            "spread": spread
        }, index=dates)

    def test_walk_forward_execution(self):
        tester = WalkForwardStressTester(n_folds=3, embargo_pct=0.01, n_trials=20)
        result = tester.run_walk_forward(
            df_y=self.df_y,
            episodes_per_fold=3,
            lr=0.001,
            cvar_weight=1.0
        )
        
        self.assertIn("n_folds", result)
        self.assertIn("mean_is_sharpe", result)
        self.assertIn("mean_oos_sharpe", result)
        self.assertIn("deflated_sharpe", result)
        self.assertIn("pbo_pct", result)
        self.assertIn("verdict", result)
        self.assertIn("fold_details", result)
        
        self.assertGreaterEqual(result["deflated_sharpe"], 0.0)
        self.assertLessEqual(result["deflated_sharpe"], 1.0)
        self.assertGreaterEqual(len(result["fold_details"]), 1)


if __name__ == "__main__":
    unittest.main()
