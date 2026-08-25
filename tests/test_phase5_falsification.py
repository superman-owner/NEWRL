"""
Project Apeiron - Phase 5 Unit Tests
Tests Fractional Differentiation (FracDiff), Combinatorial Purged CV (CPCV),
and Deflated Sharpe Ratio (DSR) Anti-Overfitting Suite.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.falsification.fracdiff import FractionalDifferentiator
from src.falsification.cpcv import CombinatorialPurgedCV
from src.falsification.deflated_sharpe import DeflatedSharpeRatio


class TestPhase5Falsification(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_fracdiff_weights_and_stationarity(self):
        """Tests binomial weights decay and minimal d* stationarity on random walk."""
        n = 500
        # Generate non-stationary Random Walk price series
        prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.0002, 0.01, n)))
        series = pd.Series(prices, index=pd.date_range("2023-01-01", periods=n, freq="B"))
        
        fd = FractionalDifferentiator(threshold=1e-4)
        
        # 1. Weights properties
        w = fd.get_weights(d=0.4, size=100)
        self.assertAlmostEqual(w[-1], 1.0, delta=1e-4) # w[0] in time is last in reversed array
        self.assertLess(abs(w[0]), 0.1) # Oldest weight decays to near zero
        
        # 2. Optimal d* search
        res = fd.find_min_d(series, d_range=(0.0, 1.0), step=0.1, p_threshold=0.05)
        self.assertLessEqual(res["optimal_d"], 1.0)
        self.assertGreater(res["memory_correlation"], 0.60) # Retains strong price memory

    def test_cpcv_purging_and_zero_leakage(self):
        """Tests CPCV partition generation and verifies strict zero-leakage between train and test."""
        n_samples = 600
        data = np.arange(n_samples)
        
        cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, embargo_pct=0.02)
        
        splits = list(cpcv.split(data, holding_period=3))
        # Binomial(6, 2) = 15 combinations
        self.assertEqual(len(splits), 15)
        
        for train_idx, test_idx, combo_id in splits:
            # 1. Train and test sets must have ZERO intersection
            overlap = np.intersect1d(train_idx, test_idx)
            self.assertEqual(len(overlap), 0)
            
            # 2. Test set size must be exactly 2/6 = 1/3 of total
            self.assertEqual(len(test_idx), 200)
            
            # 3. Train set size must be reduced due to purging and embargoing
            self.assertLess(len(train_idx), 400)

    def test_cpcv_pbo_calculation(self):
        """Tests Probability of Backtest Overfitting metric."""
        cpcv = CombinatorialPurgedCV()
        
        # Overfit scenario: Best IS model collapses OOS
        is_perfs = [2.5, 1.8, 1.5, 1.2]
        oos_perfs = [0.1, 1.4, 1.3, 1.1] # Best IS model (2.5) got worst OOS (0.1)
        
        res = cpcv.compute_pbo(is_perfs, oos_perfs)
        self.assertTrue(res["is_overfit"])
        self.assertLess(res["selected_model_oos_rank"], 0.50)

    def test_deflated_sharpe_multiple_testing_penalty(self):
        """Tests DSR penalty strictly increases as number of trials K grows."""
        dsr_engine = DeflatedSharpeRatio()
        
        # Generate positive alpha returns
        n_obs = 1000
        returns = np.random.normal(0.001, 0.01, n_obs)  # Daily Sharpe ~ 1.58
        
        # 1. Single trial (K=1)
        res_1 = dsr_engine.compute_dsr(returns, n_trials=1)
        
        # 2. 100 trials (K=100)
        res_100 = dsr_engine.compute_dsr(returns, n_trials=100)
        
        # 3. 1,000 trials (K=1000)
        res_1000 = dsr_engine.compute_dsr(returns, n_trials=1000)
        
        # Expected max Sharpe under null must grow strictly
        self.assertLess(res_1["expected_max_sharpe_null"], res_100["expected_max_sharpe_null"])
        self.assertLess(res_100["expected_max_sharpe_null"], res_1000["expected_max_sharpe_null"])
        
        # DSR must penalize and decrease strictly as K grows
        self.assertGreaterEqual(res_1["dsr"], res_100["dsr"])
        self.assertGreaterEqual(res_100["dsr"], res_1000["dsr"])


if __name__ == "__main__":
    unittest.main()
