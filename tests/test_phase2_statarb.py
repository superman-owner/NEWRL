"""
Project Apeiron - Phase 2 Unit Tests
Tests Cointegration, Kalman Filter Dynamic Beta, Ornstein-Uhlenbeck Process,
and Regime-Conditioned StatArb Strategy.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.cointegration import augmented_dickey_fuller_test, engle_granger_cointegration_test
from src.models.kalman_filter import KalmanHedgeRatioEstimator
from src.models.ou_process import OrnsteinUhlenbeckEstimator, compute_rolling_ou_features
from src.strategy.statarb_strategy import RegimeConditionedStatArbStrategy
from src.backtest.engine import BacktestEngine
from src.data.data_loader import generate_synthetic_cointegrated_pair


class TestPhase2StatArb(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_adf_and_cointegration(self):
        """Tests ADF stationarity detection on white noise vs random walk."""
        np.random.seed(42)
        # Stationary series
        stationary = np.random.normal(0, 1, 500)
        adf_stat, p_val, crit = augmented_dickey_fuller_test(stationary)
        self.assertLess(adf_stat, crit["5%"])
        self.assertLess(p_val, 0.05)
        
        # Non-stationary random walk
        random_walk = np.cumsum(np.random.normal(0, 1, 500))
        adf_stat_rw, p_val_rw, crit_rw = augmented_dickey_fuller_test(random_walk)
        self.assertGreater(adf_stat_rw, crit_rw["5%"])
        
        # Test Engle-Granger on synthetic cointegrated pair
        df_pair = generate_synthetic_cointegrated_pair(n_days=1000, true_beta=1.5, true_alpha=10.0, seed=42)
        eg_res = engle_granger_cointegration_test(df_pair["y_close"].values, df_pair["x_close"].values)
        self.assertTrue(eg_res["is_cointegrated"])
        self.assertAlmostEqual(eg_res["static_beta"], 1.5, delta=0.15)
        self.assertAlmostEqual(eg_res["static_alpha"], 10.0, delta=2.5)

    def test_kalman_filter_beta_tracking(self):
        """Tests Kalman filter convergence to true dynamic beta."""
        np.random.seed(42)
        n = 800
        x = 100.0 + np.cumsum(np.random.normal(0, 1, n))
        # Beta linearly drifts from 1.0 to 1.8
        true_betas = np.linspace(1.0, 1.8, n)
        noise = np.random.normal(0, 0.5, n)
        y = 5.0 + true_betas * x + noise
        
        kf = KalmanHedgeRatioEstimator(delta_q=1e-4, alpha_q=1e-3, r_noise=1e-2, initial_beta=1.0)
        df_kf = kf.filter_series(x, y)
        
        estimated_beta_final = df_kf["kalman_beta"].iloc[-1]
        # Should be very close to 1.8
        self.assertAlmostEqual(estimated_beta_final, 1.8, delta=0.08)

    def test_ou_process_parameter_estimation(self):
        """Tests OU analytical estimation of theta, half-life, and equilibrium variance."""
        np.random.seed(42)
        true_theta = 0.10
        true_mu = 0.0
        true_sigma = 0.5
        dt = 1.0
        expected_half_life = np.log(2.0) / true_theta  # ~6.93 days
        
        # Generate exact OU series
        n = 3000
        spread = np.zeros(n)
        decay = np.exp(-true_theta * dt)
        innov_std = true_sigma * np.sqrt((1.0 - np.exp(-2.0 * true_theta * dt)) / (2.0 * true_theta))
        for t in range(1, n):
            spread[t] = spread[t-1] * decay + np.random.normal(0, innov_std)
            
        estimator = OrnsteinUhlenbeckEstimator(dt=dt).fit(spread)
        self.assertTrue(estimator.is_valid)
        self.assertAlmostEqual(estimator.theta, true_theta, delta=0.03)
        self.assertAlmostEqual(estimator.half_life, expected_half_life, delta=2.5)
        self.assertAlmostEqual(estimator.mu, true_mu, delta=0.3)

    def test_statarb_strategy_zero_lookahead(self):
        """Tests that strategy strictly applies 1-bar execution lag."""
        np.random.seed(42)
        df_pair = generate_synthetic_cointegrated_pair(n_days=300, seed=42)
        
        # Add Kalman and OU dummy features
        kf = KalmanHedgeRatioEstimator()
        df_kf = kf.filter_series(df_pair["x_close"].values, df_pair["y_close"].values)
        df_pair["kalman_beta"] = df_kf["kalman_beta"].values
        df_pair["kalman_spread"] = df_kf["kalman_spread"].values
        
        df_ou = compute_rolling_ou_features(df_pair["kalman_spread"], window=50)
        for col in df_ou.columns:
            df_pair[col] = df_ou[col].values
            
        strategy = RegimeConditionedStatArbStrategy(entry_z=1.5, exit_z=0.2)
        df_signals = strategy.generate_signals(df_pair)
        
        # Check that position at t equals target_weight at t-1
        self.assertEqual(df_signals["position_y"].iloc[0], 0.0)
        for i in range(1, len(df_signals)):
            self.assertEqual(df_signals["position_y"].iloc[i], df_signals["target_weight_y"].iloc[i-1])
            self.assertEqual(df_signals["position_x"].iloc[i], df_signals["target_weight_x"].iloc[i-1])

    def test_pairs_backtest_engine(self):
        """Tests 2-leg pairs backtesting engine execution and metrics."""
        np.random.seed(42)
        n = 200
        dates = pd.date_range(start="2021-01-01", periods=n, freq="B")
        df = pd.DataFrame({
            "y_close": 100.0 * np.cumprod(1.0 + np.random.normal(0.001, 0.01, n)),
            "x_close": 50.0 * np.cumprod(1.0 + np.random.normal(0.0005, 0.01, n)),
            "position_y": np.random.choice([0.0, 0.5, -0.5], size=n),
            "position_x": np.random.choice([0.0, -0.5, 0.5], size=n)
        }, index=dates)
        
        engine = BacktestEngine(transaction_cost_bps=5.0)
        df_res, metrics = engine.run_pairs(df)
        
        self.assertIn("Strategy Sharpe Ratio", metrics)
        self.assertIn("Strategy Max Drawdown", metrics)
        self.assertIn("Profit Factor", metrics)
        self.assertGreater(len(df_res), 0)


if __name__ == "__main__":
    unittest.main()
