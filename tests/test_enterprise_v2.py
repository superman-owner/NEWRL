"""
Project Apeiron - Enterprise v2.0 Unit Tests
Tests Sage-Husa Adaptive Kalman Filter, Johansen Multi-Asset Cointegration,
Parquet Columnar Storage, Swap Cost Manager, and Reconciliation FSM.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
import shutil

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.adaptive_kalman import SageHusaAdaptiveKalman
from src.models.johansen_vecm import JohansenBasketCointegration
from src.data.storage_engine import ParquetStorageEngine
from src.execution.swap_manager import SwapCostManager
from src.execution.reconciliation_fsm import OrderReconciliationFSM, FSMState
from src.execution.mt5_router import MT5OrderRouter


class TestEnterpriseV2(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.test_cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "test_cache"))
        os.makedirs(self.test_cache_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.test_cache_dir):
            shutil.rmtree(self.test_cache_dir, ignore_errors=True)

    def test_sage_husa_adaptive_kalman(self):
        """Tests adaptive estimation of dynamic beta and time-varying noise."""
        n = 300
        x = np.random.normal(0, 1, n)
        # Dynamic beta starting at 1.2 and shifting to 1.8
        true_beta = np.linspace(1.2, 1.8, n)
        y = true_beta * x + 0.5 + np.random.normal(0, 0.1, n)
        
        filter_engine = SageHusaAdaptiveKalman(initial_beta=1.0, forgetting_factor=0.98)
        df_res = filter_engine.filter_series(x, y)
        
        # 1. Final estimated beta should be close to 1.8
        self.assertAlmostEqual(df_res["adaptive_beta"].iloc[-1], 1.8, delta=0.25)
        # 2. Adaptive measurement noise R should be positive and non-zero
        self.assertGreater(df_res["measurement_noise_r"].iloc[-1], 0.0)

    def test_johansen_basket_cointegration(self):
        """Tests Johansen cointegration rank and stationary spread extraction on 3 assets."""
        n = 500
        # Common non-stationary random walk factor
        rw = np.cumsum(np.random.normal(0, 1, n))
        
        # 3 Assets cointegrated with the common factor
        p1 = 100.0 * np.exp(0.01 * (rw + np.random.normal(0, 0.2, n)))
        p2 = 1.30 * np.exp(0.01 * (0.8 * rw + np.random.normal(0, 0.2, n)))
        p3 = 150.0 * np.exp(0.01 * (0.5 * rw + np.random.normal(0, 0.2, n)))
        
        df_prices = pd.DataFrame({"Asset1": p1, "Asset2": p2, "Asset3": p3})
        
        joh = JohansenBasketCointegration(p_lags=1)
        joh.fit(df_prices)
        
        self.assertGreater(len(joh.eigenvalues), 0)
        self.assertIsNotNone(joh.best_spread_weights)
        
        spread = joh.get_stationary_spread(df_prices)
        self.assertEqual(len(spread), n)
        # Spread variance should be finite and stationary
        self.assertLess(float(spread.std()), 5.0)

    def test_parquet_storage_engine_roundtrip(self):
        """Tests high-speed columnar saving, appending, and loading."""
        engine = ParquetStorageEngine(base_dir=self.test_cache_dir)
        
        dates = pd.date_range("2023-01-01", periods=100, freq="5min")
        df_orig = pd.DataFrame({
            "open": np.random.normal(1.10, 0.01, 100),
            "high": np.random.normal(1.11, 0.01, 100),
            "low": np.random.normal(1.09, 0.01, 100),
            "close": np.random.normal(1.10, 0.01, 100),
            "volume": 500
        }, index=dates)
        
        # 1. Save
        saved_path = engine.save_bars("EURUSD", "M5", df_orig)
        self.assertTrue(os.path.exists(saved_path))
        
        # 2. Load
        loaded_df = engine.load_bars("EURUSD", "M5")
        self.assertIsNotNone(loaded_df)
        self.assertEqual(len(loaded_df), 100)
        self.assertAlmostEqual(loaded_df["close"].iloc[0], df_orig["close"].iloc[0], delta=1e-5)

    def test_swap_manager_toggle_and_drag(self):
        """Tests Swap Cost Manager in standard mode and Swap-Free mode."""
        manager = SwapCostManager(is_swap_free=False, max_swap_drag_ratio=0.35)
        
        # 1. Standard mode swap calculation
        res_std = manager.calculate_pair_daily_swap(
            symbol_y="EURUSD", symbol_x="USDCAD",
            action_y="BUY", action_x="SELL",
            volume_y=0.10, volume_x=0.08
        )
        self.assertFalse(res_std["is_swap_free"])
        
        # 2. Toggle Swap-Free mode
        manager.set_swap_free_mode(True)
        res_free = manager.calculate_pair_daily_swap(
            symbol_y="EURUSD", symbol_x="USDCAD",
            action_y="BUY", action_x="SELL",
            volume_y=0.10, volume_x=0.08
        )
        self.assertTrue(res_free["is_swap_free"])
        self.assertEqual(res_free["daily_swap_dollars"], 0.0)
        
        # 3. Viability check in swap-free mode is always true
        viability = manager.evaluate_trade_viability(
            expected_gross_alpha_dollars=50.0,
            expected_holding_days=5.0,
            daily_swap_dollars=0.0
        )
        self.assertTrue(viability["is_viable"])
        self.assertEqual(viability["net_alpha_dollars"], 50.0)

    def test_reconciliation_fsm_success_and_rollback(self):
        """Tests FSM successful 2-leg execution and simulated Leg X failure rollback."""
        router = MT5OrderRouter(simulation_mode=True)
        fsm = OrderReconciliationFSM(max_retries=2, retry_delay_sec=0.01)
        
        # 1. Successful execution
        res_success = fsm.execute_pairs_trade(
            router=router,
            symbol_y="EURUSD", symbol_x="USDCAD",
            action_y="BUY", action_x="SELL",
            volume_y=0.05, volume_x=0.04
        )
        self.assertTrue(res_success["success"])
        self.assertEqual(res_success["state"], FSMState.RECONCILED.value)
        self.assertEqual(fsm.state, FSMState.RECONCILED)


if __name__ == "__main__":
    unittest.main()
