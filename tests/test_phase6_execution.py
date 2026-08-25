"""
Project Apeiron - Phase 6 Unit Tests
Tests Slippage & Spread Guard, Smart Order Slicer, and MT5 Order Router.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.execution.slippage_guard import SlippageAndSpreadGuard
from src.execution.order_slicer import SmartOrderSlicer
from src.execution.mt5_router import MT5OrderRouter


class TestPhase6Execution(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_spread_guard_evaluation(self):
        """Tests spread guard acceptance and rejection thresholds."""
        guard = SlippageAndSpreadGuard(max_spread_points=30.0, default_point_size=0.00001)
        
        # 1. Normal tight spread: Bid 1.10000, Ask 1.10015 -> 1.5 pips = 15 points (PASS)
        res_ok = guard.check_spread("EURUSD", 1.10000, 1.10015)
        self.assertTrue(res_ok["is_safe"])
        self.assertEqual(res_ok["spread_points"], 15.0)
        
        # 2. Wide volatile spread: Bid 1.10000, Ask 1.10045 -> 4.5 pips = 45 points (REJECT)
        res_wide = guard.check_spread("EURUSD", 1.10000, 1.10045)
        self.assertFalse(res_wide["is_safe"])
        self.assertEqual(res_wide["spread_points"], 45.0)
        
        # 3. Invalid quote (market closed / 0.0)
        res_invalid = guard.check_spread("EURUSD", 0.0, 0.0)
        self.assertFalse(res_invalid["is_safe"])

    def test_smart_order_slicer_and_hedging(self):
        """Tests lot normalization, dynamic beta pair hedging, and TWAP slicing."""
        slicer = SmartOrderSlicer(min_lot=0.01, max_lot=10.0, volume_step=0.01, contract_size=100000.0)
        
        # 1. Lot normalization
        self.assertEqual(slicer.normalize_lot(0.043), 0.04)
        self.assertEqual(slicer.normalize_lot(0.048), 0.05)
        self.assertEqual(slicer.normalize_lot(0.005), 0.00) # Below min_lot
        
        # 2. Pairs lot calculation with Dynamic Beta
        # Scenario: $100,000 equity, 0.20 Kelly fraction (target $20,000 notional on Leg Y)
        # Price Y = 1.10, Price X = 1.35, Beta = 0.80
        pair_lots = slicer.calculate_pairs_lots(
            account_equity=100000.0,
            kelly_fraction=0.20,
            price_y=1.10,
            price_x=1.35,
            dynamic_beta=0.80
        )
        self.assertGreater(pair_lots["lots_y"], 0.0)
        self.assertGreater(pair_lots["lots_x"], 0.0)
        # Notional X should be approximately 0.80 * Notional Y
        ratio = pair_lots["notional_x"] / pair_lots["notional_y"]
        self.assertAlmostEqual(ratio, 0.80, delta=0.05)
        
        # 3. TWAP Slicing
        slices = slicer.slice_twap(total_lots=0.15, n_slices=3)
        self.assertEqual(len(slices), 3)
        self.assertAlmostEqual(sum(slices), 0.15, delta=1e-4)

    def test_mt5_router_simulation_flow(self):
        """Tests MT5 Order Router execution in simulation mode."""
        router = MT5OrderRouter(magic_number=10101, simulation_mode=True)
        router.connect()
        
        # 1. Single order
        res_single = router.send_order("EURUSD", "BUY", 0.05)
        self.assertTrue(res_single["success"])
        self.assertEqual(res_single["volume"], 0.05)
        self.assertEqual(res_single["retcode"], 10009)
        
        # 2. Pairs order
        res_pairs = router.send_pairs_order(
            symbol_y="EURUSD",
            symbol_x="USDCAD",
            action_y="BUY",
            action_x="SELL",
            volume_y=0.05,
            volume_x=0.04
        )
        self.assertTrue(res_pairs["success"])
        self.assertIsNotNone(res_pairs["ticket_y"])
        self.assertIsNotNone(res_pairs["ticket_x"])
        
        router.disconnect()

    def test_pair_failure_rolls_back_exact_ticket(self):
        """A failed second leg must close Leg Y by ticket, not open an opposite trade."""
        router = MT5OrderRouter(simulation_mode=True)
        with patch.object(router, "send_order", side_effect=[
            {"success": True, "ticket": 4242},
            {"success": False, "reason": "broker rejected"},
        ]), patch.object(router, "close_position", return_value={"success": True, "ticket": 4242}) as close:
            result = router.send_pairs_order("EURUSD", "USDCAD", "BUY", "SELL", 0.05, 0.04)

        self.assertFalse(result["success"])
        self.assertTrue(result["rollback"]["success"])
        close.assert_called_once_with(4242)


if __name__ == "__main__":
    unittest.main()
