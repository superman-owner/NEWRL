"""
Project Apeiron - Phase 3 Unit Tests
Tests Fractional Kelly Criterion, Extreme Value Theory (EVT) CVaR,
and Hierarchical Risk Parity (HRP) Portfolio Optimization.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.risk.kelly import ContinuousKellySizer, DiscreteKellySizer, RegimeAdjustedKelly
from src.risk.tail_risk import ExtremeValueTheoryCVaR
from src.risk.hrp import HierarchicalRiskParity


class TestPhase3RiskEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_continuous_kelly_formula(self):
        """Tests continuous-time Kelly sizing with safety caps."""
        sizer = ContinuousKellySizer(default_lambda=0.5, max_leverage=2.0, risk_free_rate=0.02)
        
        # Scenario: Expected Return = 18%, Volatility = 20% (Variance = 0.04)
        # Excess return = 0.16 -> Raw Kelly = 0.16 / 0.04 = 4.0
        # Half-Kelly (lambda=0.5) -> 2.0
        f_star = sizer.compute_fraction(expected_return=0.18, volatility=0.20)
        self.assertAlmostEqual(f_star, 2.0, delta=1e-4)
        
        # Test negative return -> should not be positive
        f_neg = sizer.compute_fraction(expected_return=-0.05, volatility=0.20)
        self.assertLess(f_neg, 0.0)

    def test_discrete_kelly_formula(self):
        """Tests discrete win-rate bet sizing."""
        sizer = DiscreteKellySizer(default_lambda=0.5, max_bet_fraction=0.25)
        
        # Scenario: Win rate = 60%, Payoff ratio = 1.5 (Average win $150, Average loss $100)
        # Edge = 0.60 - (0.40 / 1.5) = 0.60 - 0.2667 = 0.3333
        # Half-Kelly = 0.5 * 0.3333 = 0.1667
        bet_size = sizer.compute_fraction(win_rate=0.60, win_loss_ratio=1.5)
        self.assertAlmostEqual(bet_size, 0.1667, delta=0.005)
        
        # Negative edge -> 0.0 bet
        bet_no_edge = sizer.compute_fraction(win_rate=0.30, win_loss_ratio=1.0)
        self.assertEqual(bet_no_edge, 0.0)

    def test_regime_adjusted_kelly(self):
        """Tests dynamic scaling of Kelly lambda across HMM regimes."""
        regime_sizer = RegimeAdjustedKelly(base_lambda=0.5)
        
        # Bull regime (State 0): [1.0, 0.0, 0.0] -> Full lambda 0.5
        lam_bull = regime_sizer.compute_regime_lambda(np.array([1.0, 0.0, 0.0]))
        self.assertAlmostEqual(lam_bull, 0.50, delta=0.01)
        
        # Bear regime (State 1): [0.0, 1.0, 0.0] -> Defensive lambda 0.10
        lam_bear = regime_sizer.compute_regime_lambda(np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(lam_bear, 0.10, delta=0.01)
        
        # Chop regime (State 2): [0.0, 0.0, 1.0] -> Moderate lambda 0.35
        lam_chop = regime_sizer.compute_regime_lambda(np.array([0.0, 0.0, 1.0]))
        self.assertAlmostEqual(lam_chop, 0.35, delta=0.01)

    def test_evt_gpd_tail_risk(self):
        """Tests EVT Peaks-Over-Threshold fitting and Expected Shortfall calculation."""
        # Generate Student's t heavy-tailed returns (df=3)
        returns = np.random.standard_t(df=3, size=1500) * 0.01
        
        evt = ExtremeValueTheoryCVaR(confidence_level=0.99, threshold_quantile=0.90)
        evt.fit(returns)
        
        self.assertTrue(evt.is_valid)
        self.assertGreater(evt.var, 0.0)
        # CVaR (Expected Shortfall) must always be >= VaR
        self.assertGreaterEqual(evt.cvar, evt.var)
        self.assertGreater(evt.beta, 0.0)
        
        # Check circuit breaker interface
        cb = evt.check_circuit_breaker()
        self.assertIn("is_tail_stressed", cb)
        self.assertIn("risk_multiplier", cb)
        self.assertIn(cb["risk_multiplier"], [1.0, 0.5, 0.0])

    def test_hierarchical_risk_parity_allocation(self):
        """Tests HRP portfolio optimization across multi-asset matrix."""
        n = 500
        dates = pd.date_range(start="2022-01-01", periods=n, freq="B")
        
        # 4 Assets with varying volatility: Low Vol (A), Mid Vol (B), High Vol (C, D)
        ret_a = np.random.normal(0.0004, 0.005, n)  # Annualized vol ~ 8%
        ret_b = np.random.normal(0.0006, 0.010, n)  # Annualized vol ~ 16%
        ret_c = np.random.normal(0.0008, 0.020, n)  # Annualized vol ~ 32%
        ret_d = 0.8 * ret_c + np.random.normal(0.0, 0.010, n) # Correlated with C
        
        df_rets = pd.DataFrame({
            "Asset_A_LowVol": ret_a,
            "Asset_B_MidVol": ret_b,
            "Asset_C_HighVol": ret_c,
            "Asset_D_HighVol": ret_d
        }, index=dates)
        
        hrp = HierarchicalRiskParity(linkage_method="single")
        weights = hrp.allocate(df_rets)
        
        # 1. Weights must sum to 1.0 (100%)
        self.assertAlmostEqual(weights.sum(), 1.0, delta=1e-5)
        # 2. All weights must be non-negative
        self.assertTrue((weights >= 0.0).all())
        # 3. Lowest volatility asset (A) should receive the largest allocation
        self.assertEqual(weights.idxmax(), "Asset_A_LowVol")
        self.assertGreater(weights["Asset_A_LowVol"], weights["Asset_C_HighVol"])


if __name__ == "__main__":
    unittest.main()
