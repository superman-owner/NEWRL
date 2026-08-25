"""
Project Apeiron - AI Quant Asset Recommender Unit Tests
Tests target asset pairing recommendations and market-wide opportunity rankings.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.strategy.asset_recommender import AssetRecommenderEngine


class TestAssetRecommender(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 300
        dates = pd.date_range("2023-01-01", periods=n, freq="5min")
        
        # Target asset: XAUUSD (Gold)
        gold = 2000.0 * np.cumprod(1.0 + np.random.normal(0.0001, 0.005, n))
        
        # Strongly cointegrated with Gold: Silver / AUDUSD
        aud = 0.70 * np.cumprod(1.0 + np.random.normal(0.0001, 0.004, n))
        silver = 0.012 * gold + np.random.normal(0, 0.5, n)
        cad = 1.35 * np.cumprod(1.0 + np.random.normal(0.0001, 0.003, n))
        eur = 1.10 * np.cumprod(1.0 + np.random.normal(0.0001, 0.003, n))
        
        self.price_matrix = pd.DataFrame({
            "XAUUSD": gold,
            "SILVER": silver,
            "AUDUSD": aud,
            "USDCAD": cad,
            "EURUSD": eur
        }, index=dates)

    def test_recommend_for_target_asset(self):
        """Tests that recommender returns top pairing matches for XAUUSD."""
        recommender = AssetRecommenderEngine()
        res = recommender.recommend_for_asset("XAUUSD", self.price_matrix)
        
        self.assertEqual(res["selected_asset"], "XAUUSD")
        self.assertEqual(res["total_candidates_analyzed"], 4)
        self.assertGreater(len(res["top_recommendations"]), 0)
        
        top_match = res["top_recommendations"][0]
        # Scores must be bounded [0, 100]
        self.assertGreaterEqual(top_match["affinity_score"], 0.0)
        self.assertLessEqual(top_match["affinity_score"], 100.0)
        self.assertIn("category", top_match)
        self.assertIn("recommended_action", top_match)

    def test_market_wide_top_opportunities(self):
        """Tests market-wide pairwise opportunity radar ranking."""
        recommender = AssetRecommenderEngine()
        opps = recommender.scan_market_wide_top_opportunities(self.price_matrix, top_n=3)
        
        self.assertLessEqual(len(opps), 3)
        if len(opps) > 1:
            # Must be sorted in descending order of score
            self.assertGreaterEqual(opps[0]["score"], opps[1]["score"])


if __name__ == "__main__":
    unittest.main()
