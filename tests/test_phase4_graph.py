"""
Project Apeiron - Phase 4 Unit Tests
Tests Minimum Spanning Tree (MST), Topological Data Analysis (TDA) Fragility,
and Lead-Lag Directed Information Flow Networks.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.graph.mst_network import MinimumSpanningTreeNetwork
from src.graph.tda_fragility import TopologicalFragilityDetector
from src.graph.lead_lag_graph import LeadLagDirectedNetwork


class TestPhase4GraphTopology(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_mst_network_construction(self):
        """Tests Mantegna distance and Kruskal MST construction."""
        n = 500
        dates = pd.date_range(start="2023-01-01", periods=n, freq="B")
        
        # Create 5 assets with correlated structure
        a = np.random.normal(0, 1, n)
        b = 0.8 * a + np.random.normal(0, 0.5, n)
        c = 0.5 * a + np.random.normal(0, 0.8, n)
        d = np.random.normal(0, 1, n)
        e = 0.7 * d + np.random.normal(0, 0.6, n)
        
        df_rets = pd.DataFrame({"A": a, "B": b, "C": c, "D": d, "E": e}, index=dates)
        
        mst = MinimumSpanningTreeNetwork()
        mst.fit(df_rets)
        
        # 1. Exactly N - 1 = 4 edges for 5 nodes
        self.assertEqual(len(mst.edges), 4)
        # 2. Normalized Tree Length must be strictly positive
        self.assertGreater(mst.normalized_tree_length, 0.0)
        self.assertLess(mst.normalized_tree_length, 2.0)
        # 3. Hub asset should be A (most connected)
        self.assertIn(mst.hub_symbol, ["A", "B"])
        # 4. Adjacency matrix shape is 5x5
        self.assertEqual(mst.adj_matrix.shape, (5, 5))

    def test_tda_fragility_entropy_collapse(self):
        """Tests TDA Persistent Entropy and Market Fragility Index under panic correlation."""
        n = 300
        dates = pd.date_range(start="2023-01-01", periods=n, freq="B")
        
        # Case 1: Normal diversified market (low correlation)
        df_normal = pd.DataFrame({
            f"Asset_{i}": np.random.normal(0, 1, n) for i in range(6)
        }, index=dates)
        
        tda_norm = TopologicalFragilityDetector()
        tda_norm.fit(df_normal)
        self.assertLess(tda_norm.market_fragility_index, 0.65)
        self.assertIn("Normal", tda_norm.status)
        
        # Case 2: Extreme panic correlation (all assets move together)
        panic_factor = np.random.normal(0, 1, n)
        df_panic = pd.DataFrame({
            f"Asset_{i}": 0.98 * panic_factor + np.random.normal(0, 0.05, n) for i in range(6)
        }, index=dates)
        
        tda_panic = TopologicalFragilityDetector()
        tda_panic.fit(df_panic)
        # Persistent entropy should collapse -> MFI should be high
        self.assertGreater(tda_panic.market_fragility_index, 0.50)

    def test_lead_lag_directed_graph(self):
        """Tests detection of true synthetic lead-lag information flow."""
        n = 1000
        dates = pd.date_range(start="2023-01-01", periods=n, freq="B")
        
        # Asset Leader drives Asset Follower with 1-bar lag
        leader_ret = np.random.normal(0, 1, n)
        follower_ret = np.zeros(n)
        for t in range(1, n):
            follower_ret[t] = 0.75 * leader_ret[t-1] + np.random.normal(0, 0.4)
            
        noise_ret = np.random.normal(0, 1, n)
        
        df_rets = pd.DataFrame({
            "Leader": leader_ret,
            "Follower": follower_ret,
            "Noise": noise_ret
        }, index=dates)
        
        ll_net = LeadLagDirectedNetwork(max_lag=3, min_significance=0.10)
        ll_net.fit(df_rets)
        
        # 1. Top leader must be 'Leader'
        self.assertEqual(ll_net.leader_symbol, "Leader")
        # 2. Top follower must be 'Follower'
        self.assertEqual(ll_net.follower_symbol, "Follower")
        # 3. Leader score of 'Leader' must be positive
        self.assertGreater(ll_net.lead_scores["Leader"], 0.0)
        self.assertLess(ll_net.lead_scores["Follower"], 0.0)
        
        # 4. Test spillover forecast
        curr_ret = pd.Series({"Leader": 0.02, "Follower": 0.0, "Noise": 0.0})
        forecast = ll_net.generate_spillover_forecasts(curr_ret)
        self.assertGreater(forecast["Follower"], 0.0)


if __name__ == "__main__":
    unittest.main()
