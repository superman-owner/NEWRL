"""
Project Apeiron - Phase 4 Non-Euclidean & Graph Topology Layer Runner
Executes:
1. Minimum Spanning Tree (MST) Correlation Network & Hub Centrality
2. Topological Data Analysis (TDA) Persistent Homology & Market Fragility Index (MFI)
3. Cross-Asset Lead-Lag Directed Network & Spillover Alpha Generation
"""

import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

from src.data.mt5_loader import MT5DataLoader
from src.graph.mst_network import MinimumSpanningTreeNetwork
from src.graph.tda_fragility import TopologicalFragilityDetector
from src.graph.lead_lag_graph import LeadLagDirectedNetwork


def main():
    print("=" * 85)
    print(" 🌌 PROJECT APEIRON: PHASE 4 - GRAPH TOPOLOGY & NON-EUCLIDEAN NETWORK LAYER")
    print(" Lead: User | Research Partner: Axiom (Institutional Red Team Quant Engine)")
    print("=" * 85)
    
    # 1. Load Multi-Asset Basket from MT5 (5-minute resolution for optimal microstructure capture)
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "XAUUSD"]
    timeframe = "M5"
    print(f"\n[Step 1] Loading Multi-Asset Point-Cloud Matrix from MT5 ({len(symbols)} symbols | Timeframe: {timeframe})...")
    
    loader = MT5DataLoader()
    connected = loader.connect()
    
    if connected:
        price_matrix = loader.get_market_watch_matrix(symbols, timeframe=timeframe, n_bars=2000)
        loader.disconnect()
    else:
        print("[Apeiron MT5] Terminal offline. Generating synthetic multi-asset matrix...")
        n_bars = 2000
        dates = pd.date_range(start="2023-01-01", periods=n_bars, freq="5min")
        np.random.seed(42)
        price_matrix = pd.DataFrame({
            "EURUSD": 1.10 * np.cumprod(1.0 + np.random.normal(0.00001, 0.001, n_bars)),
            "GBPUSD": 1.30 * np.cumprod(1.0 + np.random.normal(0.00001, 0.0012, n_bars)),
            "USDJPY": 150.0 * np.cumprod(1.0 + np.random.normal(0.00002, 0.0015, n_bars)),
            "AUDUSD": 0.70 * np.cumprod(1.0 + np.random.normal(0.00001, 0.0014, n_bars)),
            "USDCAD": 1.35 * np.cumprod(1.0 + np.random.normal(0.00001, 0.0011, n_bars)),
            "USDCHF": 0.90 * np.cumprod(1.0 + np.random.normal(0.00001, 0.0010, n_bars)),
            "XAUUSD": 2500.0 * np.cumprod(1.0 + np.random.normal(0.00004, 0.0025, n_bars))
        }, index=dates)
        
    returns_matrix = price_matrix.pct_change().dropna()
    print(f" -> Point-Cloud Matrix: {returns_matrix.shape[1]} Nodes across {len(returns_matrix)} Time Bars ({timeframe})")
    
    # ---------------------------------------------------------
    # Part 1: Minimum Spanning Tree (MST)
    # ---------------------------------------------------------
    print("\n[Step 2] Constructing Minimum Spanning Tree (MST) Correlation Network...")
    mst = MinimumSpanningTreeNetwork()
    mst.fit(returns_matrix)
    
    print("\n" + "-" * 70)
    print(" 🕸️ MINIMUM SPANNING TREE (MST) BACKBONE CONNECTIONS:")
    print("-" * 70)
    print(f"{'Source Node':<16} <---> {'Target Node':<16} | {'Mantegna Distance (d_ij)':<25}")
    print("-" * 70)
    for u, v, w in mst.edges:
        print(f"{u:<16} <---> {v:<16} | {w:>20.4f}")
    print("-" * 70)
    
    print(f"\n -> Normalized Tree Length (NTL): {mst.normalized_tree_length:.4f}")
    print(f" -> Systemic Risk Centrality Hub: ⭐ {mst.hub_symbol} (Degree: {mst.degrees[mst.hub_symbol]} connections)")
    print(f" -> Network Degree Centrality Distribution: {mst.degrees}")
    
    # ---------------------------------------------------------
    # Part 2: Topological Data Analysis (TDA) Market Fragility
    # ---------------------------------------------------------
    print("\n[Step 3] Computing Topological Data Analysis (TDA) Persistent Homology...")
    tda = TopologicalFragilityDetector(fragility_threshold=0.60, critical_threshold=0.80)
    tda.fit(returns_matrix)
    
    print(f" -> Topological Scale: {tda.topological_scale:.4f}")
    print(f" -> Normalized Persistent Entropy: {tda.normalized_entropy:.4f}")
    print(f" -> Market Fragility Index (MFI): {tda.market_fragility_index * 100:.2f}%")
    print(f" -> Structural Health Assessment: {tda.status}")
    
    # ---------------------------------------------------------
    # Part 3: Cross-Asset Lead-Lag Directed Information Flow
    # ---------------------------------------------------------
    print("\n[Step 4] Discovering Directed Lead-Lag Flow & Predictive Spillover Channels...")
    ll_net = LeadLagDirectedNetwork(max_lag=6, min_significance=0.005)
    ll_net.fit(returns_matrix)
    
    print("\n" + "-" * 75)
    print(" ⚡ DETECTED DIRECTED SPILLOVER CHANNELS (Leader -> Follower):")
    print("-" * 75)
    print(f"{'Leader Asset':<16} ===> {'Follower Asset':<16} | {'Strength (Delta)':<18} | {'Lag (Time)':<14}")
    print("-" * 75)
    for leader, follower, strength, lag in ll_net.directed_edges:
        lag_mins = lag * 5
        print(f"{leader:<16} ===> {follower:<16} | {strength:>16.4f} | {lag:>4} bars ({lag_mins}m)")
    print("-" * 75)
    
    print(f"\n -> Primary Market Information Leader (Driver): 👑 {ll_net.leader_symbol} (Net Lead Score: +{ll_net.lead_scores[ll_net.leader_symbol]:.4f})")
    print(f" -> Primary Market Information Follower (Sink): 🎯 {ll_net.follower_symbol} (Net Lead Score: {ll_net.lead_scores[ll_net.follower_symbol]:.4f})")
    
    # Generate instantaneous 1-bar ahead forecast
    latest_returns = returns_matrix.iloc[-1]
    forecast = ll_net.generate_spillover_forecasts(latest_returns)
    print(f"\n -> 1-Bar Ahead ({timeframe}) Predictive Lead-Lag Forecast based on latest market shock:")
    for sym in symbols:
        val = forecast.get(sym, 0.0)
        if abs(val) > 1e-6:
            direction = "📈 LONG" if val > 0 else "📉 SHORT"
            print(f"    - {sym:<8}: {direction} (Expected Spillover Drift: {val * 10000:>+8.2f} bps)")
            
    print("\n" + "=" * 85)
    print(" 🏆 PHASE 4 GRAPH TOPOLOGY ENGINE: VERIFICATION COMPLETE")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
