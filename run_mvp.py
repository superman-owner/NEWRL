"""
Project Apeiron - Phase 1 MVP Runner
Executes the full pipeline: Data -> Feature Extraction -> HMM Training -> Dynamic Allocation -> Backtest Evaluation.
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
from src.data.data_loader import load_market_data
from src.features.feature_extractor import extract_regime_features
from src.models.hmm_detector import GaussianHMMRegimeDetector
from src.strategy.regime_strategy import DynamicRegimeStrategy
from src.backtest.engine import BacktestEngine


def main():
    print("=" * 80)
    print(" 🌌 PROJECT APEIRON: PHASE 1 MVP - REGIME DETECTION & ADAPTIVE STRATEGY")
    print(" Lead: User | Research Partner: Axiom (Red Team Quant Engine)")
    print("=" * 80)
    
    # 1. Load Market Data (Synthetic 3-regime or Market Ticker)
    symbol = "SPY"
    df_raw = load_market_data(symbol=symbol, start_date="2019-01-01", use_synthetic=False)
    
    # 2. Extract Mathematical Features
    print("\n[Step 1] Extracting Quantitative Features (Returns, Parkinson Vol, Hurst, Disparity)...")
    df_features, feature_cols = extract_regime_features(df_raw)
    print(f" -> Feature Matrix Shape: {df_features.shape}, Features: {feature_cols}")
    
    # Prepare feature matrix for HMM (Standardized features)
    X = df_features[feature_cols].values
    # Standardize features for stable EM clustering
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0) + 1e-6
    X_norm = (X - X_mean) / X_std
    
    # 3. Train Hidden Markov Model (Gaussian HMM)
    print("\n[Step 2] Training Gaussian HMM (3-Regime Expectation-Maximization)...")
    detector = GaussianHMMRegimeDetector(n_states=3, n_iter=150, random_state=42)
    detector.fit(X_norm)
    
    print("\n" + "-" * 50)
    print(" 📊 ESTIMATED REGIME TRANSITION MATRIX (STICKINESS):")
    print("-" * 50)
    states = ["Bull (0)", "Bear (1)", "Chop (2)"]
    header_from_to = "From \\ To"
    print(f"{header_from_to:<12} | {'Bull (0)':<12} | {'Bear (1)':<12} | {'Chop (2)':<12}")
    print("-" * 50)
    for i, state_name in enumerate(states):
        row = detector.A[i]
        print(f"{state_name:<12} | {row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f}")
    print("-" * 50)
    
    # 4. Infer Real-time Filtered State Probabilities (Zero-Lookahead)
    print("\n[Step 3] Computing Zero-Lookahead Filtered Regime Probabilities P(S_t | X_1:t)...")
    regime_probs = detector.predict_filtered_proba(X_norm)
    
    dominant_states = np.argmax(regime_probs, axis=1)
    unique, counts = np.unique(dominant_states, return_counts=True)
    state_distribution = dict(zip(unique, counts))
    print(f" -> Regime Distribution across sample:")
    for k in range(3):
        pct = (state_distribution.get(k, 0) / len(dominant_states)) * 100
        print(f"    - State {k} ({states[k]}): {state_distribution.get(k, 0)} bars ({pct:.1f}%)")

    # 5. Dynamic Strategy Execution
    print("\n[Step 4] Applying Dynamic Portfolio Weight Allocation (with 1-Bar Lag & Vol Targeting)...")
    strategy = DynamicRegimeStrategy(allow_short=False, vol_target=0.15, enable_vol_targeting=True)
    df_strategy = strategy.generate_positions(df_features, regime_probs)
    
    # 6. Backtest Evaluation
    print("\n[Step 5] Running Institutional Backtest Engine (Frictional Slippage: 5 bps)...")
    engine = BacktestEngine(transaction_cost_bps=5.0, risk_free_rate=0.02)
    df_results, metrics = engine.run(df_strategy)
    
    print("\n" + "=" * 80)
    print(" 🏆 INSTITUTIONAL PERFORMANCE REPORT: PROJECT APEIRON MVP")
    print("=" * 80)
    print(f"{'Metric':<32} | {'Apeiron Regime Strategy':<22} | {'Buy & Hold Benchmark':<20}")
    print("-" * 80)
    
    metric_pairs = [
        ("Total Return", metrics["Strategy Total Return"], metrics["Benchmark Total Return"]),
        ("CAGR (Annualized Return)", metrics["Strategy CAGR"], metrics["Benchmark CAGR"]),
        ("Annualized Volatility", metrics["Strategy Annualized Vol"], metrics["Benchmark Annualized Vol"]),
        ("Sharpe Ratio (Rf=2%)", metrics["Strategy Sharpe Ratio"], metrics["Benchmark Sharpe Ratio"]),
        ("Sortino Ratio", metrics["Strategy Sortino Ratio"], metrics["Benchmark Sortino Ratio"]),
        ("Maximum Drawdown (MDD)", metrics["Strategy Max Drawdown"], metrics["Benchmark Max Drawdown"]),
        ("Calmar Ratio (CAGR / |MDD|)", metrics["Strategy Calmar Ratio"], metrics["Benchmark Calmar Ratio"]),
        ("Win Rate (Active Days)", metrics["Win Rate (Active Days)"], "N/A"),
        ("Total Trading Days", metrics["Total Trading Days"], metrics["Total Trading Days"])
    ]
    
    for label, strat_val, bench_val in metric_pairs:
        print(f"{label:<32} | {strat_val:<22} | {bench_val:<20}")
    print("=" * 80)
    
    # Save results to CSV for record
    out_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "apeiron_mvp_results.csv")
    df_results.to_csv(out_path)
    print(f"\n[Apeiron Log] Full bar-by-bar backtest results saved to: {out_path}")
    print("[Apeiron Log] MVP Verification Complete.\n")


if __name__ == "__main__":
    main()
