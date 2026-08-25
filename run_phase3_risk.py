"""
Project Apeiron - Phase 3 Mathematical Risk Engine & Multi-Asset Allocation Runner
Demonstrates:
1. Hierarchical Risk Parity (HRP) across MT5 Market Watch basket
2. Fractional Kelly Criterion Compounding & Optimal Leverage
3. Extreme Value Theory (EVT) Peaks-Over-Threshold & Expected Shortfall (CVaR) Circuit Breaker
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
from src.risk.hrp import HierarchicalRiskParity
from src.risk.kelly import ContinuousKellySizer, DiscreteKellySizer, RegimeAdjustedKelly
from src.risk.tail_risk import ExtremeValueTheoryCVaR


def main():
    print("=" * 85)
    print(" 🌌 PROJECT APEIRON: PHASE 3 - MATHEMATICAL RISK ENGINE & HRP PORTFOLIO")
    print(" Lead: User | Research Partner: Axiom (Institutional Red Team Quant Engine)")
    print("=" * 85)
    
    # ---------------------------------------------------------
    # Part 1: Hierarchical Risk Parity (HRP) on MT5 Assets
    # ---------------------------------------------------------
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "XAUUSD"]
    print(f"\n[Step 1] Loading Diversified Multi-Asset Basket from MT5 ({len(symbols)} symbols)...")
    
    loader = MT5DataLoader()
    connected = loader.connect()
    
    if connected:
        price_matrix = loader.get_market_watch_matrix(symbols, timeframe="H1", n_bars=1500)
        loader.disconnect()
    else:
        print("[Apeiron MT5] MT5 Terminal offline. Generating synthetic multi-asset matrix...")
        n_bars = 1500
        dates = pd.date_range(start="2022-01-01", periods=n_bars, freq="B")
        np.random.seed(42)
        price_matrix = pd.DataFrame({
            "EURUSD": 1.10 * np.cumprod(1.0 + np.random.normal(0.0001, 0.005, n_bars)),
            "GBPUSD": 1.30 * np.cumprod(1.0 + np.random.normal(0.0001, 0.007, n_bars)),
            "USDJPY": 150.0 * np.cumprod(1.0 + np.random.normal(0.0002, 0.008, n_bars)),
            "AUDUSD": 0.70 * np.cumprod(1.0 + np.random.normal(0.0001, 0.009, n_bars)),
            "USDCAD": 1.35 * np.cumprod(1.0 + np.random.normal(0.0001, 0.006, n_bars)),
            "XAUUSD": 2500.0 * np.cumprod(1.0 + np.random.normal(0.0004, 0.015, n_bars))
        }, index=dates)
        
    # Calculate simple arithmetic returns
    returns_matrix = price_matrix.pct_change().dropna()
    print(f" -> Returns Matrix Shape: {returns_matrix.shape} (Timeframe: H1)")
    
    # Run HRP Portfolio Optimizer
    print("\n[Step 2] Optimizing Portfolio with Hierarchical Risk Parity (HRP)...")
    hrp = HierarchicalRiskParity(linkage_method="single")
    hrp_weights = hrp.allocate(returns_matrix)
    
    # Compare with Equal Weight (1/N) and Inverse Volatility
    equal_weights = pd.Series(1.0 / len(symbols), index=symbols)
    inv_vols = 1.0 / (returns_matrix.std() * np.sqrt(252.0 * 24.0))
    inv_vol_weights = inv_vols / inv_vols.sum()
    
    print("\n" + "-" * 75)
    print(" 📊 MULTI-ASSET CAPITAL ALLOCATION COMPARISON:")
    print("-" * 75)
    print(f"{'Asset Symbol':<16} | {'HRP Tree Weight':<18} | {'Inverse-Vol Weight':<18} | {'Equal Weight (1/N)':<18}")
    print("-" * 75)
    for sym in symbols:
        w_hrp = hrp_weights.get(sym, 0.0)
        w_iv = inv_vol_weights.get(sym, 0.0)
        w_eq = equal_weights.get(sym, 0.0)
        print(f"{sym:<16} | {w_hrp * 100:>16.2f}% | {w_iv * 100:>16.2f}% | {w_eq * 100:>16.2f}%")
    print("-" * 75)
    
    # Portfolio Return Curves
    hrp_port_ret = (returns_matrix @ hrp_weights)
    eq_port_ret = (returns_matrix @ equal_weights)
    
    hrp_ann_vol = float(hrp_port_ret.std() * np.sqrt(252.0 * 24.0))
    eq_ann_vol = float(eq_port_ret.std() * np.sqrt(252.0 * 24.0))
    
    hrp_cum = (1.0 + hrp_port_ret).cumprod()
    eq_cum = (1.0 + eq_port_ret).cumprod()
    
    hrp_mdd = float(((hrp_cum - hrp_cum.cummax()) / hrp_cum.cummax()).min())
    eq_mdd = float(((eq_cum - eq_cum.cummax()) / eq_cum.cummax()).min())
    
    print(f" -> HRP Portfolio Volatility: {hrp_ann_vol * 100:.2f}% (Max Drawdown: {hrp_mdd * 100:.2f}%)")
    print(f" -> 1/N Benchmark Volatility: {eq_ann_vol * 100:.2f}% (Max Drawdown: {eq_mdd * 100:.2f}%)")
    
    # ---------------------------------------------------------
    # Part 2: Fractional Kelly Sizing Simulation
    # ---------------------------------------------------------
    print("\n[Step 3] Evaluating Fractional Kelly Sizing on HRP Portfolio...")
    annualized_return = float(hrp_port_ret.mean() * 252.0 * 24.0)
    
    kelly_sizer = ContinuousKellySizer(default_lambda=0.5, max_leverage=2.5, risk_free_rate=0.02)
    full_kelly_f = kelly_sizer.compute_fraction(annualized_return, hrp_ann_vol, lambda_fraction=1.0)
    half_kelly_f = kelly_sizer.compute_fraction(annualized_return, hrp_ann_vol, lambda_fraction=0.5)
    quarter_kelly_f = kelly_sizer.compute_fraction(annualized_return, hrp_ann_vol, lambda_fraction=0.25)
    
    print(f" -> Estimated Annualized Portfolio Return: {annualized_return * 100:.2f}%")
    print(f" -> Full Kelly Leverage (lambda=1.00): {full_kelly_f:.2f}x (Aggressive)")
    print(f" -> Half Kelly Leverage (lambda=0.50): {half_kelly_f:.2f}x (Institutional Balanced)")
    print(f" -> Quarter Kelly Leverage (lambda=0.25): {quarter_kelly_f:.2f}x (Defensive)")
    
    # ---------------------------------------------------------
    # Part 3: Extreme Value Theory (EVT) & Tail Risk Analysis
    # ---------------------------------------------------------
    print("\n[Step 4] Fitting EVT Peaks-Over-Threshold (POT) Generalized Pareto Distribution...")
    evt = ExtremeValueTheoryCVaR(confidence_level=0.99, threshold_quantile=0.90, circuit_breaker_cvar_limit=0.03)
    evt.fit(hrp_port_ret.values)
    
    cb_status = evt.check_circuit_breaker()
    print(f" -> EVT GPD Shape Parameter (xi): {cb_status['tail_shape_xi']:.4f} ({'Fat-Tails' if cb_status['tail_shape_xi'] > 0 else 'Thin-Tails'})")
    print(f" -> Extreme Threshold (u): {cb_status['threshold_u'] * 100:.4f}% loss per bar")
    print(f" -> 99% Value-at-Risk (VaR_99): {cb_status['var_99'] * 100:.4f}%")
    print(f" -> 99% Expected Shortfall (CVaR_99): {cb_status['cvar_99'] * 100:.4f}%")
    print(f" -> Dynamic Circuit Breaker State: {'🚨 STRESSED (Deleveraging)' if cb_status['is_tail_stressed'] else '✅ HEALTHY'}")
    print(f" -> Active Risk Multiplier: {cb_status['risk_multiplier'] * 100:.0f}%")
    
    print("\n" + "=" * 85)
    print(" 🏆 PHASE 3 MATHEMATICAL RISK ENGINE: VERIFICATION COMPLETE")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
