"""
Project Apeiron - Phase 2 Statistical Arbitrage & Dynamic Kalman Engine Runner
Executes the full pipeline:
Pair Data -> Cointegration Test -> Kalman Filter Beta -> OU Stochastic Modeling ->
HMM Meta-Regime Modulation -> 2-Leg Backtest Evaluation.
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

from src.data.data_loader import load_pair_data
from src.features.feature_extractor import extract_regime_features
from src.models.cointegration import engle_granger_cointegration_test
from src.models.kalman_filter import KalmanHedgeRatioEstimator
from src.models.ou_process import OrnsteinUhlenbeckEstimator, compute_rolling_ou_features
from src.models.hmm_detector import GaussianHMMRegimeDetector
from src.strategy.statarb_strategy import RegimeConditionedStatArbStrategy
from src.backtest.engine import BacktestEngine


def main():
    print("=" * 85)
    print(" 🌌 PROJECT APEIRON: PHASE 2 - STATISTICAL ARBITRAGE & DYNAMIC KALMAN ENGINE")
    print(" Lead: User | Research Partner: Axiom (Institutional Red Team Quant Engine)")
    print("=" * 85)
    
    # 1. Load Pair Data (EWA / EWC or GLD / GDX or Synthetic)
    symbol_y = "EWA"
    symbol_x = "EWC"
    print(f"\n[Step 1] Ingesting Cointegrated Pair Data: ({symbol_y}, {symbol_x})...")
    df_pair = load_pair_data(symbol_y=symbol_y, symbol_x=symbol_x, start_date="2019-01-01", use_synthetic=False)
    print(f" -> Pair Data Shape: {df_pair.shape}, Date Range: {df_pair.index[0].date()} to {df_pair.index[-1].date()}")
    
    log_y = np.log(df_pair["y_close"].values)
    log_x = np.log(df_pair["x_close"].values)
    
    # 2. Engle-Granger Cointegration Verification (Log Space)
    print(f"\n[Step 2] Testing Cointegration via Engle-Granger 2-Step Method (Log-Price Space)...")
    eg_res = engle_granger_cointegration_test(log_y, log_x)
    print(f" -> Engle-Granger ADF t-statistic: {eg_res['adf_statistic']:.4f} (p-value: {eg_res['p_value']:.4f})")
    print(f" -> Critical Values: 1%: {eg_res['critical_values']['1%']:.2f}, 5%: {eg_res['critical_values']['5%']:.2f}, 10%: {eg_res['critical_values']['10%']:.2f}")
    print(f" -> Static OLS Hedge Ratio (Beta): {eg_res['static_beta']:.4f}, Alpha: {eg_res['static_alpha']:.4f}, R²: {eg_res['r_squared']:.4f}")
    print(f" -> Cointegration Verdict: {'✅ COINTEGRATED (Stationary Spread)' if eg_res['is_cointegrated'] else '⚠️ WEAK COINTEGRATION / DRIFT'}")
    
    # 3. Kalman Filter Dynamic Hedge Ratio Tracking (Log Space)
    print(f"\n[Step 3] Estimating Dynamic Beta & Intercept via 2D Kalman Filter (Zero-Lookahead)...")
    kf = KalmanHedgeRatioEstimator(
        delta_q=1e-5,
        alpha_q=1e-5,
        r_noise=1e-3,
        initial_beta=eg_res["static_beta"],
        initial_alpha=eg_res["static_alpha"]
    )
    df_kf = kf.filter_series(log_x, log_y)
    
    for col in df_kf.columns:
        df_pair[col] = df_kf[col].values
        
    print(f" -> Dynamic Kalman Beta: Mean = {df_pair['kalman_beta'].mean():.4f}, Min = {df_pair['kalman_beta'].min():.4f}, Max = {df_pair['kalman_beta'].max():.4f}")
    print(f" -> Dynamic Spread (Log Space): Mean = {df_pair['kalman_spread'].mean():.4f}, Std = {df_pair['kalman_spread'].std():.4f}")
    
    # 4. Ornstein-Uhlenbeck Stochastic Process Modeling
    print(f"\n[Step 4] Fitting Ornstein-Uhlenbeck (OU) Mean-Reversion SDE...")
    ou_global = OrnsteinUhlenbeckEstimator(dt=1.0).fit(df_pair["kalman_spread"].values)
    print(f" -> Global OU Reversion Rate (theta): {ou_global.theta:.4f}")
    print(f" -> Global OU Half-Life (tau_1/2): {ou_global.half_life:.2f} trading days")
    print(f" -> Global Long-term Equilibrium Variance (sigma_eq): {ou_global.eq_std:.4f}")
    
    # Rolling zero-lookahead OU estimation (Window = 45 bars)
    df_ou = compute_rolling_ou_features(df_pair["kalman_spread"], window=45, dt=1.0)
    for col in df_ou.columns:
        df_pair[col] = df_ou[col].values
        
    # 5. Train Phase 1 Meta-Regime Controller (HMM) on Market Macro Features
    print(f"\n[Step 5] Extracting Macro Features & Training Gaussian HMM Meta-Regime Controller...")
    market_raw = pd.DataFrame({
        "open": df_pair["x_open"],
        "high": df_pair["x_high"],
        "low": df_pair["x_low"],
        "close": df_pair["x_close"],
        "volume": df_pair["x_volume"]
    }, index=df_pair.index)
    
    market_feat, feat_cols = extract_regime_features(market_raw)
    
    # Standardize
    X = market_feat[feat_cols].values
    X_norm = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-6)
    
    hmm = GaussianHMMRegimeDetector(n_states=3, n_iter=100, random_state=42)
    hmm.fit(X_norm)
    regime_probs = hmm.predict_filtered_proba(X_norm)
    
    # Align dates between market features and pair data
    df_pair = df_pair.loc[market_feat.index].copy()
    
    # 6. Execute Strategies: Regime-Conditioned vs Unconditioned StatArb
    print(f"\n[Step 6] Generating StatArb Execution Signals (with 1-Bar Lag & Beta Latching)...")
    
    # Strategy A: Apeiron Regime-Conditioned StatArb
    strat_conditioned = RegimeConditionedStatArbStrategy(
        entry_z=1.75,
        exit_z=0.0,
        stop_z=3.5,
        max_half_life=25.0,
        chop_boost=1.4,
        trend_penalty=0.2,
        max_gross_leverage=1.5,
        latch_beta_at_entry=True
    )
    df_conditioned = strat_conditioned.generate_signals(df_pair, regime_probs=regime_probs)
    
    # Strategy B: Unconditioned StatArb (Baseline without Regime Filter)
    strat_unconditioned = RegimeConditionedStatArbStrategy(
        entry_z=1.75,
        exit_z=0.0,
        stop_z=3.5,
        max_half_life=25.0,
        chop_boost=1.0,
        trend_penalty=1.0,
        max_gross_leverage=1.5,
        latch_beta_at_entry=True
    )
    df_unconditioned = strat_unconditioned.generate_signals(df_pair, regime_probs=None)
    
    # 7. Institutional Backtest Evaluation
    print(f"\n[Step 7] Running 2-Leg Institutional Backtesting (Frictional Cost: 5 bps per leg)...")
    engine = BacktestEngine(transaction_cost_bps=5.0, risk_free_rate=0.02)
    
    df_res_cond, metrics_cond = engine.run_pairs(df_conditioned, y_col="y_close", x_col="x_close")
    df_res_uncond, metrics_uncond = engine.run_pairs(df_unconditioned, y_col="y_close", x_col="x_close")
    
    print("\n" + "=" * 85)
    print(" 🏆 INSTITUTIONAL PERFORMANCE REPORT: PROJECT APEIRON PHASE 2 (STATARB)")
    print("=" * 85)
    print(f"{'Metric':<30} | {'Regime-Conditioned StatArb':<24} | {'Unconditioned StatArb':<20} | {'50/50 Benchmark':<15}")
    print("-" * 85)
    
    metric_keys = [
        ("Total Return", "Strategy Total Return", "Benchmark Total Return"),
        ("CAGR (Annualized)", "Strategy CAGR", "Benchmark CAGR"),
        ("Annualized Volatility", "Strategy Annualized Vol", "Benchmark Annualized Vol"),
        ("Sharpe Ratio (Rf=2%)", "Strategy Sharpe Ratio", "Benchmark Sharpe Ratio"),
        ("Sortino Ratio", "Strategy Sortino Ratio", "Benchmark Sortino Ratio"),
        ("Maximum Drawdown (MDD)", "Strategy Max Drawdown", "Benchmark Max Drawdown"),
        ("Calmar Ratio (CAGR/|MDD|)", "Strategy Calmar Ratio", "Benchmark Calmar Ratio"),
        ("Win Rate (Active Days)", "Win Rate (Active Days)", "N/A"),
        ("Profit Factor", "Profit Factor", "N/A"),
        ("Total Trading Days", "Total Trading Days", "Total Trading Days")
    ]
    
    for label, strat_k, bench_k in metric_keys:
        val_cond = metrics_cond.get(strat_k, "N/A")
        val_uncond = metrics_uncond.get(strat_k, "N/A")
        val_bench = metrics_cond.get(bench_k, "N/A") if bench_k != "N/A" else "N/A"
        print(f"{label:<30} | {val_cond:<24} | {val_uncond:<20} | {val_bench:<15}")
    print("=" * 85)
    
    # Save complete results
    out_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "apeiron_statarb_results.csv")
    df_res_cond.to_csv(out_path)
    print(f"\n[Apeiron Log] Bar-by-bar StatArb results saved to: {out_path}")
    print("[Apeiron Log] Phase 2 Alpha Pipeline Complete.\n")


if __name__ == "__main__":
    main()
