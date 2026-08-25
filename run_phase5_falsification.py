"""
Project Apeiron - Phase 5 Anti-Overfitting & Institutional Falsification Runner
Executes:
1. Fractional Differentiation (FracDiff) Minimal d* Stationarity Scan on MT5 Series
2. Combinatorial Purged Cross-Validation (CPCV) with Embargoing & PBO Metric
3. Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Multi-Testing Correction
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
from src.falsification.fracdiff import FractionalDifferentiator
from src.falsification.cpcv import CombinatorialPurgedCV
from src.falsification.deflated_sharpe import DeflatedSharpeRatio
from src.models.kalman_filter import KalmanHedgeRatioEstimator
from src.models.ou_process import compute_rolling_ou_features


def main():
    print("=" * 85)
    print(" 🌌 PROJECT APEIRON: PHASE 5 - ANTI-OVERFITTING & FALSIFICATION SUITE")
    print(" Lead: User | Research Partner: Axiom (Institutional Red Team Quant Engine)")
    print("=" * 85)
    
    # 1. Load Data from MT5
    symbols = ["EURUSD", "USDCAD", "XAUUSD"]
    timeframe = "M5"
    print(f"\n[Step 1] Loading Real Market Data from MT5 Terminal ({timeframe} Resolution)...")
    
    loader = MT5DataLoader()
    connected = loader.connect()
    
    if connected:
        price_matrix = loader.get_market_watch_matrix(symbols, timeframe=timeframe, n_bars=1500)
        loader.disconnect()
    else:
        print("[Apeiron MT5] Terminal offline. Generating synthetic data...")
        n_bars = 1500
        dates = pd.date_range(start="2023-01-01", periods=n_bars, freq="5min")
        np.random.seed(42)
        price_matrix = pd.DataFrame({
            "EURUSD": 1.10 * np.cumprod(1.0 + np.random.normal(0.00001, 0.001, n_bars)),
            "USDCAD": 1.35 * np.cumprod(1.0 + np.random.normal(0.00001, 0.0011, n_bars)),
            "XAUUSD": 2500.0 * np.cumprod(1.0 + np.random.normal(0.00004, 0.0025, n_bars))
        }, index=dates)
        
    print(f" -> Matrix Loaded: {price_matrix.shape[0]} Bars across {price_matrix.columns.tolist()}")
    
    # ---------------------------------------------------------
    # Part 1: Fractional Differentiation (FracDiff) Scan
    # ---------------------------------------------------------
    print("\n[Step 2] Scanning Fractional Differentiation (FracDiff) for Minimal d* Stationarity...")
    target_series = price_matrix["EURUSD"]
    
    fd = FractionalDifferentiator(threshold=1e-4)
    fd_res = fd.find_min_d(target_series, d_range=(0.0, 1.0), step=0.05, p_threshold=0.01)
    
    print("\n" + "-" * 70)
    print(" 📈 FRACTIONAL DIFFERENTIATION (FRACDIFF) SCAN RESULTS:")
    print("-" * 70)
    print(f"{'Order (d)':<12} | {'ADF t-stat':<15} | {'ADF p-value':<15} | {'Memory Correlation (ρ)':<22}")
    print("-" * 70)
    scan_df = fd_res["scan_history"]
    for _, row in scan_df.iloc[::2].iterrows():
        star = " ⭐ (Optimal d*)" if abs(row['d'] - fd_res['optimal_d']) < 1e-4 else ""
        print(f"d = {row['d']:<7.2f} | {row['adf_stat']:>13.4f} | {row['adf_pvalue']:>13.4e} | {row['memory_corr'] * 100:>19.2f}%{star}")
    print("-" * 70)
    
    print(f"\n -> Minimal Stationary Order (d*): {fd_res['optimal_d']:.2f} (ADF p-value: {fd_res['stationarity_pvalue']:.4e})")
    print(f" -> Preserved Memory Correlation: {fd_res['memory_correlation'] * 100:.2f}% (vs Integer Diff d=1.0 which drops to ~0%)")
    
    # ---------------------------------------------------------
    # Part 2: Combinatorial Purged Cross-Validation (CPCV)
    # ---------------------------------------------------------
    print("\n[Step 3] Running Combinatorial Purged Cross-Validation (CPCV) (6 Splits, 2 Test Folds = 15 Paths)...")
    
    # Generate StatArb Returns on EURUSD / USDCAD
    log_y = np.log(price_matrix["EURUSD"].values)
    log_x = np.log(price_matrix["USDCAD"].values)
    kf = KalmanHedgeRatioEstimator(initial_beta=0.5, initial_alpha=0.0)
    df_kf = kf.filter_series(log_x, log_y)
    df_ou = compute_rolling_ou_features(df_kf["kalman_spread"], window=40)
    
    z_scores = df_ou["ou_zscore"].fillna(0.0).values
    returns_y = price_matrix["EURUSD"].pct_change().fillna(0.0).values
    
    # Signals: Long when Z < -1.5, Short when Z > +1.5
    positions = np.where(z_scores < -1.5, 1.0, np.where(z_scores > 1.5, -1.0, 0.0))
    strat_returns = positions[:-1] * returns_y[1:]
    
    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, embargo_pct=0.015)
    
    is_sharpes = []
    oos_sharpes = []
    
    for train_idx, test_idx, combo_id in cpcv.split(strat_returns, holding_period=2):
        r_train = strat_returns[train_idx]
        r_test = strat_returns[test_idx]
        
        # Annualized Sharpe (M5 bars: ~252 * 24 * 12)
        factor = np.sqrt(252.0 * 24.0 * 12.0)
        is_sr = (np.mean(r_train) / (np.std(r_train) + 1e-8)) * factor
        oos_sr = (np.mean(r_test) / (np.std(r_test) + 1e-8)) * factor
        
        is_sharpes.append(is_sr)
        oos_sharpes.append(oos_sr)
        
    pbo_res = cpcv.compute_pbo(is_sharpes, oos_sharpes)
    
    print("\n" + "-" * 75)
    print(" 🎲 CPCV COMBINATORIAL 15-PATH PERFORMANCE DISTRIBUTION:")
    print("-" * 75)
    print(f" -> Mean In-Sample (IS) Sharpe:       {np.mean(is_sharpes):.2f} (Std: {np.std(is_sharpes):.2f})")
    print(f" -> Mean Out-of-Sample (OOS) Sharpe:  {np.mean(oos_sharpes):.2f} (Std: {np.std(oos_sharpes):.2f})")
    print(f" -> Selected IS Model OOS Rank:       {pbo_res['selected_model_oos_rank'] * 100:.1f}th Percentile")
    print(f" -> Probability of Backtest Overfitting (PBO): {pbo_res['pbo'] * 100:.2f}%")
    print(f" -> Overfitting Verdict:              {'❌ OVERFIT' if pbo_res['is_overfit'] else '✅ ROBUST (Zero Data Snooping)'}")
    print("-" * 75)
    
    # ---------------------------------------------------------
    # Part 3: Deflated Sharpe Ratio (DSR) Multi-Testing Correction
    # ---------------------------------------------------------
    print("\n[Step 4] Computing Deflated Sharpe Ratio (DSR) with Multi-Testing Penalties...")
    dsr_engine = DeflatedSharpeRatio()
    
    trials_list = [1, 10, 50, 100, 500]
    
    print("\n" + "-" * 75)
    print(" 🛡️ DEFLATED SHARPE RATIO (DSR) TRIAL PENALTY TABLE:")
    print("-" * 75)
    print(f"{'Trials (K)':<12} | {'Null Hurdle (SR_0)':<20} | {'PSR Score':<14} | {'DSR Score':<14} | {'Status'}")
    print("-" * 75)
    
    for k in trials_list:
        res_dsr = dsr_engine.compute_dsr(strat_returns, n_trials=k, variance_sharpe=0.005)
        status = "✅ PASS (p < 0.05)" if res_dsr["is_statistically_significant"] else "❌ REJECTED"
        print(f"K = {k:<8} | {res_dsr['expected_max_sharpe_null']:>18.4f} | {res_dsr['psr'] * 100:>11.2f}% | {res_dsr['dsr'] * 100:>11.2f}% | {status}")
    print("-" * 75)
    
    final_dsr = dsr_engine.compute_dsr(strat_returns, n_trials=100, variance_sharpe=0.005)
    print(f"\n -> Skewness (γ_3): {final_dsr['skewness']:.4f} | Pearson Kurtosis (γ_4): {final_dsr['kurtosis']:.4f}")
    print(f" -> Institutional Falsification Verdict (K=100 trials): 🏆 {final_dsr['verdict']}")
    
    print("\n" + "=" * 85)
    print(" 🏆 PHASE 5 ANTI-OVERFITTING & FALSIFICATION SUITE: VERIFICATION COMPLETE")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
