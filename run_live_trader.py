"""
Project Apeiron - Phase 6 Autonomous Live Trading Engine & Order Router
Full-Stack Execution Daemon orchestrating Phase 1 through Phase 5 into live/simulated MT5 execution:
1. Ingests real-time tick/bar stream from MT5 Market Watch
2. Evaluates HMM Meta-Regime (Phase 1)
3. Computes Dynamic Kalman Beta & OU Spread Z-Score (Phase 2)
4. Calculates Fractional Kelly Lot Sizing & EVT CVaR Safety Multiplier (Phase 3)
5. Assesses MST Systemic Hub & Topological Market Fragility (Phase 4)
6. Passes through Slippage & Spread Guard
7. Dispatches atomic 2-leg pairs orders to MT5 with TWAP Slicing (Phase 6)
"""

import os
import sys
import time
import argparse
from typing import Tuple, Dict, List, Optional

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

from src.data.mt5_loader import MT5DataLoader
from src.features.feature_extractor import extract_regime_features
from src.models.hmm_detector import GaussianHMMRegimeDetector
from src.models.kalman_filter import KalmanHedgeRatioEstimator
from src.models.ou_process import compute_rolling_ou_features
from src.models.cointegration import engle_granger_cointegration_test
from src.risk.kelly import ContinuousKellySizer, RegimeAdjustedKelly
from src.risk.tail_risk import ExtremeValueTheoryCVaR
from src.graph.tda_fragility import TopologicalFragilityDetector
from src.execution.slippage_guard import SlippageAndSpreadGuard
from src.execution.order_slicer import SmartOrderSlicer
from src.execution.mt5_router import MT5OrderRouter


def run_trader(pair: Tuple = ("EURUSD", "USDCAD"), timeframe: str = "M5", dry_run: bool = True, max_iterations: int = 1):
    symbol_y, symbol_x = pair
    print("=" * 85)
    print(" 🌌 PROJECT APEIRON: PHASE 6 - AUTONOMOUS LIVE TRADING ENGINE")
    print(f" Mode: {'🧪 DRY-RUN (SIMULATION)' if dry_run else '🚀 LIVE MT5 EXECUTION'}")
    print(f" Target Pair: {symbol_y} / {symbol_x} | Resolution: {timeframe}")
    print(" Lead: User | Research Partner: Axiom (Institutional Red Team Quant Engine)")
    print("=" * 85)
    
    loader = MT5DataLoader()
    connected = loader.connect()
    
    if not connected:
        print("[Apeiron Live] MT5 Terminal offline. Running in standalone simulated mode.")
        dry_run = True
        
    router = MT5OrderRouter(magic_number=10101, simulation_mode=dry_run)
    guard = SlippageAndSpreadGuard(max_spread_points=35.0, default_point_size=0.00001)
    kelly_sizer = ContinuousKellySizer(default_lambda=0.5, max_leverage=2.0)
    regime_sizer = RegimeAdjustedKelly(base_lambda=0.5)
    
    for iteration in range(1, max_iterations + 1):
        print(f"\n--- [Cycle #{iteration}] Evaluating Multi-Layer Alpha & Risk Signals ---")
        
        # 1. Fetch live market data
        basket = [symbol_y, symbol_x, "GBPUSD", "USDJPY", "AUDUSD", "USDCHF", "XAUUSD"]
        if connected:
            price_matrix = loader.get_market_watch_matrix(basket, timeframe=timeframe, n_bars=300)
            account_info = loader.get_account_summary()
            account_equity = account_info.get("equity", 10000.0) if account_info else 10000.0
            spec_y = loader.get_symbol_info(symbol_y)
            spec_x = loader.get_symbol_info(symbol_x)
        else:
            n_bars = 300
            dates = pd.date_range(end=pd.Timestamp.now(), periods=n_bars, freq="5min")
            np.random.seed(42)
            price_matrix = pd.DataFrame({
                sym: 1.10 * np.cumprod(1.0 + np.random.normal(0.00001, 0.001, n_bars))
                for sym in basket
            }, index=dates)
            account_equity = 10000.0
            spec_y = {"bid": float(price_matrix[symbol_y].iloc[-1]), "ask": float(price_matrix[symbol_y].iloc[-1]) + 0.00015, "point": 0.00001, "trade_contract_size": 100000.0, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 5.0}
            spec_x = {"bid": float(price_matrix[symbol_x].iloc[-1]), "ask": float(price_matrix[symbol_x].iloc[-1]) + 0.00018, "point": 0.00001, "trade_contract_size": 100000.0, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 5.0}
            
        returns_matrix = price_matrix.pct_change().dropna()
        current_price_y = float(price_matrix[symbol_y].iloc[-1])
        current_price_x = float(price_matrix[symbol_x].iloc[-1])
        
        print(f" -> Account Equity: ${account_equity:,.2f}")
        print(f" -> Live Prices: {symbol_y} = {current_price_y:.5f} | {symbol_x} = {current_price_x:.5f}")
        
        # 2. Phase 4: Topological Fragility Check (MFI Early Warning)
        tda = TopologicalFragilityDetector()
        tda.fit(returns_matrix)
        print(f" -> [Phase 4] Market Fragility Index (MFI): {tda.market_fragility_index * 100:.1f}% ({tda.status})")
        
        if tda.market_fragility_index >= 0.70:
            print(" ⚠️ CRITICAL WARNING: Topological Market Fragility is high! Suspending new entries.")
            continue
            
        # 3. Phase 1: HMM Meta-Regime Detection
        raw_y = pd.DataFrame({
            "open": price_matrix[symbol_y], "high": price_matrix[symbol_y] * 1.0005,
            "low": price_matrix[symbol_y] * 0.9995, "close": price_matrix[symbol_y], "volume": 1000.0
        })
        feat_y, feat_cols = extract_regime_features(raw_y)
        X = feat_y[feat_cols].values
        X_norm = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-6)
        
        hmm = GaussianHMMRegimeDetector(n_states=3, n_iter=60, random_state=42)
        hmm.fit(X_norm)
        regime_probs = hmm.predict_filtered_proba(X_norm)[-1]
        
        dominant_regime = int(np.argmax(regime_probs))
        regime_labels = {0: "BULL TREND", 1: "BEAR CRASH", 2: "SIDEWAYS / CHOP"}
        print(f" -> [Phase 1] Meta-Regime: {regime_labels.get(dominant_regime, 'UNKNOWN')} (P={regime_probs[dominant_regime]*100:.1f}%)")
        
        # 4. Phase 2: Kalman Hedge Ratio & OU Spread Z-Score
        log_y = np.log(price_matrix[symbol_y].values)
        log_x = np.log(price_matrix[symbol_x].values)
        eg = engle_granger_cointegration_test(log_y, log_x)
        
        kf = KalmanHedgeRatioEstimator(initial_beta=eg["static_beta"], initial_alpha=eg["static_alpha"])
        df_kf = kf.filter_series(log_x, log_y)
        df_ou = compute_rolling_ou_features(df_kf["kalman_spread"], window=40)
        
        latest_beta = float(df_kf["kalman_beta"].iloc[-1])
        latest_z = float(df_ou["ou_zscore"].iloc[-1])
        print(f" -> [Phase 2] Kalman Dynamic Beta (β_t): {latest_beta:.4f} | OU Z-Score: {latest_z:+.2f}σ")
        
        # 5. Phase 3: Fractional Kelly Position Sizing & EVT CVaR Safety Multiplier
        evt = ExtremeValueTheoryCVaR()
        evt.fit(returns_matrix[symbol_y].values)
        cb = evt.check_circuit_breaker()
        risk_multiplier = float(cb.get("risk_multiplier", 1.0))
        
        regime_lambda = regime_sizer.compute_regime_lambda(regime_probs) * risk_multiplier
        base_kelly_f = kelly_sizer.compute_fraction(expected_return=0.12, volatility=0.10, lambda_fraction=regime_lambda)
        
        print(f" -> [Phase 3] Dynamic Kelly Sizing: f* = {base_kelly_f:.2f}x (Regime λ = {regime_lambda:.2f}, CVaR State = {cb['cvar_99']*100:.2f}%)")
        
        # 6. Phase 6: Slippage & Spread Guard
        spread_eval = guard.check_pairs_spread(
            symbol_y=symbol_y, bid_y=float(spec_y["bid"]), ask_y=float(spec_y["ask"]), point_y=float(spec_y["point"]),
            symbol_x=symbol_x, bid_x=float(spec_x["bid"]), ask_x=float(spec_x["ask"]), point_x=float(spec_x["point"])
        )
        print(f" -> [Phase 6] Spread Guard: {'✅ SAFE' if spread_eval['is_safe'] else '❌ SPREAD TOO WIDE'} ({spread_eval['reason']})")
        
        if not spread_eval["is_safe"]:
            print(" ⚠️ Spread check failed. Aborting trade execution.")
            continue
            
        # 7. Signal & Execution Decision
        # Mean-reverting rule: Long spread if Z < -1.5, Short spread if Z > +1.5
        entry_threshold = 1.5
        if abs(latest_z) >= entry_threshold:
            action_y = "BUY" if latest_z < -entry_threshold else "SELL"
            action_x = "SELL" if latest_z < -entry_threshold else "BUY"
            
            # Compute Beta-Hedged Lots
            slicer_y = SmartOrderSlicer(
                min_lot=float(spec_y["volume_min"]), max_lot=float(spec_y.get("volume_max", 5.0)),
                volume_step=float(spec_y["volume_step"]), contract_size=float(spec_y["trade_contract_size"])
            )
            slicer_x = SmartOrderSlicer(
                min_lot=float(spec_x["volume_min"]), max_lot=float(spec_x.get("volume_max", 5.0)),
                volume_step=float(spec_x["volume_step"]), contract_size=float(spec_x["trade_contract_size"])
            )
            target_y = account_equity * max(base_kelly_f, 0.0)
            vol_y = slicer_y.normalize_lot(target_y / (slicer_y.contract_size * max(current_price_y, 0.001)))
            notional_y = vol_y * slicer_y.contract_size * current_price_y
            target_x = max(latest_beta, 0.01) * notional_y
            vol_x = slicer_x.normalize_lot(target_x / (slicer_x.contract_size * max(current_price_x, 0.001)))
            lots_info = {
                "lots_y": vol_y, "lots_x": vol_x,
                "notional_y": round(notional_y, 2),
                "notional_x": round(vol_x * slicer_x.contract_size * current_price_x, 2),
            }
            
            vol_y = lots_info["lots_y"]
            vol_x = lots_info["lots_x"]
            
            print(f"\n 🚨 [TRADE SIGNAL TRIGGERED] OU Z-Score = {latest_z:+.2f}σ")
            print(f" -> Target Order: {action_y} {vol_y} lots {symbol_y} & {action_x} {vol_x} lots {symbol_x}")
            print(f" -> Notional Hedged Exposure: Leg Y = ${lots_info['notional_y']:,.2f} | Leg X = ${lots_info['notional_x']:,.2f}")
            
            # Dispatch Order via Router
            trade_res = router.send_pairs_order(
                symbol_y=symbol_y, symbol_x=symbol_x,
                action_y=action_y, action_x=action_x,
                volume_y=vol_y, volume_x=vol_x
            )
            
            if trade_res["success"]:
                print(f" 🎯 [EXECUTION SUCCESS] {trade_res['message']} (Tickets: #{trade_res['ticket_y']}, #{trade_res['ticket_x']})")
            else:
                print(f" ❌ [EXECUTION FAILED] {trade_res['reason']}")
        else:
            print(f" ⚪ [NO SIGNAL] Spread Z-Score ({latest_z:+.2f}σ) is within equilibrium band [-{entry_threshold}σ, +{entry_threshold}σ].")
            
    if connected:
        loader.disconnect()
        
    print("\n" + "=" * 85)
    print(" 🏆 PHASE 6 AUTONOMOUS LIVE TRADER: CYCLE COMPLETE")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Apeiron Autonomous Live Trader")
    parser.add_argument("--pair", nargs=2, default=["EURUSD", "USDCAD"], help="2-Leg Currency Pair")
    parser.add_argument("--timeframe", default="M5", help="Timeframe resolution (M1, M5, M15, H1)")
    parser.add_argument("--live", action="store_true", help="Explicitly enable live MT5 order execution")
    parser.add_argument("--confirm-live", default="", help="Required acknowledgement: I_UNDERSTAND")
    parser.add_argument("--cycles", type=int, default=1, help="Number of trading cycles to execute")
    args = parser.parse_args()
    
    if args.live and args.confirm_live != "I_UNDERSTAND":
        parser.error("Live execution requires --confirm-live I_UNDERSTAND")
    run_trader(pair=tuple(args.pair), timeframe=args.timeframe, dry_run=not args.live, max_iterations=args.cycles)
