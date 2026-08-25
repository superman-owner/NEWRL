"""
Project Apeiron - End-to-End Deep Reinforcement Learning (PPO) Training & ONNX Exporter
Ingests historical bars from MetaTrader 5 or an authenticated data agent,
trains a continuous Actor-Critic Policy, evaluates institutional decision metrics,
and exports 'models/apeiron_rl_policy.onnx'.
"""

import os
import sys
import json
import argparse
import tempfile
from typing import Dict, Any, List, Optional, Tuple, Callable
import numpy as np
import pandas as pd
import torch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from src.data.mt5_loader import MT5DataLoader
from src.rl.apeiron_gym_env import ApeironTradingEnv
from src.rl.ppo_trainer import PPOTrainer
from src.rl.onnx_exporter import ApeironONNXExporter
from src.rl.policy_evaluator import PolicyEvaluator


def run_rl_pipeline(
    symbol_y: str = "XAUUSD",
    symbol_x: str = None,
    timeframe: str = "M5",
    n_bars: int = 500,
    episodes: int = 15,
    hidden_dim: int = 64,
    lr: float = 3e-4,
    cvar_weight: float = 2.5,
    auto_converge: bool = False,
    patience: int = 25,
    target_pass: bool = False,
    max_auto_episodes: int = 300,
    random_seed: int = 42,
    promote_model: bool = False,
    on_episode_callback: Any = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    ohlcv_df_override: Optional[pd.DataFrame] = None,
    hedge_df_override: Optional[pd.DataFrame] = None,
    allow_synthetic_fallback: bool = True,
) -> Dict[str, Any]:
    mode_str = "Auto-Convergence (Early Stop on Peak)" if auto_converge else f"Fixed {episodes} Episodes"
    np.random.seed(int(random_seed))
    torch.manual_seed(int(random_seed))
    print("=" * 85)
    print(f" 🧠 PROJECT APEIRON: MT5 REINFORCEMENT LEARNING (PPO) ENGINE")
    print(f" -> Target Asset: {symbol_y} ({timeframe}) | Bars: {n_bars} | Mode: {mode_str}")
    print("=" * 85)

    # Helper to stream status messages
    def emit_log(msg: str):
        print(msg)
        if on_episode_callback is not None:
            try:
                on_episode_callback({"type": "log", "message": msg})
            except Exception:
                pass

    # 1. Ingest Real Live Market Data from MT5 Terminal
    emit_log(f"[1/5] 📡 Connecting to MT5 and fetching {n_bars} bars for {symbol_y} ({timeframe})...")
    loader = MT5DataLoader()
    connected = False
    ohlcv_df = ohlcv_df_override.copy() if ohlcv_df_override is not None else None
    price_x_arr = None

    if ohlcv_df is not None:
        price_y = ohlcv_df["close"].values
        if hedge_df_override is not None:
            price_x_arr = hedge_df_override["close"].values
        emit_log(f"[2/5] Ingested {len(price_y)} closed OHLCV bars from the authenticated data agent.")
    else:
        connected = loader.connect()

    if connected and ohlcv_df is None:
        ohlcv_df = loader.get_historical_bars(symbol_y, timeframe=timeframe, n_bars=n_bars)
        price_y = ohlcv_df["close"].values
        emit_log(f"[2/5] 📥 Ingested {len(price_y)} live OHLCV bars from broker (Latest Close: {price_y[-1]:.2f}).")
        
        if symbol_x and symbol_x != symbol_y:
            try:
                df_x = loader.get_historical_bars(symbol_x, timeframe=timeframe, n_bars=n_bars)
                price_x_arr = df_x["close"].values
            except Exception as e:
                price_x_arr = None
                
        loader.disconnect()
    elif ohlcv_df is None and allow_synthetic_fallback:
        emit_log("[2/5] ⚠️ MT5 offline - Falling back to local high-precision geometric price series.")
        np.random.seed(42)
        n = n_bars
        rw = np.cumsum(np.random.normal(0, 0.002, n))
        price_y = 2000.0 * np.exp(rw)
    elif ohlcv_df is None:
        raise RuntimeError("Real market data is required; synthetic fallback is disabled")

    # 2. Initialize Gymnasium Trading Environment with the selected market-data feed.
    emit_log(f"[3/5] 📊 Precomputing 12D Regime Matrix (Garman-Klass Vol, Fast Hurst, Kalman Beta)...")
    periods_map = {
        "M1": 252 * 24 * 60,
        "M5": 252 * 288,
        "M15": 252 * 96,
        "M30": 252 * 48,
        "H1": 252 * 24,
        "H4": 252 * 6,
        "D1": 252,
    }
    periods_per_year = periods_map.get(str(timeframe).upper(), 252 * 24)
    # Reserve the newest observations as a chronological holdout. PPO never
    # collects gradients from this validation segment.
    n_obs = len(price_y)
    validation_bars = max(60, int(n_obs * 0.20)) if n_obs >= 140 else 0
    split_at = n_obs - validation_bars if validation_bars else n_obs
    price_y_train = price_y[:split_at]
    price_y_validation = price_y[split_at:] if validation_bars else price_y
    price_x_train = price_x_arr[:split_at] if price_x_arr is not None else None
    price_x_validation = price_x_arr[split_at:] if price_x_arr is not None and validation_bars else price_x_arr
    ohlcv_train = ohlcv_df.iloc[:split_at].copy() if ohlcv_df is not None else None
    ohlcv_validation = ohlcv_df.iloc[split_at:].copy() if ohlcv_df is not None and validation_bars else ohlcv_df

    env = ApeironTradingEnv(
        price_y=price_y_train,
        price_x=price_x_train,
        ohlcv_df=ohlcv_train,
        spread_cost_bps=2.5,
        cvar_penalty_weight=cvar_weight,
        turnover_penalty_weight=0.002,
        window_size=min(30, max(5, n_bars // 5)),
        periods_per_year=periods_per_year
    )
    evaluation_env = ApeironTradingEnv(
        price_y=price_y_validation,
        price_x=price_x_validation,
        ohlcv_df=ohlcv_validation,
        spread_cost_bps=2.5,
        cvar_penalty_weight=cvar_weight,
        turnover_penalty_weight=0.002,
        window_size=min(30, max(5, len(price_y_validation) // 5)),
        periods_per_year=periods_per_year
    )
    evaluation_scope = "chronological_holdout" if validation_bars else "in_sample_insufficient_history"
    emit_log(
        f"[4/5] 🧠 Initialized 12D State Space | Train: {env.n_bars} bars | "
        f"Validation: {evaluation_env.n_bars} bars ({evaluation_scope})"
    )

    # 3. Train PyTorch PPO Actor-Critic Agent
    emit_log(f"[5/5] 🚀 Starting Deep PPO Gradient Updates ({episodes} Episodes)...")
    trainer = PPOTrainer(
        env=env,
        hidden_dim=hidden_dim,
        lr=float(lr),
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        ppo_epochs=4,
        batch_size=min(64, max(16, env.n_bars // 4)),
        evaluation_env=evaluation_env
    )
    
    history = trainer.train(
        num_episodes=episodes,
        auto_converge=auto_converge,
        patience=patience,
        target_pass=target_pass,
        max_auto_episodes=max_auto_episodes,
        on_episode_callback=on_episode_callback,
        should_cancel=should_cancel,
    )
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Training cancelled before evaluation and model export")
    initial_reward = history[0]["total_reward"]
    final_reward = history[-1]["total_reward"]
    best_ep = history[-1].get("best_episode", 1)
    best_rew = history[-1].get("best_reward", final_reward)
    print(f"\n[PPO] Training Completed! Initial: {initial_reward:.2f} -> Final: {final_reward:.2f} | 🏆 Peak Checkpoint @ Ep {best_ep} (Reward: {best_rew:.2f})")

    # 4. Institutional Decision Performance Evaluation
    print("\n[Evaluation] Calculating Institutional Quantitative Decision Scorecard on Restored Peak Policy...")
    decision_metrics = PolicyEvaluator.evaluate_policy(evaluation_env, trainer.ac_net.actor)
    decision_metrics["evaluation_scope"] = evaluation_scope
    decision_metrics["training_bars"] = int(env.n_bars)
    decision_metrics["validation_bars"] = int(evaluation_env.n_bars)
    print(f" -> Sharpe Ratio: {decision_metrics['sharpe_ratio']:.2f} | Win Rate: {decision_metrics['win_rate_pct']:.1f}%")
    print(f" -> Max Drawdown: {decision_metrics['max_drawdown_pct']:.2f}% | Profit Factor: {decision_metrics['profit_factor']:.2f}")
    print(f" -> Verdict: {decision_metrics['verdict']} ({decision_metrics['verdict_reason']})")

    # 5. Compile and Export Actor Policy to ONNX
    print("\n" + "=" * 85)
    print(" 🚀 COMPILING RESTORED PEAK ACTOR POLICY TO ONNX FOR METATRADER 5")
    print("=" * 85)
    
    exporter = ApeironONNXExporter()
    training_gate_pass = bool(decision_metrics.get("is_deployable", False))
    deployment_eligible = bool(training_gate_pass and promote_model)
    model_name = "apeiron_rl_policy.onnx" if deployment_eligible else "apeiron_rl_candidate.onnx"
    export_result = exporter.export_actor_to_onnx(
        actor_model=trainer.ac_net.actor,
        model_name=model_name
    )
    
    print(f" -> ONNX Model Saved At: {export_result['export_path']}")
    print(f" -> File Size: {export_result['file_size_kb']} KB")
    print(f" -> Numerical Parity (PyTorch vs ONNX): Max Diff = {export_result['max_numerical_diff']:.8f} (Valid: {export_result['is_parity_valid']})")
    print(f" -> ONNXRuntime Latency: {export_result['avg_latency_us']} microseconds / inference ({export_result['avg_latency_ms']:.4f} ms)")
    print(f" -> Model Input Shape: {export_result['input_shape']} | Output Shape: {export_result['output_shape']}")
    print("=" * 85)
    
    full_result = {
        "status": "candidate_pass" if training_gate_pass else "not_deployable",
        "training_gate_pass": training_gate_pass,
        "deployment_eligible": deployment_eligible,
        "history": history,
        "decision_metrics": decision_metrics,
        "export_result": export_result,
        "metrics": {
            "initial_reward": float(initial_reward),
            "final_reward": float(final_reward),
            "best_reward": float(best_rew),
            "best_episode": int(best_ep),
            "reward_delta": float(final_reward - initial_reward),
            "episodes": len(history),
            "n_bars": int(n_bars),
            "symbol_y": symbol_y,
            "timeframe": timeframe,
            "auto_converge": bool(auto_converge),
            "max_auto_episodes": int(max_auto_episodes),
            "random_seed": int(random_seed),
            "promote_model": bool(promote_model)
        }
    }
    
    # Save persisted real cache for dashboard reload
    try:
        cache_dir = os.path.join(os.path.dirname(__file__), "data", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "last_rl_training_result.json")
        # Write-then-replace prevents readers from observing a partially written
        # result if the process stops during persistence.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_dir,
            prefix="rl-result-",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp_cache_file = f.name
            json.dump(full_result, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_cache_file, cache_file)
    except Exception as e:
        print(f"[Cache] Note: Could not cache training result: {e}")
        
    return full_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and Export Apeiron RL Policy on Real MT5 Data")
    parser.add_argument("--episodes", type=int, default=15, help="Number of PPO training episodes")
    parser.add_argument("--symbol_y", type=str, default="XAUUSD", help="Primary Target Symbol")
    parser.add_argument("--symbol_x", type=str, default=None, help="Optional Hedge Symbol")
    parser.add_argument("--timeframe", type=str, default="M5", help="Timeframe (e.g. M1, M5, M15, H1)")
    parser.add_argument("--bars", type=int, default=300, help="Number of bars to train on")
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning Rate")
    parser.add_argument("--auto_converge", action="store_true", help="Enable Auto-Convergence & Peak Model Checkpoint")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
    args = parser.parse_args()

    run_rl_pipeline(
        symbol_y=args.symbol_y,
        symbol_x=args.symbol_x,
        timeframe=args.timeframe,
        n_bars=args.bars,
        episodes=args.episodes,
        lr=args.lr,
        auto_converge=args.auto_converge,
        patience=args.patience
    )
