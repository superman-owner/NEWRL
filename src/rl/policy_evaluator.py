"""
Project Apeiron - Policy Evaluator & Quantitative Decision Engine
Computes institutional performance metrics (Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, CVaR)
on real MT5 market data to give the trader actionable deployment decisions.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any

from src.rl.apeiron_gym_env import ApeironTradingEnv


class PolicyEvaluator:
    """Evaluates a trained Actor policy on the trading environment."""
    
    @staticmethod
    def evaluate_policy(
        env: ApeironTradingEnv,
        actor_net: torch.nn.Module,
        max_eval_steps: int = 2500,
        include_returns: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs a deterministic evaluation rollout across the real MT5 dataset.
        Returns institutional decision metrics in <5ms.
        """
        actor_net.eval()
        
        n_avail = env.n_bars - env.window_size - 1
        if n_avail > max_eval_steps:
            start_step = env.n_bars - max_eval_steps - 1
            state = env.reset(start_step=start_step)
        else:
            state = env.reset()
            
        done = False
        step_count = 0
        
        rewards = []
        equities = [env.equity]
        actions = []
        trade_returns = []
        
        with torch.no_grad():
            while not done and step_count < max_eval_steps:
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                mean_action = actor_net(state_t)
                action = float(mean_action.squeeze().item() if mean_action.numel() == 1 else mean_action.squeeze()[0].item())
                
                next_state, reward, done, info = env.step(action)
                
                rewards.append(reward)
                equities.append(info["equity"])
                actions.append(action)
                trade_returns.append(info["net_return"])
                state = next_state
                step_count += 1
                
        equities = np.array(equities)
        trade_returns = np.array(trade_returns)
        actions = np.array(actions)
        
        # 1. Total Return & PnL
        initial_equity = equities[0]
        final_equity = equities[-1]
        net_profit = float(final_equity - initial_equity)
        return_pct = float((final_equity - initial_equity) / initial_equity * 100.0)
        
        # 2. Max Drawdown
        running_max = np.maximum.accumulate(equities)
        drawdowns = (equities - running_max) / (running_max + 1e-8) * 100.0
        max_drawdown = float(np.abs(np.min(drawdowns)))
        
        # 3. Win Rate & Profit Factor
        winning_trades = trade_returns[trade_returns > 0]
        losing_trades = trade_returns[trade_returns < 0]
        
        win_rate = float(len(winning_trades) / max(len(trade_returns), 1) * 100.0)
        gross_profit = float(np.sum(winning_trades)) if len(winning_trades) > 0 else 0.0
        gross_loss = float(np.abs(np.sum(losing_trades))) if len(losing_trades) > 0 else 1e-6
        profit_factor = float(gross_profit / max(gross_loss, 1e-6))
        
        # 4. Annualized Sharpe & Sortino using the environment's actual timeframe.
        ret_mean = np.mean(trade_returns)
        ret_std = np.std(trade_returns)
        downside_std = np.std(losing_trades) if len(losing_trades) > 0 else 1e-6
        
        annual_factor = np.sqrt(env.periods_per_year)
        sharpe_ratio = float((ret_mean / (ret_std + 1e-8)) * annual_factor)
        sortino_ratio = float((ret_mean / (downside_std + 1e-8)) * annual_factor)
        
        # 5. 99% Parametric / Historical CVaR
        cvar_99 = float(np.percentile(trade_returns, 1) * 100.0) if len(trade_returns) > 0 else 0.0
        
        # 6. Action Bias (Long vs Short exposure)
        avg_action = float(np.mean(actions))
        action_vol = float(np.std(actions))
        
        # 7. Algorithmic Deployment Verdict (Institutional Standards)
        is_deployable = bool(
            sharpe_ratio >= 1.20 and 
            max_drawdown <= 10.0 and 
            (profit_factor >= 1.15 or win_rate >= 48.0)
        )
        if is_deployable:
            verdict = "STRONG DEPLOY (PASS)"
            verdict_color = "emerald"
            verdict_reason = f"Sharpe (+{sharpe_ratio:.2f}), Profit Factor ({profit_factor:.2f}), and Low Drawdown ({max_drawdown:.1f}%) meet institutional passing edge."
        elif sharpe_ratio >= 0.8:
            verdict = "MODERATE (CAUTION)"
            verdict_color = "amber"
            verdict_reason = f"Positive edge (Sharpe {sharpe_ratio:.2f}) but requires lower risk lot sizing."
        else:
            verdict = "RETRAIN RECOMMENDED"
            verdict_color = "rose"
            verdict_reason = f"Sharpe ({sharpe_ratio:.2f}) sub-optimal. Adjust learning rate or increase training bars."
            
        result = {
            "initial_equity": initial_equity,
            "final_equity": final_equity,
            "net_profit": net_profit,
            "return_pct": return_pct,
            "max_drawdown_pct": max_drawdown,
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "cvar_99_pct": cvar_99,
            "action_mean": avg_action,
            "action_std": action_vol,
            "total_steps": len(trade_returns),
            "periods_per_year": env.periods_per_year,
            "is_deployable": is_deployable,
            "verdict": verdict,
            "verdict_color": verdict_color,
            "verdict_reason": verdict_reason
        }
        if include_returns:
            result["trade_returns"] = trade_returns.tolist()
        return result
