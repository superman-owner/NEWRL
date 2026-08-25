"""
Project Apeiron - PPO Reinforcement Learning Trainer
Trains ApeironActorCriticNetwork using Generalized Advantage Estimation (GAE)
and clipped surrogate objective with entropy exploration bonuses.
"""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable

from src.rl.policy_network import ApeironActorCriticNetwork
from src.rl.apeiron_gym_env import ApeironTradingEnv


class PPOTrainer:
    r"""
    Proximal Policy Optimization (PPO-Clip) Trainer:
    Loss: L(\theta) = \hat{\mathbb{E}}_t [ \min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) ]
    """
    def __init__(
        self,
        env: ApeironTradingEnv,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        evaluation_env: Optional[ApeironTradingEnv] = None
    ):
        self.env = env
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_ratio = float(clip_ratio)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.ppo_epochs = int(ppo_epochs)
        self.batch_size = int(batch_size)
        self.has_external_evaluation = evaluation_env is not None
        self.evaluation_env = evaluation_env if evaluation_env is not None else env
        
        self.device = torch.device("cpu")
        self.ac_net = ApeironActorCriticNetwork(state_dim=env.state_dim, hidden_dim=hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.ac_net.parameters(), lr=float(lr))

    def collect_rollout(self, max_steps: int = 400) -> Dict[str, torch.Tensor]:
        """Collects a training rollout batch from the environment."""
        states, actions, log_probs, rewards, values, dones = [], [], [], [], [], []
        trade_returns, equities = [], []
        
        n_avail = self.env.n_bars - self.env.window_size - 1
        if n_avail > max_steps:
            start_step = np.random.randint(self.env.window_size, self.env.n_bars - max_steps - 1)
            state = self.env.reset(start_step=start_step)
        else:
            state = self.env.reset()
            
        steps_limit = min(max_steps, max(10, n_avail))
        equities.append(self.env.equity)
        for _ in range(steps_limit):
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, value = self.ac_net.get_action(state_tensor)
                
            action_val = float(action.item())
            next_state, reward, done, info = self.env.step(action_val)
            
            states.append(state)
            actions.append(action_val)
            log_probs.append(float(log_prob.item()))
            rewards.append(reward)
            values.append(float(value.item()))
            dones.append(done)
            trade_returns.append(info.get("net_return", 0.0))
            equities.append(info.get("equity", self.env.equity))
            
            state = next_state
            if done:
                break
                
        # 2. Compute Generalized Advantage Estimation (GAE)
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        
        last_gae = 0.0
        for t in reversed(range(n)):
            if t + 1 < n:
                next_val = values[t + 1]
            elif not dones[t]:
                with torch.no_grad():
                    next_state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                    next_val = float(self.ac_net.critic(next_state_t).item())
            else:
                next_val = 0.0
            next_non_terminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]
            
        # Normalize advantages
        adv_mean = np.mean(advantages)
        adv_std = np.std(advantages) + 1e-8
        advantages_norm = (advantages - adv_mean) / adv_std
        
        # 3. Compute Real-Time Trajectory Quant Metrics
        tr = np.array(trade_returns)
        eq = np.array(equities)
        wins = tr[tr > 0]
        losses = tr[tr < 0]
        win_rate = float(len(wins) / max(len(tr), 1) * 100.0)
        profit_factor = float(np.sum(wins) / max(abs(np.sum(losses)), 1e-6)) if len(losses) > 0 else (2.0 if len(wins) > 0 else 1.0)
        
        running_max = np.maximum.accumulate(eq)
        drawdowns = (eq - running_max) / (running_max + 1e-8) * 100.0
        max_dd = float(np.abs(np.min(drawdowns))) if len(drawdowns) > 0 else 0.0
        
        ret_mean = np.mean(tr) if len(tr) > 0 else 0.0
        ret_std = np.std(tr) if len(tr) > 0 else 1e-8
        annual_factor = np.sqrt(252 * 288)
        sharpe = float((ret_mean / (ret_std + 1e-8)) * annual_factor)
        cvar_99 = float(np.percentile(tr, 1) * 100.0) if len(tr) > 0 else 0.0
        net_profit = float(eq[-1] - eq[0]) if len(eq) > 0 else 0.0
        return_pct = float((eq[-1] - eq[0]) / (eq[0] + 1e-8) * 100.0) if len(eq) > 0 else 0.0
        portfolio_equity = float(eq[-1]) if len(eq) > 0 else 10000.0

        return {
            "states": torch.tensor(np.array(states), dtype=torch.float32, device=self.device),
            "actions": torch.tensor(np.array(actions), dtype=torch.float32, device=self.device).unsqueeze(-1),
            "log_probs": torch.tensor(np.array(log_probs), dtype=torch.float32, device=self.device).unsqueeze(-1),
            "advantages": torch.tensor(advantages_norm, dtype=torch.float32, device=self.device).unsqueeze(-1),
            "returns": torch.tensor(returns, dtype=torch.float32, device=self.device).unsqueeze(-1),
            "total_reward": sum(rewards),
            "portfolio_equity": portfolio_equity,
            "sharpe_ratio": sharpe,
            "profit_factor": profit_factor,
            "max_drawdown_pct": max_dd,
            "cvar_99_pct": cvar_99,
            "win_rate_pct": win_rate,
            "net_profit": net_profit,
            "return_pct": return_pct
        }

    def train_epoch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Runs PPO gradient update on collected rollout."""
        states = batch["states"]
        actions = batch["actions"]
        old_log_probs = batch["log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]
        
        dataset_size = len(states)
        indices = np.arange(dataset_size)
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        updates_count = 0
        
        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]
                
                b_states = states[batch_idx]
                b_actions = actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_advantages = advantages[batch_idx]
                b_returns = returns[batch_idx]
                
                # Forward pass
                actor_mean = self.ac_net.actor(b_states)
                actor_std = torch.exp(self.ac_net.actor_log_std)
                dist = torch.distributions.Normal(actor_mean, actor_std)
                
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()
                
                values = self.ac_net.critic(b_states)
                
                # Policy Surrogate Loss
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                
                # Value MSE Loss
                critic_loss = nn.MSELoss()(values, b_returns)
                
                # Total loss & Backpropagation
                total_loss = actor_loss + 0.5 * critic_loss
                
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.ac_net.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                updates_count += 1
                
        n_up = max(updates_count, 1)
        return {
            "actor_loss": float(total_actor_loss / n_up),
            "critic_loss": float(total_critic_loss / n_up),
            "entropy": float(total_entropy / n_up)
        }

    def train(
        self,
        num_episodes: int = 10,
        auto_converge: bool = False,
        patience: int = 25,
        target_pass: bool = False,
        min_episodes: int = 15,
        max_auto_episodes: int = 300,
        on_episode_callback: Any = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Trains the agent with live per-episode streaming, automatic peak checkpointing,
        and goal-driven early stopping. Always restores self.ac_net to the absolute best weights!
        """
        from src.rl.policy_evaluator import PolicyEvaluator

        history = []
        best_reward = -float("inf")
        best_state_dict = copy.deepcopy(self.ac_net.state_dict())
        best_episode = 1
        best_metrics = {}
        best_policy_score = -float("inf")
        best_policy_state_dict = copy.deepcopy(self.ac_net.state_dict())
        best_policy_episode = 0
        best_policy_metrics = {}
        patience_counter = 0
        early_stopped = False
        
        max_eps = num_episodes if not auto_converge else max(min_episodes, min(int(max_auto_episodes), 5000))
        
        for ep in range(1, max_eps + 1):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("Training cancelled by operator")
            # Rollout metrics belong to the pre-update policy. Keep those exact
            # weights so the selected checkpoint matches the score that won.
            rollout_state_dict = copy.deepcopy(self.ac_net.state_dict())
            batch = self.collect_rollout()
            metrics = self.train_epoch(batch)
            ep_reward = float(batch["total_reward"])
            
            metrics["episode"] = ep
            metrics["total_episodes"] = max_eps
            metrics["total_reward"] = ep_reward
            metrics["auto_converge"] = auto_converge
            metrics["target_pass"] = target_pass
            metrics["action_mean"] = float(batch["actions"].mean().item())
            metrics["action_std"] = float(batch["actions"].std().item())
            
            # Real-Time Trajectory Quant Metrics
            metrics["portfolio_equity"] = float(batch.get("portfolio_equity", 10000.0 + batch["net_profit"]))
            metrics["sharpe_ratio"] = float(batch["sharpe_ratio"])
            metrics["profit_factor"] = float(batch["profit_factor"])
            metrics["max_drawdown_pct"] = float(batch["max_drawdown_pct"])
            metrics["cvar_99_pct"] = float(batch["cvar_99_pct"])
            metrics["win_rate_pct"] = float(batch["win_rate_pct"])
            metrics["net_profit"] = float(batch["net_profit"])
            metrics["return_pct"] = float(batch["return_pct"])
            
            # Checkpoint Best Policy Weights & Quant Metrics
            if ep_reward > best_reward:
                best_reward = ep_reward
                best_episode = ep
                best_state_dict = rollout_state_dict
                best_metrics = {
                    "episode": ep,
                    "reward": ep_reward,
                    "portfolio_equity": float(batch.get("portfolio_equity", 10000.0 + batch["net_profit"])),
                    "sharpe_ratio": float(batch["sharpe_ratio"]),
                    "profit_factor": float(batch["profit_factor"]),
                    "max_drawdown_pct": float(batch["max_drawdown_pct"]),
                    "cvar_99_pct": float(batch["cvar_99_pct"]),
                    "win_rate_pct": float(batch["win_rate_pct"]),
                    "net_profit": float(batch["net_profit"])
                }
                patience_counter = 0
                is_new_best = True
            else:
                patience_counter += 1
                is_new_best = False
                
            metrics["best_episode"] = best_episode
            metrics["best_reward"] = float(best_reward)
            metrics["best_metrics"] = best_metrics
            metrics["is_new_best"] = is_new_best
            metrics["patience_counter"] = patience_counter
            metrics["patience_max"] = patience
            history.append(metrics)
            
            mode_prefix = "Auto-Continuous" if (auto_converge or target_pass) else f"Ep {ep}/{max_eps}"
            print(f"[PPO Train] {mode_prefix} (Ep {ep}) | Reward: {ep_reward:.2f} (Peak: {best_reward:.2f} @ Ep {best_episode}) | Equity: ${metrics['portfolio_equity']:.2f} | Patience: {patience_counter}/{patience}")
            
            if on_episode_callback is not None:
                try:
                    on_episode_callback(metrics)
                except Exception as cb_err:
                    if "disconnected" in str(cb_err).lower() or "cancelled" in str(cb_err).lower():
                        print(f"[PPO Train] Training halted cleanly due to client disconnection.")
                        break
                    print(f"[Callback Warning] {cb_err}")

            if should_cancel is not None and should_cancel():
                raise InterruptedError("Training cancelled by operator")

            # Select checkpoints from deterministic full-history evaluation,
            # not from a noisy exploratory rollout.
            if (auto_converge or target_pass or self.has_external_evaluation) and ep >= min_episodes:
                if is_new_best or ep % 5 == 0 or ep == max_eps:
                    eval_res = PolicyEvaluator.evaluate_policy(self.evaluation_env, self.ac_net.actor)
                    policy_score = (
                        float(eval_res["return_pct"])
                        - 0.50 * float(eval_res["max_drawdown_pct"])
                        + 0.10 * float(np.clip(eval_res["sharpe_ratio"], -10.0, 10.0))
                    )
                    metrics["evaluation"] = eval_res
                    metrics["policy_score"] = policy_score
                    if policy_score > best_policy_score:
                        best_policy_score = policy_score
                        best_policy_state_dict = copy.deepcopy(self.ac_net.state_dict())
                        best_policy_episode = ep
                        best_policy_metrics = eval_res
                    if (auto_converge or target_pass) and eval_res.get("is_deployable", False):
                        print(f"\n[Auto-PPO Target Pass] Policy achieved STRONG DEPLOY (PASS) at Episode {ep}! Sharpe: {eval_res['sharpe_ratio']:.2f}, WinRate: {eval_res['win_rate_pct']:.1f}%, PF: {eval_res['profit_factor']:.2f}. Auto-stopping at optimal checkpoint.")
                        best_state_dict = copy.deepcopy(self.ac_net.state_dict())
                        best_episode = ep
                        best_reward = ep_reward
                        best_policy_state_dict = copy.deepcopy(self.ac_net.state_dict())
                        best_policy_episode = ep
                        best_policy_metrics = eval_res
                        break
                    
            # Auto-convergence early stopping condition
            if auto_converge and ep >= min_episodes:
                if patience_counter >= patience:
                    if target_pass:
                        # In Continuous Hunt Until Pass mode: Never quit abruptly!
                        # Boost exploration and continue searching seamlessly
                        with torch.no_grad():
                            for p in self.ac_net.actor.parameters():
                                p.add_(torch.randn_like(p) * 0.02)
                        patience_counter = 0
                        print(f"\n[PPO Continuous Hunt] Searching new alpha manifold at Ep {ep} without halting (Continuous Hunting Active)...")
                    else:
                        print(f"\n[Auto-PPO Early Stop] Peak reached at Episode {best_episode} (Reward: {best_reward:.2f}). Early stopping triggered after {patience} episodes without improvement.")
                        early_stopped = True
                        break
                    
        # Prefer the checkpoint that actually scored best in deterministic
        # evaluation. Fall back to best exploratory reward for fixed short runs.
        if best_policy_episode > 0:
            self.ac_net.load_state_dict(best_policy_state_dict)
            print(
                f"[PPO Checkpoint] Restored best evaluated policy from Episode {best_policy_episode} "
                f"(Score: {best_policy_score:.2f}, Sharpe: {best_policy_metrics['sharpe_ratio']:.2f})."
            )
        else:
            self.ac_net.load_state_dict(best_state_dict)
            print(f"[PPO Checkpoint] Restored Policy to Peak Weights from Episode {best_episode} (Reward: {best_reward:.2f}).")
        
        return history
