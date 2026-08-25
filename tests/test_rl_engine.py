"""
Unit Tests for Project Apeiron - Reinforcement Learning Engine & ONNX Exporter
"""

import os
import unittest
import numpy as np
import torch
from unittest.mock import patch

from src.rl.apeiron_gym_env import ApeironTradingEnv
from src.rl.policy_network import ApeironActorDeployable, ApeironActorCriticNetwork
from src.rl.ppo_trainer import PPOTrainer
from src.rl.onnx_exporter import ApeironONNXExporter
from src.rl.policy_evaluator import PolicyEvaluator


class TestApeironRLEngine(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        n = 150
        self.price_y = 2000.0 * np.cumprod(1.0 + np.random.normal(0.0001, 0.005, n))
        self.price_x = 0.65 * np.cumprod(1.0 + np.random.normal(0.0001, 0.004, n))

    def test_01_environment_lifecycle(self):
        env = ApeironTradingEnv(
            price_y=self.price_y,
            price_x=self.price_x,
            window_size=20
        )
        state = env.reset()
        self.assertEqual(len(state), 12)
        self.assertIsInstance(state, np.ndarray)
        
        # Step with Long action (+0.8)
        next_state, reward, done, info = env.step(0.8)
        self.assertEqual(len(next_state), 12)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertIn("equity", info)
        self.assertIn("net_return", info)
        self.assertAlmostEqual(info["weight"], 0.8, places=4)

    def test_02_policy_network_forward_and_eval(self):
        actor_critic = ApeironActorCriticNetwork(state_dim=12, hidden_dim=32)
        dummy_state = torch.randn(4, 12)
        
        # Get Action
        action, log_prob, value = actor_critic.get_action(dummy_state)
        self.assertEqual(action.shape, (4, 1))
        self.assertEqual(log_prob.shape, (4, 1))
        self.assertEqual(value.shape, (4, 1))
        self.assertTrue(torch.all(action >= -1.0) and torch.all(action <= 1.0))
        
        # Evaluate Action
        eval_log_prob, entropy, eval_val = actor_critic.evaluate_action(dummy_state, action)
        self.assertEqual(eval_log_prob.shape, (4, 1))
        self.assertEqual(entropy.shape, (4, 1))
        self.assertEqual(eval_val.shape, (4, 1))

    def test_03_ppo_trainer_rollout_and_step(self):
        env = ApeironTradingEnv(
            price_y=self.price_y,
            price_x=self.price_x,
            window_size=20
        )
        trainer = PPOTrainer(env=env, hidden_dim=32, ppo_epochs=2, batch_size=32)
        batch = trainer.collect_rollout(max_steps=50)
        
        self.assertIn("states", batch)
        self.assertIn("actions", batch)
        self.assertIn("advantages", batch)
        self.assertGreater(len(batch["states"]), 0)
        
        metrics = trainer.train_epoch(batch)
        self.assertIn("actor_loss", metrics)
        self.assertIn("critic_loss", metrics)

    def test_04_onnx_export_and_numerical_parity(self):
        actor = ApeironActorDeployable(state_dim=12, hidden_dim=32)
        exporter = ApeironONNXExporter()
        
        result = exporter.export_actor_to_onnx(
            actor_model=actor,
            model_name="test_apeiron_rl_policy.onnx"
        )
        
        self.assertTrue(result["success"])
        self.assertTrue(os.path.exists(result["export_path"]))
        self.assertTrue(result["is_parity_valid"])
        self.assertLess(result["max_numerical_diff"], 1e-4)
        self.assertLess(result["avg_latency_ms"], 5.0)  # Sub-5ms inference guarantee

    def test_05_evaluator_returns_deployment_gate(self):
        env = ApeironTradingEnv(
            price_y=self.price_y,
            price_x=self.price_x,
            window_size=20,
            periods_per_year=252 * 24,
        )
        actor = ApeironActorDeployable(state_dim=12, hidden_dim=32)
        result = PolicyEvaluator.evaluate_policy(env, actor)

        self.assertIn("is_deployable", result)
        self.assertIsInstance(result["is_deployable"], bool)
        self.assertEqual(result["periods_per_year"], 252 * 24)

    def test_06_target_pass_stops_instead_of_hunting_forever(self):
        env = ApeironTradingEnv(price_y=self.price_y, window_size=20)
        trainer = PPOTrainer(env=env, hidden_dim=16, ppo_epochs=1, batch_size=16)
        fake_batch = {
            "actions": torch.zeros((2, 1)),
            "total_reward": 1.0,
            "portfolio_equity": 10100.0,
            "sharpe_ratio": 1.5,
            "profit_factor": 1.2,
            "max_drawdown_pct": 2.0,
            "cvar_99_pct": -0.2,
            "win_rate_pct": 52.0,
            "net_profit": 100.0,
            "return_pct": 1.0,
        }
        passing_eval = {
            "is_deployable": True,
            "sharpe_ratio": 1.5,
            "win_rate_pct": 52.0,
            "profit_factor": 1.2,
            "return_pct": 1.0,
            "max_drawdown_pct": 2.0,
        }

        with patch.object(trainer, "collect_rollout", return_value=fake_batch), \
             patch.object(trainer, "train_epoch", return_value={"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}), \
             patch.object(PolicyEvaluator, "evaluate_policy", return_value=passing_eval):
            history = trainer.train(
                num_episodes=5000,
                auto_converge=True,
                target_pass=True,
                min_episodes=1,
                max_auto_episodes=3,
            )

        self.assertEqual(len(history), 1)

    def test_07_fixed_training_does_not_stop_on_in_sample_pass(self):
        env = ApeironTradingEnv(price_y=self.price_y, window_size=20)
        trainer = PPOTrainer(env=env, evaluation_env=env, hidden_dim=16, ppo_epochs=1, batch_size=16)
        fake_batch = {
            "actions": torch.zeros((2, 1)), "total_reward": 1.0,
            "portfolio_equity": 10100.0, "sharpe_ratio": 1.5,
            "profit_factor": 1.2, "max_drawdown_pct": 2.0,
            "cvar_99_pct": -0.2, "win_rate_pct": 52.0,
            "net_profit": 100.0, "return_pct": 1.0,
        }
        passing_eval = {
            "is_deployable": True, "sharpe_ratio": 1.5,
            "win_rate_pct": 52.0, "profit_factor": 1.2,
            "return_pct": 1.0, "max_drawdown_pct": 2.0,
        }
        with patch.object(trainer, "collect_rollout", return_value=fake_batch), \
             patch.object(trainer, "train_epoch", return_value={"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}), \
             patch.object(PolicyEvaluator, "evaluate_policy", return_value=passing_eval):
            history = trainer.train(num_episodes=3, min_episodes=1)

        self.assertEqual(len(history), 3)


if __name__ == "__main__":
    unittest.main()
