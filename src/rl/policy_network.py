"""
Project Apeiron - Deep Policy & Actor-Critic Neural Network Architecture
Implements PyTorch Continuous Actor-Critic with LayerNorm and Tanh Action Bounding,
specifically designed for zero-latency ONNX runtime export.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class ApeironActorDeployable(nn.Module):
    """
    Inference & Deployable Policy Network (Pure Actor):
    Target for ONNX compilation: maps 12-dim state vector -> deterministic optimal action [-1.0, 1.0].
    """
    def __init__(self, state_dim: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),  # Swish activation for smooth gradient flow
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()   # Action bounded in [-1.0, 1.0]
        )
        # Begin close to a neutral position. A random final-layer bias can make
        # the first policy almost permanently long or short before PPO sees data.
        nn.init.uniform_(self.net[-2].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ApeironActorCriticNetwork(nn.Module):
    """
    Complete Training Architecture:
    Actor: Outputs Gaussian action distribution (mean, log_std).
    Critic: Outputs scalar State-Value baseline V(s_t).
    """
    def __init__(self, state_dim: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.actor = ApeironActorDeployable(state_dim=state_dim, hidden_dim=hidden_dim)
        self.actor_log_std = nn.Parameter(torch.ones(1) * -0.5)
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def get_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples an action during training rollout:
        Returns: action, log_prob, value
        """
        mean = self.actor(state)
        std = torch.exp(self.actor_log_std)
        dist = torch.distributions.Normal(mean, std)
        
        action = dist.sample()
        action_clamped = torch.clamp(action, -1.0, 1.0)
        # PPO must store the probability of the action actually sent to the env.
        # Using the unclamped sample here makes the old/new probability ratio wrong.
        log_prob = dist.log_prob(action_clamped).sum(dim=-1, keepdim=True)
        value = self.critic(state)
        
        return action_clamped, log_prob, value

    def evaluate_action(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates actions during PPO gradient update:
        Returns: log_prob, entropy, value
        """
        mean = self.actor(state)
        std = torch.exp(self.actor_log_std)
        dist = torch.distributions.Normal(mean, std)
        
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        value = self.critic(state)
        
        return log_prob, entropy, value
