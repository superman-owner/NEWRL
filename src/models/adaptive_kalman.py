"""
Project Apeiron - Sage-Husa Adaptive Kalman Filter Engine
Dynamically estimates time-varying Process Noise Covariance (Q_t) and Measurement Noise (R_t)
based on innovation sequences with a fading memory forgetting factor.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Union, List


class SageHusaAdaptiveKalman:
    r"""
    Sage-Husa Adaptive Filter for State-Space Pairs Trading:
    Tracks state \theta_t = [\beta_t, \alpha_t]^T with time-varying adaptive noise:
      y_t = H_t \theta_t + v_t, \quad v_t \sim \mathcal{N}(0, R_t)
      \theta_t = \theta_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, Q_t)
      
    Adaptive Update Formulation (Sage & Husa, 1969):
      d_t = (1 - b) / (1 - b^{t+1}), \quad b \in [0.90, 0.999] \text{ (Forgetting Factor)}
      \nu_t = y_t - H_t \hat{\theta}_{t|t-1} \text{ (Innovation)}
      \hat{R}_t = (1 - d_t) \hat{R}_{t-1} + d_t (\nu_t^2 - H_t P_{t|t-1} H_t^T)
      \hat{Q}_t = (1 - d_t) \hat{Q}_{t-1} + d_t (K_t \nu_t \nu_t^T K_t^T + P_{t|t} - P_{t-1|t-1})
    """
    def __init__(
        self,
        initial_beta: float = 1.0,
        initial_alpha: float = 0.0,
        initial_r: float = 1e-3,
        initial_q: float = 1e-5,
        forgetting_factor: float = 0.98,
        min_r: float = 1e-6,
        min_q: float = 1e-7
    ):
        self.state = np.array([initial_beta, initial_alpha], dtype=float)
        self.P = np.eye(2) * 1.0
        
        self.R = float(initial_r)
        self.Q = np.eye(2) * float(initial_q)
        
        self.b = float(np.clip(forgetting_factor, 0.90, 0.999))
        self.min_r = float(min_r)
        self.min_q = float(min_q)
        self.step_count = 0

    def step(self, x_t: float, y_t: float) -> Tuple[float, float, float]:
        """
        Processes single zero-lookahead observation:
        y_t = \beta_t * x_t + \alpha_t + \epsilon_t
        
        Returns:
        - beta_t: Dynamic Hedge Ratio
        - alpha_t: Dynamic Intercept
        - spread_t: Residual Spread (y_t - \hat{y}_t)
        """
        self.step_count += 1
        t = self.step_count
        d_t = (1.0 - self.b) / (1.0 - (self.b ** (t + 1)))
        
        # 1. Prediction Step
        theta_prior = self.state.copy()
        P_prior = self.P + self.Q
        
        # 2. Measurement Model
        H = np.array([x_t, 1.0], dtype=float)
        y_pred = float(np.dot(H, theta_prior))
        
        # Innovation (Residual)
        innovation = float(y_t - y_pred)
        
        # Innovation Covariance
        S = float(H @ P_prior @ H.T + self.R)
        S = max(S, 1e-8)
        
        # Kalman Gain
        K = (P_prior @ H.T) / S
        
        # 3. State Update Step
        self.state = theta_prior + K * innovation
        P_post = (np.eye(2) - np.outer(K, H)) @ P_prior
        self.P = P_post
        
        # 4. Sage-Husa Adaptive Noise Estimation
        # Adaptive R update
        r_update = (innovation ** 2) - float(H @ P_prior @ H.T)
        self.R = float(max((1.0 - d_t) * self.R + d_t * r_update, self.min_r))
        
        # Adaptive Q update
        q_update = np.outer(K * innovation, K * innovation) + P_post - P_prior
        # Enforce positive semi-definiteness on Q
        q_diag = np.maximum(np.diag(q_update), self.min_q)
        self.Q = (1.0 - d_t) * self.Q + d_t * np.diag(q_diag)
        for i in range(2):
            self.Q[i, i] = max(self.Q[i, i], self.min_q)
            
        beta_t = float(self.state[0])
        alpha_t = float(self.state[1])
        spread_t = float(y_t - (beta_t * x_t + alpha_t))
        
        return beta_t, alpha_t, spread_t

    def filter_series(
        self,
        x_series: Union[pd.Series, np.ndarray],
        y_series: Union[pd.Series, np.ndarray]
    ) -> pd.DataFrame:
        """
        Runs Sage-Husa adaptive filter across entire historical series.
        """
        x_vals = np.asarray(x_series, dtype=float).flatten()
        y_vals = np.asarray(y_series, dtype=float).flatten()
        n = len(x_vals)
        
        betas = np.zeros(n)
        alphas = np.zeros(n)
        spreads = np.zeros(n)
        r_history = np.zeros(n)
        q_beta_history = np.zeros(n)
        
        for i in range(n):
            b, a, s = self.step(x_vals[i], y_vals[i])
            betas[i] = b
            alphas[i] = a
            spreads[i] = s
            r_history[i] = self.R
            q_beta_history[i] = self.Q[0, 0]
            
        idx = x_series.index if isinstance(x_series, pd.Series) else pd.RangeIndex(n)
        return pd.DataFrame({
            "adaptive_beta": betas,
            "adaptive_alpha": alphas,
            "adaptive_spread": spreads,
            "measurement_noise_r": r_history,
            "process_noise_q_beta": q_beta_history
        }, index=idx)
