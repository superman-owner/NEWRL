"""
Project Apeiron - Kalman Filter Dynamic Hedge Ratio Estimator
Implements real-time State-Space recursive tracking of Dynamic Beta and Intercept for Cointegrated Pairs.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict


class KalmanHedgeRatioEstimator:
    """
    2-Dimensional State-Space Estimator for Pair Trading:
    State equation:      \theta_t = \theta_{t-1} + w_t,    w_t ~ N(0, Q)
    Measurement equation: y_t = H_t \theta_t + v_t,        v_t ~ N(0, R)
    
    where:
    - \theta_t = [\beta_t, \alpha_t]^T (Hedge ratio and Alpha spread intercept)
    - H_t = [x_t, 1.0]
    - y_t = Price of Dependent Asset (Asset Y)
    - x_t = Price of Independent Asset (Asset X)
    """
    def __init__(
        self,
        delta_q: float = 1e-4,       # Process noise scaling for hedge ratio drift
        alpha_q: float = 1e-3,       # Process noise scaling for intercept drift
        r_noise: float = 1e-2,       # Measurement noise variance R
        initial_beta: float = 1.0,
        initial_alpha: float = 0.0,
        initial_cov: float = 1.0
    ):
        self.delta_q = delta_q
        self.alpha_q = alpha_q
        self.r_noise = r_noise
        
        # State vector: [beta, alpha]^T
        self.state = np.array([initial_beta, initial_alpha], dtype=float)
        
        # State estimation covariance matrix P (2x2)
        self.P = np.eye(2, dtype=float) * initial_cov
        
        # Process noise covariance matrix Q (2x2)
        self.Q = np.diag([self.delta_q, self.alpha_q])
        
        # Measurement noise variance R (scalar)
        self.R = float(self.r_noise)

    def update(self, x_t: float, y_t: float) -> Dict[str, float]:
        """
        Processes single bar (x_t, y_t) in real-time (Zero-Lookahead):
        Returns current estimated beta, alpha, predicted y, innovation spread e_t, and variance.
        """
        # 1. State Prediction
        # \theta_{t|t-1} = \theta_{t-1|t-1}
        theta_pred = self.state.copy()
        P_pred = self.P + self.Q
        
        # 2. Measurement Prediction & Innovation
        H = np.array([float(x_t), 1.0], dtype=float)  # Shape: (2,)
        y_pred = float(np.dot(H, theta_pred))
        e_t = float(y_t - y_pred)   # Innovation error (Pre-fit spread)
        
        # Innovation variance: F_t = H P_{t|t-1} H^T + R
        F_t = float(H @ P_pred @ H + self.R)
        F_t = max(F_t, 1e-8)
        
        # 3. Kalman Gain: K_t = P_{t|t-1} H^T / F_t (Shape: 2,)
        K = (P_pred @ H) / F_t
        
        # 4. State Update: \theta_{t|t} = \theta_{t|t-1} + K * e_t
        self.state = theta_pred + (K * e_t)
        
        # 5. Covariance Update: P = (I - K H) P_pred = P_pred - K * (H @ P_pred)
        self.P = P_pred - np.outer(K, H @ P_pred)
        
        beta_t = float(self.state[0])
        alpha_t = float(self.state[1])
        post_spread = float(y_t - (beta_t * x_t + alpha_t))
        
        return {
            "beta": beta_t,
            "alpha": alpha_t,
            "spread": post_spread,
            "innovation": e_t,
            "spread_std": float(np.sqrt(F_t))
        }

    def filter_series(
        self,
        x_series: np.ndarray,
        y_series: np.ndarray
    ) -> pd.DataFrame:
        """
        Filters complete time series with zero lookahead (strict forward recursion).
        """
        x_vals = np.asarray(x_series, dtype=float).flatten()
        y_vals = np.asarray(y_series, dtype=float).flatten()
        n = len(x_vals)
        
        betas = np.zeros(n)
        alphas = np.zeros(n)
        spreads = np.zeros(n)
        spread_stds = np.zeros(n)
        innovations = np.zeros(n)
        
        for t in range(n):
            res = self.update(x_vals[t], y_vals[t])
            betas[t] = res["beta"]
            alphas[t] = res["alpha"]
            spreads[t] = res["spread"]
            spread_stds[t] = res["spread_std"]
            innovations[t] = res["innovation"]
            
        df_kalman = pd.DataFrame({
            "kalman_beta": betas,
            "kalman_alpha": alphas,
            "kalman_spread": spreads,
            "kalman_spread_std": spread_stds,
            "kalman_innovation": innovations
        })
        
        return df_kalman
