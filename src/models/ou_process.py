"""
Project Apeiron - Ornstein-Uhlenbeck (OU) Stochastic Process Engine
Estimates continuous mean-reversion parameters:
  dS_t = \theta (\mu - S_t) dt + \sigma dW_t
Calculates analytical Half-Life (\tau_{1/2}), Equilibrium Variance, and Rolling Dimensionless Z-Scores.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


class OrnsteinUhlenbeckEstimator:
    """
    Fits continuous-time Ornstein-Uhlenbeck (OU) process via exact discrete AR(1) maximum likelihood:
      S_t = a * S_{t-1} + b + \eta_t
    
    Parameters:
    - theta: Rate of mean reversion (\theta > 0)
    - mu: Long-term equilibrium mean
    - sigma: Volatility of the stochastic shock
    - half_life: Expected time for deviation to halve (\tau_{1/2} = ln(2) / \theta)
    - eq_std: Long-term asymptotic standard deviation (\sigma / \sqrt{2 \theta})
    """
    def __init__(self, dt: float = 1.0):
        self.dt = dt
        self.theta: float = 0.0
        self.mu: float = 0.0
        self.sigma: float = 0.0
        self.half_life: float = np.inf
        self.eq_std: float = 0.0
        self.is_valid: bool = False

    def fit(self, series: np.ndarray) -> "OrnsteinUhlenbeckEstimator":
        """
        Estimates OU parameters from 1D spread time series.
        """
        s = np.asarray(series, dtype=float).flatten()
        n = len(s)
        if n < 10:
            self.is_valid = False
            return self
            
        s_prev = s[:-1]
        s_curr = s[1:]
        
        # OLS regression: s_curr = a * s_prev + b + \eta
        X = np.column_stack([s_prev, np.ones(n - 1)])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, s_curr, rcond=None)
            a = float(coeffs[0])
            b = float(coeffs[1])
            residuals = s_curr - (a * s_prev + b)
            sigma_eta = float(np.std(residuals, ddof=2))
        except Exception:
            self.is_valid = False
            return self
            
        # Check mean-reversion validity (0 < a < 1)
        if 0.001 < a < 0.999:
            self.theta = float(-np.log(a) / self.dt)
            self.mu = float(b / (1.0 - a))
            # sigma = sigma_eta * sqrt( -2 * ln(a) / ( (1 - a^2) * dt ) )
            self.sigma = float(sigma_eta * np.sqrt(-2.0 * np.log(a) / ((1.0 - a**2) * self.dt)))
            self.half_life = float(np.log(2.0) / self.theta)
            self.eq_std = float(sigma_eta / np.sqrt(1.0 - a**2))
            self.is_valid = True
        else:
            # Fallback for non-mean reverting periods
            self.theta = 1e-4
            self.mu = float(np.mean(s))
            self.sigma = float(np.std(s))
            self.half_life = 999.0
            self.eq_std = float(np.std(s) + 1e-6)
            self.is_valid = False
            
        return self

    def compute_zscore(self, current_spread: float) -> float:
        """
        Calculates instantaneous dimensionless Z-score relative to OU equilibrium:
          Z = (S - \mu) / \sigma_{eq}
        """
        denom = max(self.eq_std, 1e-6)
        return float((current_spread - self.mu) / denom)

    def to_dict(self) -> Dict[str, float]:
        return {
            "theta": self.theta,
            "mu": self.mu,
            "sigma": self.sigma,
            "half_life": self.half_life,
            "eq_std": self.eq_std,
            "is_valid": self.is_valid
        }


def compute_rolling_ou_features(
    spread_series: pd.Series,
    window: int = 60,
    dt: float = 1.0
) -> pd.DataFrame:
    """
    Computes rolling zero-lookahead OU process parameters across time.
    At bar t, uses only information from [t - window : t].
    """
    values = spread_series.values
    n = len(values)
    
    thetas = np.full(n, np.nan)
    mus = np.full(n, np.nan)
    sigmas = np.full(n, np.nan)
    half_lives = np.full(n, np.nan)
    eq_stds = np.full(n, np.nan)
    z_scores = np.full(n, np.nan)
    is_reverting = np.zeros(n, dtype=bool)
    
    estimator = OrnsteinUhlenbeckEstimator(dt=dt)
    
    for t in range(window, n):
        window_data = values[t - window : t]
        estimator.fit(window_data)
        
        thetas[t] = estimator.theta
        mus[t] = estimator.mu
        sigmas[t] = estimator.sigma
        half_lives[t] = estimator.half_life
        eq_stds[t] = estimator.eq_std
        z_scores[t] = estimator.compute_zscore(values[t])
        is_reverting[t] = estimator.is_valid
        
    df_ou = pd.DataFrame({
        "ou_theta": thetas,
        "ou_mu": mus,
        "ou_sigma": sigmas,
        "ou_half_life": half_lives,
        "ou_eq_std": eq_stds,
        "ou_zscore": z_scores,
        "ou_is_reverting": is_reverting
    }, index=spread_series.index)
    
    return df_ou
