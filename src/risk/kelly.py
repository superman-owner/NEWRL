"""
Project Apeiron - Fractional Kelly Criterion Engine
Calculates mathematically optimal position sizing and leverage for compounding wealth
with safety caps and regime-modulated risk fractions.
"""

import numpy as np
import pandas as pd
from typing import Optional, Union, Dict


class ContinuousKellySizer:
    r"""
    Continuous-time Kelly Criterion:
      f* = \lambda * (\mu - r_f) / \sigma^2
      
    where:
    - \mu: Expected annualized return
    - r_f: Risk-free rate
    - \sigma^2: Annualized return variance
    - \lambda: Safety fraction (e.g. 0.5 for Half-Kelly, 0.25 for Quarter-Kelly)
    """
    def __init__(
        self,
        default_lambda: float = 0.5,
        max_leverage: float = 2.0,
        risk_free_rate: float = 0.02
    ):
        self.default_lambda = float(np.clip(default_lambda, 0.01, 1.0))
        self.max_leverage = float(max_leverage)
        self.rf = float(risk_free_rate)

    def compute_fraction(
        self,
        expected_return: float,
        volatility: float,
        lambda_fraction: Optional[float] = None
    ) -> float:
        """
        Computes optimal allocation weight / leverage factor f*.
        """
        lam = lambda_fraction if lambda_fraction is not None else self.default_lambda
        lam = float(np.clip(lam, 0.0, 1.0))
        
        var = max(float(volatility) ** 2, 1e-6)
        excess_ret = float(expected_return) - self.rf
        
        # Raw Kelly optimal leverage
        raw_kelly = excess_ret / var
        
        # Fractional scaling & safety bounding
        scaled_kelly = lam * raw_kelly
        constrained_kelly = float(np.clip(scaled_kelly, -self.max_leverage, self.max_leverage))
        
        return constrained_kelly

    def compute_rolling_kelly(
        self,
        returns: pd.Series,
        window: int = 60,
        lambda_fraction: Optional[float] = None
    ) -> pd.Series:
        """
        Computes rolling zero-lookahead Kelly sizing based on trailing empirical return and vol.
        """
        lam = lambda_fraction if lambda_fraction is not None else self.default_lambda
        
        # Annualized rolling metrics
        rolling_ret = returns.rolling(window=window).mean() * 252.0
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252.0)
        
        kelly_series = []
        for r, v in zip(rolling_ret, rolling_vol):
            if np.isnan(r) or np.isnan(v) or v <= 1e-4:
                kelly_series.append(0.0)
            else:
                k = self.compute_fraction(r, v, lambda_fraction=lam)
                kelly_series.append(k)
                
        return pd.Series(kelly_series, index=returns.index)


class DiscreteKellySizer:
    r"""
    Discrete-outcome Kelly Criterion (Win/Loss Bet Sizing):
      f* = \lambda * [ p - (1 - p) / b ]
      
    where:
    - p: Win rate probability (0 < p < 1)
    - b: Win / Loss payoff ratio (Average Win / Average Loss)
    - \lambda: Safety fraction (Half-Kelly = 0.5)
    """
    def __init__(
        self,
        default_lambda: float = 0.5,
        max_bet_fraction: float = 0.25
    ):
        self.default_lambda = float(np.clip(default_lambda, 0.01, 1.0))
        self.max_bet = float(max_bet_fraction)

    def compute_fraction(
        self,
        win_rate: float,
        win_loss_ratio: float,
        lambda_fraction: Optional[float] = None
    ) -> float:
        """
        Computes discrete bet fraction per trade.
        """
        lam = lambda_fraction if lambda_fraction is not None else self.default_lambda
        p = float(np.clip(win_rate, 0.0, 1.0))
        b = max(float(win_loss_ratio), 1e-4)
        
        q = 1.0 - p
        edge = p - (q / b)
        
        if edge <= 0.0:
            return 0.0
            
        raw_bet = edge
        scaled_bet = lam * raw_bet
        return float(np.clip(scaled_bet, 0.0, self.max_bet))


class RegimeAdjustedKelly:
    r"""
    Dynamically modulates Kelly fraction \lambda based on HMM Meta-Regime probabilities:
    - Bull (State 0): High conviction -> Full Half-Kelly (\lambda = 0.50)
    - Chop (State 1): Moderate conviction -> (\lambda = 0.35)
    - Bear (State 2): Defensive -> (\lambda = 0.10 or 0.0)
    """
    def __init__(
        self,
        base_lambda: float = 0.5,
        regime_weights: Optional[Dict[int, float]] = None
    ):
        self.base_lambda = base_lambda
        # Default safety weights: State 0 (Bull): 1.0, State 2 (Chop): 0.7, State 1 (Bear): 0.2
        self.regime_weights = regime_weights or {
            0: 1.0,   # Bull
            1: 0.2,   # Bear
            2: 0.7    # Chop
        }

    def compute_regime_lambda(self, regime_probs: np.ndarray) -> float:
        """
        Computes dynamic lambda from current state probability vector.
        """
        probs = np.asarray(regime_probs, dtype=float).flatten()
        scale = 0.0
        for state_idx, prob in enumerate(probs):
            weight = self.regime_weights.get(state_idx, 0.5)
            scale += prob * weight
            
        dynamic_lam = self.base_lambda * scale
        return float(np.clip(dynamic_lam, 0.02, self.base_lambda))
