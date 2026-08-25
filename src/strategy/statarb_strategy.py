"""
Project Apeiron - Statistical Arbitrage (Pairs Trading) Strategy
Combines Dynamic Kalman Beta, Ornstein-Uhlenbeck Z-Scores, and HMM Regime Conditioning.
Includes Entry-Beta Latching and Rebalancing Bands to minimize frictional turnover.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict


class RegimeConditionedStatArbStrategy:
    """
    StatArb Pairs Trading Strategy with Meta-Regime Modulation:
    - Dynamic Hedge Ratio via Kalman Filter
    - Entry/Exit/Stop triggers via Ornstein-Uhlenbeck Z-Scores
    - Position Sizing modulated by HMM Regime Probabilities (Boost in Chop, Shield in Trend)
    - Strict 1-bar execution lag to eliminate Lookahead Bias
    - Entry-Beta Latching to eliminate unnecessary continuous rebalancing drag
    """
    def __init__(
        self,
        entry_z: float = 1.75,
        exit_z: float = 0.0,
        stop_z: float = 3.5,
        max_half_life: float = 30.0,
        chop_boost: float = 1.3,
        trend_penalty: float = 0.2,
        max_gross_leverage: float = 1.5,
        latch_beta_at_entry: bool = True
    ):
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.max_half_life = max_half_life
        self.chop_boost = chop_boost
        self.trend_penalty = trend_penalty
        self.max_gross_leverage = max_gross_leverage
        self.latch_beta_at_entry = latch_beta_at_entry

    def generate_signals(
        self,
        df_pair: pd.DataFrame,
        regime_probs: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        Generates pair trading positions for Asset Y and Asset X.
        
        Expected columns in df_pair:
        - 'kalman_beta': Dynamic hedge ratio
        - 'ou_zscore': OU dimensionless Z-score
        - 'ou_half_life': Estimated reversion half-life
        - 'ou_is_reverting': Boolean flag for stationary mean-reversion
        """
        data = df_pair.copy()
        n = len(data)
        
        z_scores = data["ou_zscore"].fillna(0.0).values
        half_lives = data["ou_half_life"].fillna(999.0).values
        is_reverting = data["ou_is_reverting"].fillna(False).values
        betas = data["kalman_beta"].fillna(1.0).values
        
        # 1. State Machine for Spread Trading Signals & Beta Latching
        # +1: Long Spread (Long Y, Short beta*X)
        # -1: Short Spread (Short Y, Long beta*X)
        #  0: Flat
        raw_spread_pos = np.zeros(n)
        active_betas = np.zeros(n)
        
        current_pos = 0.0
        current_beta = betas[0]
        
        for t in range(n):
            z = z_scores[t]
            hl = half_lives[t]
            rev = is_reverting[t]
            
            # If flat: check entry
            if current_pos == 0.0:
                if rev and (hl <= self.max_half_life):
                    if z <= -self.entry_z:
                        current_pos = 1.0   # Long spread (Underpriced Y vs X)
                        current_beta = betas[t] if self.latch_beta_at_entry else betas[t]
                    elif z >= self.entry_z:
                        current_pos = -1.0  # Short spread (Overpriced Y vs X)
                        current_beta = betas[t] if self.latch_beta_at_entry else betas[t]
            # If Long spread (+1): check exit or stop
            elif current_pos > 0.0:
                if z >= -self.exit_z:
                    current_pos = 0.0       # Reached equilibrium mean
                elif z <= -self.stop_z:
                    current_pos = 0.0       # Stop-loss (Cointegration breakdown)
                elif not self.latch_beta_at_entry:
                    current_beta = betas[t]
            # If Short spread (-1): check exit or stop
            elif current_pos < 0.0:
                if z <= self.exit_z:
                    current_pos = 0.0       # Reached equilibrium mean
                elif z >= self.stop_z:
                    current_pos = 0.0       # Stop-loss (Cointegration breakdown)
                elif not self.latch_beta_at_entry:
                    current_beta = betas[t]
                    
            raw_spread_pos[t] = current_pos
            active_betas[t] = current_beta
            
        data["raw_spread_signal"] = raw_spread_pos
        data["active_hedge_beta"] = active_betas
        
        # 2. Meta-Regime Modulation
        if regime_probs is not None and len(regime_probs) == n:
            p_bull = regime_probs[:, 0]
            p_bear = regime_probs[:, 1]
            p_chop = regime_probs[:, 2] if regime_probs.shape[1] > 2 else np.zeros(n)
            
            # High chop prob -> higher allocation, High trend prob -> lower allocation
            regime_scaler = (p_chop * self.chop_boost) + ((p_bull + p_bear) * self.trend_penalty)
            regime_scaler = np.clip(regime_scaler, 0.0, self.chop_boost)
        else:
            regime_scaler = np.ones(n)
            
        data["regime_scaler"] = regime_scaler
        
        # 3. Calculate 2-Leg Weights (Asset Y and Asset X)
        target_weight_y = raw_spread_pos * regime_scaler
        # Delta-neutral hedge on asset X: w_X = -w_Y * active_beta
        target_weight_x = -target_weight_y * active_betas
        
        # Gross exposure clipping
        gross_exposure = np.abs(target_weight_y) + np.abs(target_weight_x)
        scaling = np.where(gross_exposure > self.max_gross_leverage, self.max_gross_leverage / (gross_exposure + 1e-6), 1.0)
        
        target_weight_y *= scaling
        target_weight_x *= scaling
        
        data["target_weight_y"] = target_weight_y
        data["target_weight_x"] = target_weight_x
        
        # 4. Strict 1-Bar Execution Lag (Zero Lookahead)
        data["position_y"] = pd.Series(target_weight_y, index=data.index).shift(1).fillna(0.0)
        data["position_x"] = pd.Series(target_weight_x, index=data.index).shift(1).fillna(0.0)
        
        return data
