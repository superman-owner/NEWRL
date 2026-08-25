"""
Project Apeiron - Dynamic Regime Allocation Strategy
Computes dynamic risk weights and position sizing based on real-time regime probabilities.
"""

import numpy as np
import pandas as pd


class DynamicRegimeStrategy:
    def __init__(
        self,
        allow_short: bool = False,
        vol_target: float = 0.15,
        enable_vol_targeting: bool = True
    ):
        self.allow_short = allow_short
        self.vol_target = vol_target
        self.enable_vol_targeting = enable_vol_targeting

    def generate_positions(
        self,
        df: pd.DataFrame,
        regime_probs: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculates position weight per bar:
        - Bull Regime (State 0): High exposure (1.0x)
        - Bear Regime (State 1): Zero exposure (0.0x) or Short (-0.5x)
        - Chop Regime (State 2): Low defensive exposure (0.2x)
        
        Applies 1-bar execution lag to eliminate lookahead bias completely.
        """
        data = df.copy()
        
        p_bull = regime_probs[:, 0]
        p_bear = regime_probs[:, 1]
        p_chop = regime_probs[:, 2] if regime_probs.shape[1] > 2 else np.zeros_like(p_bull)
        
        # Base weight formula
        bear_weight = -0.5 if self.allow_short else 0.0
        raw_weight = (p_bull * 1.0) + (p_chop * 0.2) + (p_bear * bear_weight)
        
        # Volatility targeting scaler
        if self.enable_vol_targeting and "realized_vol" in data.columns:
            realized_vol = np.clip(data["realized_vol"].values, 0.05, 0.80)
            vol_scaler = np.clip(self.vol_target / realized_vol, 0.2, 1.5)
            adjusted_weight = raw_weight * vol_scaler
        else:
            adjusted_weight = raw_weight
            
        data["p_bull"] = p_bull
        data["p_bear"] = p_bear
        data["p_chop"] = p_chop
        data["raw_weight"] = raw_weight
        
        # CRITICAL: 1-bar lag for realistic execution (trade generated at t is executed at t+1)
        data["position_weight"] = pd.Series(adjusted_weight, index=data.index).shift(1).fillna(0.0)
        
        return data
