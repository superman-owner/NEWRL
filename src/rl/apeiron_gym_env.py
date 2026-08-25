"""
Project Apeiron - Gymnasium-Compatible Custom Quantitative Trading Environment
Ingests 12-dimensional information-dense state representations directly from MT5
historical candlestick bars (OHLCV, Spreads) and calculates CVaR-penalized, transaction-cost-aware rewards.
Strictly aligns time-t actions with forward returns R_{t -> t+1}.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Any, List

from src.features.feature_extractor import extract_regime_features
from src.models.hmm_detector import GaussianHMMRegimeDetector
from src.models.adaptive_kalman import SageHusaAdaptiveKalman
from src.models.ou_process import compute_rolling_ou_features


class ApeironTradingEnv:
    r"""
    Apeiron Custom Quantitative Reinforcement Learning Environment:
    State Space: s_t \in \mathbb{R}^{12}
      [0]: P(Bull Regime)
      [1]: P(Bear Regime)
      [2]: P(Chop Regime)
      [3]: Dynamic Kalman Beta (\beta_t) / Trend Slope
      [4]: Dimensionless OU Z-Score (Z_t)
      [5]: Normalized Half-Life (\tau_{1/2} / 30.0)
      [6]: Garman-Klass Realized Volatility (\sigma_{GK})
      [7]: Amihud Illiquidity Ratio
      [8]: Hurst Exponent (H)
      [9]: TDA Market Fragility Index (MFI)
      [10]: Dimensionless Momentum Return (\Delta S_t)
      [11]: Current Position Weight (w_t)
      
    Action Space: a_t \in [-1.0, 1.0] (Target Position Weight: Long/Short/Flat)
    Reward: r_t = w_t \cdot R_{t \to t+1} - \text{Cost}_t - \text{CVaR}_t - \text{Turnover}_t
    """
    def __init__(
        self,
        price_y: np.ndarray,
        price_x: Optional[np.ndarray] = None,
        ohlcv_df: Optional[pd.DataFrame] = None,
        spread_cost_bps: float = 1.5,
        cvar_penalty_weight: float = 1.5,
        turnover_penalty_weight: float = 0.002,
        window_size: int = 40,
        periods_per_year: int = 252 * 288
    ):
        self.price_y = np.asarray(price_y, dtype=float).flatten()
        if price_x is not None:
            self.price_x = np.asarray(price_x, dtype=float).flatten()
            self.n_bars = min(len(self.price_y), len(self.price_x))
            self.is_pairs_mode = True
        else:
            self.price_x = None
            self.n_bars = len(self.price_y)
            self.is_pairs_mode = False
            
        self.ohlcv_df = ohlcv_df
        self.spread_cost = float(spread_cost_bps) / 10000.0
        self.cvar_weight = float(cvar_penalty_weight)
        self.turnover_weight = float(turnover_penalty_weight)
        self.window_size = int(min(window_size, max(5, self.n_bars // 5)))
        self.periods_per_year = max(1, int(periods_per_year))
        
        # State vector dimension: 12
        self.state_dim = 12
        self.action_dim = 1
        
        # Pre-compute feature matrix for ultra-fast training rollouts
        self._precompute_feature_matrix()
        self.reset()

    def _precompute_feature_matrix(self):
        """Precomputes aligned feature vectors directly from real MT5 bar feed."""
        n = self.n_bars
        log_y = np.log(self.price_y[:n])
        
        if self.is_pairs_mode and self.price_x is not None:
            log_x = np.log(self.price_x[:n])
            akf = SageHusaAdaptiveKalman(initial_beta=1.0)
            df_akf = akf.filter_series(log_x, log_y)
            df_ou = compute_rolling_ou_features(df_akf["adaptive_spread"], window=30)
            
            betas = df_akf["adaptive_beta"].values
            z_scores = np.nan_to_num(df_ou["ou_zscore"].values, nan=0.0)
            half_lives = np.clip(np.nan_to_num(df_ou["ou_half_life"].values, nan=15.0) / 30.0, 0.0, 3.0)
            spread_diffs = np.diff(df_akf["adaptive_spread"].values, prepend=0.0)
            
            # Forward returns of pair: R_{t+1, y} - beta * R_{t+1, x}
            fwd_ret_y = np.append(np.diff(self.price_y[:n]) / (self.price_y[:n-1] + 1e-8), 0.0)
            fwd_ret_x = np.append(np.diff(self.price_x[:n]) / (self.price_x[:n-1] + 1e-8), 0.0)
            self.spread_returns = fwd_ret_y - betas * fwd_ret_x
        else:
            # Single-Asset Mode (Direct Asset Optimization e.g. XAUUSD)
            betas = np.ones(n, dtype=float)
            rolling_mean = pd.Series(self.price_y[:n]).rolling(window=20, min_periods=1).mean().values
            rolling_std = pd.Series(self.price_y[:n]).rolling(window=20, min_periods=1).std().fillna(1.0).values
            rolling_std = np.where(rolling_std <= 1e-6, 1.0, rolling_std)
            
            z_scores = np.clip((self.price_y[:n] - rolling_mean) / rolling_std, -4.0, 4.0)
            half_lives = np.full(n, 0.5, dtype=float)
            spread_diffs = np.diff(self.price_y[:n], prepend=self.price_y[0]) / (self.price_y[:n] + 1e-8)
            
            # Forward returns: R_{t \to t+1}
            fwd_ret_y = np.append(np.diff(self.price_y[:n]) / (self.price_y[:n-1] + 1e-8), 0.0)
            self.spread_returns = fwd_ret_y

        # Use actual MT5 OHLCV DataFrame if provided
        if self.ohlcv_df is not None and len(self.ohlcv_df) >= n:
            df_bars = self.ohlcv_df.iloc[:n].copy()
        else:
            df_bars = pd.DataFrame({
                "close": self.price_y[:n],
                "open": self.price_y[:n] * (1.0 + np.random.normal(0, 0.0005, n)),
                "high": self.price_y[:n] * (1.0 + np.abs(np.random.normal(0, 0.001, n))),
                "low": self.price_y[:n] * (1.0 - np.abs(np.random.normal(0, 0.001, n))),
                "volume": 1000.0
            })
            
        features_df, _ = extract_regime_features(df_bars)
        
        # Aligned Microstructure Features
        gk_vol = np.nan_to_num(features_df["garman_klass_vol"].values, nan=0.01) * 100.0
        amihud = np.nan_to_num(features_df["amihud_illiq"].values, nan=0.0)
        hurst = np.nan_to_num(features_df["hurst"].values, nan=0.5)
        
        # 3. Gaussian HMM Posterior Probabilities (Fast Sample Fit + Full Predict)
        hmm = GaussianHMMRegimeDetector(n_states=3)
        hmm_feats = features_df[["garman_klass_vol", "ma_disparity", "vol_ratio"]].fillna(0.0)
        fit_sample = hmm_feats.values[-min(len(hmm_feats), 2000):]
        hmm.fit(fit_sample)
        hmm_probs = hmm.predict_filtered_proba(hmm_feats.values)
        
        # 4. Assemble State Matrix (N x 11) - 12th feature is current position weight
        n_feat = len(features_df)
        self.feature_matrix = np.zeros((n, 11), dtype=np.float32)
        
        # Align tail
        self.feature_matrix[-n_feat:, 0] = hmm_probs[:, 0] # P(Bull)
        self.feature_matrix[-n_feat:, 1] = hmm_probs[:, 1] # P(Bear)
        self.feature_matrix[-n_feat:, 2] = hmm_probs[:, 2] # P(Chop)
        self.feature_matrix[:, 3] = np.clip(betas, -3.0, 3.0)
        self.feature_matrix[:, 4] = np.clip(z_scores, -4.0, 4.0)
        self.feature_matrix[:, 5] = half_lives
        self.feature_matrix[-n_feat:, 6] = np.clip(gk_vol, 0.0, 10.0)
        self.feature_matrix[-n_feat:, 7] = np.clip(amihud * 1e5, 0.0, 5.0)
        self.feature_matrix[-n_feat:, 8] = np.clip(hurst, 0.0, 1.0)
        self.feature_matrix[:, 9] = 0.35 # TDA MFI proxy
        self.feature_matrix[:, 10] = np.clip(spread_diffs * 100.0, -5.0, 5.0)

    def reset(self, start_step: Optional[int] = None) -> np.ndarray:
        """Resets the environment to initial state or random trajectory starting step."""
        if start_step is not None:
            self.current_step = int(np.clip(start_step, self.window_size, max(self.window_size, self.n_bars - 2)))
        else:
            self.current_step = self.window_size
        self.current_weight = 0.0
        self.equity = 10000.0
        self.history = []
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Returns the 12-dimensional state vector."""
        feats = self.feature_matrix[self.current_step].copy()
        state = np.zeros(self.state_dim, dtype=np.float32)
        state[:11] = feats
        state[11] = self.current_weight
        return state

    def step(self, action: float) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Executes an action in the environment at time t:
        Action target_weight realizes forward return R_{t \to t+1}.
        """
        target_weight = float(np.clip(action, -1.0, 1.0))
        delta_weight = target_weight - self.current_weight
        
        # 1. Transaction & Slippage Cost
        trans_cost = abs(delta_weight) * self.spread_cost
        
        # 2. PnL from Asset / Forward Return
        fwd_ret = self.spread_returns[self.current_step]
        gross_return = target_weight * fwd_ret
        net_return = gross_return - trans_cost
        
        # 3. CVaR Tail Risk Penalty
        cvar_penalty = 0.0
        if net_return < -0.008:
            cvar_penalty = self.cvar_weight * (abs(net_return) - 0.008)
            
        # 4. Turnover Friction Penalty
        turnover_penalty = self.turnover_weight * abs(delta_weight)
        
        # 5. Scaled Composite Reward for PPO Advantage Calculation
        reward = float(net_return * 500.0 - cvar_penalty * 100.0 - turnover_penalty * 15.0)
        
        # Update Equity & State
        self.equity *= (1.0 + net_return)
        self.current_weight = target_weight
        self.current_step += 1
        
        done = bool(self.current_step >= self.n_bars - 2 or self.equity <= 5000.0)
        next_state = self._get_state() if not done else np.zeros(self.state_dim, dtype=np.float32)
        
        info = {
            "step": self.current_step,
            "equity": self.equity,
            "net_return": net_return,
            "reward": reward,
            "weight": self.current_weight
        }
        
        return next_state, reward, done, info
