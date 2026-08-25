"""
Project Apeiron - Johansen Multi-Asset Cointegration & VECM Engine
Implements Søren Johansen (1988, 1991) Maximum Likelihood Cointegration Test
for Multi-Asset Baskets (N >= 3) and extracts stationary cointegrating vectors.
"""

import numpy as np
import pandas as pd
from scipy import linalg
from typing import Dict, Tuple, Optional, Union, List


class JohansenBasketCointegration:
    r"""
    Johansen Multi-Asset Cointegration & Vector Error Correction Model (VECM):
    Tests cointegration rank and extracts the most stationary eigenvector \beta:
      \Delta Y_t = \Pi Y_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta Y_{t-i} + \mu + \epsilon_t
      \Pi = \alpha \beta^T, \quad \text{Spread}_t = \beta^T Y_t
    """
    def __init__(self, p_lags: int = 1):
        self.p_lags = max(int(p_lags), 1)
        self.eigenvalues: np.ndarray = np.array([])
        self.cointegrating_vectors: np.ndarray = np.array([])
        self.trace_stats: List[float] = []
        self.best_spread_weights: Optional[pd.Series] = None

    def fit(self, price_df: pd.DataFrame) -> "JohansenBasketCointegration":
        """
        Fits Johansen Cointegration on multi-asset log-price matrix (N >= 3 assets).
        """
        clean_df = price_df.dropna().copy()
        symbols = clean_df.columns.tolist()
        n_assets = len(symbols)
        
        if n_assets < 2:
            raise ValueError("Johansen test requires at least 2 assets (optimally 3-6 assets).")
            
        # 1. Transform to log-prices
        log_prices = np.log(clean_df.values)
        t_total = len(log_prices)
        
        d_y = np.diff(log_prices, axis=0) # Delta Y_t
        t_usable = len(d_y) - self.p_lags + 1
        
        # Target matrices for auxiliary OLS regressions
        # Y_0: \Delta Y_t from t = p_lags to end
        # Y_1: Y_{t-1} level from t = p_lags - 1 to end - 1
        y0 = d_y[self.p_lags - 1 :]
        y1 = log_prices[self.p_lags - 1 : t_total - 1]
        
        # Regressors D: constant + lagged differences
        d_cols = [np.ones((t_usable, 1))]
        for lag in range(1, self.p_lags):
            d_cols.append(d_y[self.p_lags - 1 - lag : t_usable + self.p_lags - 1 - lag])
            
        D = np.hstack(d_cols)
        
        # Projection matrix onto orthogonal complement of D: M = I - D (D^T D)^-1 D^T
        # Solve OLS residuals: R0 = y0 - D (D^T D)^-1 D^T y0, R1 = y1 - D (D^T D)^-1 D^T y1
        d_pinv = np.linalg.pinv(D)
        r0 = y0 - D @ (d_pinv @ y0)
        r1 = y1 - D @ (d_pinv @ y1)
        
        # Moment matrices
        s00 = (r0.T @ r0) / t_usable
        s11 = (r1.T @ r1) / t_usable
        s01 = (r0.T @ r1) / t_usable
        s10 = s01.T
        
        # 2. Generalized Eigenvalue Problem: | \lambda S11 - S10 S00^-1 S01 | = 0
        s00_inv = np.linalg.pinv(s00)
        matrix_a = s10 @ s00_inv @ s01
        
        # Solve generalized eigenvalue decomposition: A v = \lambda B v
        eig_vals, eig_vecs = linalg.eig(matrix_a, s11)
        
        # Take real parts and sort in descending order
        real_eigs = np.real(eig_vals)
        sort_idx = np.argsort(real_eigs)[::-1]
        
        sorted_eigs = np.clip(real_eigs[sort_idx], 0.0, 0.9999)
        sorted_vecs = np.real(eig_vecs[:, sort_idx])
        
        # Normalize eigenvectors such that v^T S11 v = I
        for col in range(n_assets):
            v_col = sorted_vecs[:, col]
            norm_factor = np.sqrt(v_col.T @ s11 @ v_col)
            if norm_factor > 1e-8:
                sorted_vecs[:, col] = v_col / norm_factor
                
        # 3. Compute Trace Test Statistics: Trace(r) = -T * \sum_{i=r+1}^N ln(1 - \lambda_i)
        trace_stats = []
        for r in range(n_assets):
            stat = -t_usable * np.sum(np.log(1.0 - sorted_eigs[r:]))
            trace_stats.append(float(stat))
            
        self.eigenvalues = sorted_eigs
        self.cointegrating_vectors = sorted_vecs
        self.trace_stats = trace_stats
        
        # 4. Primary Cointegrating Vector (1st eigenvector gives the most stationary spread)
        primary_vec = sorted_vecs[:, 0]
        # Normalize so 1st asset has weight +1.0
        if abs(primary_vec[0]) > 1e-6:
            primary_vec = primary_vec / primary_vec[0]
            
        self.best_spread_weights = pd.Series(primary_vec, index=symbols, name="vecm_weights")
        
        return self

    def get_stationary_spread(self, price_df: pd.DataFrame) -> pd.Series:
        """
        Constructs the multi-asset cointegrating spread series: S_t = \beta^T \ln(Price_t).
        """
        if self.best_spread_weights is None:
            raise ValueError("Must fit Johansen model first.")
            
        clean_df = price_df.dropna().copy()
        log_p = np.log(clean_df[self.best_spread_weights.index])
        spread = log_p @ self.best_spread_weights
        spread.name = "johansen_basket_spread"
        return spread

    def get_summary(self) -> Dict[str, any]:
        return {
            "eigenvalues": self.eigenvalues.tolist(),
            "trace_stats": self.trace_stats,
            "best_weights": self.best_spread_weights.to_dict() if self.best_spread_weights is not None else {},
            "is_cointegrated": bool(len(self.trace_stats) > 0 and self.trace_stats[0] > 15.0)
        }
