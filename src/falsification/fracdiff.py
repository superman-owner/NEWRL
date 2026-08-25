"""
Project Apeiron - Fractional Differentiation Engine
Implements Marcos Lopez de Prado (2018) Fixed-Width Window Fractional Differentiation (FracDiff).
Preserves long-term memory while achieving statistical stationarity (ADF p < 0.01).
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Union, List

from src.models.cointegration import augmented_dickey_fuller_test


class FractionalDifferentiator:
    r"""
    Fractional Differentiation Engine:
      (1 - B)^d = \sum_{k=0}^{\infty} (-1)^k \binom{d}{k} B^k
                = 1 - d B + \frac{d(d-1)}{2!} B^2 - \frac{d(d-1)(d-2)}{3!} B^3 + \dots
                
    Weights formulation:
      w_0 = 1, \quad w_k = -w_{k-1} \frac{d - k + 1}{k}
    """
    def __init__(self, threshold: float = 1e-4):
        self.threshold = float(threshold)
        self.optimal_d: float = 1.0
        self.stationarity_pvalue: float = 0.0
        self.memory_correlation: float = 0.0

    def get_weights(self, d: float, size: int) -> np.ndarray:
        """
        Generates fractional differentiation binomial weights vector.
        """
        w = [1.0]
        for k in range(1, size):
            w_k = -w[-1] / k * (d - k + 1)
            if abs(w_k) < self.threshold:
                break
            w.append(w_k)
            
        return np.array(w[::-1], dtype=float)  # Reverse so w[0] aligns with oldest lag

    def transform(
        self,
        series: Union[pd.Series, np.ndarray],
        d: float
    ) -> pd.Series:
        """
        Applies fixed-width window fractional differentiation to a time series.
        """
        if isinstance(series, np.ndarray):
            s = pd.Series(series)
        else:
            s = series.copy()
            
        n = len(s)
        weights = self.get_weights(d, n)
        width = len(weights)
        
        output = np.full(n, np.nan)
        values = s.values
        
        for i in range(width - 1, n):
            window = values[i - width + 1 : i + 1]
            output[i] = np.dot(weights, window)
            
        return pd.Series(output, index=s.index, name=f"fracdiff_d_{d:.2f}")

    def find_min_d(
        self,
        series: Union[pd.Series, np.ndarray],
        d_range: Tuple[float, float] = (0.0, 1.0),
        step: float = 0.05,
        p_threshold: float = 0.01
    ) -> Dict[str, any]:
        """
        Scans d in d_range to find the minimal d* that achieves stationarity (ADF p-value < p_threshold)
        while retaining maximum historical memory.
        """
        if isinstance(series, np.ndarray):
            s = pd.Series(series)
        else:
            s = series.dropna().copy()
            
        results = []
        d_values = np.arange(d_range[0], d_range[1] + 1e-5, step)
        
        min_stationary_d = 1.0
        best_pvalue = 1.0
        best_corr = 0.0
        
        for d in d_values:
            fd = self.transform(s, d).dropna()
            if len(fd) < 50:
                continue
                
            try:
                adf_stat, p_val, _ = augmented_dickey_fuller_test(fd.values, max_lags=1)
            except Exception:
                continue
            
            # Align indices for correlation calculation
            common_idx = s.index.intersection(fd.index)
            corr = float(np.corrcoef(s.loc[common_idx], fd.loc[common_idx])[0, 1])
            
            results.append({
                "d": round(float(d), 2),
                "adf_pvalue": float(p_val),
                "adf_stat": float(adf_stat),
                "memory_corr": float(corr)
            })
            
            if p_val <= p_threshold and min_stationary_d == 1.0 and d > 0.0:
                min_stationary_d = float(d)
                best_pvalue = float(p_val)
                best_corr = float(corr)
                
        self.optimal_d = min_stationary_d
        self.stationarity_pvalue = best_pvalue
        self.memory_correlation = best_corr
        
        return {
            "optimal_d": self.optimal_d,
            "stationarity_pvalue": self.stationarity_pvalue,
            "memory_correlation": self.memory_correlation,
            "scan_history": pd.DataFrame(results)
        }
