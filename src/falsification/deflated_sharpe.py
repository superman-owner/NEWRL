"""
Project Apeiron - Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Engine
Implements Bailey & Lopez de Prado (2014) Higher-Moment Sharpe Correction
and Multi-Testing Deflation against Data Snooping.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional, Union


class DeflatedSharpeRatio:
    r"""
    Deflated Sharpe Ratio (DSR) Analyzer:
    Corrects Sharpe Ratio for:
    1. Skewness (\gamma_3) and Kurtosis (\gamma_4)
    2. Track record sample size (T)
    3. Multi-testing selection bias across K independent trials
    
    Mathematical Formulation:
      PSR(SR^*) = \Phi\left( \frac{(\widehat{SR} - SR^*) \sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{SR}^2}} \right)
      
      SR_0 = \sqrt{V[SR]} \left( (1 - \gamma_E) \Phi^{-1}\left(1 - \frac{1}{K}\right) + \gamma_E \Phi^{-1}\left(1 - \frac{1}{K e}\right) \right)
      
      DSR = PSR(SR_0)
    """
    EULER_MASCHERONI = 0.57721566490153286060

    def compute_psr(
        self,
        sharpe: float,
        n_observations: int,
        skewness: float = 0.0,
        kurtosis: float = 3.0,
        benchmark_sharpe: float = 0.0
    ) -> float:
        """
        Computes Probabilistic Sharpe Ratio (PSR).
        """
        sr = float(sharpe)
        sr_star = float(benchmark_sharpe)
        t = int(n_observations)
        g3 = float(skewness)
        g4 = float(kurtosis)  # Expecting Pearson kurtosis (normal distribution = 3.0)
        
        if t <= 2:
            return 0.5
            
        denom_sq = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2)
        denom = np.sqrt(max(denom_sq, 1e-6))
        
        z_stat = (sr - sr_star) * np.sqrt(t - 1) / denom
        psr = float(stats.norm.cdf(z_stat))
        return psr

    def compute_dsr(
        self,
        returns: Union[pd.Series, np.ndarray],
        n_trials: int = 100,
        variance_sharpe: Optional[float] = None,
        benchmark_sharpe: float = 0.0
    ) -> Dict[str, any]:
        """
        Computes Deflated Sharpe Ratio (DSR) from empirical return series.
        """
        r = np.asarray(returns, dtype=float).flatten()
        r = r[~np.isnan(r)]
        t = len(r)
        
        if t < 10:
            return {
                "empirical_sharpe": 0.0,
                "deflated_sharpe": 0.0,
                "psr": 0.0,
                "expected_max_sharpe_null": 0.0,
                "is_statistically_significant": False
            }
            
        # 1. Compute empirical moments
        mean_ret = float(np.mean(r))
        std_ret = float(np.std(r, ddof=1)) + 1e-8
        empirical_sr = mean_ret / std_ret  # Non-annualized per-period Sharpe
        
        skewness = float(stats.skew(r))
        kurtosis = float(stats.kurtosis(r, fisher=False))  # Pearson kurtosis (Normal = 3.0)
        
        # 2. Expected Maximum Sharpe Ratio under Null Hypothesis (SR_0)
        k = max(int(n_trials), 1)
        # Under the i.i.d. null, per-period Sharpe estimator variance is
        # approximately 1/(T-1). A fixed 0.50 puts the hurdle on the wrong scale.
        sr_variance = 1.0 / max(t - 1, 1) if variance_sharpe is None else max(float(variance_sharpe), 0.0)
        if k == 1:
            sr_0 = benchmark_sharpe
        else:
            p1 = 1.0 - (1.0 / k)
            p2 = 1.0 - (1.0 / (k * np.e))
            z1 = stats.norm.ppf(p1)
            z2 = stats.norm.ppf(p2)
            
            sr_0 = np.sqrt(sr_variance) * ((1.0 - self.EULER_MASCHERONI) * z1 + self.EULER_MASCHERONI * z2)
            sr_0 = float(max(sr_0, benchmark_sharpe))
            
        # 3. Deflated Sharpe Ratio
        psr = self.compute_psr(empirical_sr, t, skewness, kurtosis, benchmark_sharpe)
        dsr = self.compute_psr(empirical_sr, t, skewness, kurtosis, sr_0)
        
        is_significant = bool(dsr >= 0.95)
        
        return {
            "empirical_sharpe_per_bar": round(empirical_sr, 4),
            "skewness": round(skewness, 4),
            "kurtosis": round(kurtosis, 4),
            "n_trials_penalized": k,
            "expected_max_sharpe_null": round(sr_0, 4),
            "psr": round(psr, 4),
            "dsr": round(dsr, 4),
            "is_statistically_significant": is_significant,
            "verdict": "GENUINE ALPHA (Passes Falsification)" if is_significant else "OVERFIT RISK (Fails Multiple-Testing Hurdle)"
        }
