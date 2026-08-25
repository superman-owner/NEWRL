"""
Project Apeiron - Extreme Value Theory (EVT) & Tail Risk Engine
Implements Peaks-Over-Threshold (POT) Generalized Pareto Distribution (GPD) modeling,
Historical & Analytical Conditional Value-at-Risk (CVaR / Expected Shortfall),
and Extreme Tail Circuit Breakers.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional, Union


class ExtremeValueTheoryCVaR:
    r"""
    EVT & Expected Shortfall Analyzer:
    Fits Generalized Pareto Distribution (GPD) to extreme tail losses:
      F_u(y) = P(X - u <= y | X > u) = 1 - (1 + \xi * y / \beta)^(-1/\xi)
      
    where:
    - \xi: Shape parameter (\xi > 0 indicates heavy/fat tails)
    - \beta: Scale parameter (\beta > 0 indicates dispersion of extreme shocks)
    - u: High threshold (typically 90th percentile of loss distribution)
    """
    def __init__(
        self,
        confidence_level: float = 0.99,
        threshold_quantile: float = 0.90,
        circuit_breaker_cvar_limit: float = 0.05
    ):
        self.alpha = float(confidence_level)
        self.quantile_u = float(threshold_quantile)
        self.cvar_limit = float(circuit_breaker_cvar_limit)
        
        # Fitted parameters
        self.u: float = 0.0
        self.xi: float = 0.0
        self.beta: float = 0.0
        self.var: float = 0.0
        self.cvar: float = 0.0
        self.is_valid: bool = False

    def fit(self, returns: Union[pd.Series, np.ndarray]) -> "ExtremeValueTheoryCVaR":
        """
        Fits EVT-GPD model on return series (losses are treated as positive: L = -R).
        """
        r = np.asarray(returns, dtype=float).flatten()
        r = r[~np.isnan(r)]
        n = len(r)
        
        if n < 50:
            self.is_valid = False
            return self
            
        # Convert returns to losses: positive values represent losses
        losses = -r
        
        # 1. Determine Threshold u
        self.u = float(np.quantile(losses, self.quantile_u))
        
        # 2. Extract Exceedances Y = X - u > 0
        exceedances = losses[losses > self.u] - self.u
        n_u = len(exceedances)
        
        if n_u < 5:
            # Fallback to empirical historical metrics
            self.var = float(np.quantile(losses, self.alpha))
            self.cvar = float(losses[losses >= self.var].mean())
            self.xi = 0.0
            self.beta = float(losses.std())
            self.is_valid = True
            return self
            
        # 3. Fit GPD Parameters via Method of Moments (Hosking & Wallis, 1987)
        mean_y = float(np.mean(exceedances))
        var_y = float(np.var(exceedances, ddof=1)) + 1e-8
        
        # Moment estimators
        xi_hat = 0.5 * ((mean_y ** 2 / var_y) - 1.0)
        beta_hat = 0.5 * mean_y * ((mean_y ** 2 / var_y) + 1.0)
        
        # Regularize / Bound parameters
        self.xi = float(np.clip(xi_hat, -0.45, 0.85))
        self.beta = max(float(beta_hat), 1e-4)
        
        # 4. Analytical EVT-GPD Value at Risk (VaR_\alpha)
        tail_prob = (n / n_u) * (1.0 - self.alpha)
        tail_prob = max(tail_prob, 1e-6)
        
        if abs(self.xi) > 1e-4:
            self.var = float(self.u + (self.beta / self.xi) * (tail_prob ** (-self.xi) - 1.0))
            # Analytical Expected Shortfall / CVaR
            self.cvar = float((self.var / (1.0 - self.xi)) + ((self.beta - self.xi * self.u) / (1.0 - self.xi)))
        else:
            # Exponential limit as \xi -> 0
            self.var = float(self.u - self.beta * np.log(tail_prob))
            self.cvar = float(self.var + self.beta)
            
        self.is_valid = True
        return self

    def check_circuit_breaker(self) -> Dict[str, any]:
        """
        Evaluates whether current tail risk warrants an emergency risk reduction / circuit breaker.
        """
        is_stressed = bool(self.cvar > self.cvar_limit or self.xi > 0.40)
        
        # Suggested deleverage factor (1.0 = normal, 0.5 = halve exposure, 0.0 = full halt)
        if self.cvar > (self.cvar_limit * 1.5):
            risk_multiplier = 0.0   # Emergency stop
        elif is_stressed:
            risk_multiplier = 0.5   # De-risk by 50%
        else:
            risk_multiplier = 1.0   # Full operation
            
        return {
            "is_tail_stressed": is_stressed,
            "risk_multiplier": risk_multiplier,
            "var_99": self.var,
            "cvar_99": self.cvar,
            "tail_shape_xi": self.xi,
            "scale_beta": self.beta,
            "threshold_u": self.u
        }

    def compute_rolling_tail_risk(
        self,
        returns: pd.Series,
        window: int = 120
    ) -> pd.DataFrame:
        """
        Computes rolling zero-lookahead EVT tail risk across time.
        """
        values = returns.values
        n = len(values)
        
        vars_list = np.full(n, np.nan)
        cvars_list = np.full(n, np.nan)
        xis_list = np.full(n, np.nan)
        multipliers = np.ones(n)
        
        for t in range(window, n):
            window_slice = values[t - window : t]
            self.fit(window_slice)
            if self.is_valid:
                res = self.check_circuit_breaker()
                vars_list[t] = res["var_99"]
                cvars_list[t] = res["cvar_99"]
                xis_list[t] = res["tail_shape_xi"]
                multipliers[t] = res["risk_multiplier"]
                
        df_risk = pd.DataFrame({
            "evt_var_99": vars_list,
            "evt_cvar_99": cvars_list,
            "evt_tail_xi": xis_list,
            "risk_multiplier": multipliers
        }, index=returns.index)
        
        return df_risk
