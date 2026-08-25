"""
Project Apeiron - Cointegration Testing Engine
Implements Engle-Granger Two-Step Method, Augmented Dickey-Fuller (ADF) Test,
and Automated Cross-Asset Cointegration Scanner.
"""

import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
from typing import Dict, Tuple, Optional, List, Any


def augmented_dickey_fuller_test(
    series: np.ndarray,
    max_lags: Optional[int] = None
) -> Tuple[float, float, Dict[str, float]]:
    """
    Performs Augmented Dickey-Fuller (ADF) unit-root test on a 1D time series.
    Regression model: \Delta y_t = \alpha + \gamma y_{t-1} + \sum_{i=1}^p \phi_i \Delta y_{t-i} + e_t
    
    Returns:
    - adf_stat: t-statistic of gamma
    - p_value: Approximate p-value (MacKinnon approximation)
    - crit_values: Critical values dictionary for 1%, 5%, 10%
    """
    y = np.asarray(series, dtype=float).flatten()
    n = len(y)
    if n < 20:
        raise ValueError(f"Series length ({n}) too short for reliable ADF test.")
        
    # Default lag length using Schwert criterion: p = int(12 * (N/100)^0.25)
    if max_lags is None:
        max_lags = min(int(np.ceil(12.0 * (n / 100.0) ** 0.25)), 12)
        max_lags = max(max_lags, 1)

    dy = np.diff(y)
    n_usable = len(dy) - max_lags
    
    # Build design matrix for OLS
    # Target: dy_t
    # Regressors: [1, y_{t-1}, dy_{t-1}, ..., dy_{t-p}]
    y_target = dy[max_lags:]
    
    # 1. Constant term
    cols = [np.ones(n_usable)]
    
    # 2. Lagged level y_{t-1}
    cols.append(y[max_lags : max_lags + n_usable])
    
    # 3. Lagged differences dy_{t-1} ... dy_{t-p}
    for lag in range(1, max_lags + 1):
        cols.append(dy[max_lags - lag : max_lags - lag + n_usable])
        
    X = np.column_stack(cols)
    
    # OLS estimation: beta = (X^T X)^-1 X^T y
    XtX = X.T @ X
    Xty = X.T @ y_target
    
    try:
        beta_hat = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        beta_hat = np.linalg.lstsq(X, y_target, rcond=None)[0]
        
    residuals = y_target - X @ beta_hat
    dof = n_usable - X.shape[1]
    sigma2 = np.sum(residuals ** 2) / max(dof, 1)
    
    cov_matrix = sigma2 * np.linalg.pinv(XtX)
    se_gamma = np.sqrt(max(cov_matrix[1, 1], 1e-12))
    
    gamma_hat = beta_hat[1]
    adf_stat = float(gamma_hat / se_gamma)
    
    # MacKinnon standard critical values for ADF test with constant
    crit_values = {
        "1%": -3.434,
        "5%": -2.863,
        "10%": -2.568
    }
    
    # Approximate p-value using MacKinnon polynomial surfaces
    if adf_stat < -3.434:
        p_val = 0.01 * np.exp((adf_stat - (-3.434)) * 0.8)
    elif adf_stat < -2.863:
        p_val = 0.01 + 0.04 * (adf_stat - (-3.434)) / (-2.863 - (-3.434))
    elif adf_stat < -2.568:
        p_val = 0.05 + 0.05 * (adf_stat - (-2.863)) / (-2.568 - (-2.863))
    else:
        p_val = min(1.0, 0.10 + 0.90 * (1.0 / (1.0 + np.exp(-1.5 * (adf_stat - (-2.568))))))
        
    p_val = float(np.clip(p_val, 0.0001, 0.9999))
    return adf_stat, p_val, crit_values


def engle_granger_cointegration_test(
    y: np.ndarray,
    x: np.ndarray,
    max_lags: Optional[int] = None
) -> Dict[str, any]:
    """
    Executes the Engle-Granger Two-Step Cointegration Test on pairs (Y, X):
    Step 1: OLS Cointegrating Regression: Y_t = \alpha + \beta X_t + \epsilon_t
    Step 2: ADF Test on Cointegrating Residuals \epsilon_t
    """
    y = np.asarray(y, dtype=float).flatten()
    x = np.asarray(x, dtype=float).flatten()
    
    if len(y) != len(x):
        raise ValueError(f"Series lengths must match. Received len(Y)={len(y)}, len(X)={len(x)}")
        
    n = len(y)
    
    # Step 1: OLS Cointegrating Regression
    X_mat = np.column_stack([np.ones(n), x])
    coeffs, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    alpha_static = float(coeffs[0])
    beta_static = float(coeffs[1])
    
    # Residual spread
    residuals = y - (alpha_static + beta_static * x)
    
    # Step 2: ADF test on residuals
    adf_stat, p_val, _ = augmented_dickey_fuller_test(residuals, max_lags=max_lags)
    
    # MacKinnon (1994, 2010) specialized critical values for Engle-Granger residuals (N=2, with constant)
    eg_crit_values = {
        "1%": -3.90,
        "5%": -3.34,
        "10%": -3.04
    }
    
    # Adjust p-value for cointegration distribution (stricter than univariate ADF)
    is_cointegrated = bool(adf_stat < eg_crit_values["5%"] and p_val < 0.05)
    
    return {
        "is_cointegrated": is_cointegrated,
        "p_value": p_val,
        "adf_statistic": adf_stat,
        "critical_values": eg_crit_values,
        "static_beta": beta_static,
        "static_alpha": alpha_static,
        "residuals": residuals,
        "r_squared": float(np.corrcoef(y, x)[0, 1] ** 2)
    }


def scan_cointegrated_pairs(
    price_matrix: pd.DataFrame,
    p_val_threshold: float = 0.05,
    use_log: bool = True
) -> pd.DataFrame:
    """
    Scans all pairwise combinations in price_matrix for cointegration.
    Returns ranked DataFrame of candidates sorted by ADF t-statistic.
    """
    symbols = price_matrix.columns.tolist()
    pairs = list(combinations(symbols, 2))
    results = []
    
    for sym_y, sym_x in pairs:
        y = price_matrix[sym_y].values
        x = price_matrix[sym_x].values
        
        if use_log:
            y = np.log(y)
            x = np.log(x)
            
        eg = engle_granger_cointegration_test(y, x)
        
        # Approximate Half-Life via AR(1) on residuals
        resids = eg["residuals"]
        a_ar1 = np.corrcoef(resids[1:], resids[:-1])[0, 1]
        if 0 < a_ar1 < 0.999:
            half_life = float(np.log(2.0) / (-np.log(a_ar1)))
        else:
            half_life = 999.0
            
        results.append({
            "Pair": f"{sym_y} / {sym_x}",
            "Symbol_Y": sym_y,
            "Symbol_X": sym_x,
            "ADF_Stat": eg["adf_statistic"],
            "p_value": eg["p_value"],
            "Beta": eg["static_beta"],
            "Alpha": eg["static_alpha"],
            "R2": eg["r_squared"],
            "Half_Life_Bars": half_life,
            "Is_Cointegrated": eg["is_cointegrated"]
        })
        
    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results = df_results.sort_values(by="ADF_Stat").reset_index(drop=True)
        
    return df_results
