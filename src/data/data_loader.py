"""
Project Apeiron - Data Loader & Synthetic Market Generator
Supports single asset and cointegrated pairs ingestion.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple


def generate_synthetic_regime_data(
    n_days: int = 1500,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generates realistic market data with explicit 3-regime structural dynamics:
    - Regime 0: Bull Market (Upward drift + Low Volatility)
    - Regime 1: Bear / Crash Market (Negative drift + High Volatility + Fat Tails)
    - Regime 2: Sideways / Chop (Near-zero drift + Moderate Volatility + Mean Reverting)
    """
    np.random.seed(seed)
    
    # Define transition matrix between hidden states
    # [From 0, From 1, From 2]
    transition_matrix = np.array([
        [0.96, 0.01, 0.03],  # Bull tends to persist
        [0.05, 0.90, 0.05],  # Bear is intense but shorter
        [0.04, 0.03, 0.93]   # Chop tends to linger
    ])
    
    # State parameters: (daily_drift, daily_volatility)
    state_params = [
        (0.0008, 0.008),   # Bull: ~20% annualized return, ~12% vol
        (-0.0018, 0.025),  # Bear: ~-45% annualized return, ~40% vol (Panic)
        (0.0000, 0.012)    # Chop: ~0% return, ~19% vol
    ]
    
    current_state = 0
    states = []
    returns = []
    
    for _ in range(n_days):
        current_state = np.random.choice([0, 1, 2], p=transition_matrix[current_state])
        states.append(current_state)
        
        mu, sigma = state_params[current_state]
        # In bear regime, add occasional jump/fat tail
        if current_state == 1 and np.random.rand() < 0.15:
            shock = -np.random.exponential(scale=0.03)
        else:
            shock = 0.0
        
        ret = np.random.normal(mu, sigma) + shock
        returns.append(ret)
        
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="B")
    
    # Reconstruct Price Series
    price = 100.0 * np.exp(np.cumsum(returns))
    
    # Generate Synthetic High, Low, Open, Close, Volume
    high = price * (1.0 + np.abs(np.random.normal(0, 0.005, n_days)))
    low = price * (1.0 - np.abs(np.random.normal(0, 0.005, n_days)))
    open_p = price * (1.0 + np.random.normal(0, 0.002, n_days))
    close_p = price
    volume = np.random.lognormal(mean=14, sigma=0.5, size=n_days) * (1 + np.array(states) * 0.5)
    
    df = pd.DataFrame({
        "open": open_p,
        "high": high,
        "low": low,
        "close": close_p,
        "volume": volume,
        "true_regime": states
    }, index=dates)
    
    return df


def generate_synthetic_cointegrated_pair(
    n_days: int = 1500,
    true_beta: float = 1.35,
    true_alpha: float = 10.0,
    theta: float = 0.08,        # Mean-reversion speed (Half-life ~ ln(2)/0.08 = 8.6 days)
    sigma_ou: float = 0.6,      # OU volatility
    seed: int = 42
) -> pd.DataFrame:
    """
    Generates a mathematically rigorous synthetic cointegrated asset pair (Y, X):
    - X_t follows a stochastic trend (Geometric Random Walk with drift)
    - Spread S_t follows an Ornstein-Uhlenbeck process: dS_t = -theta * S_t dt + sigma * dW_t
    - Y_t = alpha + beta * X_t + S_t
    """
    np.random.seed(seed)
    dates = pd.date_range(start="2019-01-01", periods=n_days, freq="B")
    
    # 1. Generate Asset X (Random Walk with drift)
    dt = 1.0
    x_drift = np.random.normal(0.0004, 0.012, n_days)
    x_prices = 100.0 * np.exp(np.cumsum(x_drift))
    
    # 2. Generate OU Mean-Reverting Spread S_t
    # Exact discrete simulation of OU: S_t = S_{t-1} * exp(-theta*dt) + sqrt((1-exp(-2*theta*dt))/(2*theta))*sigma*N(0,1)
    spread = np.zeros(n_days)
    decay = np.exp(-theta * dt)
    ou_innov_std = sigma_ou * np.sqrt((1.0 - np.exp(-2.0 * theta * dt)) / (2.0 * theta))
    
    for t in range(1, n_days):
        spread[t] = spread[t-1] * decay + np.random.normal(0, ou_innov_std)
        
    # 3. Generate Asset Y from Cointegrating Equation
    y_prices = true_alpha + true_beta * x_prices + spread
    
    # 4. Generate OHLC structures
    df = pd.DataFrame({
        "y_close": y_prices,
        "y_open": y_prices * (1.0 + np.random.normal(0, 0.002, n_days)),
        "y_high": y_prices * (1.0 + np.abs(np.random.normal(0, 0.004, n_days))),
        "y_low": y_prices * (1.0 - np.abs(np.random.normal(0, 0.004, n_days))),
        "y_volume": np.random.lognormal(14, 0.4, n_days),
        
        "x_close": x_prices,
        "x_open": x_prices * (1.0 + np.random.normal(0, 0.002, n_days)),
        "x_high": x_prices * (1.0 + np.abs(np.random.normal(0, 0.004, n_days))),
        "x_low": x_prices * (1.0 - np.abs(np.random.normal(0, 0.004, n_days))),
        "x_volume": np.random.lognormal(14, 0.4, n_days),
        
        "true_spread": spread,
        "true_beta": true_beta,
        "true_alpha": true_alpha
    }, index=dates)
    
    return df


def load_market_data(
    symbol: str = "SPY",
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    use_synthetic: bool = False
) -> pd.DataFrame:
    """
    Attempts to fetch live market data; falls back to high-fidelity synthetic data.
    """
    if use_synthetic:
        print(f"[Apeiron Data] Generating synthetic 3-regime dataset (1,500 trading days)...")
        return generate_synthetic_regime_data()

    try:
        import yfinance as yf
        print(f"[Apeiron Data] Fetching historical data for {symbol} ({start_date} to {end_date or 'latest'})...")
        raw = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if raw.empty or len(raw) < 200:
            print(f"[Apeiron Data] yfinance returned insufficient data. Falling back to synthetic market generator.")
            return generate_synthetic_regime_data()
        
        # Flatten MultiIndex columns if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
            
        df = pd.DataFrame(index=raw.index)
        df["open"] = raw["Open"].values.astype(float).flatten()
        df["high"] = raw["High"].values.astype(float).flatten()
        df["low"] = raw["Low"].values.astype(float).flatten()
        df["close"] = raw["Close"].values.astype(float).flatten()
        df["volume"] = raw["Volume"].values.astype(float).flatten()
        df = df.dropna()
        df["true_regime"] = np.nan
        print(f"[Apeiron Data] Successfully loaded {len(df)} bars for {symbol}.")
        return df
    except Exception as e:
        print(f"[Apeiron Data] Live fetch encountered: {e}. Utilizing Synthetic Generator.")
        return generate_synthetic_regime_data()


def load_pair_data(
    symbol_y: str = "EWA",
    symbol_x: str = "EWC",
    start_date: str = "2019-01-01",
    end_date: Optional[str] = None,
    use_synthetic: bool = False
) -> pd.DataFrame:
    """
    Loads historical market data for a pair of assets (Y, X) aligned by date.
    """
    if use_synthetic:
        print(f"[Apeiron Data] Generating synthetic cointegrated pair data ({symbol_y}/{symbol_x})...")
        return generate_synthetic_cointegrated_pair()

    try:
        import yfinance as yf
        print(f"[Apeiron Data] Fetching pair data for {symbol_y} and {symbol_x} ({start_date} to {end_date or 'latest'})...")
        raw_y = yf.download(symbol_y, start=start_date, end=end_date, progress=False, auto_adjust=True)
        raw_x = yf.download(symbol_x, start=start_date, end=end_date, progress=False, auto_adjust=True)
        
        if raw_y.empty or raw_x.empty or len(raw_y) < 200 or len(raw_x) < 200:
            print(f"[Apeiron Data] Pair download returned insufficient data. Falling back to synthetic cointegrated pair.")
            return generate_synthetic_cointegrated_pair()
            
        if isinstance(raw_y.columns, pd.MultiIndex):
            raw_y.columns = raw_y.columns.get_level_values(0)
        if isinstance(raw_x.columns, pd.MultiIndex):
            raw_x.columns = raw_x.columns.get_level_values(0)
            
        df = pd.DataFrame(index=raw_y.index)
        df["y_close"] = raw_y["Close"].values.astype(float).flatten()
        df["y_open"] = raw_y["Open"].values.astype(float).flatten()
        df["y_high"] = raw_y["High"].values.astype(float).flatten()
        df["y_low"] = raw_y["Low"].values.astype(float).flatten()
        df["y_volume"] = raw_y["Volume"].values.astype(float).flatten()
        
        # Align with Asset X
        df_x = pd.DataFrame(index=raw_x.index)
        df_x["x_close"] = raw_x["Close"].values.astype(float).flatten()
        df_x["x_open"] = raw_x["Open"].values.astype(float).flatten()
        df_x["x_high"] = raw_x["High"].values.astype(float).flatten()
        df_x["x_low"] = raw_x["Low"].values.astype(float).flatten()
        df_x["x_volume"] = raw_x["Volume"].values.astype(float).flatten()
        
        merged = df.join(df_x, how="inner").dropna()
        merged["true_spread"] = np.nan
        merged["true_beta"] = np.nan
        merged["true_alpha"] = np.nan
        
        print(f"[Apeiron Data] Successfully loaded and aligned {len(merged)} bars for pair ({symbol_y}, {symbol_x}).")
        return merged
    except Exception as e:
        print(f"[Apeiron Data] Live pair fetch encountered: {e}. Falling back to synthetic generator.")
        return generate_synthetic_cointegrated_pair()
