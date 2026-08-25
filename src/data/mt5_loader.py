"""
Project Apeiron - MetaTrader 5 (MT5) Real-Time & Historical Data Loader
Provides high-performance data ingestion directly from local MT5 Terminal:
- Historical OHLCV, Tick Volume, Spread, Real Volume
- Real-time Bid/Ask quotes and symbol specification
- Multi-asset aligned matrix for Pairs and Cross-Asset Factor Modeling
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


# Timeframe Mapping Dictionary
TIMEFRAME_MAP = {
    "M1": 1,        # mt5.TIMEFRAME_M1
    "M5": 5,        # mt5.TIMEFRAME_M5
    "M15": 15,      # mt5.TIMEFRAME_M15
    "M30": 30,      # mt5.TIMEFRAME_M30
    "H1": 16385,    # mt5.TIMEFRAME_H1
    "H4": 16388,    # mt5.TIMEFRAME_H4
    "D1": 16408,    # mt5.TIMEFRAME_D1
    "W1": 32769,    # mt5.TIMEFRAME_W1
    "MN1": 49153    # mt5.TIMEFRAME_MN1
}


class MT5DataLoader:
    """
    Institutional MT5 Bridge for Project Apeiron:
    Handles terminal initialization, symbol verification, high-speed bar retrieval,
    spread extraction, and multi-symbol alignment.
    """
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._is_initialized = False

    def connect(self) -> bool:
        """Initializes connection to the MT5 terminal."""
        if not MT5_AVAILABLE:
            print("[Apeiron MT5] Error: MetaTrader5 package is not installed.")
            return False
            
        if self._is_initialized:
            return True
            
        if self.path:
            init_ok = mt5.initialize(path=self.path)
        else:
            init_ok = mt5.initialize()
            
        if not init_ok:
            err = mt5.last_error()
            print(f"[Apeiron MT5] Initialization failed: {err}")
            self._is_initialized = False
            return False
            
        term_info = mt5.terminal_info()
        acc_info = mt5.account_info()
        company = acc_info.company if acc_info else "Connected Broker"
        server = acc_info.server if acc_info else "Trading Server"
        
        print(f"[Apeiron MT5] Connected to MT5 Terminal (Broker: {company} | Server: {server})")
        self._is_initialized = True
        return True

    def disconnect(self):
        """Disconnects and shuts down MT5 session."""
        if MT5_AVAILABLE and self._is_initialized:
            mt5.shutdown()
            self._is_initialized = False
            print("[Apeiron MT5] Terminal session closed.")

    def _get_tf_constant(self, timeframe: str) -> int:
        """Resolves string timeframe to MT5 constant."""
        tf_clean = str(timeframe).upper().strip()
        if tf_clean in TIMEFRAME_MAP:
            return TIMEFRAME_MAP[tf_clean]
        if hasattr(mt5, f"TIMEFRAME_{tf_clean}"):
            return getattr(mt5, f"TIMEFRAME_{tf_clean}")
        return TIMEFRAME_MAP.get("H1", 16385)

    def get_symbol_info(self, symbol: str) -> Dict[str, any]:
        """Fetches contract specifications, point size, digits, bid/ask, and spread."""
        self.connect()
        # Ensure symbol is selected in Market Watch
        mt5.symbol_select(symbol, True)
        info = mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"[Apeiron MT5] Symbol '{symbol}' not found on broker server.")
            
        return {
            "name": info.name,
            "bid": info.bid,
            "ask": info.ask,
            "spread_points": info.spread,
            "point": info.point,
            "digits": info.digits,
            "trade_contract_size": info.trade_contract_size,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "currency_base": info.currency_base,
            "currency_profit": info.currency_profit
        }

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str = "H1",
        n_bars: int = 1000,
        start_pos: int = 1
    ) -> pd.DataFrame:
        """
        Retrieves closed historical OHLCV bars from MT5. The default starts at
        position 1 so an in-progress candle cannot change a training result.
        Columns: ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
        Index: DatetimeIndex (UTC/Broker timestamp)
        """
        self.connect()
        mt5.symbol_select(symbol, True)
        tf_const = self._get_tf_constant(timeframe)
        
        rates = mt5.copy_rates_from_pos(symbol, tf_const, start_pos, n_bars)
        if (rates is None or len(rates) == 0):
            # Graceful clamping fallback if requested count exceeds broker chart history buffer
            for fallback_bars in [80000, 50000, 20000, 10000, 5000]:
                if fallback_bars < n_bars:
                    rates = mt5.copy_rates_from_pos(symbol, tf_const, start_pos, fallback_bars)
                    if rates is not None and len(rates) > 0:
                        print(f"[Apeiron MT5] Notice: Requested {n_bars} bars exceeded broker buffer. Clamped to maximum available {len(rates)} bars.")
                        break
                        
        if rates is None or len(rates) == 0:
            err = mt5.last_error()
            raise RuntimeError(f"[Apeiron MT5] Failed to fetch bars for '{symbol}' ({timeframe}): {err}")
            
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("time")
        
        # Ensure standard lowercase column naming
        df = df.rename(columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "tick_volume": "tick_volume",
            "spread": "spread",
            "real_volume": "real_volume"
        })
        
        # Compute Dollar Volume / Volume estimation
        df["volume"] = df["tick_volume"].astype(float)
        
        return df

    def get_pair_bars(
        self,
        symbol_y: str,
        symbol_x: str,
        timeframe: str = "H1",
        n_bars: int = 1500
    ) -> pd.DataFrame:
        """
        Fetches and synchronizes historical bars for a cointegrated pair (Y, X).
        Performs inner join to ensure strict point-in-time date alignment.
        """
        df_y = self.get_historical_bars(symbol_y, timeframe=timeframe, n_bars=n_bars)
        df_x = self.get_historical_bars(symbol_x, timeframe=timeframe, n_bars=n_bars)
        
        # Suffix columns
        df_y = df_y.add_prefix("y_")
        df_x = df_x.add_prefix("x_")
        
        # Inner join alignment
        merged = df_y.join(df_x, how="inner").dropna()
        print(f"[Apeiron MT5] Aligned {len(merged)} bars ({timeframe}) for pair ({symbol_y}, {symbol_x})")
        return merged

    def get_market_watch_matrix(
        self,
        symbols: List[str],
        timeframe: str = "H1",
        n_bars: int = 1000,
        price_type: str = "close"
    ) -> pd.DataFrame:
        """
        Fetches synchronous price matrix for multiple symbols from Market Watch.
        Used for Cross-Asset PCA, Covariance Estimation, and Market Factor extraction.
        """
        self.connect()
        price_dict = {}
        
        for sym in symbols:
            try:
                df = self.get_historical_bars(sym, timeframe=timeframe, n_bars=n_bars)
                price_dict[sym] = df[price_type]
            except Exception as e:
                print(f"[Apeiron MT5] Warning: Skipping symbol '{sym}' due to: {e}")
                
        matrix = pd.DataFrame(price_dict).ffill().bfill().dropna()
        print(f"[Apeiron MT5] Matrix loaded: {matrix.shape[1]} symbols across {len(matrix)} bars.")
        return matrix

    def get_account_summary(self) -> Dict[str, any]:
        """Fetches account equity, balance, leverage, and margin details."""
        if not MT5_AVAILABLE or not self._is_initialized:
            return {"balance": 10000.0, "equity": 10000.0, "margin": 0.0, "free_margin": 10000.0, "leverage": 100}
            
        acc = mt5.account_info()
        if acc is None:
            return {"balance": 10000.0, "equity": 10000.0, "margin": 0.0, "free_margin": 10000.0, "leverage": 100}
            
        return {
            "login": acc.login,
            "balance": float(acc.balance),
            "equity": float(acc.equity),
            "margin": float(acc.margin),
            "free_margin": float(acc.margin_free),
            "margin_level": float(acc.margin_level) if acc.margin > 0 else 1000.0,
            "leverage": int(acc.leverage),
            "currency": acc.currency,
            "server": acc.server
        }
