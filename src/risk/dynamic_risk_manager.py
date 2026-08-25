"""
Project Apeiron - Dynamic Risk & Position Sizing Manager
Implements:
1. Target Volatility Scaling (Garman-Klass / Parkinson / ATR)
2. Half-Kelly Probability Fraction Modulation
3. Account Balance & Margin-to-Lot Quantization for MetaTrader 5
4. Regime-Adaptive ATR Stop-Loss / Take-Profit & Trailing Envelopes
"""

import math
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple


class DynamicRiskManager:
    r"""
    Institutional Risk & Position Sizing Engine:
    
    1. Continuous RL Weight Modulation:
       W_vol = a_t * min( sigma_target / sigma_t, Max_Leverage )
       
    2. Half-Kelly Multiplier:
       f* = lambda * [ p - (1 - p) / b ]
       
    3. Final Lot Size Slicing:
       Lots = Quantize( (Balance * W_vol * f*) / (Price * ContractSize / MarginLeverage), LotStep )
       
    4. Regime-Adaptive ATR Envelopes:
       SL = Price - Direction * k_sl * ATR
       TP = Price + Direction * k_tp * ATR
    """
    def __init__(
        self,
        target_annualized_vol: float = 0.15,
        max_leverage: float = 5.0,
        kelly_lambda: float = 0.50,
        atr_period: int = 14,
        default_account_leverage: float = 100.0
    ):
        self.target_vol = float(target_annualized_vol)
        self.max_leverage = float(max_leverage)
        self.kelly_lambda = float(np.clip(kelly_lambda, 0.05, 1.0))
        self.atr_period = int(atr_period)
        self.account_leverage = float(default_account_leverage)

    def compute_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Computes current ATR (Average True Range) in price units."""
        if len(df) < 2:
            return 1.0
            
        high = df["high"].values
        low = df["low"].values
        close = df["close"].values
        
        tr_list = []
        for i in range(1, len(df)):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i - 1])
            lc = abs(low[i] - close[i - 1])
            tr = max(hl, hc, lc)
            tr_list.append(tr)
            
        tr_series = pd.Series(tr_list)
        atr_val = tr_series.rolling(window=min(period, len(tr_series))).mean().iloc[-1]
        return float(atr_val) if not np.isnan(atr_val) and atr_val > 0 else float(np.mean(tr_list))

    def compute_garman_klass_vol(self, df: pd.DataFrame, window: int = 20) -> float:
        """Computes annualized Garman-Klass Realized Volatility."""
        if len(df) < 5:
            return 0.15
            
        log_hl = np.log(df["high"] / (df["low"] + 1e-8))
        log_co = np.log(df["close"] / (df["open"] + 1e-8))
        
        gk = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
        mean_gk = gk.tail(window).mean()
        
        # Annualize: M15 (252 * 24 * 4 = 24192 bars/year), H1 (252 * 24 = 6048 bars/year)
        bars_per_year = 24192.0
        annualized_vol = np.sqrt(max(mean_gk, 1e-8) * bars_per_year)
        return float(annualized_vol)

    def calculate_position_and_bounds(
        self,
        action_weight: float,
        account_balance: float,
        current_price: float,
        df_ohlcv: pd.DataFrame,
        symbol: str = "XAUUSD",
        contract_size: float = 100.0,
        min_lot: float = 0.01,
        max_lot: float = 20.0,
        lot_step: float = 0.01,
        regime: str = "TRENDING",
        win_rate: float = 0.53,
        profit_factor: float = 1.65
    ) -> Dict[str, Any]:
        """
        Calculates institutional position size, exact lot quantity, and dynamic ATR SL/TP levels.
        """
        act = float(np.clip(action_weight, -1.0, 1.0))
        balance = max(float(account_balance), 10.0)
        price = max(float(current_price), 0.01)
        
        # 1. Action Thresholding
        if abs(act) < 0.05:
            direction = "FLAT"
            dir_mult = 0.0
        elif act > 0:
            direction = "BUY"
            dir_mult = 1.0
        else:
            direction = "SELL"
            dir_mult = -1.0
            
        # 2. Volatility Targeting Scaling Factor
        current_vol = self.compute_garman_klass_vol(df_ohlcv)
        safe_vol = max(current_vol, 0.03)
        vol_multiplier = float(np.clip(self.target_vol / safe_vol, 0.20, self.max_leverage))
        
        # 3. Fractional Kelly Modulation
        p = float(np.clip(win_rate, 0.10, 0.90))
        b = float(max(profit_factor, 0.20))
        raw_kelly = p - (1.0 - p) / b
        kelly_fraction = float(np.clip(self.kelly_lambda * max(raw_kelly, 0.10), 0.10, 1.0))
        
        # 4. Total Capital Allocation
        final_weight = abs(act) * vol_multiplier * kelly_fraction
        allocated_margin = balance * (final_weight / self.account_leverage)
        notional_exposure = balance * final_weight
        
        # 5. Lot Size Conversion & Quantization for MT5
        lot_unit_value = price * contract_size
        raw_lots = (notional_exposure / max(lot_unit_value, 1.0))
        
        if dir_mult == 0.0 or raw_lots < min_lot:
            lot_size = 0.0 if dir_mult == 0.0 else min_lot
        else:
            # Round to lot_step
            steps = round(raw_lots / lot_step)
            lot_size = float(np.clip(steps * lot_step, min_lot, max_lot))
            lot_size = round(lot_size, 2)
            
        # 6. Regime-Adaptive ATR Envelopes
        atr_val = self.compute_atr(df_ohlcv, period=self.atr_period)
        
        if regime.upper() in ["TRENDING", "BULL", "BEAR"]:
            k_sl = 1.50
            k_tp = 3.00
            trailing_trigger_atr = 1.50
            trailing_step_atr = 0.50
        elif regime.upper() in ["CHOP", "MEAN_REVERTING", "SIDEWAYS"]:
            k_sl = 1.20
            k_tp = 1.50
            trailing_trigger_atr = 1.00
            trailing_step_atr = 0.30
        else: # NORMAL / DEFAULT
            k_sl = 1.35
            k_tp = 2.20
            trailing_trigger_atr = 1.20
            trailing_step_atr = 0.40
            
        sl_distance = k_sl * atr_val
        tp_distance = k_tp * atr_val
        
        if direction == "BUY":
            sl_price = round(price - sl_distance, 2)
            tp_price = round(price + tp_distance, 2)
        elif direction == "SELL":
            sl_price = round(price + sl_distance, 2)
            tp_price = round(price - tp_distance, 2)
        else:
            sl_price = 0.0
            tp_price = 0.0
            
        risk_per_trade_usd = (lot_size * contract_size * sl_distance) if dir_mult != 0 else 0.0
        risk_per_trade_pct = (risk_per_trade_usd / balance) * 100.0 if balance > 0 else 0.0
        
        return {
            "symbol": symbol,
            "direction": direction,
            "action_raw": act,
            "recommended_lot": lot_size if dir_mult != 0 else 0.0,
            "current_price": price,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "sl_distance": round(sl_distance, 2),
            "tp_distance": round(tp_distance, 2),
            "risk_reward_ratio": round(k_tp / k_sl, 2),
            "trailing_trigger_distance": round(trailing_trigger_atr * atr_val, 2),
            "trailing_step_distance": round(trailing_step_atr * atr_val, 2),
            "atr_14": round(atr_val, 2),
            "volatility_annualized": round(current_vol, 4),
            "vol_target_multiplier": round(vol_multiplier, 2),
            "kelly_multiplier": round(kelly_fraction, 2),
            "risk_per_trade_usd": round(risk_per_trade_usd, 2),
            "risk_per_trade_pct": round(risk_per_trade_pct, 2),
            "regime_mode": regime
        }
