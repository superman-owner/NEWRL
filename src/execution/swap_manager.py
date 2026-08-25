"""
Project Apeiron - Swap Rate & Overnight Financing Cost Manager
Tracks overnight interest differentials, calculates 3-day rollover drag,
and supports configurable Swap-Free broker accounts.
"""

from typing import Dict, Optional, Tuple

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class SwapCostManager:
    r"""
    Swap Rate & Overnight Financing Manager:
    1. Calculates daily holding interest for Long/Short positions.
    2. Accounts for 3-Day Triple Swap days (typically Wednesday).
    3. Supports toggleable Swap-Free accounts (is_swap_free = True -> Zero Cost).
    4. Evaluates net alpha profitability after overnight financing drag.
    """
    def __init__(self, is_swap_free: bool = False, max_swap_drag_ratio: float = 0.35):
        self.is_swap_free = bool(is_swap_free)
        self.max_swap_drag_ratio = float(max_swap_drag_ratio)

    def set_swap_free_mode(self, enabled: bool):
        """Toggles Swap-Free mode on or off."""
        self.is_swap_free = bool(enabled)

    def get_symbol_swap_info(self, symbol: str) -> Dict[str, any]:
        """
        Retrieves real-time swap parameters from MT5 broker terminal.
        """
        if self.is_swap_free:
            return {
                "symbol": symbol,
                "swap_long": 0.0,
                "swap_short": 0.0,
                "swap_rollover3days": 3,
                "is_swap_free": True
            }
            
        if not MT5_AVAILABLE:
            return {
                "symbol": symbol,
                "swap_long": -3.5,
                "swap_short": +1.2,
                "swap_rollover3days": 3,
                "is_swap_free": False
            }
            
        sym_info = mt5.symbol_info(symbol)
        if sym_info is None:
            return {
                "symbol": symbol,
                "swap_long": 0.0,
                "swap_short": 0.0,
                "swap_rollover3days": 3,
                "is_swap_free": False
            }
            
        return {
            "symbol": symbol,
            "swap_long": float(sym_info.swap_long),
            "swap_short": float(sym_info.swap_short),
            "swap_mode": int(sym_info.swap_mode),
            "swap_rollover3days": int(sym_info.swap_rollover3days),
            "is_swap_free": False
        }

    def calculate_pair_daily_swap(
        self,
        symbol_y: str,
        symbol_x: str,
        action_y: str,  # "BUY" or "SELL"
        action_x: str,  # "SELL" or "BUY"
        volume_y: float,
        volume_x: float,
        point_value_per_lot_y: float = 10.0,
        point_value_per_lot_x: float = 10.0
    ) -> Dict[str, any]:
        """
        Calculates expected daily swap dollar cost/gain for a 2-leg pairs trade.
        """
        if self.is_swap_free:
            return {
                "daily_swap_dollars": 0.0,
                "is_swap_free": True,
                "leg_y_swap": 0.0,
                "leg_x_swap": 0.0,
                "triple_swap_day": "Wednesday"
            }
            
        info_y = self.get_symbol_swap_info(symbol_y)
        info_x = self.get_symbol_swap_info(symbol_x)
        
        # Determine applicable swap rate
        rate_y = info_y["swap_long"] if action_y.upper() == "BUY" else info_y["swap_short"]
        rate_x = info_x["swap_long"] if action_x.upper() == "BUY" else info_x["swap_short"]
        
        # Approximate dollar swap per day: rate * volume * point_value
        swap_dollars_y = rate_y * volume_y * (point_value_per_lot_y / 10.0)
        swap_dollars_x = rate_x * volume_x * (point_value_per_lot_x / 10.0)
        net_daily_swap = float(swap_dollars_y + swap_dollars_x)
        
        rollover_day_map = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
        triple_day = rollover_day_map.get(info_y.get("swap_rollover3days", 2), "Wednesday")
        
        return {
            "daily_swap_dollars": round(net_daily_swap, 2),
            "is_swap_free": False,
            "leg_y_swap": round(swap_dollars_y, 2),
            "leg_x_swap": round(swap_dollars_x, 2),
            "is_positive_carry": net_daily_swap >= 0.0,
            "triple_swap_day": triple_day
        }

    def evaluate_trade_viability(
        self,
        expected_gross_alpha_dollars: float,
        expected_holding_days: float,
        daily_swap_dollars: float
    ) -> Dict[str, any]:
        """
        Evaluates if net alpha remains sufficiently positive after holding costs.
        """
        if self.is_swap_free:
            return {
                "is_viable": True,
                "net_alpha_dollars": expected_gross_alpha_dollars,
                "swap_drag_ratio": 0.0,
                "reason": "Swap-Free broker: Zero financing drag"
            }
            
        total_projected_swap = daily_swap_dollars * max(expected_holding_days, 1.0)
        net_alpha = expected_gross_alpha_dollars + total_projected_swap # total_projected_swap is negative if cost
        
        if expected_gross_alpha_dollars <= 0.0:
            return {"is_viable": False, "net_alpha_dollars": net_alpha, "swap_drag_ratio": 1.0, "reason": "Gross alpha is non-positive"}
            
        if total_projected_swap < 0:
            drag_ratio = abs(total_projected_swap) / expected_gross_alpha_dollars
        else:
            drag_ratio = 0.0 # Positive carry earns money
            
        is_viable = bool(drag_ratio <= self.max_swap_drag_ratio and net_alpha > 0)
        
        return {
            "is_viable": is_viable,
            "net_alpha_dollars": round(net_alpha, 2),
            "total_projected_swap": round(total_projected_swap, 2),
            "swap_drag_ratio": round(drag_ratio * 100, 1),
            "reason": "Viable trade" if is_viable else f"Swap drag too high ({drag_ratio*100:.1f}% > {self.max_swap_drag_ratio*100:.1f}% limit)"
        }
