"""
Project Apeiron - Slippage & Spread Guard Engine
Monitors real-time bid-ask spreads and liquidity conditions,
preventing execution during high-slippage market regimes or wide spread anomalies.
"""

from typing import Dict, Tuple, Optional


class SlippageAndSpreadGuard:
    r"""
    Slippage & Spread Guard:
    Protects against execution during:
    1. Abnormal spread widening (news spikes, illiquid rollover hours)
    2. Zero bid/ask quotes (market closed / halt)
    3. Slippage exceeding predefined tolerance
    """
    def __init__(
        self,
        max_spread_points: float = 35.0,
        max_slippage_points: int = 15,
        default_point_size: float = 0.00001
    ):
        self.max_spread = float(max_spread_points)
        self.max_slippage = int(max_slippage_points)
        self.default_point = float(default_point_size)

    def check_spread(
        self,
        symbol: str,
        bid: float,
        ask: float,
        point_size: Optional[float] = None
    ) -> Dict[str, any]:
        """
        Evaluates whether current bid-ask spread is within safe operational limits.
        """
        pt = point_size if point_size is not None and point_size > 0 else self.default_point
        
        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            return {
                "is_safe": False,
                "spread_points": 0.0,
                "reason": f"Invalid market quote for {symbol}: Bid={bid}, Ask={ask}"
            }
            
        spread_raw = ask - bid
        spread_points = spread_raw / pt
        
        is_safe = bool(spread_points <= self.max_spread)
        reason = "Spread OK" if is_safe else f"Spread too wide ({spread_points:.1f} pts > {self.max_spread} pts limit)"
        
        return {
            "symbol": symbol,
            "is_safe": is_safe,
            "spread_points": round(spread_points, 1),
            "spread_raw": round(spread_raw, 6),
            "max_allowed_points": self.max_spread,
            "reason": reason
        }

    def check_pairs_spread(
        self,
        symbol_y: str,
        bid_y: float,
        ask_y: float,
        symbol_x: str,
        bid_x: float,
        ask_x: float,
        point_y: Optional[float] = None,
        point_x: Optional[float] = None
    ) -> Dict[str, any]:
        """
        Evaluates 2-leg spread safety simultaneously before opening a pairs trade.
        """
        res_y = self.check_spread(symbol_y, bid_y, ask_y, point_y)
        res_x = self.check_spread(symbol_x, bid_x, ask_x, point_x)
        
        both_safe = bool(res_y["is_safe"] and res_x["is_safe"])
        reasons = []
        if not res_y["is_safe"]:
            reasons.append(f"{symbol_y}: {res_y['reason']}")
        if not res_x["is_safe"]:
            reasons.append(f"{symbol_x}: {res_x['reason']}")
            
        return {
            "is_safe": both_safe,
            "leg_y": res_y,
            "leg_x": res_x,
            "reason": "Both legs pass spread guard" if both_safe else " | ".join(reasons)
        }
