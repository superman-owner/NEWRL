"""
Project Apeiron - Smart Order Slicing & TWAP Engine
Converts Fractional Kelly Dollar Allocations to Broker-Compliant Lot Sizes
and slices institutional block orders into TWAP micro-orders.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


class SmartOrderSlicer:
    r"""
    Smart Order Slicer & Lot Normalizer:
    1. Enforces broker volume constraints (min_lot, max_lot, volume_step).
    2. Calculates beta-hedged lot sizes for 2-Leg StatArb.
    3. Divides large block orders into TWAP micro-slices to reduce Market Impact.
    """
    def __init__(
        self,
        min_lot: float = 0.01,
        max_lot: float = 20.0,
        volume_step: float = 0.01,
        contract_size: float = 100000.0
    ):
        self.min_lot = float(min_lot)
        self.max_lot = float(max_lot)
        self.step = float(volume_step)
        self.contract_size = float(contract_size)

    def normalize_lot(self, raw_lot: float) -> float:
        """
        Rounds raw lot to the nearest valid broker volume_step within [min_lot, max_lot].
        """
        if raw_lot < self.min_lot:
            return 0.0
            
        steps = round(raw_lot / self.step)
        lot = steps * self.step
        lot = float(np.clip(lot, self.min_lot, self.max_lot))
        return round(lot, 2)

    def calculate_pairs_lots(
        self,
        account_equity: float,
        kelly_fraction: float,
        price_y: float,
        price_x: float,
        dynamic_beta: float,
        leverage_scale: float = 1.0
    ) -> Dict[str, float]:
        r"""
        Calculates mathematically hedged lot sizes for Leg Y and Leg X:
          \text{Notional}_Y = \text{Equity} \times f^* \times \text{LeverageScale}
          \text{Notional}_X = \beta_t \times \text{Notional}_Y
        """
        f = max(float(kelly_fraction), 0.0)
        beta = max(float(dynamic_beta), 0.01)
        
        target_dollar_y = account_equity * f * leverage_scale
        
        # Raw lots for Leg Y
        raw_lots_y = target_dollar_y / (self.contract_size * max(price_y, 0.001))
        norm_lots_y = self.normalize_lot(raw_lots_y)
        
        if norm_lots_y == 0.0:
            return {"lots_y": 0.0, "lots_x": 0.0, "notional_y": 0.0, "notional_x": 0.0}
            
        # Hedged notional and lots for Leg X
        actual_notional_y = norm_lots_y * self.contract_size * price_y
        target_notional_x = beta * actual_notional_y
        raw_lots_x = target_notional_x / (self.contract_size * max(price_x, 0.001))
        norm_lots_x = self.normalize_lot(raw_lots_x)
        
        actual_notional_x = norm_lots_x * self.contract_size * price_x
        
        return {
            "lots_y": norm_lots_y,
            "lots_x": norm_lots_x,
            "notional_y": round(actual_notional_y, 2),
            "notional_x": round(actual_notional_x, 2),
            "hedge_ratio": round(norm_lots_x / norm_lots_y, 4) if norm_lots_y > 0 else 0.0
        }

    def slice_twap(self, total_lots: float, n_slices: int = 3) -> List[float]:
        """
        Slices total lot size into n_slices sub-orders that sum exactly to total_lots.
        """
        tot = self.normalize_lot(total_lots)
        if tot <= self.min_lot or n_slices <= 1:
            return [tot]
            
        n = min(n_slices, int(tot / self.min_lot))
        base_lot = self.normalize_lot(tot / n)
        
        slices = [base_lot] * (n - 1)
        remaining = round(tot - sum(slices), 2)
        slices.append(self.normalize_lot(remaining))
        
        return [s for s in slices if s >= self.min_lot]
