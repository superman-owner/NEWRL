"""
Project Apeiron - MT5 Live Order Router & Execution OMS
Direct bridge to MetaTrader 5 terminal for sending, monitoring, and liquidating
single-asset and 2-leg pairs trades with automatic filling mode detection and rollback safety.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Union, List

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class MT5OrderRouter:
    r"""
    MT5 Live Order Router & OMS:
    1. Sends single and 2-leg pairs market orders.
    2. Auto-detects broker order filling modes (IOC / FOK / Return).
    3. Handles 2-leg rollback safety if one leg fails.
    4. Emergency liquidator (close_all_positions).
    """
    MAGIC_NUMBER = 10101

    def __init__(self, magic_number: int = 10101, simulation_mode: bool = False):
        self.magic = int(magic_number)
        self.simulation_mode = simulation_mode or not MT5_AVAILABLE
        self.connected = False

    def connect(self) -> bool:
        """Connects to local MT5 terminal instance."""
        if self.simulation_mode or not MT5_AVAILABLE:
            self.connected = True
            return True
            
        if not mt5.initialize():
            self.connected = False
            return False
            
        self.connected = True
        return True

    def disconnect(self):
        """Disconnects from MT5 terminal."""
        if MT5_AVAILABLE and self.connected and not self.simulation_mode:
            mt5.shutdown()
        self.connected = False

    def _get_filling_mode(self, symbol: str) -> int:
        """Determines supported order filling mode for broker."""
        if not MT5_AVAILABLE or self.simulation_mode:
            return 1 # IOC
            
        sym_info = mt5.symbol_info(symbol)
        if sym_info is None:
            return mt5.ORDER_FILLING_IOC
            
        filling_flags = sym_info.filling_mode
        # Bit 1 = FOK (1), Bit 2 = IOC (2), Bit 3 = RETURN (4)
        if filling_flags & 2:
            return mt5.ORDER_FILLING_IOC
        elif filling_flags & 1:
            return mt5.ORDER_FILLING_FOK
        elif filling_flags & 4:
            return mt5.ORDER_FILLING_RETURN
        else:
            return mt5.ORDER_FILLING_IOC

    def send_order(
        self,
        symbol: str,
        order_type: str,  # "BUY" or "SELL"
        volume: float,
        price: Optional[float] = None,
        sl: float = 0.0,
        tp: float = 0.0,
        deviation_points: int = 20,
        comment: str = "Apeiron-Live"
    ) -> Dict[str, any]:
        """
        Sends single-leg market order to MT5.
        """
        vol = round(float(volume), 2)
        if vol <= 0.0:
            return {"success": False, "reason": "Volume must be > 0.0"}
            
        action_type = order_type.upper().strip()
        if action_type not in ["BUY", "SELL"]:
            return {"success": False, "reason": f"Invalid order_type: {order_type}"}
            
        if self.simulation_mode:
            # Simulated execution
            fake_ticket = int(time.time() * 1000) % 10000000
            fill_price = price if price is not None else (1.1000 if action_type == "BUY" else 1.0998)
            return {
                "success": True,
                "ticket": fake_ticket,
                "symbol": symbol,
                "type": action_type,
                "volume": vol,
                "price": fill_price,
                "comment": f"[Simulated] {comment}",
                "retcode": 10009
            }
            
        if not self.connected and not self.connect():
            return {"success": False, "reason": "Failed to connect to MT5 terminal"}
            
        # Ensure symbol is selected in Market Watch
        mt5.symbol_select(symbol, True)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {"success": False, "reason": f"Could not retrieve tick quote for {symbol}"}
            
        mt5_order_type = mt5.ORDER_TYPE_BUY if action_type == "BUY" else mt5.ORDER_TYPE_SELL
        exec_price = tick.ask if action_type == "BUY" else tick.bid
        if price is not None and price > 0:
            exec_price = price
            
        filling = self._get_filling_mode(symbol)
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": vol,
            "type": mt5_order_type,
            "price": exec_price,
            "sl": float(sl),
            "tp": float(tp),
            "deviation": int(deviation_points),
            "magic": self.magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        
        result = mt5.order_send(request)
        
        if result is None:
            return {"success": False, "reason": f"order_send returned None for {symbol}"}
            
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {
                "success": False,
                "retcode": result.retcode,
                "reason": f"Order rejected by broker: {result.comment} (code: {result.retcode})"
            }
            
        return {
            "success": True,
            "ticket": result.order,
            "symbol": symbol,
            "type": action_type,
            "volume": result.volume,
            "price": result.price,
            "comment": result.comment,
            "retcode": result.retcode
        }

    def send_pairs_order(
        self,
        symbol_y: str,
        symbol_x: str,
        action_y: str,  # "BUY" or "SELL"
        action_x: str,  # "SELL" or "BUY"
        volume_y: float,
        volume_x: float,
        comment: str = "Apeiron-Pairs"
    ) -> Dict[str, any]:
        """
        Executes atomic 2-leg pairs trade with rollback protection if one leg fails.
        """
        # 1. Execute Leg Y
        res_y = self.send_order(symbol_y, action_y, volume_y, comment=f"{comment}-LegY")
        if not res_y["success"]:
            return {
                "success": False,
                "reason": f"Leg Y ({symbol_y}) failed: {res_y.get('reason')}",
                "leg_y": res_y,
                "leg_x": None
            }
            
        # 2. Execute Leg X
        res_x = self.send_order(symbol_x, action_x, volume_x, comment=f"{comment}-LegX")
        if not res_x["success"]:
            # Close the exact Leg Y position. Sending an opposite market order can
            # create a second position on MT5 hedging accounts instead of rolling back.
            ticket_y = res_y.get("ticket")
            rollback = (
                self.close_position(int(ticket_y))
                if ticket_y is not None
                else {"success": False, "reason": "Leg Y fill returned no position ticket"}
            )
            return {
                "success": False,
                "reason": (
                    f"Leg X ({symbol_x}) failed ({res_x.get('reason')}). "
                    + ("Leg Y was closed." if rollback.get("success") else "CRITICAL: Leg Y rollback failed.")
                ),
                "leg_y": res_y,
                "leg_x": res_x,
                "rollback": rollback,
            }
            
        return {
            "success": True,
            "leg_y": res_y,
            "leg_x": res_x,
            "ticket_y": res_y.get("ticket"),
            "ticket_x": res_x.get("ticket"),
            "message": f"Pairs trade filled: {action_y} {volume_y} {symbol_y} & {action_x} {volume_x} {symbol_x}"
        }

    def get_open_positions(self) -> pd.DataFrame:
        """
        Retrieves all currently open positions belonging to Apeiron magic number.
        """
        if self.simulation_mode or not MT5_AVAILABLE:
            return pd.DataFrame(columns=["ticket", "symbol", "type", "volume", "price_open", "profit", "magic"])
            
        if not self.connected and not self.connect():
            return pd.DataFrame()
            
        positions = mt5.positions_get(magic=self.magic)
        if positions is None or len(positions) == 0:
            return pd.DataFrame()
            
        data = []
        for pos in positions:
            data.append({
                "ticket": pos.ticket,
                "symbol": pos.symbol,
                "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "price_current": pos.price_current,
                "profit": pos.profit,
                "magic": pos.magic,
                "comment": pos.comment
            })
            
        return pd.DataFrame(data)

    def close_position(self, ticket: int) -> Dict[str, any]:
        """Closes a specific open position by ticket."""
        if self.simulation_mode or not MT5_AVAILABLE:
            return {"success": True, "ticket": ticket, "reason": "Simulated close"}
            
        if not self.connected and not self.connect():
            return {"success": False, "reason": "Not connected to MT5"}
            
        positions = mt5.positions_get(ticket=ticket)
        if positions is None or len(positions) == 0:
            return {"success": False, "reason": f"Position #{ticket} not found"}
            
        pos = positions[0]
        close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(pos.symbol)
        close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": pos.ticket,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": close_type,
            "price": close_price,
            "deviation": 20,
            "magic": self.magic,
            "comment": "Apeiron-Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(pos.symbol),
        }
        
        res = mt5.order_send(request)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return {"success": False, "reason": f"Close failed: {getattr(res, 'comment', 'None')}"}
            
        return {"success": True, "ticket": ticket, "profit": pos.profit}

    def close_all_positions(self) -> Dict[str, any]:
        """
        Emergency Kill-Switch: Liquidates all open positions immediately.
        """
        df_pos = self.get_open_positions()
        if df_pos.empty:
            return {"closed_count": 0, "message": "No open positions to close"}
            
        closed = 0
        for ticket in df_pos["ticket"].values:
            res = self.close_position(int(ticket))
            if res["success"]:
                closed += 1
                
        return {
            "closed_count": closed,
            "total_count": len(df_pos),
            "message": f"Liquidated {closed}/{len(df_pos)} positions"
        }
