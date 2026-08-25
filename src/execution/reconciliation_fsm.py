"""
Project Apeiron - 2-Leg Order Lifecycle & Reconciliation Finite State Machine (FSM)
Manages the complete lifecycle of atomic 2-leg StatArb orders, handles broker requotes (10004),
and automatically reconciles or rolls back orphaned legs to guarantee portfolio integrity.
"""

import time
from enum import Enum
from typing import Dict, Optional, Tuple, Any


class FSMState(Enum):
    IDLE = "IDLE"
    PENDING_SUBMIT = "PENDING_SUBMIT"
    LEG_Y_SUBMITTED = "LEG_Y_SUBMITTED"
    LEG_Y_FILLED = "LEG_Y_FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"  # Orphaned Leg Danger!
    RETRYING = "RETRYING"
    RECONCILED = "RECONCILED"              # Both legs successfully filled
    FAILED_ROLLEDBACK = "FAILED_ROLLEDBACK" # Leg X failed, Leg Y rolled back safely
    ERROR_UNHEDGED = "ERROR_UNHEDGED"      # Emergency alert


class OrderReconciliationFSM:
    r"""
    Finite State Machine (FSM) for 2-Leg Pairs Execution:
    Transitions:
      IDLE -> PENDING_SUBMIT -> LEG_Y_SUBMITTED -> LEG_Y_FILLED -> RECONCILED
                                                -> PARTIALLY_FILLED -> RETRYING -> RECONCILED
                                                                                -> FAILED_ROLLEDBACK
    """
    def __init__(self, max_retries: int = 3, retry_delay_sec: float = 0.25):
        self.state = FSMState.IDLE
        self.max_retries = int(max_retries)
        self.delay = float(retry_delay_sec)
        
        self.leg_y_ticket: Optional[int] = None
        self.leg_x_ticket: Optional[int] = None
        self.history: list = []

    def _log_state(self, new_state: FSMState, message: str = ""):
        self.state = new_state
        self.history.append({
            "timestamp": time.time(),
            "state": new_state.value,
            "message": message
        })

    def execute_pairs_trade(
        self,
        router: any,
        symbol_y: str,
        symbol_x: str,
        action_y: str,  # "BUY" or "SELL"
        action_x: str,  # "SELL" or "BUY"
        volume_y: float,
        volume_x: float,
        comment: str = "Apeiron-FSM"
    ) -> Dict[str, any]:
        """
        Executes atomic 2-leg pairs trade with FSM state tracking, requote retries, and rollback.
        """
        self._log_state(FSMState.PENDING_SUBMIT, f"Initiating pairs: {action_y} {volume_y} {symbol_y} & {action_x} {volume_x} {symbol_x}")
        
        # 1. Submit Leg Y
        self._log_state(FSMState.LEG_Y_SUBMITTED, f"Sending Leg Y: {symbol_y}")
        res_y = router.send_order(symbol_y, action_y, volume_y, comment=f"{comment}-Y")
        
        if not res_y.get("success", False):
            self._log_state(FSMState.IDLE, f"Leg Y failed ({res_y.get('reason')}). Zero exposure incurred.")
            return {
                "success": False,
                "state": self.state.value,
                "reason": f"Leg Y ({symbol_y}) rejected: {res_y.get('reason')}",
                "leg_y": res_y,
                "leg_x": None
            }
            
        self.leg_y_ticket = res_y.get("ticket")
        self._log_state(FSMState.LEG_Y_FILLED, f"Leg Y filled (Ticket #{self.leg_y_ticket}). Now executing Leg X.")
        
        # 2. Submit Leg X with Auto-Retry on Requotes
        res_x = None
        for attempt in range(1, self.max_retries + 1):
            if attempt > 1:
                self._log_state(FSMState.RETRYING, f"Re-trying Leg X ({symbol_x}) - Attempt {attempt}/{self.max_retries}")
                time.sleep(self.delay)
                
            res_x = router.send_order(symbol_x, action_x, volume_x, deviation_points=25 + attempt * 5, comment=f"{comment}-X")
            
            if res_x.get("success", False):
                self.leg_x_ticket = res_x.get("ticket")
                self._log_state(FSMState.RECONCILED, f"Leg X filled (Ticket #{self.leg_x_ticket}). Pairs reconciled 100%.")
                return {
                    "success": True,
                    "state": self.state.value,
                    "leg_y": res_y,
                    "leg_x": res_x,
                    "ticket_y": self.leg_y_ticket,
                    "ticket_x": self.leg_x_ticket,
                    "history": self.history
                }
                
        # 3. Leg X permanently failed -> Handle Orphaned Leg Y
        self._log_state(FSMState.PARTIALLY_FILLED, f"Leg X failed after {self.max_retries} attempts! Initiating emergency rollback on Leg Y.")
        
        # Emergency Rollback: Liquidate Leg Y ticket
        rollback_success = False
        if self.leg_y_ticket:
            rollback_res = router.close_position(self.leg_y_ticket)
            rollback_success = rollback_res.get("success", False)
            
        if rollback_success:
            self._log_state(FSMState.FAILED_ROLLEDBACK, "Rollback successful. Leg Y closed. Net exposure = 0.")
        else:
            self._log_state(FSMState.ERROR_UNHEDGED, "EMERGENCY: Rollback failed! Leg Y is unhedged!")
            
        return {
            "success": False,
            "state": self.state.value,
            "reason": f"Leg X failed after {self.max_retries} attempts. Leg Y rollback status: {rollback_success}",
            "leg_y": res_y,
            "leg_x": res_x,
            "history": self.history
        }
