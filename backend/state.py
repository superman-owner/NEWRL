"""Thread-safe process state used until durable state storage is introduced."""

from __future__ import annotations

from threading import RLock
from typing import Any

from .database import Database


class ServerState:
    def __init__(self, database: Database | None = None) -> None:
        self._lock = RLock()
        self._database = database
        self._data: dict[str, Any] = {
            "active_target_symbol": "XAUUSD",
            "active_pair": ("XAUUSD", "AUDUSD"),
            "is_auto_trading": False,
            "is_swap_free": True,
            "last_trade_action": "STANDBY",
            "symbols": ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF"],
        }
        if database is not None:
            for key, default in tuple(self._data.items()):
                stored = database.get_state(key)
                if stored is None:
                    database.set_state(key, default)
                else:
                    self._data[key] = tuple(stored) if key == "active_pair" else stored

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def set(self, key: str, value: Any) -> Any:
        with self._lock:
            self._data[key] = value
            if self._database is not None:
                self._database.set_state(key, value)
            return value

    def toggle(self, key: str) -> bool:
        with self._lock:
            self._data[key] = not bool(self._data[key])
            if self._database is not None:
                self._database.set_state(key, self._data[key])
            return self._data[key]
