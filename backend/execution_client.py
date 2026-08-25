"""Authenticated control-plane client for the isolated MT5 execution agent."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import urllib.parse
from typing import Any


class MT5AgentClient:
    def __init__(self, base_url: str, token: str, timeout_seconds: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_seconds = timeout_seconds

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token)

    def execute(self, action: str, idempotency_key: str, ticket: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": action, "idempotency_key": idempotency_key}
        if ticket is not None:
            payload["ticket"] = ticket
        return self._request("POST", "/v1/execute", payload)

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/healthz")

    def bars(self, symbol: str, timeframe: str, n_bars: int) -> dict[str, Any]:
        query = urllib.parse.urlencode({"symbol": symbol, "timeframe": timeframe, "n_bars": n_bars})
        return self._request("GET", f"/v1/bars?{query}")

    def snapshot(self, symbols: list[str], timeframe: str, n_bars: int) -> dict[str, Any]:
        query = urllib.parse.urlencode({"symbols": ",".join(symbols), "timeframe": timeframe, "n_bars": n_bars})
        return self._request("GET", f"/v1/snapshot?{query}")

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/symbol/{urllib.parse.quote(symbol, safe='')}")

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("MT5 execution agent is unavailable or returned an invalid response") from exc
