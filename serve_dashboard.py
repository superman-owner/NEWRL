"""Compatibility launcher for the FastAPI-based Apeiron backend."""

from __future__ import annotations

import hmac
import os
import sys

import uvicorn

from backend.config import Settings
from backend.main import app


class ApeironDashboardHandler:
    """Legacy auth helper retained for downstream imports and regression tests."""

    headers: object

    def _is_command_authorized(self) -> bool:
        expected = os.environ.get("APEIRON_COMMAND_TOKEN", "")
        if not expected:
            return False
        supplied = self.headers.get("X-Apeiron-Token", "")
        authorization = self.headers.get("Authorization", "")
        if authorization.startswith("Bearer "):
            supplied = authorization[7:]
        return hmac.compare_digest(supplied, expected)


def run_server(port: int | None = None, host: str | None = None) -> None:
    settings = Settings.from_env()
    selected_host = host or settings.host
    selected_port = port or settings.port
    print("=" * 85)
    print(" PROJECT APEIRON: FASTAPI QUANT CONTROL PLANE")
    print(f" -> Dashboard URL: http://{selected_host}:{selected_port}")
    print(" -> Health: /healthz | Readiness: /readyz | API docs (development): /api/docs")
    print("=" * 85)
    uvicorn.run(app, host=selected_host, port=selected_port, log_level=settings.log_level.lower())


if __name__ == "__main__":
    cli_port = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_server(port=cli_port)
