"""Single-writer Windows MT5 execution agent with idempotent commands."""

from __future__ import annotations

import hmac
import threading

from fastapi import FastAPI, HTTPException, Query, Request

from src.execution.mt5_router import MT5OrderRouter, MT5_AVAILABLE
from src.data.mt5_loader import MT5DataLoader

from .config import Settings
from .database import Database
from .schemas import AgentExecutionRequest
from .schemas import Timeframe, normalize_symbol
from .json_utils import to_jsonable
from .logging_config import configure_logging


settings = Settings.from_env()
configure_logging(settings.log_level, json_logs=settings.is_production)
database = Database(settings.database_url)
database.migrate()
execution_lock = threading.RLock()
app = FastAPI(title="Apeiron MT5 Execution Agent", docs_url=None, redoc_url=None, openapi_url=None)


def authorize(request: Request) -> None:
    authorization = request.headers.get("Authorization", "")
    supplied = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not settings.mt5_agent_token or not hmac.compare_digest(supplied, settings.mt5_agent_token):
        raise HTTPException(status_code=401, detail="Invalid execution-agent token")


@app.get("/healthz")
def healthz(request: Request):
    authorize(request)
    if not MT5_AVAILABLE:
        database.heartbeat("mt5-primary", "degraded", {"single_writer": True, "mt5_package": False})
        raise HTTPException(status_code=503, detail="MetaTrader5 package is unavailable")
    with execution_lock:
        router = MT5OrderRouter(magic_number=10101)
        connected = router.connect()
        router.disconnect()
    status_value = "ready" if connected else "degraded"
    database.heartbeat("mt5-primary", status_value, {"single_writer": True, "connected": connected})
    if not connected:
        raise HTTPException(status_code=503, detail="MT5 terminal is disconnected")
    return {"status": "ok", "agent": "mt5-primary", "single_writer": True, "connected": True}


@app.post("/v1/execute")
def execute(payload: AgentExecutionRequest, request: Request):
    authorize(request)
    if not MT5_AVAILABLE:
        raise HTTPException(status_code=503, detail="MetaTrader5 package is unavailable")
    reservation, is_new = database.reserve_execution(payload.idempotency_key, payload.action, payload.model_dump())
    if not is_new:
        return {"status": "duplicate", "command": reservation}

    with execution_lock:
        router = MT5OrderRouter(magic_number=10101)
        try:
            if not router.connect():
                raise RuntimeError("MT5 terminal connection failed")
            if payload.action == "EMERGENCY_CLOSE":
                result = router.close_all_positions()
            elif payload.action == "GET_POSITIONS":
                result = router.get_open_positions().to_dict(orient="records")
            else:
                result = router.close_position(int(payload.ticket))
            if payload.action in {"EMERGENCY_CLOSE", "CLOSE_POSITION"}:
                remaining = router.get_open_positions()
                if payload.action == "EMERGENCY_CLOSE" and not remaining.empty:
                    raise RuntimeError("Emergency reconciliation found positions still open")
                if payload.action == "CLOSE_POSITION" and not remaining.empty and int(payload.ticket) in set(remaining.get("ticket", [])):
                    raise RuntimeError("Position reconciliation found the closed ticket still open")
                if isinstance(result, dict):
                    result["reconciliation"] = {"passed": True, "remaining_positions": len(remaining)}
            result = to_jsonable(result)
            database.complete_execution(payload.idempotency_key, "succeeded", result_value=result)
            database.heartbeat("mt5-primary", "ready", {"last_action": payload.action})
            return {"status": "success", "result": result, "idempotency_key": payload.idempotency_key}
        except Exception:
            database.complete_execution(payload.idempotency_key, "failed", error="Execution command failed")
            database.heartbeat("mt5-primary", "degraded", {"last_action": payload.action})
            raise HTTPException(status_code=502, detail="MT5 execution command failed")
        finally:
            router.disconnect()


@app.get("/v1/bars")
def historical_bars(request: Request, symbol: str, timeframe: Timeframe = "M5", n_bars: int = Query(default=300, ge=50, le=20_000)):
    authorize(request)
    if not MT5_AVAILABLE:
        raise HTTPException(status_code=503, detail="MetaTrader5 package is unavailable")
    try:
        clean_symbol = normalize_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    with execution_lock:
        loader = MT5DataLoader()
        try:
            if not loader.connect():
                raise HTTPException(status_code=503, detail="MT5 terminal is disconnected")
            bars = loader.get_historical_bars(clean_symbol, timeframe, n_bars).reset_index()
            return {"status": "success", "symbol": clean_symbol, "timeframe": timeframe, "bars": to_jsonable(bars.to_dict(orient="records"))}
        finally:
            loader.disconnect()


@app.get("/v1/symbol/{symbol}")
def symbol_info(symbol: str, request: Request):
    authorize(request)
    if not MT5_AVAILABLE:
        raise HTTPException(status_code=503, detail="MetaTrader5 package is unavailable")
    try:
        clean_symbol = normalize_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    with execution_lock:
        loader = MT5DataLoader()
        try:
            if not loader.connect():
                raise HTTPException(status_code=503, detail="MT5 terminal is disconnected")
            return {"status": "success", "data": to_jsonable(loader.get_symbol_info(clean_symbol))}
        finally:
            loader.disconnect()


@app.get("/v1/snapshot")
def market_snapshot(request: Request, symbols: str, timeframe: Timeframe = "M5", n_bars: int = Query(default=60, ge=30, le=500)):
    authorize(request)
    if not MT5_AVAILABLE:
        raise HTTPException(status_code=503, detail="MetaTrader5 package is unavailable")
    try:
        symbol_list = [normalize_symbol(item) for item in symbols.split(",") if item.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not symbol_list or len(symbol_list) > 20:
        raise HTTPException(status_code=422, detail="symbols must contain 1-20 valid symbols")
    with execution_lock:
        loader = MT5DataLoader()
        router = MT5OrderRouter(magic_number=10101)
        try:
            if not loader.connect():
                raise HTTPException(status_code=503, detail="MT5 terminal is disconnected")
            matrix = loader.get_market_watch_matrix(symbol_list, timeframe=timeframe, n_bars=n_bars).reset_index()
            account = loader.get_account_summary()
            positions = router.get_open_positions().to_dict(orient="records")
            return {"status": "success", "price_matrix": to_jsonable(matrix.to_dict(orient="records")), "account": to_jsonable(account), "positions": to_jsonable(positions)}
        finally:
            router.disconnect()
            loader.disconnect()
