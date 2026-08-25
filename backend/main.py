"""FastAPI application for the Apeiron dashboard and quant control plane."""

from __future__ import annotations

import hmac
import hashlib
import json
import logging
import uuid
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from redis import Redis

from .auth import AuthService, Principal, SESSION_COOKIE
from .broker import RedisJobBroker
from .config import Settings
from .database import Database
from .jobs import JobCapacityError, JobManager
from .logging_config import configure_logging
from .rate_limit import LoginRateLimiter
from .schemas import (
    AgentHeartbeatRequest,
    CommandRequest,
    LoginRequest,
    ModelTransitionRequest,
    RLTrainRequest,
    RiskRequest,
    StressTestRequest,
    UserUpsertRequest,
    normalize_symbol,
)
from .json_utils import to_jsonable
from .services import ApeironServices, resolve_static_dir
from .state import ServerState


logger = logging.getLogger("apeiron.api")
REQUEST_COUNT = Counter("apeiron_http_requests_total", "HTTP requests", ["method", "path", "status"])
REQUEST_LATENCY = Histogram("apeiron_http_request_duration_seconds", "HTTP request latency", ["method", "path"])


def _supplied_token(request: Request) -> str:
    authorization = request.headers.get("Authorization", "")
    if authorization.startswith("Bearer "):
        return authorization[7:]
    return request.headers.get("X-Apeiron-Token", "")


def require_api_access(request: Request) -> Principal:
    settings: Settings = request.app.state.settings
    expected = settings.api_token
    supplied = _supplied_token(request)
    if expected and hmac.compare_digest(supplied, expected):
        principal = Principal("api-service", "service", "api_token")
    else:
        principal = request.app.state.auth.authenticate_session(request.cookies.get(SESSION_COOKIE, ""))
        if principal is None and not expected and not settings.is_production:
            principal = Principal("local-development", "admin", "development")
    if principal is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and principal.auth_type == "session":
        supplied_csrf = request.headers.get("X-CSRF-Token", "")
        if not principal.csrf_token or not hmac.compare_digest(supplied_csrf, principal.csrf_token):
            raise HTTPException(status_code=403, detail="Missing or invalid CSRF token")
    request.state.principal = principal
    return principal


def require_role(minimum_role: str) -> Callable[[Request], Principal]:
    def dependency(request: Request) -> Principal:
        principal = require_api_access(request)
        if not principal.allows(minimum_role):
            raise HTTPException(status_code=403, detail=f"Role '{minimum_role}' or higher is required")
        return principal
    return dependency


def require_emergency_access(request: Request) -> None:
    settings: Settings = request.app.state.settings
    supplied = request.headers.get("X-Apeiron-Command-Token", "")
    if not supplied and settings.command_token == settings.api_token:
        supplied = _supplied_token(request)
    if not settings.command_token or not hmac.compare_digest(supplied, settings.command_token):
        raise HTTPException(status_code=403, detail="Emergency command is disabled or unauthorized")


def _sse_stream(app: FastAPI, job_id: str):
    record = app.state.jobs.get(job_id)
    if record is None:
        return
    for event in app.state.jobs.iter_events(record):
        yield f"data: {json.dumps(to_jsonable(event), separators=(',', ':'))}\n\n"


def _submit_training(app: FastAPI, request: RLTrainRequest):
    services: ApeironServices = app.state.services
    return app.state.jobs.submit(
        "rl_training",
        request.model_dump(),
        lambda emit, cancel: services.run_training(request, emit, cancel),
    )


def _submit_stress_test(app: FastAPI, request: StressTestRequest):
    services: ApeironServices = app.state.services
    return app.state.jobs.submit(
        "walk_forward_stress_test",
        request.model_dump(),
        lambda emit, cancel: services.run_stress_test(request, emit, cancel),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or Settings.from_env()
    active_settings.validate_startup()
    configure_logging(active_settings.log_level, json_logs=active_settings.is_production)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.jobs.shutdown()
        app.state.database.close()

    app = FastAPI(
        title="Project Apeiron API",
        version="0.1.0",
        docs_url="/api/docs" if not active_settings.is_production else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if not active_settings.is_production else None,
        lifespan=lifespan,
    )
    database = Database(active_settings.database_url)
    database.migrate()
    auth = AuthService(database, active_settings.session_ttl_seconds, active_settings.session_secret)
    auth.bootstrap_admin(active_settings.admin_username, active_settings.admin_password)
    app.state.settings = active_settings
    app.state.database = database
    app.state.auth = auth
    app.state.broker = RedisJobBroker(active_settings.redis_url) if active_settings.redis_url else None
    app.state.redis = app.state.broker.client if app.state.broker is not None else None
    app.state.login_limiter = LoginRateLimiter(
        app.state.redis,
        active_settings.login_max_attempts,
        active_settings.login_window_seconds,
    )
    app.state.server_state = ServerState(database)
    app.state.services = ApeironServices(active_settings.project_root, app.state.server_state, database, active_settings)
    app.state.jobs = JobManager(active_settings.max_workers, active_settings.max_queued_jobs, database, app.state.broker)
    app.state.jobs.recover({
        "rl_training": lambda params: (
            lambda emit, cancel: app.state.services.run_training(RLTrainRequest.model_validate(params), emit, cancel)
        ),
        "walk_forward_stress_test": lambda params: (
            lambda emit, cancel: app.state.services.run_stress_test(StressTestRequest.model_validate(params), emit, cancel)
        ),
    })

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Apeiron-Token",
            "X-Apeiron-Command-Token",
            "X-CSRF-Token",
            "X-Request-ID",
        ],
        expose_headers=["X-Request-ID", "X-Apeiron-Job-ID"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(active_settings.allowed_hosts))

    @app.middleware("http")
    async def request_safety(request: Request, call_next):
        started = time.perf_counter()
        request_id = request.headers.get("X-Request-ID", "")[:128] or uuid.uuid4().hex
        request.state.request_id = request_id
        content_length = request.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > active_settings.max_request_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"status": "error", "error": "Request body is too large", "request_id": request_id},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "error": "Invalid Content-Length", "request_id": request_id},
                )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        if active_settings.is_production:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        route = request.scope.get("route")
        route_path = getattr(route, "path", request.url.path)
        REQUEST_COUNT.labels(request.method, route_path, str(response.status_code)).inc()
        REQUEST_LATENCY.labels(request.method, route_path).observe(time.perf_counter() - started)
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path != "/api/auth/login":
            principal = getattr(request.state, "principal", None)
            try:
                app.state.database.audit(
                    actor=principal.subject if principal else "anonymous",
                    action=f"{request.method} {route_path}",
                    resource=request.url.path,
                    outcome=str(response.status_code),
                    metadata_value={"client": request.client.host if request.client else None},
                    request_id=request_id,
                )
            except Exception:
                logger.exception("Failed to persist audit event request_id=%s", request_id)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"status": "error", "error": "Request validation failed", "details": to_jsonable(exc.errors())},
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", "unknown")
        logger.exception("Unhandled API error request_id=%s path=%s", request_id, request.url.path, exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": "Internal server error", "request_id": request_id},
        )

    @app.get("/healthz", include_in_schema=False)
    async def healthz():
        return {"status": "ok", "service": "apeiron-api"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz():
        checks = {"database": await run_in_threadpool(app.state.database.health)}
        checks["users"] = (
            bool(await run_in_threadpool(app.state.database.user_count))
            if active_settings.is_production
            else True
        )
        if app.state.redis is not None:
            try:
                checks["redis"] = bool(await run_in_threadpool(app.state.redis.ping))
            except Exception:
                checks["redis"] = False
        else:
            checks["redis"] = not active_settings.is_production or active_settings.allow_embedded_storage
        if app.state.services.execution_agent.configured:
            try:
                agent_health = await run_in_threadpool(app.state.services.execution_agent.health)
                checks["mt5_agent"] = agent_health.get("status") == "ok"
            except Exception:
                checks["mt5_agent"] = False
        else:
            checks["mt5_agent"] = not active_settings.is_production or active_settings.allow_embedded_storage
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not_ready", "environment": active_settings.environment, "checks": checks},
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics(_principal: Principal = Depends(require_role("operator"))):
        if not active_settings.metrics_enabled:
            raise HTTPException(status_code=404, detail="Metrics disabled")
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/auth/login")
    async def login(payload: LoginRequest, response: Response, request: Request):
        client_ip = request.client.host if request.client else "unknown"
        identity = hashlib.sha256(f"{client_ip}:{payload.username.lower()}".encode("utf-8")).hexdigest()
        rate_key = f"apeiron:login:{identity}"
        try:
            allowed = await run_in_threadpool(app.state.login_limiter.allow, rate_key)
        except Exception as exc:
            if active_settings.is_production and not active_settings.allow_embedded_storage:
                raise HTTPException(status_code=503, detail="Authentication rate limiter is unavailable") from exc
            logger.exception("Login rate limiter unavailable; using request denial")
            allowed = False
        if not allowed:
            app.state.database.audit(payload.username, "auth.login", "session", "rate_limited", {}, None)
            raise HTTPException(status_code=429, detail="Too many login attempts; try again later")
        result = await run_in_threadpool(app.state.auth.login, payload.username, payload.password)
        if result is None:
            app.state.database.audit(payload.username, "auth.login", "session", "denied", {}, None)
            raise HTTPException(status_code=401, detail="Invalid username or password")
        token, principal, expires_at = result
        await run_in_threadpool(app.state.login_limiter.reset, rate_key)
        response.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            secure=active_settings.is_production,
            samesite="strict",
            max_age=active_settings.session_ttl_seconds,
            path="/",
        )
        app.state.database.audit(principal.subject, "auth.login", "session", "success", {}, None)
        return {"status": "success", "user": {"username": principal.subject, "role": principal.role, "auth_type": principal.auth_type}, "csrf_token": principal.csrf_token, "expires_at": expires_at}

    @app.get("/api/auth/session")
    async def auth_session(principal: Principal = Depends(require_api_access)):
        return {"authenticated": True, "user": {"username": principal.subject, "role": principal.role, "auth_type": principal.auth_type}, "csrf_token": principal.csrf_token}

    @app.post("/api/auth/logout")
    async def logout(response: Response, principal: Principal = Depends(require_api_access)):
        await run_in_threadpool(app.state.auth.logout, principal)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"status": "success"}

    @app.get("/api/users", dependencies=[Depends(require_role("admin"))])
    async def list_users():
        return {"status": "success", "users": await run_in_threadpool(app.state.database.list_users)}

    @app.post("/api/users", dependencies=[Depends(require_role("admin"))])
    async def upsert_user(payload: UserUpsertRequest):
        password_hash = await run_in_threadpool(app.state.auth.passwords.hash, payload.password)
        user = await run_in_threadpool(app.state.database.upsert_user, payload.username, password_hash, payload.role)
        return {"status": "success", "user": {key: user[key] for key in ("id", "username", "role", "active", "created_at")}}

    @app.post("/api/users/{username}/revoke-sessions", dependencies=[Depends(require_role("admin"))])
    async def revoke_user_sessions(username: str):
        count = await run_in_threadpool(app.state.database.revoke_user_sessions, username)
        return {"status": "success", "revoked_sessions": count}

    @app.get("/api/audit", dependencies=[Depends(require_role("admin"))])
    async def audit_log(limit: Annotated[int, Query(ge=1, le=1000)] = 100):
        return {"status": "success", "events": await run_in_threadpool(app.state.database.list_audit_events, limit)}

    api_access = Depends(require_role("viewer"))
    researcher_access = Depends(require_role("researcher"))
    operator_access = Depends(require_role("operator"))
    admin_access = Depends(require_role("admin"))

    @app.get("/api/symbols", dependencies=[api_access])
    async def symbols():
        return app.state.services.symbols()

    @app.get("/api/live", dependencies=[api_access])
    async def live():
        return await run_in_threadpool(app.state.services.live)

    @app.get("/api/recommend", dependencies=[api_access])
    async def recommend(target: Annotated[str, Query(min_length=3, max_length=20)] = "XAUUSD"):
        try:
            normalized = normalize_symbol(target)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_in_threadpool(app.state.services.recommend, normalized)

    @app.post("/api/command", dependencies=[operator_access])
    async def command(payload: CommandRequest, request: Request, idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=16, max_length=128)] = None):
        if payload.action == "EMERGENCY_CLOSE":
            require_emergency_access(request)
            if active_settings.is_production and not idempotency_key:
                raise HTTPException(status_code=422, detail="Idempotency-Key is required for emergency execution")
        return await run_in_threadpool(app.state.services.command, payload, idempotency_key)

    @app.get("/api/rl/status", dependencies=[api_access])
    async def rl_status():
        return await run_in_threadpool(app.state.services.rl_status)

    @app.get("/api/rl/download", dependencies=[api_access], response_class=FileResponse)
    async def rl_download():
        try:
            model = await run_in_threadpool(app.state.services.verified_production_model)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if model is None:
            raise HTTPException(status_code=404, detail="No production-approved ONNX model is available")
        return FileResponse(model, media_type="application/octet-stream", filename="apeiron_rl_policy.onnx")

    @app.get("/api/rl/auto_tune", dependencies=[api_access])
    async def auto_tune(
        symbol: Annotated[str, Query(min_length=3, max_length=20)] = "XAUUSD",
        timeframe: Literal["M1", "M5", "M15", "M30", "H1", "H4", "D1"] = "M5",
    ):
        try:
            normalized = normalize_symbol(symbol)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_in_threadpool(app.state.services.auto_tune, normalized, timeframe)

    @app.post("/api/rl/jobs", status_code=status.HTTP_202_ACCEPTED, dependencies=[researcher_access])
    async def create_training_job(payload: RLTrainRequest):
        try:
            record = _submit_training(app, payload)
        except JobCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {**record.public(), "status_url": f"/api/jobs/{record.id}", "events_url": f"/api/jobs/{record.id}/events"}

    @app.post("/api/rl/train", status_code=status.HTTP_202_ACCEPTED, dependencies=[researcher_access])
    async def legacy_train(payload: RLTrainRequest):
        return await create_training_job(payload)

    @app.post("/api/rl/train_stream", dependencies=[researcher_access])
    async def legacy_train_stream(payload: RLTrainRequest):
        try:
            record = _submit_training(app, payload)
        except JobCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return StreamingResponse(
            _sse_stream(app, record.id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Apeiron-Job-ID": record.id},
        )

    @app.post("/api/stress_test/jobs", status_code=status.HTTP_202_ACCEPTED, dependencies=[researcher_access])
    async def create_stress_job(payload: StressTestRequest):
        try:
            record = _submit_stress_test(app, payload)
        except JobCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {**record.public(), "status_url": f"/api/jobs/{record.id}", "events_url": f"/api/jobs/{record.id}/events"}

    @app.post("/api/stress_test/run", dependencies=[researcher_access])
    async def legacy_stress_stream(payload: StressTestRequest):
        try:
            record = _submit_stress_test(app, payload)
        except JobCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return StreamingResponse(
            _sse_stream(app, record.id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Apeiron-Job-ID": record.id},
        )

    @app.get("/api/jobs/{job_id}", dependencies=[api_access])
    async def job_status(job_id: str):
        record = app.state.jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found")
        response = record.public()
        if record.status == "succeeded":
            response["result"] = to_jsonable(record.result)
        return response

    @app.get("/api/jobs/{job_id}/events", dependencies=[api_access])
    async def job_events(job_id: str):
        if app.state.jobs.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return StreamingResponse(_sse_stream(app, job_id), media_type="text/event-stream")

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[researcher_access])
    async def cancel_job(job_id: str):
        record = app.state.jobs.cancel(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return record.public()

    @app.post("/api/risk/calculate_position", dependencies=[researcher_access])
    async def calculate_position(payload: RiskRequest):
        return await run_in_threadpool(app.state.services.calculate_risk, payload)

    @app.get("/api/models", dependencies=[api_access])
    async def list_models():
        return {"status": "success", "models": await run_in_threadpool(app.state.database.list_models)}

    @app.post("/api/models/{version}/validate", dependencies=[researcher_access])
    async def validate_model(version: str):
        try:
            result = await run_in_threadpool(app.state.services.validate_candidate, version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "success", "validation": result}

    @app.post("/api/models/{version}/transition", dependencies=[admin_access])
    async def transition_model(version: str, payload: ModelTransitionRequest, principal: Principal = Depends(require_role("admin"))):
        try:
            model = await run_in_threadpool(app.state.services.transition_model, version, payload.target_status, payload.evidence, principal.subject)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "success", "model": model}

    @app.post("/api/internal/agent/heartbeat", include_in_schema=False)
    async def agent_heartbeat(payload: AgentHeartbeatRequest, request: Request):
        authorization = request.headers.get("Authorization", "")
        supplied = authorization[7:] if authorization.startswith("Bearer ") else ""
        if not active_settings.mt5_agent_token or not hmac.compare_digest(supplied, active_settings.mt5_agent_token):
            raise HTTPException(status_code=401, detail="Invalid execution-agent token")
        await run_in_threadpool(app.state.database.heartbeat, payload.agent_id, payload.status, payload.details)
        return {"status": "accepted"}

    static_dir = resolve_static_dir(active_settings.project_root)
    if static_dir.exists():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="dashboard")

    return app


app = create_app()
