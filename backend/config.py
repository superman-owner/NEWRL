"""Environment-backed backend configuration with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _csv_env(name: str, default: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in os.getenv(name, default).split(",") if item.strip())


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    environment: str
    host: str
    port: int
    api_token: str
    command_token: str
    allowed_origins: tuple[str, ...]
    allowed_hosts: tuple[str, ...]
    max_request_bytes: int
    max_workers: int
    max_queued_jobs: int
    log_level: str
    database_url: str
    redis_url: str
    session_secret: str
    session_ttl_seconds: int
    login_max_attempts: int
    login_window_seconds: int
    admin_username: str
    admin_password: str
    mt5_agent_url: str
    mt5_agent_token: str
    allow_embedded_storage: bool
    metrics_enabled: bool
    project_root: Path = PROJECT_ROOT

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"

    @classmethod
    def from_env(cls) -> "Settings":
        local_origins = (
            "http://127.0.0.1:8888,http://localhost:8888,"
            "http://127.0.0.1:5174,http://localhost:5174,"
            "http://127.0.0.1:3000,http://localhost:3000"
        )
        return cls(
            environment=os.getenv("APEIRON_ENV", "development").strip().lower(),
            host=os.getenv("APEIRON_HOST", "127.0.0.1").strip(),
            port=int(os.getenv("APEIRON_PORT", "8888")),
            api_token=os.getenv("APEIRON_API_TOKEN", ""),
            command_token=os.getenv("APEIRON_COMMAND_TOKEN", ""),
            allowed_origins=_csv_env("APEIRON_ALLOWED_ORIGINS", local_origins),
            allowed_hosts=_csv_env("APEIRON_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver"),
            max_request_bytes=max(1024, int(os.getenv("APEIRON_MAX_REQUEST_BYTES", "1048576"))),
            max_workers=max(1, min(int(os.getenv("APEIRON_JOB_WORKERS", "1")), 4)),
            max_queued_jobs=max(1, min(int(os.getenv("APEIRON_MAX_QUEUED_JOBS", "4")), 100)),
            log_level=os.getenv("APEIRON_LOG_LEVEL", "INFO").upper(),
            database_url=os.getenv(
                "APEIRON_DATABASE_URL",
                f"sqlite:///{(PROJECT_ROOT / 'data' / 'apeiron.db').as_posix()}",
            ),
            redis_url=os.getenv("APEIRON_REDIS_URL", ""),
            session_secret=os.getenv("APEIRON_SESSION_SECRET", "development-only-session-secret"),
            session_ttl_seconds=max(300, int(os.getenv("APEIRON_SESSION_TTL_SECONDS", "28800"))),
            login_max_attempts=max(1, min(int(os.getenv("APEIRON_LOGIN_MAX_ATTEMPTS", "10")), 100)),
            login_window_seconds=max(30, min(int(os.getenv("APEIRON_LOGIN_WINDOW_SECONDS", "300")), 3600)),
            admin_username=os.getenv("APEIRON_ADMIN_USERNAME", "").strip(),
            admin_password=os.getenv("APEIRON_ADMIN_PASSWORD", ""),
            mt5_agent_url=os.getenv("APEIRON_MT5_AGENT_URL", "").rstrip("/"),
            mt5_agent_token=os.getenv("APEIRON_MT5_AGENT_TOKEN", ""),
            allow_embedded_storage=_bool_env("APEIRON_ALLOW_EMBEDDED_STORAGE", True),
            metrics_enabled=_bool_env("APEIRON_METRICS_ENABLED", True),
        )

    def validate_startup(self) -> None:
        if self.is_production and not self.api_token:
            raise RuntimeError("APEIRON_API_TOKEN is required when APEIRON_ENV=production")
        if self.is_production and not self.command_token:
            raise RuntimeError("APEIRON_COMMAND_TOKEN is required when APEIRON_ENV=production")
        if self.is_production and any(origin == "*" for origin in self.allowed_origins):
            raise RuntimeError("Wildcard CORS origins are forbidden in production")
        if self.is_production and any(host == "*" for host in self.allowed_hosts):
            raise RuntimeError("Wildcard hosts are forbidden in production")
        if self.is_production and len(self.session_secret) < 32:
            raise RuntimeError("APEIRON_SESSION_SECRET must contain at least 32 characters in production")
        if self.is_production and not self.allow_embedded_storage:
            if not self.database_url.startswith(("postgresql://", "postgresql+psycopg://")):
                raise RuntimeError("Production requires PostgreSQL unless embedded storage is explicitly allowed")
            if not self.redis_url:
                raise RuntimeError("APEIRON_REDIS_URL is required in production")
            if not self.mt5_agent_url or not self.mt5_agent_token:
                raise RuntimeError("APEIRON_MT5_AGENT_URL and APEIRON_MT5_AGENT_TOKEN are required in production")
