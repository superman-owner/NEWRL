"""Durable storage for jobs, sessions, audit events, models, and execution state."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    insert,
    select,
    update,
)
from .migrations import MIGRATIONS


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _load(value: str | None, default: Any = None) -> Any:
    return json.loads(value) if value else default


metadata = MetaData()

schema_migrations = Table(
    "schema_migrations",
    metadata,
    Column("version", Integer, primary_key=True),
    Column("applied_at", String(40), nullable=False),
)

jobs = Table(
    "jobs",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("kind", String(64), nullable=False, index=True),
    Column("status", String(32), nullable=False, index=True),
    Column("params_json", Text, nullable=False),
    Column("result_json", Text),
    Column("error", Text),
    Column("created_at", String(40), nullable=False),
    Column("started_at", String(40)),
    Column("finished_at", String(40)),
    Column("attempts", Integer, nullable=False, default=0),
)

server_state = Table(
    "server_state",
    metadata,
    Column("key", String(128), primary_key=True),
    Column("value_json", Text, nullable=False),
    Column("updated_at", String(40), nullable=False),
)

audit_events = Table(
    "audit_events",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("created_at", String(40), nullable=False, index=True),
    Column("actor", String(128), nullable=False),
    Column("action", String(128), nullable=False, index=True),
    Column("resource", String(256), nullable=False),
    Column("request_id", String(128)),
    Column("outcome", String(32), nullable=False),
    Column("metadata_json", Text, nullable=False),
)

users = Table(
    "users",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("username", String(128), nullable=False, unique=True),
    Column("password_hash", Text, nullable=False),
    Column("role", String(32), nullable=False),
    Column("active", Boolean, nullable=False, default=True),
    Column("created_at", String(40), nullable=False),
)

sessions = Table(
    "sessions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("token_hash", String(64), nullable=False, unique=True, index=True),
    Column("user_id", String(64), nullable=False, index=True),
    Column("csrf_token", String(128), nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("expires_at", String(40), nullable=False, index=True),
    Column("revoked_at", String(40)),
)

model_versions = Table(
    "model_versions",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("version", String(64), nullable=False, unique=True),
    Column("artifact_path", Text, nullable=False),
    Column("sha256", String(64), nullable=False, index=True),
    Column("status", String(32), nullable=False, index=True),
    Column("metrics_json", Text, nullable=False),
    Column("dataset_ref", String(256), nullable=False),
    Column("config_json", Text, nullable=False),
    Column("created_by", String(128), nullable=False),
    Column("approved_by", String(128)),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
)

execution_commands = Table(
    "execution_commands",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("idempotency_key", String(128), nullable=False, unique=True),
    Column("kind", String(64), nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("status", String(32), nullable=False, index=True),
    Column("result_json", Text),
    Column("error", Text),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
)

agent_heartbeats = Table(
    "agent_heartbeats",
    metadata,
    Column("agent_id", String(128), primary_key=True),
    Column("status", String(32), nullable=False),
    Column("details_json", Text, nullable=False),
    Column("last_seen_at", String(40), nullable=False, index=True),
)


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        if url.startswith("sqlite:///"):
            db_path = Path(url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, pool_pre_ping=True, future=True, connect_args=connect_args)

    def migrate(self) -> None:
        schema_migrations.create(self.engine, checkfirst=True)
        for version, upgrade in MIGRATIONS:
            with self.engine.connect() as connection:
                existing = connection.execute(
                    select(schema_migrations.c.version).where(schema_migrations.c.version == version)
                ).first()
            if existing is not None:
                continue
            upgrade(self.engine, metadata)
            with self.engine.begin() as connection:
                connection.execute(insert(schema_migrations).values(version=version, applied_at=utc_now()))

    def health(self) -> bool:
        try:
            with self.engine.connect() as connection:
                connection.execute(select(1))
            return True
        except Exception:
            return False

    def close(self) -> None:
        self.engine.dispose()

    def save_job(self, data: dict[str, Any]) -> None:
        values = {
            "id": data["job_id"],
            "kind": data["kind"],
            "status": data["status"],
            "params_json": _dump(data.get("params", {})),
            "result_json": _dump(data["result"]) if data.get("result") is not None else None,
            "error": data.get("error"),
            "created_at": data["created_at"],
            "started_at": data.get("started_at"),
            "finished_at": data.get("finished_at"),
            "attempts": int(data.get("attempts", 0)),
        }
        with self.engine.begin() as connection:
            if connection.execute(select(jobs.c.id).where(jobs.c.id == values["id"])).first():
                connection.execute(update(jobs).where(jobs.c.id == values["id"]).values(**values))
            else:
                connection.execute(insert(jobs).values(**values))

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(jobs).where(jobs.c.id == job_id)).mappings().first()
        return self._job_row(row) if row else None

    def is_job_cancel_requested(self, job_id: str) -> bool:
        with self.engine.connect() as connection:
            status = connection.execute(select(jobs.c.status).where(jobs.c.id == job_id)).scalar_one_or_none()
        return status == "cancel_requested"

    def recoverable_jobs(self) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(jobs).where(jobs.c.status.in_(["queued", "claimed", "running", "cancel_requested"]))
            ).mappings().all()
        return [self._job_row(row) for row in rows]

    def active_job_count(self) -> int:
        with self.engine.connect() as connection:
            return int(connection.execute(
                select(func.count()).select_from(jobs).where(jobs.c.status.in_(["queued", "claimed", "running", "cancel_requested"]))
            ).scalar_one())

    def claim_job(self, job_id: str) -> bool:
        with self.engine.begin() as connection:
            result = connection.execute(
                update(jobs).where(jobs.c.id == job_id, jobs.c.status == "queued").values(status="claimed")
            )
        return result.rowcount == 1

    @staticmethod
    def _job_row(row) -> dict[str, Any]:
        return {
            "job_id": row["id"],
            "kind": row["kind"],
            "status": row["status"],
            "params": _load(row["params_json"], {}),
            "result": _load(row["result_json"]),
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "attempts": row["attempts"],
        }

    def get_state(self, key: str) -> Any:
        with self.engine.connect() as connection:
            row = connection.execute(select(server_state.c.value_json).where(server_state.c.key == key)).first()
        return _load(row[0]) if row else None

    def set_state(self, key: str, value: Any) -> None:
        values = {"key": key, "value_json": _dump(value), "updated_at": utc_now()}
        with self.engine.begin() as connection:
            if connection.execute(select(server_state.c.key).where(server_state.c.key == key)).first():
                connection.execute(update(server_state).where(server_state.c.key == key).values(**values))
            else:
                connection.execute(insert(server_state).values(**values))

    def audit(self, actor: str, action: str, resource: str, outcome: str, metadata_value: dict[str, Any], request_id: str | None = None) -> str:
        event_id = uuid.uuid4().hex
        with self.engine.begin() as connection:
            connection.execute(insert(audit_events).values(
                id=event_id,
                created_at=utc_now(),
                actor=actor,
                action=action,
                resource=resource,
                request_id=request_id,
                outcome=outcome,
                metadata_json=_dump(metadata_value),
            ))
        return event_id

    def list_audit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(audit_events).order_by(audit_events.c.created_at.desc()).limit(max(1, min(limit, 1000)))
            ).mappings().all()
        result = []
        for row in rows:
            value = dict(row)
            value["metadata"] = _load(value.pop("metadata_json"), {})
            result.append(value)
        return result

    def upsert_user(self, username: str, password_hash: str, role: str) -> dict[str, Any]:
        with self.engine.begin() as connection:
            row = connection.execute(select(users).where(users.c.username == username)).mappings().first()
            if row:
                connection.execute(update(users).where(users.c.id == row["id"]).values(password_hash=password_hash, role=role, active=True))
                user_id = row["id"]
            else:
                user_id = uuid.uuid4().hex
                connection.execute(insert(users).values(id=user_id, username=username, password_hash=password_hash, role=role, active=True, created_at=utc_now()))
        return self.get_user(username) or {}

    def get_user(self, username: str) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(users).where(users.c.username == username)).mappings().first()
        return dict(row) if row else None

    def user_count(self) -> int:
        with self.engine.connect() as connection:
            return int(connection.execute(select(func.count()).select_from(users)).scalar_one())

    def list_users(self) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(select(users.c.id, users.c.username, users.c.role, users.c.active, users.c.created_at).order_by(users.c.username)).mappings().all()
        return [dict(row) for row in rows]

    def create_session(self, token_hash: str, user_id: str, csrf_token: str, expires_at: str) -> str:
        session_id = uuid.uuid4().hex
        with self.engine.begin() as connection:
            connection.execute(insert(sessions).values(id=session_id, token_hash=token_hash, user_id=user_id, csrf_token=csrf_token, created_at=utc_now(), expires_at=expires_at, revoked_at=None))
        return session_id

    def get_session(self, token_hash: str) -> dict[str, Any] | None:
        statement = select(
            sessions.c.id,
            sessions.c.token_hash,
            sessions.c.csrf_token,
            sessions.c.expires_at,
            sessions.c.revoked_at,
            users.c.id.label("user_id"),
            users.c.username,
            users.c.role,
            users.c.active,
        ).join(users, users.c.id == sessions.c.user_id).where(sessions.c.token_hash == token_hash)
        with self.engine.connect() as connection:
            row = connection.execute(statement).mappings().first()
        return dict(row) if row else None

    def revoke_session(self, token_hash: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(update(sessions).where(sessions.c.token_hash == token_hash).values(revoked_at=utc_now()))

    def revoke_user_sessions(self, username: str) -> int:
        with self.engine.begin() as connection:
            user = connection.execute(select(users.c.id).where(users.c.username == username)).first()
            if user is None:
                return 0
            result = connection.execute(
                update(sessions).where(sessions.c.user_id == user[0], sessions.c.revoked_at.is_(None)).values(revoked_at=utc_now())
            )
        return result.rowcount

    def register_model(self, value: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        record = {
            "id": uuid.uuid4().hex,
            "version": value["version"],
            "artifact_path": value["artifact_path"],
            "sha256": value["sha256"],
            "status": value.get("status", "candidate"),
            "metrics_json": _dump(value.get("metrics", {})),
            "dataset_ref": value["dataset_ref"],
            "config_json": _dump(value.get("config", {})),
            "created_by": value["created_by"],
            "approved_by": None,
            "created_at": now,
            "updated_at": now,
        }
        with self.engine.begin() as connection:
            connection.execute(insert(model_versions).values(**record))
        return self.get_model(record["version"]) or {}

    def get_model(self, version: str) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(model_versions).where(model_versions.c.version == version)).mappings().first()
        if not row:
            return None
        result = dict(row)
        result["metrics"] = _load(result.pop("metrics_json"), {})
        result["config"] = _load(result.pop("config_json"), {})
        return result

    def merge_model_metrics(self, version: str, metrics: dict[str, Any]) -> dict[str, Any] | None:
        """Persist validation evidence without changing the model lifecycle state."""
        model = self.get_model(version)
        if model is None:
            return None
        merged = dict(model.get("metrics", {}))
        merged.update(metrics)
        with self.engine.begin() as connection:
            connection.execute(
                update(model_versions)
                .where(model_versions.c.version == version)
                .values(metrics_json=_dump(merged), updated_at=utc_now())
            )
        return self.get_model(version)

    def list_models(self) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            rows = connection.execute(select(model_versions).order_by(model_versions.c.created_at.desc())).mappings().all()
        result = []
        for row in rows:
            value = dict(row)
            value["metrics"] = _load(value.pop("metrics_json"), {})
            value["config"] = _load(value.pop("config_json"), {})
            result.append(value)
        return result

    def get_production_model(self) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(model_versions)
                .where(model_versions.c.status == "production")
                .order_by(model_versions.c.updated_at.desc())
                .limit(1)
            ).mappings().first()
        if not row:
            return None
        result = dict(row)
        result["metrics"] = _load(result.pop("metrics_json"), {})
        result["config"] = _load(result.pop("config_json"), {})
        return result

    def transition_model(self, version: str, expected: str, target: str, actor: str) -> bool:
        values = {"status": target, "updated_at": utc_now()}
        if target in {"approved", "production"}:
            values["approved_by"] = actor
        with self.engine.begin() as connection:
            result = connection.execute(
                update(model_versions)
                .where(model_versions.c.version == version, model_versions.c.status == expected)
                .values(**values)
            )
            if target == "production" and result.rowcount == 1:
                connection.execute(
                    update(model_versions)
                    .where(model_versions.c.status == "production", model_versions.c.version != version)
                    .values(status="archived", updated_at=utc_now())
                )
        return result.rowcount == 1

    def reserve_execution(self, idempotency_key: str, kind: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        with self.engine.begin() as connection:
            existing = connection.execute(select(execution_commands).where(execution_commands.c.idempotency_key == idempotency_key)).mappings().first()
            if existing:
                return self._execution_row(existing), False
            now = utc_now()
            record = {"id": uuid.uuid4().hex, "idempotency_key": idempotency_key, "kind": kind, "payload_json": _dump(payload), "status": "accepted", "result_json": None, "error": None, "created_at": now, "updated_at": now}
            connection.execute(insert(execution_commands).values(**record))
        return self._execution_row(record), True

    def complete_execution(self, idempotency_key: str, status_value: str, result_value: Any = None, error: str | None = None) -> None:
        with self.engine.begin() as connection:
            connection.execute(update(execution_commands).where(execution_commands.c.idempotency_key == idempotency_key).values(status=status_value, result_json=_dump(result_value) if result_value is not None else None, error=error, updated_at=utc_now()))

    @staticmethod
    def _execution_row(row) -> dict[str, Any]:
        value = dict(row)
        value["payload"] = _load(value.pop("payload_json"), {})
        value["result"] = _load(value.pop("result_json"))
        return value

    def heartbeat(self, agent_id: str, status_value: str, details: dict[str, Any]) -> None:
        values = {"agent_id": agent_id, "status": status_value, "details_json": _dump(details), "last_seen_at": utc_now()}
        with self.engine.begin() as connection:
            if connection.execute(select(agent_heartbeats.c.agent_id).where(agent_heartbeats.c.agent_id == agent_id)).first():
                connection.execute(update(agent_heartbeats).where(agent_heartbeats.c.agent_id == agent_id).values(**values))
            else:
                connection.execute(insert(agent_heartbeats).values(**values))

    def get_heartbeat(self, agent_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(agent_heartbeats).where(agent_heartbeats.c.agent_id == agent_id)).mappings().first()
        if not row:
            return None
        value = dict(row)
        value["details"] = _load(value.pop("details_json"), {})
        return value
