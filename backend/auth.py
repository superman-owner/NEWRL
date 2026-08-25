"""Server-side sessions, Argon2 password verification, RBAC, and CSRF tokens."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from .database import Database


SESSION_COOKIE = "apeiron_session"
ROLE_RANK = {"viewer": 10, "researcher": 20, "operator": 30, "admin": 40, "service": 50}


def token_hash(token: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    auth_type: str
    csrf_token: str | None = None
    session_token_hash: str | None = None

    def allows(self, minimum_role: str) -> bool:
        return ROLE_RANK.get(self.role, 0) >= ROLE_RANK[minimum_role]


class AuthService:
    def __init__(self, database: Database, session_ttl_seconds: int, session_secret: str) -> None:
        self.database = database
        self.session_ttl_seconds = session_ttl_seconds
        self.session_secret = session_secret
        self.passwords = PasswordHasher()

    def bootstrap_admin(self, username: str, password: str) -> bool:
        if not username or not password:
            return False
        if self.database.get_user(username) is not None:
            return False
        self.database.upsert_user(username, self.passwords.hash(password), "admin")
        return True

    def login(self, username: str, password: str) -> tuple[str, Principal, str] | None:
        user = self.database.get_user(username)
        if not user or not user["active"]:
            return None
        try:
            if not self.passwords.verify(user["password_hash"], password):
                return None
        except (VerifyMismatchError, InvalidHashError):
            return None
        token = secrets.token_urlsafe(48)
        csrf = secrets.token_urlsafe(32)
        expires = datetime.now(timezone.utc) + timedelta(seconds=self.session_ttl_seconds)
        hashed = token_hash(token, self.session_secret)
        self.database.create_session(hashed, user["id"], csrf, expires.isoformat())
        return token, Principal(user["username"], user["role"], "session", csrf, hashed), expires.isoformat()

    def authenticate_session(self, token: str) -> Principal | None:
        if not token:
            return None
        hashed = token_hash(token, self.session_secret)
        session = self.database.get_session(hashed)
        if not session or session["revoked_at"] or not session["active"]:
            return None
        if datetime.fromisoformat(session["expires_at"]) <= datetime.now(timezone.utc):
            self.database.revoke_session(hashed)
            return None
        return Principal(
            subject=session["username"],
            role=session["role"],
            auth_type="session",
            csrf_token=session["csrf_token"],
            session_token_hash=hashed,
        )

    def logout(self, principal: Principal) -> None:
        if principal.session_token_hash:
            self.database.revoke_session(principal.session_token_hash)
