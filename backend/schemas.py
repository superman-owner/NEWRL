"""Validated API request contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Symbol = str
Timeframe = Literal["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"]


def normalize_symbol(value: str) -> str:
    symbol = value.upper().strip()
    if not 3 <= len(symbol) <= 20 or not all(ch.isalnum() or ch in "._-" for ch in symbol):
        raise ValueError("symbol must be 3-20 characters using letters, numbers, '.', '_' or '-'")
    return symbol


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginRequest(StrictRequest):
    username: str = Field(min_length=3, max_length=128)
    password: str = Field(min_length=12, max_length=256)


class UserUpsertRequest(StrictRequest):
    username: str = Field(min_length=3, max_length=128)
    password: str = Field(min_length=12, max_length=256)
    role: Literal["viewer", "researcher", "operator", "admin"]


class CommandRequest(StrictRequest):
    action: Literal["EMERGENCY_CLOSE", "TOGGLE_SWAP_FREE", "TOGGLE_AUTO_TRADER", "SELECT_ASSET"]
    symbol: Symbol | None = None

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str | None) -> str | None:
        return normalize_symbol(value) if value is not None else None

    @model_validator(mode="after")
    def require_selected_symbol(self) -> "CommandRequest":
        if self.action == "SELECT_ASSET" and self.symbol is None:
            raise ValueError("symbol is required for SELECT_ASSET")
        return self


class RLTrainRequest(StrictRequest):
    symbol_y: Symbol = "XAUUSD"
    symbol_x: Symbol | None = None
    timeframe: Timeframe = "M5"
    bars: int = Field(default=3000, ge=140, le=10_000)
    episodes: int = Field(default=15, ge=1, le=500)
    lr: float = Field(default=0.0003, gt=0.0, le=0.01)
    cvar_weight: float = Field(default=2.5, ge=0.0, le=20.0)
    auto_converge: bool = False
    patience: int = Field(default=25, ge=1, le=200)
    # Do not optimize against the in-training evaluation gate by default.
    # OOS/DSR and Monte Carlo validation remain separate release gates.
    target_pass: bool = False
    max_auto_episodes: int = Field(default=300, ge=15, le=1000)
    auto_tune: bool = True
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("symbol_y", "symbol_x")
    @classmethod
    def validate_symbols(cls, value: str | None) -> str | None:
        return normalize_symbol(value) if value is not None else None


class StressTestRequest(StrictRequest):
    symbol_y: Symbol = "XAUUSD"
    symbol_x: Symbol | None = None
    timeframe: Timeframe = "M15"
    bars: int = Field(default=2000, ge=300, le=20_000)
    n_folds: int = Field(default=5, ge=3, le=20)
    episodes_per_fold: int = Field(default=10, ge=1, le=200)
    lr: float = Field(default=0.0003, gt=0.0, le=0.01)
    cvar_weight: float = Field(default=2.0, ge=0.0, le=20.0)

    @field_validator("symbol_y", "symbol_x")
    @classmethod
    def validate_symbols(cls, value: str | None) -> str | None:
        return normalize_symbol(value) if value is not None else None


class RiskRequest(StrictRequest):
    symbol: Symbol = "XAUUSD"
    timeframe: Timeframe = "M15"
    action_weight: float = Field(default=0.85, ge=-1.0, le=1.0)
    account_balance: float = Field(default=10_000.0, gt=0.0, le=1_000_000_000.0)
    regime: Literal["TRENDING", "BULL", "BEAR", "CHOP", "MEAN_REVERTING", "SIDEWAYS", "NORMAL"] = "TRENDING"
    target_vol: float = Field(default=0.15, gt=0.0, le=2.0)
    max_leverage: float = Field(default=3.0, ge=1.0, le=20.0)
    kelly_lambda: float = Field(default=0.50, gt=0.0, le=1.0)

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        return normalize_symbol(value)


class ModelTransitionRequest(StrictRequest):
    target_status: Literal["validated", "paper", "approved", "production", "archived"]
    evidence: dict = Field(default_factory=dict)


class AgentHeartbeatRequest(StrictRequest):
    agent_id: str = Field(default="mt5-primary", min_length=3, max_length=128)
    status: Literal["ready", "degraded", "offline"] = "ready"
    details: dict = Field(default_factory=dict)


class AgentExecutionRequest(StrictRequest):
    idempotency_key: str = Field(min_length=16, max_length=128)
    action: Literal["EMERGENCY_CLOSE", "GET_POSITIONS", "CLOSE_POSITION"]
    ticket: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_ticket_for_close(self) -> "AgentExecutionRequest":
        if self.action == "CLOSE_POSITION" and self.ticket is None:
            raise ValueError("ticket is required for CLOSE_POSITION")
        return self
