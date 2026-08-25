"""Application services separated from the HTTP transport."""

from __future__ import annotations

import json
import math
import hashlib
import hmac
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data.mt5_loader import MT5DataLoader
from src.execution.mt5_router import MT5OrderRouter
from src.graph.tda_fragility import TopologicalFragilityDetector
from src.models.adaptive_kalman import SageHusaAdaptiveKalman
from src.models.ou_process import compute_rolling_ou_features
from src.strategy.asset_recommender import AssetRecommenderEngine
from train_and_export_rl import run_rl_pipeline
from src.falsification.candidate_validator import evaluate_candidate_artifact
from src.falsification.monte_carlo import MonteCarloStressTester

from .jobs import JobCancelled
from .json_utils import to_jsonable
from .config import Settings
from .database import Database
from .execution_client import MT5AgentClient
from .schemas import CommandRequest, RLTrainRequest, RiskRequest, StressTestRequest
from .state import ServerState


# The MetaTrader5 Python package owns process-global terminal state. This lock is
# intentionally process-wide until MT5 is moved into its dedicated execution agent.
MT5_SESSION_LOCK = threading.RLock()


class ApeironServices:
    def __init__(self, project_root: Path, state: ServerState, database: Database, settings: Settings) -> None:
        self.project_root = project_root
        self.state = state
        self.database = database
        self.settings = settings
        self.execution_agent = MT5AgentClient(settings.mt5_agent_url, settings.mt5_agent_token)

    @property
    def cache_file(self) -> Path:
        return self.project_root / "data" / "cache" / "last_rl_training_result.json"

    @property
    def production_model(self) -> Path:
        return self.project_root / "models" / "apeiron_rl_policy.onnx"

    def command(self, request: CommandRequest, idempotency_key: str | None = None) -> dict[str, Any]:
        action = request.action
        response: dict[str, Any] = {"status": "success", "action": action}
        if action == "EMERGENCY_CLOSE":
            key = idempotency_key or uuid.uuid4().hex
            if self.execution_agent.configured:
                response["result"] = self.execution_agent.execute("EMERGENCY_CLOSE", key)
            elif not self.settings.is_production:
                with MT5_SESSION_LOCK:
                    router = MT5OrderRouter(magic_number=10101)
                    try:
                        response["result"] = router.close_all_positions()
                    finally:
                        router.disconnect()
            else:
                raise RuntimeError("Production emergency execution requires the isolated MT5 agent")
            response["idempotency_key"] = key
            self.state.set("last_trade_action", "EMERGENCY_CLOSED_ALL")
        elif action == "TOGGLE_SWAP_FREE":
            response["is_swap_free"] = self.state.toggle("is_swap_free")
        elif action == "TOGGLE_AUTO_TRADER":
            response["is_auto_trading"] = self.state.toggle("is_auto_trading")
        elif action == "SELECT_ASSET":
            response["active_target_symbol"] = self.state.set("active_target_symbol", request.symbol)
        return response

    def rl_status(self) -> dict[str, Any]:
        if not self.cache_file.exists():
            return {"status": "no_prior_run", "history": []}
        with self.cache_file.open("r", encoding="utf-8") as handle:
            return to_jsonable(json.load(handle))

    def verified_production_model(self) -> Path | None:
        record = self.database.get_production_model()
        if record is None:
            return None
        model = self.production_model
        if not model.exists():
            raise RuntimeError("Production model artifact is missing")
        actual_hash = hashlib.sha256(model.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_hash, record["sha256"]):
            raise RuntimeError("Production model artifact does not match the approved registry version")
        return model

    @staticmethod
    def _records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame(records)
        if "time" in frame.columns:
            frame["time"] = pd.to_datetime(frame["time"])
            frame = frame.set_index("time")
        return frame

    def _get_bars(self, symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
        if self.execution_agent.configured:
            payload = self.execution_agent.bars(symbol, timeframe, n_bars)
            return self._records_to_frame(payload["bars"])
        with MT5_SESSION_LOCK:
            loader = MT5DataLoader()
            try:
                return loader.get_historical_bars(symbol, timeframe, n_bars)
            finally:
                loader.disconnect()

    def auto_tune(self, symbol: str, timeframe: str) -> dict[str, Any]:
        from src.rl.auto_tuner import QuantAutoTuner

        df = self._get_bars(symbol, timeframe, 300)
        result = QuantAutoTuner.tune_for_asset(df, symbol, timeframe)
        return {"status": "success", "data": to_jsonable(result)}

    def symbols(self) -> dict[str, Any]:
        state = self.state.snapshot()
        return {
            "status": "success",
            "active_symbol": state["active_target_symbol"],
            "symbols": state["symbols"],
        }

    def recommend(self, target: str) -> dict[str, Any]:
        state = self.state.snapshot()
        symbols = state["symbols"]
        if self.execution_agent.configured:
            snapshot = self.execution_agent.snapshot(symbols, "M5", 150)
            price_matrix = self._records_to_frame(snapshot["price_matrix"])
        else:
            with MT5_SESSION_LOCK:
                loader = MT5DataLoader()
                try:
                    connected = loader.connect()
                    if connected:
                        price_matrix = loader.get_market_watch_matrix(symbols, timeframe="M5", n_bars=150)
                    else:
                        dates = pd.date_range(end=pd.Timestamp.now(), periods=150, freq="5min")
                        generator = np.random.default_rng(42)
                        price_matrix = pd.DataFrame(
                            {
                                symbol: (2000.0 if "XAU" in symbol else 1.10)
                                * np.cumprod(1.0 + generator.normal(0.0001, 0.003, 150))
                                for symbol in symbols
                            },
                            index=dates,
                        )
                finally:
                    loader.disconnect()
        recommender = AssetRecommenderEngine()
        return to_jsonable(
            {
                "status": "success",
                "target_symbol": target,
                "recommendations": recommender.recommend_for_asset(target, price_matrix),
                "market_wide_opportunities": recommender.scan_market_wide_top_opportunities(price_matrix, top_n=5),
            }
        )

    def live(self) -> dict[str, Any]:
        state = self.state.snapshot()
        symbols = state["symbols"]
        target = state["active_target_symbol"]
        if self.execution_agent.configured:
            snapshot = self.execution_agent.snapshot(symbols, "M5", 60)
            price_matrix = self._records_to_frame(snapshot["price_matrix"])
            account = snapshot["account"]
            positions = pd.DataFrame(snapshot["positions"])
        else:
            with MT5_SESSION_LOCK:
                loader = MT5DataLoader()
                router: MT5OrderRouter | None = None
                try:
                    if not loader.connect():
                        return {
                            "status": "offline",
                            "connected": False,
                            "message": "MT5 terminal offline",
                            "active_target_symbol": target,
                            "telemetry": {
                                "is_swap_free": state["is_swap_free"],
                                "is_auto_trading": state["is_auto_trading"],
                            },
                        }
                    price_matrix = loader.get_market_watch_matrix(symbols, timeframe="M5", n_bars=60)
                    account = loader.get_account_summary()
                    router = MT5OrderRouter(magic_number=10101)
                    positions = router.get_open_positions()
                finally:
                    if router is not None:
                        router.disconnect()
                    loader.disconnect()

        latest_prices = {symbol: float(price_matrix[symbol].iloc[-1]) for symbol in symbols}
        returns_matrix = price_matrix.pct_change().dropna()
        fragility = TopologicalFragilityDetector().fit(returns_matrix)
        secondary = "AUDUSD" if target == "XAUUSD" else ("USDCAD" if target == "EURUSD" else "EURUSD")
        kalman = SageHusaAdaptiveKalman(initial_beta=0.5)
        filtered = kalman.filter_series(np.log(price_matrix[secondary].values), np.log(price_matrix[target].values))
        ou_features = compute_rolling_ou_features(filtered["adaptive_spread"], window=30)
        z_score = float(ou_features["ou_zscore"].iloc[-1])
        if not math.isfinite(z_score):
            z_score = 0.0
        return to_jsonable(
            {
                "status": "success",
                "connected": True,
                "timestamp": pd.Timestamp.now(),
                "active_target_symbol": target,
                "secondary_symbol": secondary,
                "prices": latest_prices,
                "account": account,
                "open_positions": positions.to_dict(orient="records"),
                "telemetry": {
                    "z_score": round(z_score, 2),
                    "adaptive_beta": round(float(filtered["adaptive_beta"].iloc[-1]), 4),
                    "mfi": round(float(fragility.market_fragility_index * 100), 1),
                    "mfi_status": fragility.status,
                    "is_swap_free": state["is_swap_free"],
                    "is_auto_trading": state["is_auto_trading"],
                    "last_action": state["last_trade_action"],
                },
            }
        )

    def calculate_risk(self, request: RiskRequest) -> dict[str, Any]:
        from src.risk.dynamic_risk_manager import DynamicRiskManager

        df = self._get_bars(request.symbol, request.timeframe, 50)
        if self.execution_agent.configured:
            spec = self.execution_agent.symbol_info(request.symbol)["data"]
        else:
            with MT5_SESSION_LOCK:
                loader = MT5DataLoader()
                try:
                    spec = loader.get_symbol_info(request.symbol)
                finally:
                    loader.disconnect()
        manager = DynamicRiskManager(
            target_annualized_vol=request.target_vol,
            max_leverage=request.max_leverage,
            kelly_lambda=request.kelly_lambda,
            atr_period=14,
        )
        result = manager.calculate_position_and_bounds(
            action_weight=request.action_weight,
            account_balance=request.account_balance,
            current_price=float(df["close"].iloc[-1]),
            df_ohlcv=df,
            symbol=request.symbol,
            contract_size=float(spec["trade_contract_size"]),
            min_lot=float(spec["volume_min"]),
            max_lot=float(spec["volume_max"]),
            lot_step=float(spec["volume_step"]),
            regime=request.regime,
        )
        return {"status": "success", "data": to_jsonable(result)}

    def run_training(
        self,
        request: RLTrainRequest,
        emit: Callable[[dict[str, Any]], None],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        bars = request.bars
        lr = request.lr
        cvar_weight = request.cvar_weight
        if request.auto_tune:
            try:
                tune = self.auto_tune(request.symbol_y, request.timeframe)["data"]
                bars = min(int(tune["optimal_bars"]), 10_000)
                lr = float(tune["optimal_lr"])
                cvar_weight = float(tune["optimal_cvar_weight"])
                emit({"type": "log", "message": f"[AutoTune] bars={bars}, lr={lr}, cvar={cvar_weight}"})
            except Exception:
                emit({"type": "log", "message": "[AutoTune] unavailable; using validated request parameters"})

        def callback(message: Any) -> None:
            if isinstance(message, dict) and message.get("type") == "log":
                emit({"type": "log", "message": message["message"]})
            else:
                emit({"type": "episode", "data": to_jsonable(message)})

        ohlcv_override = self._get_bars(request.symbol_y, request.timeframe, bars) if self.execution_agent.configured else None
        hedge_override = (
            self._get_bars(request.symbol_x, request.timeframe, bars)
            if self.execution_agent.configured and request.symbol_x
            else None
        )
        training_context = nullcontext() if self.execution_agent.configured else MT5_SESSION_LOCK
        try:
            with training_context:
                result = run_rl_pipeline(
                    symbol_y=request.symbol_y,
                    symbol_x=request.symbol_x,
                    timeframe=request.timeframe,
                    n_bars=bars,
                    episodes=request.episodes,
                    lr=lr,
                    cvar_weight=cvar_weight,
                    auto_converge=request.auto_converge,
                    patience=request.patience,
                    target_pass=request.target_pass,
                    max_auto_episodes=request.max_auto_episodes,
                    random_seed=request.random_seed,
                    promote_model=False,
                    on_episode_callback=callback,
                    should_cancel=cancel_event.is_set,
                    ohlcv_df_override=ohlcv_override,
                    hedge_df_override=hedge_override,
                    allow_synthetic_fallback=not self.settings.is_production,
                )
        except InterruptedError as exc:
            raise JobCancelled(str(exc)) from exc
        result = to_jsonable(result)
        result["model_registry"] = self._register_training_artifact(result, request)
        emit({"type": "complete", "data": result})
        return result

    def _register_training_artifact(self, result: dict[str, Any], request: RLTrainRequest) -> dict[str, Any]:
        export_path = Path(result["export_result"]["export_path"]).resolve()
        artifact_hash = hashlib.sha256(export_path.read_bytes()).hexdigest()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        version = f"{timestamp}-{artifact_hash[:12]}-{uuid.uuid4().hex[:6]}"
        registry_dir = self.project_root / "models" / "registry"
        registry_dir.mkdir(parents=True, exist_ok=True)
        immutable_path = registry_dir / f"{version}.onnx"
        temporary_path = registry_dir / f".{version}.{uuid.uuid4().hex}.tmp"
        shutil.copy2(export_path, temporary_path)
        os.replace(temporary_path, immutable_path)
        record = self.database.register_model({
            "version": version,
            "artifact_path": str(immutable_path),
            "sha256": artifact_hash,
            "status": "candidate",
            "metrics": result.get("decision_metrics", {}),
            "dataset_ref": f"closed-bars:{request.symbol_y}:{request.timeframe}:{result.get('metrics', {}).get('n_bars', request.bars)}:seed-{request.random_seed}",
            "config": request.model_dump(),
            "created_by": "training-worker",
        })
        return to_jsonable(record)

    def transition_model(self, version: str, target: str, evidence: dict[str, Any], actor: str) -> dict[str, Any]:
        model = self.database.get_model(version)
        if model is None:
            raise KeyError("Model version not found")
        transitions = {
            ("candidate", "validated"),
            ("validated", "paper"),
            ("paper", "approved"),
            ("approved", "production"),
            ("production", "archived"),
        }
        if (model["status"], target) not in transitions:
            raise ValueError(f"Invalid model transition: {model['status']} -> {target}")
        if target == "validated":
            required = {
                "verdict": evidence.get("verdict"),
                "mean_oos_sharpe": float(evidence.get("mean_oos_sharpe", -999)),
                "dsr_probability": float(evidence.get("dsr_probability", 0)),
                "pbo": float(evidence.get("pbo", 1)),
            }
            monte_carlo = evidence.get("monte_carlo", {})
            monte_carlo_passed = bool(
                evidence.get("monte_carlo_passed", monte_carlo.get("passed", False))
            ) if isinstance(monte_carlo, dict) else bool(evidence.get("monte_carlo_passed", False))
            verdict = str(required["verdict"] or "")
            walk_forward_passed = verdict == "PASS" or verdict.startswith("STRONG_PASS")
            if not (
                walk_forward_passed
                and required["mean_oos_sharpe"] > 0
                and required["dsr_probability"] >= 0.95
                and required["pbo"] <= 0.20
                and monte_carlo_passed
            ):
                raise ValueError("Walk-forward and Monte Carlo evidence do not meet the validation gate")
        if target == "approved":
            if not (
                float(evidence.get("demo_soak_hours", 0)) >= 24
                and evidence.get("reconciliation_passed") is True
                and len(str(evidence.get("approval_reason", "")).strip()) >= 10
            ):
                raise ValueError("Approval requires 24h demo soak, reconciliation proof, and an approval reason")
        if target == "production" and len(str(evidence.get("change_ticket", "")).strip()) < 5:
            raise ValueError("Production promotion requires a change_ticket")
        if target == "production":
            source = Path(model["artifact_path"])
            actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            if not hmac.compare_digest(actual_hash, model["sha256"]):
                raise ValueError("Model artifact hash does not match the registry")
        if not self.database.transition_model(version, model["status"], target, actor):
            raise RuntimeError("Model status changed concurrently; reload and retry")
        updated = self.database.get_model(version) or {}
        if target == "production":
            source = Path(updated["artifact_path"])
            destination = self.production_model
            temporary = destination.with_suffix(f".{uuid.uuid4().hex}.tmp")
            shutil.copy2(source, temporary)
            os.replace(temporary, destination)
        return to_jsonable(updated)

    def run_stress_test(
        self,
        request: StressTestRequest,
        emit: Callable[[dict[str, Any]], None],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        from src.falsification.walk_forward_engine import WalkForwardStressTester

        periods_map = {
            "M1": 252 * 24 * 60,
            "M5": 252 * 288,
            "M15": 252 * 96,
            "M30": 252 * 48,
            "H1": 252 * 24,
            "H4": 252 * 6,
            "D1": 252,
        }
        if self.execution_agent.configured:
            df_y = self._get_bars(request.symbol_y, request.timeframe, request.bars)
            df_x = self._get_bars(request.symbol_x, request.timeframe, request.bars) if request.symbol_x else None
            stress_context = nullcontext()
        else:
            stress_context = MT5_SESSION_LOCK
        with stress_context:
            loader = MT5DataLoader()
            if not self.execution_agent.configured:
                try:
                    df_y = loader.get_historical_bars(request.symbol_y, request.timeframe, request.bars)
                    df_x = (
                        loader.get_historical_bars(request.symbol_x, request.timeframe, request.bars)
                        if request.symbol_x
                        else None
                    )
                finally:
                    loader.disconnect()
            tester = WalkForwardStressTester(
                n_folds=request.n_folds,
                embargo_pct=0.01,
                n_trials=50,
                periods_per_year=periods_map.get(request.timeframe, 252 * 24),
            )
            try:
                summary = tester.run_walk_forward(
                    df_y=df_y,
                    df_x=df_x,
                    episodes_per_fold=request.episodes_per_fold,
                    lr=request.lr,
                    cvar_weight=request.cvar_weight,
                    on_progress_callback=lambda event: emit(to_jsonable(event)),
                    should_cancel=cancel_event.is_set,
                )
            except InterruptedError as exc:
                raise JobCancelled(str(exc)) from exc
        summary = to_jsonable(summary)
        emit({"type": "wf_complete", "data": summary})
        return summary

    def validate_candidate(self, version: str) -> dict[str, Any]:
        """Validate the exact immutable candidate artifact before lifecycle promotion."""
        model = self.database.get_model(version)
        if model is None:
            raise KeyError("Model version not found")
        artifact = Path(model["artifact_path"]).resolve()
        if not artifact.exists():
            raise RuntimeError("Candidate artifact is missing")
        actual_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_hash, model["sha256"]):
            raise RuntimeError("Candidate artifact hash does not match the registry")

        config = model.get("config", {})
        symbol = str(config.get("symbol_y", "XAUUSD"))
        timeframe = str(config.get("timeframe", "M5"))
        bars = int(config.get("bars", 3000))
        df_y = self._get_bars(symbol, timeframe, max(140, min(bars, 20_000)))
        periods_map = {
            "M1": 252 * 24 * 60,
            "M5": 252 * 288,
            "M15": 252 * 96,
            "M30": 252 * 48,
            "H1": 252 * 24,
            "H4": 252 * 6,
            "D1": 252,
        }
        oos = evaluate_candidate_artifact(
            artifact,
            df_y,
            timeframe=timeframe,
            periods_per_year=periods_map.get(timeframe, 252 * 24),
        )
        monte_carlo = MonteCarloStressTester().run(
            oos["trade_returns"],
            n_paths=500,
            block_size=max(5, min(50, len(oos["trade_returns"]) // 20)),
            seed=int(config.get("random_seed", 42)) + 20_000,
        )
        oos_gate = bool(
            oos["is_deployable"]
            and oos["sharpe_ratio"] >= 1.20
            and oos["max_drawdown_pct"] <= 10.0
        )
        passed = bool(oos_gate and monte_carlo.get("passed", False))
        evidence = {
            "validation_method": "exact_candidate_chronological_holdout",
            "artifact_sha256": actual_hash,
            "candidate_oos": {key: value for key, value in oos.items() if key != "trade_returns"},
            "monte_carlo": monte_carlo,
            "candidate_oos_passed": oos_gate,
            "passed": passed,
            "verdict": "PASS" if passed else "FAIL",
        }
        self.database.merge_model_metrics(version, {"candidate_validation": evidence})
        return evidence


def resolve_static_dir(project_root: Path) -> Path:
    candidates = (
        project_root / "signal-ai" / "dist",
        project_root / "onnx-builder" / "dist",
        project_root / "ui" / "dist",
        project_root / "ui",
    )
    return next((path for path in candidates if path.exists()), candidates[-1])
