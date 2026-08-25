"""Persistence, authentication, recovery, registry, and failure-mode tests."""

from __future__ import annotations

import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import Database
from backend.jobs import JobManager
from backend.main import create_app
from backend.services import ApeironServices
from backend.state import ServerState
from train_and_export_rl import run_rl_pipeline


class FakeBroker:
    def __init__(self):
        self.queued = []
        self.events = {}

    def enqueue(self, job_id):
        self.queued.append(job_id)

    def publish_event(self, job_id, event):
        self.events.setdefault(job_id, []).append(event)

    def iter_events(self, job_id):
        yield from self.events.get(job_id, [])


class ProductionBackendTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def settings(self, **changes) -> Settings:
        base = Settings.from_env()
        defaults = dict(
            environment="production",
            api_token="api-secret",
            command_token="command-secret",
            session_secret="session-secret-that-is-definitely-long-enough",
            database_url=f"sqlite:///{(self.root / 'apeiron-test.db').as_posix()}",
            redis_url="",
            mt5_agent_url="",
            mt5_agent_token="",
            allow_embedded_storage=True,
            admin_username="admin",
            admin_password="correct-horse-battery-staple",
            allowed_origins=("https://testserver",),
            allowed_hosts=("testserver",),
            project_root=Path("Z:/project_apeiron"),
        )
        defaults.update(changes)
        return replace(base, **defaults)

    def test_session_login_csrf_logout_and_audit(self):
        app = create_app(self.settings())
        with TestClient(app, base_url="https://testserver") as client:
            login = client.post("/api/auth/login", json={"username": "admin", "password": "correct-horse-battery-staple"})
            self.assertEqual(login.status_code, 200)
            csrf = login.json()["csrf_token"]
            session = client.get("/api/auth/session")
            self.assertEqual(session.json()["user"]["role"], "admin")

            denied = client.post("/api/auth/logout")
            self.assertEqual(denied.status_code, 403)
            allowed = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
            self.assertEqual(allowed.status_code, 200)
            self.assertEqual(client.get("/api/auth/session").status_code, 401)

        events = app.state.database.list_audit_events()
        self.assertTrue(any(event["action"] == "auth.login" for event in events))
        app.state.database.close()

    def test_login_is_rate_limited(self):
        app = create_app(self.settings(login_max_attempts=2, login_window_seconds=300))
        with TestClient(app, base_url="https://testserver") as client:
            for _ in range(2):
                denied = client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password-value"})
                self.assertEqual(denied.status_code, 401)
            limited = client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password-value"})
            self.assertEqual(limited.status_code, 429)

    def test_bootstrap_admin_does_not_reset_existing_password(self):
        app = create_app(self.settings())
        try:
            original_hash = app.state.database.get_user("admin")["password_hash"]
            self.assertFalse(app.state.auth.bootstrap_admin("admin", "a-different-long-password"))
            self.assertEqual(app.state.database.get_user("admin")["password_hash"], original_hash)
        finally:
            app.state.jobs.shutdown()
            app.state.database.close()

    def test_viewer_session_cannot_start_training(self):
        app = create_app(self.settings())
        app.state.database.upsert_user("viewer-user", app.state.auth.passwords.hash("viewer-password-strong"), "viewer")
        with TestClient(app, base_url="https://testserver") as client:
            login = client.post("/api/auth/login", json={"username": "viewer-user", "password": "viewer-password-strong"})
            csrf = login.json()["csrf_token"]
            denied = client.post(
                "/api/rl/train",
                headers={"X-CSRF-Token": csrf},
                json={"bars": 300, "episodes": 1, "auto_tune": False},
            )
            self.assertEqual(denied.status_code, 403)

    def test_state_and_job_survive_process_reconstruction(self):
        database = Database(f"sqlite:///{(self.root / 'durable.db').as_posix()}")
        database.migrate()
        state = ServerState(database)
        state.set("active_target_symbol", "EURUSD")
        self.assertEqual(ServerState(database).snapshot()["active_target_symbol"], "EURUSD")

        now = "2026-08-26T00:00:00+00:00"
        database.save_job({
            "job_id": "recover-me",
            "kind": "test",
            "status": "queued",
            "params": {"value": 7},
            "result": None,
            "error": None,
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "attempts": 0,
        })
        manager = JobManager(1, 4, database)
        recovered = manager.recover({"test": lambda params: lambda _emit, _cancel: {"value": params["value"]}})
        self.assertEqual(recovered, 1)
        for _ in range(100):
            record = manager.get("recover-me")
            if record and record.status == "succeeded":
                break
            time.sleep(0.01)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(database.get_job("recover-me")["result"], {"value": 7})
        manager.shutdown()
        database.close()

    def test_execution_reservation_is_idempotent(self):
        database = Database(f"sqlite:///{(self.root / 'execution.db').as_posix()}")
        database.migrate()
        first, first_is_new = database.reserve_execution("key-00000000000001", "EMERGENCY_CLOSE", {})
        second, second_is_new = database.reserve_execution("key-00000000000001", "EMERGENCY_CLOSE", {})
        self.assertTrue(first_is_new)
        self.assertFalse(second_is_new)
        self.assertEqual(first["id"], second["id"])
        database.close()

    def test_redis_mode_enqueues_without_running_inside_api_process(self):
        database = Database(f"sqlite:///{(self.root / 'broker.db').as_posix()}")
        database.migrate()
        broker = FakeBroker()
        api_jobs = JobManager(1, 4, database, broker)
        executed = []
        record = api_jobs.submit("test", {"value": 9}, lambda _emit, _cancel: executed.append(True))
        time.sleep(0.02)
        self.assertEqual(executed, [])
        self.assertEqual(broker.queued, [record.id])
        self.assertEqual(database.get_job(record.id)["status"], "queued")

        worker_jobs = JobManager(1, 4, database, broker)
        worker_jobs.execute_queued(record.id, lambda _emit, _cancel: {"value": 9})
        self.assertEqual(database.get_job(record.id)["status"], "succeeded")
        self.assertEqual(database.get_job(record.id)["result"], {"value": 9})
        api_jobs.shutdown()
        worker_jobs.shutdown()
        database.close()

    def test_distributed_worker_observes_api_cancellation(self):
        database = Database(f"sqlite:///{(self.root / 'cancel.db').as_posix()}")
        database.migrate()
        broker = FakeBroker()
        api_jobs = JobManager(1, 4, database, broker)
        worker_jobs = JobManager(1, 4, database, broker)
        record = api_jobs.submit("test", {}, lambda _emit, _cancel: None)

        def cooperative_job(emit, cancel):
            while not cancel.is_set():
                time.sleep(0.005)
            emit({"type": "late-event"})

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker_jobs.execute_queued, record.id, cooperative_job)
            for _ in range(100):
                if database.get_job(record.id)["status"] == "running":
                    break
                time.sleep(0.005)
            api_jobs.cancel(record.id)
            self.assertTrue(future.result(timeout=2))

        self.assertEqual(database.get_job(record.id)["status"], "cancelled")
        api_jobs.shutdown()
        worker_jobs.shutdown()
        database.close()

    def test_production_training_fails_closed_without_market_data(self):
        with patch("train_and_export_rl.MT5DataLoader.connect", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "synthetic fallback is disabled"):
                run_rl_pipeline(n_bars=140, episodes=1, allow_synthetic_fallback=False)

    def test_model_registry_enforces_gate_and_creates_production_artifact(self):
        settings = self.settings(environment="development", project_root=self.root, api_token="", command_token="")
        database = Database(settings.database_url)
        database.migrate()
        services = ApeironServices(self.root, ServerState(database), database, settings)
        registry = self.root / "models" / "registry"
        registry.mkdir(parents=True)
        artifact = registry / "candidate.onnx"
        artifact.write_bytes(b"immutable-model")
        database.register_model({
            "version": "v1",
            "artifact_path": str(artifact),
            "sha256": __import__("hashlib").sha256(b"immutable-model").hexdigest(),
            "status": "candidate",
            "metrics": {},
            "dataset_ref": "dataset-v1",
            "config": {},
            "created_by": "test",
        })
        with self.assertRaises(ValueError):
            services.transition_model("v1", "validated", {"verdict": "FAIL"}, "admin")
        evidence = {
            "verdict": "PASS",
            "mean_oos_sharpe": 1.1,
            "dsr_probability": 0.97,
            "pbo": 0.10,
            "monte_carlo_passed": True,
        }
        services.transition_model("v1", "validated", evidence, "admin")
        services.transition_model("v1", "paper", {}, "admin")
        services.transition_model("v1", "approved", {"demo_soak_hours": 24, "reconciliation_passed": True, "approval_reason": "Demo execution remained stable"}, "admin")
        result = services.transition_model("v1", "production", {"change_ticket": "CHG-1001"}, "admin")
        self.assertEqual(result["status"], "production")
        self.assertEqual((self.root / "models" / "apeiron_rl_policy.onnx").read_bytes(), b"immutable-model")
        self.assertEqual(services.verified_production_model(), self.root / "models" / "apeiron_rl_policy.onnx")
        database.close()

    def test_failed_model_promotion_does_not_archive_current_production(self):
        database = Database(f"sqlite:///{(self.root / 'model-atomicity.db').as_posix()}")
        database.migrate()
        artifact = self.root / "current.onnx"
        artifact.write_bytes(b"current")
        database.register_model({
            "version": "current",
            "artifact_path": str(artifact),
            "sha256": __import__("hashlib").sha256(b"current").hexdigest(),
            "status": "production",
            "metrics": {},
            "dataset_ref": "current-data",
            "config": {},
            "created_by": "test",
        })
        self.assertFalse(database.transition_model("missing", "approved", "production", "admin"))
        self.assertEqual(database.get_model("current")["status"], "production")
        database.close()

    def test_readiness_reports_unreachable_redis(self):
        app = create_app(self.settings(redis_url="redis://127.0.0.1:1/0"))
        with TestClient(app) as client:
            response = client.get("/readyz")
            self.assertEqual(response.status_code, 503)
            self.assertFalse(response.json()["checks"]["redis"])

    def test_mt5_agent_rejects_unauthorized_and_deduplicates_execution(self):
        from backend import mt5_agent

        agent_database = Database(f"sqlite:///{(self.root / 'agent.db').as_posix()}")
        agent_database.migrate()
        original_database = mt5_agent.database
        original_settings = mt5_agent.settings
        mt5_agent.database = agent_database
        mt5_agent.settings = replace(original_settings, mt5_agent_token="agent-secret")
        key = f"agent-{uuid.uuid4().hex}"
        try:
            with patch.object(mt5_agent, "MT5_AVAILABLE", True), patch.object(mt5_agent.MT5OrderRouter, "connect", return_value=True), patch.object(mt5_agent.MT5OrderRouter, "get_open_positions", return_value=__import__("pandas").DataFrame()), patch.object(mt5_agent.MT5OrderRouter, "close_all_positions", return_value={"closed_count": 2}) as close_all:
                with TestClient(mt5_agent.app) as client:
                    unauthorized = client.post("/v1/execute", json={"idempotency_key": key, "action": "EMERGENCY_CLOSE"})
                    self.assertEqual(unauthorized.status_code, 401)
                    headers = {"Authorization": "Bearer agent-secret"}
                    first = client.post("/v1/execute", headers=headers, json={"idempotency_key": key, "action": "EMERGENCY_CLOSE"})
                    second = client.post("/v1/execute", headers=headers, json={"idempotency_key": key, "action": "EMERGENCY_CLOSE"})
                    self.assertEqual(first.status_code, 200)
                    self.assertEqual(second.json()["status"], "duplicate")
                    close_all.assert_called_once()
        finally:
            mt5_agent.database = original_database
            mt5_agent.settings = original_settings
            agent_database.close()

    def test_mt5_agent_data_endpoint_fails_cleanly_when_terminal_is_offline(self):
        from backend import mt5_agent

        original_settings = mt5_agent.settings
        mt5_agent.settings = replace(original_settings, mt5_agent_token="agent-secret")
        try:
            with patch.object(mt5_agent, "MT5_AVAILABLE", True), patch.object(
                mt5_agent.MT5DataLoader, "connect", return_value=False
            ):
                with TestClient(mt5_agent.app) as client:
                    response = client.get(
                        "/v1/bars?symbol=XAUUSD&timeframe=M5&n_bars=140",
                        headers={"Authorization": "Bearer agent-secret"},
                    )
                    self.assertEqual(response.status_code, 503)
        finally:
            mt5_agent.settings = original_settings

    def test_parallel_health_requests_remain_stable(self):
        app = create_app(self.settings())
        with TestClient(app) as client:
            with ThreadPoolExecutor(max_workers=8) as pool:
                statuses = list(pool.map(lambda _index: client.get("/healthz").status_code, range(40)))
        self.assertEqual(statuses, [200] * 40)


if __name__ == "__main__":
    unittest.main()
