"""HTTP contract and production-safety tests for the FastAPI backend."""

from __future__ import annotations

import time
import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


class TestBackendAPI(unittest.TestCase):
    def production_settings(self, **changes):
        base = Settings.from_env()
        return replace(
            base,
            environment="production",
            api_token="api-secret",
            command_token="command-secret",
            session_secret="test-session-secret-at-least-32-characters-long",
            allow_embedded_storage=True,
            allowed_origins=("https://apeiron.example",),
            allowed_hosts=("testserver",),
            max_workers=1,
            max_queued_jobs=2,
            **changes,
        )

    def test_production_refuses_missing_secrets(self):
        settings = replace(Settings.from_env(), environment="production", api_token="", command_token="")
        with self.assertRaises(RuntimeError):
            create_app(settings)

    def test_health_is_public_but_api_requires_bearer_token(self):
        app = create_app(self.production_settings())
        with TestClient(app) as client:
            self.assertEqual(client.get("/healthz").status_code, 200)
            self.assertEqual(client.get("/api/symbols").status_code, 401)
            response = client.get("/api/symbols", headers={"Authorization": "Bearer api-secret"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("X-Request-ID", response.headers)
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")

    def test_emergency_requires_separate_command_token(self):
        app = create_app(self.production_settings())
        app.state.services.command = Mock(return_value={"status": "success", "action": "EMERGENCY_CLOSE"})
        api_headers = {"Authorization": "Bearer api-secret"}
        with TestClient(app) as client:
            denied = client.post("/api/command", headers=api_headers, json={"action": "EMERGENCY_CLOSE"})
            self.assertEqual(denied.status_code, 403)
            allowed = client.post(
                "/api/command",
                headers={
                    **api_headers,
                    "X-Apeiron-Command-Token": "command-secret",
                    "Idempotency-Key": "emergency-test-key-0001",
                },
                json={"action": "EMERGENCY_CLOSE"},
            )
            self.assertEqual(allowed.status_code, 200)
            app.state.services.command.assert_called_once()

    def test_validation_rejects_out_of_bounds_and_unknown_fields(self):
        app = create_app(self.production_settings())
        headers = {"Authorization": "Bearer api-secret"}
        with TestClient(app) as client:
            response = client.post(
                "/api/rl/train",
                headers=headers,
                json={"bars": 10, "episodes": 0, "promote_model": True},
            )
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["status"], "error")

    def test_request_size_limit_is_enforced_before_json_parsing(self):
        app = create_app(self.production_settings(max_request_bytes=1024))
        headers = {"Authorization": "Bearer api-secret", "Content-Type": "application/json"}
        with TestClient(app) as client:
            response = client.post("/api/command", headers=headers, content='{"padding":"' + "x" * 2000 + '"}')
            self.assertEqual(response.status_code, 413)

    def test_cors_is_allowlisted(self):
        app = create_app(self.production_settings())
        with TestClient(app) as client:
            allowed = client.options(
                "/api/symbols",
                headers={
                    "Origin": "https://apeiron.example",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Authorization,X-CSRF-Token",
                },
            )
            self.assertEqual(allowed.headers.get("access-control-allow-origin"), "https://apeiron.example")
            self.assertEqual(allowed.headers.get("access-control-allow-credentials"), "true")
            self.assertIn("x-csrf-token", allowed.headers.get("access-control-allow-headers", "").lower())
            denied = client.options(
                "/api/symbols",
                headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
            )
            self.assertNotIn("access-control-allow-origin", denied.headers)

    def test_training_endpoint_returns_job_id_and_persists_result_in_status(self):
        app = create_app(self.production_settings())

        def fake_training(_request, emit, _cancel):
            emit({"type": "episode", "data": {"episode": 1}})
            return {"status": "candidate_pass", "training_gate_pass": True}

        app.state.services.run_training = fake_training
        headers = {"Authorization": "Bearer api-secret"}
        with TestClient(app) as client:
            created = client.post(
                "/api/rl/train",
                headers=headers,
                json={"bars": 300, "episodes": 1, "auto_tune": False},
            )
            self.assertEqual(created.status_code, 202)
            job_id = created.json()["job_id"]
            self.assertTrue(job_id)

            result = None
            for _ in range(50):
                result = client.get(f"/api/jobs/{job_id}", headers=headers)
                if result.json()["status"] == "succeeded":
                    break
                time.sleep(0.01)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["status"], "succeeded")
            self.assertTrue(result.json()["result"]["training_gate_pass"])

    def test_job_cancel_endpoint_reaches_terminal_cancelled_state(self):
        app = create_app(self.production_settings())
        started = threading.Event()

        def cancellable_training(_request, emit, _cancel):
            started.set()
            while True:
                emit({"type": "log", "message": "working"})
                time.sleep(0.005)

        app.state.services.run_training = cancellable_training
        headers = {"Authorization": "Bearer api-secret"}
        with TestClient(app) as client:
            created = client.post(
                "/api/rl/train",
                headers=headers,
                json={"bars": 300, "episodes": 1, "auto_tune": False},
            )
            job_id = created.json()["job_id"]
            self.assertTrue(started.wait(timeout=1.0))
            cancelled = client.post(f"/api/jobs/{job_id}/cancel", headers=headers)
            self.assertEqual(cancelled.status_code, 200)

            result = None
            for _ in range(100):
                result = client.get(f"/api/jobs/{job_id}", headers=headers)
                if result.json()["status"] == "cancelled":
                    break
                time.sleep(0.01)
            self.assertEqual(result.json()["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
