# Apeiron production runbook

## Components

- API control plane: FastAPI, PostgreSQL, Redis.
- Research worker: consumes Redis jobs and persists status/results in PostgreSQL.
- MT5 execution agent: Windows service on the terminal host, single writer only.
- Model artifacts: immutable registry directory plus explicitly promoted production model.

## Deployment

1. Build `signal-ai` with `npm run build`.
2. Generate independent random values for API, session, emergency, database, and MT5-agent secrets.
3. Configure `.env.production` outside source control from `.env.example`.
4. Start PostgreSQL, Redis, API, and worker using `docker compose up -d --build`.
5. On the MT5 Windows host, install the agent with `python -m backend.windows_service install --startup auto`, then start it with `python -m backend.windows_service start`.
6. Verify `/healthz`, `/readyz`, `/metrics`, worker logs, and the MT5-agent heartbeat before allowing operators to sign in.

## Backup and restore

- Back up PostgreSQL with `pg_dump --format=custom`; retain Redis AOF only for queue recovery, not as the source of truth.
- Back up `models/registry` and verify SHA-256 values against `model_versions`.
- Restore into staging first, run readiness and model-hash verification, then promote traffic.

## Incident actions

- MT5 disconnected: readiness becomes degraded; stop new execution commands and verify terminal login manually.
- Worker crash: restart worker; queued/claimed/running jobs are recovered from PostgreSQL and Redis with atomic DB claim.
- Duplicate execution request: reuse the same idempotency key and inspect the stored command result; never generate a new key merely to retry an uncertain order.
- Suspected credential leak: rotate the affected token, revoke sessions, restart services, and review `audit_events`.
- Bad model: archive current production version and promote the last approved immutable artifact after verifying its hash.

## Release gates

- All unit, API, persistence, failure, and frontend build/browser tests pass.
- Walk-forward evidence passes DSR/PBO/OOS gates.
- Demo soak test and order reconciliation pass before human approval.
- Backup restore and deployment rollback are exercised in staging.
