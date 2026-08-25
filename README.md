# Project Apeiron

Production-oriented quantitative research, reinforcement-learning, risk-management, and MetaTrader 5 control plane.

> [!IMPORTANT]
> Apeiron is research and execution infrastructure, not financial advice. Development mode may use simulated fallback data. Production mode fails closed when authenticated MT5 market data, PostgreSQL, Redis, or the execution agent is unavailable.

## Overview

Apeiron combines a React dashboard with a FastAPI control plane, distributed research workers, an isolated Windows MT5 agent, and a gated ONNX model registry.

```mermaid
flowchart LR
    UI[React Dashboard] -->|Session + CSRF| API[FastAPI Control Plane]
    API --> PG[(PostgreSQL)]
    API --> Redis[(Redis Queue and Streams)]
    Redis --> Worker[Research Worker]
    Worker --> PG
    Worker -->|Authenticated market data| Agent[Windows MT5 Agent]
    API -->|Idempotent execution| Agent
    Agent --> MT5[MetaTrader 5 Terminal]
    Worker --> Registry[Immutable ONNX Registry]
    Registry --> Gate[Validation and Approval Gates]
```

## Capabilities

- PPO reinforcement-learning training and ONNX export
- Walk-forward out-of-sample testing, Deflated Sharpe Ratio, Probability of Backtest Overfitting, and adverse-cost Monte Carlo stress testing
- Exact immutable candidate-artifact holdout validation before lifecycle promotion
- Statistical-arbitrage, adaptive Kalman, topology, EVT, Kelly sizing, and dynamic risk engines
- Durable PostgreSQL jobs and server state
- Redis-backed worker queue and progress streams
- Cross-process job cancellation and crash recovery
- Isolated single-writer MT5 execution agent with idempotency and reconciliation
- Immutable model versions with SHA-256 verification and controlled promotion
- HttpOnly sessions, Argon2 passwords, RBAC, CSRF protection, login throttling, and audit events
- Health, readiness, Prometheus metrics, structured logging, and security headers

## Model lifecycle

Models cannot move directly into production.

```text
candidate -> validated -> paper -> approved -> production -> archived
```

The validation gate requires passing walk-forward evidence, positive out-of-sample Sharpe, DSR probability of at least `0.95`, PBO no greater than `0.20`, and the configured Monte Carlo stress gates. The exact immutable candidate artifact must also pass its chronological holdout check. Training does not hunt indefinitely for an in-sample pass: failed candidates are rejected and retraining is a new experiment. Human approval additionally requires at least 24 hours of demo soak evidence and successful reconciliation. Production promotion requires a change ticket and a matching artifact hash.

## Repository structure

```text
backend/                 FastAPI API, auth, persistence, worker, and MT5 agent
src/                     Quantitative research and execution engines
signal-ai/               Primary React/Vite dashboard
tests/                   Unit, API, persistence, concurrency, and failure tests
docs/                    Research documentation and production runbook
.github/workflows/       CI and dependency audit
Dockerfile               API and worker image
docker-compose.yml       PostgreSQL, Redis, API, and worker stack
run_mt5_agent.py         Windows MT5 agent entry point
train_and_export_rl.py   PPO training and ONNX export pipeline
```

## Local development

Requirements:

- Python 3.11+
- Node.js 22+
- MetaTrader 5 and its Python package for real broker data

Install the backend:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test,mt5]"
```

Build the dashboard:

```powershell
Set-Location signal-ai
npm ci
npm run build
Set-Location ..
```

Start the combined API and dashboard:

```powershell
python serve_dashboard.py
```

Open `http://127.0.0.1:8888`. API documentation is available at `/api/docs` only outside production.

The React dev server runs at `http://127.0.0.1:5174` and proxies `/api` to the FastAPI server. After a training run registers a candidate, use `POST /api/models/{version}/validate` to evaluate the exact immutable ONNX artifact on the newest chronological holdout and run the Monte Carlo stress gate. This validation must use authenticated MT5 data; development training fallback data is not production evidence.

## Tests

```powershell
python -m unittest discover -s tests -v

Set-Location signal-ai
npm run build
```

The test suite covers API validation, authentication, RBAC, CSRF, login rate limiting, persistent recovery, Redis worker behavior, distributed cancellation, MT5 agent authorization and idempotency, model promotion gates, concurrency, and quant-engine behavior.

## Production deployment

Copy `.env.example` to a secret-managed deployment environment. Never commit `.env.production`, database files, broker credentials, session secrets, tokens, or generated model artifacts.

Required production services:

- PostgreSQL as the source of truth
- Redis for queues, streams, and authentication throttling
- API container
- Research worker container
- Windows MT5 agent on the terminal host
- TLS reverse proxy in front of the API

Build and start the Linux services:

```powershell
npm --prefix signal-ai ci
npm --prefix signal-ai run build
docker compose up -d --build
```

Install the MT5 agent on its Windows host:

```powershell
python -m backend.windows_service install --startup auto
python -m backend.windows_service start
```

Before enabling operators, verify:

```text
GET /healthz
GET /readyz
GET /metrics
```

See [Production Runbook](docs/PRODUCTION_RUNBOOK.md) for backup, restore, incident, and release procedures.

## Safe execution defaults

Simulation is the default for the standalone trader:

```powershell
python run_live_trader.py --cycles 1
```

Live mode requires an explicit confirmation:

```powershell
python run_live_trader.py --live --confirm-live I_UNDERSTAND --cycles 1
```

An existing ONNX file is not automatically production-approved. The download endpoint serves a model only when the database contains an active production version and the deployed file matches its registered SHA-256 hash.

## Current verification status

- Python test suite passes locally.
- React production build passes locally.
- Production manifests parse successfully.
- Full Docker Compose and live production MT5 deployment must still be exercised in the target staging environment before a production release is declared complete.
