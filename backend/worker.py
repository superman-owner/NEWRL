"""Redis-backed Apeiron research worker with crash-recoverable database jobs."""

from __future__ import annotations

import logging

from .broker import RedisJobBroker
from .config import Settings
from .database import Database
from .jobs import JobManager
from .logging_config import configure_logging
from .schemas import RLTrainRequest, StressTestRequest
from .services import ApeironServices
from .state import ServerState


logger = logging.getLogger("apeiron.worker")


def run_worker() -> None:
    settings = Settings.from_env()
    settings.validate_startup()
    configure_logging(settings.log_level, json_logs=settings.is_production)
    if not settings.redis_url:
        raise RuntimeError("APEIRON_REDIS_URL is required for the distributed worker")
    database = Database(settings.database_url)
    database.migrate()
    broker = RedisJobBroker(settings.redis_url)
    state = ServerState(database)
    services = ApeironServices(settings.project_root, state, database, settings)
    jobs = JobManager(1, settings.max_queued_jobs, database, broker)
    dispatchers = {
        "rl_training": lambda params: (
            lambda emit, cancel: services.run_training(RLTrainRequest.model_validate(params), emit, cancel)
        ),
        "walk_forward_stress_test": lambda params: (
            lambda emit, cancel: services.run_stress_test(StressTestRequest.model_validate(params), emit, cancel)
        ),
    }
    logger.info("Apeiron worker ready")
    try:
        while True:
            job_id = broker.dequeue(timeout_seconds=5)
            if not job_id:
                continue
            record = jobs.get(job_id)
            if record is None:
                logger.warning("Ignoring unknown job %s", job_id)
                continue
            factory = dispatchers.get(record.kind)
            if factory is None:
                logger.error("No dispatcher for job %s kind=%s", job_id, record.kind)
                continue
            jobs.execute_queued(job_id, factory(record.params))
    finally:
        jobs.shutdown()
        database.close()


if __name__ == "__main__":
    run_worker()
