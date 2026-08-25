"""Bounded background job execution and streaming progress events."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

from .database import Database
from .broker import RedisJobBroker


logger = logging.getLogger("apeiron.jobs")
TERMINAL_STATES = {"succeeded", "failed", "cancelled"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobCapacityError(RuntimeError):
    pass


class JobCancelled(RuntimeError):
    pass


class JobCancellationToken:
    """Cancellation event that also observes cross-process durable state."""

    def __init__(self, record: "JobRecord", database: Database | None) -> None:
        self._record = record
        self._database = database

    def is_set(self) -> bool:
        if self._record.cancel_event.is_set():
            return True
        return bool(self._database and self._database.is_job_cancel_requested(self._record.id))


@dataclass
class JobRecord:
    id: str
    kind: str
    params: dict[str, Any]
    status: str = "queued"
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None
    result: Any = None
    error: str | None = None
    attempts: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    events: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=2000), repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "attempts": self.attempts,
        }

    def durable(self) -> dict[str, Any]:
        return {**self.public(), "params": self.params, "result": self.result}


JobFunction = Callable[[Callable[[dict[str, Any]], None], threading.Event], Any]


class JobManager:
    def __init__(
        self,
        max_workers: int = 1,
        max_queued_jobs: int = 4,
        database: Database | None = None,
        broker: RedisJobBroker | None = None,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="apeiron-job")
        self._max_queued_jobs = max_queued_jobs
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self._database = database
        self._broker = broker

    def submit(self, kind: str, params: dict[str, Any], function: JobFunction) -> JobRecord:
        with self._lock:
            active = (
                self._database.active_job_count()
                if self._database is not None
                else sum(job.status in {"queued", "claimed", "running", "cancel_requested"} for job in self._jobs.values())
            )
            if active >= self._max_queued_jobs:
                raise JobCapacityError("Background job capacity reached; retry after an active job completes")
            record = JobRecord(id=uuid.uuid4().hex, kind=kind, params=params)
            self._jobs[record.id] = record
            self._persist(record)
            self._emit(record, {"type": "job", "job_id": record.id, "status": "queued"})
            if self._broker is not None:
                self._broker.enqueue(record.id)
            else:
                self._executor.submit(self._run, record, function)
            return record

    def _run(self, record: JobRecord, function: JobFunction) -> None:
        cancellation = JobCancellationToken(record, self._database)
        if cancellation.is_set():
            self._finish_cancelled(record)
            return
        record.status = "running"
        record.started_at = utc_now()
        record.attempts += 1
        self._persist(record)
        self._emit(record, {"type": "job", "job_id": record.id, "status": "running"})

        def emit(event: dict[str, Any]) -> None:
            if cancellation.is_set():
                raise JobCancelled("Job cancelled by operator")
            self._emit(record, event)

        try:
            record.result = function(emit, cancellation)
            if cancellation.is_set():
                self._finish_cancelled(record)
                return
            record.status = "succeeded"
            record.finished_at = utc_now()
            self._persist(record)
        except JobCancelled:
            self._finish_cancelled(record)
        except Exception:
            logger.exception("Background job %s failed", record.id)
            record.status = "failed"
            record.error = "Background job failed; inspect server logs with the job ID"
            record.finished_at = utc_now()
            self._persist(record)
            self._emit(record, {"type": "error", "job_id": record.id, "error": record.error})
        finally:
            self._emit(record, {"type": "job_terminal", **record.public()})

    def _finish_cancelled(self, record: JobRecord) -> None:
        record.status = "cancelled"
        record.error = "Job cancelled by operator"
        record.finished_at = utc_now()
        self._persist(record)
        self._emit(record, {"type": "error", "job_id": record.id, "error": record.error})

    def _emit(self, record: JobRecord, event: dict[str, Any]) -> None:
        if self._broker is not None:
            self._broker.publish_event(record.id, event)
            return
        try:
            record.events.put_nowait(event)
        except queue.Full:
            logger.warning("Dropping progress event for job %s because its event buffer is full", record.id)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None or self._database is None:
                return record
            stored = self._database.get_job(job_id)
            if stored is None:
                return None
            record = self._from_stored(stored)
            if record.status in TERMINAL_STATES:
                record.events.put({"type": "job_terminal", **record.public()})
            self._jobs[job_id] = record
            return record

    def cancel(self, job_id: str) -> JobRecord | None:
        record = self.get(job_id)
        if record is None:
            return None
        if record.status not in TERMINAL_STATES:
            record.status = "cancel_requested"
            record.cancel_event.set()
            self._persist(record)
        return record

    def recover(self, dispatchers: dict[str, Callable[[dict[str, Any]], JobFunction]]) -> int:
        if self._database is None:
            return 0
        recovered = 0
        for stored in self._database.recoverable_jobs():
            record = self._from_stored(stored)
            self._jobs[record.id] = record
            if record.status == "cancel_requested":
                record.cancel_event.set()
                self._finish_cancelled(record)
                continue
            factory = dispatchers.get(record.kind)
            if factory is None:
                record.status = "failed"
                record.error = "No recovery dispatcher is registered for this job type"
                record.finished_at = utc_now()
                self._persist(record)
                continue
            record.status = "queued"
            record.started_at = None
            record.finished_at = None
            self._persist(record)
            self._emit(record, {"type": "job", "job_id": record.id, "status": "recovered"})
            if self._broker is not None:
                self._broker.enqueue(record.id)
            else:
                self._executor.submit(self._run, record, factory(record.params))
            recovered += 1
        return recovered

    def execute_queued(self, job_id: str, function: JobFunction) -> bool:
        record = self.get(job_id)
        if record is None or record.status in TERMINAL_STATES:
            return False
        if self._database is not None and not self._database.claim_job(job_id):
            return False
        record.status = "claimed"
        self._run(record, function)
        return True

    def _persist(self, record: JobRecord) -> None:
        if self._database is not None:
            self._database.save_job(record.durable())

    @staticmethod
    def _from_stored(stored: dict[str, Any]) -> JobRecord:
        return JobRecord(
            id=stored["job_id"],
            kind=stored["kind"],
            params=stored.get("params", {}),
            status=stored["status"],
            created_at=stored["created_at"],
            started_at=stored.get("started_at"),
            finished_at=stored.get("finished_at"),
            result=stored.get("result"),
            error=stored.get("error"),
            attempts=int(stored.get("attempts", 0)),
        )

    def iter_events(self, record: JobRecord) -> Iterator[dict[str, Any]]:
        if self._broker is not None:
            yield from self._broker.iter_events(record.id)
            return
        while True:
            try:
                event = record.events.get(timeout=10.0)
                yield event
                if event.get("type") == "job_terminal":
                    return
            except queue.Empty:
                yield {"type": "heartbeat", "job_id": record.id}

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
