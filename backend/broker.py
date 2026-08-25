"""Redis queue and durable progress streams for distributed workers."""

from __future__ import annotations

import json
from typing import Any, Iterator

from redis import Redis


class RedisJobBroker:
    QUEUE_KEY = "apeiron:jobs:queue"

    def __init__(self, url: str) -> None:
        self.client = Redis.from_url(url, decode_responses=True)

    def health(self) -> bool:
        return bool(self.client.ping())

    def enqueue(self, job_id: str) -> None:
        self.client.rpush(self.QUEUE_KEY, job_id)

    def dequeue(self, timeout_seconds: int = 5) -> str | None:
        item = self.client.blpop(self.QUEUE_KEY, timeout=timeout_seconds)
        return item[1] if item else None

    def publish_event(self, job_id: str, event: dict[str, Any]) -> None:
        self.client.xadd(
            f"apeiron:jobs:{job_id}:events",
            {"payload": json.dumps(event, separators=(",", ":"), ensure_ascii=False)},
            maxlen=5000,
            approximate=True,
        )

    def iter_events(self, job_id: str) -> Iterator[dict[str, Any]]:
        stream = f"apeiron:jobs:{job_id}:events"
        cursor = "0-0"
        while True:
            events = self.client.xread({stream: cursor}, count=100, block=10_000)
            if not events:
                yield {"type": "heartbeat", "job_id": job_id}
                continue
            for _stream_name, messages in events:
                for message_id, values in messages:
                    cursor = message_id
                    event = json.loads(values["payload"])
                    yield event
                    if event.get("type") == "job_terminal":
                        return
