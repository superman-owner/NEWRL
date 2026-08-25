"""Redis-backed login throttling with a bounded local fallback."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any


class LoginRateLimiter:
    def __init__(self, redis_client: Any, max_attempts: int, window_seconds: int) -> None:
        self.redis = redis_client
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.redis is not None:
            pipeline = self.redis.pipeline(transaction=True)
            pipeline.incr(key)
            pipeline.expire(key, self.window_seconds)
            count, _ = pipeline.execute()
            return int(count) <= self.max_attempts

        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            attempts = self._attempts[key]
            while attempts and attempts[0] <= cutoff:
                attempts.popleft()
            if len(attempts) >= self.max_attempts:
                return False
            attempts.append(now)
            return True

    def reset(self, key: str) -> None:
        if self.redis is not None:
            self.redis.delete(key)
            return
        with self._lock:
            self._attempts.pop(key, None)
