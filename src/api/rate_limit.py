"""Small in-memory sliding-window rate limiter (per process).

Enough to stop one client from flooding the chat endpoints or opening tickets in a
loop. A deployment with several worker processes should also limit at the proxy.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import HTTPException, Request


class SlidingWindowLimiter:
    def __init__(self, max_calls: int, window_seconds: float):
        self.max_calls = int(max_calls)
        self.window = float(window_seconds)
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        """Record a call for ``key`` and say whether it is within the limit (0 = no limit)."""
        if self.max_calls <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.max_calls:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # drop idle keys so the table cannot grow without bound
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > self.window]:
                    del self._hits[k]
            return True


chat_limiter = SlidingWindowLimiter(int(os.getenv("RATE_LIMIT_CHAT_PER_MINUTE", "60")), 60.0)
ticket_limiter = SlidingWindowLimiter(int(os.getenv("RATE_LIMIT_TICKETS_PER_HOUR", "5")), 3600.0)


def client_key(request: Request) -> str:
    return request.headers.get("x-api-key") or (request.client.host if request.client else "unknown")


def limit_chat(request: Request) -> None:
    """FastAPI dependency for the chat and search routes."""
    if not chat_limiter.allow(client_key(request)):
        raise HTTPException(status_code=429, detail="Too many requests, please slow down.")
