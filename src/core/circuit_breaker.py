"""Tiny thread-safe circuit breaker for flaky upstream services.

After ``failure_threshold`` consecutive failures the circuit opens for ``reset_timeout``
seconds: callers fail fast (no 15 s timeouts piling up) and one trial call is let through
afterwards (half-open) to detect recovery.
"""

from __future__ import annotations

import threading
import time
from typing import Dict


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 3, reset_timeout: float = 60.0):
        self.name = name
        self.failure_threshold = int(failure_threshold)
        self.reset_timeout = float(reset_timeout)
        self._failures = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        """True when a call may go through (closed, or open long enough for one trial call)."""
        with self._lock:
            if self._failures < self.failure_threshold:
                return True
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                self._opened_at = time.monotonic()  # half-open: one trial, then re-evaluate
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    def state(self) -> Dict[str, object]:
        with self._lock:
            is_open = self._failures >= self.failure_threshold
            return {
                "name": self.name,
                "state": "open" if is_open else "closed",
                "consecutive_failures": self._failures,
            }
