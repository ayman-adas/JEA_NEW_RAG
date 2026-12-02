"""Bounded FIFO request queue and concurrency limiter for /chat and /chat/stream.

Prevents threadpool exhaustion, INFERENCE_LOCK stampedes, and OOM / 500 crashes
when bursts of concurrent questions arrive.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Deque, Dict, Iterator, Optional

from src.config import MAX_CONCURRENT_CHAT, MAX_QUEUE_SIZE, QUEUE_WAIT_TIMEOUT_SEC

logger = logging.getLogger("request_queue")


class QueueFullError(RuntimeError):
    """Raised when the waiting queue has reached max_queue_size."""


class QueueTimeoutError(RuntimeError):
    """Raised when a queued request waited longer than wait_timeout_sec."""


class ChatRequestQueue:
    """Thread-safe bounded FIFO queue limiting concurrent RAG/LLM executions."""

    def __init__(
        self,
        max_concurrent: int = MAX_CONCURRENT_CHAT,
        max_queue_size: int = MAX_QUEUE_SIZE,
        wait_timeout_sec: float = QUEUE_WAIT_TIMEOUT_SEC,
    ) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_queue_size = max(0, int(max_queue_size))
        self.wait_timeout_sec = max(0.1, float(wait_timeout_sec))

        self._lock = threading.Lock()
        self._active = 0
        self._waiters: Deque[threading.Event] = deque()
        self._total_processed = 0
        self._total_rejected = 0
        self._total_timed_out = 0

    def acquire(self, timeout: Optional[float] = None) -> float:
        """Acquire an execution slot in FIFO order. Returns wait time in seconds."""
        wait_limit = self.wait_timeout_sec if timeout is None else max(0.05, float(timeout))
        t0 = time.perf_counter()

        with self._lock:
            if self._active < self.max_concurrent and not self._waiters:
                self._active += 1
                return 0.0
            if len(self._waiters) >= self.max_queue_size:
                self._total_rejected += 1
                raise QueueFullError(
                    f"Server busy: {self._active} active, {len(self._waiters)} queued (max {self.max_queue_size})."
                )
            ev = threading.Event()
            self._waiters.append(ev)

        granted = ev.wait(timeout=wait_limit)
        if not granted:
            with self._lock:
                try:
                    self._waiters.remove(ev)
                except ValueError:
                    # Slot was just handed to us right as timeout elapsed; release it cleanly
                    if ev.is_set():
                        self._release_locked()
                        return time.perf_counter() - t0
                self._total_timed_out += 1
            raise QueueTimeoutError(f"Queued request timed out after {wait_limit:.1f}s.")

        return round(time.perf_counter() - t0, 3)

    def _release_locked(self) -> None:
        if self._waiters:
            nxt = self._waiters.popleft()
            nxt.set()
        else:
            self._active = max(0, self._active - 1)

    def release(self) -> None:
        with self._lock:
            self._total_processed += 1
            self._release_locked()

    @contextmanager
    def slot(self, timeout: Optional[float] = None) -> Iterator[float]:
        waited = self.acquire(timeout=timeout)
        try:
            yield waited
        finally:
            self.release()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "queued": len(self._waiters),
                "max_concurrent": self.max_concurrent,
                "max_queue_size": self.max_queue_size,
                "wait_timeout_sec": self.wait_timeout_sec,
                "total_processed": self._total_processed,
                "total_rejected": self._total_rejected,
                "total_timed_out": self._total_timed_out,
            }


_queue: Optional[ChatRequestQueue] = None
_queue_lock = threading.Lock()


def get_chat_queue() -> ChatRequestQueue:
    global _queue
    if _queue is None:
        with _queue_lock:
            if _queue is None:
                _queue = ChatRequestQueue()
    return _queue
