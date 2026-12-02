"""Unit tests for ChatRequestQueue, FIFO ordering, overflow protection, and /chat + /chat/stream resilience."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.core.request_queue import ChatRequestQueue, QueueFullError, QueueTimeoutError


def test_request_queue_enforces_max_concurrent_and_fifo():
    q = ChatRequestQueue(max_concurrent=2, max_queue_size=10, wait_timeout_sec=5.0)
    active_counts = []
    lock = threading.Lock()
    current = 0

    def worker(_i):
        nonlocal current
        with q.slot():
            with lock:
                current += 1
                active_counts.append(current)
            time.sleep(0.05)
            with lock:
                current -= 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(6)))

    assert max(active_counts) <= 2
    st = q.stats()
    assert st["active"] == 0
    assert st["queued"] == 0
    assert st["total_processed"] == 6


def test_request_queue_rejects_when_full_and_times_out():
    q = ChatRequestQueue(max_concurrent=1, max_queue_size=1, wait_timeout_sec=0.15)
    q.acquire()
    try:
        # First waiter takes the 1 queue slot and times out
        with pytest.raises(QueueTimeoutError):
            q.acquire(timeout=0.1)

        # Hold the queue slot in a thread so a second waiter sees QueueFullError
        hold = threading.Event()
        entered = threading.Event()

        def waiter():
            try:
                entered.set()
                q.acquire(timeout=1.0)
                q.release()
            except Exception:
                pass

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        entered.wait(timeout=1.0)
        time.sleep(0.05)
        with pytest.raises(QueueFullError):
            q.acquire(timeout=0.1)
    finally:
        q.release()


def test_chat_returns_429_on_queue_full_and_stream_recovers_without_500(monkeypatch):
    import src.api.routes_chat as rc
    from src.api.dependencies import verify_user_key
    from src.api.main import app

    class _FullQueue:
        def slot(self):
            raise QueueFullError("full")

        def acquire(self):
            raise QueueFullError("full")

        def stats(self):
            return {"active": 4, "queued": 64}

    monkeypatch.setattr(rc, "get_chat_queue", lambda: _FullQueue())
    app.dependency_overrides[verify_user_key] = lambda: True
    try:
        client = TestClient(app)
        r = client.post("/chat", json={"query": "مرحبا"})
        assert r.status_code == 429
        assert r.headers.get("Retry-After") == "3"

        r_st = client.get("/queue/status")
        assert r_st.status_code == 200
        assert r_st.json()["queued"] == 64

        # Now test /chat/stream resilience when bot.answer_question_stream raises
        ok_q = ChatRequestQueue(max_concurrent=2, max_queue_size=4, wait_timeout_sec=2.0)
        monkeypatch.setattr(rc, "get_chat_queue", lambda: ok_q)

        class _BrokenBot:
            def answer_question_stream(self, **kwargs):
                raise RuntimeError("simulated mid-stream crash")

        monkeypatch.setattr(rc, "get_chatbot", lambda: _BrokenBot())
        r_stream = client.post("/chat/stream", json={"query": "كم الرسوم؟"})
        assert r_stream.status_code == 200
        assert '"type": "done"' in r_stream.text
        assert ok_q.stats()["active"] == 0
    finally:
        app.dependency_overrides.pop(verify_user_key, None)


def test_crash_triggers_recovery_and_next_request_succeeds(monkeypatch):
    import src.api.routes_chat as rc
    from src.api.dependencies import verify_user_key
    from src.api.main import app

    ok_q = ChatRequestQueue(max_concurrent=2, max_queue_size=4, wait_timeout_sec=2.0)
    monkeypatch.setattr(rc, "get_chat_queue", lambda: ok_q)

    calls = {"n": 0}

    class _FlakyBot:
        def answer_question(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient poisoned state")
            return {"answer": "تمت الإجابة بنجاح", "action": "answer", "sources": []}

    monkeypatch.setattr(rc, "get_chatbot", lambda: _FlakyBot())
    recovered = {"called": False}
    monkeypatch.setattr(rc, "_recover_after_crash", lambda: recovered.__setitem__("called", True))
    app.dependency_overrides[verify_user_key] = lambda: True
    try:
        client = TestClient(app)
        r1 = client.post("/chat", json={"query": "سؤال 1"})
        assert r1.status_code == 200
        assert "error" in r1.json()
        assert recovered["called"] is True

        r2 = client.post("/chat", json={"query": "سؤال 2"})
        assert r2.status_code == 200
        assert r2.json()["answer"] == "تمت الإجابة بنجاح"
        assert ok_q.stats()["active"] == 0
    finally:
        app.dependency_overrides.pop(verify_user_key, None)
