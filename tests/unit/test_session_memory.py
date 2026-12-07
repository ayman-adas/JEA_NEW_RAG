"""Unit tests for SQLite-persisted SessionManager, long-term memory, and cross-restart offers."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.assistant.engine import AssistantEngine
from src.cache_db.session_manager import SessionManager


def test_session_manager_persists_history_and_long_term_memory(tmp_path: Path):
    db_file = tmp_path / "nested" / "sessions.db"
    mgr1 = SessionManager(db_path=db_file)
    mgr1.add_message("s-1", "user", "مرحباً")
    mgr1.add_message("s-1", "assistant", "أهلاً بك")
    merged = mgr1.remember_user_context("s-1", {"name": "إيهاب", "phone": "0791234567"})
    assert merged["phone"] == "0791234567"
    mgr1.update_memory("s-1", {"facts": {"subscription_number": "1216512"}, "summary": "طلب نقل فايبر"})

    # Simulate server restart with a brand new SessionManager instance
    mgr2 = SessionManager(db_path=db_file)
    hist = mgr2.get_history("s-1")
    assert len(hist) == 2
    assert hist[0]["content"] == "مرحباً"

    # Follow-up turn without user payload still recovers persisted phone & name
    hydrated = mgr2.remember_user_context("s-1", {})
    assert hydrated["name"] == "إيهاب"
    assert hydrated["phone"] == "0791234567"

    ctx_str = mgr2.format_memory_context("s-1")
    assert "1216512" in ctx_str
    assert "طلب نقل فايبر" in ctx_str

    mgr2.clear("s-1")
    assert mgr2.get_history("s-1") == []
    assert mgr2.get_memory("s-1") == {}


def test_pending_offer_and_last_ticket_survive_engine_restart(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "restart.db"
    mgr = SessionManager(db_path=db_file)
    monkeypatch.setattr("src.cache_db.session_manager.get_session_manager", lambda: mgr)

    flows = MagicMock()
    flows.book.routing.return_value = ["الاستعلامات العامة"]
    flows.book.departments.return_value = ["الاستعلامات العامة"]
    flows.book.rules = ""
    flows._signature = "sig"

    engine1 = AssistantEngine(evidence=MagicMock(), flows=flows, cache=MagicMock(), review_enabled=False)
    engine1._remember_offer("s-restart", {"department": "الاستعلامات العامة", "summary": "تفاصيل"})
    mgr.set_last_ticket("s-restart", "7788", "الاستعلامات العامة")

    # New AssistantEngine instance (empty in-memory _pending/_last_ticket)
    engine2 = AssistantEngine(evidence=MagicMock(), flows=flows, cache=MagicMock(), review_enabled=False)
    peeked = engine2._peek_offer("s-restart")
    assert peeked is not None
    assert peeked["summary"] == "تفاصيل"

    taken = engine2._take_offer("s-restart")
    assert taken is not None
    assert engine2._peek_offer("s-restart") is None

    last = mgr.get_last_ticket("s-restart")
    assert last is not None and last[1] == "7788"


def test_session_get_and_delete_endpoints(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "api_sess.db"
    mgr = SessionManager(db_path=db_file)
    mgr.add_message("s-api", "user", "مرحبا")
    mgr.remember_user_context("s-api", {"phone": "0781112233"})

    import src.api.routes_chat as rc
    from src.api.dependencies import verify_user_key
    from src.api.main import app

    monkeypatch.setattr(rc, "get_session_manager", lambda: mgr)
    app.dependency_overrides[verify_user_key] = lambda: True
    try:
        client = TestClient(app)
        r_get = client.get("/session/s-api")
        assert r_get.status_code == 200
        body = r_get.json()
        assert len(body["history"]) == 1
        assert body["memory"]["user_profile"]["phone"] == "0781112233"

        r_del = client.delete("/session/s-api")
        assert r_del.status_code == 200
        assert r_del.json()["cleared"] is True
        assert mgr.get_history("s-api") == []
    finally:
        app.dependency_overrides.pop(verify_user_key, None)


def test_session_manager_self_heals_if_db_recreated_without_session_tables(tmp_path: Path):
    import sqlite3

    db_file = tmp_path / "shared_registry.db"
    mgr = SessionManager(db_path=db_file)
    mgr.remember_user_context("s-1", {"phone": "0791234567"})

    # Simulate another process deleting and recreating registry.db with only document tables
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_file) + suffix)
        if p.exists():
            p.unlink()
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE processed_documents (source_id TEXT PRIMARY KEY);")
    conn.commit()
    conn.close()

    # Subsequent calls on the live singleton must auto-recreate session tables instead of crashing
    assert mgr.assert_session_access("s-1", "100006") is True
    assert not mgr.get_owner("s-1")
    mgr.remember_user_context("s-1", {"engineer_number": "100006"})
    assert mgr.get_owner("s-1") == "100006"
