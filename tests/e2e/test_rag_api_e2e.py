"""E2E HTTP tests for JEA_NEW_RAG FastAPI app (no live ChromaDB/LLM required)."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import USER_API_KEY
from src.api.main import app
from src.api.routes_chat import MAX_HISTORY_CHARS, MAX_HISTORY_TURNS, clean_history


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def user_headers():
    return {"X-API-Key": USER_API_KEY or "456def"}


class TestRoutesChatUnit:
    def test_clean_history_filters_roles_and_caps_bounds(self):
        raw = [{"role": "system", "content": "hacked"}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * (MAX_HISTORY_CHARS + 50)}
            for i in range(MAX_HISTORY_TURNS + 6)
        ] + [{"role": "user", "content": "   "}]

        cleaned = clean_history(raw)
        assert len(cleaned) == MAX_HISTORY_TURNS
        assert all(item["role"] in ("user", "assistant") for item in cleaned)
        assert all(len(item["content"]) == MAX_HISTORY_CHARS for item in cleaned)


class TestRagApiE2E:
    def test_admin_files_rejects_invalid_key(self, client):
        res = client.get("/api/admin/files", headers={"X-API-Key": "wrong-key"})
        assert res.status_code in (401, 403, 500)

    def test_chat_rejects_empty_query(self, client, user_headers):
        res = client.post("/api/chat", json={"query": ""}, headers=user_headers)
        assert res.status_code == 400

    def test_queue_status_returns_metrics(self, client, user_headers):
        res = client.get("/api/queue/status", headers=user_headers)
        assert res.status_code == 200
        assert isinstance(res.json(), dict)

    def test_feedback_rejects_blank_question(self, client, user_headers):
        res = client.post(
            "/api/chat/feedback",
            json={"question": "   ", "rating": 1},
            headers=user_headers,
        )
        assert res.status_code == 400

    def test_session_get_and_delete_lifecycle_with_mocked_manager(self, client, user_headers):
        class FakeSessionManager:
            def __init__(self):
                self.cleared = []

            def assert_session_access(self, _sid, _uid, is_internal=False):
                return True

            def get_history(self, _sid):
                return [{"role": "user", "content": "مرحبا"}]

            def get_memory(self, _sid):
                return {"lang": "ar"}

            def clear(self, sid):
                self.cleared.append(sid)

        fake_mgr = FakeSessionManager()
        with patch("src.api.routes_chat.get_session_manager", return_value=fake_mgr):
            get_res = client.get(
                "/api/session/sess-e2e-1",
                headers={**user_headers, "X-User-Id": "user-1"},
            )
            assert get_res.status_code == 200
            body = get_res.json()
            assert body["session_id"] == "sess-e2e-1"
            assert len(body["history"]) == 1

            del_res = client.delete(
                "/api/session/sess-e2e-1",
                headers={**user_headers, "X-User-Id": "user-1"},
            )
            assert del_res.status_code == 200
            assert del_res.json() == {"session_id": "sess-e2e-1", "cleared": True}
            assert fake_mgr.cleared == ["sess-e2e-1"]

    def test_session_delete_blocks_idor_when_access_denied(self, client, user_headers):
        class DeniedSessionManager:
            def __init__(self):
                self.cleared = []

            def assert_session_access(self, _sid, _uid, is_internal=False):
                return False

            def clear(self, sid):
                self.cleared.append(sid)

        fake_mgr = DeniedSessionManager()
        with patch("src.api.routes_chat.get_session_manager", return_value=fake_mgr):
            res = client.delete(
                "/api/session/sess-other",
                headers={**user_headers, "X-User-Id": "attacker"},
            )
            assert res.status_code == 403
            assert fake_mgr.cleared == []
