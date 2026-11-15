import pytest
from unittest.mock import MagicMock, patch

from src.cache_db.session_manager import SessionManager, get_session_manager
from src.pipeline.stage_01_understand.query_preprocessor import QueryPreprocessor


class TestSessionManager:
    @pytest.fixture
    def session_mgr(self, tmp_path):
        db_file = tmp_path / "test_session_reg.db"
        return SessionManager(db_path=db_file)

    def test_add_and_retrieve_history(self, session_mgr):
        sid = "sess-abc-123"
        session_mgr.add_message(sid, "user", "شو شروط الانتساب للأردنيين؟")
        session_mgr.add_message(sid, "assistant", "شروط تسجيل الأردنيين تتطلب مصدقة الثانوية والبكالوريوس.")

        history = session_mgr.get_history(sid)
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "شو شروط الانتساب للأردنيين؟"
        assert history[1]["role"] == "assistant"
        assert "مصدقة الثانوية" in history[1]["content"]

    def test_sync_history_deduplication(self, session_mgr):
        sid = "sess-dedup"
        initial = [
            {"role": "user", "content": "أول رسالة"},
            {"role": "assistant", "content": "أول رد"},
        ]
        session_mgr.sync_history(sid, initial)

        # Syncing again with same messages should not duplicate
        session_mgr.sync_history(sid, initial)
        history = session_mgr.get_history(sid)
        assert len(history) == 2

        # Syncing with new turn appends
        extended = initial + [{"role": "user", "content": "ثاني رسالة"}]
        session_mgr.sync_history(sid, extended)
        history2 = session_mgr.get_history(sid)
        assert len(history2) == 3
        assert history2[-1]["content"] == "ثاني رسالة"

    def test_clear_session(self, session_mgr):
        sid = "sess-clear"
        session_mgr.add_message(sid, "user", "مرحبا")
        assert len(session_mgr.get_history(sid)) == 1

        session_mgr.clear(sid)
        assert len(session_mgr.get_history(sid)) == 0


class TestFollowupContextEnrichment:
    @pytest.fixture
    def qp(self):
        return QueryPreprocessor()

    def test_standalone_query_unchanged(self, qp):
        q = "ما هي الوثائق المطلوبة لتسجيل المهندسين الأردنيين خريجي الجامعات الأردنية؟"
        assert qp.is_followup_query(q) is False
        condensed = qp.condense_history(q, history=[])
        assert condensed == q

    def test_followup_with_waw_connector(self, qp):
        history = [
            {"role": "user", "content": "شو شروط الانتساب للنقابة؟"},
            {"role": "assistant", "content": "الانتساب يتطلب الشهادات وعدم محكومية."},
        ]
        q = "وكم الرسوم؟"
        assert qp.is_followup_query(q) is True
        condensed = qp.condense_history(q, history=history)
        assert "الانتساب" in condensed
        assert "وكم الرسوم" in condensed

    def test_followup_with_pronoun_reference(self, qp):
        history = [
            {"role": "user", "content": "أنا خريج الجامعة الأردنية هندسة مدنية"},
            {"role": "assistant", "content": "أهلاً بك، الرسوم 136 ديناراً."},
        ]
        q = "وصاحبي الثاني مصري كم بدفع؟"
        assert qp.is_followup_query(q) is True
        condensed = qp.condense_history(q, history=history)
        assert "مصري" in condensed
        assert "خريج الجامعة الأردنية" in condensed

    def test_followup_insurance_attribute(self, qp):
        history = [
            {"role": "user", "content": "بدي معلومات عن برنامج شفاء للتأمين الصحي"},
            {"role": "assistant", "content": "برنامج شفاء يغطي الإقامة داخل المستشفى والولادة فقط."},
        ]
        q = "كم القسط لعمر 32؟"
        assert qp.is_followup_query(q) is True
        condensed = qp.condense_history(q, history=history)
        assert "برنامج شفاء" in condensed
        assert "عمر 32" in condensed


    def test_followup_nationalities_registration(self, qp):
        history = [
            {"role": "user", "content": "شو الوثائق المطلوبة؟"},
            {"role": "assistant", "content": "الوثائق المطلوبة لتسجيل المهندسين الأردنيين خريجي الجامعات الأردنية... يدفع رسوم 136 دينار."},
        ]
        q = "وصاحبي مصري، وصاحبي الثاني ألماني؟"
        assert qp.is_followup_query(q) is True
        condensed = qp.condense_history(q, history=history)
        assert "تسجيل المهندسين" in condensed or "الوثائق المطلوبة" in condensed
        assert "مصري" in condensed
        assert "ألماني" in condensed
        # Verify intent classification matches guild registration
        processed = qp.process(q, history=history)
        assert any(it in processed["intent"] for it in ("MEMBERSHIP", "REGISTRATION_DOCS"))


class TestChatRouteSessionIntegration:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        return TestClient(app)

    def test_multi_turn_session_preservation(self, client):
        sid = "integration-session-999"
        get_session_manager().clear_session(sid)
        headers = {
            "Content-Type": "application/json",
            "X-API-Key": "jea_admin_master_key_2026"
        }

        # Turn 1
        with patch("src.api.routes_chat.get_chatbot") as mock_bot_getter:
            mock_bot = MagicMock()
            mock_bot.answer_question.return_value = {
                "answer": "رسوم الانتساب للأردني 136 ديناراً.",
                "sources": [],
                "language": "ar"
            }
            mock_bot_getter.return_value = mock_bot

            resp1 = client.post(
                "/api/chat",
                json={"query": "كم رسوم الانتساب للأردنيين؟", "session_id": sid},
                headers=headers,
            )
            assert resp1.status_code == 200
            assert "136" in resp1.json()["answer"]

        # Turn 2: User provides NO history array, but provides session_id
        with patch("src.api.routes_chat.get_chatbot") as mock_bot_getter:
            mock_bot = MagicMock()
            mock_bot.answer_question.return_value = {
                "answer": "المهندس العربي يدفع 200 دينار.",
                "sources": [],
                "language": "ar"
            }
            mock_bot_getter.return_value = mock_bot

            resp2 = client.post(
                "/api/chat",
                json={"query": "وصاحبي الثاني مصري كم بدفع؟", "session_id": sid},
                headers=headers,
            )
            assert resp2.status_code == 200

            # Verify that get_chatbot().answer_question was called with loaded history from session!
            call_kwargs = mock_bot.answer_question.call_args[1]
            called_history = call_kwargs.get("history", [])
            assert len(called_history) >= 2
            assert called_history[0]["role"] == "user"
            assert "رسوم الانتساب" in called_history[0]["content"]
            assert called_history[1]["role"] == "assistant"
            assert "136" in called_history[1]["content"]

