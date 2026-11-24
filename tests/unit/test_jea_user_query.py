"""Unit tests for JEA User Personal Query Service in Chat."""

from unittest.mock import MagicMock, patch

import pytest

from src.core.rag_engine import RAGChatbot
from src.services.jea_user_query_service import JeaUserQueryService, get_user_query_service


@pytest.mark.unit
class TestUserIdentityExtraction:
    """Test extracting user number and user type from context, query text, or history."""

    def setup_method(self):
        self.service = JeaUserQueryService()

    def test_extract_from_user_context(self):
        ctx = {"engineer_number": "12345", "user_type": "2", "phone": "0790000000"}
        num, utype, phone = self.service.extract_identity(ctx, "مرحبا")
        assert num == "12345"
        assert utype == 2
        assert phone == "0790000000"

    def test_extract_from_alias_context_keys(self):
        ctx = {"p_eng_key": "67890", "type": "مكتب هندسي"}
        num, utype, phone = self.service.extract_identity(ctx, "")
        assert num == "67890"
        assert utype == 5

    def test_extract_from_text(self):
        query = "أنا مهندس رقمي 88990 كم الذمم المالية المترتبة علي؟"
        num, utype, phone = self.service.extract_identity(None, query)
        assert num == "88990"
        assert utype == 2

    def test_extract_from_conversation_history(self):
        history = [
            {"role": "user", "content": "أنا رقمي الهندسي 54321"},
            {"role": "assistant", "content": "أهلاً بك زميلنا المهندس."},
        ]
        query = "كم علي ذمم مالية حالياً؟"
        num, utype, phone = self.service.extract_identity(None, query, history)
        assert num == "54321"

    def test_rejects_uuid_and_tracking_ids_as_engineer_number(self):
        # A browser session / visitor UUID must NEVER be parsed as an engineer number
        ctx = {"user_id": "4bca607f-f6d5-46f3-9135-61240ff2aa08"}
        num, utype, phone = self.service.extract_identity(ctx, "كم الذمم المالية؟")
        assert num is None

    def test_prefers_text_number_when_context_contains_uuid(self):
        ctx = {"user_id": "4bca607f-f6d5-46f3-9135-61240ff2aa08"}
        query = "أنا مهندس ورقمي 998877 كم رصيدي؟"
        num, utype, phone = self.service.extract_identity(ctx, query)
        assert num == "998877"


@pytest.mark.unit
class TestPersonalDataRouting:
    """The understanding model names the tool; the service only runs known tools."""

    def setup_method(self):
        self.service = JeaUserQueryService()

    def test_unknown_or_missing_tool_is_not_handled(self):
        ctx = {"engineer_number": "12345", "user_type": "2"}
        assert self.service.handle_personal_inquiry("ما هي شروط التقاعد؟", ctx, intent=None) is None
        assert self.service.handle_personal_inquiry("x", ctx, intent="weather") is None

    def test_general_pension_fund_question_is_not_handled_as_personal_data(self):
        ctx = {"engineer_number": "12345", "user_type": "2"}
        # General query about pension fund and financial situation should return None to let RAG answer it
        res = self.service.handle_personal_inquiry("اخبرني عن صندوق التقاعد والوضع المالي", ctx, intent="financial")
        assert res is None

    @patch("src.services.jea_user_query_service.JeaUserQueryService.get_experiences", return_value=[])
    @patch("src.services.jea_user_query_service.JeaUserQueryService.format_experiences", return_value="خبرات")
    def test_known_tool_runs_for_the_signed_in_member(self, mock_fmt, mock_get):
        res = self.service.handle_personal_inquiry(
            "عرض خبراتي", {"engineer_number": "12345", "user_type": "2"}, intent="experience")
        assert res["type"] == "experience" and res["answer"] == "خبرات"
        mock_get.assert_called_once_with("12345")


@pytest.mark.unit
class TestFinancialInquiryFormatting:
    """Test calculating financial balances and formatting markdown response."""

    def setup_method(self):
        self.service = JeaUserQueryService()

    @patch("requests.Session.get")
    def test_financial_inquiry_calculation(self, mock_get):
        # Mock responses for 4 endpoints
        def side_effect(url, **kwargs):
            m = MagicMock()
            m.status_code = 200
            m.raise_for_status = MagicMock()
            if "GetFinInquiry1" in url:
                m.json.return_value = {
                    "Table": [
                        {
                            "V_ENG_KEY": 12345,
                            "V_ENG_NAME": "أحمد محمود",
                            "V_ENG_MOMARES": "ممارس",
                            "V_CURR_SLICE": "280",
                            "V_SYSDATE": "2026-11-12",
                        }
                    ]
                }
            elif "GetFinInquiry2" in url:
                m.json.return_value = {
                    "Table": [
                        {"TRANS_DESC": "اشتراك سنوي 2026", "TOTAL": 60.0},
                        {"TRANS_DESC": "رسوم هوية", "TOTAL": 10.0},
                    ]
                }
            elif "GetFinInquiry3" in url:
                m.json.return_value = {
                    "Table": [{"TOTAL": 120.0}]
                }
            elif "GetFinInquiry4" in url:
                m.json.return_value = {
                    "Table": [{"AMT": 20.0}]
                }
            return m

        mock_get.side_effect = side_effect

        data = self.service.get_financial_inquiry("12345")
        assert data["receivables_sum"] == 70.0
        assert data["retirement_sum"] == 120.0
        assert data["deposits_sum"] == 20.0
        # Net dues = 70 + 120 - 20 = 170.0
        assert data["net_dues"] == 170.0

        formatted = self.service.format_financial_inquiry("12345", data)
        assert "أحمد محمود" in formatted
        assert "12345" in formatted
        assert "ممارس" in formatted
        assert "70.0 د.أ" in formatted
        assert "120.0 د.أ" in formatted
        assert "صافي الذمم المطلوبة للسداد: 170.0 د.أ" in formatted


@pytest.mark.unit
class TestPersonalDataNeedsSignIn:
    """A member's records are shown only for the identity the backend authenticated."""

    def test_anonymous_member_is_asked_to_sign_in(self):
        res = JeaUserQueryService().handle_personal_inquiry(
            query="كم ذممي المالية؟", user_context=None, history=[], intent="financial")
        assert res["type"] == "missing_number_prompt"
        assert "تسجيل الدخول" in res["answer"] or "سجّل الدخول" in res["answer"]

    @patch("src.services.jea_user_query_service.JeaUserQueryService.get_financial_inquiry")
    def test_number_typed_in_chat_is_not_used(self, mock_fin):
        res = JeaUserQueryService().handle_personal_inquiry(
            query="رقمي الهندسي 88990 كم علي ذمم؟", user_context=None,
            history=[{"role": "user", "content": "أنا رقمي 54321"}], intent="financial")
        assert res["type"] == "missing_number_prompt"
        mock_fin.assert_not_called()

    def test_english_message(self):
        res = JeaUserQueryService().handle_personal_inquiry(
            query="my dues", user_context=None, lang="en", intent="financial")
        assert "sign in" in res["answer"]


@pytest.mark.unit
class TestHealthCardsFormatting:
    """Test health card response formatting."""

    def test_health_card_formatting(self):
        service = JeaUserQueryService()
        sample_cards = [
            {
                "SUBSCRIBER_NAME": "سامي يوسف",
                "BEN_NAME": "سامي يوسف",
                "RELATION": "المشترك نفسه",
                "CARD_ID": "HC-101",
                "GRADE": "درجة أولى",
                "EXPIRY_DATE": "2026-12-31",
            },
            {
                "SUBSCRIBER_NAME": "سامي يوسف",
                "BEN_NAME": "منى سامي",
                "RELATION": "ابنة",
                "CARD_ID": "HC-102",
                "GRADE": "درجة أولى",
                "EXPIRY_DATE": "2026-12-31",
            },
        ]
        formatted = service.format_health_cards("99887", sample_cards)
        assert "سامي يوسف" in formatted
        assert "منى سامي" in formatted
        assert "درجة أولى" in formatted
        assert "HC-101" in formatted


@pytest.mark.unit
class TestRAGChatbotPersonalIntegration:
    """RAGChatbot -> AssistantEngine routes a personal-data request to the member's records."""

    @patch("src.services.jea_user_query_service.JeaUserQueryService.get_financial_inquiry")
    def test_chatbot_answers_financial_inquiry_with_context(self, mock_fin, monkeypatch):
        from src.assistant import engine as engine_mod
        from src.assistant.understanding import Understanding
        from src.core import rag_engine

        mock_fin.return_value = {
            "basic": {"V_ENG_NAME": "طارق علي", "V_ENG_MOMARES": "ممارس", "V_CURR_SLICE": "180"},
            "receivables": [], "retirement": [], "deposits": [],
            "receivables_sum": 50.0, "retirement_sum": 0.0, "deposits_sum": 0.0, "net_dues": 50.0,
        }
        monkeypatch.setattr(engine_mod, "understand", lambda *a, **k: Understanding(
            message="كم علي ذمم مالية؟", intent="personal_data", personal_data="financial",
            standalone_question="كم علي ذمم مالية؟"))
        flows = MagicMock()
        flows.book.departments.return_value = []
        evidence = MagicMock()
        engine = engine_mod.AssistantEngine(evidence=evidence, flows=flows, cache=MagicMock(**{"get.return_value": None}))
        monkeypatch.setattr(rag_engine.ChatEngineHolder, "get", classmethod(lambda cls: engine))

        resp = RAGChatbot().answer_question(
            query="كم علي ذمم مالية؟", user={"engineer_number": "44332", "user_type": "2"})
        assert "طارق علي" in resp["answer"]
        assert "44332" in resp["answer"]
        assert "50.0 د.أ" in resp["answer"]
        assert resp["cache_hit"] is False
        evidence.gather.assert_not_called()       # no document search for personal records
