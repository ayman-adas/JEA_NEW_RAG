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


@pytest.mark.unit
class TestInquiryIntentDetection:
    """Test intent classification for personal service inquiries."""

    def setup_method(self):
        self.service = JeaUserQueryService()

    def test_financial_intent(self):
        assert self.service.detect_inquiry_intent("بدي استعلام مالي") == "financial"
        assert self.service.detect_inquiry_intent("كم ذممي المالية؟") == "financial"
        assert self.service.detect_inquiry_intent("كم علي فلوس للنقابة؟") == "financial"

    def test_health_card_intent(self):
        assert self.service.detect_inquiry_intent("استعلام عن بطاقة التأمين الصحي") == "health_card"
        assert self.service.detect_inquiry_intent("من هم أفراد عائلتي بالتأمين؟") == "health_card"

    def test_pension_statement_intent(self):
        assert self.service.detect_inquiry_intent("كشف مسددات التقاعد") == "pension_statement"
        assert self.service.detect_inquiry_intent("كم مسدد للتقاعد تاريخيا؟") == "pension_statement"

    def test_experience_intent(self):
        assert self.service.detect_inquiry_intent("عرض خبراتي المعتمدة") == "experience"
        assert self.service.detect_inquiry_intent("سنوات الخبرة المسجلة لي") == "experience"

    def test_general_query_returns_none(self):
        # General non-personalized queries should fall back to standard RAG
        assert self.service.detect_inquiry_intent("ما هي شروط التقاعد المبكر؟") is None
        assert self.service.detect_inquiry_intent("أين يقع مقر النقابة في عمان؟") is None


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
class TestMissingNumberPrompt:
    """Test that asking for personal services without a number prompts for it."""

    def test_missing_number_prompts_clearly(self):
        service = JeaUserQueryService()
        res = service.handle_personal_inquiry(
            query="كم ذممي المالية؟",
            user_context=None,
            history=[],
        )
        assert res is not None
        assert res["type"] == "missing_number_prompt"
        assert "الرقم الهندسي" in res["answer"]
        assert "12345" in res["answer"]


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
    """Test RAGChatbot integration with personal service inquiries."""

    @patch("src.services.jea_user_query_service.JeaUserQueryService.get_financial_inquiry")
    def test_chatbot_answers_financial_inquiry_with_context(self, mock_fin):
        mock_fin.return_value = {
            "basic": {"V_ENG_NAME": "طارق علي", "V_ENG_MOMARES": "ممارس", "V_CURR_SLICE": "180"},
            "receivables": [],
            "retirement": [],
            "deposits": [],
            "receivables_sum": 50.0,
            "retirement_sum": 0.0,
            "deposits_sum": 0.0,
            "net_dues": 50.0,
        }

        chatbot = RAGChatbot()
        resp = chatbot.answer_question(
            query="كم علي ذمم مالية؟",
            user={"engineer_number": "44332", "user_type": "2"},
        )
        assert "طارق علي" in resp["answer"]
        assert "44332" in resp["answer"]
        assert "50.0 د.أ" in resp["answer"]
        assert resp["cache_hit"] is False

