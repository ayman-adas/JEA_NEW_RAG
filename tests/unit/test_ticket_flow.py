"""Tickets are opened only on request (or a 'yes' to our offer), never automatically."""
import pytest

from src.cache_db.ticket_registry import TicketRegistry
from src.core.localization import t
from src.core.rag_engine import RAGChatbot


class FakeEngine:
    def __init__(self, answer, can_escalate=False):
        self.answer = answer
        self.can_escalate = can_escalate
        self.calls = 0

    def process_query(self, user_query, history=None, session_id=None, lang=None):
        self.calls += 1
        return {"answer": self.answer, "sources": [], "cache_hit": False,
                "can_escalate": self.can_escalate, "moderation": {"flagged": False, "flag_type": "none"}}


@pytest.fixture
def bot(tmp_path, monkeypatch):
    registry = TicketRegistry(db_path=tmp_path / "tickets.db")
    monkeypatch.setattr("src.cache_db.ticket_registry.ticket_registry", registry)

    created = []

    class FakeClient:
        def create_internal_ticket(self, **kwargs):
            created.append(kwargs)
            rec = registry.create_ticket(
                title=kwargs["title"], content=kwargs["content"], reference_id=f"TCK-{len(created)}",
                session_id=kwargs.get("session_id"), query=kwargs.get("query"),
            )
            return {"success": True, "ticket_id": rec["reference_id"]}

    monkeypatch.setattr("src.services.backend_client.BackendTicketingClient", FakeClient)

    chatbot = RAGChatbot.__new__(RAGChatbot)
    chatbot.engine = FakeEngine(t("ABSTAIN_MESSAGE", "ar") + "\n\n" + t("TICKET_OFFER", "ar"), can_escalate=True)
    chatbot.created = created
    return chatbot


OFFER_HISTORY = [
    {"role": "user", "content": "شو تكلفة الحصول على براءة ذمة؟"},
    {"role": "assistant", "content": t("ABSTAIN_MESSAGE", "ar") + "\n\n" + t("TICKET_OFFER", "ar")},
]


@pytest.mark.unit
class TestTicketFlow:
    def test_unanswered_question_does_not_open_a_ticket_automatically(self, bot):
        res = bot.answer_question("شو تكلفة براءة الذمة؟", session_id="s1")
        assert bot.created == []
        assert res["escalated"] is False and res["can_escalate"] is True

    def test_yes_after_offer_opens_a_ticket_for_the_previous_question(self, bot):
        res = bot.answer_question("نعم", history=OFFER_HISTORY, session_id="s1")
        assert res["escalated"] is True and res["ticket_id"]
        assert "براءة ذمة" in bot.created[0]["query"]
        assert bot.engine.calls == 0                      # no new search for a plain "yes"

    def test_yes_without_an_offer_is_just_a_message(self, bot):
        bot.answer_question("نعم", history=[{"role": "user", "content": "x"},
                                            {"role": "assistant", "content": "جواب عادي"}], session_id="s1")
        assert bot.created == []

    def test_explicit_request_opens_a_ticket(self, bot):
        res = bot.answer_question("بدي افتح تذكرة بخصوص معاملة متأخرة من شهرين", session_id="s1")
        assert res["escalated"] is True and len(bot.created) == 1

    def test_bare_request_asks_for_the_question(self, bot):
        res = bot.answer_question("افتح تذكرة", session_id="s1")
        assert bot.created == [] and res["answer"] == t("TICKET_NOTHING_TO_ESCALATE", "ar")

    def test_same_question_in_same_session_does_not_duplicate(self, bot):
        first = bot.answer_question("نعم", history=OFFER_HISTORY, session_id="s1")
        second = bot.answer_question("نعم", history=OFFER_HISTORY, session_id="s1")
        assert len(bot.created) == 1
        assert second["ticket_id"] == first["ticket_id"]

    def test_english_yes(self, bot):
        history = [
            {"role": "user", "content": "How do I get a clearance certificate?"},
            {"role": "assistant", "content": t("ABSTAIN_MESSAGE", "en") + "\n\n" + t("TICKET_OFFER", "en")},
        ]
        res = bot.answer_question("yes", history=history, session_id="s2")
        assert res["escalated"] is True
        assert "ticket has been opened" in res["answer"]

    def test_transfer_to_registration_department_request(self, bot):
        res = bot.answer_question("حولني لقسم التسجيل بدي أستفسر عن دراستي في بريطانيا", session_id="s3")
        assert res["escalated"] is True
        assert len(bot.created) == 1
        assert bot.created[0]["service_category_id"] == "قسم القبول والتسجيل"
        assert "قسم القبول والتسجيل" in res["answer"]

    def test_transfer_offer_followed_by_yes_assigns_department(self, bot):
        history = [
            {"role": "user", "content": "أنا درست هندسة بنظام 3 سنوات"},
            {"role": "assistant", "content": "فأستطيع تحويل ملفك إلى موظف القبول والتسجيل ليدرسه.\n\n" + t("TICKET_OFFER", "ar")},
        ]
        res = bot.answer_question("نعم", history=history, session_id="s4")
        assert res["escalated"] is True
        assert bot.created[0]["service_category_id"] == "قسم القبول والتسجيل"
        assert "قسم القبول والتسجيل" in res["answer"]
