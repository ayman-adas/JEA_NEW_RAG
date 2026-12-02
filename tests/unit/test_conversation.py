"""Follow-up questions, small talk, ticket requests and rewrite safety."""
import pytest

from src.core.smalltalk import classify_smalltalk, is_affirmation, is_ticket_request
from src.pipeline.stage_01_understand.arat5_rewriter import is_usable_rewrite
from src.pipeline.stage_01_understand.query_preprocessor import QueryPreprocessor

HISTORY = [
    {"role": "user", "content": "بدي أعرف عن منفعة الحج"},
    {"role": "assistant", "content": "منفعة الحج تمويل بسقف محدد."},
]


@pytest.mark.unit
class TestFollowUps:
    def setup_method(self):
        self.pre = QueryPreprocessor()

    def test_short_followup_gets_previous_question(self):
        q = self.pre.condense_history("وقديش المدة؟", HISTORY)
        assert "منفعة الحج" in q and "وقديش المدة" in q

    def test_standalone_question_is_untouched(self):
        # names a guild topic itself -> not a follow-up
        assert self.pre.condense_history("شو سلم الرواتب؟", HISTORY) == "شو سلم الرواتب؟"

    def test_long_question_is_untouched(self):
        long_q = "ما هي الأوراق والوثائق المطلوبة لتسجيل المهندسين الأجانب في النقابة هذا العام"
        assert self.pre.condense_history(long_q, HISTORY) == long_q

    def test_no_history(self):
        assert self.pre.condense_history("وقديش المدة؟", []) == "وقديش المدة؟"

    def test_process_searches_every_wording(self):
        obj = self.pre.process("وقديش المدة؟", history=HISTORY)
        qs = obj["search_queries"]
        assert any("منفعة الحج" in q for q in qs)       # history-completed wording
        assert any(q == "وقديش المدة؟" for q in qs)     # the user's own wording
        assert len(qs) == len(set(qs))

    def test_search_queries_keep_original_spelling(self):
        obj = self.pre.process("شو شروط نقابة المهندسين الأردنيين؟")
        assert any("نقابة" in q for q in obj["search_queries"])  # not folded to "نقابه"


@pytest.mark.unit
class TestRewriteSafety:
    def test_garbage_is_rejected(self):
        assert not is_usable_rewrite("🚫 🚫 🚫 🚫", "كم رسم الاشتراك")
        assert not is_usable_rewrite("و و و و و و", "كم رسم الاشتراك")

    def test_unrelated_text_is_rejected(self):
        assert not is_usable_rewrite("الطقس جميل اليوم", "كم رسم الاشتراك السنوي")

    def test_good_rewrite_is_accepted(self):
        assert is_usable_rewrite("كم رسم الاشتراك السنوي في النقابة", "قديش رسم الاشتراك السنوي")


@pytest.mark.unit
class TestSmallTalkAndTickets:
    @pytest.mark.parametrize("text,kind", [
        ("مرحبا", "greeting"), ("السلام عليكم", "greeting"), ("hello", "greeting"),
        ("شكرا", "thanks"), ("يعطيك العافية", "thanks"), ("thanks", "thanks"),
        ("مع السلامة", "bye"), ("bye", "bye"),
    ])
    def test_small_talk_detected(self, text, kind):
        assert classify_smalltalk(text) == kind

    @pytest.mark.parametrize("text", [
        "مرحبا شو سلم الرواتب", "قديش سقف الحج", "how much is the fee", "",
    ])
    def test_real_questions_are_not_small_talk(self, text):
        assert classify_smalltalk(text) is None

    @pytest.mark.parametrize("text", [
        "افتح تذكرة", "بدي افتح تذكرة دعم", "فتح تذكرة دعم (مشكلة مالية)", "open a ticket", "please create a support ticket",
    ])
    def test_ticket_requests(self, text):
        assert is_ticket_request(text)

    def test_normal_question_is_not_a_ticket_request(self):
        assert not is_ticket_request("شو سلم الرواتب")

    @pytest.mark.parametrize("text", ["نعم", "ايوه", "yes", "ok", "تمام"])
    def test_affirmations(self, text):
        assert is_affirmation(text)

    def test_question_is_not_an_affirmation(self):
        assert not is_affirmation("نعم قديش السقف")
