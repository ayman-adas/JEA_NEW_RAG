"""End-to-end behaviour of the orchestrator with stubbed models (no GPU, no Ollama)."""
import pytest

from src.cache_db.semantic_cache import SemanticCache
from src.core.localization import t
from src.pipeline.stage_01_understand import lexicon
from src.rag_chatbot_engine import RAGChatbotEngine

HAJJ = {
    "chunk_id": "c1", "parent_id": "p1", "title": "منفعة_الحج.pdf", "doc_title": "منفعة الحج",
    "text": "سقف التمويل 2500 دينار", "parent_text": "منفعة الحج: سقف التمويل 2500 دينار. مدة التقسيط 24 شهر.",
    "cross_encoder_score": 0.9, "final_score": 0.9,
}


class FakeRetriever:
    class embedder:
        """Each distinct text gets its own axis, so different questions never look alike."""
        _axes: dict = {}

        @classmethod
        def embed_single_text(cls, text):
            vec = [0.0] * 64
            vec[cls._axes.setdefault(text, len(cls._axes) % 64)] = 1.0
            return vec

    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def retrieve_multi(self, queries, top_k=30, include_inactive=False):
        self.calls.append({"queries": [q["text"] for q in queries], "include_inactive": include_inactive})
        return [dict(c) for c in self.candidates]


class FakeReranker:
    min_score = 0.1

    def rerank(self, query, candidates, top_k=8):
        return [dict(c) for c in candidates][:top_k]

    def filter_by_threshold(self, candidates, min_score=None):
        return [c for c in candidates if c.get("cross_encoder_score", 0) >= 0.1]


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    import src.config as cfg
    import src.rag_chatbot_engine as engine_module

    monkeypatch.setattr(cfg, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(engine_module, "UNANSWERED_LOG_PATH", tmp_path / "logs" / "unanswered.jsonl")

    def build(candidates, llm_answers):
        engine = RAGChatbotEngine()
        engine.cache = SemanticCache(persist_path=tmp_path / "cache.json", version_fn=lambda: 1)
        engine._retriever = FakeRetriever(candidates)
        engine.reranker = FakeReranker()
        answers = list(llm_answers)
        engine.llm_calls = 0

        engine.rewrites = {}  # question text -> standard Arabic wording the fake model returns

        def fake_generate(prompt):
            if "short Modern Standard Arabic search query" in prompt:  # query rewrite, not an answer
                source = prompt.rsplit("\n\n", 1)[-1]
                return engine.rewrites.get(source, ""), True
            engine.llm_calls += 1
            engine.last_prompt = prompt
            engine.generator.last_flag_detected = False
            return (answers.pop(0) if answers else ""), True

        engine.generator.generate = fake_generate
        return engine

    return build


@pytest.mark.unit
class TestAnswerFlow:
    def test_grounded_answer_is_returned_cached_and_verified(self, make_engine):
        engine = make_engine([HAJJ], ["سقف التمويل 2500 دينار [المصدر 1]"])
        res = engine.process_query("قديش سقف منفعة الحج؟")
        assert "2500" in res["answer"] and res["verification"]["ok"]
        assert res["can_escalate"] is False
        assert engine.llm_calls == 1
        # asked again: served from the cache, the LLM is not called
        again = engine.process_query("قديش سقف منفعة الحج؟")
        assert again["cache_hit"] is True and engine.llm_calls == 1

    def test_invented_number_is_retried_then_replaced_by_safe_message(self, make_engine):
        engine = make_engine([HAJJ], ["السقف 9999 دينار [المصدر 1]", "السقف 8888 دينار [المصدر 1]"])
        res = engine.process_query("قديش سقف منفعة الحج؟")
        assert engine.llm_calls == 2                      # one retry
        assert "9999" not in res["answer"] and "8888" not in res["answer"]
        assert t("UNVERIFIED_MESSAGE", "ar") in res["answer"]
        assert res["can_escalate"] is True and t("TICKET_OFFER", "ar") in res["answer"]
        assert engine.cache.entries == []                 # never cached

    def test_retry_can_fix_the_answer(self, make_engine):
        engine = make_engine([HAJJ], ["السقف 9999 دينار [المصدر 1]", "السقف 2500 دينار [المصدر 1]"])
        res = engine.process_query("قديش سقف منفعة الحج؟")
        assert "2500" in res["answer"] and res["verification"]["ok"]

    def test_llm_outage_does_not_invent_or_offer_ticket(self, make_engine):
        engine = make_engine([HAJJ], [""])
        res = engine.process_query("قديش سقف منفعة الحج؟")
        assert res["answer"] == t("GENERATION_ERROR", "ar")
        assert res["can_escalate"] is False and engine.cache.entries == []

    def test_model_saying_not_found_triggers_offer(self, make_engine):
        engine = make_engine([HAJJ], ["لم أتمكن من العثور على هذه المعلومة في موارد النقابة المتاحة."])
        res = engine.process_query("قديش سقف منفعة الحج؟")
        assert res["can_escalate"] is True


@pytest.mark.unit
class TestFollowUpFlow:
    def test_history_reaches_prompt_and_searches_completed_wording(self, make_engine):
        engine = make_engine([HAJJ], ["مدة التقسيط 24 شهر [المصدر 1]"])
        history = [{"role": "user", "content": "بدي أعرف عن منفعة الحج"},
                   {"role": "assistant", "content": "منفعة الحج تمويل."}]
        res = engine.process_query("وقديش مدة التقسيط؟", history=history)
        assert "بدي أعرف عن منفعة الحج" in engine.last_prompt
        searched = engine._retriever.calls[-1]["queries"]
        assert any("منفعة الحج" in q for q in searched)
        assert res["verification"]["ok"]

    def test_followups_are_not_cached(self, make_engine):
        engine = make_engine([HAJJ], ["مدة التقسيط 24 شهر [المصدر 1]"])
        history = [{"role": "user", "content": "بدي أعرف عن منفعة الحج"}]
        engine.process_query("وقديش مدة التقسيط؟", history=history)
        assert engine.cache.entries == []

    def test_draft_documents_only_when_asked(self, make_engine):
        engine = make_engine([HAJJ], ["السقف 2500 دينار [المصدر 1]"] * 2)
        engine.process_query("قديش سقف منفعة الحج؟")
        assert engine._retriever.calls[-1]["include_inactive"] is False
        engine.process_query("شو المقترح في مشروع تعديل نظام التقاعد؟")
        assert engine._retriever.calls[-1]["include_inactive"] is True


class WordingReranker(FakeReranker):
    """Scores the chunk high only when the query uses the standard word «الرسوم»."""

    def rerank(self, query, candidates, top_k=8):
        score = 0.9 if "الرسوم" in query else 0.02
        return [dict(c, cross_encoder_score=score, final_score=score) for c in candidates][:top_k]


@pytest.mark.unit
class TestQueryWording:
    DIALECT = "بيرجعوا لي المصاري لو انرفض طلبي؟"

    @pytest.fixture(autouse=True)
    def _model_wording_only(self, monkeypatch):
        # these tests are about the model-based rewrite; the vocabulary tables are tested separately
        monkeypatch.setattr(lexicon, "ENABLED", False)

    def test_weak_dialect_question_is_retried_in_standard_arabic(self, make_engine):
        engine = make_engine([HAJJ], ["سقف التمويل 2500 دينار [المصدر 1]"])
        engine.reranker = WordingReranker()
        engine.rewrites[self.DIALECT] = "هل تسترجع الرسوم عند رفض الطلب؟"
        res = engine.process_query(self.DIALECT)
        assert res["answer"].startswith("سقف التمويل") and engine.llm_calls == 1
        assert engine._retriever.calls[-1]["queries"][0] == "هل تسترجع الرسوم عند رفض الطلب؟"

    def test_retry_is_dropped_when_it_does_not_help(self, make_engine):
        engine = make_engine([HAJJ], [])
        engine.reranker = WordingReranker()
        engine.rewrites[self.DIALECT] = "ما هي شروط المنفعة؟"   # still no «الرسوم»
        res = engine.process_query(self.DIALECT)
        assert engine.llm_calls == 0 and "2500" not in res["answer"]

    def test_english_question_searches_the_arabic_wording_first(self, make_engine):
        engine = make_engine([HAJJ], ["سقف التمويل 2500 دينار [المصدر 1]"])
        engine.rewrites["What is the ceiling of the Hajj benefit?"] = "ما سقف منفعة الحج؟"
        engine.process_query("What is the ceiling of the Hajj benefit?")
        assert engine._retriever.calls[0]["queries"][0] == "ما سقف منفعة الحج؟"


@pytest.mark.unit
class TestOutOfScope:
    def test_offtopic_gets_scope_message_and_no_ticket_offer(self, make_engine):
        engine = make_engine([], [])
        res = engine.process_query("كيف بأعمل كيكة الشوكولاتة؟")
        assert res["answer"] == t("OFFTOPIC_MESSAGE", "ar")
        assert res["can_escalate"] is False and engine.llm_calls == 0

    def test_guild_question_without_answer_offers_ticket(self, make_engine):
        weak = dict(HAJJ, cross_encoder_score=0.12, final_score=0.12)
        engine = make_engine([weak], [])
        res = engine.process_query("شو تكلفة الحصول على براءة ذمة؟")
        assert t("ABSTAIN_MESSAGE", "ar") in res["answer"] and t("TICKET_OFFER", "ar") in res["answer"]
        assert res["can_escalate"] is True and engine.llm_calls == 0

    def test_question_naming_the_guild_is_never_offtopic(self, make_engine):
        engine = make_engine([], [])          # nothing retrieved at all
        res = engine.process_query("شو تكلفة الحصول على براءة ذمة من النقابة؟")
        assert res["answer"] != t("OFFTOPIC_MESSAGE", "ar")
        assert res["can_escalate"] is True and t("TICKET_OFFER", "ar") in res["answer"]

    def test_unanswered_questions_are_logged(self, make_engine, tmp_path):
        engine = make_engine([], [])
        engine.process_query("كيف بأعمل كيكة الشوكولاتة؟")
        log = (tmp_path / "logs" / "unanswered.jsonl").read_text(encoding="utf-8")
        assert "كيكة" in log

    @pytest.mark.parametrize("text,key", [("مرحبا", "SMALLTALK_GREETING"), ("شكرا", "SMALLTALK_THANKS")])
    def test_small_talk_needs_no_search_or_llm(self, make_engine, text, key):
        engine = make_engine([HAJJ], [])
        res = engine.process_query(text)
        assert res["answer"] == t(key, "ar")
        assert engine._retriever.calls == [] and engine.llm_calls == 0

    def test_english_question_gets_english_refusal(self, make_engine):
        engine = make_engine([], [])
        res = engine.process_query("How do I bake a chocolate cake?")
        assert res["answer"] == t("OFFTOPIC_MESSAGE", "en")


@pytest.mark.unit
class TestStreaming:
    def test_unverified_text_is_never_streamed(self, make_engine):
        # the first answer has an invented number; the one retry is right. Only verified text goes out.
        engine = make_engine([HAJJ], ["السقف 9999 دينار [المصدر 1]", "السقف 2500 دينار [المصدر 1]"])
        events = list(engine.process_query_stream("قديش سقف منفعة الحج؟"))
        types = [e["type"] for e in events]
        assert types[0] == "meta" and types[-1] == "done" and "replace" not in types
        streamed = "".join(e["token"] for e in events if e["type"] == "token")
        assert "9999" not in streamed and "2500" in streamed
        assert events[-1]["answer"] == streamed
        assert events[-1]["sources"]                      # citation cards come with the verified answer

    def test_failed_verification_streams_the_safe_message(self, make_engine):
        engine = make_engine([HAJJ], ["السقف 9999 دينار [المصدر 1]", "السقف 8888 دينار [المصدر 1]"])
        events = list(engine.process_query_stream("قديش سقف منفعة الحج؟"))
        streamed = "".join(e["token"] for e in events if e["type"] == "token")
        assert "9999" not in streamed and "8888" not in streamed
        assert t("UNVERIFIED_MESSAGE", "ar") in streamed and events[-1]["can_escalate"] is True

    def test_stream_refusal_is_one_frame(self, make_engine):
        engine = make_engine([], [])
        events = list(engine.process_query_stream("كيف بأعمل كيكة الشوكولاتة؟"))
        assert sum(1 for e in events if e["type"] == "token") == 1
        assert events[-1]["type"] == "done"
