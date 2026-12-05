from src.pipeline.stage_01_understand import lexicon
from src.pipeline.stage_01_understand.query_preprocessor import QueryPreprocessor


class TestDialect:
    def test_question_and_verb_words_become_standard(self):
        assert lexicon.standardize("شو بيغطي التأمين الصحي؟") == "ما يغطي التأمين الصحي؟"
        assert lexicon.standardize("قديش بتدفع النقابة؟") == "كم تدفع النقابة؟"

    def test_multi_word_phrase(self):
        assert lexicon.standardize("وين بقدّم الطلب؟") == "اين اقدم الطلب؟"
        assert lexicon.standardize("كيف بقدر أسجل؟") == "كيف يمكنني أسجل؟"

    def test_leading_waw_is_kept(self):
        assert lexicon.standardize("وقديش الرسوم؟") == "وكم الرسوم؟"

    def test_standard_arabic_is_untouched(self):
        for q in (
            "ما هي شروط تسجيل المهندسين العرب؟",
            "تقدم الطلب إلى المجلس في أي سنة؟",  # "إلى" folds to "الي"; "في أي" is plain Arabic
            "يحق للمهندس الاعتراض على القرار",
        ):
            assert lexicon.standardize(q) == q

    def test_no_text_gives_empty(self):
        assert lexicon.standardize("") == ""
        assert lexicon.restate("")["expanded"] == ""


class TestDocumentTerms:
    def test_everyday_word_adds_the_document_term(self):
        assert "التأمين الصحي" in lexicon.document_terms("عندي سكري وبدي طبابة")
        assert "منفعة الزواج" in lexicon.document_terms("بدي أتزوج وعندي عرس")  # عرس
        assert "قرض" in lexicon.document_terms("بدي سلفة")

    def test_words_that_only_share_a_stem_do_not_trigger(self):
        # "عمري" (my age) must not look like "عمرة" (the pilgrimage benefit)
        assert "منفعة العمرة" not in lexicon.document_terms("شو بيصير لما أتقاعد وعمري 50؟")

    def test_unrelated_question_gets_nothing(self):
        assert lexicon.document_terms("كيف الطقس اليوم؟") == []
        assert lexicon.restate("كيف الطقس اليوم؟")["expanded"] == "كيف الطقس اليوم؟"

    def test_terms_already_in_the_question_are_not_repeated(self):
        r = lexicon.restate("ما هي منفعة الزواج؟")
        assert r["terms"].count("منفعة الزواج") == 0

    def test_expanded_keeps_the_question_first(self):
        r = lexicon.restate("بدي قرض عشان أفرش بيتي")
        assert r["expanded"].startswith(r["standard"])
        assert "تمويل" in r["terms"]


class TestSwitch:
    def test_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(lexicon, "ENABLED", False)
        r = lexicon.restate("شو بيغطي التأمين الصحي؟")
        assert r["standard"] == r["expanded"] == "شو بيغطي التأمين الصحي؟"


class TestPreprocessorUsesIt:
    def test_dialect_question_is_restated_and_expanded(self):
        obj = QueryPreprocessor().process("قديش بتدفع النقابة لمنفعة الزواج؟")
        assert obj["canonical_msa"] == "كم تدفع النقابة لمنفعة الزواج؟"
        assert any("عقد الزواج" in q for q in obj["search_queries"])
        assert obj["search_queries"][0] == obj["canonical_msa"]
        assert "عقد الزواج" in obj["lexicon_terms"]

    def test_english_question_is_not_touched(self):
        obj = QueryPreprocessor().process("What is the ceiling of the Hajj benefit?")
        assert obj["lexicon_terms"] == []
        assert obj["canonical_msa"] == "What is the ceiling of the Hajj benefit?"


class TestRerankerSeesDocumentTerms:
    class _Capture:
        def __init__(self):
            self.query = None

        def rerank(self, query, candidates, top_k=8):
            self.query = query
            return candidates

        def filter_by_threshold(self, ranked):
            return ranked

    def _engine(self):
        from src.rag_chatbot_engine import RAGChatbotEngine

        engine = RAGChatbotEngine.__new__(RAGChatbotEngine)
        engine.reranker = self._Capture()
        return engine

    def test_terms_are_added_to_the_reranker_query(self):
        engine = self._engine()
        engine._rerank({"canonical_msa": "اريد قرض", "lexicon_terms": ["تمويل", "المرابحة"]}, [])
        assert engine.reranker.query == "اريد قرض تمويل المرابحة"

    def test_nothing_added_without_terms_or_when_switched_off(self, monkeypatch):
        engine = self._engine()
        engine._rerank({"canonical_msa": "كيف الطقس", "lexicon_terms": []}, [])
        assert engine.reranker.query == "كيف الطقس"
        monkeypatch.setattr(lexicon, "RERANK_WITH_TERMS", False)
        engine._rerank({"canonical_msa": "اريد قرض", "lexicon_terms": ["تمويل"]}, [])
        assert engine.reranker.query == "اريد قرض"

    def test_exact_trigger_ignores_a_word_with_the_same_stem(self):
        assert "منفعة العمرة" in lexicon.document_terms("بدي أروح عمرة")
        assert "منفعة العمرة" not in lexicon.document_terms("وأنا عمري 50")


class TestFollowUpPointingBack:
    HISTORY = [{"role": "user", "content": "حدثني عن منفعة الزواج"}, {"role": "assistant", "content": "..."}]

    def test_pronoun_makes_a_short_question_a_follow_up(self):
        q = QueryPreprocessor().condense_history("شو الأوراق المطلوبة لها؟", self.HISTORY)
        assert q.startswith("حدثني عن منفعة الزواج") and q.endswith("لها؟")

    def test_a_question_with_its_own_topic_stays_alone(self):
        q = "شو الأوراق المطلوبة للتسجيل؟"
        assert QueryPreprocessor().condense_history(q, self.HISTORY) == q


class TestWeakTermsFallBackToThePlainQuestion:
    class _Reranker:
        """Scores a candidate low when the query carries the extra terms, high otherwise."""

        def __init__(self):
            self.queries = []

        def rerank(self, query, candidates, top_k=8):
            self.queries.append(query)
            score = 0.05 if "منفعة الزواج" in query else 0.8
            return [{**c, "cross_encoder_score": score} for c in candidates]

        def filter_by_threshold(self, ranked):
            return [c for c in ranked if c["cross_encoder_score"] >= 0.1]

    def test_plain_question_is_used_when_the_terms_make_every_score_collapse(self):
        from src.rag_chatbot_engine import RAGChatbotEngine

        engine = RAGChatbotEngine.__new__(RAGChatbotEngine)
        engine.reranker = self._Reranker()
        out = engine._rerank({"canonical_msa": "ما منافع النقابة؟", "lexicon_terms": ["منفعة الزواج"]},
                             [{"chunk_id": "a"}])
        assert out and out[0]["cross_encoder_score"] == 0.8
        assert engine.reranker.queries == ["ما منافع النقابة؟ منفعة الزواج", "ما منافع النقابة؟"]
