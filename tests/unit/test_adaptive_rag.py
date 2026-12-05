"""Unit tests for Adaptive RAG Phase 1 (Complexity Router, Adaptive Depth, Templates)
and Phase 3 (Feedback Store, Learned Dialect Dictionary, Admin Review Queue, Calibration).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evaluation.calibrate import calibrate_thresholds, extract_samples
from src.assistant.complexity_router import route_question, template_instruction
from src.assistant.composer import build_messages
from src.assistant.retrieval import Evidence, EvidencePack, EvidenceRetriever
from src.assistant.understanding import SubQuestion, Understanding
from src.cache_db.feedback_store import FeedbackStore


@pytest.mark.unit
class TestComplexityRouter:
    def test_route_a_greeting_and_thanks(self):
        r1 = route_question("مرحبا")
        assert r1.route == "A"
        assert r1.skip_search is True
        assert r1.direct_action == "smalltalk"
        assert r1.retrieval_k == 0

        r2 = route_question("شكراً جزيلاً")
        assert r2.route == "A"
        assert r2.skip_search is True
        assert r2.direct_action == "smalltalk"

    def test_route_a_out_of_scope_instant_decline(self):
        r = route_question("كيف بعمل كيكة شوكولاتة؟")
        assert r.route == "A"
        assert r.skip_search is True
        assert r.direct_action == "out_of_scope"
        assert r.retrieval_k == 0
        assert "خارج نطاق" in r.direct_reply

        r_en = route_question("How do I bake a chocolate cake?", lang="en")
        assert r_en.route == "A"
        assert r_en.direct_action == "out_of_scope"
        assert "outside the scope" in r_en.direct_reply.lower()

    def test_guild_question_never_out_of_scope_and_pending_offer_safe(self):
        r_guild = route_question("كيف أسجل في نقابة المهندسين؟")
        assert r_guild.route != "A"
        assert r_guild.skip_search is False

        # Pending offer: "شكراً" must NOT short-circuit to Route A
        r_offer = route_question("شكراً", has_pending_offer=True)
        assert r_offer.skip_search is False

    def test_route_b_simple_single_fact(self):
        r = route_question("قديش سقف منفعة الحج؟")
        assert r.route == "B"
        assert r.question_type == "fact"
        assert r.retrieval_k == 15
        assert r.rerank_k == 4
        assert r.max_wordings == 1

    def test_route_c_procedure_and_standard(self):
        r = route_question("ما هي خطوات وإجراءات تسجيل خريجي الجامعات الأجنبية في النقابة؟")
        assert r.route == "C"
        assert r.question_type == "procedure"
        assert r.retrieval_k == 30
        assert r.rerank_k == 8

    def test_route_d_comparison_and_multi_part(self):
        r1 = route_question("قارن بين منفعة الحج والعمرة")
        assert r1.route == "D"
        assert r1.question_type == "comparison"
        assert r1.retrieval_k == 30
        assert r1.rerank_k == 4

        r2 = route_question("ما شروط الانتساب وكم رسوم التسجيل؟")
        assert r2.route == "D"

    def test_templates_distinct_by_question_type(self):
        assert "Simple Fact" in template_instruction("fact", "B")
        assert "numbered steps" in template_instruction("procedure", "C")
        assert "Comparison" in template_instruction("comparison", "D")
        assert "Summary" in template_instruction("summary", "C")


@pytest.mark.unit
class TestAdaptiveRetrievalAndComposer:
    def test_search_official_respects_route_b_depth(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve_multi.return_value = [
            {"chunk_id": f"c{i}", "text": f"text {i}", "parent_text": f"parent {i}"}
            for i in range(10)
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            {"chunk_id": "c0", "text": "text 0", "relevance": 0.85}
        ]
        ev_ret = EvidenceRetriever(retriever=mock_retriever, reranker=mock_reranker)
        u = Understanding(
            message="قديش سقف منفعة الحج؟",
            standalone_question="ما هو سقف منفعة الحج؟",
            sub_questions=[SubQuestion(question="سقف منفعة الحج", search_queries=["منفعة الحج", "سقف الحج", "الحج"])],
            route="B",
            question_type="fact",
            retrieval_k=15,
            rerank_k=4,
            max_wordings=1,
        )
        ev_ret.search_official(u)
        _, kwargs = mock_retriever.retrieve_multi.call_args
        assert kwargs["top_k"] == 15
        passed_queries = mock_retriever.retrieve_multi.call_args[0][0]
        assert len(passed_queries) == 1
        assert mock_reranker.rerank.call_args[1]["top_k"] == 4

    def test_composer_injects_question_type_template_and_today_date(self):
        from src.core.clock import jordan_today
        u = Understanding(
            message="قارن بين أمان وشفاء",
            standalone_question="قارن بين أمان وشفاء",
            route="D",
            question_type="comparison",
        )
        msgs = build_messages(u, EvidencePack(), [], rules="", departments=[])
        assert "ANSWER FORMAT (Comparison" in msgs[0]["content"]
        assert jordan_today().isoformat() in msgs[0]["content"]

    def test_today_date_routing_and_verifier_awareness(self):
        from src.assistant.composer import parse_composition
        from src.assistant.verifier import check
        from src.core.clock import jordan_today
        from src.voice.prompts import build_system_prompt

        today = jordan_today()
        r_ar = route_question("شو تاريخ اليوم؟")
        assert r_ar.route == "A"
        assert r_ar.skip_search is True
        assert today.isoformat() in r_ar.direct_reply

        r_en = route_question("What is today's date?", lang="en")
        assert r_en.route == "A"
        assert r_en.skip_search is True
        assert today.isoformat() in r_en.direct_reply

        assert today.isoformat() in build_system_prompt()

        # Verifier allows mentioning today's date/year cleanly without allowing unrelated hallucinated numbers
        pack = EvidencePack(evidence=[Evidence(n=1, kind="official", title="التأمين", text="اشتراك أمان 140 دينار.")])
        ok_comp = parse_composition({
            "action": "answer",
            "answer": f"حتى تاريخ اليوم {today.isoformat()} قيمة الاشتراك 140 دينار [المصدر 1].",
            "citations": ["S1-1"],
        })
        assert check(ok_comp, pack, "كم الاشتراك؟").ok is True

        fake_fee = parse_composition({
            "action": "answer",
            "answer": "قيمة الاشتراك 777 دينار [المصدر 1].",
            "citations": ["S1-1"],
        })
        assert check(fake_fee, pack, "كم الاشتراك؟").ok is False


@pytest.mark.unit
class TestFeedbackStoreAndCalibration:
    def test_feedback_dialect_and_review_queue_lifecycle(self, tmp_path: Path):
        store = FeedbackStore(db_path=tmp_path / "test_feedback.db")

        # 1. Feedback (+1 helpful, -1 unhelpful -> auto-queued for review)
        pos = store.add_feedback("كم رسوم الانتساب؟", rating=1, answer="50 دينار", route="B")
        assert pos["queued_for_review"] is False

        neg = store.add_feedback("سؤال غامض", rating=-1, comment="غير واضح", route="C", confidence=0.22)
        assert neg["queued_for_review"] is True
        assert neg["review_id"] is not None

        pending = store.list_review_queue(status="pending")
        assert len(pending) == 1
        assert pending[0]["reason"] == "low_rating"
        assert store.resolve_review_item(pending[0]["id"], status="resolved", admin_notes="Added to KB") is True
        assert len(store.list_review_queue(status="pending")) == 0

        # 2. Learned dialect dictionary (must be approved before live lookup)
        entry = store.record_dialect_rewrite("قديش سقف الحج؟", "ما هو سقف منفعة الحج؟", approved=False)
        assert entry is not None
        assert store.lookup_dialect("قديش سقف الحج؟", approved_only=True) is None
        assert store.approve_dialect_entry(entry["id"], approved=True) is True
        assert store.lookup_dialect("قديش سقف الحج؟", approved_only=True) == "ما هو سقف منفعة الحج؟"

        stats = store.get_stats()
        assert stats["feedback"] == {"total": 2, "positive": 1, "negative": 1}
        assert stats["dialect_dictionary"]["approved"] == 1
        assert stats["dialect_dictionary"]["total_hits"] == 1
        assert stats["review_queue"]["pending"] == 0

        assert store.delete_dialect_entry(entry["id"]) is True
        assert store.lookup_dialect("قديش سقف الحج؟", approved_only=True) is None

        # 3. Punctuation-only difference must NOT be recorded, and approved rewrite must NOT be overwritten by unapproved
        assert store.record_dialect_rewrite("ما هي شروط الانتساب", "ما هي شروط الانتساب؟", approved=False) is None
        approved_entry = store.record_dialect_rewrite("قديش رسم التسجيل", "كم رسوم تسجيل المهندسين؟", approved=True)
        assert approved_entry is not None and approved_entry["approved"] is True
        overwritten = store.record_dialect_rewrite("قديش رسم التسجيل؟", "صياغة غير معتمدة", approved=False)
        assert overwritten is not None
        assert overwritten["approved"] is True
        assert overwritten["msa_rewrite"] == "كم رسوم تسجيل المهندسين؟"

    def test_english_route_b_preserves_arabic_search_query(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve_multi.return_value = [{"chunk_id": "c0", "text": "رسوم التسجيل", "parent_text": "رسوم التسجيل"}]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [{"chunk_id": "c0", "text": "رسوم التسجيل", "relevance": 0.9}]
        ev_ret = EvidenceRetriever(retriever=mock_retriever, reranker=mock_reranker)
        u = Understanding(
            message="What is the registration fee?",
            language="en",
            standalone_question="What is the registration fee?",
            sub_questions=[SubQuestion(question="What is the registration fee?", search_queries=["رسوم التسجيل للمهندسين"])],
            route="B",
            question_type="fact",
            retrieval_k=15,
            rerank_k=4,
            max_wordings=1,
        )
        ev_ret.search_official(u)
        passed_queries = mock_retriever.retrieve_multi.call_args[0][0]
        assert passed_queries == ["رسوم التسجيل للمهندسين"]

    def test_calibrate_thresholds_and_complex20_set(self):
        report = {
            "results": [
                {"id": "a1", "confidence": 0.85, "answerable": True, "correct": True},
                {"id": "a2", "confidence": 0.65, "answerable": True, "correct": True},
                {"id": "a3", "confidence": 0.45, "answerable": True, "correct": True},
                {"id": "u1", "confidence": 0.12, "answerable": False, "correct": True},
                {"id": "u2", "confidence": 0.22, "answerable": False, "correct": True},
            ]
        }
        samples = extract_samples(report)
        cal = calibrate_thresholds(samples)
        assert 0.25 <= cal.low_threshold <= 0.45
        assert cal.high_threshold > cal.low_threshold
        assert cal.abstention_accuracy == 1.0
        assert cal.wrong_abstention_rate == 0.0

        # Verify complex20_set.json exists, has 20 queries, and all route to D
        c20_path = Path("evaluation/complex20_set.json")
        data = json.loads(c20_path.read_text(encoding="utf-8"))
        assert len(data["queries"]) == 20
        for item in data["queries"]:
            dec = route_question(item["query"], lang=item.get("expected_language", "ar"))
            assert dec.route == "D", f"Expected Route D for {item['id']}: {item['query']} (got {dec.route})"
