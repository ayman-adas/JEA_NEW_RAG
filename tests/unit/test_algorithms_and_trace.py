"""Comprehensive unit tests for every pipeline algorithm, preprocess confidence gate, and request tracing."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.assistant.composer import Composition
from src.assistant.engine import AssistantEngine
from src.assistant.formatter import format_assistant_reply, split_whatsapp_message
from src.assistant.retrieval import Evidence, EvidencePack
from src.assistant.understanding import (
    SubQuestion,
    Understanding,
    apply_preprocess_confidence_gate,
    compute_preprocess_confidence,
)
from src.assistant.verifier import check
from src.monitoring.tracing import RequestTracer
from src.normalization import extract_phone_number, normalize_arabic, stem_tokens
from src.pipeline.stage_02_retrieve.bm25_search import BM25Indexer
from src.pipeline.stage_02_retrieve.rrf_fusion import RRFFusion
from src.pipeline.stage_03_verify_rerank.reranker import CrossEncoderReranker


def test_step1_normalization_and_phone_extraction():
    norm = normalize_arabic("أَهْلاً بِكُمْ فِي نَقَابَةِ المُهَنْدِسِينَ ١٢٣")
    assert "اهلا" in norm
    assert "123" in norm
    stems = stem_tokens("للمهندسين الأردنيين")
    assert len(stems) == 2
    assert extract_phone_number("رقمي هو 0791234567 للتواصل") == "0791234567"


def test_step2_preprocess_confidence_and_ignore_gate():
    high_u = Understanding(
        message="كم رسوم التسجيل؟",
        intent="question",
        standalone_question="ما هي رسوم التسجيل في النقابة؟",
        sub_questions=[SubQuestion("رسوم التسجيل", ["رسوم التسجيل"])],
        department="دائرة الشؤون النقابية",
        from_model=True,
    )
    high_u.confidence = compute_preprocess_confidence(high_u, high_u.message, model_confidence=0.92)
    gated_high = apply_preprocess_confidence_gate(high_u, high_u.message, min_confidence=0.45)
    assert gated_high.confidence >= 0.45
    assert gated_high.preprocess_ignored is False
    assert gated_high.department == "دائرة الشؤون النقابية"

    low_u = Understanding(
        message="طلب غامض",
        intent="directory",
        standalone_question="",
        directory={"kind": "medical"},  # missing all filter fields
        department="صندوق التأمين الصحي",
        personal_data="balance",
        transfer_reply="accept",
        from_model=True,
    )
    low_u.confidence = compute_preprocess_confidence(low_u, low_u.message, model_confidence=0.30)
    gated_low = apply_preprocess_confidence_gate(low_u, low_u.message, min_confidence=0.45)
    assert gated_low.confidence < 0.45
    assert gated_low.preprocess_ignored is True
    assert gated_low.directory is None
    assert gated_low.personal_data == ""
    assert gated_low.department == ""
    assert gated_low.transfer_reply == "none"
    assert gated_low.intent == "question"
    assert gated_low.standalone_question == "طلب غامض"


def test_step3_bm25_upsert_remove_and_unsaved_search(tmp_path: Path):
    idx_path = tmp_path / "bm25.pkl"
    bm25 = BM25Indexer(index_path=idx_path)
    bm25.add_chunks(
        [
            {"chunk_id": "c1", "source_id": "doc1", "doc_title": "التأمين", "text": "تغطية المستشفى 85%"},
            {"chunk_id": "c2", "source_id": "doc2", "doc_title": "التقاعد", "text": "راتب التقاعد الشهري"},
        ],
        save=True,
    )
    # Add unsaved in-memory chunk and verify search does not wipe it with older disk mtime
    bm25.add_chunks(
        [{"chunk_id": "c3", "source_id": "doc3", "doc_title": "الانتساب", "text": "رسوم انتساب المهندس الجديد"}],
        save=False,
    )
    hits = bm25.search("رسوم انتساب المهندس", top_k=3)
    assert any(c["chunk_id"] == "c3" for c, _ in hits)
    assert bm25.search("رسوم", top_k=0) == []
    assert bm25.remove_document("doc2", save=False) == 1


def test_step4_rrf_fusion_weighted_and_edge_cases():
    rrf = RRFFusion(k=60)
    b1 = [{"chunk_id": "a", "text": "first"}, {"chunk_id": "b", "text": "second"}]
    b2 = [{"chunk_id": "b", "text": "second"}, {"text": "no-id-chunk"}]
    fused = rrf.combine([b1, b2], top_k=3, weights=[1.0, 2.0])
    assert fused[0]["chunk_id"] == "b"
    assert len(fused) == 3
    assert rrf.combine([b1], top_k=0) == []
    assert rrf.combine([], top_k=5) == []


def test_step5_reranker_cpu_tail_cannot_outrank_cross_encoder(monkeypatch):
    import src.pipeline.stage_03_verify_rerank.reranker as reranker_mod

    monkeypatch.setattr(reranker_mod, "RERANK_CPU_MAX_CANDIDATES", 8)
    reranker = CrossEncoderReranker(min_score=0.2)
    reranker._device = "cpu"
    reranker._is_onnx = False
    mock_model = MagicMock()
    # 8 scored candidates on CPU; min CE score is 0.40
    mock_model.compute_score.return_value = [0.80, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40]
    reranker.model = mock_model

    candidates = [
        {"chunk_id": f"c{i}", "source_id": f"d{i}", "text": f"passage {i}", "rrf_score": 0.03}
        for i in range(10)
    ]
    ranked = reranker.rerank("test query", candidates, top_k=10)
    assert len(ranked) == 10
    # Unscored fusion tail items (c8, c9) must stay below all 8 cross-encoder scored items
    assert all(c["relevance_source"] == "cross_encoder" for c in ranked[:8])
    assert all(c["relevance_source"] == "fusion" for c in ranked[8:])
    assert reranker.rerank("test query", candidates, top_k=0) == []


def test_step6_verifier_quote_and_number_check():
    pack = EvidencePack(
        evidence=[Evidence(n=1, kind="official", title="الرسوم", section="", text="رسوم التسجيل 50 ديناراً.", status="active", flow_code="")]
    )
    ok_comp = Composition(
        action="answer",
        answer="رسوم التسجيل هي 50 ديناراً [المصدر 1].",
        claims=[{"source": 1, "quote": "رسوم التسجيل 50 ديناراً."}],
    )
    assert check(ok_comp, pack, "كم رسوم التسجيل؟").ok is True

    bad_comp = Composition(
        action="answer",
        answer="رسوم التسجيل هي 999 ديناراً [المصدر 1].",
        claims=[{"source": 1, "quote": "رسوم التسجيل 50 ديناراً."}],
    )
    v_bad = check(bad_comp, pack, "كم رسوم التسجيل؟")
    assert v_bad.ok is False


def test_step7_formatter_and_whatsapp_splitting():
    raw = "## العنوان\n**مهم**: تحويل إلى رقم IBAN JO12ABCD12345678901234\n- بند أول\n* بند ثاني"
    formatted = format_assistant_reply(raw, lang="ar")
    assert "##" not in formatted
    assert "**" not in formatted
    assert "IBAN" not in formatted
    assert "• بند أول" in formatted
    assert "• بند ثاني" in formatted
    chunks = split_whatsapp_message("كلمة " * 30, max_chars=40)
    assert all(len(c) <= 40 for c in chunks)


def test_step8_request_tracer_and_engine_trace_with_low_confidence_preprocess():
    rec = RequestTracer.start_trace("req-123")
    rec.record("preprocess", duration_ms=12.3, confidence=0.8, ignored=False)
    done = rec.finish(action="answer")
    assert done["request_id"] == "req-123"
    assert done["stages"][0]["stage"] == "preprocess"

    flows = MagicMock()
    flows.book.routing.return_value = ["الاستعلامات العامة"]
    flows.book.departments.return_value = ["الاستعلامات العامة"]
    flows.book.rules = ""
    flows._signature = "sig"
    evidence = MagicMock()
    evidence.gather.return_value = EvidencePack(
        evidence=[Evidence(n=1, kind="official", title="دليل", section="", text="محتوى رسمي 10 دنانير.", status="active", flow_code="")]
    )
    cache = MagicMock()
    cache.get.return_value = None
    engine = AssistantEngine(evidence=evidence, flows=flows, cache=cache, review_enabled=False)

    low_u = Understanding(
        message="كم الرسوم؟",
        language="ar",
        intent="directory",
        standalone_question="إعادة صياغة خاطئة",
        directory={"kind": "medical"},
        from_model=True,
        confidence=0.20,
    )
    comp = Composition(
        action="answer",
        answer="الرسوم 10 دنانير [المصدر 1].",
        claims=[{"source": 1, "quote": "محتوى رسمي 10 دنانير."}],
    )
    with patch("src.assistant.engine.understand", return_value=low_u), patch(
        "src.assistant.engine.compose", return_value=comp
    ):
        res = engine.respond("كم الرسوم؟", use_cache=False)

    assert res["understanding"]["preprocess_ignored"] is True
    assert res["understanding"]["intent"] == "question"
    assert res["understanding"]["directory"] is None
    assert "trace" in res
    stages = [s["stage"] for s in res["trace"]["stages"]]
    assert stages == ["preprocess", "retrieve", "compose_verify"]
    assert res["trace"]["stages"][0]["meta"]["ignored"] is True
    assert res["trace"]["stages"][0]["meta"]["confidence"] == 0.20
