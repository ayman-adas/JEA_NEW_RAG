"""Document status, multi-query merge, consistent thresholds and ingestion metadata."""
import pytest

from src.pipeline.stage_02_retrieve.retriever_agent import RetrieverAgent
from src.pipeline.stage_02_retrieve.rrf_fusion import RRFFusion
from src.pipeline.stage_03_verify_rerank.reranker import PriorityReranker


def _agent(dense_by_query, sparse_by_query):
    """A RetrieverAgent with the search branches replaced by canned results."""
    agent = RetrieverAgent.__new__(RetrieverAgent)
    agent.fusion = RRFFusion(k=60)
    agent.dense_weight = 0.5
    agent.sparse_weight = 0.5
    agent._dense_search = lambda q, k, vec: list(dense_by_query.get(q, []))
    agent._sparse_search = lambda q, k: list(sparse_by_query.get(q, []))
    return agent


def _doc(cid, status="current", text="نص"):
    return {"chunk_id": cid, "text": text, "status": status}


@pytest.mark.unit
class TestStatusFilter:
    def test_drafts_and_superseded_are_excluded_by_default(self):
        agent = _agent({"q": [_doc("a"), _doc("draft1", "draft"), _doc("old1", "superseded")]},
                       {"q": [_doc("b")]})
        ids = {c["chunk_id"] for c in agent.retrieve_hybrid("q", top_k=10)}
        assert ids == {"a", "b"}

    def test_included_when_requested(self):
        agent = _agent({"q": [_doc("a"), _doc("draft1", "draft")]}, {"q": []})
        ids = {c["chunk_id"] for c in agent.retrieve_hybrid("q", top_k=10, include_inactive=True)}
        assert ids == {"a", "draft1"}

    def test_old_chunks_without_status_count_as_current(self):
        agent = _agent({"q": [{"chunk_id": "legacy", "text": "x"}]}, {"q": []})
        assert agent.retrieve_hybrid("q", top_k=5)[0]["chunk_id"] == "legacy"


@pytest.mark.unit
class TestMultiQuery:
    def test_results_of_both_wordings_are_merged(self):
        agent = _agent({"original": [_doc("from_original")], "msa": [_doc("from_msa")]}, {})
        merged = agent.retrieve_multi([{"text": "original"}, {"text": "msa"}], top_k=10)
        assert {c["chunk_id"] for c in merged} == {"from_original", "from_msa"}

    def test_chunk_found_by_both_wordings_ranks_first(self):
        agent = _agent(
            {"original": [_doc("x"), _doc("shared")], "msa": [_doc("shared"), _doc("y")]}, {},
        )
        merged = agent.retrieve_multi([{"text": "original"}, {"text": "msa"}], top_k=10)
        assert merged[0]["chunk_id"] == "shared"

    def test_duplicate_and_empty_wordings_are_searched_once(self):
        calls = []
        agent = _agent({}, {})
        agent._dense_search = lambda q, k, vec: calls.append(q) or []
        agent.retrieve_multi([{"text": "same"}, {"text": "same"}, {"text": "  "}], top_k=5)
        assert calls == ["same"]


@pytest.mark.unit
class TestConsistentThreshold:
    def test_authority_bonus_cannot_rescue_irrelevant_chunk(self):
        reranker = PriorityReranker()
        cands = reranker.apply_priority_boost([
            {"id": "weak_but_authoritative", "title": "قانون_نقابة_المهندسين", "cross_encoder_score": 0.03},
            {"id": "relevant", "title": "وثيقة عامة", "cross_encoder_score": 0.60},
        ])
        # the bonus lifts final_score above the 0.10 floor ...
        weak = next(c for c in cands if c["id"] == "weak_but_authoritative")
        assert weak["final_score"] >= 0.10
        # ... but the floor is applied to the raw relevance, like the confidence gate
        kept = {c["id"] for c in reranker.filter_by_threshold(cands, min_score=0.10)}
        assert kept == {"relevant"}


def _ingestion():
    try:
        from src.kb_ingestor import ingestion
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ingestion unavailable in this environment: {exc}")
    return ingestion


@pytest.mark.unit
class TestIngestionMetadata:
    def test_status_rules(self):
        ing = _ingestion()
        assert ing.lookup_doc_status("مشروع_تعديل_نظام_صندوق_التقاعد_2023.pdf") == "draft"
        assert ing.lookup_doc_status("نظام_التقاعد_2023_(2).pdf") == "superseded"
        assert ing.lookup_doc_status("النشرة_الارشادية_2022_للموقع(2).pdf") == "superseded"
        assert ing.lookup_doc_status("منفعة_الحج.pdf") == "current"
        assert ing.lookup_doc_status("نظام_التقاعد_2023.pdf") == "current"

    def test_doc_title(self):
        ing = _ingestion()
        assert ing.make_doc_title("منفعة_الحج.pdf") == "منفعة الحج"
        assert ing.make_doc_title("شروط-تسجيل-الاردنيين_parsed.md") == "شروط تسجيل الاردنيين"

    def test_clean_text_keeps_original_spelling_and_structure(self):
        ing = _ingestion()
        text = "المادة (1): اسم النظام\nيسمى هذا النظام نظام التقاعد.\n\nالمادة (2): التعريفات\nنص."
        cleaned = ing.clean_document_text(text)
        assert "التقاعد" in cleaned and "\n" in cleaned

        long_text = "\n\n".join(f"المادة ({i}): بند رقم {i}\n" + "نص تجريبي " * 40 for i in range(1, 8))
        chunks = ing.TextChunker().chunk_text(
            {"full_text": ing.clean_document_text(long_text),
             "source_id": "d", "file_name": "نظام_التقاعد_2023_(2).pdf", "source_type": "pdf"})
        assert len(chunks) > 1                      # structure survived cleaning -> real chunking
        assert all(c["status"] == "superseded" for c in chunks)
        assert all(c["doc_title"] == "نظام التقاعد 2023 (2)" for c in chunks)
